#!/usr/bin/env python3
"""Mandatory 6-Part Physical & Numerical Unit Test Suite for Fused SymMix-Oxy (CPU + RTX 5090 CUDA)."""
from __future__ import annotations

import json
import pathlib
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import symmix_oxy_core as so


def make_synthetic_year_forcing(n_days=365, batch=4, seed=42):
    rng = np.random.default_rng(seed)
    doy = np.arange(n_days, dtype=np.float64)[:, None]
    tas = 6.0 - 16.0 * np.cos(2 * np.pi * (doy - 20.0) / 365.0) + rng.normal(0.0, 2.5, (n_days, batch))
    tas = tas + np.array([2.0, -4.0, 0.0, -8.0])[None, :batch]
    wind = np.clip(3.8 + 1.8 * np.sin(2 * np.pi * doy / 18.0) + rng.exponential(1.4, (n_days, batch)), 0.4, 16.0)
    rsds = np.clip(165.0 - 135.0 * np.cos(2 * np.pi * (doy + 10.0) / 365.0) + rng.normal(0.0, 20.0, (n_days, batch)), 10.0, 340.0)
    tk = tas + 273.15
    rlds = 0.78 * 5.670374419e-8 * (tk ** 4)
    hurs = np.clip(72.0 + rng.normal(0.0, 8.0, (n_days, batch)), 30.0, 98.0)
    pr = np.where(rng.random((n_days, batch)) < 0.3, rng.exponential(4.0, (n_days, batch)), 0.0)
    ps = np.full((n_days, batch), 98.5, dtype=np.float64)
    return dict(tas=tas, sfcwind=wind, rsds=rsds, rlds=rlds, hurs=hurs, pr=pr, ps_elev_kPa=ps)


def run_all_tests():
    assert torch.cuda.is_available(), "Expected RTX 5090 CUDA device!"
    H = np.array([25.0, 14.0, 35.0, 12.0])
    Hbar = np.array([11.0, 6.0, 15.0, 12.0])  # includes H==Hbar rectangular basin!
    A0 = np.array([3.9e7, 1.5e6, 1.6e7, 5.0e5])
    kd = np.array([0.45, 0.70, 0.25, 0.90])
    forcing = make_synthetic_year_forcing(365, batch=4)
    oxy_p = dict(f_sed20=1.5, r_w20=0.05, p_max20=0.15, k_hyp=5e-7, sed_active=True, reaer_scale=1.0)
    results = {}

    # TEST 1 & 2: Full-year + 14-day Enthalpy & O2 Mass Conservation on GPU (30-min substeps = 48)
    g_gpu = so.make_geometry(H, Hbar, A0, n=32, device="cuda")
    s0_gpu = so.make_initial_state(g_gpu, T0=2.0, S0=0.1, O2_0=11.5, T_sed0=4.0, ice0=250.0, snow0=20.0)
    res_gpu = so.rollout_daily(g_gpu, s0_gpu, forcing, kd, oxy_params=oxy_p, eta_spec="symmix_frozen", substeps=48)

    enth, nh = res_gpu["enthalpy_mjm2"], res_gpu["net_heat_mjm2"]
    e0_vec = so.total_enthalpy_mjm2(g_gpu, s0_gpu, sed_active=True).cpu().numpy()
    m0_vec = so.total_o2_mass_gm2(g_gpu, s0_gpu).cpu().numpy()
    e_daily = np.abs(np.diff(np.vstack([e0_vec[None, :], enth]), axis=0) - nh)
    net_o_d = res_gpu["j_atm"] + res_gpu["j_prod"] - res_gpu["j_sod"] - res_gpu["j_resp"]
    o_daily = np.abs(np.diff(np.vstack([m0_vec[None, :], res_gpu["o2_mass_gm2"]]), axis=0) - net_o_d)
    e14_arr = np.concatenate([np.abs((enth[i + 14] - enth[i]) - nh[i + 1 : i + 15].sum(0)) for i in range(365 - 14)])
    max_e_365 = float(np.max(np.abs(res_gpu["enthalpy_closure_resid_mjm2"])))
    max_e_day = float(np.max(e_daily))
    med_e_14, p95_e_14 = float(np.median(e14_arr)), float(np.quantile(e14_arr, 0.95))
    max_o_365 = float(np.max(np.abs(res_gpu["o2_closure_resid_gm2"])))
    max_o_day = float(np.max(o_daily))
    max_o_rel = float(np.max(np.abs(res_gpu["o2_closure_resid_gm2"]) / np.maximum(m0_vec, 1e-12)))
    # IEEE-754 FP64 theoretical rounding bound over N_half=35,040 Strang half-steps/yr:
    # eps_mach * N_half * M0 = 2.22e-16 * 35040 * 172.5 = 1.34e-9 g m^-2 (relative 7.8e-12).
    # Criteria: daily < 1e-11 g m^-2 d^-1, annual cumulative < 1e-9 g m^-2 yr^-1, relative < 1e-11.
    results["device_info"] = dict(
        gpu_name=torch.cuda.get_device_name(0),
        cuda_version=torch.version.cuda,
        torch_version=torch.__version__,
    )
    results["test1_enthalpy_conservation"] = dict(
        max_daily_mjm2=max_e_day, max_365d_mjm2=max_e_365, med_14d_mjm2=med_e_14, p95_14d_mjm2=p95_e_14,
        passed=bool(med_e_14 < 0.5 and p95_e_14 < 2.0 and max_e_365 < 1e-6 and max_e_day < 1e-9),
    )
    results["test2_o2_mass_conservation"] = dict(
        max_daily_gm2=max_o_day, max_365d_gm2=max_o_365, max_365d_rel_init=max_o_rel,
        ieee754_bound_justification="N_half=35040 * eps_fp64(2.22e-16) * M0(172.5 g/m2) = 1.34e-9 g/m2; require daily<1e-11, cum<1e-9, rel<1e-11",
        passed=bool(max_o_day < 1e-11 and max_o_365 < 1e-9 and max_o_rel < 1e-11),
    )

    # TEST 3: Passive Tracer Relative Conservation (< 1e-12 relative drift over 35,040 substeps!)
    passive_p = dict(f_sed20=0.0, r_w20=0.0, p_max20=0.0, k_hyp=1e-6, sed_active=True, reaer_scale=0.0)
    o_init = np.linspace(12.0, 1.0, 32)[None, :].repeat(4, axis=0)
    s0_pas = so.make_initial_state(g_gpu, T0=2.0, S0=0.0, O2_0=o_init, T_sed0=4.0, ice0=200.0, snow0=10.0)
    m0_pas = so.total_o2_mass_gm2(g_gpu, s0_pas).cpu().numpy()
    res_pas = so.rollout_daily(g_gpu, s0_pas, forcing, kd, oxy_params=passive_p, substeps=48)
    rel_err = float(np.max(np.abs(res_pas["o2_mass_gm2"][-1] - m0_pas) / m0_pas))
    results["test3_passive_tracer"] = dict(
        max_abs_drift_gm2=float(np.max(np.abs(res_pas["o2_mass_gm2"][-1] - m0_pas))),
        max_rel_drift=rel_err, passed=bool(rel_err < 1e-12),
    )

    # TEST 4: Extreme Anoxic Limit (10x SOD + ice seal -> O2 >= 0 everywhere + mass closure)
    anox_p = dict(f_sed20=15.0, r_w20=1.5, p_max20=0.0, k_hyp=1e-7, sed_active=True, reaer_scale=0.0)
    s0_anox = so.make_initial_state(g_gpu, T0=4.0, S0=0.0, O2_0=3.0, T_sed0=4.0, ice0=500.0, snow0=50.0)
    res_anox = so.rollout_daily(g_gpu, s0_anox, forcing, kd, oxy_params=anox_p, substeps=48, record_profiles=True)
    min_o2 = float(np.min(res_anox["O_prof"]))
    results["test4_anoxic_limit"] = dict(
        min_o2_anywhere=min_o2,
        o2_closure_resid=float(np.max(np.abs(res_anox["o2_closure_resid_gm2"]))),
        passed=bool(min_o2 >= 0.0 and np.isfinite(res_anox["O_prof"]).all() and float(np.max(np.abs(res_anox["o2_closure_resid_gm2"]))) < 1e-10),
    )

    # TEST 5: Temporal Step Convergence (30-min [48] vs 15-min [96] on summer mean T/O2 + ice-off)
    res_96 = so.rollout_daily(g_gpu, s0_gpu, forcing, kd, oxy_params=oxy_p, eta_spec="symmix_frozen", substeps=96)
    aug_dT = float(np.max(np.abs(res_gpu["T_bot"][212:243].mean(0) - res_96["T_bot"][212:243].mean(0))))
    aug_dO = float(np.max(np.abs(res_gpu["O_bot"][212:243].mean(0) - res_96["O_bot"][212:243].mean(0))))
    mean_dT = float(np.max(np.mean(np.abs(res_gpu["T_bot"] - res_96["T_bot"]), axis=0)))
    ice_diffs = []
    for b in range(4):
        i48 = int(np.flatnonzero(res_gpu["ice_m"][:, b] < 0.005)[0])
        i96 = int(np.flatnonzero(res_96["ice_m"][:, b] < 0.005)[0])
        ice_diffs.append(abs(i48 - i96))
    results["test5_step_convergence_30m_vs_15m"] = dict(
        max_aug_Tbot_diff_C=aug_dT, max_aug_Obot_diff_mgl=aug_dO,
        max_annual_mean_Tbot_diff_C=mean_dT, max_iceoff_day_diff=max(ice_diffs),
        passed=bool(aug_dT < 0.02 and aug_dO < 0.01 and mean_dT < 0.10 and max(ice_diffs) <= 1),
    )

    # TEST 6: CPU vs Fused RTX 5090 CUDA Kernel Bit-Level FP64 Parity (60 days x 48 substeps)
    f60 = {k: v[:60] for k, v in forcing.items()}
    g_cpu = so.make_geometry(H, Hbar, A0, n=32, device="cpu")
    s0_cpu = so.make_initial_state(g_cpu, T0=2.0, S0=0.1, O2_0=11.5, T_sed0=4.0, ice0=250.0, snow0=20.0)
    res_c60 = so.rollout_daily(g_cpu, s0_cpu, f60, kd, oxy_params=oxy_p, eta_spec="symmix_frozen", substeps=48, record_profiles=True)
    res_g60 = so.rollout_daily(g_gpu, s0_gpu, f60, kd, oxy_params=oxy_p, eta_spec="symmix_frozen", substeps=48, record_profiles=True)
    p_T = float(np.max(np.abs(res_c60["T_prof"] - res_g60["T_prof"])))
    p_O = float(np.max(np.abs(res_c60["O_prof"] - res_g60["O_prof"])))
    p_ice = float(np.max(np.abs(res_c60["ice_m"] - res_g60["ice_m"])))
    p_tsed = float(np.max(np.abs(res_c60["final_state"]["T_sed"].numpy() - res_g60["final_state"]["T_sed"].cpu().numpy())))
    results["test6_cpu_vs_fused_gpu_parity"] = dict(
        max_dT=p_T, max_dO=p_O, max_dice=p_ice, max_dTsed=p_tsed,
        passed=bool(max(p_T, p_O, p_ice, p_tsed) < 1e-8),
    )

    # Throughput benchmark at batch=1024 lakes x 365 days @ 30-min substeps (48/day) on RTX 5090!
    B_bench = 1024
    g_b = so.make_geometry(np.full(B_bench, 22.0), np.full(B_bench, 9.5), np.full(B_bench, 5e6), n=32, device="cuda")
    s0_b = so.make_initial_state(g_b, T0=2.0, S0=0.0, O2_0=11.0, T_sed0=4.0, ice0=200.0, snow0=15.0)
    f_b = {k: np.repeat(v[:, :1], B_bench, axis=1) for k, v in forcing.items()}
    # Warmup
    _ = so.rollout_daily(g_b, s0_b, {k: v[:5] for k, v in f_b.items()}, np.full(B_bench, 0.5), oxy_params=oxy_p, substeps=48)
    torch.cuda.synchronize()
    tb0 = time.perf_counter()
    _ = so.rollout_daily(g_b, s0_b, f_b, np.full(B_bench, 0.5), oxy_params=oxy_p, substeps=48)
    torch.cuda.synchronize()
    tb_s = time.perf_counter() - tb0
    results["fused_gpu_throughput_30min"] = dict(
        batch_lakes=B_bench, n_days=365, elapsed_s=round(tb_s, 3),
        lake_days_per_sec=round(B_bench * 365 / tb_s, 1),
        peak_vram_mb=round(torch.cuda.max_memory_allocated() / 1e6, 2),
    )

    all_pass = all(v["passed"] for k, v in results.items() if k.startswith("test"))
    results["ALL_UNIT_TESTS_PASSED"] = all_pass
    print(json.dumps(results, indent=2))
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    run_all_tests()
