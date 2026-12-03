#!/usr/bin/env python3
"""Phase 3 — Model 1: Unified Coupled SymMix-Oxy (32-layer FP64 Fused CUDA @ 30-min substeps)
150-Lake Global Cross-Regime Causal Matrix.

Runs the EXACT SAME 150 real lakes, EXACT SAME 2014-2023 shared MERRA-2/CERES forcing bundle,
EXACT SAME 7 strictly temperature-only climate scenarios, and EXACT SAME 3 stoichiometric benthic
demand levels (F_sed20 = 0.48, 1.28, 2.56 g O2 m^-2 d^-1 == -15, -40, -80 mmol O2 m^-2 d^-1)
as independent Simstrat v3.05 + AED2 (and identical thermal scenarios as GLM v3.05)!

Also exports:
  - phase3_symmix_oxy_150lakes_annual.csv    (all 150 lakes x 13 runs x 8 eval years)
  - phase3_symmix_oxy_closure.json           (exact 30-min FP64 enthalpy & O2 mass residuals)
  - phase3_symmix_oxy_focal_daily.csv        (dense 365-day focal lake trajectories for Fig. 1 & 3!)
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path("/root/autodl-tmp/oxystrata_ng85")
P3 = ROOT / "phase3_matrix"
sys.path.insert(0, str(ROOT / "src"))
import symmix_oxy_core as so


def clearsky_sw_wm2(lat_deg, doy_arr):
    lat = np.radians(lat_deg)
    decl = np.radians(23.45 * np.sin(2.0 * np.pi * (284.0 + doy_arr) / 365.0))
    cos_ws = np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0)
    ws = np.arccos(cos_ws)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy_arr / 365.0)
    I0 = 1361.0 * dr / np.pi * (ws * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(ws))
    return np.maximum(0.75 * I0, 10.0)


def compute_rlds(lat, t, sw, rh, doy_arr):
    ics = clearsky_sw_wm2(lat, doy_arr)
    cld = np.clip(1.12 - sw / ics, 0.10, 0.90)
    ea = (rh / 100.0) * 6.112 * np.exp(17.67 * t / (t + 243.5))
    tk = t + 273.15
    eps_eff = np.clip(1.24 * (ea / tk) ** (1.0 / 7.0) * (1.0 - cld) + cld, 0.5, 1.0)
    return eps_eff * 5.670374e-8 * (tk ** 4)


def apply_scenario_temp(t_base, dates, hemi, scen, base_iceoff_doy=None):
    t = t_base.copy()
    doy = dates.dayofyear.to_numpy()
    yrs = dates.year.to_numpy()
    mons = dates.month.to_numpy()
    if scen == "CTRL":
        return t
    if scen in ("WINT_WARM_2C", "WINT_WARM_4C"):
        amp = 2.0 if scen == "WINT_WARM_2C" else 4.0
        wmask = np.isin(mons, [11, 12, 1, 2, 3, 4, 5]) if hemi == "NH" else np.isin(mons, [5, 6, 7, 8, 9, 10, 11])
        t[wmask] += amp
        return t
    if scen == "SPRING_PULSE_14D":
        # Isolated single-year 2019 (+4C, 14 d) after 5 full unperturbed years (2014-2018) -> ZERO multi-year carryover!
        c_doy = int(round(base_iceoff_doy)) if (base_iceoff_doy is not None and np.isfinite(base_iceoff_doy)) else (105 if hemi == "NH" else 285)
        d0 = max(1, c_doy - 7)
        d1 = min(365, d0 + 13)
        mask = (yrs == 2019) & (doy >= d0) & (doy <= d1)
        t[mask] += 4.0
        return t
    if scen == "SUMMER_PULSE_14D":
        d0, d1 = (201, 214) if hemi == "NH" else (20, 33)
        mask = (yrs == 2019) & (doy >= d0) & (doy <= d1)
        t[mask] += 4.0
        return t
    if scen in ("SUMMER_HW5_4C", "SUMMER_HW5_6C"):
        amp = 4.0 if scen == "SUMMER_HW5_4C" else 6.0
        # Isolated single-year 2019 5-day extreme summer heatwave (Aug 1-5 NH / Feb 1-5 SH) -> ZERO prior-year ice carryover!
        d0, d1 = (213, 217) if hemi == "NH" else (32, 36)
        mask = (yrs == 2019) & (doy >= d0) & (doy <= d1)
        t[mask] += amp
        return t
    raise ValueError(f"Unknown scenario {scen}")


def hypso_vol_over_a0_depth(z0, z1, H, Hbar):
    """Exact analytical volume/A0 between depths z0 and z1 (0=surface, H=bed)."""
    p = max(H / Hbar - 1.0, 0.0)
    r0 = np.clip(1.0 - np.clip(z0, 0.0, H) / H, 0.0, 1.0)
    r1 = np.clip(1.0 - np.clip(z1, 0.0, H) / H, 0.0, 1.0)
    return (H / (p + 1.0)) * (r0 ** (p + 1.0) - r1 ** (p + 1.0))


def extract_lake_run_metrics(lake_row, dates, T_p, O_p, ice_m, z_col, edges_col, scen, fsed_mmol, fixed_zref):
    hemi = str(lake_row["hemisphere"])
    H = float(lake_row["H"])
    Hbar = float(lake_row["Hbar"])
    yrs = dates.year.to_numpy()
    doy = dates.dayofyear.to_numpy()
    zref_eff = fixed_zref if fixed_zref < H - 1e-6 else 0.5 * H
    va_hyp = hypso_vol_over_a0_depth(np.maximum(edges_col[:-1], zref_eff), np.maximum(edges_col[1:], zref_eff), H, Hbar)
    bot_m = z_col >= max(z_col[-1] - 2.0, 0.78 * z_col[-1])

    t_surf = T_p[:, 0]
    t_bot = np.mean(T_p[:, bot_m], axis=1)
    do_bot = np.mean(O_p[:, bot_m], axis=1)
    qh = 4.184 * np.sum((T_p - 4.0) * va_hyp[None, :], axis=1)
    o2_inv = np.sum(O_p * va_hyp[None, :], axis=1)

    n_days = len(dates)
    z_t17 = np.empty(n_days); z_t20 = np.empty(n_days); z_do2 = np.empty(n_days)
    for k in range(n_days):
        tk = T_p[k]; ok = O_p[k]
        for thr, arr in ((17.0, z_t17), (20.0, z_t20)):
            if tk[0] <= thr: arr[k] = 0.0
            elif tk[-1] >= thr: arr[k] = H
            else:
                jc = int(np.flatnonzero(tk <= thr)[0])
                arr[k] = float(z_col[jc - 1] + (z_col[jc] - z_col[jc - 1]) * (tk[jc - 1] - thr) / max(tk[jc - 1] - tk[jc], 1e-9))
        ok_o = np.flatnonzero(ok >= 2.0)
        z_do2[k] = float(z_col[ok_o[-1]]) if len(ok_o) else 0.0
    h17_oxy = np.maximum(0.0, z_do2 - z_t17)

    yr_rows = []
    io_list = []
    for yr in range(2016, 2024):
        ym = yrs == yr
        if hemi == "NH":
            sp_ice_m = ym & (doy <= 245)
            ls_m = ym & (dates >= pd.Timestamp(f"{yr}-07-15")) & (dates <= pd.Timestamp(f"{yr}-09-15"))
            hw_m = ym & (dates >= pd.Timestamp(f"{yr}-08-01")) & (dates <= pd.Timestamp(f"{yr}-08-10"))
            ons_m = ym & (dates >= pd.Timestamp(f"{yr}-05-15")) & (dates <= pd.Timestamp(f"{yr}-09-30"))
            iced = doy[sp_ice_m][ice_m[sp_ice_m] >= 0.01]
            open_summer = np.any(ice_m[ym & (doy >= 150) & (doy <= 245)] < 0.01)
            io = float(iced[-1] + 1) if (len(iced) and open_summer) else np.nan
            sp_doy_t = int(min(io + 14, 250)) if np.isfinite(io) else 115
            sp_idx = np.flatnonzero(ym & (doy == sp_doy_t))
        else:
            ym_prev = yrs == (yr - 1)
            sp_ice_m = ym_prev & (doy >= 150) & (doy <= 360)
            ls_m = ym & (dates >= pd.Timestamp(f"{yr}-01-15")) & (dates <= pd.Timestamp(f"{yr}-03-15"))
            hw_m = ym & (dates >= pd.Timestamp(f"{yr}-02-01")) & (dates <= pd.Timestamp(f"{yr}-02-10"))
            ons_m = (dates >= pd.Timestamp(f"{yr-1}-11-15")) & (dates <= pd.Timestamp(f"{yr}-03-31"))
            iced = doy[sp_ice_m][ice_m[sp_ice_m] >= 0.01]
            open_summer = np.any(ice_m[ym_prev & (doy >= 270) & (doy <= 360)] < 0.01)
            io = float(iced[-1] + 1) if (len(iced) and open_summer) else np.nan
            sp_doy_t = int(min(io + 14, 355)) if np.isfinite(io) else 295
            sp_idx = np.flatnonzero(ym_prev & (doy == sp_doy_t))
        if np.isfinite(io):
            io_list.append(io)
        sp_inv = float(o2_inv[sp_idx[0]]) if len(sp_idx) else np.nan
        sp_do = float(do_bot[sp_idx[0]]) if len(sp_idx) else np.nan
        ls_inv_min = float(np.min(o2_inv[ls_m]))
        ls_inv_mean = float(np.mean(o2_inv[ls_m]))
        anox_hits = doy[ons_m][do_bot[ons_m] < 1.0]
        yr_rows.append({
            "lake_id": lake_row["lake_id"], "regime": lake_row["regime"], "scenario": scen,
            "fsed_mmol": float(fsed_mmol), "year": yr, "zref_m": round(fixed_zref, 3),
            "iceoff_doy": io, "ice_days": int(np.sum(ice_m[ym] >= 0.01)),
            "spring_o2_inv_gm2": sp_inv, "spring_do_bot": sp_do,
            "isol_drawdown_gm2": float(sp_inv - ls_inv_min) if np.isfinite(sp_inv) else np.nan,
            "ls_t_surf": float(np.mean(t_surf[ls_m])), "ls_t_bot": float(np.mean(t_bot[ls_m])),
            "ls_qh_mjm2": float(np.mean(qh[ls_m])),
            "ls_do_bot_mean": float(np.mean(do_bot[ls_m])), "ls_do_bot_min": float(np.min(do_bot[ls_m])),
            "ls_o2_inv_mean": ls_inv_mean, "ls_o2_inv_min": ls_inv_min,
            "ls_z_t17": float(np.mean(z_t17[ls_m])), "ls_z_t20": float(np.mean(z_t20[ls_m])),
            "ls_h17_oxy": float(np.mean(h17_oxy[ls_m])),
            "first_anox_doy": float(anox_hits[0]) if len(anox_hits) else np.nan,
            "anox_days": int(np.sum(do_bot[ym] < 1.0)),
            "hw10_t_surf": float(np.mean(t_surf[hw_m])), "hw10_t_bot": float(np.mean(t_bot[hw_m])),
            "hw10_do_bot": float(np.mean(do_bot[hw_m])),
            "hw10_z_t17": float(np.mean(z_t17[hw_m])), "hw10_h17_oxy": float(np.mean(h17_oxy[hw_m])),
        })
    return yr_rows, (float(np.median(io_list)) if io_list else np.nan)


def main():
    t0 = time.perf_counter()
    coh = pd.read_csv(P3 / "cohort_150lakes_ng85.csv")
    wz = np.load(P3 / "phase3_weather_150lakes_2014_2023.npz", allow_pickle=True)
    dates = pd.to_datetime(wz["dates"])
    n_days = len(dates)
    doy_f = dates.dayofyear.to_numpy(float)
    yrs = dates.year.to_numpy()
    mons = dates.month.to_numpy()
    tas_all = wz["tas"].astype(np.float64)
    wind_all = wz["wind"].astype(np.float64)
    sw_all = wz["sw"].astype(np.float64)
    rh_all = wz["rh"].astype(np.float64)
    n_lakes = len(coh)

    # Pass 1: CTRL @ Fsed=-40 mmol/m2/d (1.28 g/m2/d) across all 150 lakes to determine fixed_zref & base_iceoff!
    H_v = coh["H"].to_numpy(float)
    Hb_v = coh["Hbar"].to_numpy(float)
    A0_v = coh["A0_km2"].to_numpy(float) * 1e6
    kd_v = coh["kd_m1"].to_numpy(float)
    elev_v = coh["elev_m"].to_numpy(float)
    lat_v = coh["lat"].to_numpy(float)
    pk_v = 101.325 * (1.0 - 2.25577e-5 * np.maximum(elev_v, 0.0)) ** 5.25588

    rlds_ctrl = np.empty_like(tas_all)
    for j in range(n_lakes):
        rlds_ctrl[:, j] = compute_rlds(lat_v[j], tas_all[:, j], sw_all[:, j], rh_all[:, j], doy_f)

    g1 = so.make_geometry(H_v, Hb_v, A0_v, n=32, device="cuda")
    t0_v = np.where(coh["t_wint_C"].to_numpy(float) > 1.0, np.clip(coh["t_ann_C"].to_numpy(float), 4.0, 24.0), 3.5)
    s1 = so.make_initial_state(g1, T0=t0_v, S0=0.0, O2_0=11.5, T_sed0=t0_v + 0.5, ice0=0.0, snow0=0.0)
    oxy_p1 = dict(f_sed20=1.28, r_w20=0.02, p_max20=0.0, k_hyp=5e-7, sed_active=True, reaer_scale=1.0, wind_scale=1.0)
    f1 = dict(
        tas=tas_all, sfcwind=wind_all, rsds=sw_all, rlds=rlds_ctrl, hurs=rh_all,
        pr=np.zeros((n_days, n_lakes)), ps_elev_kPa=np.repeat(pk_v[None, :], n_days, axis=0),
    )
    print(f"[Phase 3 SymMix-Oxy] Pass 1 (CTRL, B={n_lakes}, {n_days} d) on RTX 5090...")
    res1 = so.rollout_daily(g1, s1, f1, kd_v, oxy_params=oxy_p1, eta_spec="symmix_frozen", substeps=48, record_profiles=True)
    e_res1 = float(np.max(np.abs(res1["enthalpy_closure_resid_mjm2"])))
    o_res1 = float(np.max(np.abs(res1["o2_closure_resid_gm2"])))
    print(f"  [Pass 1 OK] {time.perf_counter()-t0:.1f}s | max|dE|={e_res1:.2e} MJ/m2, max|dO|={o_res1:.2e} g/m2")

    z_all = g1["z"].cpu().numpy()
    edges_all = g1["edges"].cpu().numpy()
    # Frozen pre-outcome common zref_common_m shared identically across SymMix-Oxy, Simstrat+AED2, and GLM v3.05!
    zref_v = coh["zref_common_m"].to_numpy(float)
    io_v = np.full(n_lakes, np.nan)
    all_rows = []
    for j in range(n_lakes):
        zc = z_all[j]
        rows_j, med_io = extract_lake_run_metrics(
            coh.iloc[j], dates, res1["T_prof"][:, j, :], res1["O_prof"][:, j, :], res1["ice_m"][:, j],
            zc, edges_all[j], "CTRL", -40.0, zref_v[j]
        )
        io_v[j] = med_io
        all_rows.extend(rows_j)
    del res1, g1, s1, f1
    torch.cuda.empty_cache()

    # Pass 2: ALL 12 remaining (scenario, fsed_mmol) combinations x 150 lakes = B=1800 in ONE RTX 5090 shot!
    combos = [
        ("WINT_WARM_2C", -40.0), ("WINT_WARM_4C", -40.0),
        ("SPRING_PULSE_14D", -40.0), ("SUMMER_PULSE_14D", -40.0),
        ("SUMMER_HW5_4C", -40.0), ("SUMMER_HW5_6C", -40.0),
        ("CTRL", -15.0), ("WINT_WARM_4C", -15.0), ("SUMMER_HW5_6C", -15.0),
        ("CTRL", -80.0), ("WINT_WARM_4C", -80.0), ("SUMMER_HW5_6C", -80.0),
    ]
    C = len(combos)
    B = n_lakes * C
    H_b, Hb_b, A0_b, kd_b, fsed_b = [np.empty(B) for _ in range(5)]
    tas_b = np.empty((n_days, B)); wind_b = np.empty((n_days, B))
    sw_b = np.empty((n_days, B)); rlds_b = np.empty((n_days, B))
    rh_b = np.empty((n_days, B)); pk_b = np.empty((n_days, B))

    for ci, (sc, fs_mm) in enumerate(combos):
        fs_gm2d = abs(fs_mm) * 0.032  # exact stoichiometry: mmol O2 m^-2 d^-1 -> g O2 m^-2 d^-1
        for j in range(n_lakes):
            b = ci * n_lakes + j
            hemi = str(coh["hemisphere"].iloc[j])
            H_b[b] = H_v[j]; Hb_b[b] = Hb_v[j]; A0_b[b] = A0_v[j]; kd_b[b] = kd_v[j]; fsed_b[b] = fs_gm2d
            tp = apply_scenario_temp(tas_all[:, j], dates, hemi, sc, base_iceoff_doy=io_v[j])
            tas_b[:, b] = tp
            wind_b[:, b] = wind_all[:, j]
            sw_b[:, b] = sw_all[:, j]
            rh_b[:, b] = rh_all[:, j]
            rlds_b[:, b] = compute_rlds(lat_v[j], tp, sw_all[:, j], rh_all[:, j], doy_f)
            pk_b[:, b] = pk_v[j]

    t2 = time.perf_counter()
    print(f"[Phase 3 SymMix-Oxy] Pass 2 (12 scenarios/trophic runs x 150 lakes -> B={B}, {n_days} d) on RTX 5090...")
    g2 = so.make_geometry(H_b, Hb_b, A0_b, n=32, device="cuda")
    t0_b = np.tile(t0_v, C)
    s2 = so.make_initial_state(g2, T0=t0_b, S0=0.0, O2_0=11.5, T_sed0=t0_b + 0.5, ice0=0.0, snow0=0.0)
    oxy_p2 = dict(f_sed20=fsed_b, r_w20=0.02, p_max20=0.0, k_hyp=5e-7, sed_active=True, reaer_scale=1.0, wind_scale=1.0)
    f2 = dict(tas=tas_b, sfcwind=wind_b, rsds=sw_b, rlds=rlds_b, hurs=rh_b, pr=np.zeros((n_days, B)), ps_elev_kPa=pk_b)
    res2 = so.rollout_daily(g2, s2, f2, kd_b, oxy_params=oxy_p2, eta_spec="symmix_frozen", substeps=48, record_profiles=True)
    e_res2 = float(np.max(np.abs(res2["enthalpy_closure_resid_mjm2"])))
    o_res2 = float(np.max(np.abs(res2["o2_closure_resid_gm2"])))
    dt2 = time.perf_counter() - t2
    print(f"  [Pass 2 OK] B={B} x {n_days} d in {dt2:.1f}s ({B*n_days/dt2:.0f} lake-d/s) | max|dE|={e_res2:.2e} MJ/m2, max|dO|={o_res2:.2e} g/m2")

    # Export dense 2019 daily trajectories for 4 focal regime lakes (for publication Fig 1 & Fig 3!)
    focal_ids = []
    for rg in ["Temperate_Boreal_Seasonal_Ice", "Arctic_Subarctic_Short_Isolation", "Marginal_Ice_Warm_Monomictic", "High_Alpine_Long_Ice"]:
        sub_r = coh[coh["regime"] == rg]
        if rg == "Temperate_Boreal_Seasonal_Ice" and "NTL:ME" in set(sub_r["lake_id"]):
            focal_ids.extend(["NTL:ME", "NTL:TR"])
        else:
            focal_ids.append(str(sub_r["lake_id"].iloc[0]))
    focal_set = set(focal_ids)
    focal_daily = []
    y2019_idx = np.flatnonzero(yrs == 2019)

    for ci, (sc, fs_mm) in enumerate(combos):
        for j in range(n_lakes):
            b = ci * n_lakes + j
            rows_jb, _ = extract_lake_run_metrics(
                coh.iloc[j], dates, res2["T_prof"][:, b, :], res2["O_prof"][:, b, :], res2["ice_m"][:, b],
                z_all[j], edges_all[j], sc, fs_mm, zref_v[j]
            )
            all_rows.extend(rows_jb)
            lid = str(coh["lake_id"].iloc[j])
            if lid in focal_set and sc in ("CTRL", "WINT_WARM_4C", "SUMMER_HW5_6C") and fs_mm in (-15.0, -40.0, -80.0):
                bot_m = z_all[j] >= max(z_all[j][-1] - 2.0, 0.78 * z_all[j][-1])
                zref_eff_j = zref_v[j] if zref_v[j] < H_v[j] - 1e-6 else 0.5 * H_v[j]
                va_hyp_j = hypso_vol_over_a0_depth(np.maximum(edges_all[j][:-1], zref_eff_j), np.maximum(edges_all[j][1:], zref_eff_j), H_v[j], Hb_v[j])
                for k in y2019_idx:
                    focal_daily.append({
                        "lake_id": lid, "lake_name": coh["lake_name"].iloc[j], "regime": coh["regime"].iloc[j],
                        "scenario": sc, "fsed_mmol": fs_mm, "date": str(dates[k].date()), "doy": int(doy_f[k]),
                        "ice_m": round(float(res2["ice_m"][k, b]), 4),
                        "t_surf": round(float(res2["T_prof"][k, b, 0]), 3),
                        "t_bot": round(float(np.mean(res2["T_prof"][k, b, bot_m])), 3),
                        "do_surf": round(float(res2["O_prof"][k, b, 0]), 3),
                        "do_bot": round(float(np.mean(res2["O_prof"][k, b, bot_m])), 3),
                        "o2_inv_gm2": round(float(np.sum(res2["O_prof"][k, b, :] * va_hyp_j)), 3),
                    })

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(P3 / "phase3_symmix_oxy_150lakes_annual.csv", index=False)
    pd.DataFrame(focal_daily).to_csv(P3 / "phase3_symmix_oxy_focal_daily.csv", index=False)
    clos = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_lakes": n_lakes, "n_scenarios_total": 13, "n_rows_annual": len(df_out),
        "max_enthalpy_resid_10yr_mjm2": float(max(e_res1, e_res2)),
        "max_o2_mass_resid_10yr_gm2": float(max(o_res1, o_res2)),
        "max_o2_mass_resid_per_yr_gm2": float(max(o_res1, o_res2) / 10.0),
        "enthalpy_gate_pass": bool(max(e_res1, e_res2) < 0.5),
        "o2_mass_gate_pass": bool(max(o_res1, o_res2) / 10.0 < 1e-9),
    }
    (P3 / "phase3_symmix_oxy_closure.json").write_text(json.dumps(clos, indent=2) + "\n", encoding="utf-8")
    print("[Phase 3 SymMix-Oxy] COMPLETE!", json.dumps(clos, indent=2))


if __name__ == "__main__":
    main()
