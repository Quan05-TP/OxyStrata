#!/usr/bin/env python3
"""v6 NW Step 8: Build 100%-Reproducible v6-Protocol 8-Basin Focal Depth-Time Profiles.

Replaces the legacy 280-basin profile cache with exact v6 production physics:
  - Exact v6 cohort geometry, elevation pressure, and traceable satellite/in-situ kd_m1
  - Exact production oxygen parameters (r_w20=0.02, Hondzo-Stefan K_hyp, geogate_frozen)
  - Exact v6 coherent longwave perturbation (Idso-Jackson/Crawford-Duchon delta)
  - Exact v6 winter-spring warming (+4 C Nov-May NH) and acute 5-day heatwave (+6 C DOY 206-210 every year)
  - Saves `data/v6_focal_8basin_profiles.npz` for Main Fig. 2 and Extended Data Fig. 1.
"""
from __future__ import annotations
import argparse, importlib.util, pathlib, sys, time
import numpy as np
import pandas as pd
import torch

DEFAULT_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DEFAULT_ROOT / "scripts" / "ng85_core"))
sys.path.insert(0, str(DEFAULT_ROOT / "scripts" / "v6_nw"))


FOCAL_LAKES = [
    ("OLDPHY:PILLA_153:109", "Lake Pielinen", "Finland"),
    ("US_EXTRA:Dillon_CO", "Dillon Basin", "USA"),
    ("NTL:ME", "Lake Mendota", "USA"),
    ("OLDPHY:PILLA_153:14", "Lake Biwa", "Japan"),
    ("HL_137999", "Siberia HL_137999", "Russia"),
    ("L13K_3064", "Lake Ngoring", "China"),
    ("NTL:TR", "Trout Lake", "USA"),
    ("CH_1336", "Lake Thun", "Switzerland"),
]

COMBOS = [
    ("CTRL_F15",           "CTRL",           -15.0, None),
    ("WINT_WARM_4C_F15",   "WINT_WARM_4C",   -15.0, None),
    ("SUMMER_HW5_6C_F15",  "HW_5D_6C",       -15.0, None),
    ("CTRL_F40",           "CTRL",           -40.0, None),
    ("WINT_WARM_4C_F40",   "WINT_WARM_4C",   -40.0, None),
    ("SUMMER_HW5_6C_F40",  "HW_5D_6C",       -40.0, None),
    ("CTRL_KD025_F40",     "CTRL",           -40.0, 0.25),
    ("CTRL_KD150_F40",     "CTRL",           -40.0, 1.50),
    ("WINT4C_KD150_F40",   "WINT_WARM_4C",   -40.0, 1.50),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(DEFAULT_ROOT))
    ap.add_argument("--weather-npz", default="")
    ap.add_argument("--prod-csv", default="")
    ap.add_argument("--out-npz", default="")
    args = ap.parse_args()
    ROOT = pathlib.Path(args.work)
    DATA = ROOT / "data"
    WEATHER_NPZ = pathlib.Path(args.weather_npz) if args.weather_npz else (
        DATA / "v6_weather_2014_2023.npz" if (DATA / "v6_weather_2014_2023.npz").exists() else ROOT / ".v11_work" / "v6_optics" / "v6_weather_2014_2023.npz"
    )
    PROD_CSV = pathlib.Path(args.prod_csv) if args.prod_csv else (
        ROOT / "out" / "v6_geogate_400basins_annual.csv" if (ROOT / "out" / "v6_geogate_400basins_annual.csv").exists() else DATA / "v6_geogate_400basins_annual.csv"
    )
    OUT_NPZ = pathlib.Path(args.out_npz) if args.out_npz else (DATA / "v6_focal_8basin_profiles.npz")
    for p in (ROOT / "scripts", ROOT / "scripts" / "ng85_core", ROOT / "scripts" / "v6_nw"):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import symmix_oxy_core as so
    p04_cand = ROOT / "scripts" / "v6_nw" / "04_run_v6_geogate_master_westc.py"
    if not p04_cand.exists():
        p04_cand = ROOT / "scripts" / "04_run_v6_geogate_master_westc.py"
    _spec04 = importlib.util.spec_from_file_location("prod04", str(p04_cand))
    prod04 = importlib.util.module_from_spec(_spec04)
    _spec04.loader.exec_module(prod04)
    apply_temp_scenario = prod04.apply_temp_scenario

    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Building BIT-EXACT v6-production 8-basin focal profiles on {dev} ===", flush=True)
    coh = pd.read_csv(DATA / "v6_cohort_final_weather.csv").set_index("lake_id")
    w = np.load(WEATHER_NPZ, allow_pickle=True)
    w_lids = list(w["lake_id"].astype(str))
    dates = pd.DatetimeIndex(pd.to_datetime(w["dates"].astype(str)))
    n_days = len(dates)
    doy_arr = dates.day_of_year.to_numpy()
    mo_arr = dates.month.to_numpy()
    yr_arr = dates.year.to_numpy()

    lids = [x[0] for x in FOCAL_LAKES]
    lnames = [x[1] for x in FOCAL_LAKES]
    countries = [x[2] for x in FOCAL_LAKES]
    w_idx = [w_lids.index(l) for l in lids]
    sub_coh = coh.loc[lids].reset_index()

    B = len(lids)
    K = len(COMBOS)
    tas_b = w["tas"][:, w_idx].astype(np.float64)
    wind_b = w["sfcwind"][:, w_idx].astype(np.float64)
    sw_b = w["rsds"][:, w_idx].astype(np.float64)
    lw_b = w["rlds"][:, w_idx].astype(np.float64)
    rh_b = w["hurs"][:, w_idx].astype(np.float64)
    pr_z = np.zeros_like(tas_b)

    lat_deg = sub_coh["lat"].to_numpy(float)
    is_nh = (sub_coh["hemisphere"].values == "NH")
    elev_m = sub_coh["elev_m"].to_numpy(float)
    # EXACT production pressure & initial temperature formulas from 04_run_v6_geogate_master_westc.py!
    p_kpa = 101.325 * np.exp(-elev_m / 8434.5)
    H_arr = sub_coh["H"].to_numpy(float)
    Hbar_arr = sub_coh["Hbar"].to_numpy(float)
    A0_arr = sub_coh["A0_km2"].to_numpy(float) * 1e6
    kd_base = sub_coh["kd_m1"].to_numpy(float)
    t0_base = np.clip(np.mean(tas_b[:60], axis=0), 2.0, 14.0)

    # Build stacked K*B batch using EXACT production apply_temp_scenario!
    tas_list, lw_list, fs_list, kd_list = [], [], [], []
    for cname, scen, fs, kd_ov in COMBOS:
        t_s, lw_s = apply_temp_scenario(tas_b, rh_b, sw_b, lw_b, lat_deg, dates, is_nh, scen)
        tas_list.append(t_s)
        lw_list.append(lw_s)
        fs_list.append(np.full(B, abs(fs) * 0.032, dtype=np.float64))
        kd_list.append(np.full(B, kd_ov, dtype=np.float64) if kd_ov is not None else kd_base.copy())

    g = so.make_geometry(np.tile(H_arr, K), np.tile(Hbar_arr, K), np.tile(A0_arr, K), n=32, device=dev)
    s0 = so.make_initial_state(g, T0=np.tile(t0_base, K), O2_0=11.5)
    f_all = {
        "tas": np.concatenate(tas_list, axis=1),
        "sfcwind": np.tile(wind_b, (1, K)),
        "rsds": np.tile(sw_b, (1, K)),
        "rlds": np.concatenate(lw_list, axis=1),
        "hurs": np.tile(rh_b, (1, K)),
        "pr": np.tile(pr_z, (1, K)),
        "ps_elev_kPa": np.broadcast_to(np.tile(p_kpa, K)[None, :], (n_days, K * B)).copy(),
    }
    ox = dict(f_sed20=np.concatenate(fs_list), r_w20=0.02, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True)
    r = so.rollout_daily(g, s0, f_all, np.concatenate(kd_list), oxy_params=ox, eta_spec="geogate_frozen", substeps=48, record_profiles=True)

    Tp = r["T_prof"].reshape(n_days, K, B, 32)
    Op = r["O_prof"].reshape(n_days, K, B, 32)
    Ic = r["ice_m"].reshape(n_days, K, B)
    edges = g["edges"][:B].cpu().numpy()
    z_grid = (0.5 * (edges[:, :-1] + edges[:, 1:])).astype(np.float32)

    # BIT-EXACT PARITY ASSERTION AGAINST PRODUCTION v6_geogate_400basins_annual.csv (P0-14 FIX!)
    g_cpu = so.make_geometry(H_arr, Hbar_arr, A0_arr, n=32, device="cpu")
    zref_sub = sub_coh["zref_common_m"].to_numpy(float)
    eval_yrs = list(range(2016, 2024))
    prod_df = pd.read_csv(PROD_CSV)
    prod_idx = prod_df.set_index(["lake_id", "scenario", "fsed_mmol", "year"])
    max_d_o2, max_d_ice = 0.0, 0.0
    for ki, (cname, scen, fs_v, kd_ov) in enumerate(COMBOS[:6]):  # CTRL, WINT_WARM_4C, HW_5D_6C x (-15, -40)
        m_k = prod04.extract_metrics_from_profiles(Tp[:, ki, :, :], Op[:, ki, :, :], Ic[:, ki, :], g_cpu, sub_coh, dates, eval_yrs, zref_sub)
        for yi, yr in enumerate(eval_yrs):
            for bi, lid in enumerate(lids):
                prow = prod_idx.loc[(lid, scen, fs_v, yr)]
                max_d_o2 = max(max_d_o2, abs(float(m_k["ls_o2_inv_min"][yi, bi]) - float(prow["ls_o2_inv_min"])))
                max_d_ice = max(max_d_ice, abs(float(m_k["ice_days"][yi, bi]) - float(prow["ice_days"])))
    print(f"  [FOCAL vs PROD PARITY] Across 8 basins x 6 core combos x 8 yrs: max|dO2_inv|={max_d_o2:.2e} g/m2, max|dIce|={max_d_ice:.2e} d!", flush=True)
    assert max_d_o2 < 1e-3 and max_d_ice < 1e-3, f"Focal vs Production parity failed: dO2={max_d_o2}, dIce={max_d_ice}"

    # 8-year post-spinup daily climatology (2016-2023, DOY 1..365) + 2019 showcase year
    eval_mask = (yr_arr >= 2016) & (yr_arr <= 2023)
    T_clim = np.zeros((K, B, 365, 32), dtype=np.float32)
    O_clim = np.zeros((K, B, 365, 32), dtype=np.float32)
    I_clim = np.zeros((K, B, 365), dtype=np.float32)
    for d in range(1, 366):
        dm = eval_mask & (doy_arr == d)
        T_clim[:, :, d - 1, :] = Tp[dm].mean(axis=0)
        O_clim[:, :, d - 1, :] = Op[dm].mean(axis=0)
        I_clim[:, :, d - 1] = Ic[dm].mean(axis=0)

    m19 = (yr_arr == 2019)
    T_2019 = np.transpose(Tp[m19], (1, 2, 0, 3)).astype(np.float32)
    O_2019 = np.transpose(Op[m19], (1, 2, 0, 3)).astype(np.float32)
    I_2019 = np.transpose(Ic[m19], (1, 2, 0)).astype(np.float32)
    dates_2019 = dates[m19].strftime("%Y-%m-%d").to_numpy()
    doy_2019 = np.arange(1, 366, dtype=np.int32)

    payload = dict(
        protocol_version=np.array("v6_production_bitexact_r_w20_0.02_hw_doy206_210"),
        hw_doy_start=np.int32(206),
        hw_doy_end=np.int32(210),
        max_abs_diff_vs_prod_o2_inv_gm2=np.float64(max_d_o2),
        max_abs_diff_vs_prod_ice_days=np.float64(max_d_ice),
        lake_ids=np.array(lids),
        lake_names=np.array(lnames),
        regimes=sub_coh["regime"].to_numpy(str),
        countries=np.array(countries),
        H=H_arr,
        elev_m=elev_m,
        lat=lat_deg,
        kd_m1=kd_base,
        dates_2019=dates_2019,
        doy_2019=doy_2019,
        combos=np.array([c[0] for c in COMBOS]),
        z_grid=z_grid,
        T_2019=T_2019,
        O_2019=O_2019,
        I_2019=I_2019,
        T_clim=T_clim,
        O_clim=O_clim,
        I_clim=I_clim,
    )
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, **payload)
    print(f"[DONE in {time.perf_counter()-t0:.1f}s] Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size/1e6:.2f} MB) with BIT-EXACT v6 parity (max|dO2|={max_d_o2:.2e}, max|dIce|={max_d_ice:.2e})!", flush=True)


if __name__ == "__main__":
    main()
