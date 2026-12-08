#!/usr/bin/env python3
"""Independent, 100% self-contained read-only verification of NG95 revision tables & Source Data (v5):
  - ZERO external/private imports, ZERO scipy.stats temp-file side effects (pure scipy.special betainc),
    and ZERO filesystem writes.
  - Scope (honestly bounded): performs live row-level recomputation of empirical regressions, TOST,
    BH-FDR q-values (using archived AFT P), all 900 threshold percentages, all 63 CTD RMSEs from NPZ,
    262-ly observed ice-off RMSE, 5,166-lake spatial separation, SH chronological onset ledger, and
    verifies consistency of archived v5 mechanism experiment outputs (independent substep flux closure,
    same-forcing counterfactual zero-error control, production baseline parity, and 0.000000 C thermal
    parity across BOTH GeoGate & chained Simstrat+AED2). Full PDE/GPU reruns are not executed here.
"""
from __future__ import annotations

import json
import math
import pathlib
import numpy as np
import pandas as pd
from scipy.special import betainc

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def student_t_cdf(x, df: int):
    """Exact Student-t CDF via scipy.special.betainc (zero scipy.stats read-only temp-file issue!)."""
    arr = np.asarray(x, dtype=np.float64)
    z = float(df) / (float(df) + arr * arr)
    ib = 0.5 * betainc(0.5 * df, 0.5, z)
    out = np.where(arr >= 0.0, 1.0 - ib, ib)
    return float(out) if np.ndim(x) == 0 else out


def student_t_sf(x, df: int):
    return 1.0 - student_t_cdf(x, df)


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    idx = np.argsort(pvals)
    qs = np.empty(m, dtype=np.float64)
    run_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        i = int(idx[rank_rev])
        q = min(run_min, pvals[i] * m / float(rank_rev + 1))
        run_min = q
        qs[i] = q
    return qs.tolist()


def cluster_fe_ols(df: pd.DataFrame, y_col: str, x_cols: list[str],
                   lake_col: str = "lake_id", cluster_col: str = "series_hash") -> dict:
    """Self-contained within-lake fixed-effects OLS with CR1 small-cluster t_{G-1} inference."""
    d = df.dropna(subset=[y_col, lake_col, cluster_col] + x_cols).copy()
    N = len(d)
    L = int(d[lake_col].nunique())
    K = len(x_cols)
    Y = d[y_col].to_numpy(float)
    X = d[x_cols].to_numpy(float)
    lakes = d[lake_col].to_numpy()
    Yd = np.empty_like(Y)
    Xd = np.empty_like(X)
    for lk in np.unique(lakes):
        m = lakes == lk
        Yd[m] = Y[m] - np.mean(Y[m])
        Xd[m] = X[m] - np.mean(X[m], axis=0)
    dof = N - L - K
    XtX_inv = np.linalg.inv(Xd.T @ Xd)
    beta = XtX_inv @ (Xd.T @ Yd)
    resid = Yd - Xd @ beta
    clusters = d[cluster_col].to_numpy()
    uniq_c = np.unique(clusters)
    G = len(uniq_c)
    assert G >= 2, f"Single-cluster CR1 invalid (G={G})"
    meat = np.zeros((K, K), dtype=np.float64)
    for cl in uniq_c:
        mc = clusters == cl
        sc = Xd[mc].T @ resid[mc]
        meat += np.outer(sc, sc)
    cr1 = (G / (G - 1.0)) * ((N - 1.0) / float(dof))
    V = cr1 * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(V), 1e-30))
    tval = beta / se
    pval = 2.0 * student_t_sf(np.abs(tval), df=G - 1)
    return dict(N=N, L=L, G=G, dof=dof, beta=beta, se=se, t=tval, p=pval)


def haversine_min_km(lat1: float, lon1: float, lats: np.ndarray, lons: np.ndarray) -> float:
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lats)
    dp = np.radians(lats - lat1)
    dl = np.radians(lons - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return float(np.min(2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))))


def main() -> None:
    print("=== NG95 v5 Self-Contained Read-Only Revision & Source-Data Verification ===")

    # 1. Warm pre-cast spring DO / AOU (n=248, G=10)
    wsp = pd.read_csv(DATA / "ng90_probe_warm_spring_248.csv")
    f_do = cluster_fe_ols(wsp, "do_bot", ["t_ws_precast", "decade", "doy_s", "rel_depth"])
    f_aou = cluster_fe_ols(wsp, "aou_bot", ["t_ws_precast", "decade", "doy_s", "rel_depth"])
    assert f_do["N"] == 248 and f_do["L"] == 15 and f_do["G"] == 10
    assert abs(f_do["beta"][0] - (-0.42674)) < 5e-4
    assert abs(f_aou["beta"][0] - 0.3547) < 2e-3
    print(f"  [OK 1] Warm spring CSV: N={f_do['N']}, L={f_do['L']}, G={f_do['G']}, DO={f_do['beta'][0]:+.4f} (P={f_do['p'][0]:.4g}), AOU={f_aou['beta'][0]:+.4f}")

    # 2. All-visit strongly stratified HW5 (n=3,421, G=80) + TOST
    hw = pd.read_csv(DATA / "ng90_probe_allvisit_hw3421.csv")
    f_ts = cluster_fe_ols(hw, "t_surf", ["hw5_precast_30d", "decade", "doy_s", "rel_depth"])
    f_hb = cluster_fe_ols(hw, "do_bot", ["hw5_precast_30d", "decade", "doy_s", "rel_depth"])
    assert f_hb["N"] == 3421 and f_hb["L"] == 136 and f_hb["G"] == 80
    assert abs(f_ts["beta"][0] - 0.13448) < 5e-4 and abs(f_hb["beta"][0] - (-0.00010)) < 5e-4
    tost_p02 = max(
        float(student_t_sf((f_hb["beta"][0] + 0.02) / f_hb["se"][0], df=f_hb["G"] - 1)),
        float(student_t_cdf((f_hb["beta"][0] - 0.02) / f_hb["se"][0], df=f_hb["G"] - 1)),
    )
    assert tost_p02 < 0.001
    print(f"  [OK 2] All-visit HW5 CSV: N={f_hb['N']}, L={f_hb['L']}, G={f_hb['G']}, Tsurf={f_ts['beta'][0]:+.4f}, DO={f_hb['beta'][0]:+.5f}, live TOST(±0.02) P={tost_p02:.5f}")

    # 3. Summer panel cast-count multiplicity
    su = pd.read_csv(DATA / "ng95_probe_summer_with_cast_counts.csv")
    assert len(su) == 2724 and int((su["n_summer_casts"] == 1).sum()) == 1792 and int((su["n_summer_casts"] >= 2).sum()) == 932
    print(f"  [OK 3] Summer cast-count CSV: N={len(su)}, single-cast=1792 (65.8%), multi-cast=932 (34.2%)")

    # 4. Basin-specific 19-lake exclusion ledger (261 + 19 = 280)
    ex = pd.read_csv(DATA / "ng95_audit_280_to_261_exclusions.csv")
    coh = pd.read_csv(DATA / "ng90_cohort_280lakes_global.csv")
    assert len(coh) == 261 and len(ex) == 19 and len(coh) + len(ex) == 280
    assert ex["basin_specific_reason"].nunique() == 19, "Exclusion reasons must be basin-specific!"
    print(f"  [OK 4] Cohort exclusion ledger: 261 audited + 19 basin-specific excluded = 280 candidates")

    # 5. Live recomputation of ALL 900 threshold-category percentages from raw paired deltas
    p3 = pd.read_csv(DATA / "ng90_phase3_3model_paired_deltas_280lakes.csv")
    thr = pd.read_csv(DATA / "ng95_signflip_threshold_audit.csv")
    lat_map = coh.set_index("lake_id")["lat"].to_dict()
    p3["lat"] = p3["lake_id"].map(lat_map)
    scen_filters = {
        "Low_Fsed_-15_Native": ("WINT_WARM_4C", -15),
        "Mod_Fsed_-40_Native": ("WINT_WARM_4C", -40),
        "High_Fsed_-80_Native": ("WINT_WARM_4C", -80),
        "Clear_kd025_Fsed_-40": ("WINT4C_KD025", -40),
        "Brown_kd150_Fsed_-40": ("WINT4C_KD150", -40),
    }
    taus = [("0", 1e-8), ("001", 0.01), ("005", 0.05), ("010", 0.10), ("020", 0.20)]
    n_thr_checked = 0
    max_thr_diff = 0.0
    for _, row in thr.iterrows():
        sc, fs = scen_filters[row["scenario_tag"]]
        sub = p3[(p3["model"] == row["model"]) & (p3["scenario"] == sc) & (p3["fsed_mmol"] == fs)]
        reg = row["regime"]
        if reg == "True_Arctic_ge66.56N":
            sub = sub[(sub["regime"] == "Arctic_Subarctic_Short_Isolation") & (sub["lat"] >= 66.56)]
        elif reg == "Cold_Boreal_lt66.56N":
            sub = sub[(sub["regime"] == "Arctic_Subarctic_Short_Isolation") & (sub["lat"] < 66.56)]
        else:
            sub = sub[sub["regime"] == reg]
        vals = sub["d_ls_o2_inv_min"].dropna().to_numpy(float)
        assert len(vals) == int(row["n"]), f"Count mismatch on {row['model']} {row['scenario_tag']} {reg}"
        for tag, tv in taus:
            g_pct = 100.0 * float(np.mean(vals > tv))
            n_pct = 100.0 * float(np.mean(np.abs(vals) <= tv))
            l_pct = 100.0 * float(np.mean(vals < -tv))
            for col_nm, calc in [(f"gain_gt_{tag}_pct", g_pct), (f"negl_le_{tag}_pct", n_pct), (f"loss_lt_{tag}_pct", l_pct)]:
                max_thr_diff = max(max_thr_diff, abs(calc - float(row[col_nm])))
                n_thr_checked += 1
    assert n_thr_checked == 900 and max_thr_diff < 0.11, f"Threshold check failed: {n_thr_checked}, diff={max_thr_diff}"
    print(f"  [OK 5] Live threshold audit: {n_thr_checked}/900 percentages recomputed from raw CSV (max |diff| = {max_thr_diff:.4f}%)")

    # 6. Live recomputation of ALL 7 CTD lake RMSEs directly from NPZ arrays
    ctd = pd.read_csv(DATA / "ng95_ctd_validation_7lakes_summary.csv")
    npz = np.load(DATA / "ng95_ctd_validation_7lakes_arrays.npz", allow_pickle=True)
    assert len(ctd) == 7
    max_ctd_diff = 0.0
    n_ctd_checked = 0
    for _, r in ctd.iterrows():
        k = str(r["lake_key"])
        to, oo = npz[f"{k}_T_obs"].astype(float), npz[f"{k}_O_obs"].astype(float)
        mt, mo = np.isfinite(to), np.isfinite(oo)
        pairs = [
            ("T_rmse_gg", npz[f"{k}_T_gg"], to, mt),
            ("T_rmse_gg_snow", npz[f"{k}_T_gg_snow"], to, mt),
            ("T_rmse_c0", npz[f"{k}_T_c0"], to, mt),
            ("T_rmse_ss", npz[f"{k}_T_ss"], to, mt),
            ("O2_rmse_gg_rw02", npz[f"{k}_O_gg_rw02"], oo, mo),
            ("O2_rmse_gg_rw00", npz[f"{k}_O_gg_rw00"], oo, mo),
            ("O2_rmse_gg_snow", npz[f"{k}_O_gg_snow"], oo, mo),
            ("O2_rmse_c0_rw00", npz[f"{k}_O_c0"], oo, mo),
            ("O2_rmse_ss", npz[f"{k}_O_ss"], oo, mo),
        ]
        for col, pred, obs, msk in pairs:
            calc = float(np.sqrt(np.mean((pred.astype(float)[msk] - obs[msk]) ** 2)))
            max_ctd_diff = max(max_ctd_diff, abs(calc - float(r[col])))
            n_ctd_checked += 1
    assert max_ctd_diff <= 0.011, f"CTD RMSE mismatch: {max_ctd_diff}"
    print(f"  [OK 6] Live 7-lake twin CTD audit: {n_ctd_checked}/{n_ctd_checked} T & DO RMSEs verified from raw NPZ (max |diff| = {max_ctd_diff:.4f})")

    # 7. Live verification of Phase 1 primary CR1-FE + BH-FDR q (with archived AFT P) + TOST + 262-ly observed ice-off
    p1 = pd.read_csv(DATA / "ng85_phase1_events_master.csv")
    p1_rep = json.loads((DATA / "ng85_phase1_audit_report.json").read_text(encoding="utf-8"))
    p1_pr = p1[p1["network_role"] == "temperate_boreal_primary"].copy()
    p1_pr["early10"] = -p1_pr["iceoff_doy"] / 10.0
    p1_specs = [
        ("spring_do_bot", "early10"), ("ls_qh_mjm2", "early10"), ("spring_do_sat_bot", "early10"),
        ("spring_do_csat_bot", "early10"), ("ls_t_bot", "early10"), ("ls_h17_oxy_mean", "early10"),
        ("aug_t_surf", "hw5_prev14_aug_t_obs"), ("ls_do_bot_min", "hw5_jun1_to_ls_min"),
    ]
    fits_p1 = {y: cluster_fe_ols(p1_pr, y, [x], lake_col="physical_lake_id", cluster_col="physical_lake_id") for y, x in p1_specs}
    aft_p_arch = float(p1_rep["censored_onset_mle_temperate_boreal"]["anoxia_lt1mgl_jun1_random_intercept_all_lakes"]["p_lake_cr1"])
    q_fdr = bh_fdr([float(fits_p1[y]["p"][0]) for y, _ in p1_specs] + [aft_p_arch])
    f_sp, f_qh, f_hw16 = fits_p1["spring_do_bot"], fits_p1["ls_qh_mjm2"], fits_p1["ls_do_bot_min"]
    tost16_05 = max(
        float(student_t_sf((f_hw16["beta"][0] + 0.05) / f_hw16["se"][0], df=f_hw16["G"] - 1)),
        float(student_t_cdf((f_hw16["beta"][0] - 0.05) / f_hw16["se"][0], df=f_hw16["G"] - 1)),
    )
    assert abs(f_sp["beta"][0] - 0.5171) < 2e-3 and q_fdr[0] < 0.02
    assert abs(f_qh["beta"][0] - 11.4209) < 0.01 and q_fdr[1] < 0.002
    assert q_fdr[-1] < 0.01 and tost16_05 < 0.002
    ice2b = pd.read_csv(DATA / "ng85_phase2b_zero_cal_thermal_ice.csv")
    ig = ice2b[ice2b["model"] == "GeoGate_Oxy"]
    iss = ice2b[ice2b["model"] == "Simstrat_AED2"]
    rmse_ig = float(np.sqrt(np.mean((ig["pred_iceoff_doy"] - ig["obs_iceoff_doy"]) ** 2)))
    rmse_is = float(np.sqrt(np.mean((iss["pred_iceoff_doy"] - iss["obs_iceoff_doy"]) ** 2)))
    assert abs(rmse_ig - 7.02) < 0.05 and abs(rmse_is - 7.86) < 0.05
    print(f"  [OK 7] Live Phase 1 CR1-FE & BH-FDR (Spring DO {f_sp['beta'][0]:+.3f}, q={q_fdr[0]:.4f}; Q_h {f_qh['beta'][0]:+.2f}, q={q_fdr[1]:.4f}; HW5 TOST P={tost16_05:.5f}) & 262-ly Ice-Off RMSE (GG={rmse_ig:.2f}d, SS={rmse_is:.2f}d)")

    # 8. Production-reconciled flux closure, substep same-forcing CF control, SH chronological onset ledger, & 0.0000 C reset parity
    rst = pd.read_csv(DATA / "ng95_spring_reset_261lakes.csv")
    rst_ss = pd.read_csv(DATA / "ng95_simstrat_spring_reset_40lakes.csv")
    flx = pd.read_csv(DATA / "ng95_flux_budget_261lakes.csv")
    led = pd.read_csv(DATA / "ng95_onset_fallback_ledger_261lakes.csv")
    e1 = json.loads((DATA / "ng95_exp1_spring_reset_and_flux_summary.json").read_text(encoding="utf-8"))
    assert len(rst) == 261 * 3 and len(rst_ss) == 80 and len(flx) == 261 * 2 and len(led) == 261 * 8 * 2
    # Verify chronological SH onset dates ALWAYS precede eval_year Jan 15!
    sh_led = led[led["hemisphere"] == "SH"]
    sh_dt = pd.to_datetime(sh_led["onset_date"])
    assert (sh_dt < pd.to_datetime(sh_led["eval_year"].astype(str) + "-01-15")).all(), "SH onset date occurred after Jan 14!"
    assert float(e1["max_thermal_diff_C"]) == 0.0
    assert float(e1["max_same_forcing_cf_err_gm2"]) < 1e-12
    assert float(e1["production_parity_check"]["med_abs_dO2_min_gm2"]) < 1e-6
    assert float(e1["production_parity_check"]["med_abs_dAnox_days"]) == 0.0
    assert float(e1["production_parity_check"]["max_abs_dO2_min_gm2"]) < 0.60
    assert float(rst_ss["max_abs_dT_rst_vs_placebo_C"].max()) == 0.0
    assert float(rst_ss["max_abs_dO_placebo_vs_full_ls_gm2"].median()) < 0.15
    assert float(flx["ev_closure_err_indep"].max()) < 1e-10, f"Event closure exceeded 1e-10: {flx['ev_closure_err_indep'].max()}"
    add_flux_err = float(np.max(np.abs((flx["d_sp_inv"] + flx["ev_d_fcross"] - flx["ev_d_sink_tot"]) - flx["d_ls_min"])))
    add_cf_err = float(np.max(np.abs((flx["cf_coupled_phys"] + flx["cf_coupled_arrh"] + flx["cf_coupled_inter"]) - flx["d_ls_min"])))
    assert add_flux_err < 2e-5 and add_cf_err < 2e-5, f"Additive budget mismatch: flux={add_flux_err}, cf={add_cf_err}"
    print(f"  [OK 8] Production-reconciled Exp 1: closure max={flx['ev_closure_err_indep'].max():.2e}, same-forcing CF err={e1['max_same_forcing_cf_err_gm2']:.2e}, SH onset ledger (4,176 rows) valid, Simstrat 0.0000 C rst-vs-placebo (med |dO| vs full = {rst_ss['max_abs_dO_placebo_vs_full_ls_gm2'].median():.4f} g/m2)!")

    # 9. Live spatial zero-overlap check from 5,166-lake train_eligible manifest & G=1 guard
    tr = pd.read_csv(DATA / "ng95_geogate_eta_train_eligible_5166lakes.csv")
    assert len(tr) == 5166 and int((tr["continent"] == "Europe").sum()) == 0
    lats, lons = tr["lat"].to_numpy(float), tr["lon"].to_numpy(float)
    ctd7 = [("Murten", 46.93, 7.08), ("Biel", 47.08, 7.17), ("Thun", 46.69, 7.72), ("Aegeri", 47.12, 8.62),
            ("Pallasjarvi", 68.03, 24.16), ("Paajarvi", 61.06, 25.13), ("Lappajarvi", 63.10, 23.64)]
    buoys5 = [("Mendota", 43.10, -89.41), ("Sparkling", 46.01, -89.70), ("Trout", 46.03, -89.67),
              ("Esthwaite", 54.36, -2.99), ("Erken", 59.84, 18.63)]
    min_ctd_km = min(haversine_min_km(la, lo, lats, lons) for _, la, lo in ctd7)
    min_buoy_km = min(haversine_min_km(la, lo, lats, lons) for _, la, lo in buoys5)
    p1_u = p1[["lake_id", "lat", "lon"]].drop_duplicates("lake_id")
    min_p1_km = min(haversine_min_km(float(r.lat), float(r.lon), lats, lons) for _, r in p1_u.iterrows())
    assert min_ctd_km > 2000.0 and min_buoy_km > 10.0 and min_p1_km > 5.0
    # Verify single-cluster G=1 Alpine is non-estimable (null SE/P)
    emp = json.loads((DATA / "ng95_empirical_hardening_summary.json").read_text(encoding="utf-8"))
    def check_no_invalid_g1(obj):
        if isinstance(obj, dict):
            if obj.get("G") == 1 or obj.get("n_clusters") == 1:
                assert obj.get("se") is None and obj.get("p") is None, "Found non-null SE/P for G=1!"
            else:
                for v in obj.values():
                    check_no_invalid_g1(v)
        elif isinstance(obj, list):
            for x in obj:
                check_no_invalid_g1(x)
    check_no_invalid_g1(emp)
    print(f"  [OK 9] Live 5,166-lake train_eligible manifest: 0 European lakes, min dist CTD={min_ctd_km:.0f} km, Buoy={min_buoy_km:.1f} km, Phase1={min_p1_km:.1f} km; G=1 guard passed")

    # 10. 2x2 forcing & 5x5 browning counts
    f22 = pd.read_csv(DATA / "ng95_forcing_2x2_snow_lapse_261lakes.csv")
    b55 = pd.read_csv(DATA / "ng95_browning_5x5_surface_261lakes.csv")
    assert len(f22) == 261 * 8 and len(b55) == 261 * 25
    print(f"  [OK 10] 2x2 Forcing ({len(f22)} rows) & 5x5 Browning ({len(b55)} rows) verified")
    print("[ALL NG95 v5 SELF-CONTAINED READ-ONLY VERIFICATION CHECKS PASSED]")


if __name__ == "__main__":
    main()
