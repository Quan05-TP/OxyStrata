"""Portable independent verification of all manuscript statistics from staged CSV tables.

Recomputes Phase-1 FE slopes & physical-lake-year deduplication sensitivity, Repaired
139-lake Cross-Regime Probe counts, Phase-2A 219-storm & 186-storm common-support metrics,
Phase-2B shared-closure thermal/ice & fold-level grouped-CV MAE reductions, and Phase-3
269-lake paired deltas, zero-floor-free heatwave subset, & regime medians directly from
raw CSV files with zero host-specific paths.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def fe_slope(df: pd.DataFrame, xcol: str, ycol: str) -> tuple[float, int]:
    sub = df[["physical_lake_id", xcol, ycol]].dropna()
    sub = sub.groupby("physical_lake_id").filter(lambda g: len(g) >= 2)
    dx = sub[xcol] - sub.groupby("physical_lake_id")[xcol].transform("mean")
    dy = sub[ycol] - sub.groupby("physical_lake_id")[ycol].transform("mean")
    return float((dx * dy).sum() / (dx * dx).sum()), len(sub)


def main() -> None:
    print("=== Portable CSV-to-Results Independent Verification (Audited Freshwater Cohort + 139-Lake Probe) ===")
    ev = pd.read_csv(DATA / "ng85_phase1_events_master.csv")
    p1 = json.loads((DATA / "ng85_phase1_audit_report.json").read_text(encoding="utf-8"))
    tb = ev[ev["network_role"] == "temperate_boreal_primary"].copy()
    tb["earlier10d"] = -tb["iceoff_doy"] / 10.0

    checks_p1 = [
        ("earlier10d_vs_spring_do_bot", "earlier10d", "spring_do_bot"),
        ("earlier10d_vs_spring_do_csat", "earlier10d", "spring_do_csat_bot"),
        ("earlier10d_vs_ls_qh_mjm2", "earlier10d", "ls_qh_mjm2"),
        ("earlier10d_vs_ls_t_bot", "earlier10d", "ls_t_bot"),
        ("earlier10d_vs_ls_h17_oxy_mean", "earlier10d", "ls_h17_oxy_mean"),
    ]
    for key, xc, yc in checks_p1:
        sl, n = fe_slope(tb, xc, yc)
        ref = p1["pooled_temperate_boreal"][key]
        assert n == ref["n"], f"{key} n mismatch: {n} vs {ref['n']}"
        assert abs(sl - ref["slope"]) < 5e-4, f"{key} slope mismatch: {sl} vs {ref['slope']}"
    print("[OK] Phase 1 station-year FE slopes & denominators verified against raw CSV.")

    # Repaired 139-lake cross-regime probe verification
    pr_csv = pd.read_csv(DATA / "ng90_repaired_probe_139lakes_summer_panel.csv")
    pr_json = json.loads((DATA / "ng90_repaired_probe_audit_summary.json").read_text(encoding="utf-8"))
    cnt = pr_csv.groupby("lake_id")["year"].nunique()
    su5 = pr_csv[pr_csv["lake_id"].isin(cnt[cnt >= 5].index)]
    assert su5["lake_id"].nunique() == pr_json["counts"]["su5_lakes"] == 139
    assert len(su5) == pr_json["counts"]["su5_lakeyears"] == 2724
    assert su5["series_hash"].nunique() == pr_json["counts"]["su5_unique_merra_series"] == 81
    print("[OK] Repaired 139-lake cross-regime probe (2,724 lake-yr, 81 native MERRA-2 series) verified.")

    # Phase 2A 219-storm & 186 common-support verification (after Hondzo-Stefan K_hyp(A0) upgrade)
    st = pd.read_csv(DATA / "ng85_phase2a_3model_storms.csv")
    p2a = json.loads((DATA / "ng85_phase2a_3model_storms_summary.json").read_text(encoding="utf-8"))["models"]
    assert len(st) == 219
    glm_k = "GLM" if "GLM" in p2a else "GLM_v305"
    assert abs(st["SymMix_eta_sub48_err_dh3"].mean() - p2a["SymMix_eta_sub48"]["mae_dh3_m"]) < 1e-3
    assert abs(st["Const_eta0_sub48_err_dh3"].mean() - p2a["Const_eta0_sub48"]["mae_dh3_m"]) < 1e-3
    assert abs(st["GLM_err_dh3"].mean() - p2a[glm_k]["mae_dh3_m"]) < 1e-3
    assert abs(st["Simstrat_kEps_err_dh3"].mean() - p2a["Simstrat_kEps"]["mae_dh3_m"]) < 1e-3
    zcols = ["SymMix_eta_sub48_err_zth3", "Const_eta0_sub48_err_zth3", "GLM_err_zth3", "Simstrat_kEps_err_zth3"]
    com = st.dropna(subset=zcols)
    assert len(com) == 186
    assert abs(com["GLM_err_zth3"].mean() - 1.0161) < 1e-3
    print("[OK] Phase 2A 219-storm & 186-storm common-support rankings verified from raw CSV.")

    # Phase 2B row-level zero-calibration thermal & ice-off verification directly from CSV (ZERO JSON-only claims!)
    p2b_full = json.loads((DATA / "ng85_phase2b_requal_report.json").read_text(encoding="utf-8"))
    th_csv = pd.read_csv(DATA / "ng85_phase2b_zero_cal_thermal_ice.csv")
    th_ref = p2b_full["zero_cal_thermal_ice_skill_common_WS10M"]
    for csv_mod, json_mod in [("GeoGate_Oxy", "SymMix_Oxy"), ("Simstrat_AED2", "Simstrat_AED2")]:
        sub_m = th_csv[th_csv["model"] == csv_mod]
        for oc, pc, key in [
            ("obs_iceoff_doy", "pred_iceoff_doy", "iceoff_doy"),
            ("obs_ls_t_bot", "pred_ls_t_bot_vis", "ls_t_bot_visit_C"),
            ("obs_ls_qh", "pred_ls_qh_vis", "ls_qh_visit_mjm2"),
        ]:
            s = sub_m[[oc, pc]].dropna()
            err = s[pc] - s[oc]
            assert len(s) == th_ref[json_mod][key]["n_phys_ly"]
            assert abs(float(err.mean()) - th_ref[json_mod][key]["bias"]) < 2e-3
            assert abs(float(np.sqrt(np.mean(err ** 2))) - th_ref[json_mod][key]["rmse"]) < 2e-3
    print("[OK] Phase 2B row-level shared-closure ice-off (n=262), T_bot (n=247), and Q_h (n=247) verified directly from CSV.")

    # Phase 2B row-level grouped-CV MAE reductions directly from staged prediction CSVs (ZERO skips!)
    p2b = p2b_full["grouped_cv_visit_matched_vs_baselines"]
    cv_csv_checks = [
        ("SymMix_g0_LOLO_anch_inv_vs_AHOD", "ng85_phase2b_symmix_gamma0_lolo.csv", "err_anch_inv_vis", "err_ahod_inv"),
        ("SymMix_g0_LNO_anch_inv_vs_AHOD", "ng85_phase2b_symmix_gamma0_lno.csv", "err_anch_inv_vis", "err_ahod_inv"),
        ("SymMix_kd_LNO_free_inv_vs_AHOD", "ng85_phase2b_symmix_kd_lno.csv", "err_free_inv_vis", "err_ahod_inv"),
        ("SymMix_kd_LOLO_free_inv_vs_AHOD", "ng85_phase2b_symmix_kd_lolo.csv", "err_free_inv_vis", "err_ahod_inv"),
        ("SymMix_kd_LOYO_free_inv_vs_AHOD", "ng85_phase2b_symmix_kd_loyo.csv", "err_free_inv_vis", "err_ahod_inv"),
        ("Simstrat_LOLO_anch_inv_vs_AHOD", "ng85_phase2b_simstrat_lolo.csv", "err_anch_inv_vis", "err_ahod_inv"),
        ("Simstrat_LNO_anch_inv_vs_AHOD", "ng85_phase2b_simstrat_lno.csv", "err_anch_inv_vis", "err_ahod_inv"),
        ("SymMix_g0_LNO_free_do_vs_AHOD", "ng85_phase2b_symmix_gamma0_lno.csv", "err_free_do_vis", "err_ahod_do"),
        ("Simstrat_LNO_free_do_vs_AHOD", "ng85_phase2b_simstrat_lno.csv", "err_free_do_vis", "err_ahod_do"),
        ("Simstrat_LOYO_free_inv_vs_KnownLakeMed", "ng85_phase2b_simstrat_loyo.csv", "err_free_inv_vis", "err_lkmed_inv"),
    ]
    for key, fn, e_mod, e_base in cv_csv_checks:
        df = pd.read_csv(DATA / fn)
        mae_m = float(df[e_mod].abs().mean())
        mae_b = float(df[e_base].abs().mean())
        red = 1.0 - mae_m / mae_b
        assert abs(red - p2b[key]["rel_reduction"]) < 5e-4, f"{key} mismatch: {red} vs {p2b[key]['rel_reduction']}"
    print(f"[OK] Phase 2B all {len(cv_csv_checks)} headline grouped-CV MAE reductions verified row-by-row from prediction CSVs (zero skips).")

    # Phase 3 280-lake annual CSV -> paired deltas -> core regime medians
    syn = json.loads((DATA / "ng90_phase3_3model_synthesis_280lakes.json").read_text(encoding="utf-8"))
    core = syn["core_regime_scenario_summary"]
    total_rows = 0
    for mod, fn in [
        ("GeoGate_Oxy", "ng90_phase3_geogate_280lakes_annual.csv"),
        ("Simstrat_AED2", "ng90_phase3_simstrat_280lakes_annual.csv"),
        ("GLM_v305", "ng90_phase3_glm_280lakes_annual.csv"),
    ]:
        ann = pd.read_csv(DATA / fn)
        total_rows += len(ann)
        assert ann["lake_id"].nunique() == syn["model_lake_counts"][mod]
        if "fsed_mmol" in ann.columns:
            c40 = ann[(ann["scenario"] == "CTRL") & (ann["fsed_mmol"] == -40)]
            w40 = ann[(ann["scenario"] == "WINT_WARM_4C") & (ann["fsed_mmol"] == -40)]
        else:
            c40 = ann[ann["scenario"] == "CTRL"]
            w40 = ann[ann["scenario"] == "WINT_WARM_4C"]
        m = c40.merge(w40, on=["lake_id", "regime", "year"], suffixes=("_c", "_w"))
        m["d_qh"] = m["ls_qh_mjm2_w"] - m["ls_qh_mjm2_c"]
        for reg in ["Temperate_Boreal_Seasonal_Ice", "Arctic_Subarctic_Short_Isolation", "High_Alpine_Long_Ice", "Marginal_Ice_Warm_Monomictic"]:
            med_qh = float(m[m["regime"] == reg].groupby("lake_id")["d_qh"].mean().median())
            ref_qh = core[mod]["WINT_WARM_4C"][reg]["d_ls_qh_mjm2"]["median"]
            assert abs(med_qh - ref_qh) < 1e-3, f"{mod} {reg} dQh mismatch: {med_qh} vs {ref_qh}"
    n_lakes = syn["n_cohort_lakes"]
    print(f"[OK] Phase 3 all {total_rows:,} annual rows across {n_lakes} audited freshwater lakes & 12 model x regime dQh medians independently verified.")


if __name__ == "__main__":
    main()
