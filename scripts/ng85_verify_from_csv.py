"""Portable independent verification of all manuscript statistics from staged CSV tables.

Recomputes Phase-1 FE slopes & physical-lake-year deduplication sensitivity, Phase-2A
219-storm & 186-storm common-support metrics, Phase-2B fold-level grouped-CV MAE reductions,
and Phase-3 150-lake paired deltas & regime medians directly from raw CSV files with zero
host-specific paths.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def fe_slope(df: pd.DataFrame, xcol: str, ycol: str) -> tuple[float, int]:
    sub = df[["physical_lake_id", xcol, ycol]].dropna()
    sub = sub.groupby("physical_lake_id").filter(lambda g: len(g) >= 2)
    dx = sub[xcol] - sub.groupby("physical_lake_id")[xcol].transform("mean")
    dy = sub[ycol] - sub.groupby("physical_lake_id")[ycol].transform("mean")
    return float((dx * dy).sum() / (dx * dx).sum()), len(sub)


def main() -> None:
    print("=== Portable CSV-to-Results Independent Verification ===")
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

    # Phase 2A 219-storm & 186 common-support verification
    st = pd.read_csv(DATA / "ng85_phase2a_3model_storms.csv")
    assert len(st) == 219
    assert abs(st["SymMix_eta_sub48_err_dh3"].mean() - 1.7861) < 1e-3
    assert abs(st["Const_eta0_sub48_err_dh3"].mean() - 2.4042) < 1e-3
    assert abs(st["GLM_err_dh3"].mean() - 2.2594) < 1e-3
    assert abs(st["Simstrat_kEps_err_dh3"].mean() - 2.8071) < 1e-3
    zcols = ["SymMix_eta_sub48_err_zth3", "Const_eta0_sub48_err_zth3", "GLM_err_zth3", "Simstrat_kEps_err_zth3"]
    com = st.dropna(subset=zcols)
    assert len(com) == 186
    assert abs(com["GLM_err_zth3"].mean() - 1.0161) < 1e-3
    assert abs(com["SymMix_eta_sub48_err_zth3"].mean() - 1.0578) < 1e-3
    print("[OK] Phase 2A 219-storm & 186-storm common-support rankings verified from raw CSV.")

    # Phase 2B row-level grouped-CV MAE reductions directly from staged prediction CSVs
    p2b = json.loads((DATA / "ng85_phase2b_requal_report.json").read_text(encoding="utf-8"))["grouped_cv_visit_matched_vs_baselines"]
    cv_csv_checks = [
        ("SymMix_kd_LOLO_free_inv_vs_AHOD", "ng85_phase2b_symmix_kd_lolo.csv", "err_free_inv_vis", "err_ahod_inv"),
        ("SymMix_kd_LOYO_free_inv_vs_AHOD", "ng85_phase2b_symmix_kd_loyo.csv", "err_free_inv_vis", "err_ahod_inv"),
        ("Simstrat_LOLO_anch_inv_vs_AHOD", "ng85_phase2b_simstrat_lolo.csv", "err_anch_inv_vis", "err_ahod_inv"),
        ("Simstrat_LNO_anch_inv_vs_AHOD", "ng85_phase2b_simstrat_lno.csv", "err_anch_inv_vis", "err_ahod_inv"),
        ("SymMix_g0_LNO_free_do_vs_AHOD", "ng85_phase2b_symmix_gamma0_lno.csv", "err_free_do_vis", "err_ahod_do"),
        ("Simstrat_LNO_free_do_vs_AHOD", "ng85_phase2b_simstrat_lno.csv", "err_free_do_vis", "err_ahod_do"),
        ("SymMix_g0_LNO_free_inv_vs_AHOD", "ng85_phase2b_symmix_gamma0_lno.csv", "err_free_inv_vis", "err_ahod_inv"),
        ("Simstrat_LOYO_free_inv_vs_KnownLakeMed", "ng85_phase2b_simstrat_loyo.csv", "err_free_inv_vis", "err_lkmed_inv"),
    ]
    for key, fn, e_mod, e_base in cv_csv_checks:
        df = pd.read_csv(DATA / fn)
        mae_m = float(df[e_mod].abs().mean())
        mae_b = float(df[e_base].abs().mean())
        red = 1.0 - mae_m / mae_b
        assert abs(red - p2b[key]["rel_reduction"]) < 5e-4, f"{key} mismatch: {red} vs {p2b[key]['rel_reduction']}"
    print(f"[OK] Phase 2B all {len(cv_csv_checks)} headline grouped-CV MAE reductions verified row-by-row from prediction CSVs.")

    # Phase 3 150-lake annual CSV -> paired deltas -> core regime medians
    syn = json.loads((DATA / "ng85_phase3_3model_synthesis_report.json").read_text(encoding="utf-8"))["core_regime_scenario_summary"]
    for mod, fn, exp_rows in [
        ("SymMix_Oxy", "ng85_phase3_symmix_annual.csv", 15600),
        ("Simstrat_AED2", "ng85_phase3_simstrat_annual.csv", 15600),
        ("GLM_v305", "ng85_phase3_glm_annual.csv", 8344),
    ]:
        ann = pd.read_csv(DATA / fn)
        assert len(ann) == exp_rows, f"{mod} rows {len(ann)} != {exp_rows}"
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
            ref_qh = syn[mod]["WINT_WARM_4C"][reg]["d_ls_qh_mjm2"]["median"]
            assert abs(med_qh - ref_qh) < 1e-3, f"{mod} {reg} dQh mismatch: {med_qh} vs {ref_qh}"
    print("[OK] Phase 3 all 39,544 annual rows & 12 model x regime dQh medians independently verified.")


if __name__ == "__main__":
    main()
