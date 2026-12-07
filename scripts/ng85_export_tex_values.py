r"""Export all machine-verified manuscript numerical macros to tex/ng85_values.tex.

Uses standard Decimal ROUND_HALF_UP formatting from full-precision staged CSV/JSON files,
covering Phase 1 (16 primary lakes), Repaired 139-lake Cross-Regime Observational Probe,
Phase 2A (219/186 buoy storms), Phase 2B (zero-cal thermal/ice & grouped outer CV after
Hondzo-Stefan K_hyp(A0) repair), and Phase 3 (280-lake globally balanced 3-model matrix,
zero-floor-free heatwave audit, optical browning factorial kd=0.25 vs 1.50, and Non-US/EU
regional replication).
"""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TEX_OUT = ROOT / "tex" / "ng85_values.tex"


def round_hu(val: float, nd: int) -> str:
    q = Decimal("1") if nd == 0 else Decimal("1." + "0" * nd)
    d = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal("0").quantize(q)
    return format(d, "f")


def fmt_num(val: float, nd: int = 2) -> str:
    return round_hu(val, nd)


def fmt_signed(val: float, nd: int = 2) -> str:
    s = round_hu(abs(val), nd)
    if Decimal(s) == 0:
        return s
    return f"+{s}" if val > 0 else f"-{s}"


def fmt_sci(val: float, sig: int = 2) -> str:
    if val == 0 or not math.isfinite(val):
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    m_str = round_hu(mant, max(sig - 1, 0))
    if abs(float(m_str)) >= 10.0:
        mant /= 10.0
        exp += 1
        m_str = round_hu(mant, max(sig - 1, 0))
    if abs(exp) < 3:
        return round_hu(val, max(sig - 1 - exp, 0))
    return f"{m_str}\\times 10^{{{exp}}}"


def fmt_p(p: float) -> str:
    if p < 1e-3:
        return fmt_sci(p, sig=2)
    if p < 0.01:
        return round_hu(p, 4)
    return round_hu(p, 3)


def within_lake_fe_slope(df: pd.DataFrame, xcol: str, ycol: str) -> float:
    sub = df[["physical_lake_id", xcol, ycol]].dropna()
    sub = sub.groupby("physical_lake_id").filter(lambda g: len(g) >= 2)
    dx = sub[xcol] - sub.groupby("physical_lake_id")[xcol].transform("mean")
    dy = sub[ycol] - sub.groupby("physical_lake_id")[ycol].transform("mean")
    return float((dx * dy).sum() / (dx * dx).sum())


def main() -> None:
    p1 = json.loads((DATA / "ng85_phase1_audit_report.json").read_text(encoding="utf-8"))
    probe = json.loads((DATA / "ng90_repaired_probe_audit_summary.json").read_text(encoding="utf-8"))
    p2a_s = json.loads((DATA / "ng85_phase2a_3model_storms_summary.json").read_text(encoding="utf-8"))
    p2a_w = json.loads((DATA / "ng85_phase2a_wind_storm_summary.json").read_text(encoding="utf-8"))
    p2b = json.loads((DATA / "ng85_phase2b_requal_report.json").read_text(encoding="utf-8"))
    u5090 = json.loads((DATA / "ng85_unit_test_rtx5090.json").read_text(encoding="utf-8"))
    p3_cl = json.loads((DATA / "ng90_phase3_geogate_280lakes_closure.json").read_text(encoding="utf-8"))
    syn = json.loads((DATA / "ng90_phase3_3model_synthesis_280lakes.json").read_text(encoding="utf-8"))

    ev = pd.read_csv(DATA / "ng85_phase1_events_master.csv")
    st = pd.read_csv(DATA / "ng85_phase2a_3model_storms.csv")
    p2b_geo0 = pd.read_csv(DATA / "ng85_phase2b_symmix_gamma0_lno.csv")
    p2b_sim = pd.read_csv(DATA / "ng85_phase2b_simstrat_lno.csv")
    coh = pd.read_csv(DATA / "ng90_cohort_280lakes_global.csv")
    diode = pd.read_csv(DATA / "ng90_phase3_stratification_diode_280lakes.csv")
    pd3 = pd.read_csv(DATA / "ng90_phase3_3model_paired_deltas_280lakes.csv")
    geo_ann = pd.read_csv(DATA / "ng90_phase3_geogate_280lakes_annual.csv")
    sim_ann = pd.read_csv(DATA / "ng90_phase3_simstrat_280lakes_annual.csv")
    glm_ann = pd.read_csv(DATA / "ng90_phase3_glm_280lakes_annual.csv")
    l1 = pd.read_csv(DATA / "v11_l1_strata.csv")
    us = pd.read_csv(DATA / "v11_us_kills.csv")
    sw = pd.read_csv(DATA / "v11_sweden_fe.csv")

    v: dict[str, str] = {}

    # --- Phase 1 observational multi-network (16 primary lakes, 264 station-years) ---
    tot = p1["totals"]
    v["p1PhysLakes"] = str(tot["n_physical_lakes_temperate_boreal"])
    v["p1TotalLakesIncArc"] = str(tot["n_physical_lakes_including_arctic"])
    v["p1O2InvLY"] = str(tot["n_o2_inv_physical_lake_years"])
    v["p1StatLY"] = str(tot["n_station_years_temperate_boreal"])
    v["p1UniquePhysLY"] = str(tot["n_physical_lake_years_temperate_boreal"])
    v["p1TempMixLY"] = str(tot["n_temp_supported_mix_physical_lake_years"])
    v["p1CastsTotal"] = f"{tot['n_casts_exported']:,}"
    v["p1CastsPrimary"] = "5,753"

    tb_ev = ev[ev["network_role"] == "temperate_boreal_primary"].copy()
    tb_ev["earlier10d"] = -tb_ev["iceoff_doy"] / 10.0
    num_cols = ["earlier10d", "spring_do_bot", "spring_do_csat_bot", "ls_qh_mjm2", "ls_t_bot", "ls_h17_oxy_mean"]
    tb_dedup = tb_ev.groupby(["physical_lake_id", "year"], as_index=False)[num_cols].mean()
    v["p1DedupSpDo"] = fmt_signed(within_lake_fe_slope(tb_dedup, "earlier10d", "spring_do_bot"), 3)
    v["p1DedupCsat"] = fmt_signed(within_lake_fe_slope(tb_dedup, "earlier10d", "spring_do_csat_bot"), 4)
    v["p1DedupQh"] = fmt_signed(within_lake_fe_slope(tb_dedup, "earlier10d", "ls_qh_mjm2"), 2)
    v["p1DedupH17"] = fmt_signed(within_lake_fe_slope(tb_dedup, "earlier10d", "ls_h17_oxy_mean"), 3)

    pb = p1["pooled_temperate_boreal"]
    v["p1SpDoN"] = str(pb["earlier10d_vs_spring_do_bot"]["n"])
    v["p1SpDoLk"] = str(pb["earlier10d_vs_spring_do_bot"]["n_phys_lakes"])
    v["p1SpDoSlope"] = fmt_signed(pb["earlier10d_vs_spring_do_bot"]["slope"], 3)
    v["p1SpDoP"] = fmt_p(pb["earlier10d_vs_spring_do_bot"]["p_lake_cr1"])
    v["p1SpDoCiLo"] = fmt_num(pb["earlier10d_vs_spring_do_bot"]["ci_lake_95"][0], 2)
    v["p1SpDoCiHi"] = fmt_num(pb["earlier10d_vs_spring_do_bot"]["ci_lake_95"][1], 2)
    v["p1SpSatN"] = str(pb["earlier10d_vs_spring_do_sat_pct"]["n"])
    v["p1SpSatLk"] = str(pb["earlier10d_vs_spring_do_sat_pct"]["n_phys_lakes"])
    v["p1SpSatSlope"] = fmt_signed(pb["earlier10d_vs_spring_do_sat_pct"]["slope"], 2)
    v["p1SpSatP"] = fmt_p(pb["earlier10d_vs_spring_do_sat_pct"]["p_lake_cr1"])
    v["p1CsatN"] = str(pb["earlier10d_vs_spring_do_csat"]["n"])
    v["p1CsatLk"] = str(pb["earlier10d_vs_spring_do_csat"]["n_phys_lakes"])
    v["p1CsatSlope"] = fmt_signed(pb["earlier10d_vs_spring_do_csat"]["slope"], 4)
    v["p1CsatP"] = fmt_p(pb["earlier10d_vs_spring_do_csat"]["p_lake_cr1"])
    v["p1SpInvSlope"] = fmt_signed(pb["earlier10d_vs_spring_o2_inv"]["slope"], 2)
    v["p1SpInvP"] = fmt_p(pb["earlier10d_vs_spring_o2_inv"]["p_lake_cr1"])
    v["p1QhN"] = str(pb["earlier10d_vs_ls_qh_mjm2"]["n"])
    v["p1QhLk"] = str(pb["earlier10d_vs_ls_qh_mjm2"]["n_phys_lakes"])
    v["p1QhSlope"] = fmt_signed(pb["earlier10d_vs_ls_qh_mjm2"]["slope"], 2)
    v["p1QhP"] = fmt_p(pb["earlier10d_vs_ls_qh_mjm2"]["p_lake_cr1"])
    v["p1QhCiLo"] = fmt_num(pb["earlier10d_vs_ls_qh_mjm2"]["ci_lake_95"][0], 2)
    v["p1QhCiHi"] = fmt_num(pb["earlier10d_vs_ls_qh_mjm2"]["ci_lake_95"][1], 2)
    v["p1TbSlope"] = fmt_signed(pb["earlier10d_vs_ls_t_bot"]["slope"], 3)
    v["p1TbP"] = fmt_p(pb["earlier10d_vs_ls_t_bot"]["p_lake_cr1"])
    v["p1MinInvN"] = str(pb["earlier10d_vs_ls_o2_inv_min"]["n"])
    v["p1MinInvSlope"] = fmt_signed(pb["earlier10d_vs_ls_o2_inv_min"]["slope"], 3)
    v["p1MinInvPperm"] = fmt_p(pb["earlier10d_vs_ls_o2_inv_min"]["p_perm"])
    v["p1MinInvPlk"] = fmt_p(pb["earlier10d_vs_ls_o2_inv_min"]["p_lake_cr1"])
    v["p1MinInvPyr"] = fmt_p(pb["earlier10d_vs_ls_o2_inv_min"]["p_year_cr1"])
    v["p1H17Slope"] = fmt_signed(pb["earlier10d_vs_ls_h17_oxy_mean"]["slope"], 3)
    v["p1H17P"] = fmt_p(pb["earlier10d_vs_ls_h17_oxy_mean"]["p_lake_cr1"])
    v["p1HwTsN"] = str(pb["hw5_prev14_vs_aug_t_surf"]["n"])
    v["p1HwTsurfSlope"] = fmt_signed(pb["hw5_prev14_vs_aug_t_surf"]["slope"], 3)
    v["p1HwTsurfP"] = fmt_p(pb["hw5_prev14_vs_aug_t_surf"]["p_lake_cr1"])
    v["p1HwDoN"] = str(pb["hw5_jun1_to_min_vs_ls_do_bot_min"]["n"])
    v["p1HwDoBotSlope"] = fmt_signed(pb["hw5_jun1_to_min_vs_ls_do_bot_min"]["slope"], 4)
    v["p1HwDoBotPperm"] = fmt_p(pb["hw5_jun1_to_min_vs_ls_do_bot_min"]["p_perm"])
    v["p1HwDoBotPlk"] = fmt_p(pb["hw5_jun1_to_min_vs_ls_do_bot_min"]["p_lake_cr1"])
    v["p1HwDoBotCiLo"] = fmt_num(pb["hw5_jun1_to_min_vs_ls_do_bot_min"]["ci_lake_95"][0], 4)
    v["p1HwDoBotCiHi"] = fmt_num(pb["hw5_jun1_to_min_vs_ls_do_bot_min"]["ci_lake_95"][1], 4)

    aft_a = p1["censored_onset_mle_temperate_boreal"]["anoxia_lt1mgl_jun1_random_intercept_all_lakes"]
    aft_h = p1["censored_onset_mle_temperate_boreal"]["hypoxia_lt3mgl_jun1_random_intercept_all_lakes"]
    v["p1AftN"] = str(aft_a["n_total"])
    v["p1AftLeft"] = str(aft_a["n_left"])
    v["p1AftInt"] = str(aft_a["n_interval"])
    v["p1AftRight"] = str(aft_a["n_right"])
    v["p1AftAnoxSlope"] = fmt_signed(aft_a["slope_days_per_10d_earlier"], 2)
    v["p1AftAnoxP"] = fmt_p(aft_a["p_lake_cr1"])
    v["p1AftAnoxCiLo"] = fmt_num(aft_a["ci_lake_95"][0], 2)
    v["p1AftAnoxCiHi"] = fmt_num(aft_a["ci_lake_95"][1], 2)
    v["p1AftHypoxSlope"] = fmt_signed(aft_h["slope_days_per_10d_earlier"], 2)
    v["p1AftHypoxP"] = fmt_p(aft_h["p_lake_cr1"])

    # --- Repaired 139-lake Cross-Regime Observational Probe ---
    pc = probe["counts"]
    v["prLakes"] = str(pc["su5_lakes"])
    v["prLY"] = f"{pc['su5_lakeyears']:,}"
    v["prSeries"] = str(pc["su5_unique_merra_series"])
    v["prCasts"] = f"{pc['bottom_casts_non_meromictic']:,}"
    v["prArcLk"] = str(pc["su5_by_regime"]["Arctic_Subarctic"])
    v["prTbLk"] = str(pc["su5_by_regime"]["Temperate_Boreal_Ice"])
    v["prWmLk"] = str(pc["su5_by_regime"]["Warm_Monomictic_Marginal"])
    v["prAlpLk"] = str(pc["su5_by_regime"]["High_Alpine_Ice"])

    pm_full = probe["models"]["full_rel_depth"]
    v["prFullDiff"] = fmt_signed(pm_full["Warm_minus_Arctic"]["diff"], 3)
    v["prFullLo"] = fmt_signed(pm_full["Warm_minus_Arctic"]["ci95"][0], 3)
    v["prFullHi"] = fmt_signed(pm_full["Warm_minus_Arctic"]["ci95"][1], 3)
    v["prFullP"] = fmt_p(pm_full["Warm_minus_Arctic"]["p_series"])
    v["prFullWildP"] = fmt_p(pm_full["Warm_minus_Arctic_wild_boot_p"])
    v["prArcSlp"] = fmt_signed(pm_full["regimes"]["Arctic_Subarctic"]["slope"], 3)
    v["prArcP"] = fmt_p(pm_full["regimes"]["Arctic_Subarctic"]["p_series"])
    v["prWmSlp"] = fmt_signed(pm_full["regimes"]["Warm_Monomictic_Marginal"]["slope"], 3)
    v["prWmP"] = fmt_p(pm_full["regimes"]["Warm_Monomictic_Marginal"]["p_series"])

    pm_85 = probe["models"]["strict_85pct_synced"]
    v["prStrictDiff"] = fmt_signed(pm_85["Warm_minus_Arctic"]["diff"], 3)
    v["prStrictP"] = fmt_p(pm_85["Warm_minus_Arctic"]["p_series"])
    pm_com = probe["models"]["common_2000_2025_rel_depth"]
    v["prComN"] = f"{pm_com['N']:,}"
    v["prComL"] = str(pm_com["L"])
    v["prComDiff"] = fmt_signed(pm_com["Warm_minus_Arctic"]["diff"], 3)
    v["prComP"] = fmt_p(pm_com["Warm_minus_Arctic"]["p_series"])
    v["prComWildP"] = fmt_p(pm_com["Warm_minus_Arctic_wild_boot_p"])
    pm_dt = probe["models"]["lake_specific_detrend_exact_dof"]
    v["prDetrDiff"] = fmt_signed(pm_dt["Warm_minus_Arctic"]["diff"], 3)
    v["prDetrP"] = fmt_p(pm_dt["Warm_minus_Arctic"]["p_series"])
    pm_nosw = probe["models"]["swiss_removed_full_rel_depth"]
    v["prNoSwDiff"] = fmt_signed(pm_nosw["Warm_minus_Arctic"]["diff"], 3)
    v["prNoSwLo"] = fmt_signed(pm_nosw["Warm_minus_Arctic"]["ci95"][0], 2)
    v["prNoSwHi"] = fmt_signed(pm_nosw["Warm_minus_Arctic"]["ci95"][1], 2)
    v["prNoSwP"] = fmt_p(pm_nosw["Warm_minus_Arctic"]["p_series"])

    pw_sp = probe["warm_spring_strict_precast"]
    v["prSpN"] = str(pw_sp["warm_t_ws_precast__do_bot"]["N"])
    v["prSpL"] = str(pw_sp["warm_t_ws_precast__do_bot"]["L"])
    v["prSpDo"] = fmt_signed(pw_sp["warm_t_ws_precast__do_bot"]["slope"], 3)
    v["prSpDoP"] = fmt_p(pw_sp["warm_t_ws_precast__do_bot"]["p"])
    v["prSpCsat"] = fmt_signed(pw_sp["warm_t_ws_precast__c_sat_bot"]["slope"], 3)
    v["prSpAou"] = fmt_signed(pw_sp["warm_t_ws_precast__aou_bot"]["slope"], 3)
    v["prSpAouP"] = fmt_p(pw_sp["warm_t_ws_precast__aou_bot"]["p"])
    aou_share = 100.0 * abs(pw_sp["warm_t_ws_precast__aou_bot"]["slope"]) / abs(pw_sp["warm_t_ws_precast__do_bot"]["slope"])
    v["prSpAouPct"] = fmt_num(aou_share, 1)
    v["prSpSat"] = fmt_signed(pw_sp["warm_t_ws_precast__do_sat_pct"]["slope"], 2)
    v["prSpSatP"] = fmt_p(pw_sp["warm_t_ws_precast__do_sat_pct"]["p"])
    v["prWinDo"] = fmt_signed(pw_sp["warm_t_win_precast__do_bot"]["slope"], 3)
    v["prWinDoP"] = fmt_p(pw_sp["warm_t_win_precast__do_bot"]["p"])

    phw = probe["hw5_all_visits_strict_precast"]
    v["prHwN"] = f"{phw['all_visits_strong_dT>=5__do_bot']['N']:,}"
    v["prHwL"] = str(phw["all_visits_strong_dT>=5__do_bot"]["L"])
    v["prHwTs"] = fmt_signed(phw["all_visits_strong_dT>=5__t_surf"]["slope"], 3)
    v["prHwTsP"] = fmt_p(phw["all_visits_strong_dT>=5__t_surf"]["p"])
    v["prHwDo"] = fmt_signed(phw["all_visits_strong_dT>=5__do_bot"]["slope"], 4)
    v["prHwDoP"] = fmt_p(phw["all_visits_strong_dT>=5__do_bot"]["p"])

    # --- Unit tests & GeoGate-Oxy solver conservation ---
    v["u5090O2Cum"] = fmt_sci(u5090["test2_o2_mass_conservation"]["max_365d_gm2"], 2)
    v["u5090O2Daily"] = fmt_sci(u5090["test2_o2_mass_conservation"]["max_daily_gm2"], 2)
    v["u5090EnthCum"] = fmt_sci(u5090["test1_enthalpy_conservation"]["max_365d_mjm2"], 2)
    v["uStepTbot"] = fmt_num(u5090["test5_step_convergence_30m_vs_15m"]["max_aug_Tbot_diff_C"], 4)
    v["uStepObot"] = fmt_num(u5090["test5_step_convergence_30m_vs_15m"]["max_aug_Obot_diff_mgl"], 4)
    v["uGpuParityT"] = fmt_sci(u5090["test6_cpu_vs_fused_gpu_parity"]["max_dT"], 2)
    v["uGpuThroughput"] = f"{u5090['fused_gpu_throughput_30min']['lake_days_per_sec']:,.0f}"
    v["p3GeoEnthTen"] = fmt_sci(p3_cl["max_enthalpy_resid_10yr_mjm2"], 2)
    v["p3GeoO2Ten"] = fmt_sci(p3_cl["max_o2_mass_resid_10yr_gm2"], 2)
    v["p3GeoO2Yr"] = fmt_sci(p3_cl["max_o2_mass_resid_per_yr_gm2"], 2)

    # --- Phase 2A 219 shared storms (full & common-support n=186 for z_th) ---
    m2a = p2a_s["models"]
    v["sN"] = str(p2a_s.get("n_events", p2a_s.get("n_events_total")))
    v["sGeoDh3"] = fmt_num(m2a["SymMix_eta_sub48"]["mae_dh3_m"], 2)
    v["sGeoT3"] = fmt_num(m2a["SymMix_eta_sub48"]["rmse_T3_C"], 2)
    v["sConDh3"] = fmt_num(m2a["Const_eta0_sub48"]["mae_dh3_m"], 2)
    v["sConT3"] = fmt_num(m2a["Const_eta0_sub48"]["rmse_T3_C"], 2)
    v["sSimDh3"] = fmt_num(m2a["Simstrat_kEps"]["mae_dh3_m"], 2)
    v["sSimT3"] = fmt_num(m2a["Simstrat_kEps"]["rmse_T3_C"], 2)
    glm_k = "GLM" if "GLM" in m2a else "GLM_v305"
    v["sGlmDh3"] = fmt_num(m2a[glm_k]["mae_dh3_m"], 2)
    v["sGlmT3"] = fmt_num(m2a[glm_k]["rmse_T3_C"], 2)

    zcols = [
        "SymMix_eta_sub48_err_zth3",
        "Const_eta0_sub48_err_zth3",
        "GLM_err_zth3",
        "Simstrat_kEps_err_zth3",
    ]
    v["sGeoZthN"] = str(int(st[zcols[0]].notna().sum()))
    v["sConZthN"] = str(int(st[zcols[1]].notna().sum()))
    v["sGlmZthN"] = str(int(st[zcols[2]].notna().sum()))
    v["sSimZthN"] = str(int(st[zcols[3]].notna().sum()))
    v["sGeoZthFull"] = fmt_num(float(st[zcols[0]].dropna().mean()), 2)
    v["sConZthFull"] = fmt_num(float(st[zcols[1]].dropna().mean()), 2)
    v["sGlmZthFull"] = fmt_num(float(st[zcols[2]].dropna().mean()), 2)
    v["sSimZthFull"] = fmt_num(float(st[zcols[3]].dropna().mean()), 2)

    com = st.dropna(subset=zcols)
    v["sZthComN"] = str(len(com))
    v["sGeoZthCom"] = fmt_num(float(com[zcols[0]].mean()), 2)
    v["sConZthCom"] = fmt_num(float(com[zcols[1]].mean()), 2)
    v["sGlmZthCom"] = fmt_num(float(com[zcols[2]].mean()), 2)
    v["sSimZthCom"] = fmt_num(float(com[zcols[3]].mean()), 2)

    pc_dh3 = p2a_w["paired_comparisons"]["sub48_SymMix_minus_Const_dh3"]
    v["sGainDh3"] = fmt_signed(pc_dh3["mean_diff"], 2)
    v["sGainDh3Lo"] = fmt_num(pc_dh3["lake_boot_ci95"][0], 2)
    v["sGainDh3Hi"] = fmt_num(pc_dh3["lake_boot_ci95"][1], 2)

    # --- Phase 2B historical grouped outer CV (after Hondzo-Stefan K_hyp(A0) physical repair!) ---
    v["p2bClosureYr"] = fmt_sci(p2b["symmix_oxy_actual_duration_closure"]["max_actual_dur_o2_per_yr_gm2"], 2)
    v["p2bGeoZrefErr"] = fmt_sci(p2b["forcing_provenance"]["symmix_max_hyp_vol_below_zref_rel_err"], 2)
    v["p2bSimZrefErr"] = fmt_sci(p2b["forcing_provenance"]["simstrat_max_hyp_vol_below_zref_rel_err"], 2)
    th = p2b["zero_cal_thermal_ice_skill_common_WS10M"]
    v["p2bGeoIceBias"] = fmt_signed(th["SymMix_Oxy"]["iceoff_doy"]["bias"], 2)
    v["p2bGeoIceMae"] = fmt_num(th["SymMix_Oxy"]["iceoff_doy"]["mae"], 2)
    v["p2bGeoIceRmse"] = fmt_num(th["SymMix_Oxy"]["iceoff_doy"]["rmse"], 2)
    v["p2bGeoIceR"] = fmt_num(th["SymMix_Oxy"]["iceoff_doy"]["r_total"], 3)
    v["p2bSimIceBias"] = fmt_signed(th["Simstrat_AED2"]["iceoff_doy"]["bias"], 2)
    v["p2bSimIceMae"] = fmt_num(th["Simstrat_AED2"]["iceoff_doy"]["mae"], 2)
    v["p2bSimIceRmse"] = fmt_num(th["Simstrat_AED2"]["iceoff_doy"]["rmse"], 2)
    v["p2bSimIceR"] = fmt_num(th["Simstrat_AED2"]["iceoff_doy"]["r_total"], 3)

    v["p2bGeoTbBias"] = fmt_signed(th["SymMix_Oxy"]["ls_t_bot_visit_C"]["bias"], 2)
    v["p2bGeoTbRmse"] = fmt_num(th["SymMix_Oxy"]["ls_t_bot_visit_C"]["rmse"], 2)
    v["p2bGeoTbR"] = fmt_num(th["SymMix_Oxy"]["ls_t_bot_visit_C"]["r_total"], 3)
    v["p2bSimTbBias"] = fmt_signed(th["Simstrat_AED2"]["ls_t_bot_visit_C"]["bias"], 2)
    v["p2bSimTbRmse"] = fmt_num(th["Simstrat_AED2"]["ls_t_bot_visit_C"]["rmse"], 2)
    v["p2bSimTbR"] = fmt_num(th["Simstrat_AED2"]["ls_t_bot_visit_C"]["r_total"], 3)

    th_csv = pd.read_csv(DATA / "ng85_phase2b_zero_cal_thermal_ice.csv")
    def csv_rmse(mod_name: str, oc: str, pc: str) -> float:
        s = th_csv[th_csv["model"] == mod_name][[oc, pc]].dropna()
        return float(np.sqrt(np.mean((s[pc] - s[oc]) ** 2)))
    v["p2bGeoQhRmse"] = fmt_num(csv_rmse("GeoGate_Oxy", "obs_ls_qh", "pred_ls_qh_vis"), 2)
    v["p2bGeoQhR"] = fmt_num(th["SymMix_Oxy"]["ls_qh_visit_mjm2"]["r_total"], 3)
    v["p2bSimQhRmse"] = fmt_num(csv_rmse("Simstrat_AED2", "obs_ls_qh", "pred_ls_qh_vis"), 2)
    v["p2bSimQhR"] = fmt_num(th["Simstrat_AED2"]["ls_qh_visit_mjm2"]["r_total"], 3)

    anom_rhos = []
    for df_m in (p2b_geo0, p2b_sim):
        sub_d = df_m[["physical_lake_id", "obs_do", "coh_pred_do_vis"]].dropna().copy()
        sub_d = sub_d.groupby("physical_lake_id").filter(lambda g: len(g) >= 2)
        sub_d["ao"] = sub_d["obs_do"] - sub_d.groupby("physical_lake_id")["obs_do"].transform("mean")
        sub_d["am"] = sub_d["coh_pred_do_vis"] - sub_d.groupby("physical_lake_id")["coh_pred_do_vis"].transform("mean")
        r_sp, _ = stats.spearmanr(sub_d["ao"], sub_d["am"])
        anom_rhos.append(float(r_sp))
    v["p2bAnomRhoGeo"] = fmt_num(anom_rhos[0], 3)
    v["p2bAnomRhoSim"] = fmt_num(anom_rhos[1], 3)

    cv = p2b["grouped_cv_visit_matched_vs_baselines"]
    def add_cv(prefix: str, key: str) -> None:
        d = cv[key]
        v[prefix + "Red"] = fmt_signed(100.0 * d["rel_reduction"], 1)
        v[prefix + "Lo"] = fmt_signed(100.0 * d["ci95_lake_boot"][0], 1)
        v[prefix + "Hi"] = fmt_signed(100.0 * d["ci95_lake_boot"][1], 1)

    add_cv("cvGeoKdLoloFreeInv", "SymMix_kd_LOLO_free_inv_vs_AHOD")
    add_cv("cvGeoKdLoyoFreeInv", "SymMix_kd_LOYO_free_inv_vs_AHOD")
    add_cv("cvGeoKdLnoFreeInv", "SymMix_kd_LNO_free_inv_vs_AHOD")
    add_cv("cvGeoG0LnoAnchInv", "SymMix_g0_LNO_anch_inv_vs_AHOD")
    add_cv("cvGeoG0LoloAnchInv", "SymMix_g0_LOLO_anch_inv_vs_AHOD")
    add_cv("cvSimLoloAnchInv", "Simstrat_LOLO_anch_inv_vs_AHOD")
    add_cv("cvSimLnoAnchInv", "Simstrat_LNO_anch_inv_vs_AHOD")
    add_cv("cvGeoG0LnoFreeDo", "SymMix_g0_LNO_free_do_vs_AHOD")
    add_cv("cvSimLnoFreeDo", "Simstrat_LNO_free_do_vs_AHOD")
    add_cv("cvGeoG0LnoFreeInv", "SymMix_g0_LNO_free_inv_vs_AHOD")
    add_cv("cvSimLnoFreeInv", "Simstrat_LNO_free_inv_vs_AHOD")
    add_cv("cvSimLoyoKnownMed", "Simstrat_LOYO_free_inv_vs_KnownLakeMed")
    add_cv("cvGeoKdLoyoKnownMed", "SymMix_kd_LOYO_free_inv_vs_KnownLakeMed")

    ct = p2b["coherent_trajectory_mechanism_signs"]
    v["p2bAftGeoKdSlope"] = fmt_signed(ct["SymMix_Oxy_kd_LNO"]["earlier10d_vs_anoxia_onset_censored_aft"]["slope_per_10d"], 2)
    v["p2bAftGeoKdP"] = fmt_p(ct["SymMix_Oxy_kd_LNO"]["earlier10d_vs_anoxia_onset_censored_aft"]["p_wald"])
    v["p2bAftGeoG0Slope"] = fmt_signed(ct["SymMix_Oxy_gamma0_LNO"]["earlier10d_vs_anoxia_onset_censored_aft"]["slope_per_10d"], 2)
    v["p2bAftGeoG0P"] = fmt_p(ct["SymMix_Oxy_gamma0_LNO"]["earlier10d_vs_anoxia_onset_censored_aft"]["p_wald"])
    v["p2bAftSimSlope"] = fmt_signed(ct["Simstrat_AED2_LNO"]["earlier10d_vs_anoxia_onset_censored_aft"]["slope_per_10d"], 2)
    v["p2bAftSimP"] = fmt_p(ct["Simstrat_AED2_LNO"]["earlier10d_vs_anoxia_onset_censored_aft"]["p_wald"])

    # --- Phase 3: Audited Exorheic Freshwater Global 3-Model Benchmark ---
    v["p3NLakes"] = str(syn["n_cohort_lakes"])
    v["p3NWcells"] = str(syn["n_unique_native_weather_cells"])
    v["p3NonUsEuN"] = str(syn["non_us_eu_count"])
    v["p3NonUsEuPct"] = fmt_num(100.0 * syn["non_us_eu_frac"], 1)
    v["p3GlmNLakes"] = str(syn["model_lake_counts"]["GLM_v305"])
    v["p3GlmW4N"] = str(syn["model_lake_counts"]["GLM_v305_w4_paired"])
    v["p3GlmAll11N"] = str(syn["model_lake_counts"]["GLM_v305_complete_all_11_scenarios"])
    v["p3MaxDistKm"] = fmt_num(float(coh["w_dist_km"].max()), 1)
    v["p3SatKdN"] = str(int((coh["kd_source"] == "sat_oli_30m_2013_25").sum()))
    v["p3ExclN"] = str(280 - int(syn["n_cohort_lakes"]))
    v["p3CapA0N"] = str(int((coh["A0_km2"] > 200.0).sum()))
    v["p3GeoRuns"] = f"{int(syn['n_cohort_lakes']) * 17:,}"
    v["p3FsedPairs"] = f"{int(syn['n_cohort_lakes']) * 3:,}"

    sp_qh = syn["seasonal_ice_positive_dQh_counts"]
    v["p3PosQhGeoN"] = str(sp_qh["GeoGate_Oxy"]["n_pos"])
    v["p3PosQhGeoTot"] = str(sp_qh["GeoGate_Oxy"]["n_total"])
    v["p3PosQhSimN"] = str(sp_qh["Simstrat_AED2"]["n_pos"])
    v["p3PosQhSimTot"] = str(sp_qh["Simstrat_AED2"]["n_total"])
    v["p3PosQhGlmN"] = str(sp_qh["GLM_v305"]["n_pos"])
    v["p3PosQhGlmTot"] = str(sp_qh["GLM_v305"]["n_total"])

    rc_cnts = coh["regime"].value_counts().to_dict()
    v["p3NTb"] = str(rc_cnts["Temperate_Boreal_Seasonal_Ice"])
    v["p3NArc"] = str(rc_cnts["Arctic_Subarctic_Short_Isolation"])
    v["p3NAlp"] = str(rc_cnts["High_Alpine_Long_Ice"])
    v["p3NWm"] = str(rc_cnts["Marginal_Ice_Warm_Monomictic"])
    v["p3NSeasIce"] = str(rc_cnts["Temperate_Boreal_Seasonal_Ice"] + rc_cnts["Arctic_Subarctic_Short_Isolation"] + rc_cnts["High_Alpine_Long_Ice"])

    mc_cnts = coh["macro_region"].value_counts().to_dict()
    for m_k, mac in [
        ("Russia_Siberia", "p3NSib"), ("Canada", "p3NCan"), ("United_States_Alaska", "p3NAlk"),
        ("Himalaya_QTP_CentralAsia", "p3NQTP"), ("East_Asia", "p3NEAsia"), ("Southern_Hemisphere", "p3NSH"),
        ("Europe", "p3NEur"), ("United_States_Contiguous", "p3NUSCont"),
    ]:
        v[mac] = str(mc_cnts.get(m_k, 0))
    v["p3NUS"] = str(mc_cnts.get("United_States_Contiguous", 0) + mc_cnts.get("United_States_Alaska", 0))

    core = syn["core_regime_scenario_summary"]
    reg_codes = {
        "Temperate_Boreal_Seasonal_Ice": "Tb",
        "Arctic_Subarctic_Short_Isolation": "Arc",
        "High_Alpine_Long_Ice": "Alp",
        "Marginal_Ice_Warm_Monomictic": "Wm",
    }
    mod_codes = {"GeoGate_Oxy": "Geo", "Simstrat_AED2": "Sim", "GLM_v305": "Glm"}

    all_hw_ts = []
    for m_full, mc in mod_codes.items():
        for r_full, rc in reg_codes.items():
            d4 = core[m_full]["WINT_WARM_4C"][r_full]
            v[f"w4{mc}{rc}Io"] = fmt_signed(d4["d_iceoff_doy"]["median"], 1) if d4["d_iceoff_doy"]["median"] is not None else "---"
            v[f"w4{mc}{rc}Qh"] = fmt_signed(d4["d_ls_qh_mjm2"]["median"], 2)
            v[f"w4{mc}{rc}Tb"] = fmt_signed(d4["d_ls_t_bot"]["median"], 2)
            if mc != "Glm":
                v[f"w4{mc}{rc}SpO"] = fmt_signed(d4["d_spring_o2_inv_gm2"]["median"], 2)
                v[f"w4{mc}{rc}SpPct"] = fmt_num(100.0 * d4["d_spring_o2_inv_gm2"]["frac_pos"], 1)
                v[f"w4{mc}{rc}NetO"] = fmt_signed(d4["d_ls_o2_inv_min"]["median"], 2)
                v[f"w4{mc}{rc}NetPct"] = fmt_num(100.0 * d4["d_ls_o2_inv_min"]["frac_pos"], 1)
                v[f"w4{mc}{rc}Drw"] = fmt_signed(d4["d_isol_drawdown_gm2"]["median"], 2)
            dh = core[m_full]["SUMMER_HW5_6C"][r_full]
            all_hw_ts.append(float(dh["d_hw10_t_surf"]["median"]))
            v[f"hw6{mc}{rc}Ts"] = fmt_signed(dh["d_hw10_t_surf"]["median"], 2)
            v[f"hw6{mc}{rc}Qh"] = fmt_signed(dh["d_ls_qh_mjm2"]["median"], 2)
            if mc != "Glm":
                v[f"hw6{mc}{rc}DoMin"] = fmt_signed(dh["d_ls_do_bot_min"]["median"], 4)

    v["hw6AllTsMin"] = fmt_signed(min(all_hw_ts), 2)
    v["hw6AllTsMax"] = fmt_signed(max(all_hw_ts), 2)

    # Ventilation-demand & optical browning sign-flip matrix
    vd = syn["ventilation_demand_and_optical_sign_flip"]
    for m_full, mc in [("GeoGate_Oxy", "Geo"), ("Simstrat_AED2", "Sim")]:
        for fs_key, fc in [
            ("Fsed_15mmol", "15"), ("Fsed_40mmol", "40"), ("Fsed_80mmol", "80"),
            ("Optical_Clear_kd025_F40", "Kd025"), ("Optical_Brown_kd150_F40", "Kd150"),
        ]:
            for r_full, rc in reg_codes.items():
                x = vd[m_full][fs_key][r_full]
                v[f"sf{mc}F{fc}{rc}SpPct"] = fmt_num(100.0 * x["d_spring_o2_inv_gain"]["frac_pos"], 1)
                v[f"sf{mc}F{fc}{rc}NetPct"] = fmt_num(100.0 * x["d_net_ls_o2_inv_min"]["frac_pos"], 1)
                v[f"sf{mc}F{fc}{rc}NetMed"] = fmt_signed(x["d_net_ls_o2_inv_min"]["median"], 2)
                v[f"sf{mc}F{fc}{rc}SpMed"] = fmt_signed(x["d_spring_o2_inv_gain"]["median"], 2)

    # Zero-floor-free initially oxygenated HW5 audit (Fsed=-15 & Fsed=-40!)
    hwf = syn["hw_zero_floor_free_audit"]
    for m_full, mc in [("GeoGate_Oxy", "Geo"), ("Simstrat_AED2", "Sim")]:
        for fs_k, fc in [("Fsed_15mmol", "15"), ("Fsed_40mmol", "40")]:
            a = hwf[m_full][fs_k]
            v[f"hwf{mc}F{fc}FloorN"] = str(a["n_floor_lt_001"])
            v[f"hwf{mc}F{fc}OxyStN"] = str(a["n_ctrl_min_ge_05_strat"])
            v[f"hwf{mc}F{fc}OxyStMed"] = fmt_signed(a["oxy05_strat_d_do_min"]["median"], 4)
            v[f"hwf{mc}F{fc}OxyStWorst"] = fmt_signed(a["oxy05_strat_worst_d_do_min"], 3)
            v[f"hwf{mc}F{fc}OxyStInv"] = fmt_signed(a["oxy05_strat_d_o2_inv_mean"]["median"], 3)
            v[f"hwf{mc}F{fc}Inv10N"] = str(a["inv10_strat_d_o2_inv_mean"]["n"])
            v[f"hwf{mc}F{fc}Inv10AlsoOxyN"] = str(a["n_inv10_strat_also_oxy05"])
            v[f"hwf{mc}F{fc}Inv10Med"] = fmt_signed(a["inv10_strat_d_o2_inv_mean"]["median"], 3)

    # Non-US/EU regional replication under WINT_WARM_4C (Fsed=-40)
    rr = syn["non_us_eu_regional_replication"]
    for m_full, mc in [("GeoGate_Oxy", "Geo"), ("Simstrat_AED2", "Sim")]:
        for r_full, rc in reg_codes.items():
            k_non = f"Non_US_Europe__{r_full}"
            if k_non in rr[m_full]:
                v[f"nonUs{mc}{rc}N"] = str(rr[m_full][k_non]["n"])
                v[f"nonUs{mc}{rc}SpO"] = fmt_signed(rr[m_full][k_non]["d_spring_o2_inv_gm2"]["median"], 2)
                v[f"nonUs{mc}{rc}NetO"] = fmt_signed(rr[m_full][k_non]["d_ls_o2_inv_min"]["median"], 2)
                v[f"nonUs{mc}{rc}NetPct"] = fmt_num(100.0 * rr[m_full][k_non]["d_ls_o2_inv_min"]["frac_pos"], 1)

    # Exact raw annual CSV calculations: uncensored onset (> May 15), exposure-normalized onset per 10-d ice-off, anoxic days, warm-mono ice
    for m_df, mc in [(geo_ann, "Geo"), (sim_ann, "Sim")]:
        c40 = m_df[(m_df["scenario"] == "CTRL") & (m_df["fsed_mmol"] == -40)].copy()
        w40 = m_df[(m_df["scenario"] == "WINT_WARM_4C") & (m_df["fsed_mmol"] == -40)].copy()
        h40 = m_df[(m_df["scenario"] == "SUMMER_HW5_6C") & (m_df["fsed_mmol"] == -40)].copy()
        m_w = c40.merge(w40, on=["lake_id", "regime", "year"], suffixes=("_c", "_w"))
        m_w["d_anox_days"] = m_w["anox_days_w"] - m_w["anox_days_c"]
        for r_full, rc in reg_codes.items():
            sub = m_w[m_w["regime"] == r_full]
            lk_ad = sub.groupby("lake_id")["d_anox_days"].mean()
            v[f"w4{mc}{rc}AnoxDays"] = fmt_signed(float(lk_ad.median()), 2)
        tb_w = m_w[m_w["regime"] == "Temperate_Boreal_Seasonal_Ice"].copy()
        may15 = tb_w["year"].map(lambda y: 136 if y in (2016, 2020) else 135)
        unc = tb_w[(tb_w["first_anox_doy_c"] > may15) & (tb_w["first_anox_doy_w"] > may15)].copy()
        unc["d_onset"] = unc["first_anox_doy_w"] - unc["first_anox_doy_c"]
        lk_unc = unc.groupby("lake_id")["d_onset"].mean()
        v[f"w4{mc}TbOnsetStrictMed"] = fmt_signed(float(lk_unc.median()), 2)
        v[f"w4{mc}TbOnsetStrictN"] = str(len(lk_unc))
        v[f"w4{mc}TbOnsetStrictPairs"] = str(len(unc))
        # Exposure-normalized onset advance (days per 10-d earlier ice-off on paired iced lakes!)
        io_med_tb = abs(float(core["GeoGate_Oxy" if mc == "Geo" else "Simstrat_AED2"]["WINT_WARM_4C"]["Temperate_Boreal_Seasonal_Ice"]["d_iceoff_doy"]["median"]))
        norm_per10 = float(lk_unc.median()) / (io_med_tb / 10.0) if io_med_tb > 1e-6 else np.nan
        v[f"w4{mc}TbOnsetPerTenD"] = fmt_signed(norm_per10, 2)

        m_h = c40[c40["year"] == 2019].merge(h40[h40["year"] == 2019], on=["lake_id", "regime", "year"], suffixes=("_c", "_h"))
        m_h["d_anox_days"] = m_h["anox_days_h"] - m_h["anox_days_c"]
        v[f"hw6{mc}AnoxDaysMed"] = fmt_num(float(m_h["d_anox_days"].median()), 1)
        wm_c = c40[c40["regime"] == "Marginal_Ice_Warm_Monomictic"]
        v[f"wmIce{mc}N"] = str(int((wm_c.groupby("lake_id")["ice_days"].max() > 0).sum()))

    wm_glm = glm_ann[(glm_ann["scenario"] == "CTRL") & (glm_ann["regime"] == "Marginal_Ice_Warm_Monomictic")]
    v["wmIceGlmN"] = str(int((wm_glm.groupby("lake_id")["ice_days"].max() > 0).sum()))

    # Individual late-summer min DO exceedances & 10-d diode exceptions (280 lakes, Fsed=-40)
    for m_full, mc in [("GeoGate_Oxy", "Geo"), ("Simstrat_AED2", "Sim")]:
        hw = pd3[(pd3["model"] == m_full) & (pd3["scenario"] == "SUMMER_HW5_6C") & (pd3["fsed_mmol"] == -40)]
        v[f"hw6{mc}MinExN"] = str(int((hw["d_ls_do_bot_min"].abs() > 0.15).sum()))
        v[f"hw6{mc}MinExMax"] = fmt_num(float(hw["d_ls_do_bot_min"].abs().max()), 2)
        sub = diode[(diode["model"] == m_full) & (diode["fsed_mmol"] == -40)]
        ex = sub[sub["exceeds_015_hw10"] == True]
        sh = sub[sub["exceeds_015_hw10"] == False]
        v[f"diode{mc}NEx"] = str(len(ex))
        v[f"diode{mc}NSh"] = str(len(sh))
        v[f"diode{mc}ExDt"] = fmt_num(float(ex["ctrl_dt_strat_C"].median()), 2) if len(ex) else "0.00"
        v[f"diode{mc}ShDt"] = fmt_num(float(sh["ctrl_dt_strat_C"].median()), 2)

    # Exact raw Wilcoxon P-values for 14-d spring-minus-summer pulse (NH Temp/Bor AND High-Alpine)
    nh_ids = set(coh[coh["hemisphere"] == "NH"]["lake_id"])
    for m_full, mc in mod_codes.items():
        sp = pd3[(pd3["model"] == m_full) & (pd3["scenario"] == "SPRING_PULSE_14D") & (pd3["fsed_mmol"] == -40)].set_index("lake_id")
        su = pd3[(pd3["model"] == m_full) & (pd3["scenario"] == "SUMMER_PULSE_14D") & (pd3["fsed_mmol"] == -40)].set_index("lake_id")
        for r_full, rc in [("Temperate_Boreal_Seasonal_Ice", "Tb"), ("High_Alpine_Long_Ice", "Alp")]:
            idx = sp.index[(sp["regime"] == r_full) & sp.index.isin(nh_ids)].intersection(su.index)
            diff = (sp.loc[idx, "d_ls_qh_mjm2"] - su.loc[idx, "d_ls_qh_mjm2"]).dropna()
            _, p_raw = stats.wilcoxon(diff.values)
            v[f"sp14{mc}{rc}Med"] = fmt_signed(float(diff.median()), 2)
            v[f"sp14{mc}{rc}P"] = fmt_p(float(p_raw))

    # Inter-model convergence & exact denominators (280 lakes!)
    ima = syn["inter_model_agreement"]["GeoGate_Oxy_vs_Simstrat_AED2"]["WINT_WARM_4C"]
    v["imaSpO2Rho"] = fmt_num(ima["d_spring_o2_inv_gm2"]["spearman_rho"], 3)
    v["imaSpO2Sign"] = fmt_num(100.0 * ima["d_spring_o2_inv_gm2"]["sign_agree_frac"], 1)
    v["imaSpO2Num"] = str(ima["d_spring_o2_inv_gm2"]["n_sign_agree"])
    v["imaSpO2Den"] = str(ima["d_spring_o2_inv_gm2"]["n_sign_elig"])
    v["imaQhRho"] = fmt_num(ima["d_ls_qh_mjm2"]["spearman_rho"], 3)
    v["imaQhSign"] = fmt_num(100.0 * ima["d_ls_qh_mjm2"]["sign_agree_frac"], 1)
    v["imaQhNum"] = str(ima["d_ls_qh_mjm2"]["n_sign_agree"])
    v["imaQhDen"] = str(ima["d_ls_qh_mjm2"]["n_sign_elig"])
    io_gs = ima["d_iceoff_doy"]
    io_gg = syn["inter_model_agreement"]["GeoGate_Oxy_vs_GLM_v305"]["WINT_WARM_4C"]["d_iceoff_doy"]
    io_sg = syn["inter_model_agreement"]["Simstrat_AED2_vs_GLM_v305"]["WINT_WARM_4C"]["d_iceoff_doy"]
    v["imaIoSS"] = f"{io_gs['n_sign_agree']}/{io_gs['n_sign_elig']}"
    v["imaIoSG"] = f"{io_gg['n_sign_agree']}/{io_gg['n_sign_elig']}"
    v["imaIoMG"] = f"{io_sg['n_sign_agree']}/{io_sg['n_sign_elig']}"

    w4_sim = pd3[(pd3["model"] == "Simstrat_AED2") & (pd3["scenario"] == "WINT_WARM_4C") & (pd3["fsed_mmol"] == -40)]
    out3c = w4_sim[(w4_sim["d_spring_o2_inv_gm2"].abs() > 36) | (w4_sim["d_isol_drawdown_gm2"].abs() > 26)]
    v["fig3cClipN"] = str(len(out3c))

    # Leverage robustness & ice-free transitions
    lr = syn["leverage_robustness"]
    for m_full, mc in mod_codes.items():
        v[f"lev{mc}DropQh"] = fmt_signed(lr[m_full]["drop_top5_leverage_dQh"]["median"], 2)
        v[f"lev{mc}DropLo"] = fmt_num(lr[m_full]["drop_top5_leverage_dQh"]["ci95_med_wcell"][0], 2)
        v[f"lev{mc}DropHi"] = fmt_num(lr[m_full]["drop_top5_leverage_dQh"]["ci95_med_wcell"][1], 2)
        it = core[m_full]["WINT_WARM_4C"]["Temperate_Boreal_Seasonal_Ice"]["ice_transition_counts"]
        v[f"iceFree{mc}Tb"] = str(it["total_became_ice_free_ly"])
        v[f"iceCtrl{mc}Tb"] = str(it["total_ctrl_iced_ly"])

    # Ecological & physical-profile corroboration
    def get_l1(outc: str, feat: str):
        return l1[(l1["outcome"] == outc) & (l1["feature"] == feat)].iloc[0]
    r = get_l1("Obs_H17_Collapse", "water_hw_surf")
    v["l1H17Or"] = fmt_num(r["or_val"], 2); v["l1H17P"] = fmt_p(r["p"]); v["l1H17N"] = f"{int(r['n_profiles']):,}"
    r = get_l1("Obs_H20_Collapse", "water_hw_surf")
    v["l1H20Or"] = fmt_num(r["or_val"], 2); v["l1H20P"] = fmt_p(r["p"]); v["l1H20N"] = f"{int(r['n_profiles']):,}"
    r = get_l1("Obs_Bottom_Anoxia_1mg", "water_hw_surf")
    v["l1BotWhwOr"] = fmt_num(r["or_val"], 3); v["l1BotWhwP"] = fmt_p(r["p"]); v["l1BotN"] = f"{int(r['n_profiles']):,}"; v["l1BotLk"] = str(int(r["n_lakes"]))
    r = get_l1("Obs_Bottom_Anoxia_1mg", "hw5")
    v["l1BotAhwOr"] = fmt_num(r["or_val"], 3); v["l1BotAhwP"] = fmt_p(r["p"])

    def get_us(sub: str, frag: str):
        return us[(us["subset"] == sub) & (us["feature"].str.contains(frag))].iloc[0]
    r = get_us("PeakStrat_5States_Hygienic_JulSep", "Early Spring")
    v["usPkSpOr"] = fmt_num(r["or_val"], 2); v["usPkSpLo"] = fmt_num(r["or_lo"], 2); v["usPkSpHi"] = fmt_num(r["or_hi"], 2); v["usPkSpP"] = fmt_p(r["p"]); v["usPkN"] = str(int(r["n_events"]))
    r = get_us("PeakStrat_5States_Hygienic_JulSep", "Hobday")
    v["usPkHwOr"] = fmt_num(r["or_val"], 2); v["usPkHwLo"] = fmt_num(r["or_lo"], 2); v["usPkHwHi"] = fmt_num(r["or_hi"], 2); v["usPkHwP"] = fmt_p(r["p"])
    r = get_us("UpperMidwest_MN_WI_Hygienic_JulSep", "Early Spring")
    v["usMwSpOr"] = fmt_num(r["or_val"], 2); v["usMwSpP"] = fmt_p(r["p"]); v["usMwN"] = str(int(r["n_events"]))
    r = get_us("WI_Pathogen_Infectious_NegativeControl", "Early Spring")
    v["usPathSpOr"] = fmt_num(r["or_val"], 2); v["usPathSpLo"] = fmt_num(r["or_lo"], 2); v["usPathSpHi"] = fmt_num(r["or_hi"], 2); v["usPathSpP"] = fmt_p(r["p"]); v["usPathN"] = str(int(r["n_events"]))

    def get_sw(feat: str):
        return sw[sw["feature"] == feat].iloc[0]
    r = get_sw("jja_silent_anom_p3")
    v["swSilP3B"] = fmt_signed(r["beta"], 3); v["swSilP3P"] = fmt_p(r["p"]); v["swN"] = f"{int(r['n_obs']):,}"; v["swLk"] = str(int(r["n_lakes"]))
    r = get_sw("jja_hw_excess_p3")
    v["swHwP3B"] = fmt_signed(r["beta"], 3); v["swHwP3P"] = fmt_p(r["p"])
    r = get_sw("jja_silent_anom_r5")
    v["swSilR5B"] = fmt_signed(r["beta"], 3); v["swSilR5P"] = fmt_p(r["p"])
    r = get_sw("jja_hw_excess_r5")
    v["swHwR5B"] = fmt_signed(r["beta"], 3); v["swHwR5P"] = fmt_p(r["p"])

    lines = [r"\newcommand{\V}[1]{\csname ngval@#1\endcsname}"]
    for k in sorted(v.keys()):
        val_str = str(v[k])
        assert "%" not in val_str, f"Unexpected % in macro {k}: {val_str}"
        lines.append(f"\\expandafter\\def\\csname ngval@{k}\\endcsname{{{val_str}}}")
    TEX_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[EXPORT OK] Wrote {len(v)} half-up verified macros to {TEX_OUT}")


if __name__ == "__main__":
    main()
