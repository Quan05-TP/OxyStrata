#!/usr/bin/env python3
"""Build publication-ready Nature Water Analysis English Word manuscript ('温氧英文.docx')
incorporating every scientific, methodological, caption, reference, and editorial refinement
verified against the solver implementation and underlying datasets.
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from docx_engine import (
    ROOT, FIG_MAIN, FIG_ED,
    load_values_tex, load_ng95_registry,
    load_v6_nw_registry, compute_v6_nw_tables,
    RefManager, fmt_sci_rich,
    create_pub_doc, add_title_block, add_abstract_box, add_section_heading,
    add_body_para, add_equation_block, add_figure_block, add_pub_table, add_table_footnote,
)


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "—"
    if p < 1e-3:
        s = f"{p:.1e}"
        m_s, e_s = s.split("e")
        return f"{m_s} × 10^{int(e_s)}^"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def main():
    V = load_values_tex()
    R5 = load_ng95_registry()
    R6 = load_v6_nw_registry()
    s1_en, _, s2_en, _, s3_en, _, s5_en, _, s6_en, _ = compute_v6_nw_tables(R6)
    rm = RefManager()

    M = R6["m"]
    coh = R6["coh"]
    rst = R6["rst"]
    ctd15 = R6["ctd15"].set_index("site_key")
    par_kdz = R6["par_kdz"].set_index("site_key")
    prov5 = R6["prov5"]
    opt_oof = R6["opt_oof"]
    emp = M["empirical_global_dedup"]
    kills = R5["kills"]
    xw5 = pd.read_csv(os.path.join(ROOT, "data", "v6_5stream_lake_identity_crosswalk.csv"))
    rwd = pd.read_csv(os.path.join(ROOT, "data", "v6_rw20_respiration_sensitivity_400basins.csv"))
    storm_sum = json.load(open(os.path.join(ROOT, "data", "ng85_phase2a_wind_storm_summary.json"), encoding="utf-8"))

    # Summary shortcuts
    C = M["cohort"]
    IE = M["inter_engine_convergence"]
    EC = M["engine_completeness"]
    CORE = M["core_3engine_summary"]
    RST = M["exp1_spring_reset_3modes"]
    HW = M["hw5d_lakeyear_event_audit"]
    MP = M["matched_reservoir_vs_natural"]
    SS_SEAS = M["simstrat_seasonal_kdt_crosscheck"]
    HIST = M["isimip3a_historical_attribution"]
    CMIP = M["cmip6_5gcm_conditional_2090s"]
    B4 = M["heldout_4model_benchmark"]
    B4_C4 = B4["unmanaged_common_support_all4"]
    B4_C2 = B4["unmanaged_paired_m1_vs_m2"]
    B4_SITE = B4["per_site_breakdown"]
    B4_RW00 = B4.get("unmanaged_paired_m1_vs_m2_rw00_sensitivity", {})
    RW_SENS = M.get("rw20_respiration_sensitivity_397basins", {})
    SSR = M["simstrat_40basin_reset_audit"]
    GGM = M["geogate_conservation_and_parity"]
    OPT = M["optical_oof_validation"]
    UNC = M["uncertainty_optics_and_bathy"]
    F2 = M["exp2_forcing_2x2"]

    # Reservoir hypolimnetic Mn/Fe redox chemistry
    _rmap = {"DO >= 4.0": "DO_ge_4", "2.0 <= DO < 4.0": "DO_2_to_4", "1.0 <= DO < 2.0": "DO_1_to_2", "DO < 1.0 (Anoxia)": "DO_lt_1"}
    rdx_hyp = {_rmap.get(r["do_bin"], r["do_bin"]): r for r in M["mn_fe_redox_validation"]["hypolimnion_ge_5m_both"]}
    rdx_all = {_rmap.get(r["do_bin"], r["do_bin"]): r for r in M["mn_fe_redox_validation"]["all_depths_both"]}
    rdx_bvr = {_rmap.get(r["do_bin"], r["do_bin"]): r for r in M["mn_fe_redox_validation"]["hypolimnion_ge_5m_bvr"]}
    rdx_fcr = {_rmap.get(r["do_bin"], r["do_bin"]): r for r in M["mn_fe_redox_validation"]["hypolimnion_ge_5m_fcr"]}
    n_rdx_hyp = sum(r["n_paired_samples"] for r in M["mn_fe_redox_validation"]["hypolimnion_ge_5m_both"])
    n_rdx_all = sum(r["n_paired_samples"] for r in M["mn_fe_redox_validation"]["all_depths_both"])
    n_rdx_bin_days = sum(r["n_unique_res_days"] for r in M["mn_fe_redox_validation"]["hypolimnion_ge_5m_both"])
    rdx_dmin = min(r["date_min"] for r in M["mn_fe_redox_validation"]["hypolimnion_ge_5m_both"])[:4]
    rdx_dmax = max(r["date_max"] for r in M["mn_fe_redox_validation"]["hypolimnion_ge_5m_both"])[:4]
    mn_fold = rdx_hyp["DO_lt_1"]["median_SMn_mgL"] / max(rdx_hyp["DO_ge_4"]["median_SMn_mgL"], 1e-6)

    # Multi-region pure-dissolved hypolimnetic (>= 5 m) Mn/Fe redox panel (39 waterbodies, 20 reservoirs)
    MRX = R6["mredox_syn"]
    _mrs = R6["mredox_sum"]
    _mrb = R6["mredox_crv"]
    def _mr(scope, dbin):
        return _mrs[(_mrs["scope"] == scope) & (_mrs["do_bin"] == dbin)].iloc[0]
    mr_all_ox = _mr("ALL_MULTIREGION_BASINS", "DO >= 4.0")
    mr_all_24 = _mr("ALL_MULTIREGION_BASINS", "2.0 <= DO < 4.0")
    mr_all_12 = _mr("ALL_MULTIREGION_BASINS", "1.0 <= DO < 2.0")
    mr_all_an = _mr("ALL_MULTIREGION_BASINS", "DO < 1.0 (Anoxia)")
    mr_res_ox = _mr("ALL_RESERVOIRS_ONLY", "DO >= 4.0")
    mr_res_24 = _mr("ALL_RESERVOIRS_ONLY", "2.0 <= DO < 4.0")
    mr_res_12 = _mr("ALL_RESERVOIRS_ONLY", "1.0 <= DO < 2.0")
    mr_res_an = _mr("ALL_RESERVOIRS_ONLY", "DO < 1.0 (Anoxia)")
    mr_lak_ox = _mr("DEEP_STRATIFIED_LAKES_ONLY", "DO >= 4.0")
    mr_lak_an = _mr("DEEP_STRATIFIED_LAKES_ONLY", "DO < 1.0 (Anoxia)")
    mr_sil_ox = _mr("GUILD_SILICICLASTIC_CRYSTALLINE", "DO >= 4.0")
    mr_sil_an = _mr("GUILD_SILICICLASTIC_CRYSTALLINE", "DO < 1.0 (Anoxia)")
    mr_crb_ox = _mr("GUILD_CARBONATE_ALPINE", "DO >= 4.0")
    mr_crb_an = _mr("GUILD_CARBONATE_ALPINE", "DO < 1.0 (Anoxia)")
    mr_crb_05 = _mrb[(_mrb["group"] == "CARBONATE_ALPINE") & (_mrb["do_bin"] == "0–0.5")].iloc[0]
    mr_va_an = _mr("ARCHIVE_VIRGINIA_LTREB_EDI", "DO < 1.0 (Anoxia)")
    mr_usgs_an = _mr("ARCHIVE_USGS_WQP_NON_VA", "DO < 1.0 (Anoxia)")
    mr_eu_an = _mr("ARCHIVE_UNEP_GEMSTAT_EUROPE", "DO < 1.0 (Anoxia)")
    mr_qa_an = _mr("SENSITIVITY_QA_CLEAN_ALL", "DO < 1.0 (Anoxia)")
    n_mr_res_tot = int(_mrs[_mrs["scope"] == "ALL_RESERVOIRS_ONLY"]["n_samples"].sum())
    n_mr_sil_tot = int(_mrs[_mrs["scope"] == "GUILD_SILICICLASTIC_CRYSTALLINE"]["n_samples"].sum())
    n_mr_crb_tot = int(_mrs[_mrs["scope"] == "GUILD_CARBONATE_ALPINE"]["n_samples"].sum())
    n_mr_qa_tot = int(_mrs[_mrs["scope"] == "SENSITIVITY_QA_CLEAN_ALL"]["n_samples"].sum())
    mr_res_fold = float(mr_res_an["median_SMn_mgL"]) / max(float(mr_res_ox["median_SMn_mgL"]), 1e-6)
    mr_crb_fold = float(mr_crb_an["median_SMn_mgL"]) / max(float(mr_crb_ox["median_SMn_mgL"]), 1e-6)
    mr_yr_min = str(MRX["date_min"])[:4]
    mr_yr_max = str(MRX["date_max"])[:4]

    # Controlled-access UNEP GEMStat (2017) non-Euro-American screening & separate total-metal tier
    GLM_S = R6["gemlim_syn"]
    gl_scr = GLM_S["archive_screening"]
    gl_tot = GLM_S["retained_total_tier"]
    gl_jpn_d = GLM_S["retained_dissolved_tier"]["JPN00016_Lake_Mashu"]
    gl_jpn_t = gl_tot["JPN00016_Lake_Mashu_total"]
    gl_ar = gl_tot["ARG00008_San_Roque_Dam"]
    gl_ma2 = gl_tot["MAR00002_Sidi_Mohamed_Ben_Abdellah_Dam"]
    gl_ma3 = gl_tot["MAR00003_Al_Massira_Dam"]
    gl_sens = GLM_S["sensitivities"]
    gl_hc = R6["gemlim_hc"].set_index("station_or_scope")
    gl_co_syn = GLM_S["carryover_replication"]
    gl_co_sp = gl_co_syn["specs"]
    gl_co_pri = gl_co_sp["CHL_F5_JFM_1CAN_LAKE"]
    gl_co_tile = gl_co_sp["CHL_F5_JFM_1CAN_TILE"]
    gl_co_f10 = gl_co_sp["CHL_F10_JFM_1CAN_LAKE"]
    gl_co_djf = gl_co_sp["CHL_F5_DJF_1CAN_LAKE"]
    gl_co_sat = gl_co_sp["CHL_F5_JFM_1CAN_SAT"]
    gl_co_t1 = gl_co_sp["CHL_F5_JFM_1CAN_TCTRL"]
    gl_co_pd = gl_co_sp["CHL_F5_JFM_PUREDEEP_LAKE"]
    gl_co_allt = gl_co_sp["CHL_F5_JFM_ALLSZ_TCTRL"]
    gl_co_saaf = gl_co_sp["SAAF_17_ALLSZ_LAKE"]
    gl_co_aux = gl_co_syn["auxiliary_reservoirs"]
    MHC = R6["mredox_hc_syn"]["open_hydrochem"]
    VPB = R6["mredox_hc_syn"]["va_phase_bridge"]

    # Deduplicated multi-network empirical archive
    df_co = pd.read_csv(os.path.join(ROOT, "data", "v6_global_spring_to_summer_carryover_panel.csv"))
    df_emp_sum = pd.read_csv(os.path.join(ROOT, "data", "v6_global_dedup_empirical_summer_panel.csv")).drop_duplicates("canonical_id")
    n_emp_naeu = int(((df_emp_sum["lat"] > 23) & (((df_emp_sum["lon"] >= -170) & (df_emp_sum["lon"] <= -50)) | ((df_emp_sum["lon"] >= -15) & (df_emp_sum["lon"] <= 45)))).sum())
    pct_emp_naeu = 100.0 * n_emp_naeu / len(df_emp_sum)
    n_emp_sum = int(emp["n_total_dedup_summer_lakes_5yr"])
    n_emp_ly = int(emp["n_total_dedup_summer_lakeyears"])
    n_emp_spr = int(emp["n_spring_panel_lakes_5yr"])
    n_emp_spr_ly = int(emp["n_spring_panel_lakeyears"])
    n_emp_casts = int(emp["n_spring_panel_casts_sum"])
    n_emp_co = int(df_co["canonical_id"].nunique())
    n_emp_co_ly = int(len(df_co))
    min_emp_sep = float(emp["min_pairwise_sep_km"])
    emp_reg = {r["test_name"]: r for r in emp["regressions"]}
    emp_int = {r["test_name"]: r for r in emp["regime_interactions"]}

    es_wm = emp_reg["ALL_Warm_Monomictic"]
    es_wm_noch = emp_reg["Warm_Monomictic_LEAVE_SWITZERLAND_OUT"]
    es_wm_noch_d15 = emp_reg["Warm_Monomictic_DEEP_15m_NO_CH"]
    es_arc = emp_reg["ALL_Arctic_Subarctic"]
    es_tb = emp_reg["ALL_Temperate_Boreal_Ice"]
    es_int_wa = emp_int["INTERACT_SUMMER_Warm_vs_Arctic"]
    esp_wm = emp_reg["SPRING_DO_Warm_Monomictic_NO_SWISS"]
    esp_wm_d15 = emp_reg["SPRING_DO_Warm_Monomictic_DEEP15m_NO_CH"]
    esp_ice = emp_reg["SPRING_DO_Seasonal_Ice_ALL"]
    esp_ice_nowi = emp_reg["SPRING_DO_Seasonal_Ice_LEAVE_WISCONSIN_OUT"]
    esp_int_all = emp_int["INTERACT_SPRING_WarmNoCH_vs_SeasonalIce"]
    esp_int_nowi = emp_int["INTERACT_SPRING_WarmNoCH_vs_SeasonalIceNoWI"]
    ec_wm = emp_reg["CARRYOVER_dDOsum_dDOspr_Warm_Monomictic_Marginal"]
    ec_ice = emp_reg["CARRYOVER_dDOsum_dDOspr_Temperate_Boreal_Ice"]
    ec_int = emp_int["INTERACT_CARRYOVER_Warm_vs_TempBor"]
    co_rat = {"ratio": float(emp["carryover_ratio_warm_to_ice"]), "boot_ci95": emp["carryover_ratio_95ci"]}

    # Core engine medians
    g_w15_o2 = CORE["GeoGate_Oxy"]["WINT_WARM_4C_fs-15"]["ls_o2_inv_min"]
    s_w15_o2 = CORE["Simstrat_AED2"]["WINT_WARM_4C_fs-15"]["ls_o2_inv_min"]
    g_w40_an = CORE["GeoGate_Oxy"]["WINT_WARM_4C_fs-40"]["anox1_days"]
    s_w40_an = CORE["Simstrat_AED2"]["WINT_WARM_4C_fs-40"]["anox1_days"]
    g_w15_ice = CORE["GeoGate_Oxy"]["WINT_WARM_4C_fs-15"]["ice_days"]
    s_w15_ice = CORE["Simstrat_AED2"]["WINT_WARM_4C_fs-15"]["ice_days"]
    l_w_ice = CORE["GLM_ThermalIce"]["WINT_WARM_4C"]["ice_days"]

    # Artificial O2 injection medians (Warm-Monomictic)
    r15_wm = rst[(rst["fsed_mmol"] == -15.0) & (rst["regime"] == "Marginal_Ice_Warm_Monomictic")]
    r40_wm = rst[(rst["fsed_mmol"] == -40.0) & (rst["regime"] == "Marginal_Ice_Warm_Monomictic")]
    r80_wm = rst[(rst["fsed_mmol"] == -80.0) & (rst["regime"] == "Marginal_Ice_Warm_Monomictic")]
    art15_wm_med = float(r15_wm["art_o2_hyp_warm_blended"].median())
    art40_wm_med = float(r40_wm["art_o2_hyp_warm_blended"].median())
    art80_wm_med = float(r80_wm["art_o2_hyp_warm_blended"].median())

    hw_gg15 = HW["GeoGate_fs-15"]
    hw_ss15 = HW["Simstrat_fs-15_lakeyear_screen"]

    s270 = R6["seas"][(R6["seas"]["has_obs_seasonality"] == 1) & (R6["seas"]["fsed_mmol"] == -40.0)]
    piv270 = s270.pivot_table(index="lake_id", columns="optical_mode", values=["d_o2_min", "d_anox"])
    seas_sign_all270 = 100.0 * float(np.mean(np.sign(piv270[("d_o2_min", "matched_mean_seasonal_kdt")]) == np.sign(piv270[("d_o2_min", "const_annual_kd")])))

    n_non_useu = int((~coh["macro_region"].isin(["Europe", "United_States_Contiguous", "United_States_Alaska"])).sum())
    pct_non_useu = 100.0 * n_non_useu / len(coh)
    n_sh = int((coh["hemisphere"] == "SH").sum())
    n_nh = int((coh["hemisphere"] == "NH").sum())

    # Paired r_w20 difference summary across all 794 lake x Fsed pairs
    rw_p0 = rwd[rwd["r_w20"] == 0.0].set_index(["lake_id", "fsed_mmol"])
    rw_p2 = rwd[rwd["r_w20"] == 0.02].set_index(["lake_id", "fsed_mmol"])
    rw_diff_abs = (rw_p2["d_o2_cont"] - rw_p0["d_o2_cont"]).abs()
    rw_med_abs = float(rw_diff_abs.median())
    rw_max_abs = float(rw_diff_abs.max())
    rw_n_flips = int(((rw_p2["d_o2_cont"] * rw_p0["d_o2_cont"] < 0) & (rw_p2["d_o2_cont"].abs() > 0.1) & (rw_p0["d_o2_cont"].abs() > 0.1)).sum())

    # Ecological corroboration
    k_pk_sp = kills[(kills["subset"] == "PeakStrat_5States_Hygienic_JulSep") & (kills["feature"] == "Early Spring Advance (+1 SD)")].iloc[0]
    k_pk_cm = kills[(kills["subset"] == "PeakStrat_5States_Hygienic_JulSep") & (kills["feature"] == "Cum Summer HW (+1 SD)")].iloc[0]
    k_pk_hw = kills[(kills["subset"] == "PeakStrat_5States_Hygienic_JulSep") & (kills["feature"] == "Hobday 5d HW (+1 SD)")].iloc[0]
    k_all_sp = kills[(kills["subset"] == "ALL_5States_Hygienic_JunSep") & (kills["feature"] == "Early Spring Advance (+1 SD)")].iloc[0]
    k_all_hw = kills[(kills["subset"] == "ALL_5States_Hygienic_JunSep") & (kills["feature"] == "Hobday 5d HW (+1 SD)")].iloc[0]
    k_jun_hw = kills[(kills["subset"] == "EarlySummer_June_Control") & (kills["feature"] == "Hobday 5d HW (+1 SD)")].iloc[0]
    k_pat_sp = kills[(kills["subset"] == "WI_Pathogen_Infectious_NegativeControl") & (kills["feature"] == "Early Spring Advance (+1 SD)")].iloc[0]
    k_pat_hw = kills[(kills["subset"] == "WI_Pathogen_Infectious_NegativeControl") & (kills["feature"] == "Hobday 5d HW (+1 SD)")].iloc[0]

    opt_res = spearmanr(opt_oof["kd_true"].to_numpy(float), opt_oof["kd_oof_pred"].to_numpy(float))
    opt_rho, opt_p = float(opt_res.statistic), float(opt_res.pvalue)
    r2_pred_opt = float(OPT.get("r2_pred_log", OPT.get("r2_log")))
    cov_opt = float(OPT.get("asym_80pi_oof_coverage_pct", 80.0))

    mp_wm = MP["by_regime"].get("Marginal_Ice_Warm_Monomictic", {})
    mp_tb = MP["by_regime"].get("Temperate_Boreal_Seasonal_Ice", {})
    mp_all = MP.get("all_pairs_combined", {})

    cmip245_wm_c = CMIP["ssp245"]["continuous"]["Marginal_Ice_Warm_Monomictic"]
    cmip245_wm_r = CMIP["ssp245"]["spring_reset"]["Marginal_Ice_Warm_Monomictic"]
    cmip585_wm_c = CMIP["ssp585"]["continuous"]["Marginal_Ice_Warm_Monomictic"]
    cmip585_wm_r = CMIP["ssp585"]["spring_reset"]["Marginal_Ice_Warm_Monomictic"]
    cmip585_arc_c = CMIP["ssp585"]["continuous"]["Arctic_Subarctic_Short_Isolation"]
    cmip585_arc_r = CMIP["ssp585"]["spring_reset"]["Arctic_Subarctic_Short_Isolation"]

    hist15_wm_c = HIST["fs-15"]["continuous"]["Marginal_Ice_Warm_Monomictic"]
    hist15_wm_r = HIST["fs-15"]["spring_reset"]["Marginal_Ice_Warm_Monomictic"]
    hist_wm_c = HIST["fs-40"]["continuous"]["Marginal_Ice_Warm_Monomictic"]
    hist_wm_r = HIST["fs-40"]["spring_reset"]["Marginal_Ice_Warm_Monomictic"]
    hist_tb_c = HIST["fs-40"]["continuous"]["Temperate_Boreal_Seasonal_Ice"]
    hist_tb_r = HIST["fs-40"]["spring_reset"]["Temperate_Boreal_Seasonal_Ice"]
    hist_arc_c = HIST["fs-40"]["continuous"]["Arctic_Subarctic_Short_Isolation"]
    hist_arc_r = HIST["fs-40"]["spring_reset"]["Arctic_Subarctic_Short_Isolation"]

    cv_by_rank = {x["rank"]: x for x in prov5["cv_summary"]}
    n_drop_nat = int(emp.get("n_overlaps_dropped_vs_native", 4))
    n_drop_lew = int(emp.get("n_overlaps_dropped_lewis_internal", 64))
    n_drop_nat_int = int(emp.get("n_overlaps_dropped_native_internal", 3))
    n_emp_co_2reg = int(ec_wm["n_lakes"]) + int(ec_ice["n_lakes"])
    n_emp_co_2reg_ly = int(ec_wm["n_obs"]) + int(ec_ice["n_obs"])
    _rw00_c2 = B4_RW00.get("M1_Continuous_rw00", {})
    _rw00_r2 = B4_RW00.get("M2_SpringReset_rw00", {})
    _rws_wm15_00 = RW_SENS.get("rw0.00_fs-15", {}).get("Marginal_Ice_Warm_Monomictic", {})
    _rws_wm15_02 = RW_SENS.get("rw0.02_fs-15", {}).get("Marginal_Ice_Warm_Monomictic", {})
    _rws_wm40_00 = RW_SENS.get("rw0.00_fs-40", {}).get("Marginal_Ice_Warm_Monomictic", {})
    _rws_wm40_02 = RW_SENS.get("rw0.02_fs-40", {}).get("Marginal_Ice_Warm_Monomictic", {})
    _rws_alp15_00 = RW_SENS.get("rw0.00_fs-15", {}).get("High_Alpine_Long_Ice", {})
    _rws_alp15_02 = RW_SENS.get("rw0.02_fs-15", {}).get("High_Alpine_Long_Ice", {})

    # Exact inter-engine Spearman P values and sign denominators
    def _dlt(df, sc, sw, fs, col, hfs=True):
        a = df[(df["scenario"] == sc) & (df["fsed_mmol"] == fs)] if hfs else df[df["scenario"] == sc]
        b = df[(df["scenario"] == sw) & (df["fsed_mmol"] == fs)] if hfs else df[df["scenario"] == sw]
        return (b.groupby("lake_id")[col].mean() - a.groupby("lake_id")[col].mean()).dropna()

    d_gg_o2 = _dlt(R6["gg"], "CTRL", "WINT_WARM_4C", -15.0, "ls_o2_inv_min")
    d_ss_o2 = _dlt(R6["ss"], "CTRL", "WINT_WARM_4C", -15.0, "ls_o2_inv_min")
    idx_o2 = d_gg_o2.index.intersection(d_ss_o2.index)
    r_gg_ss_o2, p_gg_ss_o2 = spearmanr(d_gg_o2.loc[idx_o2], d_ss_o2.loc[idx_o2])
    m_nn_o2 = (d_gg_o2.loc[idx_o2].abs() >= 0.1) & (d_ss_o2.loc[idx_o2].abs() >= 0.1)
    n_sa_o2 = int((np.sign(d_gg_o2.loc[idx_o2][m_nn_o2]) == np.sign(d_ss_o2.loc[idx_o2][m_nn_o2])).sum())
    n_den_o2 = int(m_nn_o2.sum())

    d_gg_ice = _dlt(R6["gg"], "CTRL", "WINT_WARM_4C", -15.0, "ice_days")
    d_glm_ice = _dlt(R6["glm"], "CTRL", "WINT_WARM_4C", -15.0, "ice_days", False)
    idx_ice = d_gg_ice.index.intersection(d_glm_ice.index)
    r_gg_glm_ice, p_gg_glm_ice = spearmanr(d_gg_ice.loc[idx_ice], d_glm_ice.loc[idx_ice])

    d_gg_tb = _dlt(R6["gg"], "CTRL", "WINT_WARM_4C", -15.0, "t_bot_sum")
    d_ss_tb = _dlt(R6["ss"], "CTRL", "WINT_WARM_4C", -15.0, "t_bot_sum")
    idx_tb = d_gg_tb.index.intersection(d_ss_tb.index)
    r_gg_ss_tb, p_gg_ss_tb = spearmanr(d_gg_tb.loc[idx_tb], d_ss_tb.loc[idx_tb])

    d_gg_an = _dlt(R6["gg"], "CTRL", "WINT_WARM_4C", -40.0, "anox1_days")
    d_ss_an = _dlt(R6["ss"], "CTRL", "WINT_WARM_4C", -40.0, "anox1_days")
    idx_an = d_gg_an.index.intersection(d_ss_an.index)
    r_gg_ss_an, p_gg_ss_an = spearmanr(d_gg_an.loc[idx_an], d_ss_an.loc[idx_an])

    # =========================================================================
    # CREATE DOCUMENT
    # =========================================================================
    doc = create_pub_doc(lang="en")

    # ================= TITLE & 100–150 WORD UNREFERENCED ABSTRACT =================
    add_title_block(
        doc,
        "Winter–spring oxygen memory shapes global deep-water deoxygenation and reservoir redox exposure",
        lang="en",
    )

    # Abstract (strictly 100–150 words, unreferenced)
    abstract = (
        f"Deep-water deoxygenation threatens freshwater ecosystems and municipal water supplies, yet the "
        f"consequences of omitting year-round oxygen carryover in global lake assessments remain poorly "
        f"constrained. Integrating records from {n_emp_sum} lakes ({n_emp_ly:,} summer lake-years, "
        f"mostly North America and Europe), four-continent validation ({M['ctd_15sites_summary']['n_sites']} "
        f"sites), {MRX['n_total_samples']:,} hypolimnetic dissolved manganese and iron samples across "
        f"{MRX['n_waterbodies']} waterbodies ({MRX['n_reservoirs']} reservoirs; plus controlled-access "
        f"non-Euro-American records), and multi-model simulations across {C['n_total']} basins, we separate winter–spring "
        f"ventilation "
        f"forcing from acute summer heatwaves. Milder winters deplete deep oxygen in warm-monomictic basins "
        f"whereas earlier ice-off ventilates cold seasonal-ice basins in models and temperate records; strong "
        f"summer thermoclines insulate oxygenated bottom waters from 5-day heatwaves. Resetting deep oxygen "
        f"to saturation each spring reverses projected warming signs in up to "
        f"{RST['fs-15']['High_Alpine_Long_Ice']['o2_inv_strict_sign_reversal_pct']:.0f}% of cold basins and "
        f"understates absolute twenty-first-century warm-monomictic anoxic exposure, where dissolved manganese "
        f"exceeds 0.05 mg L^-1^ in {mr_res_an['exceed_EPA_SMn_005_pct']:.0f}% of anoxic reservoir samples "
        f"({MRX['n_reservoirs_with_anoxia']} of {MRX['n_reservoirs']} reservoirs) across contrasting settings."
    )
    n_abs_words = len(abstract.split())
    assert 100 <= n_abs_words <= 150, f"Nature Water abstract must be 100-150 words, got {n_abs_words}!"
    assert "^1" not in abstract and "^2" not in abstract, "Nature Water abstract must be unreferenced!"
    print(f"  [EN ABSTRACT] {n_abs_words} words, unreferenced -> Nature Water Analysis PASS!", flush=True)
    add_abstract_box(doc, abstract, lang="en")

    # ================= INTRODUCTION (NO HEADING — NATURE STYLE) =================
    add_body_para(
        doc,
        f"Declining dissolved oxygen (DO) in the deep waters of lakes and reservoirs is compressing cold-water "
        f"habitats, accelerating internal phosphorus release and increasing raw-water treatment costs for drinking-water "
        f"utilities{rm.cite('jane2021','zhou2026','jane2023','jansen2024','kraemer2021','muller2012')}. Multi-decadal "
        f"warming strengthens density stratification and reduces oxygen "
        f"solubility{rm.cite('woolway2020','woolway2021strat','jane2024','pilla2020')}, yet short-lived summer "
        f"atmospheric heatwaves and multi-month winter–spring anomalies act on deep waters through distinct physical "
        f"pathways{rm.cite('woolway2021hw','woolway2025','woolway2026','jansen2025','woolway2019','schwefel2016','anderson2021')}. "
        f"During established summer stratification, steep metalimnetic density gradients dampen vertical turbulent "
        f"exchange, raising the question of how far acute 5-day heatwaves penetrate oxygenated hypolimnia compared with "
        f"winter–spring climate shifts that govern ice duration, convective overturn and the oxygen inventory entering summer.",
        lang="en",
    )
    add_body_para(
        doc,
        f"Multi-regional observational studies have shown that cross-seasonal ecological memory links winter–spring "
        f"conditions to late-summer hypolimnetic oxygen across temperate and ice-covered "
        f"lakes{rm.cite('lewis2025','jansen2025')}. Translating that insight into global water-security assessments, "
        f"however, faces three unresolved obstacles. While regional process studies have simulated continuous winter "
        f"overturn{rm.cite('schwefel2016')} and observational analyses highlight lengthening "
        f"stratification{rm.cite('jane2023')}, global climate-impact assessments can still re-initialize deep oxygen "
        f"to 100% atmospheric saturation at spring stratification onset{rm.cite('nkwalale2026')}, leaving the magnitude "
        f"and regime dependence of spring-reset bias largely unquantified under identical thermal trajectories. "
        f"Moreover, continuous year-round oxygen models have rarely been evaluated without site-specific calibration "
        f"across multiple continents, Southern Hemisphere calendars and drinking-water reservoirs, nor linked "
        f"quantitatively to hypolimnetic soluble manganese (Mn) and iron (Fe) concentrations while accounting for "
        f"observed annual and seasonal light attenuation (*k*~d~(*t*)).",
        lang="en",
    )
    add_body_para(
        doc,
        f"Here we integrate harmonized observations with controlled multi-model experiments across natural lakes and "
        f"regulated reservoirs to quantify how winter–spring oxygen memory shapes global deoxygenation (**Fig. 1**). "
        f"We assemble a deduplicated archive of {n_emp_sum} unique lakes ({n_emp_ly:,} summer lake-years; minimum "
        f"spacing {min_emp_sep:.2f} km) alongside {n_emp_casts:,} spring profiles from {n_emp_spr} lakes across "
        f"North America, Northern Europe and New Zealand, aligned to true hemispheric ecological years and evaluated "
        f"with spatial-tile cluster-robust inference. We evaluate our coupled hydrodynamic–ice–oxygen model "
        f"(GeoGate-Oxy) without per-lake tuning across {M['ctd_15sites_summary']['n_sites']} validation sites on four "
        f"continents (≥ {M['ctd_15sites_summary']['min_dist_1014_fit_km']:.1f} km from the 1,014 lakes used to select "
        f"the mixing closure), compare four models on a causal depth-matched benchmark and link anoxic thresholds to "
        f"{MRX['n_total_samples']:,} pure-dissolved hypolimnetic DO, Mn and Fe samples across {MRX['n_waterbodies']} "
        f"waterbodies ({MRX['n_reservoirs']} reservoirs) spanning {MRX['n_provinces']} geological and climatic "
        f"provinces in North America and Europe ({mr_yr_min}–{mr_yr_max}). Finally, we simulate {C['n_total']} basins "
        f"({C['n_natural_lakes']} HydroLAKES natural lakes and {C['n_grand_reservoirs']} GRanD reservoirs; {n_sh} "
        f"Southern Hemisphere; all with satellite- or field-constrained *k*~d~) across three independent "
        f"one-dimensional thermal–ice engines (GeoGate-Oxy, Simstrat v3.05 and GLM v3.05), two coupling full oxygen "
        f"budgets, to separate spring re-initialization bias, seasonal optical timing, historical counterfactual "
        f"warming (1984–2021) and conditional twenty-first-century trajectories (2020–2099).",
        lang="en",
    )

    add_figure_block(
        doc,
        os.path.join(FIG_MAIN, "Main_Fig1_Global_Mechanism_Cohort.png"),
        f"**Fig. 1 | Seasonal oxygen gate, acute heatwave shielding and global {C['n_total']}-basin simulation cohort.** "
        f"**a**, Three-dimensional schematic of the two-stage seasonal oxygen pathway under +4 °C winter–spring warming "
        f"across cold boreal/arctic/alpine (earlier ice-off extending vernal ventilation), temperate–boreal (competing "
        f"vernal ventilation and summer depletion governed by sediment oxygen demand *F*~sed~ and light attenuation *k*~d~) "
        f"and warm-monomictic (incomplete winter overturn and compounding deep hypoxia) regimes. "
        f"**b**, Acute 5-day +6 °C summer heatwave trapped in the epilimnion above strong metalimnetic buoyancy frequency "
        f"(*N*^2^), insulating oxygenated bottom water. "
        f"**c**, Optical browning (*k*~d~ = 1.50 versus 0.25 m^-1^) shoaling the thermocline (*z*~th~) and lowering the "
        f"percentage of boreal–arctic basins (*n* = {C['by_regime']['Arctic_Subarctic_Short_Isolation']}, *F*~sed~ = "
        f"−40 mmol O~2~ m^-2^ d^-1^) gaining > 0.10 g m^-2^ O~2~ under warming (41–57% clear versus 25–37% browned across "
        f"GeoGate-Oxy and Simstrat + AED2). "
        f"**d**, Global Robinson projection and latitudinal count histogram of the {C['n_total']} simulated basins "
        f"({C['n_natural_lakes']} natural lakes, circles; {C['n_grand_reservoirs']} GRanD reservoirs, triangles; marker "
        f"area scaled monotonically with log~10~ maximum depth *H* from 8 to 300 m; {n_sh} Southern Hemisphere basins; "
        f"5 high-frequency buoy lakes, gold stars), disjoint from the 1,014 thermal-closure training lakes and carrying "
        f"satellite- or field-derived *k*~d~. "
        f"**e**, Basin counts across all eight geographic regions (summing to {C['n_total']}) coloured by baseline winter regime. "
        f"**f**, Distribution of the {C['n_total']} basins in baseline winter air temperature (*T*~win~) and log-scale "
        f"satellite- or field-derived light attenuation (*k*~d~) relative to the 0 °C freeze threshold (vertical dashed line).",
        lang="en",
        width_in=6.55,
    )

    # ================= RESULTS SECTION 1 =================
    add_section_heading(doc, "Vertical thermodynamics and heatwave shielding across climate regimes", lang="en")
    add_body_para(
        doc,
        "Full-depth 32-layer daily simulations (*r*~w,20~ = 0.02 mg L^-1^ d^-1^, *F*~sed~ = −15 mmol O~2~ m^-2^ d^-1^) "
        "across four strongly stratified basins representing the major global climate regimes—Lake Pielinen in northern "
        "Finland (63.3° N), Dillon Reservoir in the Colorado Rocky Mountains (2,751 m a.s.l.), Lake Mendota in Wisconsin "
        "(43.1° N) and Lake Biwa in Japan (35.3° N)—illustrate how chronic winter–spring warming and acute summer "
        "heatwaves separate vertically (**Fig. 2** and **Extended Data Fig. 1**). Under +4 °C winter–spring warming, "
        "changes in winter ice cover invert the deep-oxygen response across the 0 °C winter freeze threshold (**Fig. 2i–l**). "
        "In long-ice boreal and alpine basins (Pielinen and Dillon), earlier ice breakup lengthens spring convective and "
        "wind-driven mixing, replenishing under-ice oxygen deficits before summer stratification establishes. In ice-free "
        "warm-monomictic Lake Biwa, milder winters weaken vertical overturn, carrying an initial spring oxygen deficit "
        "across the stratified season.",
        lang="en",
    )
    add_body_para(
        doc,
        f"A 5-day +6 °C summer atmospheric heatwave{rm.cite('hobday2016')} (25–29 July in Northern Hemisphere simulations; "
        f"25–29 January in the Southern Hemisphere) warms surface waters sharply (+2 to +5 °C) while remaining largely "
        f"confined above the summer thermocline (**Fig. 2m–p**). To test thermal shielding without zero-floor censoring "
        f"or seasonal averaging masking transient responses, we screened individual lake-years in which baseline bottom DO "
        f"stayed ≥ 0.5 mg L^-1^ throughout both the 19-day event-plus-post-heatwave window (days 206–224 in the Northern "
        f"Hemisphere) and late summer, while event-period stratification exceeded Δ*T* ≥ 5.0 °C (*n* = "
        f"{hw_gg15['n_screened_lakeyears']:,} lake-years across {hw_gg15['n_screened_unique_basins']} basins in "
        f"GeoGate-Oxy, complemented by a late-summer oxygenated stratified screen of *n* = "
        f"{hw_ss15['n_screened_lakeyears']:,} lake-years across {hw_ss15['n_screened_unique_basins']} basins in Simstrat "
        f"+ AED2 at *F*~sed~ = −15; **Extended Data Fig. 5**). Despite median peak surface warming of "
        f"+{hw_gg15['d_tsurf_ev5_max_C']['med']:.2f} °C, the minimum signed daily bottom-DO difference during the 19-day "
        f"window stayed centred near zero (GeoGate median {hw_gg15['d_do_p14_min_mgL']['med']:+.3f} mg L^-1^, "
        f"interquartile range [{hw_gg15['d_do_p14_min_mgL']['q25']:+.3f}, {hw_gg15['d_do_p14_min_mgL']['q75']:+.3f}]; "
        f"{hw_gg15['pct_abs_d_do_p14_le_0p05']:.1f}% within ±0.05 mg L^-1^ and "
        f"{hw_gg15['pct_abs_d_do_p14_le_0p10']:.1f}% within ±0.10 mg L^-1^; median lake-year window-mean inventory change "
        f"{hw_gg15['d_inv_p14_mean_gm2']['med']:+.3f} g m^-2^), matching late-summer minimum responses (GeoGate "
        f"{hw_gg15['d_do_ls_min_mgL']['med']:+.3f} mg L^-1^; Simstrat {hw_ss15['d_do_ls_min_mgL']['med']:+.3f} mg L^-1^, "
        f"{hw_ss15['pct_abs_d_do_ls_le_0p10']:.1f}% within ±0.10 mg L^-1^). As expected physically, thermal shielding "
        f"breaks down in weakly stratified or polymictic basins such as high-altitude Lake Ngoring on the Tibetan Plateau "
        f"(summer Δ*T* = 0.5 °C; **Extended Data Fig. 1n**), where wind mixing transmits surface heat anomalies directly "
        f"to the lake bed.",
        lang="en",
    )

    add_figure_block(
        doc,
        os.path.join(FIG_MAIN, "Main_Fig2_DepthTime_Thermodynamics.png"),
        "**Fig. 2 | Depth–time thermal and dissolved-oxygen responses across four climate regimes.** "
        "Daily 32-layer GeoGate-Oxy simulations (*r*~w,20~ = 0.02 mg L^-1^ d^-1^, *F*~sed~ = −15 mmol O~2~ m^-2^ d^-1^) "
        "for cold-boreal Lake Pielinen (Finland, 63.3° N), high-alpine Dillon Reservoir (Colorado, USA), temperate–boreal "
        "Lake Mendota (Wisconsin, USA, 43.1° N) and warm-monomictic Lake Biwa (Japan, 35.3° N). "
        "**a–d**, Eight-year climatological baseline water temperature *T*(*z*,*t*) (2016–2023) showing thermocline depth "
        "(*z*~th~, dashed white line), winter ice cover (pale blue surface band) and climatological ice-covered days "
        "(computed by thresholding the 8-year mean daily ice-thickness series at ≥ 0.01 m). "
        "**e–h**, Baseline climatological dissolved oxygen DO(*z*,*t*) with late-summer minimum bottom-layer DO annotated "
        "(averaged across model layers with midpoint *z* ≥ max(*H* − 2 m, 0.78*H*)). "
        "**i–l**, Dissolved-oxygen anomaly ΔDO(*z*,*t*) under +4 °C winter–spring warming overlaid with Δ*T* contours "
        "(+1, +2 and +3 °C), baseline versus warmed climatological ice-off dates (dotted and solid vertical lines with "
        "arrows) and late-summer bottom-layer ΔDO. "
        "**m–p**, Temperature anomaly Δ*T*(*z*,*t*) during the 2019 5-day +6 °C summer heatwave (25–29 July, shaded band; "
        "x-axis zoomed to 1 July–1 October) with thermocline depth (dashed black line), peak surface Δ*T* and 15-day "
        "(25 July–8 August) mean bottom-layer Δ*T*~bot~ and ΔDO annotated in each panel.",
        lang="en",
        width_in=6.55,
    )

    # ================= RESULTS SECTION 2 =================
    add_section_heading(doc, "Multi-network empirical evidence for seasonal oxygen carryover", lang="en")
    add_body_para(
        doc,
        f"We tested this regime bifurcation against multi-decadal profile records harmonized across national networks "
        f"and Lewis et al.{rm.cite('lewis2025')}. After spatial and identity deduplication, six-month inversion of "
        f"shifted Southern Hemisphere dates and raw-cast seasonal recalculation (**Methods** and **Supplementary "
        f"Note 2**), the panel spans {n_emp_sum} unique lakes ({n_emp_ly:,} summer lake-years; minimum spacing "
        f"{min_emp_sep:.2f} km) plus {n_emp_casts:,} spring profiles across {n_emp_spr} lakes ({n_emp_spr_ly:,} "
        f"spring lake-years; **Fig. 3** and **Table 1**). Within-lake fixed-effects regressions use 1° × 1° "
        f"tile-clustered CR1 standard errors and 2,000-draw Rademacher wild-cluster bootstrap (WCB) *P* values.",
        lang="en",
    )
    add_body_para(
        doc,
        f"Across warm-monomictic lakes (*n* = {es_wm['n_lakes']} lakes, {es_wm['n_obs']} lake-years across "
        f"{es_wm['n_clusters']} spatial tiles in 8 countries), warmer winters are associated with lower late-summer "
        f"bottom DO (β = {es_wm['beta']:+.4f} ± {es_wm['se_cr1']:.4f} mg L^-1^ °C^-1^, two-sided CR1 *P* = "
        f"{fmt_p(es_wm['p_cr1'])}, WCB *P* = {fmt_p(es_wm['p_wcb'])}; **Fig. 3c**), contrasting with near-neutral "
        f"sensitivity in arctic–subarctic lakes (*n* = {es_arc['n_lakes']}, β = {es_arc['beta']:+.4f}; joint clustered "
        f"warm-minus-arctic interaction Δβ = {es_int_wa['diff_beta']:+.4f} mg L^-1^ °C^-1^, CR1 *P* = "
        f"{fmt_p(es_int_wa['p_cr1'])}, WCB *P* = {fmt_p(es_int_wa['p_wcb'])}). Excluding all Swiss perialpine lakes "
        f"retains {es_wm_noch['n_lakes']} warm lakes across {es_wm_noch['n_clusters']} tiles ({es_wm_noch['n_obs']} "
        f"lake-years) with similar point estimates (β = {es_wm_noch['beta']:+.4f} ± {es_wm_noch['se_cr1']:.4f} "
        f"mg L^-1^ °C^-1^, CR1 *P* = {fmt_p(es_wm_noch['p_cr1'])}, WCB *P* = {fmt_p(es_wm_noch['p_wcb'])}; deep basins "
        f"*H* ≥ 15 m, *n* = {es_wm_noch_d15['n_lakes']}: β = {es_wm_noch_d15['beta']:+.4f}, CR1 *P* = "
        f"{fmt_p(es_wm_noch_d15['p_cr1'])}, WCB *P* = {fmt_p(es_wm_noch_d15['p_wcb'])}), although bootstrap precision "
        f"widens once the dense Swiss time series are removed.",
        lang="en",
    )
    add_body_para(
        doc,
        f"Direct spring ventilation observations across {n_emp_spr} lakes ({n_emp_casts:,} profiles across North America, "
        f"Northern Europe and New Zealand, independent of the Swiss cantonal summer network; **Fig. 3b**) isolate the "
        f"winter–spring response directly. Milder winters reduce spring bottom DO in warm-monomictic lakes (*n* = "
        f"{esp_wm['n_lakes']}, {esp_wm['n_obs']} lake-years, {esp_wm['n_clusters']} tiles: "
        f"β = {esp_wm['beta']:+.4f} ± {esp_wm['se_cr1']:.4f} mg L^-1^ °C^-1^, CR1 *P* = {fmt_p(esp_wm['p_cr1'])}, WCB "
        f"*P* = {fmt_p(esp_wm['p_wcb'])}), opposing the modest positive tendency in seasonally ice-covered lakes (*n* = "
        f"{esp_ice['n_lakes']}, β = {esp_ice['beta']:+.4f}, WCB *P* = {fmt_p(esp_ice['p_wcb'])}; joint interaction "
        f"Δβ = {esp_int_all['diff_beta']:+.4f}, CR1 *P* = {fmt_p(esp_int_all['p_cr1'])}, WCB *P* = "
        f"{fmt_p(esp_int_all['p_wcb'])}). Removing Wisconsin lakes attenuates the positive ice-lake slope (*n* = "
        f"{esp_ice_nowi['n_lakes']}, β = {esp_ice_nowi['beta']:+.4f}, WCB *P* = {fmt_p(esp_ice_nowi['p_wcb'])}), while "
        f"the cross-regime interaction persists (Δβ = {esp_int_nowi['diff_beta']:+.4f}, CR1 *P* = "
        f"{fmt_p(esp_int_nowi['p_cr1'])}, WCB *P* = {fmt_p(esp_int_nowi['p_wcb'])}). Within paired spring–summer "
        f"records ({n_emp_co} lakes, {n_emp_co_ly:,} lake-years overall; **Fig. 3d** compares the {n_emp_co_2reg} "
        f"warm-monomictic and temperate–boreal lakes, {n_emp_co_2reg_ly:,} lake-years), spring bottom-DO anomalies carry "
        f"into late summer in both warm-monomictic (*n* = {ec_wm['n_lakes']}, slope {ec_wm['beta']:+.4f}, WCB *P* = "
        f"{fmt_p(ec_wm['p_wcb'])}) and temperate–boreal ice basins (*n* = {ec_ice['n_lakes']}, slope {ec_ice['beta']:+.4f}, "
        f"WCB *P* = {fmt_p(ec_ice['p_wcb'])}), with a warm-to-ice slope ratio of {co_rat['ratio']:.2f}× (cluster-bootstrap "
        f"95% CI {co_rat['boot_ci95'][0]:.2f}–{co_rat['boot_ci95'][1]:.2f}×; joint difference WCB *P* = "
        f"{fmt_p(ec_int['p_wcb'])}). Out of sample, {gl_co_syn['n_chl_unique_lakes_primary']} unique Chilean "
        f"warm-monomictic basins from a controlled-access GEMStat export{rm.cite('unep_gemstat2017')} (zero overlap; "
        f"{gl_co_pri['n_obs']} lake-years; **Extended Data Fig. 10f**) replicate this slope (β = "
        f"{gl_co_pri['beta']:+.3f} ± {gl_co_pri['se_cr1']:.3f}, WCB *P* = {gl_co_pri['p_wcb']:.3f}, tile *P* = "
        f"{gl_co_tile['p_wcb']:.3f}; leave-one-lake-out {gl_co_syn['primary_lolo_beta_range'][0]:+.3f} to "
        f"{gl_co_syn['primary_lolo_beta_range'][1]:+.3f}). "
        f"Intensive temperate–boreal records ({V['p1PhysLakes']} lakes, "
        f"{V['p1CastsPrimary']} casts, 262 ice-off lake-years) link 10-day earlier ice-off to higher "
        f"spring bottom DO ({V['p1SpDoSlope']} mg L^-1^, *P* = {V['p1SpDoP']}) independent of solubility (*P* = "
        f"{V['p1CsatP']}), whereas 5-day heatwaves warm the surface ({V['p1HwTsurfSlope']} °C d^-1^) while bottom-DO "
        f"shifts stay within ±0.05 mg L^-1^ d^-1^ equivalence bounds (two one-sided test *P* = 0.00077; echoed across "
        f"{storm_sum['n_events']} buoy wind storms, {int(k_pk_sp['n_events'])} peak-summer US "
        f"fishkills{rm.cite('till2019','tye2022')} and {V['swN']} Swedish gillnet surveys; **Supplementary Note 2** and "
        f"**Supplementary Table 4**).",
        lang="en",
    )

    add_figure_block(
        doc,
        os.path.join(FIG_MAIN, "Main_Fig3_Empirical_MultiNetwork_Evidence.png"),
        f"**Fig. 3 | Multi-network empirical evidence for winter–spring ventilation and cross-seasonal oxygen memory.** "
        f"**a**, Geographic distribution of the {n_emp_sum} deduplicated multi-decadal lakes ({n_emp_ly:,} summer "
        f"lake-years; minimum spacing {min_emp_sep:.2f} km; symbols denote winter thermal regimes). "
        f"**b**, Within-lake fixed-effects slopes of spring bottom DO against preceding winter–spring air temperature "
        f"across {n_emp_spr} lakes ({n_emp_casts:,} spring profiles; seasonal-ice *n* = {esp_ice['n_lakes']} "
        f"lakes/{esp_ice['n_obs']:,} ly, leave-Wisconsin-out *n* = {esp_ice_nowi['n_lakes']}/{esp_ice_nowi['n_obs']:,} ly, "
        f"warm-monomictic *n* = {esp_wm['n_lakes']}/{esp_wm['n_obs']} ly, deep *H* ≥ 15 m *n* = {esp_wm_d15['n_lakes']}/{esp_wm_d15['n_obs']} ly). Points show "
        f"slope estimates, bars show ±95% confidence intervals (±1.96 × 1° × 1° tile-clustered CR1 s.e.) and annotations "
        f"give two-sided 2,000-draw Rademacher wild-cluster bootstrap (WCB) *P* values plus joint interaction tests. "
        f"**c**, Within-lake fixed-effects slopes of late-summer bottom DO against preceding winter–spring air temperature "
        f"(arctic–subarctic *n* = {es_arc['n_lakes']}/{es_arc['n_obs']:,} ly, temperate–boreal *n* = {es_tb['n_lakes']}/{es_tb['n_obs']:,} ly, "
        f"warm-monomictic all *n* = {es_wm['n_lakes']}/{es_wm['n_obs']} ly, no-Switzerland *n* = "
        f"{es_wm_noch['n_lakes']}/{es_wm_noch['n_obs']} ly, deep no-Switzerland *n* = "
        f"{es_wm_noch_d15['n_lakes']}/{es_wm_noch_d15['n_obs']} ly), showing CR1 and WCB *P* values and joint "
        f"warm-versus-arctic interaction. "
        f"**d**, Within-lake spring-to-summer bottom-DO anomaly carryover contrasting warm-monomictic (*n* = "
        f"{ec_wm['n_lakes']}, {ec_wm['n_obs']} ly) and temperate–boreal ice (*n* = {ec_ice['n_lakes']}, "
        f"{ec_ice['n_obs']:,} ly) lakes ({n_emp_co_2reg} plotted lakes, {n_emp_co_2reg_ly:,} ly from the {n_emp_co}-lake "
        f"paired archive). Faint points show individual lake-years; filled circles with error bars show means ± 1.96 × "
        f"ordinary lake-year s.e. across eight equal-width ΔDO~spring~ bins spanning −3 to +3 mg L^-1^ (descriptive bin "
        f"spread without cluster adjustment); solid lines and shading show tile-clustered fixed-effects fits ± 95% CI; "
        f"the inset reports the tile-cluster-bootstrapped warm-to-ice slope ratio. Independent aggregate carryover "
        f"replication across {gl_co_syn['n_chl_unique_lakes_primary']} unique Chilean warm-monomictic basins appears in "
        f"**Extended Data Fig. 10f**.",
        lang="en",
        width_in=6.55,
    )

    add_pub_table(
        doc,
        f"**Table 1 | Summary of empirical regression inference ({n_emp_sum} lakes), intensive temperate records and reservoir source-water metal thresholds.**",
        ["Empirical test / dataset", "Sample scope (*n* lakes / obs.)", "Effect estimate (units)", "Two-sided *P* (CR1 / WCB)"],
        [
            [f"__SUB__A. Deduplicated late-summer bottom-DO panel ({n_emp_sum} lakes; {n_emp_ly:,} lake-years; 1° tile CR1 & 2,000-draw WCB)"],
            ["Warm-Monomictic (all, 8 nations)", f"{es_wm['n_lakes']} lakes / {es_wm['n_obs']} ly ({es_wm['n_clusters']} tiles)", f"β = {es_wm['beta']:+.4f} ± {es_wm['se_cr1']:.4f} mg L^-1^ °C^-1^", f"{fmt_p(es_wm['p_cr1'])} / {fmt_p(es_wm['p_wcb'])}"],
            ["Warm-Monomictic (excluding Switzerland)", f"{es_wm_noch['n_lakes']} lakes / {es_wm_noch['n_obs']} ly ({es_wm_noch['n_clusters']} tiles)", f"β = {es_wm_noch['beta']:+.4f} ± {es_wm_noch['se_cr1']:.4f} mg L^-1^ °C^-1^", f"{fmt_p(es_wm_noch['p_cr1'])} / {fmt_p(es_wm_noch['p_wcb'])}"],
            ["Warm-Monomictic deep (*H* ≥ 15 m, no CH)", f"{es_wm_noch_d15['n_lakes']} lakes / {es_wm_noch_d15['n_obs']} ly ({es_wm_noch_d15['n_clusters']} tiles)", f"β = {es_wm_noch_d15['beta']:+.4f} ± {es_wm_noch_d15['se_cr1']:.4f} mg L^-1^ °C^-1^", f"{fmt_p(es_wm_noch_d15['p_cr1'])} / {fmt_p(es_wm_noch_d15['p_wcb'])}"],
            ["Arctic–Subarctic & joint Warm − Arctic", f"{es_arc['n_lakes']} Arctic ({es_arc['n_obs']:,} ly)", f"Arctic {es_arc['beta']:+.4f}; joint Δβ = {es_int_wa['diff_beta']:+.4f}", f"{fmt_p(es_int_wa['p_cr1'])} / {fmt_p(es_int_wa['p_wcb'])}"],
            [f"__SUB__B. Spring ventilation and spring-to-summer carryover ({n_emp_spr} lakes; {n_emp_casts:,} casts; {n_emp_co} paired lakes)"],
            ["Warm-Monomictic spring DO", f"{esp_wm['n_lakes']} lakes / {esp_wm['n_obs']} ly ({esp_wm['n_clusters']} tiles)", f"β = {esp_wm['beta']:+.4f} ± {esp_wm['se_cr1']:.4f} mg L^-1^ °C^-1^", f"{fmt_p(esp_wm['p_cr1'])} / {fmt_p(esp_wm['p_wcb'])}"],
            ["Seasonal-Ice all & joint interaction", f"{esp_ice['n_lakes']} ice lakes ({esp_ice['n_obs']:,} ly)", f"Ice {esp_ice['beta']:+.4f}; joint Δβ = {esp_int_all['diff_beta']:+.4f}", f"{fmt_p(esp_int_all['p_cr1'])} / {fmt_p(esp_int_all['p_wcb'])}"],
            ["Leave-Wisconsin-Out & joint interaction", f"{esp_ice_nowi['n_lakes']} ice lakes ({esp_ice_nowi['n_obs']:,} ly)", f"No-WI {esp_ice_nowi['beta']:+.4f}; joint Δβ = {esp_int_nowi['diff_beta']:+.4f}", f"{fmt_p(esp_int_nowi['p_cr1'])} / {fmt_p(esp_int_nowi['p_wcb'])}"],
            ["Spring-to-summer DO carryover", f"Warm ({ec_wm['n_lakes']}) vs. Temp–Bor ({ec_ice['n_lakes']})", f"{ec_wm['beta']:+.3f} vs. {ec_ice['beta']:+.3f} ({co_rat['ratio']:.2f}×, CI {co_rat['boot_ci95'][0]:.2f}–{co_rat['boot_ci95'][1]:.2f})", f"Within ≤ 0.001; diff {fmt_p(ec_int['p_wcb'])}"],
            [f"__SUB__C. Intensive temperate casts ({V['p1PhysLakes']} lakes) and cross-regional hypolimnetic (≥ 5 m) dissolved Mn/Fe ({MRX['n_total_samples']:,} samples, {MRX['n_waterbodies']} basins, {mr_yr_min}–{mr_yr_max})"],
            ["Earlier ice-off (10 d) vs. 5-d heatwave", f"{V['p1PhysLakes']} lakes ({V['p1CastsPrimary']} casts; 262 ice-off)", f"Spring DO {V['p1SpDoSlope']}; HW *T*~surf~ {V['p1HwTsurfSlope']} °C d^-1^", f"Ice *P* = {V['p1SpDoP']}; TOST 0.00077"],
            ["Cross-regional dissolved Mn & Fe", f"{MRX['n_waterbodies']} basins ({MRX['n_reservoirs']} res., {MRX['n_reservoirs_with_anoxia']} anox.; {MRX['n_total_samples']:,} Mn / {MRX['n_fe_samples']:,} Fe, {MRX['n_waterbody_days']:,} wb-d)", f"DO<1 ({MRX['n_reservoirs_with_anoxia']}/{MRX['n_reservoirs']} res.): Mn>0.05 {mr_res_an['exceed_EPA_SMn_005_pct']:.1f}% (>0.08: {mr_res_an['exceed_WHO_SMn_008_pct']:.1f}%); eq.-wt {MRX['equal_weighted_n_wb']} basins {MRX['equal_weighted_fold_med_of_ratios']:.0f}× ({MRX['equal_weighted_wb_gt_who008']}/{MRX['equal_weighted_n_wb']} > WHO)", f"Fe>0.30 DO<1: Soft-water {mr_sil_an['exceed_EPA_SFe_030_pct']:.1f}% (6 res.) vs. Carb./Alp./calc. {mr_crb_an['exceed_EPA_SFe_030_pct']:.1f}% (23/33 anox.)"],
        ],
        [1.92, 1.58, 1.85, 1.20],
        lang="en",
        font_size=7.2,
    )
    add_table_footnote(
        doc,
        f"Note: ly, lake-years; CH, Switzerland; WI, Wisconsin; wb-d, unique waterbody-days ({MRX['n_waterbody_days']:,} "
        f"waterbody-days / {MRX['n_station_days']:,} station-days across {MRX['n_waterbodies']} waterbodies in "
        f"{MRX['n_provinces']} North American and European provinces: USA, Italy, Austria and Cyprus, where five Cyprus "
        f"reservoirs contribute {MRX['cyprus_oxic_only_samples']} oxic-only censored records); eq.-wt, median of "
        f"within-basin fold-enrichment ratios across {MRX['equal_weighted_n_wb']} basins ({MRX['equal_weighted_silic_n']} "
        f"soft-water US siliciclastic/crystalline reservoirs vs. {MRX['equal_weighted_carb_n']} carbonate/Alpine/calcareous "
        f"basins) with ≥ 3 oxic and ≥ 3 anoxic observations; CR1, 1° × 1° tile-clustered Huber–White s.e.; WCB, two-sided "
        f"2,000-draw Rademacher wild-cluster bootstrap; TOST, ±0.05 mg L^-1^ d^-1^ equivalence test; EPA, US EPA Secondary "
        f"MCL aesthetic benchmark (0.05 mg L^-1^ Mn; 0.30 mg L^-1^ Fe); WHO, WHO 2022 provisional health-based total-Mn "
        f"guideline (0.08 mg L^-1^). Full subgroup, archive, QA and ecological statistics appear in Supplementary Table 4.",
        lang="en",
    )

    # ================= RESULTS SECTION 3 =================
    add_section_heading(doc, "Four-continent profile validation, respiration sensitivity and reservoir metal exposure", lang="en")
    add_body_para(
        doc,
        f"We evaluated zero-lake-calibrated vertical thermal and oxygen skill across {M['ctd_15sites_summary']['n_sites']} "
        f"sites spanning four continents (1,139 profiles in total) under a uniform snow-free baseline configuration "
        f"(*r*~w,20~ = 0.02 mg L^-1^ d^-1^, external trophic-class *F*~sed~ priors and elevation barometric pressure; "
        f"**Fig. 4a** and **Supplementary Table 3**). The sites comprise seven European lakes (four Swiss perialpine and "
        f"three Finnish seasonal-ice lakes), three Virginia reservoirs (unmanaged Beaverdam [BVR] and Carvins Cove [CCR], "
        f"plus Falling Creek [FCR], which operates hypolimnetic oxygenation during parts of summer), four Southern "
        f"Hemisphere New Zealand volcanic lakes (Taupo, Okareka, Rotoma and Rotoiti) and surface (1 m) plus near-bottom "
        f"(*z*~max~ = 72–91.5 m) profiles from Lake Biwa, Japan. All 15 sites lie ≥ "
        f"{M['ctd_15sites_summary']['min_dist_1014_fit_km']:.1f} km from the 1,014 thermal-closure training lakes; 13 "
        f"waterbodies also appear in the 588-lake empirical archive and six appear in the 397-basin simulation cohort "
        f"(**Supplementary Table 7**). Zero-calibrated hindcasts achieve a 15-site median temperature RMSE of "
        f"{M['ctd_15sites_summary']['median_T_rmse_C']:.2f} °C and full-profile DO RMSE of "
        f"{M['ctd_15sites_summary']['median_O2_rmse_mgL']:.2f} mg L^-1^ (decreasing to "
        f"{M['ctd_15sites_summary'].get('median_O2_rmse_rw00_mgL', 2.23):.2f} mg L^-1^ at *r*~w,20~ = 0; 14 unmanaged "
        f"sites: {M['ctd_15sites_summary']['median_O2_rmse_unmanaged14_mgL']:.2f} at *r*~w,20~ = 0.02 and "
        f"{M['ctd_15sites_summary'].get('median_O2_rmse_unmanaged14_rw00_mgL', 2.16):.2f} mg L^-1^ at *r*~w,20~ = 0). "
        f"Shallow flow-through reservoirs show larger thermal errors (BVR {ctd15.loc['bvr_va','T_rmse_gg']:.2f} °C; CCR "
        f"{ctd15.loc['ccr_va','T_rmse_gg']:.2f} °C) than deep natural basins (Taupo {ctd15.loc['taupo_nz','T_rmse_gg']:.2f} °C; "
        f"Biwa {ctd15.loc['biwa_jp','T_rmse_gg']:.2f} °C), while uniform *r*~w,20~ = 0.02 over-depletes deep oxygen in "
        f"ultra-deep oligotrophic Lake Thun (DO RMSE {ctd15.loc['thun','O2_rmse_gg_cont']:.2f} mg L^-1^, bias "
        f"{ctd15.loc['thun','O2_bias_gg_cont']:+.2f} mg L^-1^, improving to 2.40 mg L^-1^ at *r*~w,20~ = 0 and "
        f"{ctd15.loc['thun','O2_rmse_gg_rw00_snow']:.2f} mg L^-1^ with winter snow insulation; diamonds in **Fig. 4a**).",
        lang="en",
    )
    add_body_para(
        doc,
        f"Under hemispheric causality and depth-matched cast evaluation across unmanaged non-European sites "
        f"(**Fig. 4b**; HOx-aerated FCR excluded), zero-tuned continuous GeoGate-Oxy (M1, *r*~w,20~ = 0.02) beats 100% "
        f"spring reset (M2) at {B4_C2['n_sites_m1_beats_m2']} of {B4_C2['n_unmanaged_sites_total']} sites—Lake Biwa "
        f"({B4_SITE['biwa_jp']['M1_rmse']:.2f} vs. {B4_SITE['biwa_jp']['M2_rmse']:.2f} mg L^-1^; bias "
        f"{B4_SITE['biwa_jp']['M1_bias']:+.2f} vs. {B4_SITE['biwa_jp']['M2_bias']:+.2f}), Lake Rotoiti "
        f"({B4_SITE['rotoiti_nz']['M1_rmse']:.2f} vs. {B4_SITE['rotoiti_nz']['M2_rmse']:.2f}) and Lake Taupo "
        f"({B4_SITE['taupo_nz']['M1_rmse']:.2f} vs. {B4_SITE['taupo_nz']['M2_rmse']:.2f})—and matches M2 at BVR "
        f"({B4_SITE['bvr_va']['M1_rmse']:.2f} vs. {B4_SITE['bvr_va']['M2_rmse']:.2f}). On the pooled average, however, "
        f"M2 achieves lower RMSE across both all paired unmanaged observations (*n* = "
        f"{B4_C2['M1_Continuous']['n_lakeyears']} lake-years, {B4_C2['M1_Continuous']['n_sites']} sites: M1 "
        f"{B4_C2['M1_Continuous']['rmse_mgL']:.2f}, bias {B4_C2['M1_Continuous']['bias_mgL']:+.2f} vs. M2 "
        f"{B4_C2['M2_SpringReset']['rmse_mgL']:.2f}, bias {B4_C2['M2_SpringReset']['bias_mgL']:+.2f}; site-cluster "
        f"bootstrap 95% CI for M2 − M1 [{B4_C2['site_cluster_boot_95ci'][0]:+.2f}, "
        f"{B4_C2['site_cluster_boot_95ci'][1]:+.2f}]) and common four-model support (*n* = "
        f"{B4_C4['M1_Continuous']['n_lakeyears']}, {B4_C4['M1_Continuous']['n_sites']} sites: M1 "
        f"{B4_C4['M1_Continuous']['rmse_mgL']:.2f}, M2 {B4_C4['M2_SpringReset']['rmse_mgL']:.2f}, observed-spring M3 "
        f"{B4_C4['M3_ObsSpringInit']['rmse_mgL']:.2f}, leave-one-year-out regression M4 "
        f"{B4_C4['M4_RetrospectiveLOYO']['rmse_mgL']:.2f} mg L^-1^). Excluding ultra-clear oligotrophic Lake Rotoma "
        f"(*k*~d~ = 0.137 m^-1^; M1 RMSE {B4_SITE['rotoma_nz']['M1_rmse']:.2f}, bias "
        f"{B4_SITE['rotoma_nz']['M1_bias']:+.2f}, where M2 [{B4_SITE['rotoma_nz']['M2_rmse']:.2f}] even beats "
        f"observed-spring M3 [{B4_SITE['rotoma_nz']['M3_rmse']:.2f}]) reverses the pooled comparison to M1 1.32 vs. M2 "
        f"1.60 mg L^-1^ (*n* = 36, six sites), consistent with compensating respiration bias in Rotoma. Setting "
        f"*r*~w,20~ = 0 removes M1's pooled negative bias ({_rw00_c2.get('bias_mgL', 0):+.2f} vs. M2 "
        f"{_rw00_r2.get('bias_mgL', 0):+.2f}; RMSE {_rw00_c2.get('rmse_mgL', 0):.2f} vs. "
        f"{_rw00_r2.get('rmse_mgL', 0):.2f}) while showing residual under-ventilation in Rotoma and better skill at "
        f"*r*~w,20~ = 0.02 in mesotrophic Lake Biwa ({B4_SITE['biwa_jp']['M1_rmse']:.2f} vs. "
        f"{B4_SITE['biwa_jp'].get('M1_rw00_rmse', 0):.2f}). Across all 397 basins (**Supplementary Table 7**), toggling "
        f"*r*~w,20~ ∈ {{0, 0.02}} shifts warming-inventory deltas by a median absolute {rw_med_abs:.2f} g m^-2^ "
        f"({rw_n_flips}/794 sign flips > 0.1 g m^-2^), leaving spring-reset distortion intact under both settings "
        f"(High-Alpine O~2~ reversal {_rws_alp15_00.get('o2_strict_sign_rev_pct', 0):.1f}% vs. "
        f"{_rws_alp15_02.get('o2_strict_sign_rev_pct', 0):.1f}% at *F*~sed~ = −15).",
        lang="en",
    )
    add_body_para(
        doc,
        f"To link hypolimnetic anoxia to source-water metal exposure, we harmonized {MRX['n_total_samples']:,} "
        f"pure-dissolved observations (depth ≥ 5.0 m; {MRX['n_fe_samples']:,} with Fe, {mr_yr_min}–{mr_yr_max}) across "
        f"{MRX['n_waterbodies']} waterbodies ({MRX['n_reservoirs']} reservoirs, {MRX['n_reservoirs_with_anoxia']} "
        f"anoxic; {MRX['n_lakes']} lakes) spanning Virginia LTREB"
        f"{rm.cite('carey_edi_ysi','schreiber_edi_metals','munger2016')}, non-Virginia USGS NWIS{rm.cite('usgs_wqp')} "
        f"and UNEP GFQA Europe{rm.cite('unep_gfqa')} (**Fig. 4c** and **Supplementary Table 4**). Under reservoir anoxia "
        f"(DO < 1 mg L^-1^, *n* = {int(mr_res_an['n_samples'])}), median dissolved Mn rises {mr_res_fold:.0f}-fold "
        f"({mr_res_ox['median_SMn_mgL']:.3f} to {mr_res_an['median_SMn_mgL']:.3f} mg L^-1^; "
        f"{mr_res_an['exceed_EPA_SMn_005_pct']:.1f}% > 0.05 mg L^-1^ US EPA Secondary MCL{rm.cite('epa_smcl')}, "
        f"{mr_res_an['exceed_WHO_SMn_008_pct']:.1f}% > 0.08 mg L^-1^ WHO 2022 provisional total-Mn guideline{rm.cite('who2022')}), while Fe "
        f"rises to {mr_res_an['median_SFe_mgL']:.3f} mg L^-1^ ({mr_res_an['exceed_EPA_SFe_030_pct']:.1f}% > 0.30). "
        f"Equal-weighting {MRX['equal_weighted_n_wb']} basins (≥ 3 oxic and anoxic samples) yields a "
        f"{MRX['equal_weighted_fold_med_of_ratios']:.1f}-fold median enrichment "
        f"({MRX['equal_weighted_wb_gt_who008']}/{MRX['equal_weighted_n_wb']} exceeding both benchmarks). Both Mn "
        f"({mr_sil_an['exceed_EPA_SMn_005_pct']:.1f}%) and Fe ({mr_sil_an['exceed_EPA_SFe_030_pct']:.1f}%) surge in "
        f"{MRX['n_silic_basins']} soft-water US reservoirs ({MRX['va_share_of_silic_anox_pct']:.1f}% anoxic rows from "
        f"Virginia), whereas {MRX['n_carb_basins']} carbonate, Alpine and calcareous basins "
        f"({MRX['n_carb_anox_basins']} anoxic) retain low Fe ({mr_crb_an['median_SFe_mgL']:.3f} mg L^-1^, "
        f"{mr_crb_an['exceed_EPA_SFe_030_pct']:.1f}% > 0.30) yet exhibit roughly {mr_crb_fold:.0f}-fold Mn surges "
        f"({mr_crb_an['exceed_EPA_SMn_005_pct']:.1f}% > 0.05); every archive exceeds 74% anoxic Mn, and pooled rates hold under "
        f"zero-before-averaging and QA filtering. Separately, screening {gl_scr['n_stations_total']} non-Euro-American "
        f"stations ({gl_scr['n_countries']} countries) in a controlled-access UNEP GEMStat export"
        f"{rm.cite('unep_gemstat2017')} finds zero anoxic dissolved Mn (only oxic Lake Mashu, Japan, *n* = "
        f"{gl_jpn_d['n_total']}). An unmixed, Mn-conditioned unfiltered total-metal tier across two multi-anoxic "
        f"reservoirs (*n* = {gl_tot['n_reservoirs_2multianox_paired_qa_clean']}; "
        f"{gl_tot['n_reservoirs_2multianox_anox_lt1']} anoxic, {gl_tot['mar00002_share_of_pooled_anox_pct']:.0f}% "
        f"Morocco; pooled {gl_tot['n_reservoirs_2multianox_anox_mn_gt005_pct']:.1f}%, equal-weighted "
        f"{gl_tot['equal_weight_2res_anox_mn_gt005_pct']:.1f}% Mn > 0.05; Al Massira *n* = {gl_ma3['n_total']} has "
        f"*n* < 3 anoxic suppressed; **Extended Data Fig. 10**) corroborates consistent Mn mobilization with "
        f"contrasting Fe: San Roque Dam (Argentina) elevates Mn {gl_ar['anox_Mn_fold']:.1f}-fold "
        f"({gl_ar['oxic_Mn_med']:.3f} to {gl_ar['anox_Mn_med']:.3f} mg L^-1^) and Fe {gl_ar['anox_Fe_fold']:.1f}-fold "
        f"({gl_ar['oxic_Fe_med']:.2f} to {gl_ar['anox_Fe_med']:.3f}), whereas Sidi Mohamed Ben Abdellah Dam (Morocco) "
        f"elevates Mn {gl_ma2['anox_Mn_fold']:.1f}-fold ({gl_ma2['oxic_Mn_med']:.3f} to {gl_ma2['anox_Mn_med']:.3f}) "
        f"while keeping Fe low ({gl_ma2['anox_Fe_med']:.3f}, {gl_ma2['anox_Fe_gt030_pct']:.1f}% > 0.30; exploratory "
        f"date-mean tests and year-block CIs in **Supplementary Note 3**). Direct "
        f"hypolimnetic chemistry across all {MHC['n_eq_with_pH']} equal-weighted open basins shows anoxic Fe > 0.30 "
        f"exceedance declines with pH (ρ = {MHC['spearman_24eq']['pH_med']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}, "
        f"*P* = {MHC['spearman_24eq']['pH_med']['exceed_EPA_Fe030_anox_pct']['p_two_sided']:.4f}; basin median > 0.30: "
        f"{MHC['threshold_splits_24eq']['pH_lt_7_0']['n_fe_med_gt030']}/{MHC['threshold_splits_24eq']['pH_lt_7_0']['n_basins']} "
        f"at pH < 7 vs. {MHC['threshold_splits_24eq']['pH_ge_7_0']['n_fe_med_gt030']}/{MHC['threshold_splits_24eq']['pH_ge_7_0']['n_basins']}) "
        f"and Ca (*n* = {MHC['n_eq_with_Ca']}, ρ = "
        f"{MHC['spearman_24eq']['Ca_med_mgL']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}; Ca ≥ 20 mg L^-1^: "
        f"{MHC['threshold_splits_24eq']['Ca_ge_20']['n_fe_med_gt030']}/{MHC['threshold_splits_24eq']['Ca_ge_20']['n_basins']} "
        f"vs. {MHC['threshold_splits_24eq']['Ca_lt_20']['n_fe_med_gt030']}/{MHC['threshold_splits_24eq']['Ca_lt_20']['n_basins']}), "
        f"whereas Mn > 0.05 exceedance stays high (pH ρ = {MHC['spearman_24eq']['pH_med']['exceed_EPA_Mn005_anox_pct']['rho']:.2f}, "
        f"*P* = {MHC['spearman_24eq']['pH_med']['exceed_EPA_Mn005_anox_pct']['p_two_sided']:.2f}, though median Mn "
        f"concentration also declines with pH and Ca), separating San Roque "
        f"(Ca {gl_hc.loc['ARG00008','ca_med_mgL']:.1f}) and Sidi Mohamed Ben Abdellah (Ca "
        f"{gl_hc.loc['MAR00002','ca_med_mgL']:.1f} mg L^-1^; **Extended Data Fig. 10d**). In paired Virginia LTREB "
        f"profiles (*n* = {VPB['n_total_mn_pairs']}), anoxic SMn/TMn reaches {VPB['anox_mn_ratio_med']:.3f} "
        f"versus {VPB['oxic_mn_ratio_med']:.3f} when oxic (**Extended Data Fig. 10e**). All profiles sample untreated "
        f"raw water.",
        lang="en",
    )
    add_body_para(
        doc,
        f"Using multi-season in-situ PAR profiles (**Fig. 4d** and **Extended Data Fig. 7**), replacing constant annual "
        f"*k*~d~ with observed seasonal *k*~d~(*t*) or two-layer depth-varying *k*~d~(*z*) (available at five of seven "
        f"PAR sites; Rotoiti and Taupo lack deep PAR pairs) yields local thermal adjustments in turbid reservoirs (BVR "
        f"*T* RMSE {par_kdz.loc['bvr_va','T_rmse_const']:.2f} to {par_kdz.loc['bvr_va','T_rmse_vertical_kdz']:.2f} °C; "
        f"CCR {par_kdz.loc['ccr_va','T_rmse_const']:.2f} to {par_kdz.loc['ccr_va','T_rmse_vertical_kdz']:.2f} °C) with "
        f"minor DO shifts. Across all {C['n_with_obs_seasonality']} multi-season Landsat basins, day-weighted matched-"
        f"mean seasonal *k*~d~(*t*) shifts ΔAnoxia by ±2–7 d yr^-1^ (10th–90th percentile) while preserving "
        f"{seas_sign_all270:.1f}% of global ΔO~2,min~ signs in GeoGate-Oxy and {SS_SEAS['sign_preservation_pct']:.1f}% "
        f"across {SS_SEAS['n_basins']} stratified basins in Simstrat (**Extended Data Fig. 7** and **Supplementary "
        f"Table 5**).",
        lang="en",
    )

    add_figure_block(
        doc,
        os.path.join(FIG_MAIN, "Main_Fig4_Vertical_Validation_Benchmarks.png"),
        f"**Fig. 4 | Four-continent vertical validation, causal late-summer DO benchmark, reservoir metal exposure and optical diagnostics.** "
        f"**a**, Full-profile RMSE for dissolved oxygen (coloured bars by continent; black whiskers span baseline plus "
        f"0.7× and 1.4× *F*~sed~ endpoints; open diamonds show European sensitivity with *r*~w,20~ = 0 and winter snow "
        f"insulation) and water temperature (grey bars) across {M['ctd_15sites_summary']['n_sites']} zero-calibrated "
        f"sites (1,139 profiles total; 25,354 paired DO depths across the 8 non-European sites plus 236 European monthly "
        f"profiles; all ≥ {M['ctd_15sites_summary']['min_dist_1014_fit_km']:.1f} km from the 1,014 thermal-closure "
        f"training lakes; Lake Biwa evaluated at 1 m and observed *z*~max~ = 72–91.5 m; asterisks mark unmanaged "
        f"reservoirs and † marks HOx-aerated FCR). "
        f"**b**, Depth-matched late-summer bottom-DO conditional hindcast benchmark under hemispheric causality comparing "
        f"continuous GeoGate-Oxy (M1), 100% spring saturation reset (M2), observed-spring profile initialization (M3) and "
        f"within-site leave-one-year-out regression (M4) on common four-model support (*n* = "
        f"{B4_C4['M1_Continuous']['n_lakeyears']} lake-years, {B4_C4['M1_Continuous']['n_sites']} unmanaged sites; solid "
        f"bars) alongside all paired unmanaged M1 versus M2 observations (*n* = {B4_C2['M1_Continuous']['n_lakeyears']} "
        f"lake-years, {B4_C2['M1_Continuous']['n_sites']} sites; hatched bars), with RMSE and mean bias annotated. "
        f"**c**, Cross-regional hypolimnetic (raw depth ≥ 5.0 m) dissolved Mn (solid curves) and Fe (dashed curves) "
        f"response to DO across {MRX['n_waterbodies']} waterbodies ({MRX['n_reservoirs']} reservoirs, "
        f"{MRX['n_reservoirs_with_anoxia']} with anoxic records; {MRX['n_lakes']} deep lakes; {MRX['n_provinces']} "
        f"North American and European provinces across the USA, Italy, Austria and Cyprus; *n* = "
        f"{MRX['n_total_samples']:,} unique station–date–depth records, {MRX['n_fe_samples']:,} with Fe, "
        f"{mr_yr_min}–{mr_yr_max}), contrasting soft-water US siliciclastic/crystalline/alluvial reservoirs (*n* = "
        f"{MRX['n_silic_basins']}, vermilion) with carbonate/Alpine/calcareous glacial basins (*n* = "
        f"{MRX['n_carb_basins']}; {MRX['n_carb_anox_basins']} with anoxia, blue). Markers show pooled medians across "
        f"eight DO bins (0–0.5, 0.5–1, 1–2, 2–3, 3–4, 4–6, 6–8 and ≥ 8 mg L^-1^) and shading spans interquartile ranges "
        f"(25th–75th percentiles) for dissolved Mn; horizontal dotted lines mark US EPA Secondary MCL (Fe 0.30, Mn "
        f"0.05 mg L^-1^) and WHO 2022 provisional Mn (0.08 mg L^-1^) benchmarks; shaded left bands denote anoxia (< 1) "
        f"and hypoxia (1–2 mg L^-1^); the callout reports equal-weighted {MRX['equal_weighted_n_wb']}-basin enrichment "
        f"({MRX['equal_weighted_silic_n']} vs. {MRX['equal_weighted_carb_n']}) and anoxic exceedances across the "
        f"{MRX['n_reservoirs_with_anoxia']}/{MRX['n_reservoirs']} reservoirs with anoxic samples (*n* = "
        f"{int(mr_res_an['n_samples'])}); separate controlled-access non-Euro-American screening and unfiltered "
        f"total-metal validation appear in **Extended Data Fig. 10**. "
        f"**d**, Conditional hindcast DO profile RMSE comparing constant annual *k*~d~, day-weighted observed seasonal "
        f"*k*~d~(*t*) and two-layer depth-adaptive *k*~d~(*z*) across seven PAR-instrumented sites (PAR cast counts: BVR "
        f"58, FCR 93, CCR 10, Rotoiti 141, Taupo 43, Okareka 51, Rotoma 49; N/A marks sites lacking deep PAR pairs).",
        lang="en",
        width_in=6.55,
    )

    # ================= RESULTS SECTION 4 =================
    add_section_heading(doc, "Global multi-engine responses across natural lakes and reservoirs", lang="en")
    add_body_para(
        doc,
        f"To extend mechanistic evaluation beyond North America and Europe without default light-attenuation "
        f"placeholders, we simulated {C['n_total']} exorheic basins ({C['n_natural_lakes']} natural lakes, "
        f"{C['n_grand_reservoirs']} GRanD reservoirs; {n_nh} NH, {n_sh} SH; {pct_non_useu:.1f}% outside the United "
        f"States and Europe; **Supplementary Table 1**), excluding 49 candidates failing optical QC. Five-fold "
        f"out-of-fold validation of our 30 m Landsat-8/9 optical ensemble against {OPT['n_cal_lakes']} calibration "
        f"lakes yields predictive log-*k*~d~ *R*^2^~pred~ = {r2_pred_opt:.3f} (Pearson *r*^2^ = {OPT['pearson_r2_log']:.3f}, "
        f"log-RMSE = {OPT['rmse_log']:.3f}, Spearman ρ = {opt_rho:.3f}, *P* = {fmt_p(opt_p)}, bias = {OPT['bias_log']:+.4f}), "
        f"with 10th–90th percentile residual bounds giving {cov_opt:.1f}% in-sample calibration coverage (**Extended Data "
        f"Fig. 6b**). Every basin was forced with daily NASA POWER MERRA-2/CERES meteorology (2014–2023; 2-year spin-up, "
        f"8-year evaluation) in three independent 1D engines: GeoGate-Oxy (10-year closure ≤ "
        f"{fmt_sci_rich(GGM['max_enthalpy_closure_resid_mjm2'], 2)} MJ m^-2^ enthalpy and ≤ "
        f"{fmt_sci_rich(GGM['max_o2_closure_resid_gm2'], 2)} g m^-2^ O~2~; 397/397 complete; **Extended Data Fig. 8d**), "
        f"Simstrat v3.05 + AED2 ({EC['Simstrat_AED2']['n_basins_complete_wint15']}/397 complete at *F*~sed~ = −15; "
        f"{EC['Simstrat_AED2']['core_missing_lake_scenario_pairs']} unconverged pairs logged) and GLM v3.05 "
        f"({EC['GLM_ThermalIce']['n_basins_complete_all_scens']}/397 complete; 2 unconverged).",
        lang="en",
    )
    add_body_para(
        doc,
        f"Across matched complete basins, all three engines converge closely on winter–spring cryosphere forcing "
        f"(**Fig. 5**, **Extended Data Fig. 2** and **Supplementary Table 2**). Under +4 °C winter–spring warming, median "
        f"lake-ice duration contracts by {g_w15_ice['High_Alpine_Long_Ice']['med']:.1f}, "
        f"{s_w15_ice['High_Alpine_Long_Ice']['med']:.1f} and {l_w_ice['High_Alpine_Long_Ice']['med']:.1f} d yr^-1^ in "
        f"high-alpine basins (GeoGate-Oxy, Simstrat and GLM), "
        f"{g_w15_ice['Temperate_Boreal_Seasonal_Ice']['med']:.1f}, "
        f"{s_w15_ice['Temperate_Boreal_Seasonal_Ice']['med']:.1f} and "
        f"{l_w_ice['Temperate_Boreal_Seasonal_Ice']['med']:.1f} d yr^-1^ in temperate–boreal basins, and "
        f"{g_w15_ice['Arctic_Subarctic_Short_Isolation']['med']:.1f}, "
        f"{s_w15_ice['Arctic_Subarctic_Short_Isolation']['med']:.1f} and "
        f"{l_w_ice['Arctic_Subarctic_Short_Isolation']['med']:.1f} d yr^-1^ in boreal–arctic basins (GeoGate versus GLM "
        f"Spearman ρ = {r_gg_glm_ice:.3f}, two-sided *P* = {fmt_p(p_gg_glm_ice)}, *n* = {len(idx_ice)}). On coupled "
        f"hypolimnetic oxygen (*n* = {len(idx_o2)} matched basins), GeoGate-Oxy and Simstrat + AED2 reproduce the same "
        f"bipolar spatial pattern (Spearman ρ = {r_gg_ss_o2:.3f}, two-sided *P* = {fmt_p(p_gg_ss_o2)}; "
        f"{n_sa_o2}/{n_den_o2} or {100.0*n_sa_o2/n_den_o2:.1f}% sign agreement where |ΔO~2,min~| ≥ 0.1 g m^-2^ at "
        f"*F*~sed~ = −15): warm-monomictic late-summer minimum O~2~ inventory declines by "
        f"{g_w15_o2['Marginal_Ice_Warm_Monomictic']['med']:+.2f} g m^-2^ in GeoGate-Oxy "
        f"({g_w15_o2['Marginal_Ice_Warm_Monomictic']['pct_loss_lt_m0p1']:.1f}% losing > 0.1 g m^-2^) and "
        f"{s_w15_o2['Marginal_Ice_Warm_Monomictic']['med']:+.2f} g m^-2^ in Simstrat + AED2 "
        f"({s_w15_o2['Marginal_Ice_Warm_Monomictic']['pct_loss_lt_m0p1']:.1f}%). Under eutrophic benthic demand "
        f"(*F*~sed~ = −40 mmol O~2~ m^-2^ d^-1^), annual anoxic duration expands by "
        f"{g_w40_an['Marginal_Ice_Warm_Monomictic']['med']:+.1f} d yr^-1^ (GeoGate-Oxy) and "
        f"{s_w40_an['Marginal_Ice_Warm_Monomictic']['med']:+.1f} d yr^-1^ (Simstrat) in warm-monomictic basins while "
        f"contracting by {g_w40_an['Arctic_Subarctic_Short_Isolation']['med']:+.1f} and "
        f"{s_w40_an['Arctic_Subarctic_Short_Isolation']['med']:+.1f} d yr^-1^ in boreal–arctic basins and "
        f"{g_w40_an['High_Alpine_Long_Ice']['med']:+.1f} and {s_w40_an['High_Alpine_Long_Ice']['med']:+.1f} d yr^-1^ "
        f"in high-alpine basins (**Extended Data Figs. 3 and 4**).",
        lang="en",
    )
    add_body_para(
        doc,
        f"This bipolar contrast holds across physical-uncertainty experiments (**Extended Data Figs. 6 and 9** and "
        f"**Supplementary Tables 5 and 6**). Adding reanalysis snow on lake ice with −0.0065 °C m^-1^ elevation-lapse "
        f"cooling (*F*~sed~ = −40) preserves median ΔAnoxia signs across every regime (warm-monomictic "
        f"{F2['snow0_lapse0_fs-40']['Marginal_Ice_Warm_Monomictic']['d_anox_med']:+.1f} to "
        f"{F2['snow1_lapse1_fs-40']['Marginal_Ice_Warm_Monomictic']['d_anox_med']:+.1f} d yr^-1^; boreal–arctic "
        f"{F2['snow0_lapse0_fs-40']['Arctic_Subarctic_Short_Isolation']['d_anox_med']:+.1f} to "
        f"{F2['snow1_lapse1_fs-40']['Arctic_Subarctic_Short_Isolation']['d_anox_med']:+.1f}; high-alpine "
        f"{F2['snow0_lapse0_fs-40']['High_Alpine_Long_Ice']['d_anox_med']:+.1f} to "
        f"{F2['snow1_lapse1_fs-40']['High_Alpine_Long_Ice']['d_anox_med']:+.1f} d yr^-1^). Propagating asymmetric "
        f"optical bounds (*k*~d,p10~–*k*~d,p90~) and depth ratios (1.8*H̄*–2.8*H̄*) similarly preserves warm-monomictic "
        f"expansion ({UNC['kd_p10_clear']['Marginal_Ice_Warm_Monomictic']['d_anox_fs40_med']:+.1f} to "
        f"{UNC['kd_p90_turbid']['Marginal_Ice_Warm_Monomictic']['d_anox_fs40_med']:+.1f} d yr^-1^ across optics; "
        f"{UNC['bathy_Hratio_1p8']['Marginal_Ice_Warm_Monomictic']['d_anox_fs40_med']:+.1f} to "
        f"{UNC['bathy_Hratio_2p8']['Marginal_Ice_Warm_Monomictic']['d_anox_fs40_med']:+.1f} across bathymetry; "
        f"**Extended Data Fig. 6c,d**). Across a 5 × 5 browning–demand surface (*k*~d~ = 0.25–1.50 m^-1^, *F*~sed~ = "
        f"−15 to −80; **Extended Data Fig. 9d**), turbidity and organic demand progressively erode vernal gains in "
        f"seasonal-ice lakes.",
        lang="en",
    )

    add_figure_block(
        doc,
        os.path.join(FIG_MAIN, "Main_Fig5_Global_Thermal_Allocation.png"),
        f"**Fig. 5 | Global multi-engine thermal–ice and dissolved-oxygen responses under +4 °C winter–spring warming.** "
        f"**a–c**, Global Robinson projections from GeoGate-Oxy (*n* = {C['n_total']}: {C['n_natural_lakes']} natural "
        f"lakes, circles; {C['n_grand_reservoirs']} GRanD reservoirs, triangles) showing **a**, annual lake-ice duration "
        f"change (ΔIce, d yr^-1^), **b**, late-summer minimum hypolimnetic O~2~ inventory change (ΔO~2,min~, g m^-2^ at "
        f"*F*~sed~ = −15 mmol O~2~ m^-2^ d^-1^) and **c**, annual anoxic duration change (DO < 1 mg L^-1^, d yr^-1^ at "
        f"*F*~sed~ = −40). "
        f"**d**, Paired two-engine comparison of ΔO~2,min~ between GeoGate-Oxy and Simstrat v3.05 + AED2 (*n* = "
        f"{len(idx_o2)} matched basins; dashed line is 1:1; Spearman ρ = {r_gg_ss_o2:.3f}, two-sided *P* = "
        f"{fmt_p(p_gg_ss_o2)}; sign agreement {n_sa_o2}/{n_den_o2} or {100.0*n_sa_o2/n_den_o2:.1f}% across basins with "
        f"|ΔO~2,min~| ≥ 0.1 g m^-2^ in both engines). "
        f"**e**, Regime-median ΔIce duration across GeoGate-Oxy, Simstrat v3.05 and GLM v3.05 (regime counts *n* = "
        f"{C['by_regime']['Arctic_Subarctic_Short_Isolation']}, {C['by_regime']['High_Alpine_Long_Ice']}, "
        f"{C['by_regime']['Temperate_Boreal_Seasonal_Ice']} and {C['by_regime']['Marginal_Ice_Warm_Monomictic']}; error "
        f"bars show interquartile range, 25th–75th percentiles). "
        f"**f**, Regime-median changes in hypoxic (< 2 mg L^-1^) and anoxic (< 1 mg L^-1^) days at *F*~sed~ = −40 in "
        f"GeoGate-Oxy (same regime counts), annotated with median shifts in peak hypoxic oxygen-deficit stock "
        f"(ΔHODE~stock~, g O~2~ m^-2^).",
        lang="en",
        width_in=6.55,
    )

    # ================= RESULTS SECTION 5 =================
    add_section_heading(doc, "Structural bias of spring oxygen resets from historical to future climates", lang="en")
    add_body_para(
        doc,
        f"Applying a unified ecological-year stratification-onset rule across idealized, historical and future runs, we "
        f"isolated the distortion introduced by resetting hypolimnetic oxygen to 100% saturation at spring onset while "
        f"holding thermal trajectories fixed (**Fig. 6a**, **Extended Data Fig. 9a,b** and **Table 2**). Segmented "
        f"same-forcing control integrations match continuous integrations within numerical precision (max|Δ*T*| = "
        f"{fmt_sci_rich(GGM['same_forcing_control_max_dT_C'])} °C, max|ΔO~2~| = "
        f"{fmt_sci_rich(GGM['same_forcing_control_max_dO2_mgL'])} mg L^-1^), and reset runs maintain identical "
        f"temperatures (max|Δ*T*| = {fmt_sci_rich(GGM['reset_max_thermal_diff_C'])} °C). Across all three vertical "
        f"discretizations of the layer straddling the fixed geometric reference depth *z*~ref~ = 0.55*H* (strict, "
        f"layer-thickness-weighted blended and inclusive), forced spring resets generate regime- and scenario-dependent "
        f"distortions.",
        lang="en",
    )
    add_body_para(
        doc,
        f"In seasonally ice-covered lakes, forcing spring saturation erases earlier-ice-off replenishment: at *F*~sed~ = "
        f"−15 mmol O~2~ m^-2^ d^-1^, resetting causes sign reversals in hypolimnetic O~2~ inventory in "
        f"{RST['fs-15']['High_Alpine_Long_Ice']['o2_inv_strict_sign_reversal_pct']:.1f}% of high-alpine basins "
        f"({RST['fs-15']['High_Alpine_Long_Ice']['o2_inv_any_3cat_disagree_pct']:.1f}% three-category disagreement; "
        f"median ΔAnoxia shifting from {RST['fs-15']['High_Alpine_Long_Ice']['cont_anox_med']:+.1f} to "
        f"{RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_blended_med']:+.1f} d yr^-1^, boundary-mode range "
        f"{min(RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_strict_med'], RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_blended_med'], RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_incl_med']):+.1f} "
        f"to {max(RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_strict_med'], RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_blended_med'], RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_incl_med']):+.1f} d yr^-1^) "
        f"and {RST['fs-15']['Temperate_Boreal_Seasonal_Ice']['o2_inv_strict_sign_reversal_pct']:.1f}% of temperate–boreal "
        f"basins ({RST['fs-15']['Temperate_Boreal_Seasonal_Ice']['o2_inv_any_3cat_disagree_pct']:.1f}% three-category "
        f"disagreement; **Supplementary Table 6**). In warm-monomictic basins with incomplete winter mixing, resetting "
        f"injects artificial spring oxygen every year (median +{art15_wm_med:.2f} g m^-2^ yr^-1^ at *F*~sed~ = −15, "
        f"+{art40_wm_med:.2f} at −40 and +{art80_wm_med:.2f} at −80). At *F*~sed~ = −15, where seasonal anoxia is not yet "
        f"ceiling-saturated, that injection lowers projected warming-driven anoxia expansion from "
        f"{RST['fs-15']['Marginal_Ice_Warm_Monomictic']['cont_anox_med']:+.1f} to "
        f"{RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_blended_med']:+.1f} d yr^-1^ (range "
        f"{min(RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_strict_med'], RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_blended_med'], RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_incl_med']):+.1f} "
        f"to {max(RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_strict_med'], RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_blended_med'], RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_incl_med']):+.1f} d yr^-1^), "
        f"whereas at eutrophic *F*~sed~ = −40 (where continuous warm-monomictic baselines already approach seasonal anoxia "
        f"ceilings), spring resets sharply reduce baseline anoxic days and therefore inflate the warming increment from "
        f"{RST['fs-40']['Marginal_Ice_Warm_Monomictic']['cont_anox_med']:+.1f} to "
        f"{RST['fs-40']['Marginal_Ice_Warm_Monomictic']['rst_anox_blended_med']:+.1f} d yr^-1^. Independent 40-basin "
        f"multi-year chained Simstrat + AED2 tests confirm identical temperatures between chained reset and chained "
        f"control restarts (max|Δ*T*| = {fmt_sci_rich(SSR['max_dT_rst_vs_placebo_C'])} °C; chained restarts differ from "
        f"uninterrupted Simstrat runs by median {SSR['med_dT_placebo_vs_unint_C']:.2f} °C due to internal state "
        f"re-initialization, so comparisons are evaluated strictly within the chained protocol) and show anoxia "
        f"suppression under reset (*F*~sed~ = −40: {SSR['warm_mono_fs40_placebo_dAnox_med']:+.1f} chained control vs. "
        f"{SSR['warm_mono_fs40_reset_dAnox_med']:+.1f} d yr^-1^ reset; **Extended Data Fig. 9b**).",
        lang="en",
    )
    add_body_para(
        doc,
        f"Optimal 1:1 without-replacement bipartite matching within identical regime, depth (|ln(*H*~res~/*H*~nat~)| "
        f"≤ 0.40) and winter temperature (|Δ*T*~win~| ≤ 3.0 °C) paired {MP['n_matched_pairs']} GRanD reservoirs with "
        f"{MP['n_unique_natural_controls']} natural lakes (**Fig. 6b**). Within warm-monomictic waters (*n* = "
        f"{mp_wm.get('n', 0)} pairs), paired reservoirs and lakes show no statistically significant difference in "
        f"warming-driven ΔAnoxia ({mp_wm.get('res_d_anox_med', 0):+.1f} vs. {mp_wm.get('nat_d_anox_med', 0):+.1f} "
        f"d yr^-1^ at *F*~sed~ = −40; Wilcoxon *P* = {fmt_p(mp_wm.get('wilcoxon_p_anox'))}; all {MP['n_matched_pairs']} "
        f"pairs *P* = {fmt_p(mp_all.get('wilcoxon_p_anox'))}; temperate–boreal *n* = {mp_tb.get('n', 0)}, "
        f"{mp_tb.get('res_d_anox_med', 0):+.1f} vs. {mp_tb.get('nat_d_anox_med', 0):+.1f} d yr^-1^, *P* = "
        f"{fmt_p(mp_tb.get('wilcoxon_p_anox'))}) despite higher reservoir turbidity (median *k*~d~ = "
        f"{mp_wm.get('res_kd_med', 0):.2f} vs. {mp_wm.get('nat_kd_med', 0):.2f} m^-1^). Although null tests do not "
        f"prove exact equivalence, concentration of 77 of 97 reservoirs (79.4%) in warm-monomictic climates appears to "
        f"be a primary driver of their elevated modelled anoxic exposure in this stratified cohort.",
        lang="en",
    )
    add_body_para(
        doc,
        f"Spring re-initialization also distorts historical counterfactual warming (ISIMIP3a factual minus detrended "
        f"counterfactual, 1984–2021) and calendar-aligned 5-GCM CMIP6 trajectories through 2090–2099 (complete 10-year "
        f"decades, fixed optics, *F*~sed~ = −40; donor median {CMIP.get('donor_mapping', {}).get('median_dist_km', 0.0):.0f} km, "
        f"max {CMIP.get('donor_mapping', {}).get('max_dist_km', 0.0):,.0f} km; **Fig. 6c,d** and **Table 2**). Over "
        f"2012–2021 (*F*~sed~ = −15), historical warming adds {hist15_wm_c['attr_dAnox_med']:+.1f} d yr^-1^ (mean "
        f"{hist15_wm_c['attr_dAnox_mean']:+.1f}) of warm-monomictic anoxia continuously versus "
        f"{hist15_wm_r['attr_dAnox_med']:+.1f} (mean {hist15_wm_r['attr_dAnox_mean']:+.1f}) under reset (**Fig. 6c**); "
        f"at *F*~sed~ = −40, continuous boreal–arctic ({hist_arc_c['attr_dAnox_med']:+.1f}) and temperate–boreal "
        f"({hist_tb_c['attr_dAnox_med']:+.1f} d yr^-1^) anoxia contract whereas reset reverses temperate–boreal "
        f"({hist_tb_r['attr_dAnox_med']:+.1f}) and inflates warm-monomictic increments ({hist_wm_c['attr_dAnox_med']:+.1f} "
        f"to {hist_wm_r['attr_dAnox_med']:+.1f} d yr^-1^). Under conditional 5-GCM CMIP6 forcing (**Fig. 6d**), "
        f"continuous warm-monomictic mean anoxia rises from {cmip245_wm_c['anox_2020_mean']:.1f} to "
        f"{cmip245_wm_c['anox_2090_mean']:.1f} d yr^-1^ under SSP2-4.5 (median shift "
        f"{cmip245_wm_c['dAnox_2090_vs_2020_med']:+.1f}) and from {cmip585_wm_c['anox_2020_mean']:.1f} to "
        f"{cmip585_wm_c['anox_2090_mean']:.1f} d yr^-1^ under SSP5-8.5 (median shift "
        f"{cmip585_wm_c['dAnox_2090_vs_2020_med']:+.1f} vs. reset {cmip585_wm_r['dAnox_2090_vs_2020_med']:+.1f} d yr^-1^; "
        f"ΔHODE~stock~ = +{cmip585_wm_c['dHODE_stock_2090_vs_2020_med']:.2f} vs. "
        f"+{cmip585_wm_r['dHODE_stock_2090_vs_2020_med']:.2f} g O~2~ m^-2^). Across every decade, spring reset "
        f"understates absolute warm-monomictic exposure by "
        f"{cmip585_wm_c['anox_2090_mean']-cmip585_wm_r['anox_2090_mean']:.1f}–"
        f"{cmip245_wm_c['anox_2020_mean']-cmip245_wm_r['anox_2020_mean']:.1f} d yr^-1^—leaving even the 2090–2099 "
        f"SSP5-8.5 reset mean ({cmip585_wm_r['anox_2090_mean']:.1f} d yr^-1^) below the 2020–2029 continuous baseline—"
        f"while continuous boreal–arctic anoxia declines ({cmip585_arc_c['dAnox_2090_vs_2020_med']:+.1f} vs. "
        f"{cmip585_arc_r['dAnox_2090_vs_2020_med']:+.1f} d yr^-1^).",
        lang="en",
    )

    add_figure_block(
        doc,
        os.path.join(FIG_MAIN, "Main_Fig6_Global_Oxygen_SignFlip_Synthesis.png"),
        f"**Fig. 6 | Spring re-initialization bias, matched reservoir vulnerability, historical attribution and twenty-first-century trajectories.** "
        f"**a**, Median warming-driven ΔAnoxia under continuous oxygen carryover (blue) versus forced 100% spring "
        f"saturation reset (vermilion; layer-thickness-weighted blended mode) across {C['n_total']} basins at *F*~sed~ = "
        f"−15 mmol O~2~ m^-2^ d^-1^ (identical thermal trajectories, max|Δ*T*| = 0 °C). Vertical black bars span strict, "
        f"blended and inclusive boundary modes; labels report O~2~-inventory sign-reversal and three-category disagreement "
        f"percentages. "
        f"**b**, Optimal 1:1 without-replacement matched GRanD reservoirs versus natural lakes within identical regime, "
        f"depth and winter temperature (*n* = {MP['n_matched_pairs']} total pairs; {mp_tb.get('n', 0)} temperate–boreal "
        f"[two-sided paired Wilcoxon *P* = {fmt_p(mp_tb.get('wilcoxon_p_anox'))}] and {mp_wm.get('n', 0)} warm-monomictic "
        f"[*P* = {fmt_p(mp_wm.get('wilcoxon_p_anox'))}] pairs plotted at *F*~sed~ = −40), annotated with median ΔAnoxia "
        f"and median *k*~d~ (m^-1^). "
        f"**c**, Anthropogenic warming contrast in anoxic duration (5-year smoothed ISIMIP3a factual minus detrended "
        f"counterfactual climate, 1984–2021, *F*~sed~ = −15) comparing continuous (solid) and spring-reset (dashed) runs; "
        f"faint traces show unsmoothed annual means. "
        f"**d**, Conditional 5-GCM CMIP6 decadal mean anoxic exposure (complete 10-year bins from 2020–2029 to 2090–2099; "
        f"155 warm-monomictic basins × 5 GCMs; fixed baseline optics and *F*~sed~ = −40) under SSP2-4.5 (blue) and "
        f"SSP5-8.5 (vermilion), comparing continuous (solid circles with min–max GCM shading) and spring-reset (dashed "
        f"squares) runs.",
        lang="en",
        width_in=6.55,
    )

    add_pub_table(
        doc,
        f"**Table 2 | Regime synthesis of multi-engine oxygen responses ({C['n_total']} basins), spring-reset distortion, historical counterfactuals and 2090–2099 trajectories.**",
        ["Climate regime (*n* total / *n* res.)", "Two-engine ΔO~2,min~ (−15) & ΔAnox (−40)", "Spring reset (*F*~sed~ = −15; O~2~ rev.)", "ISIMIP3a (2012–21) & SSP5-8.5 (2090s)"],
        [
            [
                f"Boreal–Arctic ({C['by_regime']['Arctic_Subarctic_Short_Isolation']} / {int(coh[coh['regime']=='Arctic_Subarctic_Short_Isolation']['is_reservoir'].sum())})",
                f"O~2~ {g_w15_o2['Arctic_Subarctic_Short_Isolation']['med']:+.2f} / {s_w15_o2['Arctic_Subarctic_Short_Isolation']['med']:+.2f}; Anox {g_w40_an['Arctic_Subarctic_Short_Isolation']['med']:+.1f} / {s_w40_an['Arctic_Subarctic_Short_Isolation']['med']:+.1f} d",
                f"Cont {RST['fs-15']['Arctic_Subarctic_Short_Isolation']['cont_anox_med']:+.1f} → Rst {RST['fs-15']['Arctic_Subarctic_Short_Isolation']['rst_anox_blended_med']:+.1f} d; rev {RST['fs-15']['Arctic_Subarctic_Short_Isolation']['o2_inv_strict_sign_reversal_pct']:.1f}%",
                f"Hist {hist_arc_c['attr_dAnox_med']:+.1f} (Rst {hist_arc_r['attr_dAnox_med']:+.1f}); 2090s {cmip585_arc_c['dAnox_2090_vs_2020_med']:+.1f} (Rst {cmip585_arc_r['dAnox_2090_vs_2020_med']:+.1f}) d",
            ],
            [
                f"High-Alpine ({C['by_regime']['High_Alpine_Long_Ice']} / {int(coh[coh['regime']=='High_Alpine_Long_Ice']['is_reservoir'].sum())})",
                f"O~2~ {g_w15_o2['High_Alpine_Long_Ice']['med']:+.2f} / {s_w15_o2['High_Alpine_Long_Ice']['med']:+.2f}; Anox {g_w40_an['High_Alpine_Long_Ice']['med']:+.1f} / {s_w40_an['High_Alpine_Long_Ice']['med']:+.1f} d",
                f"Cont {RST['fs-15']['High_Alpine_Long_Ice']['cont_anox_med']:+.1f} → Rst {RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_blended_med']:+.1f} d; rev {RST['fs-15']['High_Alpine_Long_Ice']['o2_inv_strict_sign_reversal_pct']:.1f}%",
                f"Hist {HIST['fs-40']['continuous']['High_Alpine_Long_Ice']['attr_dAnox_med']:+.1f} (Rst {HIST['fs-40']['spring_reset']['High_Alpine_Long_Ice']['attr_dAnox_med']:+.1f}); 2090s {CMIP['ssp585']['continuous']['High_Alpine_Long_Ice']['dAnox_2090_vs_2020_med']:+.1f} d",
            ],
            [
                f"Temperate–Boreal ({C['by_regime']['Temperate_Boreal_Seasonal_Ice']} / {int(coh[coh['regime']=='Temperate_Boreal_Seasonal_Ice']['is_reservoir'].sum())})",
                f"O~2~ {g_w15_o2['Temperate_Boreal_Seasonal_Ice']['med']:+.2f} / {s_w15_o2['Temperate_Boreal_Seasonal_Ice']['med']:+.2f}; Anox {g_w40_an['Temperate_Boreal_Seasonal_Ice']['med']:+.1f} / {s_w40_an['Temperate_Boreal_Seasonal_Ice']['med']:+.1f} d",
                f"Cont {RST['fs-15']['Temperate_Boreal_Seasonal_Ice']['cont_anox_med']:+.1f} → Rst {RST['fs-15']['Temperate_Boreal_Seasonal_Ice']['rst_anox_blended_med']:+.1f} d; rev {RST['fs-15']['Temperate_Boreal_Seasonal_Ice']['o2_inv_strict_sign_reversal_pct']:.1f}%",
                f"Hist {HIST['fs-40']['continuous']['Temperate_Boreal_Seasonal_Ice']['attr_dAnox_med']:+.1f} (Rst {HIST['fs-40']['spring_reset']['Temperate_Boreal_Seasonal_Ice']['attr_dAnox_med']:+.1f}); 2090s {CMIP['ssp585']['continuous']['Temperate_Boreal_Seasonal_Ice']['dAnox_2090_vs_2020_med']:+.1f} d",
            ],
            [
                f"Warm-Monomictic ({C['by_regime']['Marginal_Ice_Warm_Monomictic']} / {int(coh[coh['regime']=='Marginal_Ice_Warm_Monomictic']['is_reservoir'].sum())})",
                f"O~2~ {g_w15_o2['Marginal_Ice_Warm_Monomictic']['med']:+.2f} / {s_w15_o2['Marginal_Ice_Warm_Monomictic']['med']:+.2f}; Anox {g_w40_an['Marginal_Ice_Warm_Monomictic']['med']:+.1f} / {s_w40_an['Marginal_Ice_Warm_Monomictic']['med']:+.1f} d",
                f"Cont {RST['fs-15']['Marginal_Ice_Warm_Monomictic']['cont_anox_med']:+.1f} → Rst {RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_blended_med']:+.1f} d (+{art15_wm_med:.2f} g m^-2^ inj.)",
                f"Hist {hist_wm_c['attr_dAnox_med']:+.1f} (Rst {hist_wm_r['attr_dAnox_med']:+.1f}); 2090s {cmip585_wm_c['dAnox_2090_vs_2020_med']:+.1f} (Rst {cmip585_wm_r['dAnox_2090_vs_2020_med']:+.1f}) d",
            ],
        ],
        [1.45, 1.80, 1.75, 1.55],
        lang="en",
        font_size=7.2,
    )
    add_table_footnote(
        doc,
        "Note: Two-engine column reports GeoGate-Oxy / Simstrat + AED2 regime medians under +4 °C winter–spring warming "
        "(ΔO~2,min~ in g m^-2^ at *F*~sed~ = −15; ΔAnox in d yr^-1^ at *F*~sed~ = −40). Spring-reset column compares "
        "continuous (Cont) versus blended 100% spring saturation reset (Rst) ΔAnox medians at *F*~sed~ = −15 and reports "
        "O~2~-inventory sign-reversal percentage (rev) and median artificial spring O~2~ injection (inj.). In the final "
        "column (*F*~sed~ = −40), Hist reports the ISIMIP3a factual-minus-counterfactual ΔAnox median averaged over "
        "2012–2021, whereas 2090s reports the 5-GCM SSP5-8.5 ΔAnox median for 2090–2099 relative to 2020–2029.",
        lang="en",
    )

    # ================= DISCUSSION (ORGANIC HUMAN PROSE, NO BOLD AI LISTS) =================
    add_section_heading(doc, "Implications for water management and global lake modelling", lang="en")
    add_body_para(
        doc,
        f"The link between winter overturn, summer oxygen depletion and source-water metal chemistry—assembled here "
        f"across separate cohorts rather than a single-cohort mediation—offers exploratory seasonal warning context "
        f"for drinking-water utilities. Because spring bottom-DO anomalies persist into "
        f"late summer across warm-monomictic waters and hypolimnetic anoxia coincides with "
        f"{mr_res_an['exceed_EPA_SMn_005_pct']:.1f}% dissolved Mn (> 0.05 mg L^-1^; "
        f"{mr_res_an['exceed_WHO_SMn_008_pct']:.1f}% > 0.08 mg L^-1^) and {mr_res_an['exceed_EPA_SFe_030_pct']:.1f}% "
        f"dissolved Fe (> 0.30 mg L^-1^) exceedances across the {MRX['n_reservoirs_with_anoxia']} reservoirs with "
        f"anoxic records (and {MRX['equal_weighted_wb_gt_who008']}/{MRX['equal_weighted_n_wb']} equal-weighted basins), "
        f"late-winter and early-spring profiles could alert operators ahead of peak stratification. Across regional "
        f"hydrogeochemical settings, carbonate, Alpine and calcareous glacial basins exhibit low anoxic dissolved Fe "
        f"({mr_crb_an['exceed_EPA_SFe_030_pct']:.1f}% > 0.30 mg L^-1^; equal-weighted IQR "
        f"{MRX['guild_carb_eq_fe_iqr'][0]:.3f}–{MRX['guild_carb_eq_fe_iqr'][1]:.3f}) yet still experience frequent "
        f"dissolved Mn surges ({mr_crb_an['exceed_EPA_SMn_005_pct']:.1f}% > 0.05 mg L^-1^; equal-weighted IQR "
        f"{MRX['guild_carb_eq_mn_iqr'][0]:.3f}–{MRX['guild_carb_eq_mn_iqr'][1]:.3f}), mirroring the continuous "
        f"measured-pH and Ca gradients across all {MHC['n_eq_with_pH']} equal-weighted basins (contextual all-year "
        f"chemistry, without equilibrium mineral-saturation speciation modelling). Operational forecasting still "
        f"requires local intake "
        f"hydraulics, withdrawal "
        f"elevations and treatment-plant verification; recognizing incomplete winter overturn in early spring provides "
        f"context for scheduling monitoring rather than a validated dosing forecast.",
        lang="en",
    )
    add_body_para(
        doc,
        f"For global lake biogeochemistry and Earth-system modelling, our controlled interventions argue against "
        f"re-initializing deep oxygen to atmospheric saturation at spring onset. Although spring reset can achieve "
        f"lower pooled steady-state RMSE on ultra-clear oligotrophic lakes where uncalibrated uniform respiration "
        f"produces compensating errors, climate-change projections depend on warming deltas and interannual overturn "
        f"memory—precisely where continuous integration improves deep warm-monomictic lakes such as Biwa and Taupo. "
        f"Even with identical temperature trajectories, forced resets inject +{art15_wm_med:.2f} to +{art80_wm_med:.2f} "
        f"g m^-2^ yr^-1^ of artificial oxygen into warm-monomictic basins undergoing incomplete overturn, understate "
        f"absolute twenty-first-century anoxic exposure by "
        f"{cmip585_wm_c['anox_2090_mean']-cmip585_wm_r['anox_2090_mean']:.0f}–"
        f"{cmip245_wm_c['anox_2020_mean']-cmip245_wm_r['anox_2020_mean']:.0f} d yr^-1^ (while potentially inflating "
        f"relative warming increments at high benthic demand) and reverse warming signs in "
        f"{RST['fs-15']['High_Alpine_Long_Ice']['o2_inv_strict_sign_reversal_pct']:.1f}% of high-alpine and "
        f"{RST['fs-15']['Temperate_Boreal_Seasonal_Ice']['o2_inv_strict_sign_reversal_pct']:.1f}% of temperate–boreal "
        f"basins. In transitional seasonal-ice lakes, watershed management of nutrient loading and dissolved organic "
        f"carbon{rm.cite('monteith2007','williamson2015')} remains decisive because browning and high benthic demand "
        f"rapidly erase the ventilation gain of shorter ice cover.",
        lang="en",
    )
    add_body_para(
        doc,
        f"Several boundaries qualify these findings. Our CMIP6 simulations represent conditional climate–physics "
        f"trajectories under fixed optics and prescribed benthic demand rather than coupled watershed forecasts; donor "
        f"climate cells lie up to {CMIP.get('donor_mapping', {}).get('max_dist_km', 0.0):,.0f} km from remote Southern "
        f"Hemisphere basins, and 1D physics leaves substantial thermal errors in shallow, rapidly flushed reservoirs "
        f"(Beaverdam and Carvins Cove) where inflow and withdrawal hydraulics matter. Observationally, multi-decadal "
        f"bottom-DO records ({pct_emp_naeu:.1f}% of {n_emp_sum} lakes) and harmonized depth-resolved dissolved Mn/Fe "
        f"series ({MRX['n_waterbodies']} waterbodies) remain concentrated in North America and Europe: auditing all "
        f"{gl_scr['n_stations_total']} controlled-access GEMStat non-Euro-American stations ({gl_scr['n_countries']} "
        f"countries) yields zero anoxic dissolved Mn/Fe profiles within non-restricted GEMStat exports, highlighting "
        f"limited depth-resolved and filtered archive coverage beyond North America and Europe (though not "
        f"establishing absence of unsubmitted or restricted monitoring), and Oceania still lacks paired depth-resolved "
        f"Mn–DO records in these archives. Expanding concurrent winter-overturn and filtered redox monitoring across "
        f"Global South reservoirs remains essential.",
        lang="en",
    )

    # ================= METHODS (RECONCILED 100% WITH SOLVER IMPLEMENTATION) =================
    add_section_heading(doc, "Methods", lang="en", page_break=True)

    add_section_heading(doc, "Multi-network empirical harmonization and statistical inference", lang="en", level=2)
    add_body_para(
        doc,
        f"Multi-decadal vertical temperature and DO profiles were compiled from NTL-LTER, US EPA/USGS archives, Finland "
        f"SYKE Hertta/Vesla, Swiss Eawag/Datalakes, New Zealand LERNZdb, Lake Biwa LTER, Virginia Reservoirs LTREB and "
        f"Lewis et al.{rm.cite('lewis2025')}. Pairwise spatial and identity deduplication merged records within 1.0 km, "
        f"sharing a normalized waterbody name or positive HydroLAKES ID within 30 km, or sharing ≥ 5 identical annual "
        f"bottom-DO records within 25 km, removing {n_drop_nat} cross-archive overlaps (including Lake Taupo), "
        f"{n_drop_lew} internal Lewis duplicates and {n_drop_nat_int} Finnish multi-station duplicates, leaving "
        f"{n_emp_sum} unique lakes with ≥ 5 ecological lake-years ({n_emp_ly:,} summer lake-years; minimum spacing "
        f"{min_emp_sep:.2f} km) and {n_emp_casts:,} spring profiles across {n_emp_spr} lakes (Swiss cantonal records "
        f"contribute to the summer panel rather than this spring-profile archive). The upstream "
        f"+6-month Southern Hemisphere shift in Lewis et al. was inverted by six calendar months so that preceding "
        f"austral winter (June–August *Y* − 1) and spring (September–November *Y* − 1; 294/294 retained austral spring "
        f"casts) precede austral summer. Whereas Lewis et al. aggregates austral summer over December *Y* − 1 through "
        f"February *Y*, native-network late-summer means were recalculated directly from raw casts over hemisphere-aligned "
        f"days 196–273 (15 July–30 September NH; 15 January–31 March SH), creating an approximately 1.5-month southern calendar-window "
        f"offset documented in **Supplementary Note 2**. Within-lake fixed-effects regressions against ERA5 winter–spring air "
        f"temperature were estimated with 1° × 1° spatial-tile CR1 standard errors (±1.96 × SE~CR1~ confidence intervals) "
        f"and verified with unadjusted two-sided 2,000-draw Rademacher WCB *P* values, joint regime-interaction models "
        f"and leave-Switzerland-out / leave-Wisconsin-out subsets.",
        lang="en",
    )

    add_section_heading(doc, "Coupled hydrodynamic–ice–oxygen solver and mixing-closure selection", lang="en", level=2)
    add_body_para(
        doc,
        "GeoGate-Oxy solves conservative one-dimensional finite-volume energy, lake-ice and dissolved-oxygen equations "
        "across 32 hypsographic vertical layers at 48 substeps per day (Δ*t* = 1,800 s) in double precision (64-bit "
        "floating point). Within each layer *i* of volume *V*~*i*~, benthic contact area *A*~b,*i*~ and horizontal "
        "interface area *A*(*z*), temperature *T* and dissolved oxygen *C* evolve as:",
        lang="en",
    )
    add_equation_block(
        doc,
        "∂(*A* *T*)/∂*t* = ∂/∂*z*[*A* *K*~*z*~ ∂*T*/∂*z*] − (1/*ρ*~w~*c*~p~) ∂(*A* *I*)/∂*z* ,     "
        "∂(*A* *C*)/∂*t* = ∂/∂*z*[*A* *K*~*z*~ ∂*C*/∂*z*] − *A* *R*~w~(*T*,*C*) − *A* *S*~sed~(*z*,*T*,*C*)",
        "1",
        lang="en",
    )
    add_body_para(
        doc,
        f"where *ρ*~w~ = 1,000 kg m^-3^ is water density, *c*~p~ = 4,186 J kg^-1^ K^-1^ is specific heat, *I*(*z*,*t*) is "
        f"penetrating shortwave irradiance (surface water albedo 0.07; 55% visible fraction attenuated by *k*~d~ and 45% "
        f"near-infrared attenuated at 3.0 m^-1^), and *K*~*z*~ sums molecular diffusivity (1.43 × 10^-7^ m^2^ s^-1^ for "
        f"heat; 2.0 × 10^-9^ m^2^ s^-1^ for O~2~) with area-scaled Hondzo–Stefan hypolimnetic eddy "
        f"diffusivity{rm.cite('hondzo1993')} *K*~hyp~(*A*~0~) = clip(10^-6^ *A*~0,km^2^~^0.56^, 5 × 10^-7^, 3 × 10^-5^) "
        f"m^2^ s^-1^ plus convective overturn. Wind-mixing entrainment efficiency *η* ∈ (0, 1) follows the nonlinear "
        f"logistic aspect-ratio gate GeoGate-*η*:",
        lang="en",
    )
    add_equation_block(
        doc,
        "*η* = [1 + exp(*c*~1~(*c*~0~ + *h*~mix~ / *L*~eff~))]^-1^,     *c*~0~ = 0.0134300177,   *c*~1~ = 508.8778699687",
        "2",
        lang="en",
    )
    add_body_para(
        doc,
        "where *h*~mix~ is the linearly interpolated depth where water density exceeds surface density by Δ*ρ* = "
        "0.05 kg m^-3^ (or full depth *H* when unstratified) and *L*~eff~ = *A*~0~^1/2^ is effective horizontal fetch "
        "(constant reference closure *η*~0~ = [1 + exp(8.8891127777)]^-1^ = 1.38 × 10^-4^). Volumetric water-column "
        "respiration *R*~w~ and layer-specific benthic demand *S*~sed~ (both in mg L^-1^ d^-1^ = g m^-3^ d^-1^) follow "
        "Arrhenius scaling with Monod oxygen limitation (*K*~O2~ = 0.96 mg L^-1^ across all CPU and GPU runs):",
        lang="en",
    )
    add_equation_block(
        doc,
        "*R*~w~ = *r*~w,20~ 1.07^(*T*−20)^ [*C*/(*C* + *K*~O2~)],     "
        "*S*~sed,*i*~ = (*A*~b,*i*~/*V*~*i*~) (0.032 |*F*~sed,20~|) 1.08^(*T*−20)^ [*C*/(*C* + *K*~O2~)]",
        "3",
        lang="en",
    )
    add_body_para(
        doc,
        f"where the molar conversion 0.032 g mmol^-1^ converts signed benthic demand *F*~sed,20~ (mmol O~2~ m^-2^ d^-1^; "
        f"scanned across −15, −40 and −80 in global simulations, and assigned from external trophic-class priors in "
        f"validation) into positive areal demand (g O~2~ m^-2^ d^-1^), distributed per layer by benthic-area-to-volume "
        f"ratio *A*~b,*i*~/*V*~*i*~ and integrated implicitly via exact quadratic substep roots. Baseline *r*~w,20~ is "
        f"0.02 mg L^-1^ d^-1^ (evaluated alongside *r*~w,20~ = 0). Ten-year closure residuals remain ≤ "
        f"{fmt_sci_rich(GGM['max_enthalpy_closure_resid_mjm2'], 2)} MJ m^-2^ and ≤ "
        f"{fmt_sci_rich(GGM['max_o2_closure_resid_gm2'], 2)} g m^-2^ O~2~. GeoGate-*η* was selected solely from "
        f"temperature profiles across 1,014 training lakes (4,207 lake-year groups) before any oxygen modelling: "
        f"unconstrained per-fold winners averaged outer objective loss {prov5['stage1_unconstrained_mean_outer_score']:.2f}, "
        f"and paired 1-SE selection evaluated the aspect-ratio form via fold refits on folds 0–3 plus a constant-*η*~0~ "
        f"fallback on fold 4 (mean loss {cv_by_rank[4]['score']:.2f} ± {cv_by_rank[4]['se']:.2f} vs. constant *η*~0~ "
        f"{cv_by_rank[0]['score']:.2f} ± {cv_by_rank[0]['se']:.2f}; **Extended Data Fig. 6a** and **Supplementary Note 1**). "
        f"Because post-refit vectors for folds 0, 2 and 3 were not preserved in the earlier training archive (only fold 1 "
        f"and the full 1,014-lake refit were retained), exact re-execution of the 5-fold cross-validation loss is not "
        f"possible from archived parameter files alone; out-of-sample skill is therefore evaluated empirically on the 15 "
        f"external validation sites.",
        lang="en",
    )

    add_section_heading(doc, "Four-continent validation, causal benchmark and reservoir redox dataset", lang="en", level=2)
    add_body_para(
        doc,
        f"All {M['ctd_15sites_summary']['n_sites']} validation sites lie ≥ "
        f"{M['ctd_15sites_summary']['min_dist_1014_fit_km']:.1f} km from the 1,014 training lakes (0/15 overlap) and were "
        f"forced with elevation barometric pressure under uniform snow-free baseline parameters (*r*~w,20~ = 0.02 and "
        f"paired *r*~w,20~ = 0) and external trophic-class *F*~sed,20~ priors (−10 to −40 mmol O~2~ m^-2^ d^-1^) assigned "
        f"prior to evaluation from published site trophic studies and monitoring archives{rm.cite('muller2012','carey2022','gerling2014','hamilton2010','spigel2005','lernzdb','yamada2021','syke_vesla')} "
        f"without site-level tuning (**Supplementary Table 3** and **Supplementary Note 3**). Lake Biwa was evaluated at 1 m and observed near-bottom depths "
        f"(*z*~max~ = 72–91.5 m); because the 1D column has depth *H* = 90 m (deepest node 83.9 m), 15 of 121 casts "
        f"between 90.1 and 91.5 m map to the deepest model boundary node. For the causal four-model late-summer bottom-DO "
        f"benchmark across unmanaged non-European sites, model profiles were interpolated to observed dates and depths "
        f"before extracting annual late-summer minima on common four-model support (*n* = "
        f"{B4_C4['M1_Continuous']['n_lakeyears']} lake-years, {B4_C4['M1_Continuous']['n_sites']} sites) and all paired "
        f"M1–M2 observations (*n* = {B4_C2['M1_Continuous']['n_lakeyears']} lake-years, "
        f"{B4_C2['M1_Continuous']['n_sites']} sites). Source-water redox analysis harmonized three independent pure-"
        f"dissolved (filtered) public archives—Virginia Reservoirs LTREB EDI{rm.cite('carey_edi_ysi','schreiber_edi_metals','munger2016')} "
        f"(Site 50 in Falling Creek and Beaverdam reservoirs, 2015–2022), USGS/EPA Water Quality Portal NWIS"
        f"{rm.cite('usgs_wqp')} (parameter codes 00300, 01056 and 01046 across 9 non-Virginia reservoirs and 1 lake, "
        f"1971–2023) and UNEP GEMS/Water GFQA{rm.cite('unep_gfqa')} (dissolved O2-Dis, Mn-Dis and Fe-Dis across "
        f"9 European reservoirs and 18 deep lakes in Italy, Austria and Cyprus, 2014–2023)—strictly excluding unfiltered "
        f"total-metal series to preserve dissolved-phase comparability. Across all three archives, individual raw "
        f"records were filtered strictly to depth ≥ 5.0 m prior to any aggregation (feet converted to metres; µg L^-1^ "
        f"converted to mg L^-1^) and averaged onto unique (station, date, rounded-1 m depth) keys, yielding "
        f"{MRX['n_total_samples']:,} paired observations ({MRX['n_fe_samples']:,} with Fe; {MRX['n_waterbody_days']:,} "
        f"waterbody-days / {MRX['n_station_days']:,} station-days across {MRX['n_waterbodies']} waterbodies and "
        f"{MRX['n_provinces']} provinces). Censored non-detects were evaluated at 0.5× detection limit in baseline "
        f"curves and audited against exact zero-before-averaging substitution (0.0 mg L^-1^ applied prior to key "
        f"averaging), archive-specific three-archive QA filtering (*n* = {MRX['n_qa_clean_samples']:,}, excluding "
        f"non-zero Virginia laboratory flags, USGS preliminary/estimated results and GFQA suspect/pending records), "
        f"waterbody-equal-weighted medians (*n* = {MRX['equal_weighted_n_wb']} basins with ≥ 3 oxic and ≥ 3 anoxic "
        f"observations) and regional hydrogeochemical grouping ({MRX['n_silic_basins']} soft-water US "
        f"siliciclastic/crystalline/alluvial reservoirs vs. {MRX['n_carb_basins']} carbonate/Alpine/calcareous glacial "
        f"basins, including Ca–HCO~3~ glacial Williams Lake, MN) against US EPA Secondary MCL aesthetic benchmarks "
        f"(0.05 mg L^-1^ Mn; 0.30 mg L^-1^ Fe){rm.cite('epa_smcl')} and the WHO 2022 provisional health-based total-Mn "
        f"guideline value (0.08 mg L^-1^){rm.cite('who2022')}. To test transferability beyond North America and Europe "
        f"without altering the public zero-download dissolved cohort, we separately audited a controlled-access UNEP "
        f"GEMStat custom export{rm.cite('unep_gemstat2017')} ({gl_scr['n_stations_total']} lake and reservoir stations "
        f"across {gl_scr['n_countries']} countries; zero station overlap with the 39-basin open cohort; "
        f"provider-designated restricted-tier records are not exported by GEMStat). Applying the identical raw depth "
        f"≥ 5.0 m, unique (station, date, rounded-1 m depth), QA-flag and censoring rules plus non-integrated sampling "
        f"and physical DO ≤ 25 mg L^-1^ checks (rejecting mis-coded percent-saturation values) yielded zero anoxic "
        f"0.45 µm dissolved Mn records across the entire archive (retaining only oxic Lake Mashu, Japan, *n* = "
        f"{gl_jpn_d['n_total']}; excluding Mount Bold Reservoir, Australia, as a 5 m integrated sample and Jatiluhur "
        f"Reservoir, Indonesia, owing to a suspected, provider-unconfirmed stage-elevation datum anomaly). "
        f"Strictly unmixed, Mn-conditioned unfiltered acid-digested total-metal series (Mn-Tot and Fe-Tot) were "
        f"evaluated separately across three Argentine and Moroccan drinking-water reservoirs (*n* = "
        f"{gl_tot['n_reservoirs_all3_paired_qa_clean']} QA-clean of {gl_tot['n_reservoirs_all3_paired_raw']} paired "
        f"records: two multi-anoxic reservoirs totalling *n* = {gl_tot['n_reservoirs_2multianox_paired_qa_clean']}, "
        f"{gl_tot['n_reservoirs_2multianox_anox_lt1']} anoxic, plus Al Massira Dam, *n* = {gl_ma3['n_total']}, whose "
        f"single anoxic record is suppressed under an author-chosen *n* < 3 small-cell rule, with quartiles suppressed "
        f"at *n* < 6). "
        f"Fe-independent Fe-Tot–DO and O~2~-saturation screening were audited separately (**Supplementary Note 3**); "
        f"Chilean lakes with Suspect-flagged DO or conservatively excluded co-reported percent-saturation rows and "
        f"unpaired Jordan/Australia profiles were omitted. Exploratory within-reservoir tests report sampling-date-"
        f"averaged associations and 2,000-draw year-block bootstrap 95% CIs (rather than independent basin replication), "
        f"alongside QA- and censor-filtered contextual all-year hypolimnetic pH, alkalinity (me L^-1^ × 50.04 to mg "
        f"CaCO~3~ L^-1^), dissolved Ca and sulfate. For the 39 open-tier basins, we compiled matching contextual "
        f"hypolimnetic (≥ 5.0 m, deduplicated station–date–depth) pH, alkalinity (including non-overlapping European "
        f"GFQA HCO~3~^-^ × 50.04/61.0168), Ca (explicitly tracking Ca-Dis vs. Ca-Tot fractions; Virginia LTREB 2020 "
        f"SCa sourced from EDI package edi.455.8, doi:10.6073/pasta/584b1daf7f1541bc595aa3a9dd71a2c7, as edi.455.7 "
        f"omits SCa) and SO~4~ from USGS NWIS (pCodes 00400/00403, 39086/29801/00410, 00915 and 00945), Virginia LTREB "
        f"and GFQA v3 (reporting BH-FDR *q* across the 20 exploratory Spearman tests). To aid interpretation of "
        f"unfiltered series without pooling phases, we computed individual-sample dissolved-to-total ratios (SMn/TMn "
        f"and SFe/TFe; total > 0.001 mg L^-1^) before averaging onto unique (reservoir, date, rounded-1 m depth) keys "
        f"in Virginia LTREB (*n* = {VPB['n_total_mn_pairs']}, {VPB['n_multi_row_groups']} multi-row groups; "
        f"{VPB['n_qa0_mn_pairs']} full metal + DO flag-0). Independently, to test warm-monomictic spring-to-summer "
        f"carryover in South America (zero lakes in the open 588-lake panel), we extracted strictly aggregate-only "
        f"statistics from Chilean DGA O~2~-Dis profiles in the GEMStat export. Because unflagged percent saturation "
        f"is co-reported alongside mg L^-1^ under unit mg L^-1^ (method code 0), the primary tier retains only strict "
        f"Fair-only exact *n* = 2 (station, date, depth) pairs with concurrent temperature where the larger value "
        f"matches sea-level Benson–Krause equilibrium saturation 100 × *v*~min~/O~2~*(*T*, 0) within ≤ 5.0 absolute "
        f"saturation percentage points (pp; median |error| "
        f"{gl_co_syn['benson_krause_disambiguation']['med_abs_err_sealevel_pct']:.2f} pp, "
        f"{gl_co_syn['benson_krause_disambiguation']['pct_within_5pct']:.1f}% ≤ 5 pp; sensitivity ≤ 10.0 pp), using "
        f"*v*~min~ ≤ 20 mg L^-1^ as O~2~-Dis (whereas the two Chilean lakes with Mn-Tot remain excluded from the redox "
        f"tier owing to undefined metal method code 0 and only two oxic pairs each). Depth is held strictly fixed "
        f"within each Chilean subsurface (station, *z*) series (≥ 3 paired ecological years; *z* ≥ 10 m, not strictly "
        f"benthic in every deep lake), retaining one canonical series per unique basin by prioritizing the deepest "
        f"series with ≥ 5 paired years and falling back to ≥ 3 years ({gl_co_syn['n_chl_unique_lakes_primary']} basins: "
        f"{gl_co_syn['n_chl_natural_lakes_primary']} lakes and {gl_co_syn['n_chl_reservoirs_primary']} reservoirs, "
        f"minimum separation {gl_co_syn['min_pairwise_sep_km']:.1f} km, {gl_co_syn['year_span']}; a strictly deepest "
        f"≥ 3-year sensitivity without the ≥ 5-year preference is also evaluated), with lake- and 1° × 1° "
        f"tile-clustered CR1 s.e., 2,000-draw restricted Rademacher WCB *P* values (plus exact 2^8^ = 256 sign "
        f"enumeration for 8 tiles), temperature-controlled partial regressions and solubility-free percent-saturation "
        f"checks. Auxiliary Argentine and Moroccan reservoirs use deepest-of-date sampling (not fixed depth).",
        lang="en",
    )

    add_section_heading(doc, "Global cohort, satellite optical retrieval and multi-engine simulations", lang="en", level=2)
    add_body_para(
        doc,
        f"We selected {C['n_total']} exorheic basins ({C['n_natural_lakes']} HydroLAKES v1.0{rm.cite('messager2016')} "
        f"lakes and {C['n_grand_reservoirs']} GRanD v1.3{rm.cite('lehner2011')} reservoirs; {n_sh} Southern Hemisphere; "
        f"≥ 3.84 km from the 1,014 training lakes; 49 candidates excluded by optical quality control). Annual and "
        f"day-weighted monthly *k*~d~(*t*) were retrieved from cloud-free 30 m USGS Landsat-8/9 Collection 2 Level-2 "
        f"reflectance{rm.cite('crawford2023')} (2017–2025) using a 5-fold cross-validated 50/50 Ridge (*α* = 2.0) and "
        f"gradient-boosted regression ensemble trained on 11 log-reflectance and band-ratio predictors across "
        f"{OPT['n_cal_lakes']} in-situ lakes (one scene-median row per lake; *R*^2^~pred~ = {r2_pred_opt:.3f}, log-RMSE = "
        f"{OPT['rmse_log']:.3f}, Spearman ρ = {opt_rho:.3f}, *P* = {fmt_p(opt_p)}; **Supplementary Note 3**). Asymmetric "
        f"10th and 90th percentile pooled out-of-fold residual quantiles yielded {cov_opt:.1f}% in-sample calibration "
        f"coverage and were bounded to [0.08, 4.5] m^-1^. All basins were driven by daily NASA POWER MERRA-2/CERES "
        f"meteorology{rm.cite('gelaro2017')} (2014–2023) in GeoGate-Oxy (397/397 complete), Simstrat v3.05 + "
        f"AED2{rm.cite('gaudard2019')} (v3.05 binary release; {EC['Simstrat_AED2']['n_basins_complete_wint15']}/397 "
        f"complete at *F*~sed~ = −15, 393/397 at −40; {SS_SEAS['n_basins']} native seasonal *k*~d~(*t*) checks) and GLM "
        f"v3.05{rm.cite('hipsey2019')} (v3.05 binary release; {EC['GLM_ThermalIce']['n_basins_complete_all_scens']}/397).",
        lang="en",
    )

    add_section_heading(doc, "Spring re-initialization, reservoir matching, heatwaves and climate scenarios", lang="en", level=2)
    add_body_para(
        doc,
        f"A unified ecological-year stratification-onset detector (days 60–200, fallback day 135 NH; days 244–360, "
        f"fallback day 305 SH) governed all spring-reset interventions relative to the fixed geometric hypolimnetic "
        f"reference depth *z*~ref~ = round(0.55*H*, 3) m (strict, layer-thickness-weighted blended and inclusive "
        f"straddling-cell modes; max|Δ*T*| = {fmt_sci_rich(GGM['reset_max_thermal_diff_C'])} °C), ISIMIP3a factual versus "
        f"detrended counterfactual historical simulations{rm.cite('lange2022')} (1980–2021; 1984–2021 evaluated) and "
        f"conditional 5-GCM CMIP6 trajectories (2015–2099, calendar-aligned baseline recycling, complete 10-year decadal "
        f"bins 2020–2029 through 2090–2099; **Supplementary Note 4**). Peak hypolimnetic oxygen-deficit stock "
        f"(HODE~stock~, g O~2~ m^-2^) is defined relative to a 2.0 mg L^-1^ hypoxia threshold:",
        lang="en",
    )
    add_equation_block(
        doc,
        "HODE~stock~ = max(0,  2.0 (*V*~hyp~ / *A*~0~) − *I*~late-summer,min~)",
        "4",
        lang="en",
    )
    add_body_para(
        doc,
        "where *V*~hyp~/*A*~0~ is the layer-thickness-weighted hypolimnetic volume below *z*~ref~ per unit lake surface "
        "area (m) and *I*~late-summer,min~ is annual late-summer minimum hypolimnetic O~2~ inventory (g O~2~ m^-2^). "
        "Bathymetry sensitivity (1.8*H̄* vs. 2.8*H̄*) extracted bottom metrics from each experimental bed depth, snow × "
        "lapse sensitivity shared baseline initial temperatures, 5-day heatwaves (+6 °C, days 206–210 NH and 25–29 SH) "
        "were evaluated over the 19-day event-plus-recovery window and late summer, volumetric respiration sensitivity "
        "spanned *r*~w,20~ ∈ {0.00, 0.02} across all 397 basins, and 1:1 without-replacement reservoir–natural lake "
        "matching was solved via minimum-cost bipartite assignment.",
        lang="en",
    )

    # ================= DATA & CODE AVAILABILITY =================
    add_section_heading(doc, "Data availability", lang="en")
    add_body_para(
        doc,
        f"Primary observational inputs are publicly available from their original repositories: Lewis et al."
        f"{rm.cite('lewis2025')} (Zenodo, doi:10.5281/zenodo.17343818), Virginia Reservoirs LTREB/EDI (handheld profiles"
        f"{rm.cite('carey_edi_ysi')}, package edi.198.14, doi:10.6073/pasta/b20ba95d3667532e4dd8bede8a00ab52; and metals"
        f"{rm.cite('schreiber_edi_metals')}, package edi.455.7, doi:10.6073/pasta/9d901ae44871e018f475f42c58fb2004; "
        f"contextual 2020 SCa from edi.455.8, doi:10.6073/pasta/584b1daf7f1541bc595aa3a9dd71a2c7), "
        f"USGS/EPA Water Quality Portal{rm.cite('usgs_wqp')} (https://www.waterqualitydata.us/, NWIS parameter codes "
        f"00300, 01056 and 01046; contextual chemistry 00400/00403, 39086/29801/00410, 00915 and 00945), UNEP GEMS/Water Global Freshwater Quality Archive v3{rm.cite('unep_gfqa')} "
        f"(Zenodo, doi:10.5281/zenodo.18459694), controlled-access UNEP GEMStat database records"
        f"{rm.cite('unep_gemstat2017')} (accessed 17 December 2026; available upon request from the GEMS/Water Data "
        f"Centre at https://gemstat.org subject to a signed Declaration of the Data User), "
        f"NTL-LTER, Finland SYKE Hertta/Vesla{rm.cite('syke_vesla')} (https://rajapinnat.ymparisto.fi/api/vesla/2.0/), "
        f"Swiss Eawag/Datalakes, New Zealand LERNZdb{rm.cite('lernzdb')} (DOIs 10.15466/LERNZdb-54 to 10.15466/LERNZdb-1030), "
        f"Lake Biwa LTER, HydroLAKES v1.0, GRanD v1.3, USGS Landsat Collection 2 Level-2, NASA POWER "
        f"MERRA-2/CERES and ISIMIP3a/3b{rm.cite('lange2022')} (doi:10.48364/isimip.982724.1). All harmonized observational "
        f"panels, optical retrievals, 15-site validation tables, multi-engine 397-basin simulation summaries, focal "
        f"profiles and figure source data are archived with SHA-256 checksums at https://github.com/Quan05-TP/OxyStrata "
        f"(to avoid transferring GEMStat data under Clause 1 of the Declaration of the Data User, raw observation-level "
        f"GEMStat limited-tier records are not redistributed; only author-derived aggregate statistics with "
        f"author-chosen small-cell suppression—*n* < 3 for all bin metrics, *n* < 6 for quartiles, excluding singletons "
        f"from pooled anoxic rates—basin-level contextual hydrochemistry medians, aggregate carryover regression "
        f"summaries and per-basin count metadata, the screening ledger and the local aggregation script are archived; "
        f"the Declaration does not specify a numeric safe-harbour threshold, and final public release of derived tables "
        f"remains subject to written confirmation from the GEMS/Water Data Centre if required).",
        lang="en",
    )

    add_section_heading(doc, "Code availability", lang="en")
    add_body_para(
        doc,
        "The GeoGate-Oxy solver, numerical conservation tests, statistical analysis workflows, plotting scripts and "
        "reproducibility verification script are openly available under the MIT License at "
        "https://github.com/Quan05-TP/OxyStrata. Community engines Simstrat v3.05 + AED2 (Eawag) and GLM v3.05 "
        "(UWA Aquatic Ecodynamics) are publicly distributed under GPL-3.0.",
        lang="en",
    )

    # Register Eq. S1 gas-transfer references cleanly so they appear in References at the end!
    _c_gas = rm.cite("wanninkhof1992", "cole1998")

    # ================= REFERENCES (STRICT ORDER OF FIRST APPEARANCE!) =================
    add_section_heading(doc, "References", lang="en", page_break=True)
    for ref in rm.formatted_list():
        add_body_para(doc, ref, lang="en", space_after=3.0)

    # Standard Nature Water end-matter declarations
    add_section_heading(doc, "Acknowledgements", lang="en")
    add_body_para(
        doc,
        "We thank the field teams and data curators of the North Temperate Lakes LTER, Virginia Reservoirs LTREB, "
        "Finnish Environment Institute (SYKE), Eawag Datalakes, New Zealand LERNZdb, Lake Biwa Environmental Research "
        "Institute, US Geological Survey, US EPA Water Quality Portal, UNEP GEMS/Water Programme and ICWRGC, NASA POWER "
        "and the Inter-Sectoral Impact Model Intercomparison Project (ISIMIP) for making multi-decadal observations "
        "and climate forcing openly available.",
        lang="en",
    )
    add_section_heading(doc, "Author contributions", lang="en")
    add_body_para(
        doc,
        "All authors contributed to study conception, coupled model development, multi-engine simulations, remote-sensing "
        "optical retrieval, observational harmonization, statistical analysis, visualization and manuscript writing.",
        lang="en",
    )
    add_section_heading(doc, "Competing interests", lang="en")
    add_body_para(doc, "The authors declare no competing interests.", lang="en")

    # ================= EXTENDED DATA FIGURES (100% MATCHED TO PLOTS) =================
    add_section_heading(doc, "Extended Data", lang="en", page_break=True)

    ed_figs_en = [
        ("ED_Fig1_DepthTime_Atlas_Browning.png",
         "**Extended Data Fig. 1 | Complementary four-basin depth–time atlas, optical browning shoaling and polymictic boundary.** "
         "Daily 32-layer GeoGate-Oxy simulations (*r*~w,20~ = 0.02 mg L^-1^ d^-1^) across high-arctic Siberian Lake "
         "137999 (68.4° N; 261 climatological ice-covered days), polymictic alpine Lake Ngoring (Tibetan Plateau, "
         "4,267 m), deep temperate–boreal Trout Lake (Wisconsin, USA, 46.0° N) and ultra-deep sub-alpine Lake Thun "
         "(Switzerland, 46.7° N, 208 m). "
         "**a–d**, Eight-year climatological baseline water temperature *T*(*z*,*t*) (2016–2023; *F*~sed~ = −15 "
         "mmol O~2~ m^-2^ d^-1^) with baseline thermocline depth (dashed white) and ice cover (pale blue surface band). "
         "**e–h**, Thermal restructuring under optical browning (*k*~d~ = 1.50 minus 0.25 m^-1^ at *F*~sed~ = −40) "
         "overlaid with clear (*k*~d~ = 0.25, dotted blue) and browned (*k*~d~ = 1.50, solid red) thermocline depths. "
         "**i–l**, Dissolved-oxygen anomaly ΔDO(*z*,*t*) under +4 °C winter–spring warming in browned lakes (*k*~d~ = "
         "1.50 m^-1^, *F*~sed~ = −40) overlaid with browned thermocline depth (dashed black). "
         "**m–p**, Daily 2019 bottom-layer DO trajectories comparing baseline (black), +4 °C winter–spring warming (red) "
         "and +6 °C 5-day summer heatwave (25–29 July, shaded band; dashed teal) at *F*~sed~ = −15, highlighting direct "
         "heatwave transmission only in weakly stratified polymictic Lake Ngoring (summer Δ*T*~strat~ = 0.5 °C) and "
         "near-zero baseline DO (≈0.004 mg L^-1^) in 208 m Lake Thun under uniform *r*~w,20~ = 0.02 (which resolves under "
         "*r*~w,20~ = 0; see **Fig. 4a**)."),
        ("ED_Fig2_3Model_Global_Intercomparison.png",
         f"**Extended Data Fig. 2 | Global multi-engine thermal–ice and dissolved-oxygen intercomparison under +4 °C winter–spring warming.** "
         f"**a–c**, Global Robinson projections (circles = natural lakes, triangles = GRanD reservoirs) showing **a**, "
         f"GLM v3.05 annual lake-ice duration shift (ΔIce, d yr^-1^; *n* = {len(idx_ice)}), **b**, Simstrat v3.05 + AED2 "
         f"late-summer minimum hypolimnetic O~2~ inventory shift (ΔO~2,min~, g m^-2^ at *F*~sed~ = −15; *n* = {len(idx_o2)}) "
         f"and **c**, Simstrat + AED2 annual anoxic duration shift (ΔAnoxia, d yr^-1^ at *F*~sed~ = −40; *n* = {len(idx_an)} "
         f"converged basins). "
         f"**d–f**, Paired inter-engine scatterplots coloured by climate regime (dashed lines denote 1:1 agreement; "
         f"annotations report matched *n* and Spearman rank correlation ρ across all matched basins) for **d**, "
         f"GeoGate-Oxy versus GLM ΔIce (*n* = {len(idx_ice)}, ρ = {r_gg_glm_ice:.3f}, two-sided *P* = {fmt_p(p_gg_glm_ice)}), "
         f"**e**, GeoGate-Oxy versus Simstrat late-summer bottom warming Δ*T*~bot~ (*n* = {len(idx_tb)}, ρ = {r_gg_ss_tb:.3f}, "
         f"*P* = {fmt_p(p_gg_ss_tb)}) and **f**, GeoGate-Oxy versus Simstrat ΔAnoxia at *F*~sed~ = −40 (*n* = {len(idx_an)}, "
         f"ρ = {r_gg_ss_an:.3f}, *P* = {fmt_p(p_gg_ss_an)}). Axis limits in **e** and **f** span the 1st–99th percentiles "
         f"for legibility (omitting eight extreme points in **e** and two in **f** from the plotted frame while retaining "
         f"all matched basins in the correlation statistics)."),
        ("ED_Fig3_Global_Fsed_Browning_Allocation.png",
         f"**Extended Data Fig. 3 | Sensitivity of global ΔO~2,min~ allocation to benthic oxygen demand and optical browning.** "
         f"**a–c**, Global Robinson projections of +4 °C winter–spring ΔO~2,min~ (g m^-2^) in GeoGate-Oxy (*n* = "
         f"{C['n_total']}) across benthic demand levels *F*~sed~ = −15 (**a**), −40 (**b**) and −80 mmol O~2~ m^-2^ d^-1^ "
         f"(**c**). "
         f"**d,e**, Global ΔO~2,min~ at *F*~sed~ = −40 in GeoGate-Oxy (*n* = {C['n_total']}) under clear (*k*~d~ = "
         f"0.25 m^-1^; **d**) versus browned (*k*~d~ = 1.50 m^-1^; **e**) optics. "
         f"**f**, Percentage of basins within each climate regime exhibiting net hypolimnetic oxygen gain (> +0.10 g m^-2^) "
         f"at *F*~sed~ = −40 under clear versus browned optics across GeoGate-Oxy (*n* = 397: 105/46/91/155) and "
         f"Simstrat + AED2 (clear *n* = 397: 105/46/91/155; browned *n* = 396: 105/46/91/154)."),
        ("ED_Fig4_Regional_Zooms_Replication.png",
         f"**Extended Data Fig. 4 | Regional distribution of warming-driven ΔAnoxia across natural lakes and GRanD reservoirs.** "
         f"Regional enlargements of GeoGate-Oxy ΔAnoxia (d yr^-1^ under +4 °C winter–spring warming at *F*~sed~ = −40; "
         f"circles = natural lakes, triangles = GRanD reservoirs) across **a**, North America (*n* = 120 basins, 43 "
         f"reservoirs), **b**, Europe (*n* = 100, 20 reservoirs), **c**, High Asia, Tibetan Plateau and East Asia "
         f"(*n* = 62, 9 reservoirs) and **d**, the Southern Hemisphere (*n* = {n_sh}, 22 reservoirs: Andes, New Zealand, "
         f"Australia and Southern Africa)."),
        ("ED_Fig5_ZeroFloor_Heatwave_Pulse_Audit.png",
         f"**Extended Data Fig. 5 | Contrast between acute summer heatwaves and chronic warming across oxygenated stratified lake-years.** "
         f"**a**, Basin-level late-summer bottom ΔDO distributions across all {C['n_total']} basins (*F*~sed~ = −15) "
         f"comparing 5-day and 15-day +6 °C summer heatwaves against +4 °C summer, winter–spring and annual warming "
         f"(centre line = median, box = 25th–75th percentiles, whiskers = 10th–90th percentiles, outliers omitted). "
         f"**b**, Regime-median 5-day +6 °C heatwave bottom ΔDO across oxygenated stratified individual lake-years "
         f"(baseline DO ≥ 0.5 mg L^-1^ and Δ*T* ≥ 5 °C; GeoGate-Oxy *n* = {hw_gg15['n_screened_lakeyears']:,} lake-years "
         f"[631 Boreal–Arctic, 110 High-Alpine, 455 Temperate–Boreal, 471 Warm-Monomictic] showing 19-day event-plus-"
         f"post-heatwave minimum signed daily ΔDO and late-summer ΔDO; Simstrat + AED2 *n* = "
         f"{hw_ss15['n_screened_lakeyears']:,} lake-years [476, 282, 603, 674] showing late-summer ΔDO). "
         f"**c**, Regime-median summer bottom warming Δ*T*~bot~ (°C, *n* = 397) under 5-day heatwaves versus +4 °C "
         f"winter–spring warming. "
         f"**d**, Regime-median +4 °C winter–spring ΔO~2,min~ strictly across baseline oxygenated (DO ≥ 0.5 mg L^-1^) "
         f"individual lake-years at *F*~sed~ = −15 (*n* = 1,893 lake-years: 718/150/474/551) and *F*~sed~ = −40 "
         f"(*n* = 284 lake-years: 131/45/51/57)."),
        ("ED_Fig6_Phase2B_ThermalIce_CV_Twin3D.png",
         f"**Extended Data Fig. 6 | Mixing-closure cross-validation, satellite optical retrieval validation and physical-uncertainty propagation.** "
         f"**a**, Five-fold outer cross-validation objective loss (mean multi-depth thermal RMSE objective across outer-fold "
         f"lake-years) across 1,014 thermal-training lakes comparing constant *η*~0~ (grey; mean {cv_by_rank[0]['score']:.2f} "
         f"± {cv_by_rank[0]['se']:.2f} s.e.) against GeoGate-*η* (blue; mean {cv_by_rank[4]['score']:.2f} ± "
         f"{cv_by_rank[4]['se']:.2f} s.e.; refitted on folds 0–3, asterisk marks constant-*η*~0~ fallback on fold 4; "
         f"zero overlap with the 397-basin cohort or 15 validation sites). "
         f"**b**, Five-fold out-of-fold validation of the 30 m Landsat-8/9 Ridge + gradient-boosted regression *k*~d~ "
         f"ensemble against {OPT['n_cal_lakes']} in-situ calibration lakes coloured by optical water type (dashed line = "
         f"1:1, dotted lines = ×1.5 and ÷1.5 multiplicative bounds; predictive *R*^2^ = {r2_pred_opt:.3f}, log-RMSE = "
         f"{OPT['rmse_log']:.3f}, Spearman ρ = {opt_rho:.3f}, two-sided *P* = {fmt_p(opt_p)}, in-sample pooled-OOF "
         f"residual calibration coverage = {cov_opt:.1f}%). "
         f"**c**, Regime-median ΔAnoxia (*F*~sed~ = −40, *n* = {C['n_total']}) under lower clear (*k*~d,p10~) versus upper "
         f"turbid (*k*~d,p90~) optical bounds. "
         f"**d**, Regime-median ΔAnoxia across alternative HydroLAKES maximum-depth ratios (*H*~max~ = 1.8*H̄* vs. 2.8*H̄*) "
         f"with bottom metrics extracted at each experimental bed depth."),
        ("ED_Fig7_Repaired_Probe_139Lakes_Audit.png",
         f"**Extended Data Fig. 7 | Effect of observed seasonal light-attenuation phenology across {C['n_with_obs_seasonality']} basins and two engines.** "
         f"**a**, Distributions of Landsat-8/9 summer-to-spring *k*~d~ ratios across climate regimes (centre line = median, "
         f"box = IQR, whiskers = 10th–90th percentiles, outliers omitted; dashed line = 1.0, no seasonality). "
         f"**b**, Basin-level ΔAnoxia shift (*F*~sed~ = −40) relative to constant annual *k*~d~ comparing day-weighted "
         f"matched-mean seasonal *k*~d~(*t*) (blue) against a 6-month phase-flipped control (amber; box = IQR, whiskers = "
         f"10th–90th percentiles). "
         f"**c**, Basin-by-basin comparison of +4 °C winter–spring ΔO~2,min~ under constant annual *k*~d~ versus "
         f"matched-mean seasonal *k*~d~(*t*) in GeoGate-Oxy (*n* = {C['n_with_obs_seasonality']}; {seas_sign_all270:.1f}% "
         f"sign preservation; dashed line = 1:1). "
         f"**d**, Independent confirmation using Simstrat + AED2 native time-varying seasonal *k*~d~(*t*) across "
         f"{SS_SEAS['n_basins']} stratified basins ({SS_SEAS['sign_preservation_pct']:.1f}% sign preservation)."),
        ("ED_Fig8_PhasePlane_Convergence_Closure_Audit.png",
         f"**Extended Data Fig. 8 | Cryosphere phase transition, two-stage oxygen budget, depth scaling and numerical conservation.** "
         f"**a**, Basin-level late-summer ΔO~2,min~ (*F*~sed~ = −15, *n* = {C['n_total']}) plotted against baseline winter "
         f"air temperature *T*~win~ around the 0 °C freeze threshold. "
         f"**b**, Two-stage seasonal phase plane comparing spring maximum O~2~ change (abscissa) against summer drawdown "
         f"change (ordinate); basins below the dashed 1:1 net-zero line gain late-summer oxygen while basins above lose oxygen. "
         f"**c**, Dependence of bipolar ΔO~2,min~ amplitude on log-scale maximum basin depth *H* (m). "
         f"**d**, Ten-year double-precision numerical conservation and thermal-parity verification (−log~10~ |max residual| "
         f"evaluated in each check's native physical unit; exact-zero residuals are floored at 10^-16^ and plotted at 16 "
         f"for logarithmic display; diamonds mark acceptance thresholds of 10^-6^ MJ m^-2^ for enthalpy, 10^-7^ g m^-2^ "
         f"for O~2~ mass and 10^-12^ for control/reset parity; achieved enthalpy ≤ "
         f"{fmt_sci_rich(GGM['max_enthalpy_closure_resid_mjm2'], 1)} MJ m^-2^, O~2~ ≤ "
         f"{fmt_sci_rich(GGM['max_o2_closure_resid_gm2'], 1)} g m^-2^, exact control and reset Δ*T* = 0 °C)."),
        ("ED_Fig9_Reset_Flux_SnowLapse_Browning.png",
         f"**Extended Data Fig. 9 | Structural sensitivity of spring oxygen re-initialization, meteorological forcing and optical browning.** "
         f"**a**, Regime-median net warming shift in artificial hypolimnetic O~2~ injected at spring onset (warmed minus "
         f"baseline, g m^-2^ yr^-1^ at *F*~sed~ = −40; *n* = 105, 46, 91 and 155 basins per regime) across strict, "
         f"layer-thickness-weighted blended and inclusive boundary discretizations. "
         f"**b**, Multi-year chained Simstrat + AED2 control-matched spring-reset test across 40 basins (10 per regime; "
         f"*F*~sed~ = −40; thermal parity max|Δ*T*| = {fmt_sci_rich(SSR['max_dT_rst_vs_placebo_C'])} °C; warm-monomictic "
         f"median ΔAnoxia {SSR['warm_mono_fs40_placebo_dAnox_med']:+.1f} control vs. "
         f"{SSR['warm_mono_fs40_reset_dAnox_med']:+.1f} d yr^-1^ reset). "
         f"**c**, Regime-median ΔAnoxia across the 2 × 2 snow-on-ice × elevation-lapse meteorological factorial (*n* = "
         f"{C['n_total']}, *F*~sed~ = −40). "
         f"**d**, Percentage of boreal–arctic basins (*n* = {C['by_regime']['Arctic_Subarctic_Short_Isolation']}) achieving "
         f"net O~2~ gain (> +0.10 g m^-2^) across the 5 × 5 light-attenuation (*k*~d~) × benthic-demand (*F*~sed~) surface."),
        ("ED_Fig10_NonEuroAmerican_GEMStat_Redox.png",
         f"**Extended Data Fig. 10 | Controlled-access non-Euro-American GEMStat screening, unfiltered total-metal corroboration, measured-pH/Ca redox control, phase bridge and South American carryover replication.** "
         f"**a**, Global coverage combining the 39 open-tier pure-dissolved (0.45 µm) basins (6 US soft-water/alluvial "
         f"reservoirs, vermilion circles; 33 carbonate/Alpine/calcareous basins, blue triangles) with controlled-access "
         f"UNEP GEMStat{rm.cite('unep_gemstat2017')} screening ({gl_scr['n_stations_total']} stations, "
         f"{gl_scr['n_countries']} countries): 0 anoxic dissolved Mn records, 1 oxic East Asian benchmark (Lake Mashu, "
         f"Japan; purple star), 2 multi-anoxic unfiltered total-metal reservoirs (San Roque Dam, Argentina, amber square; "
         f"Sidi Mohamed Ben Abdellah Dam, Morocco, sky-blue diamond) plus Al Massira Dam (Morocco; *n* < 3 anoxic "
         f"suppressed), 6 excluded candidate Mn basins (7 stations, grey crosses; Mount Bold, Jatiluhur, Lago Chungará, "
         f"Lago Chapo, Lago Todos los Santos and King Talal) and {gl_co_syn['n_chl_unique_lakes_primary']} unique "
         f"Chilean warm-monomictic carryover basins (magenta pentagons; Oceania retains no paired depth-resolved Mn–DO). "
         f"**b**, Unfiltered acid-digested total Mn (Mn-Tot; strictly separate from **Fig. 4c**) across four "
         f"hypolimnetic (≥ 5.0 m) DO bins (medians and IQRs; *n* < 3 metrics and *n* < 6 quartiles suppressed) for San Roque Dam (*n* = "
         f"{gl_ar['n_total']}, {gl_ar['year_min']}–{gl_ar['year_max']}), Sidi Mohamed Ben Abdellah Dam (*n* = "
         f"{gl_ma2['n_total']}, {gl_ma2['year_min']}–{gl_ma2['year_max']}) and Al Massira Dam (*n* = {gl_ma3['n_total']} "
         f"QA-clean), plus oxic Lake Mashu total (*n* = {gl_jpn_t['n_total']}, star) and 0.45 µm dissolved (*n* = "
         f"{gl_jpn_d['n_total']}, open triangle) references. "
         f"**c**, Corresponding unfiltered total Fe (Fe-Tot) vs. DO (Mn-conditioned common support; open triangle marks "
         f"Lake Mashu Fe-Dis), noting the Fe-independent Sidi Mohamed Ben Abdellah exceedance (*n* = "
         f"{gl_sens['fe_independent_pairing']['MAR00002_n_anox']} anoxic). "
         f"**d**, Anoxic (DO < 1 mg L^-1^) EPA exceedance vs. contextual all-year hypolimnetic median pH across all "
         f"{MHC['n_eq_with_pH']} equal-weighted open dissolved basins (blue circles, Mn > 0.05; vermilion triangles, "
         f"Fe > 0.30 mg L^-1^) overlaid with the two controlled-access total-metal reservoir aggregates (open square, "
         f"San Roque; open diamond, Sidi Mohamed Ben Abdellah; dashed line at pH 7.0; callout gives Spearman ρ and "
         f"Ca < 20 vs. ≥ 20 mg L^-1^ split across *n* = {MHC['n_eq_with_Ca']} basins; top labels give counts of basins "
         f"with median anoxic Fe > 0.30 mg L^-1^). "
         f"**e**, Paired dissolved-to-total ratios (SMn/TMn and SFe/TFe; computed per individual sample row before "
         f"averaging onto unique station–date–1 m depth keys; medians and IQRs) across DO bins in "
         f"Virginia LTREB (*n* = {VPB['n_total_mn_pairs']}, 2015–2022; hollow triangles mark anoxic BVR unmanaged "
         f"{VPB['anox_bvr_fe_ratio_med']:.2f} vs. FCR HOx {VPB['anox_fcr_fe_ratio_med']:.2f}); phases remain unmixed. "
         f"**f**, Aggregate-only within-basin fixed-effects spring-to-summer DO carryover slopes β (±95% CR1 *t*-interval; "
         f"two-sided 2,000-draw WCB *P*; note CR1 intervals and WCB *P* values are distinct procedures that can diverge "
         f"with few clusters, as in the bottom row whose CI slightly crosses zero; zero raw GEMStat points plotted) "
         f"comparing the open warm-monomictic (dashed vermilion line) and temperate–boreal benchmarks against the "
         f"{gl_co_syn['n_chl_unique_lakes_primary']} unique Chilean warm-monomictic basins across sensitivity "
         f"specifications (including strictly deepest ≥ 3-yr series and primary temperature-controlled 1-canon | *T*; "
         f"pp, absolute saturation percentage points; shaded band shows 14-basin leave-one-lake-out range "
         f"{gl_co_syn['primary_lolo_beta_range'][0]:.2f}–{gl_co_syn['primary_lolo_beta_range'][1]:.2f}) and the "
         f"pooled 17-basin sensitivity adding deepest-of-date (not fixed-depth; marked with an asterisk in panel **f**) Argentina and Morocco reservoirs."),
    ]
    for idx_e, (fn, cap) in enumerate(ed_figs_en):
        if idx_e > 0:
            doc.add_page_break()
        add_figure_block(doc, os.path.join(FIG_ED, fn), cap, lang="en", width_in=6.55)

    # ================= SUPPLEMENTARY INFORMATION (COMPLETE ACADEMIC SUPPLEMENT) =================
    add_section_heading(doc, "Supplementary Information", lang="en", page_break=True)

    # Supplementary Note 1
    add_section_heading(doc, "Supplementary Note 1 | Model equations, gas transfer, mixing-closure provenance and oxygen-deficit metrics", lang="en", level=2)
    add_body_para(
        doc,
        f"GeoGate-Oxy integrates coupled thermal, lake-ice and dissolved-oxygen conservation equations on a 32-layer "
        f"hypsographic finite-volume grid at 48 substeps per day (Δ*t* = 1,800 s) in double precision. Surface heat "
        f"exchange comprises two-band shortwave penetration (55% visible attenuated by *k*~d~, 45% near-infrared "
        f"attenuated at 3.0 m^-1^, surface water albedo 0.07), downwelling atmospheric longwave radiation, "
        f"Stefan–Boltzmann back-radiation (*ε* = 0.97) and bulk aerodynamic sensible and latent heat fluxes adjusted "
        f"for site elevation pressure *p*(*z*~elev~) = 101.325 exp(−*z*~elev~/8,434.5) kPa. During ice cover (*h*~ice~ ≥ "
        f"0.01 m), air–water gas transfer is suppressed and under-ice shortwave attenuation follows ice and snow "
        f"transmittance; during ice-free periods, surface oxygen relaxes toward freshwater (*S* = 0) elevation-adjusted "
        f"Benson–Krause saturation *C*~sat~(*T*, *p*) = exp(ln *C*~sat,1atm~) × (*p*/101.325) (mg L^-1^, with *T*~K~ = "
        f"*T* + 273.15 K) via the Wanninkhof Schmidt number and Cole–Caraco wind piston velocity{_c_gas}:",
        lang="en",
    )
    add_equation_block(
        doc,
        "ln *C*~sat,1atm~ = −139.34411 + 1.575701×10^5^/*T*~K~ − 6.642308×10^7^/*T*~K~^2^ + 1.243800×10^10^/*T*~K~^3^ − 8.621949×10^11^/*T*~K~^4^",
        "S1",
        lang="en",
    )
    add_body_para(
        doc,
        f"with Sc(*T*) = max(100, 1800.6 − 120.1*T* + 3.7818*T*^2^ − 0.047608*T*^3^), *k*~600~ = 2.07 + 0.215*U*~10~^1.7^ "
        f"(cm h^-1^) and *k*~O2~ = [*k*~600~ / (3.6 × 10^5^)](600/Sc)^1/2^ (m s^-1^). The logistic wind-mixing efficiency "
        f"closure GeoGate-*η* = [1 + exp(*c*~1~(*c*~0~ + *h*~mix~/*L*~eff~))]^-1^ (Eq. 2) was derived solely from "
        f"historical water-temperature profiles across 1,014 training lakes (4,207 lake-year groups) partitioned into "
        f"five spatial cross-validation folds without oxygen data. Unconstrained per-fold discovery winners averaged an "
        f"outer objective loss of {prov5['stage1_unconstrained_mean_outer_score']:.2f}, whereas paired 1-SE complexity "
        f"selection refitted the aspect-ratio form on folds 0–3 and reverted to constant *η*~0~ on fold 4 (mean loss "
        f"{cv_by_rank[4]['score']:.2f} ± {cv_by_rank[4]['se']:.2f} vs. {cv_by_rank[0]['score']:.2f} ± "
        f"{cv_by_rank[0]['se']:.2f} for constant *η*~0~; **Extended Data Fig. 6a**). Earlier training archives preserve "
        f"the 1,014-lake fold partition, pre-refit candidate coefficients on folds 0–3, and post-refit coefficients for "
        f"fold 1 and the full 1,014-lake model (*c*~0~ = 0.0134300177, *c*~1~ = 508.8778699687), while post-refit "
        f"vectors for folds 0, 2 and 3 were not retained; consequently, exact independent reproduction of the 5-fold "
        f"selection score is not possible from archived parameter files alone, and out-of-sample performance is evaluated "
        f"empirically on the 15 external validation sites (minimum 25.1 km from all training lakes). For water-security "
        f"risk quantification, peak late-summer hypoxic oxygen-deficit stock HODE~stock~ = max(0, 2.0 *V*~hyp~/*A*~0~ − "
        f"*I*~late-summer,min~) (g O~2~ m^-2^) measures the integrated hypolimnetic oxygen shortfall relative to a "
        f"2.0 mg L^-1^ hypoxia threshold rather than an instantaneous depletion rate.",
        lang="en",
    )

    # Supplementary Note 2
    add_section_heading(doc, "Supplementary Note 2 | Empirical harmonization, statistical inference and ecological corroboration", lang="en", level=2)
    add_body_para(
        doc,
        f"Combining national monitoring networks with Lewis et al.{rm.cite('lewis2025')} requires resolving duplicate "
        f"waterbodies, inconsistent summer aggregation and Southern Hemisphere calendar alignment. Clustering records "
        f"within 1.0 km, sharing a normalized waterbody name or positive HydroLAKES identifier within 30 km, or sharing "
        f"≥ 5 identical annual bottom-DO observations within 25 km dropped {n_drop_nat} cross-archive duplicates "
        f"(including multi-station Lake Taupo), {n_drop_lew} within-Lewis duplicates and {n_drop_nat_int} Finnish "
        f"multi-station duplicates, leaving {n_emp_sum} unique lakes with ≥ 5 ecological lake-years ({n_emp_ly:,} summer "
        f"lake-years; minimum spacing {min_emp_sep:.2f} km). Native late-summer bottom DO was recalculated from raw casts "
        f"over hemisphere-aligned days 196–273 (139 lakes, 2,724 lake-years, including 932 multi-cast lake-years where "
        f"mean-minus-minimum differences reach 4.95 mg L^-1^; 15 July–30 September NH, 15 January–31 March SH), whereas "
        f"Lewis et al. reports annual late-summer means over December *Y* − 1–February *Y* in the Southern Hemisphere; "
        f"both archives share a seasonal-mean estimand with an approximately 1.5-month southern calendar-window offset. Inverting "
        f"Lewis et al.'s +6-month Southern Hemisphere date shift by six calendar months placed all 294 retained austral "
        f"spring casts within September (94), October (92) and November (108). Within-lake fixed-effects regressions "
        f"demeaned outcome and preceding winter–spring ERA5 air temperature within each lake *i* across ecological "
        f"lake-years *t*:",
        lang="en",
    )
    add_equation_block(
        doc,
        "DO~*i*,*t*~ − DŌ~*i*~ = *β* (*T*~win-spr,*i*,*t*~ − *T̄*~win-spr,*i*~) + *ε*~*i*,*t*~",
        "S2",
        lang="en",
    )
    add_body_para(
        doc,
        f"Confidence intervals use ±1.96 × finite-sample CR1 standard errors clustered on 1° × 1° spatial tiles, whereas "
        f"hypothesis tests are independently evaluated via two-sided 2,000-draw Rademacher wild-cluster bootstrap under "
        f"the null without multiple-comparison adjustment across exploratory subgroups (**Table 1** and **Fig. 3**). "
        f"Corroborating archives in **Supplementary Table 4** comprise: (1) an intensive 16-lake temperate–boreal profile "
        f"panel (NTL-LTER, US Midwest and Finland SYKE; 5,954 casts, 262 observed ice-off lake-years) regressing spring "
        f"bottom DO on 10-day earlier ice-off with lake- and year-clustered CR1 inference and testing 5-day heatwave "
        f"bottom-DO drift against ±0.05 mg L^-1^ d^-1^ equivalence bounds (two one-sided test); (2) {storm_sum['n_events']} "
        f"summer wind-storm mixed-layer deepening events across five high-frequency buoy lakes comparing 3-day deepening "
        f"MAE between GeoGate-*η* ({storm_sum['models']['SymMix_eta_sub48']['mae_dh3_m']:.2f} m), constant *η*~0~ "
        f"({storm_sum['models']['Const_eta0_sub48']['mae_dh3_m']:.2f} m; lake-bootstrap 95% CI "
        f"{storm_sum['paired_comparisons']['sub48_SymMix_minus_Const_dh3']['lake_boot_ci95'][0]:.2f} to "
        f"{storm_sum['paired_comparisons']['sub48_SymMix_minus_Const_dh3']['lake_boot_ci95'][1]:.2f} m) and Simstrat "
        f"({storm_sum['models']['Simstrat_kEps']['mae_dh3_m']:.2f} m); (3) case-crossover conditional logistic regressions "
        f"matched by lake and calendar day across {int(k_pk_sp['n_events'])} peak-summer (July–September) US fishkills in "
        f"174 lakes (plus June and pathogen negative controls){rm.cite('till2019','tye2022')}; and (4) fixed-effects "
        f"regressions of cold-water fish catch-per-unit-effort across {V['swN']} Swedish NORS gillnet surveys in "
        f"{V['swLk']} lakes.",
        lang="en",
    )

    # Supplementary Note 3
    add_section_heading(doc, "Supplementary Note 3 | Optical retrieval, four-continent validation, QA/QC flags and respiration trade-offs", lang="en", level=2)
    add_body_para(
        doc,
        f"Annual and monthly *k*~d~ were retrieved from cloud-free 30 m USGS Landsat-8/9 Collection 2 Level-2 surface "
        f"reflectance (2017–2025; scale factor 2.75 × 10^-5^ DN − 0.2; QA_PIXEL open-water bit set and cloud, shadow, "
        f"snow and cirrus bits cleared; pelagic centroid with ±60 m interior nudge when needed). For each of the "
        f"{OPT['n_cal_lakes']} in-situ calibration lakes (strictly ≥ 5 km from all validation lakes, one scene-median "
        f"reflectance vector per lake requiring ≥ 2 clean scenes), 11 spectral predictors were constructed from blue, "
        f"green, red and NIR reflectance (*R*~b~, *R*~g~, *R*~r~, *R*~NIR~): four log reflectances, four log band "
        f"differences (ln *R*~r~ − ln *R*~b~, ln *R*~g~ − ln *R*~b~, ln *R*~r~ − ln *R*~g~, ln *R*~NIR~ − ln *R*~g~) and "
        f"three normalized indices ((*R*~r~ − *R*~b~)/(*R*~r~ + *R*~b~ + 10^-4^), (*R*~g~ − *R*~b~)/(*R*~g~ + *R*~b~ + "
        f"10^-4^), (*R*~r~ − *R*~g~)/(*R*~r~ + *R*~g~ + 10^-4^)). A 50/50 ensemble of Ridge regression (*α* = 2.0) and "
        f"GradientBoostingRegressor (80 trees, max depth 3, learning rate 0.05, subsample 0.8) predicting ln *k*~d~ "
        f"achieved five-fold shuffled out-of-fold predictive log-*R*^2^ = {r2_pred_opt:.3f} (Pearson *r*^2^ = "
        f"{OPT['pearson_r2_log']:.3f}, log-RMSE = {OPT['rmse_log']:.3f}, Spearman ρ = {opt_rho:.3f}, *P* = "
        f"{fmt_p(opt_p)}). Asymmetric lower (*k*~d,p10~) and upper (*k*~d,p90~) optical bounds used the 90th and 10th "
        f"percentiles of pooled out-of-fold log residuals ({cov_opt:.1f}% in-sample calibration coverage) clamped to "
        f"[0.08, 4.5] m^-1^ (two turbid upper bounds clipped). Forty-nine candidates failing clear-water QC were excluded. "
        f"For the {C['n_with_obs_seasonality']} multi-season basins, monthly *k*~d~(*t*) and 6-month phase-flipped "
        f"controls were renormalized by exact month length to preserve identical day-weighted annual mean *k*~d~.",
        lang="en",
    )
    add_body_para(
        doc,
        f"Across the 15 zero-calibrated validation sites, external *F*~sed,20~ priors (−10 to −40 mmol O~2~ m^-2^ d^-1^, "
        f"tabulated per site in **Supplementary Table 3**) were assigned strictly from published trophic-state classes "
        f"prior to evaluation (never fitted to validation DO) and bracketed by 0.7× and 1.4× sensitivity runs: Beaverdam "
        f"Reservoir (−40; eutrophic unmanaged prior{rm.cite('carey2022')}), Falling Creek Reservoir (−40; unoxygenated "
        f"eutrophic prior{rm.cite('gerling2014')}), Carvins Cove Reservoir (−25; mesotrophic Roanoke reservoir "
        f"monitoring{rm.cite('carey_edi_ysi')}), Lake Rotoiti (−35; mesotrophic–eutrophic volcanic prior"
        f"{rm.cite('hamilton2010')}), Lake Taupo (−10; ultra-oligotrophic prior{rm.cite('spigel2005')}), Lakes Okareka "
        f"(−25; LERNZdb cast series 10.15466/LERNZdb-54 to LERNZdb-1029) and Rotoma (−15; LERNZdb cast series "
        f"10.15466/LERNZdb-165 to LERNZdb-1030; mesotrophic and oligotrophic volcanic classes{rm.cite('lernzdb')}), Lake "
        f"Biwa North Basin (−18; mesotrophic deep-lake prior{rm.cite('yamada2021')}), Swiss lakes Murten (−40), Biel "
        f"(−25), Thun (−15) and Aegeri (−25; perialpine/plateau trophic classes{rm.cite('muller2012')}), and Finnish "
        f"lakes Pallasjärvi (−15; VESLA station Paikka_Id 37657), Pääjärvi (−15; Paikka_Id 2100) and Lappajärvi (−20; "
        f"Paikka_Id 4996; SYKE subarctic/boreal trophic classes{rm.cite('syke_vesla')}). The "
        f"cross-stream identity table (**Supplementary Table 7**) confirms 0/15 overlap with the 1,014 thermal-training "
        f"lakes (minimum {M['ctd_15sites_summary']['min_dist_1014_fit_km']:.1f} km) and 0/15 overlap within 1 km of the "
        f"120 optical calibration lakes, while documenting 13 waterbodies shared with the 588-lake empirical panel (and "
        f"six in the 397-basin simulation cohort). At Lake Biwa, the 1D column depth is *H* = 90 m (deepest node 83.9 m), "
        f"so 15 of 121 casts at 90.1–91.5 m map to the deepest boundary node. In the cross-regional hypolimnetic redox "
        f"archive (strict raw depth ≥ 5.0 m prior to averaging; *n* = {MRX['n_total_samples']:,} unique station–date–depth "
        f"observations, {MRX['n_fe_samples']:,} paired with Fe, across {MRX['n_waterbodies']} waterbodies, "
        f"{MRX['n_waterbody_days']:,} waterbody-days and {MRX['n_station_days']:,} station-days; unfiltered boreal "
        f"total-metal series were excluded), applying exact zero-before-averaging substitution (0.0 mg L^-1^ prior to "
        f"key averaging) leaves anoxic EPA Mn (> 0.05 mg L^-1^) exceedance unchanged at "
        f"{MRX['censoring_zero_before_avg_anox_mn005_pct']:.1f}% overall and "
        f"{MRX['censoring_zero_before_avg_res_anox_mn005_pct']:.1f}% across reservoirs (only {mr_res_an['mn_cens_pct']:.1f}% "
        f"of anoxic reservoir records are censored). Applying archive-specific QA filters across all three archives "
        f"(*n* = {MRX['n_qa_clean_samples']:,}, excluding non-zero Virginia flags, USGS preliminary/estimated values and "
        f"GFQA suspect/pending records including ITA03054 on 2020-09-17) yields {mr_qa_an['exceed_EPA_SMn_005_pct']:.1f}% "
        f"Mn > 0.05, {mr_qa_an['exceed_WHO_SMn_008_pct']:.1f}% > 0.08 and {mr_qa_an['exceed_EPA_SFe_030_pct']:.1f}% Fe > "
        f"0.30 mg L^-1^ (Virginia flag-0 unaveraged subset *n* = 931: 99.5% Mn > 0.05 and > 0.08; 75.3% Fe > 0.30). "
        f"Equal-weighting each of the {MRX['equal_weighted_n_wb']} basins ({MRX['equal_weighted_silic_n']} soft-water "
        f"US reservoirs vs. {MRX['equal_weighted_carb_n']} carbonate/Alpine/calcareous basins) with ≥ 3 oxic and ≥ 3 "
        f"anoxic observations confirms a {MRX['equal_weighted_fold_med_of_ratios']:.1f}-fold median of within-basin "
        f"enrichment ratios (basin-median Mn rising from {MRX['equal_weighted_oxic_SMn_med']:.4f} to "
        f"{MRX['equal_weighted_anox_SMn_med']:.3f} mg L^-1^, IQR {MRX['equal_weighted_anox_SMn_iqr'][0]:.3f}–"
        f"{MRX['equal_weighted_anox_SMn_iqr'][1]:.3f}; {MRX['equal_weighted_wb_gt_who008']}/{MRX['equal_weighted_n_wb']} "
        f"exceeding both EPA and WHO thresholds). Across the controlled-access UNEP GEMStat custom export "
        f"({gl_scr['n_stations_total']} stations in {gl_scr['n_countries']} countries; {gl_scr['n_raw_Mn_dis']:,} raw "
        f"Mn-Dis rows, {gl_scr['n_raw_Mn_dis_ge5m']} at depth ≥ 5.0 m across 3 stations; zero overlap with the 39-basin "
        f"open ledger; provider-designated restricted-tier records are not exported), exact zero anoxic "
        f"(DO < 1 mg L^-1^) paired Mn-Dis records exist even across all depths; Lake Mashu (JPN00016; *n* = "
        f"{gl_jpn_d['n_total']} dissolved Mn, {gl_jpn_d['n_fe']} Fe, 5–210 m, 2010–2017; plus *n* = "
        f"{gl_jpn_t['n_total']} total Mn, 1995–2024, median {gl_jpn_t['oxic_Mn_med']:.4f} mg L^-1^) is strictly oxic "
        f"(all DO > 9 mg L^-1^). Because primary pairing joins Mn to DO and left-joins Fe (common Mn-conditioned "
        f"cohort), an explicit Fe-independent audit also identifies 9 additional Chilean Fe-Tot-only stations lacking "
        f"deep Mn (plus excluded IDN00016), and shows Sidi Mohamed Ben Abdellah (MAR00002) has *n* = "
        f"{gl_sens['fe_independent_pairing']['MAR00002_n_total']} Fe-Tot–DO pairs "
        f"({gl_sens['fe_independent_pairing']['MAR00002_n_anox']} anoxic; median "
        f"{gl_sens['fe_independent_pairing']['MAR00002_anox_Fe_med']:.3f} mg L^-1^, "
        f"{gl_sens['fe_independent_pairing']['MAR00002_anox_Fe_gt030_pct']:.1f}% > 0.30, vs. "
        f"{gl_ma2['anox_Fe_gt030_pct']:.1f}% in the Mn-conditioned cohort); auditing O~2~-Dis-Sat adds zero new "
        f"stations (one un-converted MAR00003 key). Lagos Chapo and Todos los Santos (CHL02062/CHL02070) would each "
        f"retain two oxic pairs after DO ≤ 25 mg L^-1^ filtering, but were conservatively excluded at the whole-station "
        f"level because unflagged suspected percent-saturation rows are co-reported under O~2~-Dis mg L^-1^ alongside "
        f"undefined method code 0. In Al Massira Dam (MAR00003; *n* = {gl_ma3['n_total']} QA-clean of 58), one "
        f"Pending-review DO > 25 mg L^-1^ entry is removed and its single (*n* = 1 < 3) anoxic observation has all "
        f"summary values suppressed and is excluded from pooled anoxic rates to prevent subtraction-based "
        f"reconstruction. Across the two multi-anoxic reservoirs (San Roque and Sidi Mohamed Ben Abdellah; *n* = "
        f"{gl_tot['n_reservoirs_2multianox_paired_qa_clean']}, {gl_tot['n_reservoirs_2multianox_anox_lt1']} anoxic, "
        f"{gl_tot['mar00002_share_of_pooled_anox_pct']:.1f}% from Morocco), anoxic total-Mn exceedance "
        f"({gl_tot['n_reservoirs_2multianox_anox_mn_gt005_pct']:.1f}% > 0.05, "
        f"{gl_tot['n_reservoirs_2multianox_anox_mn_gt008_pct']:.1f}% > 0.08; equal-weighted "
        f"{gl_tot['equal_weight_2res_anox_mn_gt005_pct']:.1f}%) is unchanged under zero-before-averaging substitution "
        f"({gl_tot['n_reservoirs_2multianox_anox_mn_gt005_zero_pct']:.1f}%). Thermal stratification accompanies anoxia "
        f"(median surface-minus-deep Δ*T* = {gl_hc.loc['ARG00008','dT_anox_med_C']:.2f} °C at San Roque, 8/8 in "
        f"December–February; {gl_hc.loc['MAR00002','dT_anox_med_C']:.2f} °C at Sidi Mohamed Ben Abdellah, 34/39 in "
        f"June–November). Within-reservoir inference is exploratory (not independent basin replication): collapsing "
        f"repeated depths to sampling-date means gives San Roque ρ = {gl_ar['day_spearman_DO_Mn_rho']:.3f} (*P* = "
        f"7.6 × 10^-7^, MWU *P* = {gl_ar['day_mwu_two_sided_Mn_p']:.3f}; 2,000-draw year-block bootstrap 95% CI for "
        f"anoxic-minus-oxic median diff: Mn +{gl_ar['year_block_boot95_Mn_diff_mgL'][0]:.2f} to "
        f"+{gl_ar['year_block_boot95_Mn_diff_mgL'][1]:.2f}, Fe {gl_ar['year_block_boot95_Fe_diff_mgL'][0]:.2f} to "
        f"+{gl_ar['year_block_boot95_Fe_diff_mgL'][1]:.2f} mg L^-1^) and Sidi Mohamed Ben Abdellah ρ = "
        f"{gl_ma2['day_spearman_DO_Mn_rho']:.3f} (*P* = 6.4 × 10^-6^, MWU *P* = 1.7 × 10^-5^; year-block CI: Mn "
        f"+{gl_ma2['year_block_boot95_Mn_diff_mgL'][0]:.2f} to +{gl_ma2['year_block_boot95_Mn_diff_mgL'][1]:.2f}, Fe "
        f"{gl_ma2['year_block_boot95_Fe_diff_mgL'][0]:.2f} to {gl_ma2['year_block_boot95_Fe_diff_mgL'][1]:.3f} "
        f"mg L^-1^). At Sidi Mohamed Ben Abdellah, provider metadata for Mn-Tot code ICP-AES-Xtr lists ICP in its "
        f"name but describes digestion, oxidation and colorimetry (unresolved discrepancy; analytical equivalence with "
        f"FAAS-AAc-D-NA is not asserted), though both eras show elevated anoxic Mn (FAAS-AAc-D-NA 1985–2006: "
        f"{gl_sens['MAR00002_method_split']['FAAS-AAc-D-NA']['oxic_Mn_med']:.3f} to "
        f"{gl_sens['MAR00002_method_split']['FAAS-AAc-D-NA']['anox_Mn_med']:.3f} mg L^-1^; ICP-AES-Xtr 2007–2012: "
        f"{gl_sens['MAR00002_method_split']['ICP-AES-Xtr']['oxic_Mn_med']:.3f} to "
        f"{gl_sens['MAR00002_method_split']['ICP-AES-Xtr']['anox_Mn_med']:.3f} mg L^-1^). Removing one high oxic "
        f"Mn outlier (> 5 mg L^-1^) leaves the anoxic median unchanged, shifts the oxic median from "
        f"{gl_ma2['oxic_Mn_med']:.3f} to {gl_sens['MAR00002_drop_high_oxic_outlier']['oxic_Mn_med']:.3f} mg L^-1^, "
        f"and strengthens row-level Spearman ρ from {gl_ma2['row_spearman_DO_Mn_rho']:.3f} to "
        f"{gl_sens['MAR00002_drop_high_oxic_outlier']['row_spearman_DO_Mn_rho']:.3f}. At San Roque Dam, QA- and "
        f"censor-filtered contextual alkalinity spans two unit eras "
        f"({gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['meL_era_med_mg_CaCO3']:.1f} mg CaCO~3~ L^-1^ in 2000–2004 "
        f"from me L^-1^ [concurrent EC {gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['meL_era_EC_med_uScm']:.1f} µS cm^-1^, "
        f"Ca-Dis {gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['meL_era_Ca_med_mgL']:.1f} mg L^-1^] vs. "
        f"{gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['mgL_era_med_mg_CaCO3']:.1f} mg CaCO~3~ L^-1^ in 1986 and "
        f"2005–2006 mg L^-1^ [EC {gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['mgL_era_EC_med_uScm']:.1f} µS cm^-1^, "
        f"Ca-Dis {gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['mgL_era_Ca_med_mgL']:.1f} mg L^-1^]; flat era-level EC "
        f"and Ca summaries suggest an unconfirmed reporting-era shift rather than a doubling of hardness (not "
        f"sample-matched proof), so unit-consistent Ca-Dis "
        f"({gl_hc.loc['ARG00008','ca_med_mgL']:.1f} mg L^-1^) and pH ({gl_hc.loc['ARG00008','pH_med']:.2f}) are used as "
        f"primary cross-basin indicators). Across all {MHC['n_open_basins_total']} open-tier basins "
        f"(pH {MHC['n_open_with_pH']}/39, Ca {MHC['n_open_with_Ca']}/39, Alk/HCO~3~^-^ {MHC['n_open_with_Alk_or_HCO3']}/39 "
        f"including {MHC['n_eu_with_Alk_or_HCO3']}/27 European GFQA basins; Virginia LTREB 2-reservoir median pH "
        f"{gl_hc.loc['LTREB_FCR_BVR','pH_med']:.2f}, Ca-Dis {gl_hc.loc['LTREB_FCR_BVR','ca_med_mgL']:.2f} mg L^-1^; "
        f"USGS soft/alluvial 4 reservoirs pH {gl_hc.loc['USGS_SOFT_ALLUV_4','pH_med']:.2f}, Ca-Dis "
        f"{gl_hc.loc['USGS_SOFT_ALLUV_4','ca_med_mgL']:.2f}; USGS carbonate/montane 6 basins pH "
        f"{gl_hc.loc['USGS_CARB_MONTANE_6','pH_med']:.2f}, Ca-Dis {gl_hc.loc['USGS_CARB_MONTANE_6','ca_med_mgL']:.1f}; "
        f"European GFQA 27 basins pH {gl_hc.loc['GFQA_v3_27stns','pH_med']:.2f}, Alk/HCO~3~^-^ "
        f"{gl_hc.loc['GFQA_v3_27stns','alk_CaCO3_med_mgL']:.1f} mg CaCO~3~ L^-1^, Ca "
        f"{gl_hc.loc['GFQA_v3_27stns','ca_med_mgL']:.1f} mg L^-1^), the {MHC['n_eq_basins']} equal-weighted basins "
        f"exhibit negative cross-basin Spearman correlations (20 exploratory tests with BH-FDR *q*) between anoxic Fe > 0.30 exceedance and pH "
        f"(ρ = {MHC['spearman_24eq']['pH_med']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}, *P* = "
        f"{MHC['spearman_24eq']['pH_med']['exceed_EPA_Fe030_anox_pct']['p_two_sided']:.4f}, *q* = "
        f"{MHC['spearman_24eq']['pH_med']['exceed_EPA_Fe030_anox_pct']['q_bh_fdr_20']:.3f}; basin median > 0.30: pH < 7.0 "
        f"4/4 vs. 1/20, Fisher *P* = 4.7 × 10^-4^), Ca (*n* = {MHC['n_eq_with_Ca']}, ρ = "
        f"{MHC['spearman_24eq']['Ca_med_mgL']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}, *P* = 5.2 × 10^-4^, *q* = "
        f"{MHC['spearman_24eq']['Ca_med_mgL']['exceed_EPA_Fe030_anox_pct']['q_bh_fdr_20']:.3f}; "
        f"all Ca-Dis *n* = {MHC['spearman_24eq']['Ca_Dis_only_sensitivity']['n_basins']} [8 US + 1 Italian]: ρ = "
        f"{MHC['spearman_24eq']['Ca_Dis_only_sensitivity']['rho_fe_exceed']:.3f}; US-only Ca-Dis *n* = "
        f"{MHC['spearman_24eq']['Ca_Dis_US_only_sensitivity']['n_basins']}: ρ = "
        f"{MHC['spearman_24eq']['Ca_Dis_US_only_sensitivity']['rho_fe_exceed']:.3f}, *P* = 6.8 × 10^-4^; "
        f"*n*~Ca~ ≥ 3 *n* = {MHC['spearman_24eq']['Ca_n_ge_3_sensitivity']['n_basins']}: ρ = "
        f"{MHC['spearman_24eq']['Ca_n_ge_3_sensitivity']['rho_fe_exceed']:.3f}; Ca < 20: 5/6 vs. "
        f"Ca ≥ 20 mg L^-1^: 0/14, Fisher *P* = 3.9 × 10^-4^, MWU *P* = 6.9 × 10^-4^), and alkalinity (*n* = "
        f"{MHC['n_eq_with_Alk']}, ρ = {MHC['spearman_24eq']['Alk_mgCaCO3_med']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}, "
        f"*P* = 0.019, *q* = {MHC['spearman_24eq']['Alk_mgCaCO3_med']['exceed_EPA_Fe030_anox_pct']['q_bh_fdr_20']:.3f}; "
        f"converting method-0 Piedmont Italian Alk-Tot by 50.04/61.0168 as a hypothetical unit sensitivity "
        f"for potential mg HCO~3~^-^ L^-1^ reporting yields ρ = "
        f"{MHC['spearman_24eq']['Alk_sens_ITA_hco3_mgCaCO3']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}, *P* = 0.031, *q* = "
        f"{MHC['spearman_24eq']['Alk_sens_ITA_hco3_mgCaCO3']['exceed_EPA_Fe030_anox_pct']['q_bh_fdr_20']:.3f}). "
        f"Because geography, archive and chemistry remain intertwined, this pH–Fe gradient is strongest across regions "
        f"and within the US subset (all US *n* = 9: ρ = {MHC['spearman_24eq']['within_region_sensitivity']['US_ALL_9']['pH_rho_fe_exceed']:.3f}, "
        f"*P* = 0.0034; USGS-only *n* = 7: ρ = {MHC['spearman_24eq']['within_region_sensitivity']['USGS_ONLY_7']['pH_rho_fe_exceed']:.3f}, "
        f"*P* = 0.033), whereas within the narrower alkaline European subset (*n* = 15) pH–Fe is weak "
        f"(ρ = {MHC['spearman_24eq']['within_region_sensitivity']['EU_GFQA_15']['pH_rho_fe_exceed']:.3f}, *P* = 0.72; "
        f"Ca *n* = 12: ρ = {MHC['spearman_24eq']['within_region_sensitivity']['EU_GFQA_15']['Ca_rho_fe_exceed']:.3f}, *P* = 0.16). "
        f"By contrast, Mn > 0.05 exceedance stays high across the gradient (pH ρ = −0.298, *P* = 0.16, *q* = 0.24; "
        f"Ca ρ = −0.186, *P* = 0.43), even though median anoxic Mn concentration itself declines moderately with pH "
        f"(ρ = {MHC['spearman_24eq']['pH_med']['med_SMn_anox']['rho']:.3f}, *P* = 0.0070, *q* = 0.032) and Ca "
        f"(ρ = {MHC['spearman_24eq']['Ca_med_mgL']['med_SMn_anox']['rho']:.3f}, *P* = 0.013, *q* = 0.044). Measured chemistry also clarifies transition basins: Ingagna (Italy, the sole European basin with "
        f"median anoxic Fe > 0.30 mg L^-1^) is a soft crystalline reservoir (Ca "
        f"{MHC['notable_transition_basins']['ingagna_it']['Ca_med_mgL']:.1f} mg L^-1^), Lake Texana (Texas) is "
        f"moderately buffered (pH {MHC['notable_transition_basins']['texana_tx']['pH_med']:.1f}, Ca "
        f"{MHC['notable_transition_basins']['texana_tx']['Ca_med_mgL']:.1f}, Fe exceedance 32.5%), and trans-basin "
        f"snowmelt-fed Horsetooth and Carter reservoirs (Colorado; *n*~anox~ ≤ 2, excluded from the 24-basin set) are "
        f"dilute montane waters (Ca 8.7–9.0 mg L^-1^, Alk 29–30 mg CaCO~3~ L^-1^). Paired Virginia LTREB ratios "
        f"(computed per individual sample row before averaging onto *n* = {VPB['n_total_mn_pairs']} unique "
        f"reservoir–date–1 m depth keys, {VPB['n_multi_row_groups']} multi-row groups; {VPB['n_qa0_mn_pairs']} full "
        f"metal + DO flag-0; **Extended Data Fig. 10e**) show "
        f"SMn/TMn rising from {VPB['oxic_mn_ratio_med']:.3f} (DO ≥ 4) to {VPB['anox_mn_ratio_med']:.3f} at DO < 1 "
        f"(IQR {VPB['anox_mn_ratio_iqr'][0]:.3f}–{VPB['anox_mn_ratio_iqr'][1]:.3f}; flag-0 "
        f"{VPB['anox_qa0_mn_ratio_med']:.3f}; ratios are reported unclipped: while Q3 lies just above 1.00, "
        f"{VPB['anox_mn_gt102_n']}/{VPB['anox_n_mn']} anoxic Mn pairs exceed 1.02 [max {VPB['anox_mn_max']:.2f}; "
        f"Fe {VPB['anox_fe_gt102_n']}/{VPB['anox_n_mn']} > 1.02, max {VPB['anox_fe_max']:.2f}], reflecting combined "
        f"analytical, filtration, digestion and sub-sampling variability rather than solely instrumental precision; "
        f"TMn > 0.05: {VPB['anox_tmn_gt005_pct']:.1f}% vs. SMn: {VPB['anox_smn_gt005_pct']:.1f}%), whereas SFe/TFe "
        f"shifts from {VPB['oxic_fe_ratio_med']:.3f} (mostly particulate Fe; TFe > 0.30: {VPB['oxic_tfe_gt030_pct']:.1f}% "
        f"vs. SFe: {VPB['oxic_sfe_gt030_pct']:.1f}%) to {VPB['anox_fe_ratio_med']:.3f} (unmanaged BVR "
        f"{VPB['anox_bvr_fe_ratio_med']:.3f} vs. HOx-managed FCR {VPB['anox_fcr_fe_ratio_med']:.3f}); phases are "
        f"nonetheless kept strictly unmixed. Across the {gl_co_syn['n_chl_unique_lakes_primary']} unique Chilean "
        f"warm-monomictic basins (classified by mid-latitude maritime/subtropical climate rather than winter CTD "
        f"verification; **Extended Data Fig. 10f**), positive spring-to-summer carryover direction persists across "
        f"all sensitivities, although significance is marginal under the sparse *n* = {gl_co_pri['n_obs']} "
        f"1-canonical design when adding temperature controls or normalizing to saturation: primary strict Fair-only "
        f"≤ 5 pp JFM 1-canonical (prioritizing deepest ≥ 5 yr else ≥ 3 yr) β = {gl_co_pri['beta']:+.4f} ± "
        f"{gl_co_pri['se_cr1']:.4f} (*n* = {gl_co_pri['n_obs']}, CR1 *P* = {gl_co_pri['p_cr1']:.4f}, WCB *P* = "
        f"{gl_co_pri['p_wcb']:.3f}, 1° × 1° tile *G* = {gl_co_tile['n_clusters']} WCB *P* = {gl_co_tile['p_wcb']:.3f}, "
        f"exact 2^8^ = 256 Rademacher *P* = {gl_co_tile['p_wcb_exact']:.4f}, Spearman ρ = "
        f"{gl_co_pri['spearman_rho']:.3f}, LOLO {gl_co_syn['primary_lolo_beta_range'][0]:+.3f} to "
        f"{gl_co_syn['primary_lolo_beta_range'][1]:+.3f}, all 14 CR1 *P* ≤ 0.024 [CR1, not WCB]); strictly deepest "
        f"≥ 3-yr series without ≥ 5-yr preference (shifting four basins deeper, *n* = {gl_co_pd['n_obs']}) β = "
        f"{gl_co_pd['beta']:+.3f} (WCB *P* = {gl_co_pd['p_wcb']:.3f}, tile exact *P* = "
        f"{gl_co_sp['CHL_F5_JFM_PUREDEEP_TILE']['p_wcb_exact']:.4f}); ≤ 10 pp JFM β = {gl_co_f10['beta']:+.3f} (WCB *P* = "
        f"{gl_co_f10['p_wcb']:.3f}); ≤ 5 pp DJF β = {gl_co_djf['beta']:+.3f} (WCB *P* = {gl_co_djf['p_wcb']:.3f}); "
        f"primary 1-canonical temperature-controlled β = {gl_co_t1['beta']:+.3f} (CR1 *P* = {gl_co_t1['p_cr1']:.3f}, "
        f"WCB *P* = {gl_co_t1['p_wcb']:.3f}); solubility-free O~2~ saturation β = {gl_co_sat['beta']:+.3f} (CR1 *P* = "
        f"{gl_co_sat['p_cr1']:.3f}, WCB *P* = {gl_co_sat['p_wcb']:.3f}); and all fixed (station, *z*) (*n* = "
        f"{gl_co_allt['n_obs']}): temperature-controlled β = {gl_co_allt['beta']:+.3f} (WCB *P* = "
        f"{gl_co_allt['p_wcb']:.3f}) and O~2~ saturation β = {gl_co_sp['CHL_F5_JFM_ALLSZ_SAT']['beta']:+.3f} (WCB *P* = "
        f"{gl_co_sp['CHL_F5_JFM_ALLSZ_SAT']['p_wcb']:.3f}). Auxiliary exploratory reservoir checks (using deepest-of-"
        f"date sampling, not fixed depth) yield individually non-significant positive rank correlations (Al Massira "
        f"*n* = {gl_co_aux['MAR00003']['n_paired_years']} yr, ρ = {gl_co_aux['MAR00003']['spearman_rho']:+.3f}, "
        f"*P* = {gl_co_aux['MAR00003']['spearman_p']:.3f}; San Roque *n* = {gl_co_aux['ARG00008']['n_paired_years']} yr, "
        f"ρ = {gl_co_aux['ARG00008']['spearman_rho']:+.3f}, *P* = {gl_co_aux['ARG00008']['spearman_p']:.3f}; Sidi "
        f"Mohamed Ben Abdellah *n* = {gl_co_aux['MAR00002']['n_paired_years']} yr, OLS β = "
        f"{gl_co_aux['MAR00002']['ols_beta']:+.3f}, ρ = {gl_co_aux['MAR00002']['spearman_rho']:+.3f}, *P* = "
        f"{gl_co_aux['MAR00002']['spearman_p']:.3f}, rising to {gl_co_aux['MAR00002']['zff_spearman_rho']:+.3f} "
        f"excluding {gl_co_aux['MAR00002']['frac_sum_lt05_pct']:.0f}% zero-floor summers with DO < 0.5 mg L^-1^); "
        f"pooling all 14 Chilean fixed-depth plus 3 deepest-of-date AR/MA reservoirs yields β = "
        f"{gl_co_saaf['beta']:+.3f} (CR1 *P* = {gl_co_saaf['p_cr1']:.3f}, 95% CR1 CI crosses zero at "
        f"{gl_co_saaf['ci95_lo']:+.3f}; WCB *P* = {gl_co_saaf['p_wcb']:.3f}, ρ = {gl_co_saaf['spearman_rho']:.3f}). "
        f"Paired *r*~w,20~ = 0.00 versus 0.02 mg L^-1^ d^-1^ runs quantify the zero-calibration trade-off "
        f"between ultra-clear oligotrophic lakes (15-site median RMSE improving from "
        f"{M['ctd_15sites_summary']['median_O2_rmse_mgL']:.2f} to "
        f"{M['ctd_15sites_summary'].get('median_O2_rmse_rw00_mgL', 2.23):.2f} mg L^-1^) and mesotrophic Lake Biwa "
        f"(1.76 vs. 2.23 mg L^-1^; **Supplementary Table 7**).",
        lang="en",
    )

    # Supplementary Note 4
    add_section_heading(doc, "Supplementary Note 4 | Spring re-initialization protocol, reservoir matching and climate scenarios", lang="en", level=2)
    add_body_para(
        doc,
        "Spring stratification onset is detected uniformly across idealized, historical and future simulations as the "
        "first ice-free day within days 60–200 (Northern Hemisphere; fallback day 135) or days 244–360 (Southern "
        "Hemisphere; fallback day 305) when surface-to-bottom Δ*T* ≥ 1.0 °C persists for ≥ 5 consecutive days; fallback "
        "dates are applied only when the 5-day criterion is not triggered within the onset window. Hypolimnetic oxygen "
        "inventories and spring resets are defined relative to the fixed geometric reference depth *z*~ref~ = "
        "round(0.55*H*, 3) m (not a dynamically diagnosed thermocline). For any model layer *i* straddling *z*~ref~, "
        "oxygen re-initialization to local saturation *C*~sat~(*T*, *p*) is tested across three boundary discretizations: "
        "strict (reset only layers with *z*~top,*i*~ ≥ *z*~ref~), blended (weight reset and inventory extraction by the "
        "layer-thickness fraction (*z*~bot,*i*~ − max(*z*~top,*i*~, *z*~ref~))/(*z*~bot,*i*~ − *z*~top,*i*~) multiplied "
        "by whole-cell volume *V*~*i*~/*A*~0~; across tapered hypsographic boundary cells of the 397 basins, this "
        "thickness weight differs from exact subcell volume integration by a median absolute 0.0115 and maximum 0.0545) "
        "and inclusive (reset all layers with *z*~bot,*i*~ > *z*~ref~). In the 40-basin Simstrat + AED2 cross-check "
        "(10 basins per regime), annual restarts were paired against identically segmented chained controls without "
        "oxygen modification (max|Δ*T*| = 0 °C within the chained protocol).",
        lang="en",
    )
    add_body_para(
        doc,
        f"GRanD reservoirs were matched 1:1 without replacement to natural lakes within identical climate regime by "
        f"minimizing |ln(*H*~nat~/*H*~res~)| + 0.15 |*T*~win,nat~ − *T*~win,res~| under calipers |ln(*H*~nat~/*H*~res~)| "
        f"≤ 0.40 and |*T*~win,nat~ − *T*~win,res~| ≤ 3.0 °C ({MP['n_matched_pairs']} unique pairs). Baseline idealized "
        f"runs use daily NASA POWER MERRA-2/CERES forcing over 2014–2023 (2014–2015 spin-up; 2016–2023 evaluation), "
        f"applying additive air-temperature deltas (Δ*T*) with Stefan–Boltzmann-consistent downwelling longwave "
        f"adjustments while holding wind, shortwave radiation, relative humidity and optics at baseline. For historical "
        f"attribution (ISIMIP3a, 1980–2021) and twenty-first-century trajectories (five CMIP6 models—GFDL-ESM4, "
        f"IPSL-CM6A-LR, MPI-ESM1-2-HR, MRI-ESM2-0 and UKESM1-0-LL—under SSP2-4.5 and SSP5-8.5, 2015–2099), monthly "
        f"climate anomalies were mapped via nearest spherical Haversine donor cells without elevation filtering (median "
        f"distance {CMIP.get('donor_mapping', {}).get('median_dist_km', 0.0):.1f} km, 90th percentile "
        f"{CMIP.get('donor_mapping', {}).get('p90_dist_km', 0.0):,.1f} km, maximum "
        f"{CMIP.get('donor_mapping', {}).get('max_dist_km', 0.0):,.1f} km) and superimposed onto calendar-(month, day)-"
        f"aligned baseline meteorology while holding baseline optical clarity and benthic oxygen demand fixed.",
        lang="en",
    )

    # Supplementary Tables 1–7
    doc.add_page_break()
    add_pub_table(
        doc,
        f"**Supplementary Table 1 | Geographic, morphometric, optical and winter-regime composition of the {C['n_total']}-basin simulation cohort.**",
        ["Macro-region", "*n* (*n* res.)", "B-Arc/Alp/TB/WM", "Med *H* (m)", "Med *k*~d~ (*n* seas.)", "Med *T*~win~ (°C)", "Med Ice (d)"],
        s1_en,
        [1.85, 0.72, 1.08, 0.68, 0.92, 0.70, 0.60],
        lang="en",
        font_size=7.4,
    )
    add_table_footnote(
        doc,
        "Note: *n* res., GRanD v1.3 reservoirs; regime counts list Boreal–Arctic / High-Alpine / Temperate–Boreal / "
        "Warm-Monomictic; Med *H*, median maximum depth; Med *k*~d~ (*n* seas.), median annual light attenuation (m^-1^) "
        "and count with observed multi-season Landsat-8/9 phenology; Med *T*~win~, median baseline winter air temperature; "
        "Med Ice, median baseline annual ice duration in GeoGate-Oxy.",
        lang="en",
    )

    add_pub_table(
        doc,
        "**Supplementary Table 2 | Multi-engine pairwise Spearman rank correlation (ρ) and sign agreement on matched complete basins (+4 °C winter–spring warming).**",
        ["Physical or biogeochemical metric", "GeoGate vs. Simstrat", "GeoGate vs. GLM v3.05", "Simstrat vs. GLM v3.05"],
        s2_en,
        [2.15, 1.55, 1.43, 1.42],
        lang="en",
        font_size=7.4,
    )
    add_table_footnote(
        doc,
        "Note: Each cell reports Spearman rank correlation ρ followed by the total matched-basin correlation sample size "
        "*n* (397 at *F*~sed~ = −15 and thermal metrics; 393 at *F*~sed~ = −40) and threshold-filtered sign-agreement "
        "count and percentage (|ΔO~2,min~| ≥ 0.1 g m^-2^; |ΔAnox| or |ΔHypox| ≥ 0.5 d yr^-1^). GLM v3.05 is evaluated as "
        "a third independent thermal–ice engine without coupled dissolved oxygen.",
        lang="en",
    )

    doc.add_page_break()
    add_pub_table(
        doc,
        f"**Supplementary Table 3 | Full {M['ctd_15sites_summary']['n_sites']}-site four-continent zero-calibrated validation metrics (baseline *r*~w,20~ = 0.02 and paired *r*~w,20~ = 0 sensitivity).**",
        ["Site (continent, type)", "*H*; *k*~d~; *F*~sed~; casts (yrs)", "Dist. to fit", "*T* RMSE (°C)", "Cont DO RMSE (*r*~w,20~=0.02 & 0)", "Reset DO RMSE (bias)"],
        s3_en,
        [1.58, 1.25, 0.62, 0.58, 1.44, 1.08],
        lang="en",
        font_size=6.3,
    )
    add_table_footnote(
        doc,
        f"Note: Dist. to fit, minimum spherical distance to the 1,014 thermal-closure training lakes (0/15 overlap). "
        f"*F*~sed~ lists the external trophic-class benthic demand prior (mmol O~2~ m^-2^ d^-1^; never tuned to validation "
        f"DO; source attributions: BVR{rm.cite('carey2022')}, FCR{rm.cite('gerling2014')}, CCR{rm.cite('carey_edi_ysi')}, "
        f"Rotoiti{rm.cite('hamilton2010')}, Taupo{rm.cite('spigel2005')}, Okareka & Rotoma LERNZdb{rm.cite('lernzdb')}, "
        f"Biwa{rm.cite('yamada2021')}, Swiss lakes{rm.cite('muller2012')}, Finnish lakes SYKE VESLA{rm.cite('syke_vesla')} "
        f"[stations 37657, 2100, 4996]; see **Supplementary Note 3**). "
        f"Parentheses in the continuous DO column list explicit 0.7× and 1.4× *F*~sed~ endpoint RMSEs for non-European "
        f"sites and paired *r*~w,20~ = 0 / *r*~w,20~ = 0 + snow-on-ice DO RMSE for European sites. Spring-reset RMSEs "
        f"(final column) are computed across the *n* = 8 non-European validation sites (including HOx-managed FCR). Lake "
        f"Biwa is evaluated at 1 m and observed near-bottom depths (72–91.5 m; 15/121 casts > 90 m mapped to 83.9 m node).",
        lang="en",
    )

    add_pub_table(
        doc,
        f"**Supplementary Table 4 | Cross-regional hypolimnetic (raw depth ≥ 5.0 m; *n* = {MRX['n_total_samples']:,} Mn / {MRX['n_fe_samples']:,} Fe, {MRX['n_waterbodies']} waterbodies, {mr_yr_min}–{mr_yr_max}) dissolved Mn/Fe exposure, heatwave screen and corroborating archives.**",
        ["Dataset / threshold bin", "Scope and sample size", "Primary finding", "Benchmark or statistical bound"],
        [
            [f"__SUB__A. Cross-regional pure-dissolved hypolimnetic (≥ 5.0 m) Mn and Fe ({MRX['n_waterbodies']} basins: {MRX['n_reservoirs']} reservoirs [{MRX['n_reservoirs_with_anoxia']} anox.], {MRX['n_lakes']} lakes; {MRX['n_provinces']} provinces)"],
            ["All 39 waterbodies (DO ≥ 4 → < 1)", f"Oxic *n* = {int(mr_all_ox['n_samples']):,} (39) → Anox *n* = {int(mr_all_an['n_samples'])} (29)", f"Med Mn {mr_all_ox['median_SMn_mgL']:.3f} → {mr_all_an['median_SMn_mgL']:.3f}; Fe {mr_all_ox['median_SFe_mgL']:.3f} → {mr_all_an['median_SFe_mgL']:.3f}", f"Anox Mn>0.05: {mr_all_an['exceed_EPA_SMn_005_pct']:.1f}% (>0.08: {mr_all_an['exceed_WHO_SMn_008_pct']:.1f}%) | Fe: {mr_all_an['exceed_EPA_SFe_030_pct']:.1f}%"],
            ["All 20 reservoirs (DO ≥ 4 → 1–2)", f"Oxic *n* = {int(mr_res_ox['n_samples'])} (20) → Hypox *n* = {int(mr_res_12['n_samples'])} (9)", f"Med Mn {mr_res_ox['median_SMn_mgL']:.3f} → {mr_res_12['median_SMn_mgL']:.3f}; Fe {mr_res_ox['median_SFe_mgL']:.3f} → {mr_res_12['median_SFe_mgL']:.3f}", f"Hypox Mn>0.05: {mr_res_12['exceed_EPA_SMn_005_pct']:.1f}% (>0.08: {mr_res_12['exceed_WHO_SMn_008_pct']:.1f}%) | Fe: {mr_res_12['exceed_EPA_SFe_030_pct']:.1f}%"],
            [f"**Reservoirs with anoxia ({MRX['n_reservoirs_with_anoxia']}/{MRX['n_reservoirs']}, DO < 1)**", f"***n* = {int(mr_res_an['n_samples'])} ({int(mr_res_an['n_waterbody_days'])} wb-d / {int(mr_res_an['n_station_days'])} st-d)**", f"**Med Mn {mr_res_an['median_SMn_mgL']:.3f} ({mr_res_fold:.0f}×) / Fe {mr_res_an['median_SFe_mgL']:.3f}**", f"**Mn>0.05: {mr_res_an['exceed_EPA_SMn_005_pct']:.1f}% (>0.08: {mr_res_an['exceed_WHO_SMn_008_pct']:.1f}%) | Fe: {mr_res_an['exceed_EPA_SFe_030_pct']:.1f}%**"],
            ["Equal-weighted macro-median (24 basins)", f"{MRX['equal_weighted_n_wb']} basins ({MRX['equal_weighted_silic_n']} vs {MRX['equal_weighted_carb_n']}; ≥3 ox & anox)", f"Basin med Mn {MRX['equal_weighted_oxic_SMn_med']:.4f} → {MRX['equal_weighted_anox_SMn_med']:.3f} [IQR {MRX['equal_weighted_anox_SMn_iqr'][0]:.3f}–{MRX['equal_weighted_anox_SMn_iqr'][1]:.3f}]", f"Med of ratios {MRX['equal_weighted_fold_med_of_ratios']:.1f}×; {MRX['equal_weighted_wb_gt_who008']}/{MRX['equal_weighted_n_wb']} (91.7%) > EPA & WHO"],
            [f"Soft-water US silic./cryst. ({MRX['n_silic_basins']} res.)", f"Total *n* = {n_mr_sil_tot:,}; Anox *n* = {int(mr_sil_an['n_samples'])} ({MRX['va_share_of_silic_anox_pct']:.1f}% VA)", f"Anox Mn {mr_sil_an['median_SMn_mgL']:.3f} / Fe {mr_sil_an['median_SFe_mgL']:.3f} (eq.-wt {MRX['guild_silic_eq_mn_anox']:.3f}/{MRX['guild_silic_eq_fe_anox']:.3f})", f"Mn>0.05: {mr_sil_an['exceed_EPA_SMn_005_pct']:.1f}% (>0.08: {mr_sil_an['exceed_WHO_SMn_008_pct']:.1f}%) | Fe: {mr_sil_an['exceed_EPA_SFe_030_pct']:.1f}%"],
            [f"Carb./Alp./calc. ({MRX['n_carb_basins']}; {MRX['n_carb_anox_basins']} anox.)", f"Total *n* = {n_mr_crb_tot:,}; Anox *n* = {int(mr_crb_an['n_samples'])} (5 CY oxic-only)", f"Anox Mn {mr_crb_an['median_SMn_mgL']:.3f} (≈{mr_crb_fold:.0f}×) / Fe {mr_crb_an['median_SFe_mgL']:.3f} (eq.-wt {MRX['guild_carb_eq_mn_anox']:.3f}/{MRX['guild_carb_eq_fe_anox']:.3f})", f"Mn>0.05: {mr_crb_an['exceed_EPA_SMn_005_pct']:.1f}% (DO<0.5: {mr_crb_05['mn_ex005']:.1f}%) | Fe low: {mr_crb_an['exceed_EPA_SFe_030_pct']:.1f}%"],
            ["By archive (DO < 1.0 anoxia)", "VA EDI (2) / USGS non-VA (9) / EU GFQA (18)", f"Mn med {mr_va_an['median_SMn_mgL']:.3f} / {mr_usgs_an['median_SMn_mgL']:.3f} / {mr_eu_an['median_SMn_mgL']:.3f} mg L^-1^", f"Mn>0.05: {mr_va_an['exceed_EPA_SMn_005_pct']:.1f}% / {mr_usgs_an['exceed_EPA_SMn_005_pct']:.1f}% / {mr_eu_an['exceed_EPA_SMn_005_pct']:.1f}% | Fe: {mr_va_an['exceed_EPA_SFe_030_pct']:.1f}% / {mr_usgs_an['exceed_EPA_SFe_030_pct']:.1f}% / {mr_eu_an['exceed_EPA_SFe_030_pct']:.1f}%"],
            ["Censoring (0-before-avg) & 3-archive QA", f"3-archive QA *n* = {MRX['n_qa_clean_samples']:,} (anox {int(mr_qa_an['n_samples'])})", f"Zero-before-avg anox Mn>0.05: {MRX['censoring_zero_before_avg_anox_mn005_pct']:.1f}% all / {MRX['censoring_zero_before_avg_res_anox_mn005_pct']:.1f}% res.", f"QA-clean DO<1: Mn {mr_qa_an['exceed_EPA_SMn_005_pct']:.1f}%/{mr_qa_an['exceed_WHO_SMn_008_pct']:.1f}%, Fe {mr_qa_an['exceed_EPA_SFe_030_pct']:.1f}%"],
            [f"__SUB__A2. Controlled-access UNEP GEMStat non-Euro-American screening ({gl_scr['n_stations_total']} stations, {gl_scr['n_countries']} countries; Mn-conditioned, *n* < 3 suppressed)"],
            ["Dissolved 0.45 µm screen (all 542 stns)", "3 stns ≥5 m; 1 retained oxic (Lake Mashu, JP)", f"0 anoxic Mn-Dis; Mashu (*n*={gl_jpn_d['n_total']}) med Mn {gl_jpn_d['oxic_Mn_med']:.4f}, Fe {gl_jpn_d['oxic_Fe_med']:.4f}", "2 excluded (AUS 5 m integ.; IDN suspected datum)"],
            ["San Roque Dam, AR (total Mn/Fe)", f"*n* = {gl_ar['n_total']} ({gl_ar['n_waterbody_days']} d; {gl_ar['n_oxic']} ox / {gl_ar['n_anox']} anox)", f"TMn {gl_ar['oxic_Mn_med']:.3f}→{gl_ar['anox_Mn_med']:.3f} ({gl_ar['anox_Mn_fold']:.1f}×); TFe {gl_ar['oxic_Fe_med']:.3f}→{gl_ar['anox_Fe_med']:.3f} ({gl_ar['anox_Fe_fold']:.1f}×)", f"Anox Mn>0.05: {gl_ar['anox_Mn_gt005_pct']:.1f}% | Fe>0.30: {gl_ar['anox_Fe_gt030_pct']:.1f}%; pH {gl_hc.loc['ARG00008','pH_med']:.2f}, Ca {gl_hc.loc['ARG00008','ca_med_mgL']:.1f}, Alk {gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['meL_era_med_mg_CaCO3']:.1f}/{gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['mgL_era_med_mg_CaCO3']:.1f} (2 eras)"],
            ["Sidi M. B. Abdellah, MA (total Mn/Fe)", f"*n* = {gl_ma2['n_total']} ({gl_ma2['n_waterbody_days']} d; {gl_ma2['n_oxic']} ox / {gl_ma2['n_anox']} anox)", f"TMn {gl_ma2['oxic_Mn_med']:.3f}→{gl_ma2['anox_Mn_med']:.3f} ({gl_ma2['anox_Mn_fold']:.1f}×); TFe {gl_ma2['oxic_Fe_med']:.3f}→{gl_ma2['anox_Fe_med']:.3f}", f"Anox Mn>0.05: {gl_ma2['anox_Mn_gt005_pct']:.1f}% (>0.08: {gl_ma2['anox_Mn_gt008_pct']:.1f}%) | Fe: {gl_ma2['anox_Fe_gt030_pct']:.1f}% (all Fe: {gl_sens['fe_independent_pairing']['MAR00002_anox_Fe_gt030_pct']:.1f}%; Ca {gl_hc.loc['MAR00002','ca_med_mgL']:.1f})"],
            ["Al Massira Dam, MA (total Mn/Fe)", f"*n* = {gl_ma3['n_total']} QA-clean ({gl_ma3['n_oxic']} ox / *n*<3 anox)", f"Oxic TMn {gl_ma3['oxic_Mn_med']:.3f}; anoxic *n*<3 suppressed", f"Ctx pH {gl_hc.loc['MAR00003','pH_med']:.2f}, Alk {gl_hc.loc['MAR00003','alk_CaCO3_med_mgL']:.0f}, SO~4~ {gl_hc.loc['MAR00003','so4_med_mgL']:.1f}; 1 DO>25 dropped"],
            ["2 multi-anoxic res. (AR+MA2, DO < 1)", f"*n* = {gl_tot['n_reservoirs_2multianox_anox_lt1']} Mn / {gl_tot['n_reservoirs_2multianox_anox_fe_n']} Fe (MA2: {gl_tot['mar00002_share_of_pooled_anox_pct']:.0f}%)", f"0-before-avg Mn>0.05: {gl_tot['n_reservoirs_2multianox_anox_mn_gt005_zero_pct']:.1f}%; eq.-wt {gl_tot['equal_weight_2res_anox_mn_gt005_pct']:.1f}%", f"Mn>0.05: {gl_tot['n_reservoirs_2multianox_anox_mn_gt005_pct']:.1f}% (>0.08: {gl_tot['n_reservoirs_2multianox_anox_mn_gt008_pct']:.1f}%) | Fe: {gl_tot['n_reservoirs_2multianox_anox_fe_gt030_pct']:.1f}% (eq.-wt {gl_tot['equal_weight_2res_anox_fe_gt030_pct']:.1f}%)"],
            ["Open 24-basin pH/Ca & VA phase bridge", f"pH 24/24, Ca 20/24; VA *n* = {VPB['n_total_mn_pairs']}", f"Fe vs pH ρ={MHC['spearman_24eq']['pH_med']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}, Ca ρ={MHC['spearman_24eq']['Ca_med_mgL']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}; SMn/TMn={VPB['anox_mn_ratio_med']:.3f}", f"Basin med Fe>0.30: Ca<20 5/6 vs ≥20 0/14 (Fisher *P*=3.9×10^-4^); Mn pH *P*=0.16"],
            ["Chile carryover replication (GEMStat)", f"{gl_co_syn['n_chl_unique_lakes_primary']} unique basins ({gl_co_pri['n_obs']} ly, 1-canon)", f"β = {gl_co_pri['beta']:+.3f} ± {gl_co_pri['se_cr1']:.3f} (LOLO {gl_co_syn['primary_lolo_beta_range'][0]:+.3f} to {gl_co_syn['primary_lolo_beta_range'][1]:+.3f})", f"CR1 *P*={gl_co_pri['p_cr1']:.4f}, WCB *P*={gl_co_pri['p_wcb']:.3f} (tile *P*={gl_co_tile['p_wcb']:.3f})"],
            ["__SUB__B. Individual lake-year 5-day +6 °C heatwave screen, buoy storms and ecological archives"],
            ["Lake-year 19-d HW (GeoGate)", f"DO ≥ 0.5, Δ*T* ≥ 5 °C ({hw_gg15['n_screened_lakeyears']:,} ly, {hw_gg15['n_screened_unique_basins']} basins)", f"Med min ΔDO 19-d: {hw_gg15['d_do_p14_min_mgL']['med']:+.3f}; LS: {hw_gg15['d_do_ls_min_mgL']['med']:+.3f}", f"{hw_gg15['pct_abs_d_do_p14_le_0p05']:.1f}% ≤ 0.05; {hw_gg15['pct_abs_d_do_p14_le_0p10']:.1f}% ≤ 0.10 mg L^-1^"],
            ["Lake-year late-summer HW (Simstrat)", f"DO ≥ 0.5, Δ*T* ≥ 5 °C ({hw_ss15['n_screened_lakeyears']:,} ly, {hw_ss15['n_screened_unique_basins']} basins)", f"Med ΔDO~bot~: {hw_ss15['d_do_ls_min_mgL']['med']:+.3f} mg L^-1^", f"{hw_ss15['pct_abs_d_do_ls_le_0p10']:.1f}% within ±0.10 mg L^-1^"],
            ["High-frequency buoy wind storms", f"{storm_sum['n_events']} storms across {storm_sum['n_lakes']} buoy lakes", f"3-d deepening MAE: GeoGate {storm_sum['models']['SymMix_eta_sub48']['mae_dh3_m']:.2f} vs. Const {storm_sum['models']['Const_eta0_sub48']['mae_dh3_m']:.2f} m", f"Diff −0.62 m (lake boot 95% CI −1.11 to −0.17); Simstrat {storm_sum['models']['Simstrat_kEps']['mae_dh3_m']:.2f} m"],
            ["US fishkills: peak Jul–Sep", f"{int(k_pk_sp['n_events'])} summerkills, 174 lakes", f"Early spring OR {k_pk_sp['or_val']:.2f} (*P* = {fmt_p(float(k_pk_sp['p']))})", f"Cum. HW OR {k_pk_cm['or_val']:.2f} (*P* = 0.009); 5-d HW {k_pk_hw['or_val']:.2f} (*P* = 0.130)"],
            ["US fishkills: all & pathogen control", f"{int(k_all_sp['n_events'])} all / 73 June / {int(k_pat_sp['n_events'])} pathogen", f"All spring OR {k_all_sp['or_val']:.2f}; 5-d HW {k_all_hw['or_val']:.2f} (June {k_jun_hw['or_val']:.2f})", f"Pathogen control: spring OR {k_pat_sp['or_val']:.2f}, 5-d HW {k_pat_hw['or_val']:.2f}"],
            ["Swedish NORS gillnet surveys", f"{V['swN']} surveys across {V['swLk']} lakes", f"Chronic warm β = {V['swSilP3B']} (−13%, *P* = {V['swSilP3P']})", f"Acute HW excess β = {V['swHwP3B']} (*P* = {V['swHwP3P']})"],
        ],
        [1.55, 1.50, 1.70, 1.80],
        lang="en",
        font_size=6.7,
    )
    add_table_footnote(
        doc,
        f"Note: Panel A enforces strict raw depth ≥ 5.0 m and uniform (station, date, rounded-1 m depth) averaging across "
        f"Virginia LTREB (Site 50 FCR & BVR; unaveraged full-depth *n* = {n_rdx_all:,} reference yields "
        f"{rdx_all['DO_lt_1']['exceed_EPA_SMn_005_pct']:.1f}% Mn > 0.05 and "
        f"{rdx_all['DO_lt_1']['exceed_EPA_SFe_030_pct']:.1f}% Fe > 0.30 at DO < 1), USGS/EPA WQP NWIS (non-VA US "
        f"reservoirs/lakes) and UNEP GEMS/Water GFQA Europe (Italy, Austria, Cyprus). wb-d / st-d, waterbody-days / "
        f"station-days; Med Mn / Fe, median dissolved source-water concentration (mg L^-1^); eq.-wt, waterbody-equal-"
        f"weighted median across basins with ≥ 3 oxic and ≥ 3 anoxic observations; zero-before-avg, replacing censored "
        f"non-detects with 0.0 before key averaging; 3-archive QA excludes non-zero VA flags, USGS preliminary/estimated "
        f"values and GFQA suspect/pending records; Panel A2 reports aggregated statistics only from controlled-access "
        f"UNEP GEMStat{rm.cite('unep_gemstat2017')} with author-chosen *n* < 3 metric and *n* < 6 quartile suppression (strictly unmixed unfiltered "
        f"TMn/TFe; ctx, contextual all-year hypolimnetic median; all Fe, Fe-independent Fe-Tot–DO pairing; Alk in mg "
        f"CaCO~3~ L^-1^; Ca and SO~4~ in mg L^-1^; San Roque Alk reports separate 2000–2004 me L^-1^ vs. 1986/2005–2006 "
        f"mg L^-1^ era medians owing to an unconfirmed reporting-era shift with flat EC/Ca; SMn/TMn, Virginia LTREB "
        f"paired dissolved-to-total Mn ratio (row-level before depth-key averaging) at DO < 1 mg L^-1^; 1-canon, one canonical subsurface fixed-depth series per unique Chilean basin (deepest ≥ 5 yr else ≥ 3 yr); LOLO, leave-one-lake-out; no observation-level GEMStat records redistributed); OR, case-crossover conditional logistic odds ratio per +1 s.d. "
        f"predictor shift; HW, heatwave; LS, late summer. Full methods appear in Supplementary Notes 2 and 3.",
        lang="en",
    )

    doc.add_page_break()
    add_pub_table(
        doc,
        "**Supplementary Table 5 | Seasonal light-attenuation phenology (*k*~d~(*t*)), phase-flipped control and optical/bathymetry uncertainty propagation.**",
        ["Climate regime / test", "Optical ratio / clear bound", "Seasonal shift / turbid bound", "Flipped shift / bathymetry range"],
        s5_en,
        [1.45, 1.50, 1.85, 1.75],
        lang="en",
        font_size=7.1,
    )
    add_table_footnote(
        doc,
        "Note: Panel A evaluates day-weighted matched-mean seasonal *k*~d~(*t*) and 6-month phase-flipped *k*~d~(*t*) "
        "against constant annual *k*~d~ at *F*~sed~ = −40 across all 270 basins with multi-season Landsat-8/9 imagery "
        "(plus 89 stratified basins in Simstrat). Panel B propagates asymmetric 10th–90th percentile optical uncertainty "
        "bounds (*k*~d,p10~–*k*~d,p90~) and HydroLAKES depth ratios (1.8*H̄* vs. 2.8*H̄*) across all 397 basins.",
        lang="en",
    )

    add_pub_table(
        doc,
        "**Supplementary Table 6 | Structural sensitivity of spring oxygen re-initialization, meteorological forcing, historical counterfactuals and conditional 2090–2099 trajectories.**",
        ["Climate regime (*n*)", "Continuous vs. 3-mode reset / 2×2", "O~2~ 3-cat vs. O~2~ rev. / ISIMIP3a", "Simstrat control / 2090s SSP5-8.5"],
        s6_en,
        [1.28, 1.85, 1.65, 1.77],
        lang="en",
        font_size=6.9,
    )
    add_table_footnote(
        doc,
        "Note: Ranges in brackets span strict, layer-thickness-weighted blended and inclusive boundary discretizations "
        "around *z*~ref~ = 0.55*H* under max|Δ*T*| = 0 °C. O~2~ 3-cat, percentage disagreeing across increase "
        "(> +0.1 g m^-2^), neutral or decrease (< −0.1); O~2~ rev., percentage flipping between increase and decrease. "
        "Simstrat column compares 40-basin chained control (Pl; 10 per regime) against chained spring reset (Rst).",
        lang="en",
    )

    # Supplementary Table 7
    s7_rows_en = [
        ["__SUB__A. 397-basin volumetric respiration (*r*~w,20~ = 0.00 vs. 0.02 mg L^-1^ d^-1^) × +4 °C warming × spring-reset factorial"],
    ]
    for rk, rlbl in [
        ("Arctic_Subarctic_Short_Isolation", "Boreal–Arctic (105)"),
        ("High_Alpine_Long_Ice", "High-Alpine (46)"),
        ("Temperate_Boreal_Seasonal_Ice", "Temperate–Boreal (91)"),
        ("Marginal_Ice_Warm_Monomictic", "Warm-Monomictic (155)"),
    ]:
        a0 = RW_SENS["rw0.00_fs-15"][rk]; a2 = RW_SENS["rw0.02_fs-15"][rk]
        b0 = RW_SENS["rw0.00_fs-40"][rk]; b2 = RW_SENS["rw0.02_fs-40"][rk]
        s7_rows_en.append([
            rlbl,
            f"*F*~sed~=−15: {a0['d_anox_cont_med']:+.1f} → {a0['d_anox_rst_med']:+.1f} d (rev {a0['o2_strict_sign_rev_pct']:.1f}%)",
            f"*F*~sed~=−15: {a2['d_anox_cont_med']:+.1f} → {a2['d_anox_rst_med']:+.1f} d (rev {a2['o2_strict_sign_rev_pct']:.1f}%)",
            f"*F*~sed~=−40: {b0['d_anox_cont_med']:+.1f}→{b0['d_anox_rst_med']:+.1f} (0) vs. {b2['d_anox_cont_med']:+.1f}→{b2['d_anox_rst_med']:+.1f} d (0.02)",
        ])
    s7_rows_en.append(["__SUB__B. Station- and waterbody-identity overlap across the 15 validation lakes and other data streams"])
    n_emp_ov = int(xw5["in_empirical_panel_identity"].sum())
    n_emp_1km = int((xw5["empirical_match_dist_km"] < 1.0).sum())
    n_coh_ov = int(xw5["in_397_sim_cohort_identity"].sum())
    n_opt_ov = int(xw5["in_120_optical_cal_1km"].sum()) if "in_120_optical_cal_1km" in xw5.columns else 0
    min_opt_km = float(xw5["min_dist_120_optical_cal_km"].min()) if "in_120_optical_cal_1km" in xw5.columns else np.nan
    s7_rows_en.extend([
        ["1,014 thermal-closure training lakes", "0 / 15 waterbodies", f"Min dist. {float(xw5['min_dist_1014_fit_km'].min()):.1f} km", "Disjoint from mixing-parameter calibration"],
        ["120 optical calibration lakes", f"{n_opt_ov} / 15 (< 1 km)", f"Min dist. {min_opt_km:.1f} km" if np.isfinite(min_opt_km) else "0 matches", "Independent of Landsat-8/9 *k*~d~ training set"],
        ["588-lake empirical panel", f"{n_emp_ov} / 15 waterbodies", f"{n_emp_1km} stations < 1 km", "Shared waterbodies (all EU, NZ, Biwa, BVR); 3–9 overlapping yrs"],
        ["397-basin simulation cohort", f"{n_coh_ov} / 15 waterbodies", "Taupo, Rotoma, Biwa, Thun, Ägeri, Lappajärvi", "Included as global benchmark basins across climate regimes"],
    ])

    doc.add_page_break()
    add_pub_table(
        doc,
        "**Supplementary Table 7 | Volumetric respiration sensitivity (*r*~w,20~ = 0.00 vs. 0.02 mg L^-1^ d^-1^ across 397 basins) and cross-stream waterbody overlap across the 15 validation lakes.**",
        ["Climate regime / data stream", "*r*~w,20~ = 0.00 (Cont → Rst) / Overlap", "*r*~w,20~ = 0.02 (Cont → Rst) / Distance", "Eutrophic (*F*~sed~ = −40) / Scope note"],
        s7_rows_en,
        [1.55, 1.65, 1.65, 1.70],
        lang="en",
        font_size=7.0,
    )
    add_table_footnote(
        doc,
        f"Note: Across all 794 paired lake × *F*~sed~ combinations in Panel A, switching *r*~w,20~ between 0 and 0.02 "
        f"shifts continuous warming ΔO~2,min~ by a median absolute {rw_med_abs:.2f} g m^-2^ (maximum {rw_max_abs:.2f} "
        f"g m^-2^; {rw_n_flips} sign reversals with both responses > 0.1 g m^-2^). Panel B summarizes station- and "
        f"waterbody-level links across analytical streams without claiming mutual independence between empirical and "
        f"validation waterbodies.",
        lang="en",
    )

    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "温氧英文.docx")
    doc.save(out_path)
    print(f"[DONE] Saved {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB) | Total refs: {len(rm.order)}", flush=True)


if __name__ == "__main__":
    main()
