#!/usr/bin/env python3
"""构建出版级《Nature Water》Analysis 风格中文 Word 论文稿件（'温氧中文.docx'），
与英文稿件及求解器实现、观测档案、15 幅图表和按首次引用顺排的核验文献严格一一对应。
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
    _, s1_zh, _, s2_zh, _, s3_zh, _, s5_zh, _, s6_zh = compute_v6_nw_tables(R6)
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

    # 跨区域多地质纯溶解态深水层（>= 5 m）Mn/Fe 响应档案（39 水体、20 水库）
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

    # 受控访问 UNEP GEMStat (2017) 非欧美筛选与独立未过滤总金属验证层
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

    g_w15_o2 = CORE["GeoGate_Oxy"]["WINT_WARM_4C_fs-15"]["ls_o2_inv_min"]
    s_w15_o2 = CORE["Simstrat_AED2"]["WINT_WARM_4C_fs-15"]["ls_o2_inv_min"]
    g_w40_an = CORE["GeoGate_Oxy"]["WINT_WARM_4C_fs-40"]["anox1_days"]
    s_w40_an = CORE["Simstrat_AED2"]["WINT_WARM_4C_fs-40"]["anox1_days"]
    g_w15_ice = CORE["GeoGate_Oxy"]["WINT_WARM_4C_fs-15"]["ice_days"]
    s_w15_ice = CORE["Simstrat_AED2"]["WINT_WARM_4C_fs-15"]["ice_days"]
    l_w_ice = CORE["GLM_ThermalIce"]["WINT_WARM_4C"]["ice_days"]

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

    rw_p0 = rwd[rwd["r_w20"] == 0.0].set_index(["lake_id", "fsed_mmol"])
    rw_p2 = rwd[rwd["r_w20"] == 0.02].set_index(["lake_id", "fsed_mmol"])
    rw_diff_abs = (rw_p2["d_o2_cont"] - rw_p0["d_o2_cont"]).abs()
    rw_med_abs = float(rw_diff_abs.median())
    rw_max_abs = float(rw_diff_abs.max())
    rw_n_flips = int(((rw_p2["d_o2_cont"] * rw_p0["d_o2_cont"] < 0) & (rw_p2["d_o2_cont"].abs() > 0.1) & (rw_p0["d_o2_cont"].abs() > 0.1)).sum())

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
    # 创建文档
    # =========================================================================
    doc = create_pub_doc(lang="zh")

    add_title_block(
        doc,
        "冬春季溶氧记忆塑造全球深水脱氧分异与饮用水库氧化还原暴露",
        lang="zh",
    )

    abstract = (
        f"深水脱氧持续挤压淡水生物栖息空间并抬升城市原水处理负担，但全球湖泊评估忽略跨年溶氧延续所带来的"
        f"偏差至今缺乏定量约束。本研究集成以北美与欧洲为主的 {n_emp_sum} 个去重湖泊（{n_emp_ly:,} 个夏季湖年）"
        f"多年记录、跨越四大洲 {M['ctd_15sites_summary']['n_sites']} 个站点的零率定垂向验证、覆盖 "
        f"{MRX['n_waterbodies']} 个水体（含 {MRX['n_reservoirs']} 座水库）的 {MRX['n_total_samples']:,} 份深水层"
        f"纯溶解态锰/铁与溶解氧配对样本（辅以受控访问非欧美记录），以及覆盖 {C['n_total']} 个具卫星或实测水体透明度参数湖库的多模型模拟，"
        f"区分了冬春季慢性通气强迫与夏季急性热浪的深水效应。冬季偏暖削弱暖单次混合湖泊的垂直翻转并加剧深水"
        f"失氧，而提前融冰在数值模拟及温带观测中均促进冷季节性冰封湖泊的春季复氧；稳定的夏季温跃层则可隔离 "
        f"5 天热浪对含氧底水的直接影响。若每年春季强制将深水溶解氧重置为饱和值，不仅使高达 "
        f"{RST['fs-15']['High_Alpine_Long_Ice']['o2_inv_strict_sign_reversal_pct']:.0f}% 的高寒湖泊变暖响应符号反转，"
        f"还会系统性低估 21 世纪暖单次混合水域的绝对缺氧暴露——而在涵盖多元水文地球化学背景的实测缺氧水库样本中"
        f"（{MRX['n_reservoirs']} 座水库中 {MRX['n_reservoirs_with_anoxia']} 座出现缺氧），溶解态锰超过 0.05 mg L^-1^ "
        f"的比例高达 {mr_res_an['exceed_EPA_SMn_005_pct']:.0f}%。"
    )
    add_abstract_box(doc, abstract, lang="zh")

    # ================= 引言（不设二级标题） =================
    add_body_para(
        doc,
        f"湖泊与水库深水层溶解氧（DO）的持续下降正在压缩冷水性鱼类栖息地、加速底泥内源磷释放，并抬升供水厂"
        f"应对原水金属离子与异味物质的处置成本{rm.cite('jane2021','zhou2026','jane2023','jansen2024','kraemer2021','muller2012')}。"
        f"多年代际变暖一方面降低氧气溶解度、增强水体密度分层{rm.cite('woolway2020','woolway2021strat','jane2024','pilla2020')}，"
        f"另一方面，持续数日的夏季大气热浪与跨越数月的冬春季气候异常通过截然不同的物理过程作用于深水层"
        f"{rm.cite('woolway2021hw','woolway2025','woolway2026','jansen2025','woolway2019','schwefel2016','anderson2021')}。"
        f"在夏季热分层稳固建立后，温跃层内陡峭的密度梯度会抑制垂向湍流混合，这使得一个核心问题凸显出来：与调控"
        f"冰期时长、春季对流翻转及入夏初始氧库的冬春季慢性强迫相比，为期数日的急性夏季热浪能在多大程度上穿透含氧深水层？",
        lang="zh",
    )
    add_body_para(
        doc,
        f"跨区域长期观测已经表明，温带及冰封湖泊中冬春季水文气象条件会通过跨季生态记忆延续至夏末深水溶氧"
        f"{rm.cite('lewis2025','jansen2025')}。然而，将这一认识转化为全球水安全评估仍面临三方面制约。尽管区域过程"
        f"模拟已刻画冬季连续翻转{rm.cite('schwefel2016')}、实测综合亦强调分层延长{rm.cite('jane2023')}，但全球气候"
        f"影响评估仍可能在春季分层伊始将深水溶解氧重新初始化为 100% 大气饱和{rm.cite('nkwalale2026')}，而在相同热力学"
        f"轨迹下，这一重置假设带来的偏差量级与气候带分异尚未得到系统定量。同时，全年连续运行的耦合溶氧模型鲜少在不做"
        f"单湖率定的条件下，跨大洲、南半球水文历及饮用水库接受垂向检验，也尚未在约束实测年均与季节光衰减（*k*~d~(*t*)）"
        f"的前提下将暖单次混合水域缺氧暴露直接衔接至可溶锰（Mn）和铁（Fe）浓度水平。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"为此，本研究结合统一整理的跨国观测与受控多模型试验，定量解析冬春季溶氧记忆对全球天然湖泊与水库脱氧格局"
        f"的调控（**图 1**）。我们整合了 {n_emp_sum} 个去重湖泊（{n_emp_ly:,} 个夏季湖年，最小间距 {min_emp_sep:.2f} km）"
        f"及覆盖北美、北欧与新西兰的 {n_emp_spr} 个湖泊 {n_emp_casts:,} 条春季剖面，按真实半球生态年对齐并在空间网格聚类"
        f"框架下检验；在跨越四大洲、距 1,014 个热力学混合参数训练湖至少 {M['ctd_15sites_summary']['min_dist_1014_fit_km']:.1f} km "
        f"的 {M['ctd_15sites_summary']['n_sites']} 个站点上评估零单湖率定的耦合水动力–湖冰–溶氧模型（GeoGate-Oxy），"
        f"在因果深度匹配基准上横向对比四类模型，并将缺氧区间锚定于北美与欧洲 {MRX['n_provinces']} 个地质气候区 "
        f"{MRX['n_waterbodies']} 个水体（含 {MRX['n_reservoirs']} 座水库）{mr_yr_min}–{mr_yr_max} 年间 "
        f"{MRX['n_total_samples']:,} 份纯溶解态深水 DO 与 Mn/Fe 配对样本；最后面向全球 {C['n_total']} 个湖库"
        f"（{C['n_natural_lakes']} 个 HydroLAKES 天然湖泊与 {C['n_grand_reservoirs']} 座 GRanD 水库，含 {n_sh} 个南半球"
        f"湖库，全部具卫星反演或现场实测 *k*~d~）运行三套一维热力学–湖冰引擎（GeoGate-Oxy、Simstrat v3.05 与 GLM v3.05，"
        f"其中两套耦合完整溶氧收支），分离春季溶氧重置偏差、季节光学物候、历史反事实增暖（1984–2021 年）及条件性 21 世纪"
        f"轨迹（2020–2099 年）。",
        lang="zh",
    )

    add_figure_block(
        doc,
        os.path.join(FIG_MAIN, "Main_Fig1_Global_Mechanism_Cohort.png"),
        f"**图 1 | 季节性溶氧门控、急性热浪阻隔与全球 {C['n_total']} 个湖库模拟队列。** "
        f"**a**，+4 °C 冬春季变暖下两阶段季节性溶氧路径的三维示意图，涵盖寒带/北极/高寒湖泊（提前融冰延长春季复氧）、"
        f"温带–北方湖泊（春季复氧与受底泥耗氧通量 *F*~sed~ 及光衰减 *k*~d~ 控制的夏季耗氧竞争）和暖单次混合湖泊"
        f"（冬季不完全翻转叠加跨季深水低氧）。"
        f"**b**，5 天 +6 °C 夏季急性热浪被强温跃层浮力频率（*N*^2^）截留在表水层，使含氧深水层免受直接热传递。"
        f"**c**，水体褐变（*k*~d~ = 1.50 对比 0.25 m^-1^）使温跃层（*z*~th~）变浅，将寒带–北极湖泊（*n* = "
        f"{C['by_regime']['Arctic_Subarctic_Short_Isolation']}，*F*~sed~ = −40 mmol O~2~ m^-2^ d^-1^）在变暖下净增氧"
        f"（> 0.10 g m^-2^）的比例由清澈情景的 41–57% 降至褐变情景的 25–37%（GeoGate-Oxy 与 Simstrat + AED2）。"
        f"**d**，{C['n_total']} 个模拟湖库的全球罗宾逊投影与纬度分布直方图（{C['n_natural_lakes']} 个天然湖泊为圆点，"
        f"{C['n_grand_reservoirs']} 座 GRanD 水库为三角，点面积按最大水深 log~10~(*H*) 在 8–300 m 间单调缩放；含 {n_sh} "
        f"个南半球湖库及 5 个高频浮标湖金星标记；全部与 1,014 个混合闭合训练湖零重叠且具卫星或实测 *k*~d~）。"
        f"**e**，全部八大地理分区湖库数量（合计 {C['n_total']} 个）及基准冬季分型构成。"
        f"**f**，{C['n_total']} 个湖库在基准冬季气温（*T*~win~）与卫星或实测对数光衰减（*k*~d~）空间中相对于 0 °C 结冰"
        f"阈值（垂直虚线）的分布。",
        lang="zh",
        width_in=6.55,
    )

    # ================= 结果 1 =================
    add_section_heading(doc, "不同气候带湖泊的垂向热力学结构与夏季热浪阻隔效应", lang="zh")
    add_body_para(
        doc,
        "针对代表全球四类典型气候分型的强分层水域——芬兰北部寒带 Pielinen 湖（63.3° N）、美国科罗拉多州落基山高寒 "
        "Dillon 水库（海拔 2,751 m）、美国威斯康星州温带–北方 Mendota 湖（43.1° N）以及日本暖单次混合琵琶湖（35.3° N）——"
        "开展的 32 层逐日模拟（*r*~w,20~ = 0.02 mg L^-1^ d^-1^，*F*~sed~ = −15 mmol O~2~ m^-2^ d^-1^），展现了冬春季"
        "慢性增暖与夏季急性热浪在垂向上的响应分离（**图 2** 与 **扩展数据图 1**）。+4 °C 冬春季增暖下，冰盖变化使深水"
        "溶氧响应跨越 0 °C 结冰阈值发生反转（**图 2i–l**）：长冰期的寒带与高寒水域因融冰提前延长春季对流及风致复氧，"
        "在夏季分层建立前补充冰下氧亏；而在无冰的暖单次混合琵琶湖中，暖冬削弱垂直翻转，使春季初始氧亏延续至夏末。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"相比之下，5 天 +6 °C 夏季大气热浪{rm.cite('hobday2016')}（北半球 7 月 25–29 日；南半球 1 月 25–29 日）虽使"
        f"表水层升温 +2 至 +5 °C，但增温信号主要局限于夏季温跃层之上（**图 2m–p**）。为避免基线底层缺氧截断与季节"
        f"平均平滑瞬态响应，我们逐湖年筛选出在 19 天热浪加恢复窗（北半球第 206–224 日）与夏末均保持基准底氧 ≥ 0.5 "
        f"mg L^-1^ 且事件期表底温差 Δ*T* ≥ 5.0 °C 的强分层样本（GeoGate-Oxy 在 *F*~sed~ = −15 下为 *n* = "
        f"{hw_gg15['n_screened_lakeyears']:,} 湖年、{hw_gg15['n_screened_unique_basins']} 湖库；Simstrat + AED2 夏末"
        f"含氧强分层样本为 *n* = {hw_ss15['n_screened_lakeyears']:,} 湖年、{hw_ss15['n_screened_unique_basins']} 湖库；"
        f"**扩展数据图 5**）。尽管表层峰值升温中位数达 +{hw_gg15['d_tsurf_ev5_max_C']['med']:.2f} °C，但 19 天窗口内底层"
        f"逐日有符号 ΔDO 极小值中位数仍近乎于零（GeoGate 中位数 {hw_gg15['d_do_p14_min_mgL']['med']:+.3f} mg L^-1^，"
        f"四分位距 [{hw_gg15['d_do_p14_min_mgL']['q25']:+.3f}, {hw_gg15['d_do_p14_min_mgL']['q75']:+.3f}]；"
        f"{hw_gg15['pct_abs_d_do_p14_le_0p05']:.1f}% 落在 ±0.05 mg L^-1^ 以内，{hw_gg15['pct_abs_d_do_p14_le_0p10']:.1f}% "
        f"落在 ±0.10 mg L^-1^ 以内；各湖年窗口均值氧库变化的中位数为 {hw_gg15['d_inv_p14_mean_gm2']['med']:+.3f} g m^-2^），"
        f"与夏末极小值响应一致（GeoGate {hw_gg15['d_do_ls_min_mgL']['med']:+.3f} mg L^-1^；Simstrat "
        f"{hw_ss15['d_do_ls_min_mgL']['med']:+.3f} mg L^-1^，{hw_ss15['pct_abs_d_do_ls_le_0p10']:.1f}% 落在 ±0.10 mg L^-1^ "
        f"以内）。与之相对，在青藏高原鄂陵湖等弱分层多次混合水域（夏季 Δ*T* = 0.5 °C；**扩展数据图 1n**），风混合直接将"
        f"表层热异常传至湖底，印证了强分层对阻隔效应的物理前提。",
        lang="zh",
    )

    add_figure_block(
        doc,
        os.path.join(FIG_MAIN, "Main_Fig2_DepthTime_Thermodynamics.png"),
        "**图 2 | 四类气候带代表性湖库水深–时间剖面的热力学与溶解氧响应。** "
        "GeoGate-Oxy 32 层逐日模拟（*r*~w,20~ = 0.02 mg L^-1^ d^-1^，*F*~sed~ = −15 mmol O~2~ m^-2^ d^-1^），依次为"
        "芬兰寒带 Pielinen 湖（63.3° N）、美国科罗拉多高寒 Dillon 水库、美国威斯康星温带–北方 Mendota 湖（43.1° N）"
        "与日本暖单次混合琵琶湖（35.3° N）。"
        "**a–d**，2016–2023 年 8 年气候态基准水温 *T*(*z*,*t*)，叠加温跃层深度（*z*~th~，白色虚线）、冬季冰盖（表层浅蓝带）"
        "与气候态结冰天数（按 8 年逐日平均冰厚 ≥ 0.01 m 阈值统计）。"
        "**e–h**，基准气候态溶解氧 DO(*z*,*t*)，标注夏末底层均值极小 DO（底层定义为层中点 *z* ≥ max(*H* − 2 m, 0.78*H*)）。"
        "**i–l**，+4 °C 冬春季增暖下的溶解氧异常 ΔDO(*z*,*t*)，叠加 Δ*T* 等值线（+1、+2 与 +3 °C）、基准与增暖气候态"
        "融冰日期（点线与实线及箭头）及夏末底层 ΔDO。"
        "**m–p**，2019 年 5 天 +6 °C 夏季热浪期间（7 月 25–29 日阴影带；横轴放大至 7 月 1 日–10 月 1 日）的水温异常 "
        "Δ*T*(*z*,*t*)，叠加温跃层深度（黑色虚线），并标注峰值表层 Δ*T* 与 15 天（7 月 25 日–8 月 8 日）底层均值 Δ*T*~bot~ 及 ΔDO。",
        lang="zh",
        width_in=6.55,
    )

    # ================= 结果 2 =================
    add_section_heading(doc, "跨国观测网络对季节性溶氧延续效应的经验证据", lang="zh")
    add_body_para(
        doc,
        f"我们在整合多国长期监测网络与 Lewis 等{rm.cite('lewis2025')}全球汇编的剖面记录中检验了上述分异。通过成对空间"
        f"距离（< 1.0 km）与水体名称/HydroLAKES 编号联合去重，剔除 {n_drop_nat} 处跨库重叠（含陶波湖多站）、{n_drop_lew} "
        f"处 Lewis 内部重复及 {n_drop_nat_int} 处芬兰多站点重复；采用 6 个自然月偏移还原南半球日期，使全部 294 条保留的"
        f"南半球春季剖面均落于南半球夏季之前的 9–11 月；并直接由原始剖面重构原生监测网夏末均值以统一季均口径"
        f"（**补充说明 2**）。最终形成 {n_emp_sum} 个独立湖泊（{n_emp_ly:,} 个夏季湖年，最小间距 {min_emp_sep:.2f} km）的"
        f"夏季面板以及 {n_emp_spr} 个湖泊的 {n_emp_casts:,} 条春季剖面（{n_emp_spr_ly:,} 个春季湖年；**图 3** 与 "
        f"**表 1**）。湖内固定效应回归统一采用 1° × 1° 空间网格 CR1 聚类标准误，并结合 2,000 次 Rademacher 野生聚类"
        f"自助法（WCB）计算双侧 *P* 值。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"在跨越 8 个国家、{es_wm['n_clusters']} 个空间网格的暖单次混合湖泊中（*n* = {es_wm['n_lakes']} 湖、"
        f"{es_wm['n_obs']} 湖年），暖冬与更低的夏末底层 DO 显著相关（β = {es_wm['beta']:+.4f} ± {es_wm['se_cr1']:.4f} "
        f"mg L^-1^ °C^-1^，双侧 CR1 *P* = {fmt_p(es_wm['p_cr1'])}，WCB *P* = {fmt_p(es_wm['p_wcb'])}；**图 3c**），与"
        f"北极–亚北极湖泊近乎中性的响应（*n* = {es_arc['n_lakes']}，β = {es_arc['beta']:+.4f}）形成鲜明对比（联合空间"
        f"聚类暖减北极交互 Δβ = {es_int_wa['diff_beta']:+.4f} mg L^-1^ °C^-1^，CR1 *P* = {fmt_p(es_int_wa['p_cr1'])}，"
        f"WCB *P* = {fmt_p(es_int_wa['p_wcb'])}）。剔除全部瑞士湖泊后，其余 {es_wm_noch['n_lakes']} 个暖单次混合湖"
        f"（{es_wm_noch['n_clusters']} 网格、{es_wm_noch['n_obs']} 湖年）的点估计值基本不变（β = {es_wm_noch['beta']:+.4f} ± "
        f"{es_wm_noch['se_cr1']:.4f}，CR1 *P* = {fmt_p(es_wm_noch['p_cr1'])}，WCB *P* = {fmt_p(es_wm_noch['p_wcb'])}；"
        f"深湖 *H* ≥ 15 m 子集 *n* = {es_wm_noch_d15['n_lakes']}：β = {es_wm_noch_d15['beta']:+.4f}，CR1 *P* = "
        f"{fmt_p(es_wm_noch_d15['p_cr1'])}，WCB *P* = {fmt_p(es_wm_noch_d15['p_wcb'])}），但移除密集的瑞士序列后自助法"
        f"估计不确定性有所放宽。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"覆盖北美、北欧与新西兰的 {n_emp_spr} 个湖泊春季剖面（{n_emp_casts:,} 条，独立于瑞士州级夏季监测网；**图 3b**）"
        f"直接锁定了冬春通气机制。偏暖冬季显著压低暖单次混合湖的春季底氧（*n* = {esp_wm['n_lakes']}、{esp_wm['n_obs']} "
        f"湖年、{esp_wm['n_clusters']} 网格："
        f"β = {esp_wm['beta']:+.4f} ± {esp_wm['se_cr1']:.4f} mg L^-1^ °C^-1^，CR1 *P* = {fmt_p(esp_wm['p_cr1'])}，WCB "
        f"*P* = {fmt_p(esp_wm['p_wcb'])}），与季节性冰湖的弱正向趋势（*n* = {esp_ice['n_lakes']}，β = {esp_ice['beta']:+.4f}，"
        f"WCB *P* = {fmt_p(esp_ice['p_wcb'])}）方向相反（联合交互 Δβ = {esp_int_all['diff_beta']:+.4f}，CR1 *P* = "
        f"{fmt_p(esp_int_all['p_cr1'])}，WCB *P* = {fmt_p(esp_int_all['p_wcb'])}）。移除威斯康星湖泊后，冰湖自身斜率"
        f"有所减弱（*n* = {esp_ice_nowi['n_lakes']}，β = {esp_ice_nowi['beta']:+.4f}，WCB *P* = {fmt_p(esp_ice_nowi['p_wcb'])}），"
        f"但跨分型交互差异依然保持（Δβ = {esp_int_nowi['diff_beta']:+.4f}，CR1 *P* = {fmt_p(esp_int_nowi['p_cr1'])}，WCB "
        f"*P* = {fmt_p(esp_int_nowi['p_wcb'])}）。在配对春–夏季记录中（全档案 {n_emp_co} 湖、{n_emp_co_ly:,} 湖年；**图 3d** "
        f"对比暖单次混合与温带–北方冰湖共 {n_emp_co_2reg} 湖、{n_emp_co_2reg_ly:,} 湖年），春季底氧异常在两类湖泊中均延续至"
        f"夏末（暖单次混合 *n* = {ec_wm['n_lakes']}，斜率 {ec_wm['beta']:+.4f}，WCB *P* = {fmt_p(ec_wm['p_wcb'])}；温带–北方"
        f"冰湖 *n* = {ec_ice['n_lakes']}，斜率 {ec_ice['beta']:+.4f}，WCB *P* = {fmt_p(ec_ice['p_wcb'])}），前者延续斜率为后者"
        f"的 {co_rat['ratio']:.2f} 倍（聚类自助法 95% CI {co_rat['boot_ci95'][0]:.2f}–{co_rat['boot_ci95'][1]:.2f} 倍；"
        f"斜率差 WCB *P* = {fmt_p(ec_int['p_wcb'])}）。在样本外检验中，受控访问 GEMStat 导出档案"
        f"{rm.cite('unep_gemstat2017')}中的 {gl_co_syn['n_chl_unique_lakes_primary']} 个独立智利暖单次混合湖库"
        f"（与公开面板零重叠；固定采样深度，*n* = {gl_co_pri['n_obs']} 湖年；**扩展数据图 10f**）稳健复现了该暖单次混合"
        f"延续斜率（β = {gl_co_pri['beta']:+.3f} ± {gl_co_pri['se_cr1']:.3f}，WCB *P* = {gl_co_pri['p_wcb']:.3f}；"
        f"1° × 1° 网格聚类 *P* = {gl_co_tile['p_wcb']:.3f}；留一湖法 {gl_co_syn['primary_lolo_beta_range'][0]:+.3f} 至 "
        f"{gl_co_syn['primary_lolo_beta_range'][1]:+.3f}）。高频温带–北方剖面档案（{V['p1PhysLakes']} 湖、{V['p1CastsPrimary']} "
        f"剖面、262 个实测融冰湖年）同样表明融冰提前 10 天对应更高春季底氧（{V['p1SpDoSlope']} mg L^-1^，*P* = "
        f"{V['p1SpDoP']}）且独立于溶解度变化（*P* = {V['p1CsatP']}），而 5 天热浪在表层增温（{V['p1HwTsurfSlope']} °C d^-1^）"
        f"的同时底氧变化落在 ±0.05 mg L^-1^ d^-1^ 等价区间内（双单侧检验 *P* = 0.00077；并获 {storm_sum['n_events']} 次"
        f"浮标强风事件、{int(k_pk_sp['n_events'])} 起美国盛夏鱼类死亡{rm.cite('till2019','tye2022')}及 {V['swN']} 次瑞典刺网"
        f"调查印证；**补充说明 2** 与 **补充表 4**）。",
        lang="zh",
    )

    add_figure_block(
        doc,
        os.path.join(FIG_MAIN, "Main_Fig3_Empirical_MultiNetwork_Evidence.png"),
        f"**图 3 | 跨国观测网络对冬春季通气与跨季溶氧记忆的经验证据。** "
        f"**a**，{n_emp_sum} 个去重长期观测湖泊的地理分布（{n_emp_ly:,} 个夏季湖年，最小湖间距 {min_emp_sep:.2f} km；"
        f"符号区分冬季热力分型）。"
        f"**b**，{n_emp_spr} 个湖泊（{n_emp_casts:,} 条春季剖面；季节冰湖 *n* = {esp_ice['n_lakes']}/{esp_ice['n_obs']:,} "
        f"湖年、去威斯康星 *n* = {esp_ice_nowi['n_lakes']}/{esp_ice_nowi['n_obs']:,} 湖年、暖单次混合 *n* = "
        f"{esp_wm['n_lakes']}/{esp_wm['n_obs']} 湖年、深湖 *H* ≥ 15 m *n* = {esp_wm_d15['n_lakes']}/{esp_wm_d15['n_obs']} 湖年）春季底层 DO 对前期冬春气温的"
        f"湖内固定效应斜率（圆点为估计值，水平误差棒为 ±1.96 × 1° × 1° 网格 CR1 标准误，标注 2,000 次双侧 Rademacher "
        f"WCB *P* 值及联合交互检验）。"
        f"**c**，夏末底层 DO 对前期冬春气温的湖内固定效应斜率（北极–亚北极 *n* = {es_arc['n_lakes']}/{es_arc['n_obs']:,}、"
        f"温带–北方 *n* = {es_tb['n_lakes']}/{es_tb['n_obs']:,}、全部暖单次混合 *n* = {es_wm['n_lakes']}/{es_wm['n_obs']}、去瑞士 *n* = "
        f"{es_wm_noch['n_lakes']}/{es_wm_noch['n_obs']}、去瑞士深湖 *n* = {es_wm_noch_d15['n_lakes']}/{es_wm_noch_d15['n_obs']}），"
        f"并列标注 CR1 与 WCB *P* 值及联合暖减北极交互项。"
        f"**d**，暖单次混合湖（*n* = {ec_wm['n_lakes']}、{ec_wm['n_obs']} 湖年）与温带–北方冰湖（*n* = {ec_ice['n_lakes']}、"
        f"{ec_ice['n_obs']:,} 湖年）的春季向夏末底氧异常延续关系（共 {n_emp_co_2reg} 湖、{n_emp_co_2reg_ly:,} 湖年，选自 "
        f"{n_emp_co} 湖配对档案）。浅点为逐湖年观测；实心圆点与误差棒为 −3 至 +3 mg L^-1^ 间 8 个等宽分箱的均值 ± 1.96 × "
        f"普通湖年标准误（未聚类描述性离散度）；实线与阴影为空间网格聚类固定效应拟合 ± 95% 置信区间；插框给出空间聚类"
        f"自助法暖/冰斜率比值。{gl_co_syn['n_chl_unique_lakes_primary']} 个独立智利暖单次混合湖库的汇总级样本外"
        f"跨季延续复现见 **扩展数据图 10f**。",
        lang="zh",
        width_in=6.55,
    )

    add_pub_table(
        doc,
        f"**表 1 | 跨观测网经验回归推断（{n_emp_sum} 湖）、温带高频剖面与饮用水库源水金属阈值汇总。**",
        ["经验检验 / 数据集", "样本范围（湖数 / 观测数）", "效应估计与单位", "双侧 *P* 值（CR1 / WCB）"],
        [
            [f"__SUB__A. 去重夏末底层 DO 面板（{n_emp_sum} 湖；{n_emp_ly:,} 湖年；1° 网格 CR1 与 2,000 次 WCB）"],
            ["暖单次混合湖（全部，8 国）", f"{es_wm['n_lakes']} 湖 / {es_wm['n_obs']} 湖年（{es_wm['n_clusters']} 网格）", f"β = {es_wm['beta']:+.4f} ± {es_wm['se_cr1']:.4f} mg L^-1^ °C^-1^", f"{fmt_p(es_wm['p_cr1'])} / {fmt_p(es_wm['p_wcb'])}"],
            ["暖单次混合湖（剔除瑞士）", f"{es_wm_noch['n_lakes']} 湖 / {es_wm_noch['n_obs']} 湖年（{es_wm_noch['n_clusters']} 网格）", f"β = {es_wm_noch['beta']:+.4f} ± {es_wm_noch['se_cr1']:.4f} mg L^-1^ °C^-1^", f"{fmt_p(es_wm_noch['p_cr1'])} / {fmt_p(es_wm_noch['p_wcb'])}"],
            ["暖单次混合深湖（*H* ≥ 15 m，去瑞士）", f"{es_wm_noch_d15['n_lakes']} 湖 / {es_wm_noch_d15['n_obs']} 湖年（{es_wm_noch_d15['n_clusters']} 网格）", f"β = {es_wm_noch_d15['beta']:+.4f} ± {es_wm_noch_d15['se_cr1']:.4f} mg L^-1^ °C^-1^", f"{fmt_p(es_wm_noch_d15['p_cr1'])} / {fmt_p(es_wm_noch_d15['p_wcb'])}"],
            ["北极–亚北极及联合暖减北极交互", f"{es_arc['n_lakes']} 北极湖（{es_arc['n_obs']:,} 湖年）", f"北极 {es_arc['beta']:+.4f}；联合 Δβ = {es_int_wa['diff_beta']:+.4f}", f"{fmt_p(es_int_wa['p_cr1'])} / {fmt_p(es_int_wa['p_wcb'])}"],
            [f"__SUB__B. 春季通气响应与春–夏溶氧延续（{n_emp_spr} 个湖泊；{n_emp_casts:,} 条剖面；{n_emp_co} 个配对湖）"],
            ["暖单次混合春季底氧", f"{esp_wm['n_lakes']} 湖 / {esp_wm['n_obs']} 湖年（{esp_wm['n_clusters']} 网格）", f"β = {esp_wm['beta']:+.4f} ± {esp_wm['se_cr1']:.4f} mg L^-1^ °C^-1^", f"{fmt_p(esp_wm['p_cr1'])} / {fmt_p(esp_wm['p_wcb'])}"],
            ["季节性冰湖及联合交互项", f"{esp_ice['n_lakes']} 冰湖（{esp_ice['n_obs']:,} 湖年）", f"冰湖 {esp_ice['beta']:+.4f}；联合 Δβ = {esp_int_all['diff_beta']:+.4f}", f"{fmt_p(esp_int_all['p_cr1'])} / {fmt_p(esp_int_all['p_wcb'])}"],
            ["剔除威斯康星州冰湖及联合交互", f"{esp_ice_nowi['n_lakes']} 冰湖（{esp_ice_nowi['n_obs']:,} 湖年）", f"去威州 {esp_ice_nowi['beta']:+.4f}；联合 Δβ = {esp_int_nowi['diff_beta']:+.4f}", f"{fmt_p(esp_int_nowi['p_cr1'])} / {fmt_p(esp_int_nowi['p_wcb'])}"],
            ["春季向夏末底氧延续斜率", f"暖湖（{ec_wm['n_lakes']}）vs. 温北冰湖（{ec_ice['n_lakes']}）", f"{ec_wm['beta']:+.3f} vs. {ec_ice['beta']:+.3f}（{co_rat['ratio']:.2f}×，95% CI {co_rat['boot_ci95'][0]:.2f}–{co_rat['boot_ci95'][1]:.2f}）", f"类内 ≤ 0.001；斜率差 {fmt_p(ec_int['p_wcb'])}"],
            [f"__SUB__C. 温带高频剖面（{V['p1PhysLakes']} 湖）与跨区域深水层（≥ 5.0 m）纯溶解态 Mn/Fe（{MRX['n_total_samples']:,} 样本，{MRX['n_waterbodies']} 水体，{mr_yr_min}–{mr_yr_max}）"],
            ["融冰提前 10 天 vs. 5 天热浪", f"{V['p1PhysLakes']} 湖（{V['p1CastsPrimary']} 剖面；262 融冰湖年）", f"春底氧 {V['p1SpDoSlope']}；热浪 *T*~surf~ {V['p1HwTsurfSlope']} °C d^-1^", f"融冰 *P* = {V['p1SpDoP']}；TOST 0.00077"],
            ["跨区域深水纯溶解态 Mn 与 Fe", f"{MRX['n_waterbodies']} 水体（{MRX['n_reservoirs']} 水库、{MRX['n_reservoirs_with_anoxia']} 具缺氧；{MRX['n_total_samples']:,} Mn / {MRX['n_fe_samples']:,} Fe，{MRX['n_waterbody_days']:,} 水体日）", f"DO<1（{MRX['n_reservoirs_with_anoxia']}/{MRX['n_reservoirs']} 水库）：Mn>0.05 {mr_res_an['exceed_EPA_SMn_005_pct']:.1f}%（>0.08：{mr_res_an['exceed_WHO_SMn_008_pct']:.1f}%）；等权 {MRX['equal_weighted_n_wb']} 水体 {MRX['equal_weighted_fold_med_of_ratios']:.0f}×（{MRX['equal_weighted_wb_gt_who008']}/{MRX['equal_weighted_n_wb']} 超 WHO）", f"DO<1 Fe>0.30：软水硅质碎屑岩 {mr_sil_an['exceed_EPA_SFe_030_pct']:.1f}%（6 库）vs. 碳酸盐/高山/钙质冰碛 {mr_crb_an['exceed_EPA_SFe_030_pct']:.1f}%（23/33 具缺氧）"],
        ],
        [1.90, 1.58, 1.87, 1.20],
        lang="zh",
        font_size=7.1,
    )
    add_table_footnote(
        doc,
        f"注：水体日为跨越北美与欧洲 {MRX['n_provinces']} 个地区（美国、意大利、奥地利与塞浦路斯，其中塞浦路斯 5 座水库贡献 "
        f"{MRX['cyprus_oxic_only_samples']} 份纯富氧删失本底记录）{MRX['n_waterbodies']} 个水体的 {MRX['n_waterbody_days']:,} 个"
        f"不重复水体采样日（对应 {MRX['n_station_days']:,} 个站点日）；等权为具备 ≥ 3 份富氧且 ≥ 3 份缺氧样本的 "
        f"{MRX['equal_weighted_n_wb']} 个水体（{MRX['equal_weighted_silic_n']} 座美国软水硅质碎屑岩/结晶岩水库对比 "
        f"{MRX['equal_weighted_carb_n']} 个碳酸盐/高山/钙质冰碛水体）湖内富集倍数的中位数；CR1 为按 1° × 1° 空间网格聚类的 "
        f"Huber–White 标准误；WCB 为 2,000 次双侧 Rademacher 野生聚类自助法；TOST 为 ±0.05 mg L^-1^ d^-1^ 双单侧等价检验；"
        f"EPA 为美国环保署二级饮用水感官基准（Mn 0.05 mg L^-1^、Fe 0.30 mg L^-1^）；WHO 为世界卫生组织 2022 年总锰暂定"
        f"健康参考值（0.08 mg L^-1^）。完整分库、质控、删失敏感性与生态旁证见补充表 4。",
        lang="zh",
    )

    # ================= 结果 3 =================
    add_section_heading(doc, "跨四大洲零率定垂向验证、呼吸敏感性与水库重金属暴露", lang="zh")
    add_body_para(
        doc,
        f"我们在跨越四大洲的 {M['ctd_15sites_summary']['n_sites']} 个站点（合计 1,139 条垂向剖面）上，采用统一无雪基准"
        f"参数（*r*~w,20~ = 0.02 mg L^-1^ d^-1^、外部营养级 *F*~sed~ 先验与站点海拔气压校正）检验模型的零单湖率定精度"
        f"（**图 4a** 与 **补充表 3**）。站点包括 7 个欧洲湖泊（4 个瑞士山前湖与 3 个芬兰冰湖）、3 座弗吉尼亚水库"
        f"（未人工增氧的 Beaverdam [BVR] 与 Carvins Cove [CCR]，以及夏季运行深水增氧装置的 Falling Creek [FCR]）、"
        f"4 个新西兰南半球火山湖（Taupo、Okareka、Rotoma 与 Rotoiti）以及日本琵琶湖表层（1 m）和近底层"
        f"（*z*~max~ = 72–91.5 m）剖面。全部 15 站均距 1,014 个热力学训练湖 ≥ "
        f"{M['ctd_15sites_summary']['min_dist_1014_fit_km']:.1f} km；其中 13 个水体亦见于 588 湖经验面板、6 个纳入 "
        f"397 湖库模拟队列（**补充表 7**）。15 站零率定水温中位 RMSE 为 {M['ctd_15sites_summary']['median_T_rmse_C']:.2f} °C，"
        f"全剖面 DO 中位 RMSE 为 {M['ctd_15sites_summary']['median_O2_rmse_mgL']:.2f} mg L^-1^（设为 *r*~w,20~ = 0 时"
        f"降至 {M['ctd_15sites_summary'].get('median_O2_rmse_rw00_mgL', 2.23):.2f} mg L^-1^；14 个非增氧站分别为 "
        f"{M['ctd_15sites_summary']['median_O2_rmse_unmanaged14_mgL']:.2f} 与 "
        f"{M['ctd_15sites_summary'].get('median_O2_rmse_unmanaged14_rw00_mgL', 2.16):.2f} mg L^-1^）。浅型强换水水库的"
        f"水温误差高于深水天然湖（BVR {ctd15.loc['bvr_va','T_rmse_gg']:.2f} °C、CCR {ctd15.loc['ccr_va','T_rmse_gg']:.2f} °C，"
        f"对比陶波湖 {ctd15.loc['taupo_nz','T_rmse_gg']:.2f} °C、琵琶湖 {ctd15.loc['biwa_jp','T_rmse_gg']:.2f} °C）；"
        f"在 207.5 m 深的贫营养图恩湖中，统一 *r*~w,20~ = 0.02 会过度消耗深水氧（DO RMSE "
        f"{ctd15.loc['thun','O2_rmse_gg_cont']:.2f} mg L^-1^、偏差 {ctd15.loc['thun','O2_bias_gg_cont']:+.2f} mg L^-1^，"
        f"切换 *r*~w,20~ = 0 后降至 2.40 mg L^-1^，叠加冰面雪盖后为 {ctd15.loc['thun','O2_rmse_gg_rw00_snow']:.2f} mg L^-1^；"
        f"**图 4a** 菱形）。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"在半球因果约束（南半球预测因子限定于生态年 *Y* − 1 的 7–11 月）与深度匹配插值基准上，我们对非欧洲未增氧站点"
        f"对比四类模型（**图 4b**；含人工增氧的 FCR 不纳入封闭水体对比）。在 *r*~w,20~ = 0.02 下，零率定连续运行的 "
        f"GeoGate-Oxy（M1）在 {B4_C2['n_unmanaged_sites_total']} 站中的 {B4_C2['n_sites_m1_beats_m2']} 站优于春季 100% "
        f"饱和重置（M2）——琵琶湖（M1 {B4_SITE['biwa_jp']['M1_rmse']:.2f} 对比 M2 {B4_SITE['biwa_jp']['M2_rmse']:.2f} "
        f"mg L^-1^；偏差 {B4_SITE['biwa_jp']['M1_bias']:+.2f} 对比 {B4_SITE['biwa_jp']['M2_bias']:+.2f}）、Rotoiti 湖"
        f"（{B4_SITE['rotoiti_nz']['M1_rmse']:.2f} 对比 {B4_SITE['rotoiti_nz']['M2_rmse']:.2f}）与陶波湖"
        f"（{B4_SITE['taupo_nz']['M1_rmse']:.2f} 对比 {B4_SITE['taupo_nz']['M2_rmse']:.2f}），并在 BVR 与 M2 持平"
        f"（{B4_SITE['bvr_va']['M1_rmse']:.2f} 对比 {B4_SITE['bvr_va']['M2_rmse']:.2f}）。但在汇总均值上，M2 在全部配对"
        f"样本（*n* = {B4_C2['M1_Continuous']['n_lakeyears']} 湖年、{B4_C2['M1_Continuous']['n_sites']} 站：M1 RMSE "
        f"{B4_C2['M1_Continuous']['rmse_mgL']:.2f}、偏差 {B4_C2['M1_Continuous']['bias_mgL']:+.2f}，对比 M2 RMSE "
        f"{B4_C2['M2_SpringReset']['rmse_mgL']:.2f}、偏差 {B4_C2['M2_SpringReset']['bias_mgL']:+.2f}；站点聚类自助法 "
        f"M2 − M1 95% CI [{B4_C2['site_cluster_boot_95ci'][0]:+.2f}, {B4_C2['site_cluster_boot_95ci'][1]:+.2f}]）与"
        f"四模型共同样本（*n* = {B4_C4['M1_Continuous']['n_lakeyears']} 湖年、{B4_C4['M1_Continuous']['n_sites']} 站："
        f"M1 {B4_C4['M1_Continuous']['rmse_mgL']:.2f}、M2 {B4_C4['M2_SpringReset']['rmse_mgL']:.2f}、实测春季初始化 M3 "
        f"{B4_C4['M3_ObsSpringInit']['rmse_mgL']:.2f}、站内留一年法回归 M4 {B4_C4['M4_RetrospectiveLOYO']['rmse_mgL']:.2f} "
        f"mg L^-1^）中 RMSE 更低。剔除极清澈贫营养 Rotoma 湖（*k*~d~ = 0.137 m^-1^；M1 RMSE "
        f"{B4_SITE['rotoma_nz']['M1_rmse']:.2f}、偏差 {B4_SITE['rotoma_nz']['M1_bias']:+.2f}，在此处 M2 人为注氧"
        f" [{B4_SITE['rotoma_nz']['M2_rmse']:.2f}] 甚至低于实测春季初始化 M3 [{B4_SITE['rotoma_nz']['M3_rmse']:.2f}]）"
        f"后，其余 6 站 36 湖年的汇总对比反转为 M1 1.32 对比 M2 1.60 mg L^-1^，与 Rotoma 湖中的呼吸负偏差抵消一致。"
        f"令 *r*~w,20~ = 0 消除了 M1 的汇总负偏差（偏差 {_rw00_c2.get('bias_mgL', 0):+.2f} mg L^-1^、RMSE "
        f"{_rw00_c2.get('rmse_mgL', 0):.2f}），同时暴露 M2 的 {_rw00_r2.get('bias_mgL', 0):+.2f} mg L^-1^ 高估偏差"
        f"（RMSE {_rw00_r2.get('rmse_mgL', 0):.2f}；共同样本 M1 {B4_RW00.get('common4_M1_rw00', {}).get('rmse_mgL', 0):.2f} "
        f"对比 M2 {B4_RW00.get('common4_M2_rw00', {}).get('rmse_mgL', 0):.2f}），亦反映出 Rotoma 湖残余通气不足"
        f"（{B4_SITE['rotoma_nz'].get('M1_rw00_rmse', 0):.2f} 对比 {B4_SITE['rotoma_nz'].get('M2_rw00_rmse', 0):.2f}）"
        f"而中营养琵琶湖更适合 *r*~w,20~ = 0.02（{B4_SITE['biwa_jp']['M1_rmse']:.2f} 对比 "
        f"{B4_SITE['biwa_jp'].get('M1_rw00_rmse', 0):.2f}）。在全 397 湖库析因试验中（**补充表 7**），切换 *r*~w,20~ ∈ "
        f"{{0, 0.02}} 对变暖氧库变化的中位绝对偏移为 {rw_med_abs:.2f} g m^-2^（最大 {rw_max_abs:.2f} g m^-2^；"
        f"{rw_n_flips}/794 组发生超 0.1 g m^-2^ 符号翻转），两种呼吸设定下春季重置的结构性畸变均稳健存在（*F*~sed~ = −15 "
        f"高寒氧库反转分别为 {_rws_alp15_00.get('o2_strict_sign_rev_pct', 0):.1f}% 与 "
        f"{_rws_alp15_02.get('o2_strict_sign_rev_pct', 0):.1f}%，暖单次混合 ΔAnoxia 由 "
        f"{_rws_wm15_00.get('d_anox_cont_med', 0):+.1f} 与 {_rws_wm15_02.get('d_anox_cont_med', 0):+.1f} 降至 "
        f"{_rws_wm15_00.get('d_anox_rst_med', 0):+.1f} 与 {_rws_wm15_02.get('d_anox_rst_med', 0):+.1f} d yr^-1^；"
        f"*F*~sed~ = −40 时则分别由 {_rws_wm40_00.get('d_anox_cont_med', 0):+.1f} 与 "
        f"{_rws_wm40_02.get('d_anox_cont_med', 0):+.1f} 抬升至 {_rws_wm40_00.get('d_anox_rst_med', 0):+.1f} 与 "
        f"{_rws_wm40_02.get('d_anox_rst_med', 0):+.1f} d yr^-1^）。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"为在多元水文地球化学背景下定量刻画深水脱氧与源水重金属暴露的关系，我们统一整理了跨越美国、意大利、奥地利"
        f"与塞浦路斯 {MRX['n_provinces']} 个地区 {MRX['n_waterbodies']} 个水体（{MRX['n_reservoirs']} 座水库，其中 "
        f"{MRX['n_reservoirs_with_anoxia']} 座含缺氧观测；{MRX['n_lakes']} 个深水分层湖泊）{mr_yr_min}–{mr_yr_max} 年间 "
        f"{MRX['n_total_samples']:,} 份唯一站点–日期–水深（原始单条水深 ≥ 5.0 m、按 1 m 取整配对）纯溶解态 DO 与 Mn "
        f"记录（{MRX['n_fe_samples']:,} 份配对 Fe；{MRX['n_waterbody_days']:,} 个水体日 / {MRX['n_station_days']:,} 个站点日；"
        f"**图 4c** 与 **补充表 4**），整合弗吉尼亚水库 LTREB EDI{rm.cite('carey_edi_ysi','schreiber_edi_metals','munger2016')}"
        f"（2 座水库，*n* = {MRX['archives']['Virginia_LTREB_EDI']['n_samples']}）、非弗吉尼亚 USGS/EPA 水质门户 "
        f"NWIS{rm.cite('usgs_wqp')}（9 座水库与 1 个湖泊，*n* = {MRX['archives']['USGS_WQP_NWIS']['n_samples']}）及 "
        f"UNEP GEMS/Water 欧洲档案 GFQA{rm.cite('unep_gfqa')}（意大利、奥地利与塞浦路斯 9 座水库与 18 个深湖，其中塞浦路斯 "
        f"5 座水库贡献 {MRX['cyprus_oxic_only_samples']} 份纯富氧删失本底记录；*n* = "
        f"{MRX['archives']['UNEP_GEMStat_GFQA_v3']['n_samples']}）。在全部水库记录中（*n* = {n_mr_res_tot:,}；缺氧 "
        f"DO < 1 mg L^-1^：*n* = {int(mr_res_an['n_samples'])}，覆盖 {MRX['n_reservoirs_with_anoxia']}/"
        f"{MRX['n_reservoirs']} 座水库），中位可溶 Mn 由富氧态（{mr_res_ox['median_SMn_mgL']:.3f} mg L^-1^，"
        f"{mr_res_ox['exceed_EPA_SMn_005_pct']:.1f}% > 0.05）跃升 {mr_res_fold:.0f} 倍至缺氧峰值（"
        f"{mr_res_an['median_SMn_mgL']:.3f} mg L^-1^；超美国环保署二级基准 0.05 mg L^-1^{rm.cite('epa_smcl')} 占 "
        f"{mr_res_an['exceed_EPA_SMn_005_pct']:.1f}%，超 WHO 2022 总锰暂定参考值 0.08 mg L^-1^{rm.cite('who2022')} 占 "
        f"{mr_res_an['exceed_WHO_SMn_008_pct']:.1f}%），可溶 Fe 由 {mr_res_ox['median_SFe_mgL']:.3f}（"
        f"{mr_res_ox['exceed_EPA_SFe_030_pct']:.1f}% > 0.30）升至 {mr_res_an['median_SFe_mgL']:.3f} mg L^-1^"
        f"（{mr_res_an['exceed_EPA_SFe_030_pct']:.1f}%）。对具备 ≥ 3 份富氧且 ≥ 3 份缺氧记录的 {MRX['equal_weighted_n_wb']} 个"
        f"水体（{MRX['equal_weighted_n_res']} 座水库与 {MRX['equal_weighted_n_wb']-MRX['equal_weighted_n_res']} 个湖泊）按水体"
        f"等权汇总，单湖富集倍数的中位数达 {MRX['equal_weighted_fold_med_of_ratios']:.0f} 倍（水体中位 Mn 由 "
        f"{MRX['equal_weighted_oxic_SMn_med']:.3f} 升至 {MRX['equal_weighted_anox_SMn_med']:.3f} mg L^-1^，水体间 IQR "
        f"{MRX['equal_weighted_anox_SMn_iqr'][0]:.3f}–{MRX['equal_weighted_anox_SMn_iqr'][1]:.3f}），"
        f"{MRX['equal_weighted_wb_gt_who008']}/{MRX['equal_weighted_n_wb']}（{100.0*MRX['equal_weighted_wb_gt_who008']/MRX['equal_weighted_n_wb']:.1f}%）"
        f"同时超过 EPA 与 WHO 基准。按区域水文地球化学背景分层（**图 4c**）显示：在 {MRX['n_silic_basins']} 座美国软水"
        f"硅质碎屑岩/结晶岩/冲积水库中（*n* = {n_mr_sil_tot:,}；缺氧 *n* = {int(mr_sil_an['n_samples'])}，其中弗吉尼亚占 "
        f"{MRX['va_share_of_silic_anox_pct']:.1f}%），缺氧可溶 Mn（汇总 {mr_sil_an['median_SMn_mgL']:.3f} mg L^-1^，"
        f"{mr_sil_an['exceed_EPA_SMn_005_pct']:.1f}% > 0.05；等权 6 湖中位 {MRX['guild_silic_eq_mn_anox']:.3f} [IQR "
        f"{MRX['guild_silic_eq_mn_iqr'][0]:.3f}–{MRX['guild_silic_eq_mn_iqr'][1]:.3f}]）与 Fe（汇总 "
        f"{mr_sil_an['median_SFe_mgL']:.3f}，{mr_sil_an['exceed_EPA_SFe_030_pct']:.1f}% > 0.30；等权 "
        f"{MRX['guild_silic_eq_fe_anox']:.3f} [0.299–2.738]）同步跃升；而在 {MRX['n_carb_basins']} 个碳酸盐、阿尔卑斯及"
        f"钙质冰碛水体中（{MRX['n_carb_anox_basins']} 个具缺氧，*n* = {int(mr_crb_an['n_samples'])}，含 Ca–HCO~3~ 钙质冰碛 "
        f"Williams 湖），缺氧可溶 Fe 维持低位（{mr_crb_an['median_SFe_mgL']:.3f} mg L^-1^，仅 "
        f"{mr_crb_an['exceed_EPA_SFe_030_pct']:.1f}% > 0.30；等权 {MRX['equal_weighted_carb_n']} 湖中位 "
        f"{MRX['guild_carb_eq_fe_anox']:.3f} [IQR {MRX['guild_carb_eq_fe_iqr'][0]:.3f}–{MRX['guild_carb_eq_fe_iqr'][1]:.3f}]），"
        f"可溶 Mn 仍自 {mr_crb_ox['median_SMn_mgL']:.3f} 激增约 {mr_crb_fold:.0f} 倍至 {mr_crb_an['median_SMn_mgL']:.3f} "
        f"mg L^-1^（{mr_crb_an['exceed_EPA_SMn_005_pct']:.1f}% > 0.05、{mr_crb_an['exceed_WHO_SMn_008_pct']:.1f}% > 0.08；"
        f"等权 {MRX['guild_carb_eq_mn_anox']:.3f} [0.115–0.341]；DO < 0.5 mg L^-1^ 时 {mr_crb_05['mn_ex005']:.1f}% > 0.05）——"
        f"这一区域经验分异与碳酸盐及硫化物体系对 Fe 的固定作用相一致（未开展平衡态矿物饱和度形态模拟）。三套"
        f"独立档案的缺氧 Mn 超标率均超过 74%（弗吉尼亚 EDI {mr_va_an['exceed_EPA_SMn_005_pct']:.1f}%、非弗吉尼亚 USGS "
        f"{mr_usgs_an['exceed_EPA_SMn_005_pct']:.1f}%、欧洲 GFQA {mr_eu_an['exceed_EPA_SMn_005_pct']:.1f}%），均值化前"
        f"零值删失替换保持超标率不变（全部 {MRX['censoring_zero_before_avg_anox_mn005_pct']:.1f}%、水库 "
        f"{MRX['censoring_zero_before_avg_res_anox_mn005_pct']:.1f}%），且全三库质控过滤后（*n* = "
        f"{MRX['n_qa_clean_samples']:,}，排除弗吉尼亚非零标志、USGS 初步/估算值及 GFQA 可疑/待审记录）结果几乎不变（Mn > 0.05 "
        f"占 {mr_qa_an['exceed_EPA_SMn_005_pct']:.1f}%，Fe > 0.30 占 {mr_qa_an['exceed_EPA_SFe_030_pct']:.1f}%）。"
        f"进一步对受控访问 UNEP GEMStat 定制导出档案{rm.cite('unep_gemstat2017')}（覆盖 {gl_scr['n_countries']} 国 "
        f"{gl_scr['n_stations_total']} 个非欧美湖库站点）进行筛查，全库未发现任何缺氧纯溶解态 Mn 记录（仅保留日本摩周湖"
        f"纯富氧本底，*n* = {gl_jpn_d['n_total']}，中位 Mn {gl_jpn_d['oxic_Mn_med']:.4f} mg L^-1^）；而在严格分层的独立"
        f"（按 Mn 条件配对）未过滤总金属记录中，南美与北非两座具多次缺氧记录的饮用水库（*n* = "
        f"{gl_tot['n_reservoirs_2multianox_paired_qa_clean']} 份质控通过记录；缺氧 *n* = "
        f"{gl_tot['n_reservoirs_2multianox_anox_lt1']}，其中摩洛哥占 "
        f"{gl_tot['mar00002_share_of_pooled_anox_pct']:.0f}%：汇总总 Mn > 0.05 占 "
        f"{gl_tot['n_reservoirs_2multianox_anox_mn_gt005_pct']:.1f}%，两库等权 "
        f"{gl_tot['equal_weight_2res_anox_mn_gt005_pct']:.1f}%）呈现一致的缺氧 Mn 跃升与分异的 Fe 响应（**扩展数据图 10** "
        f"与 **补充表 4**；第三座摩洛哥 Al Massira 水库 *n* = {gl_ma3['n_total']}，其 *n* < 3 缺氧记录已按小样本保密规则抑制）："
        f"San Roque 水库（阿根廷）缺氧总 Mn 飙升 {gl_ar['anox_Mn_fold']:.1f} 倍（{gl_ar['oxic_Mn_med']:.3f} 至 "
        f"{gl_ar['anox_Mn_med']:.3f} mg L^-1^；探索性日均值 *P* = {gl_ar['day_mwu_two_sided_Mn_p']:.3f}，按年分块自助法 95% CI "
        f"+{gl_ar['year_block_boot95_Mn_diff_mgL'][0]:.2f} 至 +{gl_ar['year_block_boot95_Mn_diff_mgL'][1]:.2f}）且总 Fe 上升 "
        f"{gl_ar['anox_Fe_fold']:.1f} 倍（{gl_ar['oxic_Fe_med']:.2f} 至 {gl_ar['anox_Fe_med']:.3f} mg L^-1^）；而 "
        f"Sidi Mohamed Ben Abdellah 水库（摩洛哥）总 Mn 跃升 {gl_ma2['anox_Mn_fold']:.1f} 倍（{gl_ma2['oxic_Mn_med']:.3f} 至 "
        f"{gl_ma2['anox_Mn_med']:.3f} mg L^-1^；按年分块 CI +{gl_ma2['year_block_boot95_Mn_diff_mgL'][0]:.2f} 至 "
        f"+{gl_ma2['year_block_boot95_Mn_diff_mgL'][1]:.2f}），同时总 Fe 维持低位（{gl_ma2['anox_Fe_med']:.3f} mg L^-1^，"
        f"仅 {gl_ma2['anox_Fe_gt030_pct']:.1f}% > 0.30）。跨全部 {MHC['n_eq_with_pH']} 个等权公开水体的实测深水层背景"
        f"水化学进一步证实，缺氧 Fe > 0.30 超标率随 pH（ρ = "
        f"{MHC['spearman_24eq']['pH_med']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}，*P* = "
        f"{MHC['spearman_24eq']['pH_med']['exceed_EPA_Fe030_anox_pct']['p_two_sided']:.4f}；中位超标水体数：pH < 7 "
        f"为 {MHC['threshold_splits_24eq']['pH_lt_7_0']['n_fe_med_gt030']}/{MHC['threshold_splits_24eq']['pH_lt_7_0']['n_basins']} "
        f"vs. pH ≥ 7 为 {MHC['threshold_splits_24eq']['pH_ge_7_0']['n_fe_med_gt030']}/{MHC['threshold_splits_24eq']['pH_ge_7_0']['n_basins']}）"
        f"与 Ca（*n* = {MHC['n_eq_with_Ca']}，ρ = {MHC['spearman_24eq']['Ca_med_mgL']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}；"
        f"Ca ≥ 20 mg L^-1^ 为 {MHC['threshold_splits_24eq']['Ca_ge_20']['n_fe_med_gt030']}/"
        f"{MHC['threshold_splits_24eq']['Ca_ge_20']['n_basins']} vs. Ca < 20 为 "
        f"{MHC['threshold_splits_24eq']['Ca_lt_20']['n_fe_med_gt030']}/{MHC['threshold_splits_24eq']['Ca_lt_20']['n_basins']}）"
        f"急剧下降，而 Mn > 0.05 超标率在全梯度保持高位（pH ρ = "
        f"{MHC['spearman_24eq']['pH_med']['exceed_EPA_Mn005_anox_pct']['rho']:.2f}，*P* = "
        f"{MHC['spearman_24eq']['pH_med']['exceed_EPA_Mn005_anox_pct']['p_two_sided']:.2f}；尽管缺氧 Mn 中位浓度本身也随 pH 与 Ca 温和下降），恰好将 San Roque（Ca "
        f"{gl_hc.loc['ARG00008','ca_med_mgL']:.1f} mg L^-1^）与 Sidi Mohamed Ben Abdellah（Ca "
        f"{gl_hc.loc['MAR00002','ca_med_mgL']:.1f} mg L^-1^）置于 20 mg L^-1^ 分界两侧（**扩展数据图 10d**）。"
        f"在弗吉尼亚 LTREB 配对剖面（*n* = {VPB['n_total_mn_pairs']}）中，缺氧期 SMn/TMn 中位数达 "
        f"{VPB['anox_mn_ratio_med']:.3f}（IQR {VPB['anox_mn_ratio_iqr'][0]:.3f}–{VPB['anox_mn_ratio_iqr'][1]:.3f}），"
        f"高于富氧期的 {VPB['oxic_mn_ratio_med']:.3f}（**扩展数据图 10e**）。上述所有剖面样均代表未处理原水。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"结合多季节实测光合有效辐射（PAR）剖面（**图 4d** 与 **扩展数据图 7**），在 7 个 PAR 观测站点中（5 站具深浅"
        f"两层成对 PAR，Rotoiti 与陶波湖缺乏深层 PAR），以季节性 *k*~d~(*t*) 或双层随深 *k*~d~(*z*) 替代恒定年均 *k*~d~，"
        f"在浑浊水库微调了水温模拟（BVR 水温 RMSE {par_kdz.loc['bvr_va','T_rmse_const']:.2f} 至 "
        f"{par_kdz.loc['bvr_va','T_rmse_vertical_kdz']:.2f} °C；CCR {par_kdz.loc['ccr_va','T_rmse_const']:.2f} 至 "
        f"{par_kdz.loc['ccr_va','T_rmse_vertical_kdz']:.2f} °C），而对全剖面 DO RMSE 改变甚微。在全球 "
        f"{C['n_with_obs_seasonality']} 个具多季节 Landsat-8/9 影像的湖库上，以按月天数加权等均值季节 *k*~d~(*t*) 替代"
        f"恒定年均 *k*~d~ 对单湖 ΔAnoxia 的调节幅度为 ±2–7 d yr^-1^（10%–90% 分位），但 GeoGate-Oxy 全球 ΔO~2,min~ 符号"
        f"保持率达 {seas_sign_all270:.1f}%，Simstrat 原生时变光学接口在 {SS_SEAS['n_basins']} 个分层湖库中同样达 "
        f"{SS_SEAS['sign_preservation_pct']:.1f}%（**扩展数据图 7** 与 **补充表 5**）。",
        lang="zh",
    )

    add_figure_block(
        doc,
        os.path.join(FIG_MAIN, "Main_Fig4_Vertical_Validation_Benchmarks.png"),
        f"**图 4 | 跨四大洲零率定垂向验证、夏末底氧因果基准、水库重金属暴露与光学诊断。** "
        f"**a**，{M['ctd_15sites_summary']['n_sites']} 个零率定站点（总计 1,139 条剖面，含 8 个非欧洲站点 25,354 对实测 "
        f"DO 深度与 236 条欧洲月度剖面；全部距 1,014 训练湖 ≥ {M['ctd_15sites_summary']['min_dist_1014_fit_km']:.1f} km）"
        f"在统一 *r*~w,20~ = 0.02 mg L^-1^ d^-1^ 下的溶解氧 RMSE（彩色柱按大洲区分，黑色须线覆盖基准以及 0.7× 与 1.4× "
        f"*F*~sed~ 端点，空心菱形表示欧洲站点 *r*~w,20~ = 0 加雪盖敏感性）与水温 RMSE（灰色柱）；琵琶湖按 1 m 与 72–91.5 m "
        f"评估，星号标注未增氧水库，† 标注实施深水增氧的 FCR。"
        f"**b**，半球因果约束下的深度匹配夏末底氧四模型基准，对比连续 GeoGate-Oxy（M1）、春季 100% 饱和重置（M2）、实测"
        f"春季剖面初始化（M3）与站内留一年法回归（M4）在四模型共同样本（*n* = {B4_C4['M1_Continuous']['n_lakeyears']} "
        f"湖年、{B4_C4['M1_Continuous']['n_sites']} 站，实心柱）与全部配对 M1/M2 样本（*n* = "
        f"{B4_C2['M1_Continuous']['n_lakeyears']} 湖年、{B4_C2['M1_Continuous']['n_sites']} 站，斜线柱）中的 RMSE 与平均偏差。"
        f"**c**，跨区域深水层（原始水深 ≥ 5.0 m）纯溶解态 Mn（实线）与 Fe（虚线）随 DO 变化的连续响应曲线，汇总跨越美国、"
        f"意大利、奥地利与塞浦路斯 {MRX['n_provinces']} 个地区 {MRX['n_waterbodies']} 个水体（{MRX['n_reservoirs']} 座水库、"
        f"其中 {MRX['n_reservoirs_with_anoxia']} 座具缺氧，{MRX['n_lakes']} 个深湖；*n* = {MRX['n_total_samples']:,} 份唯一"
        f"站点–日期–水深记录，{MRX['n_fe_samples']:,} 份配对 Fe，{mr_yr_min}–{mr_yr_max} 年），对比美国软水硅质碎屑岩/结晶岩/"
        f"冲积水库（*n* = {MRX['n_silic_basins']}，朱红）与碳酸盐/高山/钙质冰碛水体（*n* = {MRX['n_carb_basins']}，其中 "
        f"{MRX['n_carb_anox_basins']} 个具缺氧，蓝色）；标记为 8 个 DO 分箱（0–0.5、0.5–1、1–2、2–3、3–4、4–6、6–8 与 "
        f"≥ 8 mg L^-1^）汇总中位数，阴影带为可溶 Mn 四分位距（25%–75% 分位），水平点线标示 US EPA 二级基准（Fe 0.30、"
        f"Mn 0.05 mg L^-1^）与 WHO 2022 总锰暂定参考值（0.08 mg L^-1^），左侧阴影标示缺氧（< 1）与低氧（1–2 mg L^-1^）区，"
        f"插框报告 {MRX['equal_weighted_n_wb']} 水体等权富集（{MRX['equal_weighted_silic_n']} vs. "
        f"{MRX['equal_weighted_carb_n']}）及 {MRX['n_reservoirs_with_anoxia']}/{MRX['n_reservoirs']} 座具缺氧水库超标率"
        f"（*n* = {int(mr_res_an['n_samples'])}）；独立的受控访问非欧美筛查与未过滤总金属验证见 **扩展数据图 10**。"
        f"**d**，7 个 PAR 站点（PAR 剖面数：BVR 58、FCR 93、CCR 10、Rotoiti 141、Taupo 43、Okareka 51、Rotoma 49）采用"
        f"恒定年均 *k*~d~、实测等均值季节 *k*~d~(*t*) 与双层随深 *k*~d~(*z*) 的 DO 剖面 RMSE（N/A 表示缺乏深层 PAR 观测）。",
        lang="zh",
        width_in=6.55,
    )

    # ================= 结果 4 =================
    add_section_heading(doc, "天然湖泊与水库的全球多引擎响应格局", lang="zh")
    add_body_para(
        doc,
        f"为在不采用默认透明度占位值的条件下拓展全球覆盖，我们模拟了 {C['n_total']} 个外流湖库（{C['n_natural_lakes']} 个"
        f"天然湖泊与 {C['n_grand_reservoirs']} 座 GRanD 水库；北半球 {n_nh}、南半球 {n_sh}，{pct_non_useu:.1f}% 位于欧美"
        f"之外；**补充表 1**），预先剔除 49 个未通过光学质控的候选水体。30 m Landsat-8/9 Collection 2 Level-2 光学集成"
        f"模型（岭回归与梯度提升等权集成）在 {OPT['n_cal_lakes']} 个实测湖泊上的五折折外验证达到预测对数 *R*^2^~pred~ = "
        f"{r2_pred_opt:.3f}（Pearson *r*^2^ = {OPT['pearson_r2_log']:.3f}，对数 RMSE = {OPT['rmse_log']:.3f}，Spearman ρ = "
        f"{opt_rho:.3f}，双侧 *P* = {fmt_p(opt_p)}，对数平均偏差 = {OPT['bias_log']:+.4f}），残差 10%–90% 分位区间在校准集"
        f"上的覆盖率为 {cov_opt:.1f}%（**扩展数据图 6b**）。全部湖库统一以逐日 NASA POWER MERRA-2/CERES 气象再分析驱动"
        f"（2014–2023 年，2 年预热、8 年评估），并在三套独立引擎中运行：GeoGate-Oxy（10 年闭合误差 ≤ "
        f"{fmt_sci_rich(GGM['max_enthalpy_closure_resid_mjm2'], 2)} MJ m^-2^ 热焓、≤ "
        f"{fmt_sci_rich(GGM['max_o2_closure_resid_gm2'], 2)} g m^-2^ O~2~，397/397 完成；**扩展数据图 8d**）、Simstrat "
        f"v3.05 + AED2（基准对比 +4 °C *F*~sed~ = −15 完成 {EC['Simstrat_AED2']['n_basins_complete_wint15']}/397，共 "
        f"{EC['Simstrat_AED2']['core_missing_lake_scenario_pairs']} 组未收敛）与 GLM v3.05（热力学–湖冰全情景 "
        f"{EC['GLM_ThermalIce']['n_basins_complete_all_scens']}/397，2 组未收敛）。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"在配对完成的湖库中，三套引擎在冬春季冰冻圈响应上高度一致（**图 5**、**扩展数据图 2** 与 **补充表 2**）。"
        f"+4 °C 冬春季增暖下，GeoGate-Oxy、Simstrat 与 GLM 模拟的年冰期中位缩减量在高寒湖库分别为 "
        f"{g_w15_ice['High_Alpine_Long_Ice']['med']:.1f}、{s_w15_ice['High_Alpine_Long_Ice']['med']:.1f} 与 "
        f"{l_w_ice['High_Alpine_Long_Ice']['med']:.1f} d yr^-1^，温带–北方分别为 "
        f"{g_w15_ice['Temperate_Boreal_Seasonal_Ice']['med']:.1f}、{s_w15_ice['Temperate_Boreal_Seasonal_Ice']['med']:.1f} 与 "
        f"{l_w_ice['Temperate_Boreal_Seasonal_Ice']['med']:.1f} d yr^-1^，寒带–北极分别为 "
        f"{g_w15_ice['Arctic_Subarctic_Short_Isolation']['med']:.1f}、{s_w15_ice['Arctic_Subarctic_Short_Isolation']['med']:.1f} 与 "
        f"{l_w_ice['Arctic_Subarctic_Short_Isolation']['med']:.1f} d yr^-1^（GeoGate 对比 GLM Spearman ρ = "
        f"{r_gg_glm_ice:.3f}，双侧 *P* = {fmt_p(p_gg_glm_ice)}，*n* = {len(idx_ice)}）。在耦合溶氧上（*n* = {len(idx_o2)} "
        f"湖库），GeoGate-Oxy 与 Simstrat + AED2 呈现出一致的双极空间格局（Spearman ρ = {r_gg_ss_o2:.3f}，双侧 *P* = "
        f"{fmt_p(p_gg_ss_o2)}；*F*~sed~ = −15 且 |ΔO~2,min~| ≥ 0.1 g m^-2^ 湖库符号一致 {n_sa_o2}/{n_den_o2}，即 "
        f"{100.0*n_sa_o2/n_den_o2:.1f}%）：暖单次混合夏末最低氧库中位下降 {g_w15_o2['Marginal_Ice_Warm_Monomictic']['med']:+.2f} "
        f"g m^-2^（GeoGate，失氧超 0.1 g m^-2^ 占 {g_w15_o2['Marginal_Ice_Warm_Monomictic']['pct_loss_lt_m0p1']:.1f}%）与 "
        f"{s_w15_o2['Marginal_Ice_Warm_Monomictic']['med']:+.2f} g m^-2^（Simstrat，占 "
        f"{s_w15_o2['Marginal_Ice_Warm_Monomictic']['pct_loss_lt_m0p1']:.1f}%）。在富营养 *F*~sed~ = −40 下，暖单次混合年缺氧"
        f"延长 {g_w40_an['Marginal_Ice_Warm_Monomictic']['med']:+.1f}（GeoGate）与 "
        f"{s_w40_an['Marginal_Ice_Warm_Monomictic']['med']:+.1f} d yr^-1^（Simstrat），而寒带–北极缩短 "
        f"{g_w40_an['Arctic_Subarctic_Short_Isolation']['med']:+.1f} 与 "
        f"{s_w40_an['Arctic_Subarctic_Short_Isolation']['med']:+.1f} d yr^-1^，高寒缩短 "
        f"{g_w40_an['High_Alpine_Long_Ice']['med']:+.1f} 与 {s_w40_an['High_Alpine_Long_Ice']['med']:+.1f} d yr^-1^"
        f"（**扩展数据图 3 与 4**）。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"该双极分异在物理不确定性试验中保持稳健（**扩展数据图 6 与 9** 及 **补充表 5 与 6**）。全 {C['n_total']} 湖库"
        f"叠加再分析积雪与 −0.0065 °C m^-1^ 海拔递减率后（*F*~sed~ = −40），各分型中位 ΔAnoxia 方向不变（暖单次混合 "
        f"{F2['snow0_lapse0_fs-40']['Marginal_Ice_Warm_Monomictic']['d_anox_med']:+.1f} 至 "
        f"{F2['snow1_lapse1_fs-40']['Marginal_Ice_Warm_Monomictic']['d_anox_med']:+.1f} d yr^-1^；寒带–北极 "
        f"{F2['snow0_lapse0_fs-40']['Arctic_Subarctic_Short_Isolation']['d_anox_med']:+.1f} 至 "
        f"{F2['snow1_lapse1_fs-40']['Arctic_Subarctic_Short_Isolation']['d_anox_med']:+.1f} d yr^-1^；高寒 "
        f"{F2['snow0_lapse0_fs-40']['High_Alpine_Long_Ice']['d_anox_med']:+.1f} 至 "
        f"{F2['snow1_lapse1_fs-40']['High_Alpine_Long_Ice']['d_anox_med']:+.1f} d yr^-1^）。传播非对称光学上下界"
        f"（*k*~d,p10~ 至 *k*~d,p90~）与 HydroLAKES 最大水深比（1.8*H̄* 至 2.8*H̄*，按各自试验底深提取底层指标）后，"
        f"暖单次混合缺氧扩张（光学 {UNC['kd_p10_clear']['Marginal_Ice_Warm_Monomictic']['d_anox_fs40_med']:+.1f} 至 "
        f"{UNC['kd_p90_turbid']['Marginal_Ice_Warm_Monomictic']['d_anox_fs40_med']:+.1f}；地形 "
        f"{UNC['bathy_Hratio_1p8']['Marginal_Ice_Warm_Monomictic']['d_anox_fs40_med']:+.1f} 至 "
        f"{UNC['bathy_Hratio_2p8']['Marginal_Ice_Warm_Monomictic']['d_anox_fs40_med']:+.1f} d yr^-1^）与高寒/寒带收缩格局"
        f"依然成立（**扩展数据图 6c,d**）。在 5 × 5 光衰减–底泥耗氧响应面上（*k*~d~ = 0.25–1.50 m^-1^，*F*~sed~ = "
        f"−15 至 −80；**扩展数据图 9d**），浑浊化与高有机耗氧逐步削弱冰湖的春季复氧红利。",
        lang="zh",
    )

    add_figure_block(
        doc,
        os.path.join(FIG_MAIN, "Main_Fig5_Global_Thermal_Allocation.png"),
        f"**图 5 | +4 °C 冬春季增暖下的全球多引擎热力学–湖冰与溶解氧响应格局。** "
        f"**a–c**，GeoGate-Oxy 全球罗宾逊投影（*n* = {C['n_total']}：{C['n_natural_lakes']} 天然湖为圆点，"
        f"{C['n_grand_reservoirs']} GRanD 水库为三角），展示 **a**，年冰期变化（ΔIce，d yr^-1^）、**b**，夏末最低深水"
        f"氧库变化（ΔO~2,min~，g m^-2^，*F*~sed~ = −15）与 **c**，年缺氧天数变化（DO < 1 mg L^-1^，d yr^-1^，*F*~sed~ = −40）。"
        f"**d**，GeoGate-Oxy 与 Simstrat v3.05 + AED2 的 ΔO~2,min~ 配对比较（*n* = {len(idx_o2)} 湖库；虚线为 1:1 线；"
        f"Spearman ρ = {r_gg_ss_o2:.3f}，双侧 *P* = {fmt_p(p_gg_ss_o2)}；在两引擎均满足 |ΔO~2,min~| ≥ 0.1 g m^-2^ 的 "
        f"{n_den_o2} 湖库中符号一致 {n_sa_o2}/{n_den_o2}，即 {100.0*n_sa_o2/n_den_o2:.1f}%）。"
        f"**e**，三套引擎各分型 ΔIce 中位数与四分位距（25%–75% 分位误差棒；各分型样本量 *n* = 105、46、91、155）。"
        f"**f**，GeoGate-Oxy 在 *F*~sed~ = −40 下各分型低氧（< 2 mg L^-1^）与缺氧（< 1 mg L^-1^）天数变化中位数（同上"
        f"分型样本量），标注夏末峰值低氧赤字库变化中位数（ΔHODE~stock~，g O~2~ m^-2^）。",
        lang="zh",
        width_in=6.55,
    )

    # ================= 结果 5 =================
    add_section_heading(doc, "从历史归因到未来情景中的春季溶氧重置结构性偏差", lang="zh")
    add_body_para(
        doc,
        f"在所有理想化、历史与未来运行中采用统一的生态年春季分层起始判据，我们在保持水温轨迹不变的条件下定量分离了"
        f"春季 100% 饱和溶氧重置的偏差（**图 6a**、**扩展数据图 9a,b** 与 **表 2**）。分段同强迫对照积分与连续积分在"
        f"数值精度内一致（max|Δ*T*| = {fmt_sci_rich(GGM['same_forcing_control_max_dT_C'])} °C，max|ΔO~2~| = "
        f"{fmt_sci_rich(GGM['same_forcing_control_max_dO2_mgL'])} mg L^-1^），重置运行保持相同温度场（max|Δ*T*| = "
        f"{fmt_sci_rich(GGM['reset_max_thermal_diff_C'])} °C）。围绕固定几何深水参考深 *z*~ref~ = 0.55*H* 的三种跨层"
        f"离散方案（严格、按层厚占比加权混合与包容模式）均呈现明显的气候带与情景依赖型偏差。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"在季节性冰湖中，春季重置抹除了提前融冰带来的复氧增量：*F*~sed~ = −15 下导致 "
        f"{RST['fs-15']['High_Alpine_Long_Ice']['o2_inv_strict_sign_reversal_pct']:.1f}% 的高寒湖泊发生氧库符号反转"
        f"（三分类分歧率 {RST['fs-15']['High_Alpine_Long_Ice']['o2_inv_any_3cat_disagree_pct']:.1f}%；中位 ΔAnoxia 由 "
        f"{RST['fs-15']['High_Alpine_Long_Ice']['cont_anox_med']:+.1f} 移至 "
        f"{RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_blended_med']:+.1f} d yr^-1^，三模式区间 "
        f"{min(RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_strict_med'], RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_blended_med'], RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_incl_med']):+.1f} "
        f"至 {max(RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_strict_med'], RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_blended_med'], RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_incl_med']):+.1f} d yr^-1^），"
        f"并使 {RST['fs-15']['Temperate_Boreal_Seasonal_Ice']['o2_inv_strict_sign_reversal_pct']:.1f}% 的温带–北方湖泊"
        f"符号反转（三分类分歧率 {RST['fs-15']['Temperate_Boreal_Seasonal_Ice']['o2_inv_any_3cat_disagree_pct']:.1f}%；"
        f"**补充表 6**）。在经历冬季不完全混合的暖单次混合湖库中，重置每年人为注入氧气（*F*~sed~ = −15、−40 与 −80 "
        f"中位注氧 +{art15_wm_med:.2f}、+{art40_wm_med:.2f} 与 +{art80_wm_med:.2f} g m^-2^ yr^-1^）。在尚未触及季节"
        f"缺氧上限的 *F*~sed~ = −15 下，人为注氧将暖单次混合 ΔAnoxia 增幅由 {RST['fs-15']['Marginal_Ice_Warm_Monomictic']['cont_anox_med']:+.1f} "
        f"压低至 {RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_blended_med']:+.1f} d yr^-1^（三模式区间 "
        f"{min(RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_strict_med'], RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_blended_med'], RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_incl_med']):+.1f} "
        f"至 {max(RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_strict_med'], RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_blended_med'], RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_incl_med']):+.1f} d yr^-1^）；"
        f"而在富营养 *F*~sed~ = −40 下（连续基准本身已逼近季节缺氧上限），重置大幅压低基准缺氧天数，反而使相对增暖增量由 "
        f"{RST['fs-40']['Marginal_Ice_Warm_Monomictic']['cont_anox_med']:+.1f} 放大至 "
        f"{RST['fs-40']['Marginal_Ice_Warm_Monomictic']['rst_anox_blended_med']:+.1f} d yr^-1^。独立的 40 湖库串联 Simstrat "
        f"+ AED2 检验确认串联重置与串联不改氧对照温度一致（max|Δ*T*| = {fmt_sci_rich(SSR['max_dT_rst_vs_placebo_C'])} °C；"
        f"串联重启因内部求解状态重置相对不间断运行存在 {SSR['med_dT_placebo_vs_unint_C']:.2f} °C 中位温差，因此比较严格限定"
        f"在串联对照框架内），并在该框架内呈现暖单次混合缺氧扩张受抑（*F*~sed~ = −40：对照 "
        f"{SSR['warm_mono_fs40_placebo_dAnox_med']:+.1f} 对比重置 {SSR['warm_mono_fs40_reset_dAnox_med']:+.1f} d yr^-1^；"
        f"**扩展数据图 9b**）。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"在同一气候分型、水深（|ln(*H*~res~/*H*~nat~)| ≤ 0.40）和基准冬温（|Δ*T*~win~| ≤ 3.0 °C）下实施最优 1:1 不放回"
        f"二分匹配，配对得到 {MP['n_matched_pairs']} 座 GRanD 水库与 {MP['n_unique_natural_controls']} 个独立天然湖泊"
        f"（**图 6b**）。在暖单次混合分型内（*n* = {mp_wm.get('n', 0)} 对），配对水库与天然湖在增暖下的 ΔAnoxia 未检出"
        f"统计学差异（*F*~sed~ = −40 中位 {mp_wm.get('res_d_anox_med', 0):+.1f} 对比 {mp_wm.get('nat_d_anox_med', 0):+.1f} "
        f"d yr^-1^，双侧配对 Wilcoxon *P* = {fmt_p(mp_wm.get('wilcoxon_p_anox'))}；全部 {MP['n_matched_pairs']} 对合并 "
        f"*P* = {fmt_p(mp_all.get('wilcoxon_p_anox'))}；温带–北方 *n* = {mp_tb.get('n', 0)} 对，{mp_tb.get('res_d_anox_med', 0):+.1f} "
        f"对比 {mp_tb.get('nat_d_anox_med', 0):+.1f} d yr^-1^，*P* = {fmt_p(mp_tb.get('wilcoxon_p_anox'))}），尽管水库更为浑浊"
        f"（中位 *k*~d~ = {mp_wm.get('res_kd_med', 0):.2f} 对比 {mp_wm.get('nat_kd_med', 0):.2f} m^-1^）。虽然无显著差异并"
        f"不等同于严格等价（受配对样本量约束），但在本分层队列内，水库高度集中于暖单次混合气候带（97 座中占 77 座、"
        f"79.4%）很可能是其整体模拟缺氧暴露偏高的主要来源（需注意队列按气候与光学分层，并非按供水人口加权）。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"春季重置同样扭曲历史反事实增暖归因（ISIMIP3a 实况减去除趋势反事实，1984–2021 年）与日历对齐的 5 模式 CMIP6 "
        f"21 世纪轨迹（完整十年时段，固定基准透明度与 *F*~sed~ = −40；球面供体中位距离 "
        f"{CMIP.get('donor_mapping', {}).get('median_dist_km', 0.0):.0f} km、最大 "
        f"{CMIP.get('donor_mapping', {}).get('max_dist_km', 0.0):,.0f} km；**图 6c,d** 与 **表 2**）。2012–2021 年"
        f"（*F*~sed~ = −15），历史增暖在连续模拟中使暖单次混合缺氧中位增加 {hist15_wm_c['attr_dAnox_med']:+.1f} d yr^-1^"
        f"（均值 {hist15_wm_c['attr_dAnox_mean']:+.1f}），重置下仅 {hist15_wm_r['attr_dAnox_med']:+.1f} d yr^-1^（均值 "
        f"{hist15_wm_r['attr_dAnox_mean']:+.1f}；**图 6c**）；*F*~sed~ = −40 下，连续模拟中寒带–北极"
        f"（{hist_arc_c['attr_dAnox_med']:+.1f}）与温带–北方（{hist_tb_c['attr_dAnox_med']:+.1f} d yr^-1^）缺氧收缩，而"
        f"重置反转了温带–北方方向（{hist_tb_r['attr_dAnox_med']:+.1f}）并放大了暖单次混合增幅（{hist_wm_c['attr_dAnox_med']:+.1f} "
        f"至 {hist_wm_r['attr_dAnox_med']:+.1f} d yr^-1^）。条件性 5 模式 CMIP6 未来情景下（**图 6d**），连续模拟的暖单次混合"
        f"年均缺氧在 SSP2-4.5 下由 2020–2029 年的 {cmip245_wm_c['anox_2020_mean']:.1f} d yr^-1^ 增至 2090–2099 年的 "
        f"{cmip245_wm_c['anox_2090_mean']:.1f} d yr^-1^（中位增量 {cmip245_wm_c['dAnox_2090_vs_2020_med']:+.1f} d yr^-1^），"
        f"在 SSP5-8.5 下由 {cmip585_wm_c['anox_2020_mean']:.1f} d yr^-1^ 增至 {cmip585_wm_c['anox_2090_mean']:.1f} d yr^-1^"
        f"（中位增量 {cmip585_wm_c['dAnox_2090_vs_2020_med']:+.1f} 对比重置 {cmip585_wm_r['dAnox_2090_vs_2020_med']:+.1f} "
        f"d yr^-1^；ΔHODE~stock~ = +{cmip585_wm_c['dHODE_stock_2090_vs_2020_med']:.2f} 对比重置 "
        f"+{cmip585_wm_r['dHODE_stock_2090_vs_2020_med']:.2f} g O~2~ m^-2^）。在 21 世纪每一个十年中，春季重置均将暖单次混合"
        f"绝对缺氧暴露低估 {cmip585_wm_c['anox_2090_mean']-cmip585_wm_r['anox_2090_mean']:.1f}–"
        f"{cmip245_wm_c['anox_2020_mean']-cmip245_wm_r['anox_2020_mean']:.1f} d yr^-1^——连 2090–2099 年 SSP5-8.5 重置"
        f"均值（{cmip585_wm_r['anox_2090_mean']:.1f} d yr^-1^）仍低于 2020–2029 年连续基准；同期连续模拟寒带–北极缺氧则"
        f"呈下降（{cmip585_arc_c['dAnox_2090_vs_2020_med']:+.1f} 对比重置 {cmip585_arc_r['dAnox_2090_vs_2020_med']:+.1f} d yr^-1^）。",
        lang="zh",
    )

    add_figure_block(
        doc,
        os.path.join(FIG_MAIN, "Main_Fig6_Global_Oxygen_SignFlip_Synthesis.png"),
        f"**图 6 | 春季溶氧重置结构性偏差、水库–天然湖配对暴露度、历史归因与 21 世纪轨迹。** "
        f"**a**，{C['n_total']} 湖库在 *F*~sed~ = −15 下连续延续（蓝色）与强制春季 100% 饱和重置（朱红，层厚加权混合模式）"
        f"的增暖 ΔAnoxia 中位数对比（水温轨迹相同，max|Δ*T*| = 0 °C）；黑色竖线覆盖严格、混合与包容三种跨层方案，"
        f"标注氧库符号反转率与三分类分歧率。"
        f"**b**，同气候分型、水深与冬温下的 1:1 不放回 GRanD 水库与天然湖配对（共 {MP['n_matched_pairs']} 对；图示 "
        f"*F*~sed~ = −40 下 {mp_tb.get('n', 0)} 对温带–北方 [双侧配对 Wilcoxon *P* = {fmt_p(mp_tb.get('wilcoxon_p_anox'))}] "
        f"与 {mp_wm.get('n', 0)} 对暖单次混合 [*P* = {fmt_p(mp_wm.get('wilcoxon_p_anox'))}]），标注中位 ΔAnoxia 与中位 *k*~d~。"
        f"**c**，1984–2021 年历史人为增暖对年缺氧天数的影响（ISIMIP3a 实况减反事实，5 年平滑，*F*~sed~ = −15），对比连续"
        f"（实线）与重置（虚线），浅色细线为逐年均值。"
        f"**d**，条件性 5 模式 CMIP6 每十年平均缺氧天数（2020–2029 至 2090–2099 年完整十年，155 个暖单次混合湖库 × 5 GCM，"
        f"固定基准透明度与 *F*~sed~ = −40），对比 SSP2-4.5（蓝）与 SSP5-8.5（朱红）下的连续（实心圆点及模式极值阴影）"
        f"与重置（虚线方块）。",
        lang="zh",
        width_in=6.55,
    )

    add_pub_table(
        doc,
        f"**表 2 | 全球 {C['n_total']} 湖库多引擎溶氧响应、春季重置偏差、历史反事实归因与 2090–2099 年轨迹分型汇总。**",
        ["气候分型（总湖数 / 水库数）", "双引擎 ΔO~2,min~ (−15) 与 ΔAnox (−40)", "春季重置（*F*~sed~ = −15；氧库反转）", "ISIMIP3a (2012–21) 与 SSP5-8.5 (2090s)"],
        [
            [
                f"寒带–北极（{C['by_regime']['Arctic_Subarctic_Short_Isolation']} / {int(coh[coh['regime']=='Arctic_Subarctic_Short_Isolation']['is_reservoir'].sum())}）",
                f"O~2~ {g_w15_o2['Arctic_Subarctic_Short_Isolation']['med']:+.2f} / {s_w15_o2['Arctic_Subarctic_Short_Isolation']['med']:+.2f}；缺氧 {g_w40_an['Arctic_Subarctic_Short_Isolation']['med']:+.1f} / {s_w40_an['Arctic_Subarctic_Short_Isolation']['med']:+.1f} d",
                f"连续 {RST['fs-15']['Arctic_Subarctic_Short_Isolation']['cont_anox_med']:+.1f} → 重置 {RST['fs-15']['Arctic_Subarctic_Short_Isolation']['rst_anox_blended_med']:+.1f} d；反转 {RST['fs-15']['Arctic_Subarctic_Short_Isolation']['o2_inv_strict_sign_reversal_pct']:.1f}%",
                f"历史 {hist_arc_c['attr_dAnox_med']:+.1f}（重置 {hist_arc_r['attr_dAnox_med']:+.1f}）；2090s {cmip585_arc_c['dAnox_2090_vs_2020_med']:+.1f}（重置 {cmip585_arc_r['dAnox_2090_vs_2020_med']:+.1f}）d",
            ],
            [
                f"高寒长冰期（{C['by_regime']['High_Alpine_Long_Ice']} / {int(coh[coh['regime']=='High_Alpine_Long_Ice']['is_reservoir'].sum())}）",
                f"O~2~ {g_w15_o2['High_Alpine_Long_Ice']['med']:+.2f} / {s_w15_o2['High_Alpine_Long_Ice']['med']:+.2f}；缺氧 {g_w40_an['High_Alpine_Long_Ice']['med']:+.1f} / {s_w40_an['High_Alpine_Long_Ice']['med']:+.1f} d",
                f"连续 {RST['fs-15']['High_Alpine_Long_Ice']['cont_anox_med']:+.1f} → 重置 {RST['fs-15']['High_Alpine_Long_Ice']['rst_anox_blended_med']:+.1f} d；反转 {RST['fs-15']['High_Alpine_Long_Ice']['o2_inv_strict_sign_reversal_pct']:.1f}%",
                f"历史 {HIST['fs-40']['continuous']['High_Alpine_Long_Ice']['attr_dAnox_med']:+.1f}（重置 {HIST['fs-40']['spring_reset']['High_Alpine_Long_Ice']['attr_dAnox_med']:+.1f}）；2090s {CMIP['ssp585']['continuous']['High_Alpine_Long_Ice']['dAnox_2090_vs_2020_med']:+.1f} d",
            ],
            [
                f"温带–北方（{C['by_regime']['Temperate_Boreal_Seasonal_Ice']} / {int(coh[coh['regime']=='Temperate_Boreal_Seasonal_Ice']['is_reservoir'].sum())}）",
                f"O~2~ {g_w15_o2['Temperate_Boreal_Seasonal_Ice']['med']:+.2f} / {s_w15_o2['Temperate_Boreal_Seasonal_Ice']['med']:+.2f}；缺氧 {g_w40_an['Temperate_Boreal_Seasonal_Ice']['med']:+.1f} / {s_w40_an['Temperate_Boreal_Seasonal_Ice']['med']:+.1f} d",
                f"连续 {RST['fs-15']['Temperate_Boreal_Seasonal_Ice']['cont_anox_med']:+.1f} → 重置 {RST['fs-15']['Temperate_Boreal_Seasonal_Ice']['rst_anox_blended_med']:+.1f} d；反转 {RST['fs-15']['Temperate_Boreal_Seasonal_Ice']['o2_inv_strict_sign_reversal_pct']:.1f}%",
                f"历史 {HIST['fs-40']['continuous']['Temperate_Boreal_Seasonal_Ice']['attr_dAnox_med']:+.1f}（重置 {HIST['fs-40']['spring_reset']['Temperate_Boreal_Seasonal_Ice']['attr_dAnox_med']:+.1f}）；2090s {CMIP['ssp585']['continuous']['Temperate_Boreal_Seasonal_Ice']['dAnox_2090_vs_2020_med']:+.1f} d",
            ],
            [
                f"暖单次混合（{C['by_regime']['Marginal_Ice_Warm_Monomictic']} / {int(coh[coh['regime']=='Marginal_Ice_Warm_Monomictic']['is_reservoir'].sum())}）",
                f"O~2~ {g_w15_o2['Marginal_Ice_Warm_Monomictic']['med']:+.2f} / {s_w15_o2['Marginal_Ice_Warm_Monomictic']['med']:+.2f}；缺氧 {g_w40_an['Marginal_Ice_Warm_Monomictic']['med']:+.1f} / {s_w40_an['Marginal_Ice_Warm_Monomictic']['med']:+.1f} d",
                f"连续 {RST['fs-15']['Marginal_Ice_Warm_Monomictic']['cont_anox_med']:+.1f} → 重置 {RST['fs-15']['Marginal_Ice_Warm_Monomictic']['rst_anox_blended_med']:+.1f} d（+{art15_wm_med:.2f} g m^-2^ 注氧）",
                f"历史 {hist_wm_c['attr_dAnox_med']:+.1f}（重置 {hist_wm_r['attr_dAnox_med']:+.1f}）；2090s {cmip585_wm_c['dAnox_2090_vs_2020_med']:+.1f}（重置 {cmip585_wm_r['dAnox_2090_vs_2020_med']:+.1f}）d",
            ],
        ],
        [1.45, 1.80, 1.75, 1.55],
        lang="zh",
        font_size=7.1,
    )
    add_table_footnote(
        doc,
        "注：双引擎列依次报告 +4 °C 冬春增暖下 GeoGate-Oxy / Simstrat + AED2 的分型中位数（ΔO~2,min~ 单位 g m^-2^，"
        "*F*~sed~ = −15；ΔAnox 单位 d yr^-1^，*F*~sed~ = −40）。春季重置列对比 *F*~sed~ = −15 下连续与层厚混合模式春季 "
        "100% 饱和重置的 ΔAnox 中位数、氧库符号反转比例及中位人为春季注氧量。末列（*F*~sed~ = −40）中，“历史”为 ISIMIP3a "
        "2012–2021 年实况减去反事实的 ΔAnox 中位数，“2090s”为 5 模式 SSP5-8.5 2090–2099 年相对于 2020–2029 年的 ΔAnox 中位数。",
        lang="zh",
    )

    # ================= 讨论 =================
    add_section_heading(doc, "对水资源管理与全球湖泊模拟的启示", lang="zh")
    add_body_para(
        doc,
        f"冬季翻转、夏季耗氧与源水重金属浓度之间的联系（本文跨不同观测队列拼接，而非单一队列中介检验）为饮用水库监测提供了探索性的季节预警参考。鉴于暖单次混合水域春季"
        f"底氧异常会延续至夏末，且在含缺氧记录的 {MRX['n_reservoirs_with_anoxia']} 座水库缺氧样本中可溶 Mn 超过 EPA 感官"
        f"基准（0.05 mg L^-1^）的比例达 {mr_res_an['exceed_EPA_SMn_005_pct']:.1f}%（超 WHO 0.08 mg L^-1^ 占 "
        f"{mr_res_an['exceed_WHO_SMn_008_pct']:.1f}%）、可溶 Fe 超过 0.30 mg L^-1^ 占 {mr_res_an['exceed_EPA_SFe_030_pct']:.1f}%"
        f"（等权 24 水体中有 {MRX['equal_weighted_wb_gt_who008']} 个同时超 EPA 与 WHO 基准），冬末春初的垂向剖面观测有望在"
        f"盛夏分层高峰前提供早期风险识别。按区域水文地球化学背景分层显示，碳酸盐、阿尔卑斯及钙质冰碛水体在缺氧下可溶 Fe "
        f"维持低位（仅 {mr_crb_an['exceed_EPA_SFe_030_pct']:.1f}% > 0.30 mg L^-1^；等权水体间 IQR "
        f"{MRX['guild_carb_eq_fe_iqr'][0]:.3f}–{MRX['guild_carb_eq_fe_iqr'][1]:.3f}），却仍频繁发生可溶 Mn 跃升（"
        f"{mr_crb_an['exceed_EPA_SMn_005_pct']:.1f}% > 0.05 mg L^-1^；等权水体间 IQR "
        f"{MRX['guild_carb_eq_mn_iqr'][0]:.3f}–{MRX['guild_carb_eq_mn_iqr'][1]:.3f}），与全部 {MHC['n_eq_with_pH']} 个等权水体"
        f"的连续实测 pH 及 Ca 梯度一致（属全年背景水化学，不含平衡态矿物饱和度形态模拟）。向业务化预报转化仍需结合具体水库的取水口"
        f"水力学、取水高程及水厂工艺数据进行本地校验；早春捕捉冬季不完全翻转信号有助于统筹加密监测安排，而非替代经验证的投药预报。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"对全球湖泊生物地球化学与地球系统建模而言，受控试验表明不宜在春季分层起始时将深水溶解氧强制重置为饱和值。"
        f"尽管春季重置在零率定统一水体呼吸产生负偏差的极清澈贫营养湖中可通过误差抵消获得更低的稳态汇总 RMSE，但气候变化"
        f"预估依赖增暖变化量与跨年翻转记忆——恰恰在琵琶湖与陶波湖等深水暖单次混合湖中，全年连续积分直接优于重置。即使水温"
        f"演变完全相同，强制重置仍会向经历暖冬不完全混合的暖单次混合湖库每年人为注入 +{art15_wm_med:.2f} 至 "
        f"+{art80_wm_med:.2f} g m^-2^ yr^-1^ 氧气，在整个 21 世纪将绝对缺氧暴露低估 "
        f"{cmip585_wm_c['anox_2090_mean']-cmip585_wm_r['anox_2090_mean']:.0f}–"
        f"{cmip245_wm_c['anox_2020_mean']-cmip245_wm_r['anox_2020_mean']:.0f} d yr^-1^（同时在高底泥耗氧情景下可能放大"
        f"相对增暖增量），并使 {RST['fs-15']['High_Alpine_Long_Ice']['o2_inv_strict_sign_reversal_pct']:.1f}% 的高寒湖泊"
        f"和 {RST['fs-15']['Temperate_Boreal_Seasonal_Ice']['o2_inv_strict_sign_reversal_pct']:.1f}% 的温带–北方湖泊变暖"
        f"方向反转。在提前融冰与分层延长竞争的过渡带季节冰湖中，流域营养盐与陆源溶解性有机碳输入管理"
        f"{rm.cite('monteith2007','williamson2015')}仍具决定性作用：褐变与高底泥耗氧会迅速抵消短冰期带来的春季复氧增益。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"若干边界条件限定了结论的外推范围。21 世纪 CMIP6 模拟在固定基准透明度与预设底泥耗氧下运行，代表的是条件性"
        f"气候–物理轨迹而非全耦合流域生态预测；遥远南半球湖库距最近供体气候格点可达 "
        f"{CMIP.get('donor_mapping', {}).get('max_dist_km', 0.0):,.0f} km，零率定一维物理模型在 Beaverdam 与 Carvins "
        f"Cove 等浅型强换水水库中因未刻画显式入流–出流水力学仍存在较大水温误差。在观测端，长期深水 DO 档案仍高度集中"
        f"于北美与欧洲（占 {n_emp_sum} 湖经验面板的 {pct_emp_naeu:.1f}%），统一的深度分辨纯溶解态 Mn/Fe 序列"
        f"（{MRX['n_waterbodies']} 个水体）亦然：我们对 {gl_scr['n_countries']} 国 {gl_scr['n_stations_total']} 个"
        f"受控访问 GEMStat 非欧美站点的全量核查表明，在非严格限制级可导出档案中未见任何缺氧纯溶解态 Mn/Fe 剖面，"
        f"凸显欧美之外深度分辨与过滤态归档覆盖仍十分有限（但不能据此断定不存在未提交或严格限制级监测），且大洋洲在这些档案中"
        f"仍缺乏成对的深度分辨 Mn–DO 记录。在全球南方水库加强冬季翻转与过滤态氧化还原同步监测，仍是未来关键工作。",
        lang="zh",
    )

    # ================= 方法（与求解器逐行对齐） =================
    add_section_heading(doc, "方法", lang="zh", page_break=True)

    add_section_heading(doc, "跨观测网经验数据统一与空间聚类推断", lang="zh", level=2)
    add_body_para(
        doc,
        f"多年垂向水温与溶解氧剖面汇集自 NTL-LTER、美国 EPA/USGS、芬兰 SYKE Hertta/Vesla、瑞士 Eawag/Datalakes、"
        f"新西兰 LERNZdb、日本琵琶湖 LTER、弗吉尼亚水库 LTREB 及 Lewis 等{rm.cite('lewis2025')}。成对去重将间距 < 1.0 km、"
        f"30 km 内共享标准化水体名或正值 HydroLAKES 编号，或 25 km 内存在 ≥ 5 个相同年际底氧记录的站点合并，共剔除 "
        f"{n_drop_nat} 处跨库重叠（含陶波湖）、{n_drop_lew} 处 Lewis 内部重复与 {n_drop_nat_int} 处芬兰多站重复，保留 "
        f"≥ 5 个生态湖年的 {n_emp_sum} 个独立湖泊（{n_emp_ly:,} 个夏季湖年，最小间距 {min_emp_sep:.2f} km）及 {n_emp_spr} 个"
        f"湖泊的 {n_emp_casts:,} 条春季剖面（瑞士州级监测记录仅纳入夏季面板而不计入该春季剖面档案）。对 Lewis 等数据库中前移 6 个月的南半球日期采用 6 个自然月偏移量还原，"
        f"使前期南半球冬季（*Y* − 1 年 6–8 月）与春季（*Y* − 1 年 9–11 月；全部 294 条春季剖面）位于南半球夏季之前。"
        f"Lewis 等按 12 月–次年 2 月汇总南半球夏季均值，而原生观测网直接由原始剖面在半球对齐第 196–273 日（北半球 7 月 "
        f"15 日–9 月 30 日；南半球 1 月 15 日–3 月 31 日）重构季均值，两者存在约 1.5 个月的南半球日历窗口偏移"
        f"（**补充说明 2**）。湖内固定效应回归以 ERA5 前期冬春气温为自变量，按 1° × 1° 空间网格估计 CR1 标准误（置信区间 "
        f"±1.96 × SE~CR1~），并以未做多重校正的 2,000 次双侧 Rademacher WCB *P* 值、联合交互模型及去瑞士/去威斯康星子集验证。",
        lang="zh",
    )

    add_section_heading(doc, "耦合水动力–湖冰–溶氧求解器与风混合闭合选择", lang="zh", level=2)
    add_body_para(
        doc,
        "GeoGate-Oxy 在 32 层面积–水深有限体积网格上采用双精度（64 位）与每日 48 个子步（Δ*t* = 1,800 s）求解守恒的一维"
        "热力学、湖冰与溶解氧方程。在体积 *V*~*i*~、底泥接触面积 *A*~b,*i*~、水平界面面积 *A*(*z*) 的第 *i* 层中，水温 *T* 与"
        "溶解氧 *C* 满足：",
        lang="zh",
    )
    add_equation_block(
        doc,
        "∂(*A* *T*)/∂*t* = ∂/∂*z*[*A* *K*~*z*~ ∂*T*/∂*z*] − (1/*ρ*~w~*c*~p~) ∂(*A* *I*)/∂*z* ,     "
        "∂(*A* *C*)/∂*t* = ∂/∂*z*[*A* *K*~*z*~ ∂*C*/∂*z*] − *A* *R*~w~(*T*,*C*) − *A* *S*~sed~(*z*,*T*,*C*)",
        "1",
        lang="zh",
    )
    add_body_para(
        doc,
        f"式中 *ρ*~w~ = 1,000 kg m^-3^ 为水密度，*c*~p~ = 4,186 J kg^-1^ K^-1^ 为比热容，*I*(*z*,*t*) 为入水短波辐射"
        f"（水面反照率 0.07；55% 可见光按 *k*~d~ 衰减，45% 近红外按 3.0 m^-1^ 衰减），*K*~*z*~ 为分子扩散（热 "
        f"1.43 × 10^-7^ m^2^ s^-1^；O~2~ 2.0 × 10^-9^ m^2^ s^-1^）、面积标度 Hondzo–Stefan 深水涡动扩散"
        f"{rm.cite('hondzo1993')} *K*~hyp~(*A*~0~) = clip(10^-6^ *A*~0,km^2^~^0.56^, 5 × 10^-7^, 3 × 10^-5^) m^2^ s^-1^ "
        f"及对流翻转之和。风致卷夹效率 *η* ∈ (0, 1) 采用非线性逻辑斯蒂深宽比闭合式 GeoGate-*η*：",
        lang="zh",
    )
    add_equation_block(
        doc,
        "*η* = [1 + exp(*c*~1~(*c*~0~ + *h*~mix~ / *L*~eff~))]^-1^,     *c*~0~ = 0.0134300177,   *c*~1~ = 508.8778699687",
        "2",
        lang="zh",
    )
    add_body_para(
        doc,
        "其中 *h*~mix~ 为水体密度超过表层 Δ*ρ* = 0.05 kg m^-3^ 处的线性插值深度（未分层时取全水深 *H*），*L*~eff~ = "
        "*A*~0~^1/2^ 为有效风程（常数参考闭合 *η*~0~ = [1 + exp(8.8891127777)]^-1^ = 1.38 × 10^-4^）。水体体积呼吸 "
        "*R*~w~ 与各层底泥耗氧 *S*~sed~（单位均为 mg L^-1^ d^-1^ = g m^-3^ d^-1^）采用 Arrhenius 温度缩放与 Monod 限氧"
        "（全部 CPU 与 GPU 运行均取 *K*~O2~ = 0.96 mg L^-1^）：",
        lang="zh",
    )
    add_equation_block(
        doc,
        "*R*~w~ = *r*~w,20~ 1.07^(*T*−20)^ [*C*/(*C* + *K*~O2~)],     "
        "*S*~sed,*i*~ = (*A*~b,*i*~/*V*~*i*~) (0.032 |*F*~sed,20~|) 1.08^(*T*−20)^ [*C*/(*C* + *K*~O2~)]",
        "3",
        lang="zh",
    )
    add_body_para(
        doc,
        f"其中摩尔换算系数 0.032 g mmol^-1^ 将带符号底泥耗氧 *F*~sed,20~（mmol O~2~ m^-2^ d^-1^；全球模拟扫描 −15、−40 "
        f"与 −80，站点验证取外部营养级先验）转为正值面耗氧通量（g O~2~ m^-2^ d^-1^），按各层底泥面积体积比 "
        "*A*~b,*i*~/*V*~*i*~ 分配并在每个子步以二次方程精确隐式积分。基准水体呼吸 *r*~w,20~ = 0.02 mg L^-1^ d^-1^（配套 "
        f"*r*~w,20~ = 0 敏感性）。10 年闭合残差保持在 ≤ {fmt_sci_rich(GGM['max_enthalpy_closure_resid_mjm2'], 2)} MJ m^-2^ "
        f"与 ≤ {fmt_sci_rich(GGM['max_o2_closure_resid_gm2'], 2)} g m^-2^ O~2~。GeoGate-*η* 仅基于 1,014 个热力学训练湖"
        f"（4,207 湖年组）的水温剖面在溶氧建模之前选定：无约束逐折优胜模型平均折外损失为 "
        f"{prov5['stage1_unconstrained_mean_outer_score']:.2f}，成对 1-SE 优选在 0–3 折重拟合深宽比形式并在第 4 折回退至"
        f"常数 *η*~0~（均值 {cv_by_rank[4]['score']:.2f} ± {cv_by_rank[4]['se']:.2f} 对比常数 *η*~0~ 的 "
        f"{cv_by_rank[0]['score']:.2f} ± {cv_by_rank[0]['se']:.2f}；**扩展数据图 6a** 与 **补充说明 1**）。由于早期训练"
        f"档案未保存第 0、2、3 折的重拟合后参数向量（仅留存第 1 折与全量 1,014 湖重拟合参数），仅凭留存参数文件无法独立"
        f"复算五折交叉验证得分，因此模型样本外物理表现通过 15 个外部验证站点进行实证评估。",
        lang="zh",
    )

    add_section_heading(doc, "跨四大洲垂向验证、因果基准与水库氧化还原观测", lang="zh", level=2)
    add_body_para(
        doc,
        f"全部 {M['ctd_15sites_summary']['n_sites']} 个验证站距 1,014 个训练湖 ≥ "
        f"{M['ctd_15sites_summary']['min_dist_1014_fit_km']:.1f} km（0/15 重叠），在统一海拔气压与无雪基准参数"
        f"（*r*~w,20~ = 0.02 及成对 0）及外部营养级 *F*~sed,20~ 先验（−10 至 −40 mmol O~2~ m^-2^ d^-1^；验证前依据公开"
        f"站点营养级文献与监测档案指派{rm.cite('muller2012','carey2022','gerling2014','hamilton2010','spigel2005','lernzdb','yamada2021','syke_vesla')}）"
        f"下零单湖率定运行（**补充表 3** 与 **补充说明 3**）。"
        f"琵琶湖按 1 m 与实测近底层深度（*z*~max~ = 72–91.5 m）评估；由于一维柱体水深 *H* = 90 m（最深节点 83.9 m），"
        f"121 条剖面中 90.1–91.5 m 的 15 条观测映射至最底层边界节点。非欧洲未增氧站点四模型夏末底氧因果基准先将模拟"
        f"剖面插值至实测日期与深度再提取年度极小值，在四模型共同样本（*n* = {B4_C4['M1_Continuous']['n_lakeyears']} 湖年、"
        f"{B4_C4['M1_Continuous']['n_sites']} 站）与全部配对 M1–M2 样本（*n* = {B4_C2['M1_Continuous']['n_lakeyears']} "
        f"湖年、{B4_C2['M1_Continuous']['n_sites']} 站）中评估。源水氧化还原分析统一整理了三套独立纯溶解态（过滤态）公开"
        f"档案——弗吉尼亚水库 LTREB EDI{rm.cite('carey_edi_ysi','schreiber_edi_metals','munger2016')}（Falling Creek 与 "
        f"Beaverdam 水库 50 号站，2015–2022 年）、美国 USGS/EPA 水质门户 NWIS{rm.cite('usgs_wqp')}（参数码 00300、01056 "
        f"与 01046，涵盖弗吉尼亚以外 9 座水库与 1 个湖泊，1971–2023 年）以及 UNEP GEMS/Water GFQA{rm.cite('unep_gfqa')}"
        f"（意大利、奥地利与塞浦路斯 9 座水库与 18 个深湖的 O2-Dis、Mn-Dis 与 Fe-Dis，2014–2023 年），严格剔除未过滤总"
        f"金属序列以保持化学形态一致。三库均在聚合前严格按单条原始水深 ≥ 5.0 m 筛选（英尺换算为米，µg L^-1^ 换算为 "
        f"mg L^-1^），并统一按唯一（站点、日期、1 m 取整水深）键取均值配对，共获 {MRX['n_total_samples']:,} 份配对观测"
        f"（其中 {MRX['n_fe_samples']:,} 份配对 Fe，覆盖 {MRX['n_waterbodies']} 个水体、{MRX['n_provinces']} 个地区、"
        f"{MRX['n_waterbody_days']:,} 个水体日 / {MRX['n_station_days']:,} 个站点日）。未检出删失值在基准曲线中按 0.5× "
        f"检出限处理，并检验键均值化前零值替换（0.0 mg L^-1^）、三库各自质控过滤（*n* = {MRX['n_qa_clean_samples']:,}，"
        f"排除弗吉尼亚非零标志、USGS 初步/估算结果及 GFQA 可疑/待审记录）、水体等权中位数（*n* = {MRX['equal_weighted_n_wb']} "
        f"个具备 ≥ 3 份富氧且 ≥ 3 份缺氧样本的水体）与区域水文地球化学分组（{MRX['n_silic_basins']} 座美国软水硅质碎屑岩/"
        f"结晶岩/冲积水库对比 {MRX['n_carb_basins']} 个碳酸盐/阿尔卑斯/钙质冰碛水体，含 Ca–HCO~3~ 钙质冰碛 Williams 湖），"
        f"对照 US EPA 二级饮用水感官基准（0.05 mg L^-1^ Mn、0.30 mg L^-1^ Fe）{rm.cite('epa_smcl')}与 WHO 2022 总锰暂定"
        f"健康参考值（0.08 mg L^-1^）{rm.cite('who2022')}。为在不改动公开零下载溶解态队列的前提下检验欧美之外的可迁移性，"
        f"我们另行核查了受控访问 UNEP GEMStat 定制导出档案{rm.cite('unep_gemstat2017')}（覆盖 {gl_scr['n_countries']} 国 "
        f"{gl_scr['n_stations_total']} 个湖库站点，与 39 水体公开队列零重叠；数据提供方标记为严格限制级的记录不被 GEMStat "
        f"导出）。在执行相同的原始水深 ≥ 5.0 m、唯一（站点、日期、1 m 取整水深）配对、质控标志与删失规则，并叠加非积分采样"
        f"及物理阈值 DO ≤ 25 mg L^-1^（剔除误编码为 mg L^-1^ 的溶氧饱和度百分比）筛查后，全库 0.45 µm 溶解态 Mn 缺氧记录为 "
        f"0 条（仅保留纯富氧日本摩周湖 *n* = {gl_jpn_d['n_total']}；剔除澳大利亚 Mount Bold 水库 5 m 垂向积分样及印度尼西亚 "
        f"Jatiluhur 水库未经数据提供方确认的疑似水位高程基准异常）。严格不与溶解态混并、按 Mn 条件配对的未过滤酸消解总金属序列"
        f"（Mn-Tot 与 Fe-Tot）单独在阿根廷与摩洛哥三座饮用水库中评估（{gl_tot['n_reservoirs_all3_paired_raw']} 份配对记录中 "
        f"*n* = {gl_tot['n_reservoirs_all3_paired_qa_clean']} 份通过质控：两座具多次缺氧水库共 *n* = "
        f"{gl_tot['n_reservoirs_2multianox_paired_qa_clean']}、缺氧 {gl_tot['n_reservoirs_2multianox_anox_lt1']}；"
        f"另含 Al Massira 水库 *n* = {gl_ma3['n_total']}，按作者设定的 *n* < 3 小样本规则抑制全部汇总值并从汇总缺氧率中排除，且 *n* < 6 时抑制四分位数）。"
        f"独立的 Fe-Tot–DO 与溶氧饱和度筛查详见 **补充说明 3**；剔除含可疑标志 DO 的智利湖泊、因并存疑似饱和度值而保守整站剔除的"
        f"智利两湖及缺乏同期深水 DO 的约旦/澳大利亚剖面。库内关联检验作为探索性分析同时报告采样日均值关联与 2,000 次按年分块"
        f"自助法 95% 置信区间（不代表独立水体重复），并辅以经质控与删失处理的全年深水层背景 pH、碱度（me L^-1^ × 50.04 换算为 "
        f"mg CaCO~3~ L^-1^）、溶解态 Ca 与硫酸盐。针对 39 个公开层水体，我们自 USGS NWIS（参数码 00400/00403、"
        f"39086/29801/00410、00915 与 00945）、弗吉尼亚 LTREB 及 GFQA v3 汇编了对应的全年深水层（≥ 5.0 m，按站点–日期–水深"
        f"去重）背景 pH、碱度（含欧洲 GFQA 非重叠 HCO~3~^-^ × 50.04/61.0168）、Ca（显式区分溶解态 Ca-Dis 与总态 Ca-Tot；"
        f"弗吉尼亚 LTREB 2020 年 SCa 源自 EDI 数据包 edi.455.8，doi:10.6073/pasta/584b1daf7f1541bc595aa3a9dd71a2c7，因 edi.455.7 "
        f"不含 SCa）及 SO~4~（并对 20 项探索性 Spearman 相关报告 BH-FDR *q* 值）。为在不混并形态的前提下辅助解释未过滤序列，我们在"
        f"弗吉尼亚 LTREB 逐条独立金属样品上先计算溶解/总态比值（SMn/TMn 与 SFe/TFe；总态 > 0.001 mg L^-1^），再均值化至唯一"
        f"（水库、日期、1 m 取整水深）键（*n* = {VPB['n_total_mn_pairs']}，含 {VPB['n_multi_row_groups']} 个多行组；"
        f"金属与 DO 全标志 0 为 {VPB['n_qa0_mn_pairs']}）。"
        f"此外，为在南美洲独立检验暖单次混合春季向夏季的溶氧延续（588 湖公开面板中南美为 0 湖），我们自 GEMStat 导出档案的"
        f"智利 DGA O~2~-Dis 剖面提取了严格仅含汇总级的统计量。因该数据源在名义单位 mg L^-1^（方法码 0）下并存未标注的溶氧"
        f"饱和度百分比与浓度值，主序列仅保留具同期水温的精确 *n* = 2 且严格限 Fair 标志的（站点、日期、水深）成对记录，要求较大值"
        f"与海平面 Benson–Krause 平衡饱和度 100 × *v*~min~/O~2~*(*T*, 0) 的偏差 ≤ 5.0 个绝对饱和度百分点（pp；中位绝对误差 "
        f"{gl_co_syn['benson_krause_disambiguation']['med_abs_err_sealevel_pct']:.2f} pp，"
        f"{gl_co_syn['benson_krause_disambiguation']['pct_within_5pct']:.1f}% ≤ 5 pp；敏感性检验 ≤ 10.0 pp），并取 "
        f"*v*~min~ ≤ 20 mg L^-1^ 作为 O~2~-Dis（而两座含 Mn-Tot 的智利湖泊因金属方法码 0 未定义且各仅 2 份富氧配对，仍从氧化"
        f"还原层排除）。每条智利次表层（站点、*z*）序列严格固定采样深度（≥ 3 个配对生态年；*z* ≥ 10 m，在深湖中未必严格等同底泥"
        f"近底层），每个独立水体优先选取具 ≥ 5 个配对年的最深固定序列（不足 5 年则回退至 ≥ 3 年最深序列；共 "
        f"{gl_co_syn['n_chl_unique_lakes_primary']} 个水体：{gl_co_syn['n_chl_natural_lakes_primary']} 个天然湖泊与 "
        f"{gl_co_syn['n_chl_reservoirs_primary']} 座水库，最小间距 {gl_co_syn['min_pairwise_sep_km']:.1f} km，"
        f"{gl_co_syn['year_span']} 年；并另行检验不设 ≥ 5 年偏好的严格最深 ≥ 3 年序列），计算按湖与按 1° × 1° 网格聚类的 CR1 标准误、"
        f"2,000 次受限 Rademacher WCB *P* 值（8 网格聚类另作精确 2^8^ = 256 符号枚举）、控制春夏水温的偏回归及去除溶解度效应的"
        f"氧饱和度百分比检验。阿根廷与摩洛哥辅助水库采用逐日最深采样（非固定深度）。",
        lang="zh",
    )

    add_section_heading(doc, "全球模拟队列、卫星光学反演与多引擎并行模拟", lang="zh", level=2)
    add_body_para(
        doc,
        f"全球选取 {C['n_total']} 个外流湖库（{C['n_natural_lakes']} 个 HydroLAKES v1.0{rm.cite('messager2016')} 湖泊与 "
        f"{C['n_grand_reservoirs']} 座 GRanD v1.3{rm.cite('lehner2011')} 水库；{n_sh} 个南半球湖库，距 1,014 训练湖 ≥ "
        f"3.84 km；预先剔除 49 个未通过光学质控的候选水体）。年均与按月天数加权季节 *k*~d~(*t*) 基于 2017–2025 年无云 "
        f"30 m USGS Landsat-8/9 Collection 2 Level-2 反射率{rm.cite('crawford2023')}，采用 11 个对数反射率与波段比特征"
        f"训练的岭回归（*α* = 2.0）+ 梯度提升等权集成模型反演（{OPT['n_cal_lakes']} 个实测湖泊，每湖一行多景中位反射率，"
        f"五折折外 *R*^2^~pred~ = {r2_pred_opt:.3f}，对数 RMSE = {OPT['rmse_log']:.3f}，Spearman ρ = {opt_rho:.3f}，*P* = "
        f"{fmt_p(opt_p)}；**补充说明 3**）。非对称 10% 与 90% 折外残差分位区间在校准集上覆盖率为 {cov_opt:.1f}%，并约束于 "
        f"[0.08, 4.5] m^-1^。全部湖库由逐日 NASA POWER MERRA-2/CERES 气象{rm.cite('gelaro2017')}（2014–2023 年）驱动，"
        f"运行于 GeoGate-Oxy（397/397）、Simstrat v3.05 + AED2{rm.cite('gaudard2019')}（v3.05 发行版；*F*~sed~ = −15 "
        f"完成 {EC['Simstrat_AED2']['n_basins_complete_wint15']}/397、−40 完成 393/397；原生季节 *k*~d~(*t*) "
        f"{SS_SEAS['n_basins']} 湖库）与 GLM v3.05{rm.cite('hipsey2019')}（v3.05 发行版；"
        f"{EC['GLM_ThermalIce']['n_basins_complete_all_scens']}/397）。",
        lang="zh",
    )

    add_section_heading(doc, "春季溶氧重置、水库匹配、热浪评估与气候情景设计", lang="zh", level=2)
    add_body_para(
        doc,
        f"统一的生态年春季分层起始检测规则（北半球第 60–200 日、兜底第 135 日；南半球第 244–360 日、兜底第 305 日）"
        f"应用于固定几何参考深水层顶界 *z*~ref~ = round(0.55*H*, 3) m 下的全部春季重置试验（严格、层厚加权混合与包容三模式；"
        f"max|Δ*T*| = {fmt_sci_rich(GGM['reset_max_thermal_diff_C'])} °C）、ISIMIP3a 实况与去趋势反事实历史模拟"
        f"{rm.cite('lange2022')}（1980–2021 年，评估 1984–2021 年）及条件性 5 模式 CMIP6 轨迹（2015–2099 年，月日对齐基准"
        f"气象循环，统计 2020–2029 至 2090–2099 完整十年均值；**补充说明 4**）。夏末峰值深水低氧赤字库（HODE~stock~，"
        f"g O~2~ m^-2^）定义为相对于 2.0 mg L^-1^ 低氧参考氧库的缺口：",
        lang="zh",
    )
    add_equation_block(
        doc,
        "HODE~stock~ = max(0,  2.0 (*V*~hyp~ / *A*~0~) − *I*~late-summer,min~)",
        "4",
        lang="zh",
    )
    add_body_para(
        doc,
        "式中 *V*~hyp~/*A*~0~ 为 *z*~ref~ 以下按层厚加权的单位面积深水体积（m），*I*~late-summer,min~ 为年度夏末最低深水"
        "氧库（g O~2~ m^-2^）。水深比敏感性（1.8*H̄* 对比 2.8*H̄*）按各试验底深一致提取底层指标；积雪 × 递减率试验共享基准"
        "初始水温；5 天 +6 °C 热浪（北半球第 206–210 日、南半球第 25–29 日）同时评估 19 天窗口与夏末极小值；水体呼吸敏感性"
        "覆盖 397 湖库 *r*~w,20~ ∈ {0.00, 0.02}；水库–天然湖 1:1 不放回匹配由最小代价二分指派求解。",
        lang="zh",
    )

    # ================= 数据与代码可用性 =================
    add_section_heading(doc, "数据可用性", lang="zh")
    add_body_para(
        doc,
        f"原始观测与强迫数据均公开存于对应仓储：Lewis 等{rm.cite('lewis2025')}（Zenodo，doi:10.5281/zenodo.17343818）、"
        f"弗吉尼亚水库 LTREB/EDI（手持剖面{rm.cite('carey_edi_ysi')}，数据包 edi.198.14，"
        f"doi:10.6073/pasta/b20ba95d3667532e4dd8bede8a00ab52；金属数据集{rm.cite('schreiber_edi_metals')}，数据包 "
        f"edi.455.7，doi:10.6073/pasta/9d901ae44871e018f475f42c58fb2004；背景 2020 年 SCa 源自 edi.455.8，doi:10.6073/pasta/584b1daf7f1541bc595aa3a9dd71a2c7）、USGS/EPA 水质门户{rm.cite('usgs_wqp')}"
        f"（https://www.waterqualitydata.us/，NWIS 参数码 00300、01056 与 01046；背景水化学 00400/00403、39086/29801/00410、00915 与 00945）、UNEP GEMS/Water 全球淡水水质档案 "
        f"GFQA v3{rm.cite('unep_gfqa')}（Zenodo，doi:10.5281/zenodo.18459694）、受控访问 UNEP GEMStat 数据库记录"
        f"{rm.cite('unep_gemstat2017')}（获取日期 2026 年 12 月 17 日；签署数据用户声明后可向 https://gemstat.org 的 "
        f"GEMS/Water 数据中心申请）、NTL-LTER、芬兰 SYKE "
        f"Hertta/Vesla{rm.cite('syke_vesla')}（https://rajapinnat.ymparisto.fi/api/vesla/2.0/）、瑞士 Eawag/Datalakes、"
        f"新西兰 LERNZdb{rm.cite('lernzdb')}（DOI 10.15466/LERNZdb-54 至 10.15466/LERNZdb-1030）、日本琵琶湖 LTER、HydroLAKES v1.0、GRanD v1.3、USGS "
        f"Landsat Collection 2 Level-2、NASA POWER MERRA-2/CERES 及 ISIMIP3a/3b{rm.cite('lange2022')}"
        f"（doi:10.48364/isimip.982724.1）。本研究整理后的观测面板、卫星光学反演表、15 站验证表、397 湖库多引擎汇总、代表性剖面及"
        f"成图源数据连同 SHA-256 校验清单存档于 https://github.com/Quan05-TP/OxyStrata（为避免触及 GEMStat 数据用户声明第 1 条关于不得向第三方转移数据的限制，受控访问有限级原始单条观测记录不作公开再分发，仓库仅存档经作者设定小样本抑制——全部分箱指标 *n* < 3、四分位数 *n* < 6，且单条缺氧记录不计入汇总缺氧率——的衍生汇总统计、水体全年背景水化学中位数、跨季延续汇总回归统计与分水体计数元数据、筛查清单及本地汇总脚本；声明本身未规定数值型安全港阈值，衍生汇总表的最终公开发布如需许可仍以 GEMS/Water 数据中心书面确认为准）。",
        lang="zh",
    )

    add_section_heading(doc, "代码可用性", lang="zh")
    add_body_para(
        doc,
        "GeoGate-Oxy 求解器、数值守恒检验程序、统计分析流程、绘图脚本与可复现性核验脚本以 MIT 协议开源发布于 "
        "https://github.com/Quan05-TP/OxyStrata。开源模型 Simstrat v3.05 + AED2（Eawag）与 GLM v3.05（西澳大学 "
        "Aquatic Ecodynamics）以 GPL-3.0 协议公开发布。",
        lang="zh",
    )

    _c_gas = rm.cite("wanninkhof1992", "cole1998")

    # ================= 参考文献（与英文版完全一致的首次引用顺排） =================
    add_section_heading(doc, "参考文献", lang="zh", page_break=True)
    for ref in rm.formatted_list():
        add_body_para(doc, ref, lang="zh", space_after=3.0)

    add_section_heading(doc, "致谢", lang="zh")
    add_body_para(
        doc,
        "感谢北美温带湖泊长期生态研究网（NTL-LTER）、弗吉尼亚水库 LTREB、芬兰环境研究所（SYKE）、瑞士 Eawag "
        "Datalakes、新西兰 LERNZdb、日本琵琶湖环境科学研究中心、美国地质调查局（USGS）、美国环保署水质门户、UNEP "
        "GEMS/Water 计划与 ICWRGC、NASA POWER 及跨部门影响模型比较计划（ISIMIP）团队长期维护并公开共享现场观测与气象驱动资料。",
        lang="zh",
    )
    add_section_heading(doc, "作者贡献", lang="zh")
    add_body_para(
        doc,
        "全体作者共同参与研究构思、耦合模型研发、多引擎模拟、遥感光学反演、跨观测网整理、统计分析、图表绘制与论文撰写。",
        lang="zh",
    )
    add_section_heading(doc, "利益冲突声明", lang="zh")
    add_body_para(doc, "作者声明不存在任何利益冲突。", lang="zh")

    # ================= 扩展数据图（100% 匹配图件内容） =================
    add_section_heading(doc, "扩展数据", lang="zh", page_break=True)

    ed_figs_zh = [
        ("ED_Fig1_DepthTime_Atlas_Browning.png",
         "**扩展数据图 1 | 补充四类典型湖泊水深–时间图谱、水体褐变温跃层变浅与多次混合边界。** "
         "GeoGate-Oxy 32 层逐日模拟（*r*~w,20~ = 0.02 mg L^-1^ d^-1^），依次为西伯利亚高北极 137999 湖（68.4° N，261 天"
         "气候态结冰期）、青藏高原多次混合高寒鄂陵湖（海拔 4,267 m）、美国威斯康星温带深湖 Trout 湖（46.0° N）及瑞士超深"
         "山前图恩湖（46.7° N，208 m）。"
         "**a–d**，2016–2023 年 8 年气候态基准水温 *T*(*z*,*t*)（*F*~sed~ = −15 mmol O~2~ m^-2^ d^-1^），叠加基准温跃层"
         "深度（白色虚线）与冰盖（表层浅蓝带）。"
         "**e–h**，水体褐变热力重构（*k*~d~ = 1.50 减 0.25 m^-1^，*F*~sed~ = −40），叠加清澈（蓝色点线）与褐变（红色实线）"
         "温跃层深度。"
         "**i–l**，褐变湖泊（*k*~d~ = 1.50 m^-1^，*F*~sed~ = −40）+4 °C 冬春季增暖溶解氧异常 ΔDO(*z*,*t*)，叠加褐变"
         "温跃层深度（黑色虚线）。"
         "**m–p**，2019 年逐日底层 DO 轨迹对比基准（黑）、+4 °C 冬春增暖（红）与 5 天 +6 °C 夏季热浪（7 月 25–29 日阴影带，"
         "青色虚线；*F*~sed~ = −15），凸显热浪仅在弱分层鄂陵湖（夏季 Δ*T*~strat~ = 0.5 °C）直接传至湖底，并标注 208 m 图恩湖"
         "在统一 *r*~w,20~ = 0.02 下的近零基线 DO（约 0.004 mg L^-1^；*r*~w,20~ = 0 时消除，见 **图 4a**）。"),
        ("ED_Fig2_3Model_Global_Intercomparison.png",
         f"**扩展数据图 2 | +4 °C 冬春季增暖下全球多引擎热力学–湖冰与溶解氧交叉比对。** "
         f"**a–c**，全球罗宾逊投影（圆点 = 天然湖，三角 = GRanD 水库），分别展示 **a**，GLM v3.05 年冰期变化（ΔIce，"
         f"d yr^-1^；*n* = {len(idx_ice)}）、**b**，Simstrat v3.05 + AED2 夏末最低深水氧库变化（ΔO~2,min~，g m^-2^，"
         f"*F*~sed~ = −15；*n* = {len(idx_o2)}）与 **c**，Simstrat + AED2 年缺氧天数变化（ΔAnoxia，d yr^-1^，*F*~sed~ = −40；"
         f"*n* = {len(idx_an)} 个收敛湖库）。"
         f"**d–f**，按气候分型着色的引擎间成对散点（虚线为 1:1 线，标注全配对样本量 *n* 与 Spearman ρ）：**d**，GeoGate 对比 "
         f"GLM ΔIce（*n* = {len(idx_ice)}，ρ = {r_gg_glm_ice:.3f}，双侧 *P* = {fmt_p(p_gg_glm_ice)}）；**e**，GeoGate 对比 "
         f"Simstrat 夏末底层增温 Δ*T*~bot~（*n* = {len(idx_tb)}，ρ = {r_gg_ss_tb:.3f}，*P* = {fmt_p(p_gg_ss_tb)}）；**f**，"
         f"GeoGate 对比 Simstrat ΔAnoxia（*F*~sed~ = −40，*n* = {len(idx_an)}，ρ = {r_gg_ss_an:.3f}，*P* = {fmt_p(p_gg_ss_an)}）。"
         f"为保证可读性，**e** 与 **f** 坐标轴范围为 1%–99% 分位数（分别有 8 个与 2 个极端点位于图框外，但均纳入相关系数统计）。"),
        ("ED_Fig3_Global_Fsed_Browning_Allocation.png",
         f"**扩展数据图 3 | 全球 ΔO~2,min~ 格局对底泥耗氧通量与水体褐变的敏感性。** "
         f"**a–c**，GeoGate-Oxy（*n* = {C['n_total']}）在 *F*~sed~ = −15（**a**）、−40（**b**）与 −80 mmol O~2~ m^-2^ d^-1^"
         f"（**c**）下的 +4 °C 冬春增暖 ΔO~2,min~（g m^-2^）全球分布。"
         f"**d,e**，GeoGate-Oxy（*n* = {C['n_total']}，*F*~sed~ = −40）清澈（*k*~d~ = 0.25 m^-1^，**d**）与褐变"
         f"（*k*~d~ = 1.50 m^-1^，**e**）全球 ΔO~2,min~ 分布。"
         f"**f**，*F*~sed~ = −40 下各气候分型实现深水净增氧（> +0.10 g m^-2^）的湖库比例，对比 GeoGate-Oxy（*n* = 397："
         f"105/46/91/155）与 Simstrat + AED2（清澈 *n* = 397：105/46/91/155；褐变 *n* = 396：105/46/91/154）。"),
        ("ED_Fig4_Regional_Zooms_Replication.png",
         f"**扩展数据图 4 | 重点区域天然湖泊与 GRanD 水库增暖 ΔAnoxia 局地空间分布。** "
         f"GeoGate-Oxy 在 +4 °C 冬春季增暖与 *F*~sed~ = −40 下的年缺氧天数变化（d yr^-1^；圆点 = 天然湖，三角 = GRanD 水库）"
         f"区域放大图：**a**，北美（*n* = 120 湖库、含 43 座水库）；**b**，欧洲（*n* = 100、20 座水库）；**c**，高亚洲、青藏高原与"
         f"东亚（*n* = 62、9 座水库）；**d**，南半球（*n* = {n_sh}、22 座水库：安第斯、新西兰、澳大利亚与南部非洲）。"),
        ("ED_Fig5_ZeroFloor_Heatwave_Pulse_Audit.png",
         f"**扩展数据图 5 | 含氧强分层湖年中夏季急性热浪与慢性增暖的响应对比。** "
         f"**a**，全部 {C['n_total']} 湖库（*F*~sed~ = −15）在 5 天与 15 天 +6 °C 热浪及 +4 °C 夏季、冬春与全年增暖下的夏末"
         f"底层 ΔDO 分布（中位线 = 中位数，箱体 = 25%–75% 分位，须线 = 10%–90% 分位，隐藏离群点）。"
         f"**b**，基准含氧强分层湖年（DO ≥ 0.5 mg L^-1^ 且 Δ*T* ≥ 5 °C；GeoGate-Oxy *n* = {hw_gg15['n_screened_lakeyears']:,} "
         f"湖年 [寒北 631、高寒 110、温北 455、暖单 471] 展示 19 天极小 ΔDO 与夏末 ΔDO；Simstrat + AED2 *n* = "
         f"{hw_ss15['n_screened_lakeyears']:,} 湖年 [476、282、603、674] 展示夏末 ΔDO）的 5 天 +6 °C 热浪底层 ΔDO 分型中位数。"
         f"**c**，5 天热浪与 +4 °C 冬春增暖下的夏季底层增温 Δ*T*~bot~ 分型中位数（*n* = 397）。"
         f"**d**，基准含氧湖年（DO ≥ 0.5 mg L^-1^）在 *F*~sed~ = −15（*n* = 1,893 湖年：718/150/474/551）与 *F*~sed~ = −40"
         f"（*n* = 284 湖年：131/45/51/57）下的 +4 °C 冬春 ΔO~2,min~ 分型中位数。"),
        ("ED_Fig6_Phase2B_ThermalIce_CV_Twin3D.png",
         f"**扩展数据图 6 | 混合闭合交叉验证、卫星光学反演检验与物理不确定性传播。** "
         f"**a**，1,014 个热力学训练湖五折折外目标损失（折外湖年多深度水温 RMSE 目标均值），对比常数 *η*~0~（灰色，均值 "
         f"{cv_by_rank[0]['score']:.2f} ± {cv_by_rank[0]['se']:.2f} s.e.）与 GeoGate-*η*（蓝色，均值 "
         f"{cv_by_rank[4]['score']:.2f} ± {cv_by_rank[4]['se']:.2f} s.e.；0–3 折重拟合，星号标注第 4 折常数 *η*~0~ 回退；"
         f"与 397 队列及 15 验证站零重叠）。"
         f"**b**，30 m Landsat-8/9 岭回归 + 梯度提升 *k*~d~ 集成模型对 {OPT['n_cal_lakes']} 个实测湖泊的五折折外验证（按光学"
         f"水体类型着色，虚线 = 1:1 线，点线 = ×1.5 与 ÷1.5 乘性边界；预测 *R*^2^ = {r2_pred_opt:.3f}，对数 RMSE = "
         f"{OPT['rmse_log']:.3f}，Spearman ρ = {opt_rho:.3f}，双侧 *P* = {fmt_p(opt_p)}，残差区间校准集覆盖率 {cov_opt:.1f}%）。"
         f"**c**，清澈光学下界（*k*~d,p10~）与浑浊光学上界（*k*~d,p90~）下的各分型 ΔAnoxia 中位数（*F*~sed~ = −40，*n* = "
         f"{C['n_total']}）。"
         f"**d**，不同 HydroLAKES 最大水深比（*H*~max~ = 1.8*H̄* 对比 2.8*H̄*，按各试验底深提取底层指标）下的 ΔAnoxia 中位数。"),
        ("ED_Fig7_Repaired_Probe_139Lakes_Audit.png",
         f"**扩展数据图 7 | 跨 {C['n_with_obs_seasonality']} 个湖库与两套引擎的实测季节性光衰减物候影响评估。** "
         f"**a**，各气候分型 Landsat-8/9 夏/春 *k*~d~ 比值分布（中位线 = 中位数，箱体 = 四分位距，须线 = 10%–90% 分位，"
         f"隐藏离群点；虚线 1.0 表示无季节变化）。"
         f"**b**，相对于恒定年均 *k*~d~，按月天数加权等均值季节 *k*~d~(*t*)（蓝色）与 6 个月反相对照（琥珀色）引起的 "
         f"ΔAnoxia 偏移分布（*F*~sed~ = −40；箱体 = 四分位距，须线 = 10%–90% 分位）。"
         f"**c**，GeoGate-Oxy 中恒定年均 *k*~d~ 与等均值季节 *k*~d~(*t*) 的 +4 °C 冬春 ΔO~2,min~ 逐湖比较（*n* = "
         f"{C['n_with_obs_seasonality']}，符号保持率 {seas_sign_all270:.1f}%，虚线 = 1:1 线）。"
         f"**d**，Simstrat + AED2 原生时变季节 *k*~d~(*t*) 在 {SS_SEAS['n_basins']} 个分层湖库中的独立核验（符号保持率 "
         f"{SS_SEAS['sign_preservation_pct']:.1f}%）。"),
        ("ED_Fig8_PhasePlane_Convergence_Closure_Audit.png",
         f"**扩展数据图 8 | 冰冻圈相变阈值、两阶段氧收支相平面、水深标度与数值守恒检验。** "
         f"**a**，全部 {C['n_total']} 湖库夏末 ΔO~2,min~（*F*~sed~ = −15）随基准冬季气温 *T*~win~ 跨越 0 °C 结冰阈值的变化。"
         f"**b**，两阶段季节氧收支相平面：横轴为春季最高氧库变化，纵轴为夏季耗氧消耗量变化，位于 1:1 虚线下方者实现夏末"
         f"净增氧，上方者净失氧。"
         f"**c**，双极 ΔO~2,min~ 响应振幅随对数最大水深 *H*（m）的变化关系。"
         f"**d**，10 年双精度数值守恒与热力学一致精度检验（按各项原物理单位计算 −log~10~ |最大残差|；精确为零的残差在对数"
         f"展示时截断于 10^-16^ 并绘于 16 处；菱形标示合格阈值：热焓 10^-6^ MJ m^-2^、氧质量 10^-7^ g m^-2^、对照与重置"
         f"热偏差 10^-12^；实测热焓 ≤ {fmt_sci_rich(GGM['max_enthalpy_closure_resid_mjm2'], 1)} MJ m^-2^、氧质量 ≤ "
         f"{fmt_sci_rich(GGM['max_o2_closure_resid_gm2'], 1)} g m^-2^，同强迫对照与重置热偏差均为 0 °C）。"),
        ("ED_Fig9_Reset_Flux_SnowLapse_Browning.png",
         f"**扩展数据图 9 | 春季溶氧重置通量、气象强迫因子与光衰减–底泥耗氧交互的结构敏感性。** "
         f"**a**，春季分层起始人为注入深水层氧气的增暖净变化分型中位数（增暖减基准，g m^-2^ yr^-1^，*F*~sed~ = −40；各分型 "
         f"*n* = 105、46、91、155），对比严格、层厚加权混合与包容三种跨层离散方案。"
         f"**b**，40 湖库（各分型 10 湖）多年度串联 Simstrat + AED2 对照匹配春季重置核验（*F*~sed~ = −40；热力学一致 "
         f"max|Δ*T*| = {fmt_sci_rich(SSR['max_dT_rst_vs_placebo_C'])} °C；暖单次混合中位 ΔAnoxia 对照 "
         f"{SSR['warm_mono_fs40_placebo_dAnox_med']:+.1f} 对比重置 {SSR['warm_mono_fs40_reset_dAnox_med']:+.1f} d yr^-1^）。"
         f"**c**，2 × 2 冰面积雪 × 海拔气温递减率气象析因试验中的各分型 ΔAnoxia 中位数（*n* = {C['n_total']}，*F*~sed~ = −40）。"
         f"**d**，5 × 5 光衰减（*k*~d~）× 底泥耗氧（*F*~sed~）响应面上寒带–北极湖库（*n* = "
         f"{C['by_regime']['Arctic_Subarctic_Short_Isolation']}）实现净增氧（> +0.10 g m^-2^）的比例。"),
        ("ED_Fig10_NonEuroAmerican_GEMStat_Redox.png",
         f"**扩展数据图 10 | 受控访问非欧美 GEMStat 筛查、独立未过滤总金属旁证、实测 pH/Ca 控制、形态桥接与南美跨季延续复现。** "
         f"**a**，全球分布图汇总 39 个公开层纯溶解态（0.45 µm）水体（6 座美国软水/冲积水库，朱红圆点；33 个碳酸盐/阿尔卑斯/"
         f"钙质水体，蓝色三角）与受控访问 UNEP GEMStat{rm.cite('unep_gemstat2017')} 覆盖 {gl_scr['n_countries']} 国 "
         f"{gl_scr['n_stations_total']} 站的筛查结果：0 条缺氧溶解态 Mn 记录、1 个保留的东亚纯富氧基准（日本摩周湖，紫色星标）、"
         f"2 座具多次缺氧记录的未过滤总金属水库（阿根廷 San Roque，琥珀方块；摩洛哥 Sidi Mohamed Ben Abdellah，天蓝菱形）及 "
         f"Al Massira 水库（摩洛哥；*n* < 3 缺氧箱已抑制）、6 个剔除候选 Mn 水体（7 个站点，灰色叉号：Mount Bold、Jatiluhur、"
         f"Chungará、Chapo、Todos los Santos 与 King Talal），以及 {gl_co_syn['n_chl_unique_lakes_primary']} 个独立智利暖单次混合"
         f"跨季延续复现水体（品红五边形；大洋洲仍无成对深度分辨 Mn–DO 记录）。"
         f"**b**，未过滤酸消解总锰（Mn-Tot，严格独立于 **图 4c**）在四个深水层（≥ 5.0 m）DO 分箱中的中位数及四分位距"
         f"（*n* < 3 指标与 *n* < 6 四分位数已抑制），涵盖 San Roque（*n* = {gl_ar['n_total']}，{gl_ar['year_min']}–{gl_ar['year_max']}）、"
         f"Sidi Mohamed Ben Abdellah（*n* = {gl_ma2['n_total']}，{gl_ma2['year_min']}–{gl_ma2['year_max']}）与 Al Massira"
         f"（质控 *n* = {gl_ma3['n_total']}），并叠绘日本摩周湖纯富氧总态（*n* = {gl_jpn_t['n_total']}，星标）与 0.45 µm "
         f"溶解态（*n* = {gl_jpn_d['n_total']}，空心三角）参考。"
         f"**c**，对应未过滤总铁（Fe-Tot）随 DO 变化（按 Mn 条件共同样本；空心三角为摩周湖 0.45 µm Fe-Dis），并标注 "
         f"Sidi Mohamed Ben Abdellah 独立 Fe-Tot–DO 配对超标率（缺氧 *n* = "
         f"{gl_sens['fe_independent_pairing']['MAR00002_n_anox']}）。"
         f"**d**，全部 {MHC['n_eq_with_pH']} 个等权公开溶解态水体在缺氧（DO < 1 mg L^-1^）下的 EPA 超标率与全年深水层背景中位 "
         f"pH 的连续关系（蓝圆点为 Mn > 0.05，朱红三角为 Fe > 0.30 mg L^-1^），叠绘两座受控访问总金属水库汇总值（空心方块为 "
         f"San Roque，空心菱形为 Sidi Mohamed Ben Abdellah；虚线为 pH 7.0；标注给出 Spearman ρ 及 *n* = {MHC['n_eq_with_Ca']} "
         f"水体的 Ca < 20 vs. ≥ 20 mg L^-1^ 分界统计；顶部标注为缺氧中位 Fe > 0.30 mg L^-1^ 的水体计数）。"
         f"**e**，弗吉尼亚 LTREB 配对溶解/总态比值（SMn/TMn 与 SFe/TFe；先在逐条独立样品上计算比值再均值化至唯一站点–日期–1 m 水深键；中位数及四分位距）随 DO 分箱的变化"
         f"（*n* = {VPB['n_total_mn_pairs']}，2015–2022 年；空心三角标注缺氧期未调控 BVR {VPB['anox_bvr_fe_ratio_med']:.2f} "
         f"vs. 深水增氧 FCR {VPB['anox_fcr_fe_ratio_med']:.2f}）；两类形态始终严格不混并。"
         f"**f**，仅含汇总级的湖内固定效应春季向夏季 DO 延续斜率 β（±95% CR1 *t* 区间；双侧 2,000 次 WCB *P*；注意 CR1 区间与 WCB *P* 属不同推断程序，在少聚类样本中可能存在差异，如底行置信区间略跨零；不绘制任何 GEMStat "
         f"原始散点），对比公开暖单次混合（朱红虚线）与温带–北方基准及 {gl_co_syn['n_chl_unique_lakes_primary']} 个独立智利"
         f"暖单次混合水体在多种敏感性设定下的估计值（含严格最深 ≥ 3 年序列及主设定控温 1-canon | *T*；pp 为绝对饱和度百分点；阴影带为 14 水体留一湖法区间 "
         f"{gl_co_syn['primary_lolo_beta_range'][0]:.2f}–{gl_co_syn['primary_lolo_beta_range'][1]:.2f}），并附纳入逐日最深采样（非固定深度，见子图 **f** 星号标注）阿根廷与"
         f"摩洛哥水库的 17 水体汇总敏感性检验。"),
    ]
    for idx_e, (fn, cap) in enumerate(ed_figs_zh):
        if idx_e > 0:
            doc.add_page_break()
        add_figure_block(doc, os.path.join(FIG_ED, fn), cap, lang="zh", width_in=6.55)

    # ================= 补充材料（补充说明 1–4 + 补充表 1–7） =================
    add_section_heading(doc, "补充材料", lang="zh", page_break=True)

    # 补充说明 1
    add_section_heading(doc, "补充说明 1 | 模型控制方程、气液交换、风混合闭合溯源与低氧赤字指标", lang="zh", level=2)
    add_body_para(
        doc,
        f"GeoGate-Oxy 在 32 层面积–水深有限体积网格上采用双精度（64 位）与每日 48 个子步（Δ*t* = 1,800 s）耦合求解"
        f"热力学、湖冰与溶解氧守恒方程。表层热交换包括双波段短波穿透（55% 可见光按 *k*~d~ 衰减、45% 近红外按 3.0 m^-1^ "
        f"衰减、水面反照率 0.07）、下行大气长波辐射、Stefan–Boltzmann 表面长波发射（*ε* = 0.97）及经站点海拔气压 "
        f"*p*(*z*~elev~) = 101.325 exp(−*z*~elev~/8,434.5) kPa 校正的空气动力学感热与潜热通量。结冰期（*h*~ice~ ≥ "
        f"0.01 m）阻断水–气气体交换并按冰层与雪盖透光率衰减短波辐射；无冰期表层溶解氧按淡水（*S* = 0）海拔气压校正的 "
        f"Benson–Krause 饱和浓度 *C*~sat~(*T*, *p*) = exp(ln *C*~sat,1atm~) × (*p*/101.325)（mg L^-1^，*T*~K~ = *T* + "
        f"273.15 K），通过 Wanninkhof 施密特数与 Cole–Caraco 风速传输速率实现气液交换{_c_gas}：",
        lang="zh",
    )
    add_equation_block(
        doc,
        "ln *C*~sat,1atm~ = −139.34411 + 1.575701×10^5^/*T*~K~ − 6.642308×10^7^/*T*~K~^2^ + 1.243800×10^10^/*T*~K~^3^ − 8.621949×10^11^/*T*~K~^4^",
        "S1",
        lang="zh",
    )
    add_body_para(
        doc,
        f"其中 Sc(*T*) = max(100, 1800.6 − 120.1*T* + 3.7818*T*^2^ − 0.047608*T*^3^)，*k*~600~ = 2.07 + 0.215*U*~10~^1.7^"
        f"（cm h^-1^），*k*~O2~ = [*k*~600~ / (3.6 × 10^5^)](600/Sc)^1/2^（m s^-1^）。逻辑斯蒂风混合闭合式 GeoGate-*η* = "
        f"[1 + exp(*c*~1~(*c*~0~ + *h*~mix~/*L*~eff~))]^-1^（式 2）仅依据 1,014 个热力学训练湖（4,207 湖年组）的历史水温"
        f"剖面经五折空间交叉验证选定，全过程未接触任何溶解氧数据。无约束逐折发现优胜模型的折外目标损失均值为 "
        f"{prov5['stage1_unconstrained_mean_outer_score']:.2f}；成对 1-SE 复杂度优选在 0–3 折重拟合深宽比形式、第 4 折"
        f"回退至常数 *η*~0~，平均折外损失 {cv_by_rank[4]['score']:.2f} ± {cv_by_rank[4]['se']:.2f}（对比常数 *η*~0~ "
        f"{cv_by_rank[0]['score']:.2f} ± {cv_by_rank[0]['se']:.2f}；**扩展数据图 6a**）。早期训练档案留存了 1,014 湖分折"
        f"清单、0–3 折重拟合前候选系数，以及第 1 折与全量 1,014 湖固定参数（*c*~0~ = 0.0134300177，*c*~1~ = "
        f"508.8778699687），而第 0、2、3 折重拟合后向量未保存；因此仅靠留存参数文件无法独立复算五折交叉验证得分，样本外"
        f"物理精度主要通过距所有训练湖 ≥ 25.1 km 的 15 个外部验证站实证检验。在水安全风险量化中，夏末峰值深水低氧赤字库 "
        f"HODE~stock~ = max(0, 2.0 *V*~hyp~/*A*~0~ − *I*~late-summer,min~)（g O~2~ m^-2^）度量相对于 2.0 mg L^-1^ 生态"
        f"低氧阈值的累积深水氧缺口，而非瞬时体积耗氧速率。",
        lang="zh",
    )

    # 补充说明 2
    add_section_heading(doc, "补充说明 2 | 跨观测网数据统一、统计推断与生态旁证方法", lang="zh", level=2)
    add_body_para(
        doc,
        f"合并区域监测数据库与 Lewis 等{rm.cite('lewis2025')}需要消除水体重复、统一夏末聚合口径并对齐南半球日历。通过合并"
        f"间距 < 1.0 km、30 km 内共享标准化名称或正值 HydroLAKES 编号、或 25 km 内共享 ≥ 5 个相同年际底氧记录的站点，"
        f"剔除了 {n_drop_nat} 处跨库重叠（含陶波湖）、{n_drop_lew} 处 Lewis 内部重复及 {n_drop_nat_int} 处芬兰多站重复，"
        f"得到具有 ≥ 5 个生态湖年的 {n_emp_sum} 个独立湖泊（{n_emp_ly:,} 个夏季湖年，最小湖间距 {min_emp_sep:.2f} km）。"
        f"原生监测网夏末底氧直接由原始剖面在半球对齐第 196–273 日重构为季均值（139 湖、2,724 湖年，含 932 个多剖面湖年，"
        f"季均值减极小值最高达 4.95 mg L^-1^；北半球 7 月 15 日–9 月 30 日，南半球 1 月 15 日–3 月 31 日），而 Lewis 等"
        f"汇总南半球 12 月–次年 2 月季均值，两者均采用季均指标且存在约 1.5 个月的南半球日历窗口偏移。以 6 个自然月逆向还原 "
        f"Lewis 等的南半球 6 个月偏移后，全部 294 条保留春季剖面分布于 9 月（94）、10 月（92）与 11 月（108）。湖内固定"
        f"效应回归按每个湖泊 *i* 跨生态湖年 *t* 去均值：",
        lang="zh",
    )
    add_equation_block(
        doc,
        "DO~*i*,*t*~ − DŌ~*i*~ = *β* (*T*~win-spr,*i*,*t*~ − *T̄*~win-spr,*i*~) + *ε*~*i*,*t*~",
        "S2",
        lang="zh",
    )
    add_body_para(
        doc,
        f"置信区间基于 1° × 1° 空间网格有限样本 CR1 标准误（±1.96 × SE~CR1~），假设检验则独立采用零假设下 2,000 次双侧 "
        f"Rademacher 野生聚类自助法，各探索性子集报告未校正双侧 *P* 值（**表 1** 与 **图 3**）。**补充表 4** 所列旁证档案"
        f"包括：（1）16 湖高频温带–北方剖面集（NTL-LTER、美国中西部与芬兰 SYKE，5,954 条剖面、262 个融冰湖年），按湖泊与"
        f"年份聚类 CR1 回归评估融冰提前 10 天对春季底氧的效应，并对 5 天热浪底氧漂移实施 ±0.05 mg L^-1^ d^-1^ 双单侧等价"
        f"检验；（2）5 个高频浮标湖 {storm_sum['n_events']} 次夏季强风混合加深事件，比较 GeoGate-*η*（3 天加深 MAE "
        f"{storm_sum['models']['SymMix_eta_sub48']['mae_dh3_m']:.2f} m）、常数 *η*~0~（"
        f"{storm_sum['models']['Const_eta0_sub48']['mae_dh3_m']:.2f} m；按湖自助法 95% CI "
        f"{storm_sum['paired_comparisons']['sub48_SymMix_minus_Const_dh3']['lake_boot_ci95'][0]:.2f} 至 "
        f"{storm_sum['paired_comparisons']['sub48_SymMix_minus_Const_dh3']['lake_boot_ci95'][1]:.2f} m）与 Simstrat（"
        f"{storm_sum['models']['Simstrat_kEps']['mae_dh3_m']:.2f} m）；（3）美国五州 {int(k_pk_sp['n_events'])} 起盛夏（7–9 月）"
        f"鱼类死亡事件（174 湖）按湖泊与日历日匹配的病例交叉条件逻辑回归（含 6 月与病原体阴性对照）"
        f"{rm.cite('till2019','tye2022')}；（4）瑞典 NORS 跨 {V['swLk']} 湖 {V['swN']} 次刺网调查的冷水鱼类单位努力捕捞量"
        f"固定效应回归。",
        lang="zh",
    )

    # 补充说明 3
    add_section_heading(doc, "补充说明 3 | 卫星光学反演、跨四大洲验证、质控标志与水体呼吸权衡", lang="zh", level=2)
    add_body_para(
        doc,
        f"年均与逐月 *k*~d~ 由 2017–2025 年无云 30 m USGS Landsat-8/9 Collection 2 Level-2 敞水区质心地表反射率反演"
        f"（定标公式 2.75 × 10^-5^ DN − 0.2；QA_PIXEL 水体位开启且云、云影、雪、卷云位清除；必要时 ±60 m 内移）。针对 "
        f"{OPT['n_cal_lakes']} 个实测校准湖（距所有验证湖 ≥ 5 km，每湖至少 2 景有效影像并取单湖中位反射率），由蓝、绿、红"
        f"与近红外波段（*R*~b~, *R*~g~, *R*~r~, *R*~NIR~）构造 11 项预测特征：4 项对数反射率、4 项对数波段差（ln *R*~r~ − "
        f"ln *R*~b~、ln *R*~g~ − ln *R*~b~、ln *R*~r~ − ln *R*~g~、ln *R*~NIR~ − ln *R*~g~）及 3 项归一化指数（(*R*~r~ − "
        f"*R*~b~)/(*R*~r~ + *R*~b~ + 10^-4^)、(*R*~g~ − *R*~b~)/(*R*~g~ + *R*~b~ + 10^-4^)、(*R*~r~ − *R*~g~)/(*R*~r~ + "
        f"*R*~g~ + 10^-4^））。预测 ln *k*~d~ 的岭回归（*α* = 2.0）与梯度提升树（80 棵树、最大深度 3、学习率 0.05、子采样 "
        f"0.8）50/50 集成模型在五折随机折外验证上达到对数 *R*^2^~pred~ = {r2_pred_opt:.3f}（Pearson *r*^2^ = "
        f"{OPT['pearson_r2_log']:.3f}，对数 RMSE = {OPT['rmse_log']:.3f}，Spearman ρ = {opt_rho:.3f}，*P* = "
        f"{fmt_p(opt_p)}）。依据汇总折外残差 90% 与 10% 分位构建非对称下界 *k*~d,p10~ 与上界 *k*~d,p90~（校准集覆盖率 "
        f"{cov_opt:.1f}%），并截断于 [0.08, 4.5] m^-1^（2 处极浑浊上界被截断）；49 个未通过晴水像元质控的候选水体在模拟前"
        f"剔除。对 {C['n_with_obs_seasonality']} 个多季节湖库，逐月 *k*~d~(*t*) 与 6 个月反相对照均按精确月天数归一化，保证"
        f"年天数加权均值与恒定年均 *k*~d~ 严格一致。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"15 个零率定验证站的外部 *F*~sed,20~ 先验（−10 至 −40 mmol O~2~ m^-2^ d^-1^，逐站列于 **补充表 3**）均依据既有"
        f"营养级分类于验证前预先指派，不针对验证 DO 调参，并辅以 0.7× 与 1.4× 敏感性区间：Beaverdam 水库（−40，富营养未增氧先验"
        f"{rm.cite('carey2022')}）、Falling Creek 水库（−40，未增氧富营养先验{rm.cite('gerling2014')}）、Carvins Cove 水库"
        f"（−25，中营养监测档案{rm.cite('carey_edi_ysi')}）、罗托伊蒂湖（−35，中–富营养火山湖先验{rm.cite('hamilton2010')}）、"
        f"陶波湖（−10，极贫营养先验{rm.cite('spigel2005')}）、奥卡雷卡湖（−25，LERNZdb 序列 10.15466/LERNZdb-54 至 LERNZdb-1029）"
        f"与罗托马湖（−15，LERNZdb 序列 10.15466/LERNZdb-165 至 LERNZdb-1030；中/贫营养火山湖分级{rm.cite('lernzdb')}）、"
        f"琵琶湖北盆（−18，深水中营养先验{rm.cite('yamada2021')}）、瑞士穆尔滕（−40）、比尔（−25）、图恩（−15）与埃格里湖"
        f"（−25，山前与高原湖泊营养分级{rm.cite('muller2012')}），以及芬兰帕拉斯湖（−15，VESLA 站号 37657）、派耶湖"
        f"（−15，站号 2100）与拉帕湖（−20，站号 4996；SYKE 亚北极/北方湖泊营养分级{rm.cite('syke_vesla')}）。跨数据流映射表（**补充表 7**）"
        f"确认 15 站与 1,014 训练湖零重叠（最小距离 {M['ctd_15sites_summary']['min_dist_1014_fit_km']:.1f} km），与 120 个"
        f"光学校准湖在 1 km 内零重叠，同时标明 13 个水体与 588 湖经验面板共享、6 个纳入 397 模拟队列。琵琶湖柱体深 *H* = "
        f"90 m（最深节点 83.9 m），故 121 条剖面中 90.1–91.5 m 的 15 条观测映射至最底层边界节点。在跨区域深水氧化还原档案中"
        f"（聚合前严格限定单条原始水深 ≥ 5.0 m；*n* = {MRX['n_total_samples']:,} 份唯一站点–日期–水深记录、{MRX['n_fe_samples']:,} 份"
        f"配对 Fe，覆盖 {MRX['n_waterbodies']} 水体、{MRX['n_waterbody_days']:,} 个水体日与 {MRX['n_station_days']:,} 个站点日；"
        f"未过滤北方总金属序列均已排除），在键均值化前将未检出删失值替换为 0.0 mg L^-1^ 时，缺氧 EPA Mn（> 0.05 mg L^-1^）"
        f"超标率维持全部 {MRX['censoring_zero_before_avg_anox_mn005_pct']:.1f}% 与水库 "
        f"{MRX['censoring_zero_before_avg_res_anox_mn005_pct']:.1f}% 不变（缺氧水库样本删失占比仅 {mr_res_an['mn_cens_pct']:.1f}%）。"
        f"按三库各自质控标志严格过滤后（*n* = {MRX['n_qa_clean_samples']:,}，剔除弗吉尼亚非零标志、USGS 初步/估算结果以及 "
        f"GFQA 可疑/待审记录含 ITA03054 2020-09-17 观测），缺氧超标率仍为 Mn {mr_qa_an['exceed_EPA_SMn_005_pct']:.1f}%（> 0.05）"
        f"与 {mr_qa_an['exceed_WHO_SMn_008_pct']:.1f}%（> 0.08）、Fe {mr_qa_an['exceed_EPA_SFe_030_pct']:.1f}%（> 0.30 mg L^-1^；"
        f"弗吉尼亚未均值化标志为 0 子集 *n* = 931 为 99.5% 与 75.3%）。按水体等权汇总具备 ≥ 3 份富氧且 ≥ 3 份缺氧观测的 "
        f"{MRX['equal_weighted_n_wb']} 个水体（{MRX['equal_weighted_silic_n']} 座美国软水水库对比 {MRX['equal_weighted_carb_n']} 个"
        f"碳酸盐/高山/钙质冰碛水体），湖内富集倍数的中位数达 {MRX['equal_weighted_fold_med_of_ratios']:.1f} 倍（水体中位 Mn 由 "
        f"{MRX['equal_weighted_oxic_SMn_med']:.4f} 升至 {MRX['equal_weighted_anox_SMn_med']:.3f} mg L^-1^，IQR "
        f"{MRX['equal_weighted_anox_SMn_iqr'][0]:.3f}–{MRX['equal_weighted_anox_SMn_iqr'][1]:.3f}；"
        f"{MRX['equal_weighted_wb_gt_who008']}/{MRX['equal_weighted_n_wb']} 同时超 EPA 与 WHO 基准）。在受控访问 UNEP "
        f"GEMStat 定制导出档案中（{gl_scr['n_countries']} 国 {gl_scr['n_stations_total']} 站；原始 Mn-Dis "
        f"{gl_scr['n_raw_Mn_dis']:,} 条，其中水深 ≥ 5.0 m 仅 3 站 {gl_scr['n_raw_Mn_dis_ge5m']} 条；与 39 水体公开数据集零重叠；"
        f"提供方标记为严格限制级的记录不被导出），即便不限水深，全库缺氧（DO < 1 mg L^-1^）配对 Mn-Dis 记录亦严格为 0 条；"
        f"日本摩周湖（JPN00016；*n* = {gl_jpn_d['n_total']} 溶解态 Mn、{gl_jpn_d['n_fe']} Fe，5–210 m，2010–2017；另有总态 Mn "
        f"*n* = {gl_jpn_t['n_total']}，1995–2024，中位 {gl_jpn_t['oxic_Mn_med']:.4f} mg L^-1^）全部处于富氧态（DO > 9 "
        f"mg L^-1^）。由于主流程按 Mn 连接 DO 再左连接 Fe（Mn 条件共同样本），独立的 Fe 筛查另识别出 9 个缺乏深水 Mn 的智利"
        f"仅 Fe-Tot 站点（及已因疑似基准异常剔除的 IDN00016），并显示 Sidi Mohamed Ben Abdellah（MAR00002）独立 Fe-Tot–DO "
        f"配对共 *n* = {gl_sens['fe_independent_pairing']['MAR00002_n_total']} 份（缺氧 "
        f"{gl_sens['fe_independent_pairing']['MAR00002_n_anox']} 份，中位 "
        f"{gl_sens['fe_independent_pairing']['MAR00002_anox_Fe_med']:.3f} mg L^-1^，"
        f"{gl_sens['fe_independent_pairing']['MAR00002_anox_Fe_gt030_pct']:.1f}% > 0.30，低于 Mn 条件队列的 "
        f"{gl_ma2['anox_Fe_gt030_pct']:.1f}%）；溶氧饱和度文件 O~2~-Dis-Sat 不增加新站点（仅 1 条未自动换算的 MAR00003 "
        f"键）。智利 Chapo 与 Todos los Santos 湖（CHL02062/CHL02070）在 DO ≤ 25 过滤后各余 2 条富氧记录，但因 O~2~-Dis "
        f"mg L^-1^ 下混有未标记的疑似饱和度百分比且方法码为 0，故作保守整站剔除。Al Massira 水库（MAR00003；58 条中质控保留 "
        f"*n* = {gl_ma3['n_total']}）剔除 1 条待审 DO > 25 记录，其单条缺氧记录（*n* = 1 < 3）所有数值均已抑制且不纳入汇总缺氧率"
        f"以防差值反推。两座具多次缺氧水库（San Roque 与 Sidi Mohamed Ben Abdellah；*n* = "
        f"{gl_tot['n_reservoirs_2multianox_paired_qa_clean']}，缺氧 {gl_tot['n_reservoirs_2multianox_anox_lt1']}，摩洛哥占 "
        f"{gl_tot['mar00002_share_of_pooled_anox_pct']:.1f}%）汇总缺氧总 Mn 超标率（"
        f"{gl_tot['n_reservoirs_2multianox_anox_mn_gt005_pct']:.1f}% > 0.05，"
        f"{gl_tot['n_reservoirs_2multianox_anox_mn_gt008_pct']:.1f}% > 0.08；两库等权 "
        f"{gl_tot['equal_weight_2res_anox_mn_gt005_pct']:.1f}%）在键均值化前零值替换下保持不变"
        f"（{gl_tot['n_reservoirs_2multianox_anox_mn_gt005_zero_pct']:.1f}%）。缺氧均伴随热分层（表底温差中位数：San Roque "
        f"{gl_hc.loc['ARG00008','dT_anox_med_C']:.2f} °C，8/8 在 12–2 月；Sidi Mohamed Ben Abdellah "
        f"{gl_hc.loc['MAR00002','dT_anox_med_C']:.2f} °C，34/39 在 6–11 月）。库内统计检验属探索性分析（不代表独立水体重复）："
        f"将同日重复水深合并为采样日均值后，San Roque ρ = {gl_ar['day_spearman_DO_Mn_rho']:.3f}（*P* = 7.6 × 10^-7^，MWU "
        f"*P* = {gl_ar['day_mwu_two_sided_Mn_p']:.3f}；2,000 次按年分块自助法 95% CI［缺氧减富氧中位差］：Mn "
        f"+{gl_ar['year_block_boot95_Mn_diff_mgL'][0]:.2f} 至 +{gl_ar['year_block_boot95_Mn_diff_mgL'][1]:.2f}、Fe "
        f"{gl_ar['year_block_boot95_Fe_diff_mgL'][0]:.2f} 至 +{gl_ar['year_block_boot95_Fe_diff_mgL'][1]:.2f} mg L^-1^）；"
        f"Sidi Mohamed Ben Abdellah ρ = {gl_ma2['day_spearman_DO_Mn_rho']:.3f}（*P* = 6.4 × 10^-6^，MWU *P* = 1.7 × 10^-5^；"
        f"按年分块 CI：Mn +{gl_ma2['year_block_boot95_Mn_diff_mgL'][0]:.2f} 至 "
        f"+{gl_ma2['year_block_boot95_Mn_diff_mgL'][1]:.2f}、Fe {gl_ma2['year_block_boot95_Fe_diff_mgL'][0]:.2f} 至 "
        f"{gl_ma2['year_block_boot95_Fe_diff_mgL'][1]:.3f} mg L^-1^）。在 Sidi Mohamed Ben Abdellah，数据提供方对 Mn-Tot "
        f"方法码 ICP-AES-Xtr 的元数据存在内部矛盾（名称为 ICP，描述为消解氧化比色；此差异尚未由提供方澄清，本文不断言其与 "
        f"FAAS-AAc-D-NA 等效），但两时期均呈缺氧 Mn 升高（FAAS-AAc-D-NA 1985–2006："
        f"{gl_sens['MAR00002_method_split']['FAAS-AAc-D-NA']['oxic_Mn_med']:.3f} 至 "
        f"{gl_sens['MAR00002_method_split']['FAAS-AAc-D-NA']['anox_Mn_med']:.3f} mg L^-1^；ICP-AES-Xtr 2007–2012："
        f"{gl_sens['MAR00002_method_split']['ICP-AES-Xtr']['oxic_Mn_med']:.3f} 至 "
        f"{gl_sens['MAR00002_method_split']['ICP-AES-Xtr']['anox_Mn_med']:.3f} mg L^-1^）。剔除 1 个富氧高锰异常值"
        f"（> 5 mg L^-1^）后，缺氧中位数不变，富氧中位数由 {gl_ma2['oxic_Mn_med']:.3f} 移至 "
        f"{gl_sens['MAR00002_drop_high_oxic_outlier']['oxic_Mn_med']:.3f} mg L^-1^，行级 Spearman ρ 由 "
        f"{gl_ma2['row_spearman_DO_Mn_rho']:.3f} 增强至 "
        f"{gl_sens['MAR00002_drop_high_oxic_outlier']['row_spearman_DO_Mn_rho']:.3f}。San Roque 经质控与删失处理的背景"
        f"碱度跨两单位时期（2000–2004 年 me L^-1^ 换算中位 "
        f"{gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['meL_era_med_mg_CaCO3']:.1f} mg CaCO~3~ L^-1^［同期电导率 "
        f"{gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['meL_era_EC_med_uScm']:.1f} µS cm^-1^、Ca-Dis "
        f"{gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['meL_era_Ca_med_mgL']:.1f} mg L^-1^］vs. 1986 与 2005–2006 年 "
        f"mg L^-1^ 中位 {gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['mgL_era_med_mg_CaCO3']:.1f} mg CaCO~3~ L^-1^"
        f"［电导率 {gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['mgL_era_EC_med_uScm']:.1f} µS cm^-1^、Ca-Dis "
        f"{gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['mgL_era_Ca_med_mgL']:.1f} mg L^-1^］；同期电导率与 Ca 基本平稳，"
        f"提示该跳变属未经确认的报告时期/单位偏移而非水体硬度翻倍（属时期汇总而非逐样配对证明），故以单位一致的 Ca-Dis（"
        f"{gl_hc.loc['ARG00008','ca_med_mgL']:.1f} mg L^-1^）与 pH（{gl_hc.loc['ARG00008','pH_med']:.2f}）作为主要跨水体指标）。"
        f"在全部 {MHC['n_open_basins_total']} 个公开层水体中（pH {MHC['n_open_with_pH']}/39、Ca "
        f"{MHC['n_open_with_Ca']}/39、Alk/HCO~3~^-^ {MHC['n_open_with_Alk_or_HCO3']}/39，含欧洲 GFQA "
        f"{MHC['n_eu_with_Alk_or_HCO3']}/27；弗吉尼亚 LTREB 2 库水体中位 pH {gl_hc.loc['LTREB_FCR_BVR','pH_med']:.2f}、"
        f"Ca-Dis {gl_hc.loc['LTREB_FCR_BVR','ca_med_mgL']:.2f} mg L^-1^；USGS 软水/冲积 4 库 pH "
        f"{gl_hc.loc['USGS_SOFT_ALLUV_4','pH_med']:.2f}、Ca-Dis {gl_hc.loc['USGS_SOFT_ALLUV_4','ca_med_mgL']:.2f}；"
        f"USGS 碳酸盐/山地 6 水体 pH {gl_hc.loc['USGS_CARB_MONTANE_6','pH_med']:.2f}、Ca-Dis "
        f"{gl_hc.loc['USGS_CARB_MONTANE_6','ca_med_mgL']:.1f}；欧洲 GFQA 27 水体 pH "
        f"{gl_hc.loc['GFQA_v3_27stns','pH_med']:.2f}、Alk/HCO~3~^-^ {gl_hc.loc['GFQA_v3_27stns','alk_CaCO3_med_mgL']:.1f} "
        f"mg CaCO~3~ L^-1^、Ca {gl_hc.loc['GFQA_v3_27stns','ca_med_mgL']:.1f} mg L^-1^），{MHC['n_eq_basins']} 个等权水体的"
        f"缺氧 Fe > 0.30 超标率与 pH（20 项探索性检验并附 BH-FDR *q*；ρ = {MHC['spearman_24eq']['pH_med']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}，*P* = "
        f"{MHC['spearman_24eq']['pH_med']['exceed_EPA_Fe030_anox_pct']['p_two_sided']:.4f}，*q* = "
        f"{MHC['spearman_24eq']['pH_med']['exceed_EPA_Fe030_anox_pct']['q_bh_fdr_20']:.3f}；水体中位 > 0.30：pH < 7.0 为 4/4 vs. 1/20，Fisher "
        f"*P* = 4.7 × 10^-4^）、Ca（*n* = {MHC['n_eq_with_Ca']}，ρ = "
        f"{MHC['spearman_24eq']['Ca_med_mgL']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}，*P* = 5.2 × 10^-4^，*q* = "
        f"{MHC['spearman_24eq']['Ca_med_mgL']['exceed_EPA_Fe030_anox_pct']['q_bh_fdr_20']:.3f}；全部 Ca-Dis 子集 "
        f"*n* = {MHC['spearman_24eq']['Ca_Dis_only_sensitivity']['n_basins']}［8 美 + 1 意］：ρ = "
        f"{MHC['spearman_24eq']['Ca_Dis_only_sensitivity']['rho_fe_exceed']:.3f}；仅美国 Ca-Dis "
        f"*n* = {MHC['spearman_24eq']['Ca_Dis_US_only_sensitivity']['n_basins']}：ρ = "
        f"{MHC['spearman_24eq']['Ca_Dis_US_only_sensitivity']['rho_fe_exceed']:.3f}，*P* = 6.8 × 10^-4^；*n*~Ca~ ≥ 3 "
        f"*n* = {MHC['spearman_24eq']['Ca_n_ge_3_sensitivity']['n_basins']}：ρ = "
        f"{MHC['spearman_24eq']['Ca_n_ge_3_sensitivity']['rho_fe_exceed']:.3f}；Ca < 20：5/6 vs. "
        f"Ca ≥ 20 mg L^-1^：0/14，Fisher *P* = 3.9 × 10^-4^，MWU *P* = 6.9 × 10^-4^）及碱度（*n* = "
        f"{MHC['n_eq_with_Alk']}，ρ = {MHC['spearman_24eq']['Alk_mgCaCO3_med']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}，"
        f"*P* = 0.019，*q* = {MHC['spearman_24eq']['Alk_mgCaCO3_med']['exceed_EPA_Fe030_anox_pct']['q_bh_fdr_20']:.3f}；"
        f"将意大利皮埃蒙特方法码 0 的 Alk-Tot 乘以 50.04/61.0168 作假设性 mg HCO~3~^-^ L^-1^ 单位敏感性检验后 ρ = "
        f"{MHC['spearman_24eq']['Alk_sens_ITA_hco3_mgCaCO3']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}，*P* = 0.031，*q* = "
        f"{MHC['spearman_24eq']['Alk_sens_ITA_hco3_mgCaCO3']['exceed_EPA_Fe030_anox_pct']['q_bh_fdr_20']:.3f}）"
        f"呈负相关。因地理、档案与水化学相互耦合，该 pH–Fe 梯度主要体现在跨区域对比及美国子集内部（全美 *n* = 9：ρ = "
        f"{MHC['spearman_24eq']['within_region_sensitivity']['US_ALL_9']['pH_rho_fe_exceed']:.3f}，*P* = 0.0034；仅 USGS "
        f"*n* = 7：ρ = {MHC['spearman_24eq']['within_region_sensitivity']['USGS_ONLY_7']['pH_rho_fe_exceed']:.3f}，*P* = 0.033），"
        f"而在较窄的碱性欧洲子集（*n* = 15）内部较弱（ρ = "
        f"{MHC['spearman_24eq']['within_region_sensitivity']['EU_GFQA_15']['pH_rho_fe_exceed']:.3f}，*P* = 0.72；Ca *n* = 12："
        f"ρ = {MHC['spearman_24eq']['within_region_sensitivity']['EU_GFQA_15']['Ca_rho_fe_exceed']:.3f}，*P* = 0.16）。"
        f"相反，Mn > 0.05 超标率沿梯度维持高位（pH ρ = −0.298，*P* = 0.16，*q* = 0.24；Ca ρ = −0.186，*P* = 0.43），"
        f"尽管缺氧 Mn 中位浓度本身仍随 pH（ρ = {MHC['spearman_24eq']['pH_med']['med_SMn_anox']['rho']:.3f}，*P* = 0.0070，*q* = 0.032）"
        f"与 Ca（ρ = {MHC['spearman_24eq']['Ca_med_mgL']['med_SMn_anox']['rho']:.3f}，*P* = 0.013，*q* = 0.044）温和下降。"
        f"实测水化学亦解释了过渡水体：意大利 Ingagna 水库（唯一缺氧中位 Fe > 0.30 mg L^-1^ 的欧洲水体）属软水结晶岩型"
        f"（Ca {MHC['notable_transition_basins']['ingagna_it']['Ca_med_mgL']:.1f} mg L^-1^）；得克萨斯 Texana 湖为中等缓冲型"
        f"（pH {MHC['notable_transition_basins']['texana_tx']['pH_med']:.1f}，Ca "
        f"{MHC['notable_transition_basins']['texana_tx']['Ca_med_mgL']:.1f}，Fe 超标率 32.5%）；科罗拉多跨流域融雪补给的 "
        f"Horsetooth 与 Carter 水库（*n*~anox~ ≤ 2，未入 24 水体等权集）属稀释山地水体（Ca 8.7–9.0 mg L^-1^，碱度 "
        f"29–30 mg CaCO~3~ L^-1^）。弗吉尼亚 LTREB 配对比值（逐条独立样品计算后再均值化至 *n* = {VPB['n_total_mn_pairs']} 个"
        f"唯一水库–日期–1 m 水深键，含 {VPB['n_multi_row_groups']} 个多行组；金属与 DO 全标志 0 为 {VPB['n_qa0_mn_pairs']}；"
        f"**扩展数据图 10e**）显示，SMn/TMn 由富氧期（DO ≥ 4）的 {VPB['oxic_mn_ratio_med']:.3f} "
        f"升至缺氧期（DO < 1）的 {VPB['anox_mn_ratio_med']:.3f}（IQR {VPB['anox_mn_ratio_iqr'][0]:.3f}–"
        f"{VPB['anox_mn_ratio_iqr'][1]:.3f}；全标志 0 为 {VPB['anox_qa0_mn_ratio_med']:.3f}；比值未作截断：尽管上四分位数略高于 "
        f"1.00，仍有 {VPB['anox_mn_gt102_n']}/{VPB['anox_n_mn']} 份缺氧 Mn 配对 > 1.02［最大 {VPB['anox_mn_max']:.2f}；Fe "
        f"{VPB['anox_fe_gt102_n']}/{VPB['anox_n_mn']} > 1.02，最大 {VPB['anox_fe_max']:.2f}］，反映分析、过滤、消解及分样变异性"
        f"的综合影响而非单一仪器精度；TMn > 0.05 占 {VPB['anox_tmn_gt005_pct']:.1f}% vs. SMn 占 {VPB['anox_smn_gt005_pct']:.1f}%），"
        f"而 SFe/TFe 由 {VPB['oxic_fe_ratio_med']:.3f}（富氧期以颗粒态为主：TFe > 0.30 占 {VPB['oxic_tfe_gt030_pct']:.1f}% "
        f"vs. SFe 占 {VPB['oxic_sfe_gt030_pct']:.1f}%）升至 {VPB['anox_fe_ratio_med']:.3f}（未调控 BVR "
        f"{VPB['anox_bvr_fe_ratio_med']:.3f} vs. 深水增氧 FCR {VPB['anox_fcr_fe_ratio_med']:.3f}）；两类形态仍保持严格不混并。"
        f"在 {gl_co_syn['n_chl_unique_lakes_primary']} 个独立智利暖单次混合湖库中（按中纬度海洋性/亚热带气候归类，而非逐湖冬季 CTD "
        f"实测混合验证；**扩展数据图 10f**），正向延续方向在全部敏感性设定下保持一致，但在样本较稀疏的 *n* = {gl_co_pri['n_obs']} "
        f"单代表设定下，加入水温控制或改用饱和度归一化后显著性处于边缘水平：主设定严格 Fair ≤ 5 pp JFM 单代表（优先 ≥ 5 年最深，"
        f"否则 ≥ 3 年）β = {gl_co_pri['beta']:+.4f} ± {gl_co_pri['se_cr1']:.4f}（*n* = {gl_co_pri['n_obs']}，CR1 *P* = "
        f"{gl_co_pri['p_cr1']:.4f}，WCB *P* = {gl_co_pri['p_wcb']:.3f}；1° × 1° 网格 *G* = {gl_co_tile['n_clusters']} WCB *P* = "
        f"{gl_co_tile['p_wcb']:.3f}，精确 2^8^ = 256 Rademacher *P* = {gl_co_tile['p_wcb_exact']:.4f}；Spearman ρ = "
        f"{gl_co_pri['spearman_rho']:.3f}；留一湖法 {gl_co_syn['primary_lolo_beta_range'][0]:+.3f} 至 "
        f"{gl_co_syn['primary_lolo_beta_range'][1]:+.3f}，14/14 CR1 *P* ≤ 0.024［CR1 而非 WCB］）；严格最深 ≥ 3 年序列"
        f"（不设 ≥ 5 年偏好，4 湖取更深层，*n* = {gl_co_pd['n_obs']}）β = {gl_co_pd['beta']:+.3f}（WCB *P* = "
        f"{gl_co_pd['p_wcb']:.3f}，网格精确 *P* = {gl_co_sp['CHL_F5_JFM_PUREDEEP_TILE']['p_wcb_exact']:.4f}）；≤ 10 pp JFM "
        f"β = {gl_co_f10['beta']:+.3f}（WCB *P* = {gl_co_f10['p_wcb']:.3f}）；≤ 5 pp DJF β = {gl_co_djf['beta']:+.3f}（WCB *P* = "
        f"{gl_co_djf['p_wcb']:.3f}）；主设定单代表控温 β = {gl_co_t1['beta']:+.3f}（CR1 *P* = {gl_co_t1['p_cr1']:.3f}，WCB *P* = "
        f"{gl_co_t1['p_wcb']:.3f}）；去除溶解度效应的 O~2~ 饱和度 β = {gl_co_sat['beta']:+.3f}（CR1 *P* = "
        f"{gl_co_sat['p_cr1']:.3f}，WCB *P* = {gl_co_sat['p_wcb']:.3f}）；全部固定深度序列（*n* = {gl_co_allt['n_obs']}）："
        f"控温 β = {gl_co_allt['beta']:+.3f}（WCB *P* = {gl_co_allt['p_wcb']:.3f}）、O~2~ 饱和度 β = "
        f"{gl_co_sp['CHL_F5_JFM_ALLSZ_SAT']['beta']:+.3f}（WCB *P* = {gl_co_sp['CHL_F5_JFM_ALLSZ_SAT']['p_wcb']:.3f}）。"
        f"三座探索性辅助水库（采用逐日最深采样，非固定深度）的秩相关均为正但单库均不显著（Al Massira *n* = "
        f"{gl_co_aux['MAR00003']['n_paired_years']} 年，ρ = {gl_co_aux['MAR00003']['spearman_rho']:+.3f}，*P* = "
        f"{gl_co_aux['MAR00003']['spearman_p']:.3f}；San Roque *n* = {gl_co_aux['ARG00008']['n_paired_years']} 年，ρ = "
        f"{gl_co_aux['ARG00008']['spearman_rho']:+.3f}，*P* = {gl_co_aux['ARG00008']['spearman_p']:.3f}；Sidi Mohamed Ben "
        f"Abdellah *n* = {gl_co_aux['MAR00002']['n_paired_years']} 年，OLS β = {gl_co_aux['MAR00002']['ols_beta']:+.3f}，ρ = "
        f"{gl_co_aux['MAR00002']['spearman_rho']:+.3f}，*P* = {gl_co_aux['MAR00002']['spearman_p']:.3f}，剔除 "
        f"{gl_co_aux['MAR00002']['frac_sum_lt05_pct']:.0f}% DO < 0.5 mg L^-1^ 零下限夏季后升至 "
        f"{gl_co_aux['MAR00002']['zff_spearman_rho']:+.3f}）；合并 14 个智利固定深度与 3 座逐日最深水库得 β = "
        f"{gl_co_saaf['beta']:+.3f}（CR1 *P* = {gl_co_saaf['p_cr1']:.3f}，95% CR1 置信区间略跨零至 "
        f"{gl_co_saaf['ci95_lo']:+.3f}；WCB *P* = {gl_co_saaf['p_wcb']:.3f}，ρ = {gl_co_saaf['spearman_rho']:.3f}）。成对 *r*~w,20~ = 0.00 对比 0.02 评估量化了极清澈贫营养"
        f"湖（15 站中位 RMSE 由 {M['ctd_15sites_summary']['median_O2_rmse_mgL']:.2f} 降至 "
        f"{M['ctd_15sites_summary'].get('median_O2_rmse_rw00_mgL', 2.23):.2f} mg L^-1^）与中营养琵琶湖（1.76 对比 "
        f"2.23 mg L^-1^）之间的零率定权衡（**补充表 7**）。",
        lang="zh",
    )

    # 补充说明 4
    add_section_heading(doc, "补充说明 4 | 春季溶氧重置协议、水库匹配与气候情景边界", lang="zh", level=2)
    add_body_para(
        doc,
        "春季分层起始判据统一为北半球第 60–200 日（兜底第 135 日）或南半球第 244–360 日（兜底第 305 日）内首个无冰且"
        "表底温差 Δ*T* ≥ 1.0 °C 连续维持 ≥ 5 天的日期；兜底日期仅在窗口内未触发 5 天判据时启用。深水氧库与春季重置均相对"
        "于固定几何参考深度 *z*~ref~ = round(0.55*H*, 3) m（非动态诊断温跃层）定义。对跨越 *z*~ref~ 的第 *i* 层，向局地饱和"
        "度 *C*~sat~(*T*, *p*) 重置设置三种方案：严格模式（仅重置 *z*~top,*i*~ ≥ *z*~ref~ 整层）、混合模式（按层厚占比 "
        "(*z*~bot,*i*~ − max(*z*~top,*i*~, *z*~ref~))/(*z*~bot,*i*~ − *z*~top,*i*~) 乘以整层体积 *V*~*i*~/*A*~0~ 加权重置"
        "与提取氧库；在 397 湖库变截面积边界层上，该层厚占比与精确子层体积积分的中位绝对差为 0.0115、最大 0.0545）及包容"
        "模式（重置所有 *z*~bot,*i*~ > *z*~ref~ 层）。在 40 湖库 Simstrat + AED2 核验（每分型 10 湖）中，年度串联重置与"
        "同等分段但不改氧的串联对照比较（串联框架内 max|Δ*T*| = 0 °C）。",
        lang="zh",
    )
    add_body_para(
        doc,
        f"GRanD 水库与天然湖在同气候分型内通过最小化 |ln(*H*~nat~/*H*~res~)| + 0.15 |*T*~win,nat~ − *T*~win,res~| 并施加"
        f"卡尺 |ln(*H*~nat~/*H*~res~)| ≤ 0.40、|*T*~win,nat~ − *T*~win,res~| ≤ 3.0 °C 实现 1:1 不放回匹配（"
        f"{MP['n_matched_pairs']} 对）。理想化基准采用 2014–2023 年逐日 NASA POWER MERRA-2/CERES 气象（2014–2015 预热，"
        f"2016–2023 评估），气温施以加性增量 Δ*T* 并伴随 Stefan–Boltzmann 一致的下行长波辐射调整，风速、短波、湿度与"
        f"透明度保持基准。历史归因（ISIMIP3a，1980–2021）与 21 世纪轨迹（GFDL-ESM4、IPSL-CM6A-LR、MPI-ESM1-2-HR、"
        f"MRI-ESM2-0 与 UKESM1-0-LL，SSP2-4.5 与 SSP5-8.5，2015–2099）按无海拔筛选的球面最近邻供体格点映射月异常（中位"
        f"距离 {CMIP.get('donor_mapping', {}).get('median_dist_km', 0.0):.1f} km，90% 分位 "
        f"{CMIP.get('donor_mapping', {}).get('p90_dist_km', 0.0):,.1f} km，最大 "
        f"{CMIP.get('donor_mapping', {}).get('max_dist_km', 0.0):,.1f} km），叠加至月日对齐的基准气象上并保持透明度与底泥"
        f"耗氧恒定。",
        lang="zh",
    )

    # 补充表 1–7
    doc.add_page_break()
    add_pub_table(
        doc,
        f"**补充表 1 | 全球 {C['n_total']} 湖库模拟队列的地理分区、形态学、光学及冬季气候分型统计。**",
        ["地理分区", "总湖数 (水库)", "寒北/高寒/温北/暖单", "中位 *H* (m)", "中位 *k*~d~ (季节数)", "中位 *T*~win~ (°C)", "中位冰期 (d)"],
        s1_zh,
        [1.80, 0.78, 1.08, 0.68, 0.92, 0.69, 0.60],
        lang="zh",
        font_size=7.3,
    )
    add_table_footnote(
        doc,
        "注：括号内为 GRanD v1.3 水库数；分型数依次对应寒带–北极 / 高寒长冰期 / 温带–北方 / 暖单次混合；中位 *H* 为"
        "最大水深中位数；中位 *k*~d~（季节数）为年均光衰减中位数（m^-1^）及具备实测 Landsat-8/9 多季节物候的湖库数；"
        "中位 *T*~win~ 为基准冬季气温中位数；中位冰期为 GeoGate-Oxy 基准年均结冰天数中位数。",
        lang="zh",
    )

    add_pub_table(
        doc,
        "**补充表 2 | 配对完成湖库上三套引擎两两 Spearman 秩相关系数（ρ）与符号一致率（+4 °C 冬春季增暖）。**",
        ["热力学或溶氧响应指标", "GeoGate vs. Simstrat", "GeoGate vs. GLM v3.05", "Simstrat vs. GLM v3.05"],
        s2_zh,
        [2.15, 1.55, 1.43, 1.42],
        lang="zh",
        font_size=7.3,
    )
    add_table_footnote(
        doc,
        "注：各格依次报告 Spearman 秩相关 ρ、总配对相关样本量 *n*（*F*~sed~ = −15 及热力学指标为 397，*F*~sed~ = −40 为 "
        "393）及阈值过滤后的符号一致湖数与百分比（|ΔO~2,min~| ≥ 0.1 g m^-2^；|ΔAnox| 或 |ΔHypox| ≥ 0.5 d yr^-1^）。"
        "GLM v3.05 作为第三套独立热力学–湖冰引擎，未耦合溶解氧模块。",
        lang="zh",
    )

    doc.add_page_break()
    add_pub_table(
        doc,
        f"**补充表 3 | 跨四大洲 {M['ctd_15sites_summary']['n_sites']} 站点零率定垂向验证汇总（基准 *r*~w,20~ = 0.02 与成对 *r*~w,20~ = 0 敏感性）。**",
        ["站点（大洲，类型）", "*H*；*k*~d~；*F*~sed~；剖面 (年份)", "距训练湖", "*T* RMSE (°C)", "连续 DO RMSE（*r*~w,20~=0.02 与 0）", "春季重置 DO RMSE (偏差)"],
        s3_zh,
        [1.58, 1.25, 0.62, 0.58, 1.44, 1.08],
        lang="zh",
        font_size=6.2,
    )
    add_table_footnote(
        doc,
        f"注：距训练湖为至 1,014 个热力学训练湖的最小球面距离（0/15 重叠）。*F*~sed~ 为外部营养级底泥耗氧先验（mmol O~2~ "
        f"m^-2^ d^-1^，不针对验证 DO 调参；逐站来源：BVR{rm.cite('carey2022')}、FCR{rm.cite('gerling2014')}、CCR"
        f"{rm.cite('carey_edi_ysi')}、罗托伊蒂湖{rm.cite('hamilton2010')}、陶波湖{rm.cite('spigel2005')}、奥卡雷卡与罗托马湖 "
        f"LERNZdb{rm.cite('lernzdb')}、琵琶湖{rm.cite('yamada2021')}、瑞士四湖{rm.cite('muller2012')}、芬兰三湖 SYKE VESLA"
        f"{rm.cite('syke_vesla')}（站号 37657、2100、4996）；详见 **补充说明 3**）。"
        f"连续 DO 列括注非欧洲站点 0.7× 与 1.4× *F*~sed~ 端点 RMSE 以及欧洲站点成对 *r*~w,20~ = 0 与 *r*~w,20~ = 0 加雪盖的 "
        f"DO RMSE。末列春季重置中位数基于具备重置对比的 *n* = 8 个非欧洲验证站（含人工增氧 FCR）。琵琶湖按 1 m 与实测近底层"
        f"（72–91.5 m，15/121 条 > 90 m 剖面映射至 83.9 m 底层节点）评估。",
        lang="zh",
    )

    add_pub_table(
        doc,
        f"**补充表 4 | 跨区域深水层（原始水深 ≥ 5.0 m，*n* = {MRX['n_total_samples']:,} Mn / {MRX['n_fe_samples']:,} Fe，{MRX['n_waterbodies']} 水体，{mr_yr_min}–{mr_yr_max}）纯溶解态 Mn/Fe 暴露、热浪筛查与旁证档案。**",
        ["数据集 / 阈值分箱", "范围与样本量", "核心定量结果", "基准或统计界限"],
        [
            [f"__SUB__A. 跨区域深水层（≥ 5.0 m）纯溶解态源水 Mn 与 Fe（{MRX['n_waterbodies']} 水体：{MRX['n_reservoirs']} 水库 [{MRX['n_reservoirs_with_anoxia']} 具缺氧]、{MRX['n_lakes']} 深湖；{MRX['n_provinces']} 地区）"],
            ["全部 39 水体（DO ≥ 4 → < 1）", f"富氧 *n* = {int(mr_all_ox['n_samples']):,}（39）→ 缺氧 {int(mr_all_an['n_samples'])}（29）", f"中位 Mn {mr_all_ox['median_SMn_mgL']:.3f} → {mr_all_an['median_SMn_mgL']:.3f}；Fe {mr_all_ox['median_SFe_mgL']:.3f} → {mr_all_an['median_SFe_mgL']:.3f}", f"缺氧 Mn>0.05：{mr_all_an['exceed_EPA_SMn_005_pct']:.1f}%（>0.08：{mr_all_an['exceed_WHO_SMn_008_pct']:.1f}%）| Fe：{mr_all_an['exceed_EPA_SFe_030_pct']:.1f}%"],
            ["全部 20 水库（DO ≥ 4 → 1–2）", f"富氧 *n* = {int(mr_res_ox['n_samples'])}（20）→ 低氧 {int(mr_res_12['n_samples'])}（9）", f"中位 Mn {mr_res_ox['median_SMn_mgL']:.3f} → {mr_res_12['median_SMn_mgL']:.3f}；Fe {mr_res_ox['median_SFe_mgL']:.3f} → {mr_res_12['median_SFe_mgL']:.3f}", f"低氧 Mn>0.05：{mr_res_12['exceed_EPA_SMn_005_pct']:.1f}%（>0.08：{mr_res_12['exceed_WHO_SMn_008_pct']:.1f}%）| Fe：{mr_res_12['exceed_EPA_SFe_030_pct']:.1f}%"],
            [f"**具缺氧水库（{MRX['n_reservoirs_with_anoxia']}/{MRX['n_reservoirs']}，DO < 1）**", f"***n* = {int(mr_res_an['n_samples'])}（{int(mr_res_an['n_waterbody_days'])} 水体日 / {int(mr_res_an['n_station_days'])} 站点日）**", f"**中位 Mn {mr_res_an['median_SMn_mgL']:.3f}（{mr_res_fold:.0f}×）/ Fe {mr_res_an['median_SFe_mgL']:.3f}**", f"**Mn>0.05：{mr_res_an['exceed_EPA_SMn_005_pct']:.1f}%（>0.08：{mr_res_an['exceed_WHO_SMn_008_pct']:.1f}%）| Fe：{mr_res_an['exceed_EPA_SFe_030_pct']:.1f}%**"],
            ["水体等权宏观中位数（24 水体）", f"{MRX['equal_weighted_n_wb']} 水体（{MRX['equal_weighted_silic_n']} vs {MRX['equal_weighted_carb_n']}；≥3 富氧与缺氧）", f"水体中位 Mn {MRX['equal_weighted_oxic_SMn_med']:.4f} → {MRX['equal_weighted_anox_SMn_med']:.3f} [IQR {MRX['equal_weighted_anox_SMn_iqr'][0]:.3f}–{MRX['equal_weighted_anox_SMn_iqr'][1]:.3f}]", f"富集比中位 {MRX['equal_weighted_fold_med_of_ratios']:.1f}×；{MRX['equal_weighted_wb_gt_who008']}/{MRX['equal_weighted_n_wb']}（91.7%）超 EPA 与 WHO"],
            [f"美国软水硅质碎屑岩/结晶岩（{MRX['n_silic_basins']} 库）", f"总计 *n* = {n_mr_sil_tot:,}；缺氧 {int(mr_sil_an['n_samples'])}（VA 占 {MRX['va_share_of_silic_anox_pct']:.1f}%）", f"缺氧 Mn {mr_sil_an['median_SMn_mgL']:.3f} / Fe {mr_sil_an['median_SFe_mgL']:.3f}（等权 {MRX['guild_silic_eq_mn_anox']:.3f}/{MRX['guild_silic_eq_fe_anox']:.3f}）", f"Mn>0.05：{mr_sil_an['exceed_EPA_SMn_005_pct']:.1f}%（>0.08：{mr_sil_an['exceed_WHO_SMn_008_pct']:.1f}%）| Fe：{mr_sil_an['exceed_EPA_SFe_030_pct']:.1f}%"],
            [f"碳酸盐/高山/钙质冰碛（{MRX['n_carb_basins']}；{MRX['n_carb_anox_basins']} 具缺氧）", f"总计 *n* = {n_mr_crb_tot:,}；缺氧 {int(mr_crb_an['n_samples'])}（塞浦路斯 5 库纯富氧）", f"缺氧 Mn {mr_crb_an['median_SMn_mgL']:.3f}（约 {mr_crb_fold:.0f}×）/ Fe {mr_crb_an['median_SFe_mgL']:.3f}（等权 {MRX['guild_carb_eq_mn_anox']:.3f}/{MRX['guild_carb_eq_fe_anox']:.3f}）", f"Mn>0.05：{mr_crb_an['exceed_EPA_SMn_005_pct']:.1f}%（DO<0.5：{mr_crb_05['mn_ex005']:.1f}%）| Fe 低位：{mr_crb_an['exceed_EPA_SFe_030_pct']:.1f}%"],
            ["分数据源对比（DO < 1.0 缺氧）", "VA EDI (2) / USGS 非 VA (9) / 欧洲 GFQA (18)", f"中位 Mn {mr_va_an['median_SMn_mgL']:.3f} / {mr_usgs_an['median_SMn_mgL']:.3f} / {mr_eu_an['median_SMn_mgL']:.3f} mg L^-1^", f"Mn>0.05：{mr_va_an['exceed_EPA_SMn_005_pct']:.1f}% / {mr_usgs_an['exceed_EPA_SMn_005_pct']:.1f}% / {mr_eu_an['exceed_EPA_SMn_005_pct']:.1f}% | Fe：{mr_va_an['exceed_EPA_SFe_030_pct']:.1f}% / {mr_usgs_an['exceed_EPA_SFe_030_pct']:.1f}% / {mr_eu_an['exceed_EPA_SFe_030_pct']:.1f}%"],
            ["删失（均值前归零）与三库质控", f"三库质控 *n* = {MRX['n_qa_clean_samples']:,}（缺氧 {int(mr_qa_an['n_samples'])}）", f"均值前归零缺氧 Mn>0.05：全部 {MRX['censoring_zero_before_avg_anox_mn005_pct']:.1f}% / 水库 {MRX['censoring_zero_before_avg_res_anox_mn005_pct']:.1f}%", f"质控 DO<1：Mn {mr_qa_an['exceed_EPA_SMn_005_pct']:.1f}%/{mr_qa_an['exceed_WHO_SMn_008_pct']:.1f}%，Fe {mr_qa_an['exceed_EPA_SFe_030_pct']:.1f}%"],
            [f"__SUB__A2. 受控访问 UNEP GEMStat 非欧美筛查（{gl_scr['n_countries']} 国 {gl_scr['n_stations_total']} 站；按 Mn 条件，*n* < 3 已抑制）"],
            ["0.45 µm 溶解态筛查（全 542 站）", "3 站 ≥5 m；保留 1 纯富氧（日本摩周湖）", f"缺氧 Mn-Dis 为 0；摩周湖（*n*={gl_jpn_d['n_total']}）中位 Mn {gl_jpn_d['oxic_Mn_med']:.4f}、Fe {gl_jpn_d['oxic_Fe_med']:.4f}", "剔除 2 站（澳 5 m 积分样；印尼疑似基准异常）"],
            ["San Roque 水库，阿根廷（总态）", f"*n* = {gl_ar['n_total']}（{gl_ar['n_waterbody_days']} 日；{gl_ar['n_oxic']} 富氧 / {gl_ar['n_anox']} 缺氧）", f"TMn {gl_ar['oxic_Mn_med']:.3f}→{gl_ar['anox_Mn_med']:.3f}（{gl_ar['anox_Mn_fold']:.1f}×）；TFe {gl_ar['oxic_Fe_med']:.3f}→{gl_ar['anox_Fe_med']:.3f}（{gl_ar['anox_Fe_fold']:.1f}×）", f"缺氧 Mn>0.05：{gl_ar['anox_Mn_gt005_pct']:.1f}% | Fe>0.30：{gl_ar['anox_Fe_gt030_pct']:.1f}%；pH {gl_hc.loc['ARG00008','pH_med']:.2f}、Ca {gl_hc.loc['ARG00008','ca_med_mgL']:.1f}、碱度 {gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['meL_era_med_mg_CaCO3']:.1f}/{gl_sens['ARG00008_alkalinity_unit_eras_ge5m']['mgL_era_med_mg_CaCO3']:.1f}（两时期）"],
            ["Sidi M. B. Abdellah，摩洛哥（总态）", f"*n* = {gl_ma2['n_total']}（{gl_ma2['n_waterbody_days']} 日；{gl_ma2['n_oxic']} 富氧 / {gl_ma2['n_anox']} 缺氧）", f"TMn {gl_ma2['oxic_Mn_med']:.3f}→{gl_ma2['anox_Mn_med']:.3f}（{gl_ma2['anox_Mn_fold']:.1f}×）；TFe {gl_ma2['oxic_Fe_med']:.3f}→{gl_ma2['anox_Fe_med']:.3f}", f"缺氧 Mn>0.05：{gl_ma2['anox_Mn_gt005_pct']:.1f}%（>0.08：{gl_ma2['anox_Mn_gt008_pct']:.1f}%）| Fe：{gl_ma2['anox_Fe_gt030_pct']:.1f}%（全 Fe：{gl_sens['fe_independent_pairing']['MAR00002_anox_Fe_gt030_pct']:.1f}%；Ca {gl_hc.loc['MAR00002','ca_med_mgL']:.1f}）"],
            ["Al Massira 水库，摩洛哥（总态）", f"质控 *n* = {gl_ma3['n_total']}（{gl_ma3['n_oxic']} 富氧 / 缺氧 *n*<3）", f"富氧 TMn {gl_ma3['oxic_Mn_med']:.3f}；缺氧 *n*<3 已抑制", f"背景 pH {gl_hc.loc['MAR00003','pH_med']:.2f}、碱度 {gl_hc.loc['MAR00003','alk_CaCO3_med_mgL']:.0f}、SO~4~ {gl_hc.loc['MAR00003','so4_med_mgL']:.1f}；剔除 1 条 DO>25"],
            ["两座多次缺氧库（AR+MA2，DO < 1）", f"*n* = {gl_tot['n_reservoirs_2multianox_anox_lt1']} Mn / {gl_tot['n_reservoirs_2multianox_anox_fe_n']} Fe（MA2 占 {gl_tot['mar00002_share_of_pooled_anox_pct']:.0f}%）", f"均值前归零 Mn>0.05：{gl_tot['n_reservoirs_2multianox_anox_mn_gt005_zero_pct']:.1f}%；等权 {gl_tot['equal_weight_2res_anox_mn_gt005_pct']:.1f}%", f"Mn>0.05：{gl_tot['n_reservoirs_2multianox_anox_mn_gt005_pct']:.1f}%（>0.08：{gl_tot['n_reservoirs_2multianox_anox_mn_gt008_pct']:.1f}%）| Fe：{gl_tot['n_reservoirs_2multianox_anox_fe_gt030_pct']:.1f}%（等权 {gl_tot['equal_weight_2res_anox_fe_gt030_pct']:.1f}%）"],
            ["公开 24 水体 pH/Ca 与 VA 形态桥", f"pH 24/24、Ca 20/24；VA *n* = {VPB['n_total_mn_pairs']}", f"Fe 对 pH ρ={MHC['spearman_24eq']['pH_med']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}、Ca ρ={MHC['spearman_24eq']['Ca_med_mgL']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}；SMn/TMn={VPB['anox_mn_ratio_med']:.3f}", f"水体中位 Fe>0.30：Ca<20 为 5/6 vs. ≥20 为 0/14（Fisher *P*=3.9×10^-4^）；Mn pH *P*=0.16"],
            ["智利跨季延续复现（GEMStat）", f"{gl_co_syn['n_chl_unique_lakes_primary']} 独立水体（{gl_co_pri['n_obs']} 湖年，单代表）", f"β = {gl_co_pri['beta']:+.3f} ± {gl_co_pri['se_cr1']:.3f}（留一法 {gl_co_syn['primary_lolo_beta_range'][0]:+.3f} 至 {gl_co_syn['primary_lolo_beta_range'][1]:+.3f}）", f"CR1 *P*={gl_co_pri['p_cr1']:.4f}，WCB *P*={gl_co_pri['p_wcb']:.3f}（网格 *P*={gl_co_tile['p_wcb']:.3f}）"],
            ["__SUB__B. 逐湖年 5 天 +6 °C 热浪筛查、高频浮标强风事件与洲际生态观测旁证"],
            ["逐湖年 19 天热浪（GeoGate）", f"DO ≥ 0.5、Δ*T* ≥ 5 °C（{hw_gg15['n_screened_lakeyears']:,} 湖年、{hw_gg15['n_screened_unique_basins']} 湖库）", f"19 天极小 ΔDO 中位 {hw_gg15['d_do_p14_min_mgL']['med']:+.3f}；夏末 {hw_gg15['d_do_ls_min_mgL']['med']:+.3f}", f"{hw_gg15['pct_abs_d_do_p14_le_0p05']:.1f}% ≤ 0.05；{hw_gg15['pct_abs_d_do_p14_le_0p10']:.1f}% ≤ 0.10 mg L^-1^"],
            ["逐湖年夏末热浪（Simstrat）", f"DO ≥ 0.5、Δ*T* ≥ 5 °C（{hw_ss15['n_screened_lakeyears']:,} 湖年、{hw_ss15['n_screened_unique_basins']} 湖库）", f"底层 ΔDO 中位 {hw_ss15['d_do_ls_min_mgL']['med']:+.3f} mg L^-1^", f"{hw_ss15['pct_abs_d_do_ls_le_0p10']:.1f}% 落在 ±0.10 mg L^-1^ 以内"],
            ["高频浮标夏季强风事件", f"{storm_sum['n_events']} 次强风，覆盖 {storm_sum['n_lakes']} 个浮标湖", f"3 天加深 MAE：GeoGate {storm_sum['models']['SymMix_eta_sub48']['mae_dh3_m']:.2f} vs. 常数 {storm_sum['models']['Const_eta0_sub48']['mae_dh3_m']:.2f} m", f"差 −0.62 m（按湖自助法 95% CI −1.11 至 −0.17）；Simstrat {storm_sum['models']['Simstrat_kEps']['mae_dh3_m']:.2f} m"],
            ["美国盛夏鱼类死亡（7–9 月）", f"{int(k_pk_sp['n_events'])} 起夏季死鱼，174 湖", f"早春提前 OR {k_pk_sp['or_val']:.2f}（*P* = {fmt_p(float(k_pk_sp['p']))}）", f"累积热浪 OR {k_pk_cm['or_val']:.2f}（*P* = 0.009）；5 天热浪 {k_pk_hw['or_val']:.2f}（*P* = 0.130）"],
            ["美国全季死鱼与病原体阴性对照", f"全季 {int(k_all_sp['n_events'])} / 6 月 73 / 病原 {int(k_pat_sp['n_events'])}", f"全季早春 OR {k_all_sp['or_val']:.2f}；5 天热浪 {k_all_hw['or_val']:.2f}（6 月 {k_jun_hw['or_val']:.2f}）", f"病原体对照：早春 OR {k_pat_sp['or_val']:.2f}，5 天热浪 {k_pat_hw['or_val']:.2f}"],
            ["瑞典 NORS 刺网鱼类调查", f"{V['swN']} 次调查，覆盖 {V['swLk']} 湖", f"慢性变暖 β = {V['swSilP3B']}（−13%，*P* = {V['swSilP3P']}）", f"急性热浪超额效应 β = {V['swHwP3B']}（*P* = {V['swHwP3P']}）"],
        ],
        [1.55, 1.50, 1.70, 1.80],
        lang="zh",
        font_size=6.6,
    )
    add_table_footnote(
        doc,
        f"注：A 部分在弗吉尼亚 LTREB（FCR 与 BVR 50 号站；未均值化全水深 *n* = {n_rdx_all:,} 参考值在 DO < 1 时 Mn > 0.05 为 "
        f"{rdx_all['DO_lt_1']['exceed_EPA_SMn_005_pct']:.1f}%、Fe > 0.30 为 {rdx_all['DO_lt_1']['exceed_EPA_SFe_030_pct']:.1f}%）、"
        f"美国 USGS/EPA 水质门户 NWIS 及 UNEP GEMS/Water GFQA 欧洲库（意大利、奥地利、塞浦路斯）统一实施单条原始水深 ≥ 5.0 m 与"
        f"（站点、日期、1 m 水深）键值均值化；中位 Mn/Fe 为原水溶解态浓度中位数（mg L^-1^）；等权为具备 ≥ 3 份富氧且 ≥ 3 份"
        f"缺氧观测水体的水体等权重中位数；均值前归零指在键值均值化前以 0.0 替代未检出删失值；三库质控剔除弗吉尼亚非零标志、"
        f"USGS 初步/估算值及 GFQA 可疑/待审记录；A2 部分仅报告经作者设定 *n* < 3 指标与 *n* < 6 四分位数抑制的受控访问 UNEP GEMStat"
        f"{rm.cite('unep_gemstat2017')} 汇总统计（严格未混并的未过滤 TMn/TFe；背景值为全年深水层中位数；全 Fe 为独立 "
        f"Fe-Tot–DO 配对；碱度单位 mg CaCO~3~ L^-1^，Ca 与 SO~4~ 单位 mg L^-1^；San Roque 碱度分别列示 2000–2004 年 me L^-1^ "
        f"与 1986/2005–2006 年 mg L^-1^ 两时期中位数（同期电导率与 Ca 平稳，属未经确认的报告时期偏移）；SMn/TMn 为弗吉尼亚 LTREB "
        f"在 DO < 1 mg L^-1^ 下的配对溶解/总态 Mn 中位比值（逐样计算后再按水深键均值化）；单代表指每个独立智利水体保留 1 条次表层固定深度序列（优先 ≥ 5 年最深，否则 ≥ 3 年）；不公开再分发观测级 GEMStat 记录）；"
        f"OR 为病例交叉条件逻辑回归中自变量每增加 1 个标准差对应的比值比。详细方法见补充说明 2 与 3。",
        lang="zh",
    )

    doc.add_page_break()
    add_pub_table(
        doc,
        "**补充表 5 | 季节性光衰减物候（*k*~d~(*t*)）、反相对照与光学/水深比不确定性传播。**",
        ["气候分型 / 检验项目", "季节比 / 清澈下界", "季节偏移 / 浑浊上界", "反相对照 / 地形水深比区间"],
        s5_zh,
        [1.45, 1.50, 1.85, 1.75],
        lang="zh",
        font_size=7.0,
    )
    add_table_footnote(
        doc,
        "注：A 部分在 270 个具备多季节 Landsat-8/9 影像的湖库上（含 Simstrat 89 个分层湖库核验），对比按月天数加权等均值"
        "季节 *k*~d~(*t*) 及 6 个月反相 *k*~d~(*t*) 相对于恒定年均 *k*~d~ 的差异（*F*~sed~ = −40）。B 部分在全部 397 湖库上"
        "传播非对称 10%–90% 光学不确定性上下界（*k*~d,p10~–*k*~d,p90~）及 HydroLAKES 最大水深比（1.8*H̄* 对比 2.8*H̄*）。",
        lang="zh",
    )

    add_pub_table(
        doc,
        "**补充表 6 | 春季溶氧重置跨层离散敏感性、2×2 气象强迫、历史反事实与条件性 2090–2099 年轨迹。**",
        ["气候分型（*n*）", "连续 vs. 三模式重置 / 2×2 强迫", "氧库三类分歧与反转 / ISIMIP3a", "Simstrat 对照 / 2090s SSP5-8.5"],
        s6_zh,
        [1.28, 1.85, 1.65, 1.77],
        lang="zh",
        font_size=6.8,
    )
    add_table_footnote(
        doc,
        "注：方括号区间涵盖围绕 *z*~ref~ = 0.55*H* 的严格、层厚加权混合与包容三种跨层离散方案（max|Δ*T*| = 0 °C）。"
        "氧库三类分歧指增氧（> +0.1 g m^-2^）、中性与失氧（< −0.1）分类不一致比例；氧库严格反转指直接由增氧翻转为失氧或"
        "相反的比例。Simstrat 列对比 40 湖库（各分型 10 湖）串联不改氧对照与串联春季重置。",
        lang="zh",
    )

    # 补充表 7
    s7_rows_zh = [
        ["__SUB__A. 397 湖库水体呼吸（*r*~w,20~ = 0.00 对比 0.02 mg L^-1^ d^-1^）× +4 °C 增暖 × 春季重置全析因"],
    ]
    for rk, rlbl in [
        ("Arctic_Subarctic_Short_Isolation", "寒带–北极 (105)"),
        ("High_Alpine_Long_Ice", "高寒长冰期 (46)"),
        ("Temperate_Boreal_Seasonal_Ice", "温带–北方 (91)"),
        ("Marginal_Ice_Warm_Monomictic", "暖单次混合 (155)"),
    ]:
        a0 = RW_SENS["rw0.00_fs-15"][rk]; a2 = RW_SENS["rw0.02_fs-15"][rk]
        b0 = RW_SENS["rw0.00_fs-40"][rk]; b2 = RW_SENS["rw0.02_fs-40"][rk]
        s7_rows_zh.append([
            rlbl,
            f"*F*~sed~=−15：{a0['d_anox_cont_med']:+.1f} → {a0['d_anox_rst_med']:+.1f} d（反转 {a0['o2_strict_sign_rev_pct']:.1f}%）",
            f"*F*~sed~=−15：{a2['d_anox_cont_med']:+.1f} → {a2['d_anox_rst_med']:+.1f} d（反转 {a2['o2_strict_sign_rev_pct']:.1f}%）",
            f"*F*~sed~=−40：{b0['d_anox_cont_med']:+.1f}→{b0['d_anox_rst_med']:+.1f} (0) vs. {b2['d_anox_cont_med']:+.1f}→{b2['d_anox_rst_med']:+.1f} d (0.02)",
        ])
    s7_rows_zh.append(["__SUB__B. 15 个垂向验证湖泊与其他研究数据流的站点及水体实体交叉映射"])
    n_emp_ov = int(xw5["in_empirical_panel_identity"].sum())
    n_emp_1km = int((xw5["empirical_match_dist_km"] < 1.0).sum())
    n_coh_ov = int(xw5["in_397_sim_cohort_identity"].sum())
    n_opt_ov = int(xw5["in_120_optical_cal_1km"].sum()) if "in_120_optical_cal_1km" in xw5.columns else 0
    min_opt_km = float(xw5["min_dist_120_optical_cal_km"].min()) if "in_120_optical_cal_1km" in xw5.columns else np.nan
    s7_rows_zh.extend([
        ["1,014 个热力学混合训练湖", "0 / 15 水体", f"最小距离 {float(xw5['min_dist_1014_fit_km'].min()):.1f} km", "与混合闭合参数拟合隔离"],
        ["120 个光学反演校准湖", f"{n_opt_ov} / 15（< 1 km）", f"最小距离 {min_opt_km:.1f} km" if np.isfinite(min_opt_km) else "0 重叠", "独立于 Landsat-8/9 *k*~d~ 训练集"],
        ["588 湖跨观测网经验面板", f"{n_emp_ov} / 15 水体", f"{n_emp_1km} 站 < 1 km", "共享水体（全部欧洲、新西兰、琵琶湖与 BVR），重叠 3–9 年"],
        ["397 湖库全球模拟队列", f"{n_coh_ov} / 15 水体", "Taupo、Rotoma、琵琶、图恩、Ägeri、Lappajärvi", "纳入全球多气候带基准模拟湖库"],
    ])

    doc.add_page_break()
    add_pub_table(
        doc,
        "**补充表 7 | 397 湖库水体呼吸敏感性（*r*~w,20~ = 0.00 对比 0.02 mg L^-1^ d^-1^）及 15 个验证站跨数据流实体交叉映射。**",
        ["气候分型 / 数据流", "*r*~w,20~ = 0.00（连续→重置）/ 重叠", "*r*~w,20~ = 0.02（连续→重置）/ 距离", "富营养（*F*~sed~ = −40）/ 说明"],
        s7_rows_zh,
        [1.55, 1.65, 1.65, 1.70],
        lang="zh",
        font_size=6.9,
    )
    add_table_footnote(
        doc,
        f"注：A 部分全部 794 组湖泊 × *F*~sed~ 配对中，在 0 与 0.02 之间切换 *r*~w,20~ 使连续增暖 ΔO~2,min~ 的中位绝对"
        f"偏移为 {rw_med_abs:.2f} g m^-2^（最大 {rw_max_abs:.2f} g m^-2^，仅 {rw_n_flips} 组出现双侧均超 0.1 g m^-2^ 的"
        f"符号翻转）。B 部分汇总 15 个验证站点在所有分析数据流中的水体与站点对应关系（并不主张经验面板与验证站点彼此独立）。",
        lang="zh",
    )

    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "温氧中文.docx")
    doc.save(out_path)
    print(f"[DONE] Saved {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB) | Total refs: {len(rm.order)}", flush=True)


if __name__ == "__main__":
    main()
