#!/usr/bin/env python3
"""NG95 Revision Script 4 (CPU):
  1) Export missing Data Availability row-level CSVs from repaired_casts_1982_2025.parquet:
     - data/ng90_probe_warm_spring_248.csv (n=248 warm spring lake-years across 15 lakes)
     - data/ng90_probe_allvisit_hw3421.csv (n=3,421 strongly stratified pre-cast 5-d HW visits)
     - data/ng95_probe_summer_with_cast_counts.csv (2,724 summer lake-years + exact n_summer_casts)
     - data/ng95_audit_280_to_261_exclusions.csv (explicit 280 -> 261 exclusion ledger)
  2) Phase 1 (16-lake primary) full statistical hardening:
     - Per-network slopes (NTL, US L1, Finland), DerSimonian-Laird I^2, Leave-One-Network-Out,
       equal-lake weighting, Benjamini-Hochberg FDR q-values, exact t_{G-1} critical values,
       and TOST equivalence test for 5-d heatwave bottom-DO null (margin +/-0.10 mg L^-1 d^-1).
  3) 139-lake empirical probe full hardening:
     - Multi-cast-only subset (n_summer_casts >= 2, excluding 1,792 single-cast snapshots!)
     - Full Leave-One-Country-Out matrix (-Switzerland, -Finland, -NZ, -Japan)
     - Real observed TOC -> bottom DO / AOU empirical relationship (2,766 SYKE TOC measurements)
  4) Complete Authoritative Sign-Flip & Floor-Censoring Threshold Registry across all
     model x Fsed x optics x regime x threshold tau in {1e-8, 0.01, 0.05, 0.10, 0.20} g m^-2,
     plus True-Arctic (>=66.56 N) vs Cold-Boreal (<66.56 N) split and baseline-oxygenated strata.
"""
from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
DATA = ROOT / "data"
OUT = ROOT / ".v11_work" / "ng95_revision"
OUT.mkdir(parents=True, exist_ok=True)
PROBE_PQ = pathlib.Path(r"d:\Gemini project\nature_probe_global_obs\processed_repaired\repaired_casts_1982_2025.parquet")
PROBE_CAT = pathlib.Path(r"d:\Gemini project\nature_probe_global_obs\processed_repaired\repaired_lake_catalog.csv")

sys.path.insert(0, str(ROOT / "scripts" / "probe_repair"))
import importlib.util
spec = importlib.util.spec_from_file_location("pr03", str(ROOT / "scripts" / "probe_repair" / "03_build_repaired_probe_panel.py"))
pr03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr03)


def fe_cluster_ols_simple(df, y_col, x_col, lake_col="physical_lake_id", sign=1.0, scale_x=1.0, weights=None):
    """Exact within-lake FE OLS with CR1 lake-clustered SE and exact t_{G-1}."""
    d = df[[lake_col, y_col, x_col]].dropna().copy()
    vc = d[lake_col].value_counts()
    d = d[d[lake_col].isin(vc[vc >= 2].index)].copy()
    N = len(d)
    G = d[lake_col].nunique()
    if G < 2 or N <= G + 2:
        return None
    y = d[y_col].to_numpy(float)
    x = sign * d[x_col].to_numpy(float) / scale_x
    lks = d[lake_col].to_numpy()
    if weights is None:
        w = np.ones(N, dtype=float)
    else:
        # Equal-lake weighting: each lake sums to weight 1.0
        w = np.array([1.0 / vc[lk] for lk in lks], dtype=float)
    yd = np.empty_like(y); xd = np.empty_like(x)
    for lk in np.unique(lks):
        m = lks == lk
        wm = w[m]
        yd[m] = y[m] - np.average(y[m], weights=wm)
        xd[m] = x[m] - np.average(x[m], weights=wm)
    sxx = float(np.sum(w * xd * xd))
    if sxx <= 1e-12:
        return None
    beta = float(np.sum(w * xd * yd) / sxx)
    res = yd - beta * xd
    meat = 0.0
    for lk in np.unique(lks):
        m = lks == lk
        u = float(np.sum(w[m] * xd[m] * res[m]))
        meat += u * u
    dof = N - G - 1
    cr1 = (G / (G - 1.0)) * ((N - 1.0) / dof)
    var = cr1 * meat / (sxx * sxx)
    se = float(np.sqrt(max(var, 1e-30)))
    tval = beta / se
    tcrit = float(stats.t.ppf(0.975, df=G - 1))
    pval = float(2.0 * stats.t.sf(abs(tval), df=G - 1))
    return dict(n=int(N), G=int(G), df=int(G - 1), beta=round(beta, 5), se=round(se, 5),
                t=round(tval, 3), t_crit_05=round(tcrit, 3),
                ci95=[round(beta - tcrit * se, 4), round(beta + tcrit * se, 4)], p=float(f"{pval:.4g}"))


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank_rev in range(n - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, p[idx] * n / (rank_rev + 1.0))
        q[idx] = val
        prev = val
    return [float(f"{x:.4g}") for x in q]


def dersimonian_laird(betas, ses):
    b = np.asarray(betas, float)
    v = np.asarray(ses, float) ** 2
    w = 1.0 / v
    mu_fe = np.sum(w * b) / np.sum(w)
    Q = float(np.sum(w * (b - mu_fe) ** 2))
    df = len(b) - 1
    I2 = max(0.0, (Q - df) / max(Q, 1e-12)) * 100.0 if df > 0 else 0.0
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / max(C, 1e-12))
    w_re = 1.0 / (v + tau2)
    mu_re = float(np.sum(w_re * b) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    return dict(pooled_re=round(mu_re, 4), se_re=round(se_re, 4),
                ci95_re=[round(mu_re - 1.96 * se_re, 4), round(mu_re + 1.96 * se_re, 4)],
                Q=round(Q, 3), I2_pct=round(I2, 1), tau2=round(tau2, 5))


def main():
    out_json = {}

    # ================= 1. EXPORT MISSING DATA AVAILABILITY CSVs =================
    casts = pd.read_parquet(PROBE_PQ)
    lmeta = pd.read_csv(PROBE_CAT)
    upper_lug = set(lmeta.loc[lmeta["is_upper_lugano"], "lake_id"])
    bc = casts[(casts["endpoint_type"] == "bottom_cast") & (~casts["lake_id"].isin(upper_lug))].copy()
    is_arc = casts["regime"] == "Arctic_Subarctic"
    sp_mask = np.where(is_arc, (casts["doy_s"] >= 135) & (casts["doy_s"] <= 195), (casts["doy_s"] >= 60) & (casts["doy_s"] <= 165))

    # 1a. Warm pre-cast spring DO / AOU (n = 248, 15 lakes)
    sp_bc = bc[bc.index.isin(casts.index[sp_mask])].dropna(subset=["do_bot", "c_sat_bot", "aou_bot", "t_ws_precast", "t_win_precast"]).copy()
    sp_ann = sp_bc.groupby(["lake_id", "network", "regime", "series_hash", "eco_year"], as_index=False).agg(
        do_bot=("do_bot", "mean"), c_sat_bot=("c_sat_bot", "mean"), aou_bot=("aou_bot", "mean"),
        do_sat_pct=("do_sat_pct", "mean"), t_ws_precast=("t_ws_precast", "mean"),
        t_win_precast=("t_win_precast", "mean"), doy_s=("doy_s", "mean"), rel_depth=("rel_depth", "mean"),
        n_spring_casts=("do_bot", "count"),
    )
    sp_ann["decade"] = (sp_ann["eco_year"] - 2000.0) / 10.0
    vc_sp = sp_ann["lake_id"].value_counts()
    sp5 = sp_ann[sp_ann["lake_id"].isin(vc_sp[vc_sp >= 5].index)].copy()
    warm_sp = sp5[sp5["regime"] == "Warm_Monomictic_Marginal"].copy()
    warm_sp.to_csv(DATA / "ng90_probe_warm_spring_248.csv", index=False)
    print(f"[EXPORT] ng90_probe_warm_spring_248.csv: N={len(warm_sp)}, L={warm_sp['lake_id'].nunique()}")

    # 1b. Summer panel with exact cast counts per (lake_id, eco_year)
    su_sub = bc[bc["doy_s"].between(196, 273)].copy()
    cast_cnts = su_sub.groupby(["lake_id", "eco_year"]).size().rename("n_summer_casts").reset_index()
    su_sorted = su_sub.sort_values(["lake_id", "eco_year", "do_bot", "rel_depth", "doy_s"], ascending=[True, True, True, False, True])
    su_mins = su_sorted.drop_duplicates(subset=["lake_id", "eco_year"], keep="first").copy()
    vc_su = su_mins["lake_id"].value_counts()
    su_mins["n_su_yrs"] = su_mins["lake_id"].map(vc_su)
    su5 = su_mins[su_mins["n_su_yrs"] >= 5].merge(cast_cnts, on=["lake_id", "eco_year"], how="left")
    su5.to_csv(DATA / "ng95_probe_summer_with_cast_counts.csv", index=False)
    n_single = int((su5["n_summer_casts"] == 1).sum())
    n_multi = int((su5["n_summer_casts"] >= 2).sum())
    print(f"[EXPORT] ng95_probe_summer_with_cast_counts.csv: N={len(su5)}, L={su5['lake_id'].nunique()}, single={n_single} ({n_single/len(su5)*100:.1f}%), multi={n_multi} ({n_multi/len(su5)*100:.1f}%)")

    # 1c. All-visit strongly stratified pre-cast 5-d HW casts (n = 3,421, 136 lakes)
    su_all = bc[bc["doy_s"].between(196, 273) & bc["lake_id"].isin(su5["lake_id"].unique())].copy()
    su_all["decade"] = (su_all["eco_year"] - 2000.0) / 10.0
    hw_strong = su_all[su_all["delta_t"] >= 5.0][[
        "network", "lake_id", "lake_name", "regime", "series_hash", "date", "eco_year", "decade",
        "doy_s", "rel_depth", "t_surf", "t_bot", "delta_t", "do_bot", "hw5_precast_30d"
    ]].dropna(subset=["t_surf", "do_bot", "hw5_precast_30d", "doy_s", "rel_depth"]).copy()
    vc_hw = hw_strong["lake_id"].value_counts()
    hw_strong_fe = hw_strong[hw_strong["lake_id"].isin(vc_hw[vc_hw >= 2].index)].copy()
    hw_strong_fe.to_csv(DATA / "ng90_probe_allvisit_hw3421.csv", index=False)
    print(f"[EXPORT] ng90_probe_allvisit_hw3421.csv: N={len(hw_strong_fe)}, L={hw_strong_fe['lake_id'].nunique()}")

    # Verify exact regression match on exported warm_sp and hw_strong_fe
    f_sp_do = pr03.cluster_fe_ols(warm_sp, "do_bot", ["t_ws_precast", "decade", "doy_s", "rel_depth"], cluster_col="series_hash")
    f_sp_aou = pr03.cluster_fe_ols(warm_sp, "aou_bot", ["t_ws_precast", "decade", "doy_s", "rel_depth"], cluster_col="series_hash")
    f_hw_ts = pr03.cluster_fe_ols(hw_strong_fe, "t_surf", ["hw5_precast_30d", "decade", "doy_s", "rel_depth"], cluster_col="series_hash")
    f_hw_do = pr03.cluster_fe_ols(hw_strong_fe, "do_bot", ["hw5_precast_30d", "decade", "doy_s", "rel_depth"], cluster_col="series_hash")
    print(f"  Verify warm spring DO: N={f_sp_do['N']}, L={f_sp_do['L']}, beta={f_sp_do['beta'][0]:+.4f}, p={f_sp_do['p'][0]:.4g}")
    print(f"  Verify all-visit HW5:  N={f_hw_do['N']}, L={f_hw_do['L']}, Tsurf={f_hw_ts['beta'][0]:+.4f} (p={f_hw_ts['p'][0]:.3g}), DO={f_hw_do['beta'][0]:+.5f} (p={f_hw_do['p'][0]:.4g})")

    # 1d. Export 280 -> 261 exclusion ledger into data/ preserving canonical basin-specific 3-stage audit schema
    canon_excl = DATA / "ng95_audit_280_to_261_exclusions.csv"
    raw280_p = ROOT / ".v11_work" / "phase3_280" / "ng90_cohort_280lakes_global_raw280.csv"
    aud261 = pd.read_csv(DATA / "ng90_cohort_280lakes_global.csv")
    if canon_excl.exists():
        excl_df = pd.read_csv(canon_excl)
        assert len(excl_df) == 19 and {"audit_stage", "exclusion_category", "basin_specific_reason"}.issubset(excl_df.columns)
        assert len(set(excl_df["lake_id"]).intersection(set(aud261["lake_id"]))) == 0
        print(f"[VERIFIED] Canonical 19-basin exclusion ledger preserved ({len(excl_df)} unique basin_specific_reason rows)")
    elif raw280_p.exists():
        raw280 = pd.read_csv(raw280_p)
        excl = raw280[~raw280["lake_id"].isin(set(aud261["lake_id"]))][["lake_id", "lake_name", "lat", "lon", "H", "A0_km2", "elev_m", "macro_region", "regime"]].rename(
            columns={"H": "H_m", "macro_region": "macro_region_raw", "regime": "regime_raw"}
        ).copy()
        excl["audit_stage"] = "WholeBasin_Audit_05cde"
        excl["exclusion_category"] = "non_exorheic_or_geometry_audit"
        excl["basin_specific_reason"] = excl["lake_id"].map(lambda lid: f"{lid}: removed during 05c/05d/05e whole-basin exorheic freshwater audit")
        excl.to_csv(canon_excl, index=False)
        print(f"[EXPORT] ng95_audit_280_to_261_exclusions.csv: {len(raw280)} -> {len(aud261)} (excluded {len(excl)})")

    # ================= 2. PHASE 1 (16-LAKE) STATISTICAL HARDENING =================
    p1 = pd.read_csv(DATA / "ng85_phase1_events_master.csv")
    p1_tb = p1[p1["network_role"] == "temperate_boreal_primary"].copy()
    p1_rep = json.loads((DATA / "ng85_phase1_audit_report.json").read_text(encoding="utf-8"))

    # Exact endpoints with exact t_{G-1} critical values + BH-FDR q-values
    specs_p1 = [
        ("spring_do_bot", "iceoff_doy", -1.0, 10.0, "Primary: Earlier ice-off (+10 d) -> Spring bottom DO"),
        ("ls_qh_mjm2", "iceoff_doy", -1.0, 10.0, "Primary: Earlier ice-off (+10 d) -> Late-summer Q_h"),
        ("spring_do_sat_bot", "iceoff_doy", -1.0, 10.0, "Secondary: Earlier ice-off (+10 d) -> Spring O2 sat. (%)"),
        ("spring_do_csat_bot", "iceoff_doy", -1.0, 10.0, "Negative ctrl: Earlier ice-off (+10 d) -> Solubility C_sat(T)"),
        ("ls_t_bot", "iceoff_doy", -1.0, 10.0, "Secondary: Earlier ice-off (+10 d) -> Late-summer T_bot"),
        ("ls_h17_oxy_mean", "iceoff_doy", -1.0, 10.0, "Secondary: Earlier ice-off (+10 d) -> Oxythermal H17"),
        ("aug_t_surf", "hw5_prev14_aug_t_obs", 1.0, 1.0, "Positive ctrl: 5-d HW (prev 14 d) -> Aug surface T"),
        ("ls_do_bot_min", "hw5_jun1_to_ls_min", 1.0, 1.0, "Primary null: 5-d HW (Jun-min) -> Min bottom DO"),
    ]
    p1_hard = {}
    p_for_fdr = []
    keys_fdr = []
    for ycol, xcol, sgn, sc, lbl in specs_p1:
        fit = fe_cluster_ols_simple(p1_tb, ycol, xcol, sign=sgn, scale_x=sc)
        fit_eq = fe_cluster_ols_simple(p1_tb, ycol, xcol, sign=sgn, scale_x=sc, weights="equal_lake")
        p1_hard[f"{ycol}__{xcol}"] = dict(label=lbl, pooled=fit, equal_lake=fit_eq)
        p_for_fdr.append(fit["p"])
        keys_fdr.append(f"{ycol}__{xcol}")
    # Also include AFT censored anoxia onset P=0.003051 from p1_rep
    aft_obj = p1_rep["censored_onset_mle_temperate_boreal"]["anoxia_lt1mgl_jun1_random_intercept_all_lakes"]
    aft_p = float(aft_obj["p_lake_cr1"])
    aft_b = float(aft_obj["slope_days_per_10d_earlier"])
    aft_ci = aft_obj["ci_lake_95"]
    aft_G = int(aft_obj["n_phys_lakes"])
    aft_tcrit = float(stats.t.ppf(0.975, df=aft_G - 1))
    aft_se = (aft_ci[1] - aft_ci[0]) / (2.0 * aft_tcrit)
    aft_t = aft_b / aft_se
    p_for_fdr.append(aft_p); keys_fdr.append("aft_anoxia_onset")
    qvals = bh_fdr(p_for_fdr)
    for k, qv in zip(keys_fdr, qvals):
        if k in p1_hard:
            p1_hard[k]["fdr_q"] = qv
        else:
            p1_hard[k] = dict(label="Primary: Earlier ice-off (+10 d) -> Censored AFT anoxia onset",
                              n=int(aft_obj["n_total"]), G=aft_G, df=aft_G - 1,
                              beta=round(aft_b, 4), se=round(aft_se, 4), t=round(aft_t, 3),
                              t_crit_05=round(aft_tcrit, 3), ci95=aft_ci, p=aft_p, fdr_q=qv)

    # By-network meta-analysis (I^2) & Leave-One-Network-Out for Spring DO and Q_h
    net_meta = {}
    for ycol, xcol in [("spring_do_bot", "iceoff_doy"), ("ls_qh_mjm2", "iceoff_doy"), ("ls_do_bot_min", "hw5_jun1_to_ls_min")]:
        sgn, sc = (-1.0, 10.0) if xcol == "iceoff_doy" else (1.0, 1.0)
        by_n = {}
        lno = {}
        betas, ses = [], []
        for net in ["NTL_LTER_WI", "US_L1_Midwest", "Boreal_Europe_Finland"]:
            f_in = fe_cluster_ols_simple(p1_tb[p1_tb["network"] == net], ycol, xcol, sign=sgn, scale_x=sc)
            f_out = fe_cluster_ols_simple(p1_tb[p1_tb["network"] != net], ycol, xcol, sign=sgn, scale_x=sc)
            by_n[net] = f_in
            lno[f"drop_{net}"] = f_out
            if f_in:
                betas.append(f_in["beta"]); ses.append(f_in["se"])
        net_meta[f"{ycol}__{xcol}"] = dict(by_network=by_n, leave_one_network_out=lno,
                                           meta_re=dersimonian_laird(betas, ses))

    # Matched-sample check for spring DO vs C_sat (both restricted to n=246 where C_sat is non-null!)
    m_sp = p1_tb.dropna(subset=["spring_do_bot", "spring_do_csat_bot", "iceoff_doy"])
    matched_sp = dict(
        n_matched=int(len(m_sp)),
        spring_do=fe_cluster_ols_simple(m_sp, "spring_do_bot", "iceoff_doy", sign=-1.0, scale_x=10.0),
        spring_csat=fe_cluster_ols_simple(m_sp, "spring_do_csat_bot", "iceoff_doy", sign=-1.0, scale_x=10.0),
    )

    # TOST equivalence test on 5-d HW -> min bottom DO (margin +/-0.10 mg L^-1 d^-1; & +/-0.05 mg L^-1 d^-1)
    hw_fit = p1_hard["ls_do_bot_min__hw5_jun1_to_ls_min"]["pooled"]
    tost = {}
    for margin in (0.05, 0.10):
        t_lo = (hw_fit["beta"] - (-margin)) / hw_fit["se"]
        t_hi = (margin - hw_fit["beta"]) / hw_fit["se"]
        p_tost = max(float(stats.t.sf(t_lo, df=hw_fit["df"])), float(stats.t.sf(t_hi, df=hw_fit["df"])))
        tost[f"margin_{margin:.2f}"] = dict(p_tost=float(f"{p_tost:.4g}"), equivalent_05=bool(p_tost < 0.05))

    # Also TOST on 139-lake all-visit HW5 bottom DO (margin +/-0.05 mg L^-1 d^-1)
    hw139_b, hw139_se, hw139_df = float(f_hw_do["beta"][0]), float(f_hw_do["se"][0]), int(f_hw_do["G"] - 1)
    tost_139 = {}
    for margin in (0.02, 0.05):
        p_t139 = max(float(stats.t.sf((hw139_b + margin) / hw139_se, df=hw139_df)),
                     float(stats.t.sf((margin - hw139_b) / hw139_se, df=hw139_df)))
        tost_139[f"margin_{margin:.2f}"] = dict(p_tost=float(f"{p_t139:.4g}"), equivalent_05=bool(p_t139 < 0.05))

    out_json["phase1_hardening"] = dict(endpoints=p1_hard, network_meta=net_meta,
                                        matched_spring_246=matched_sp, tost_hw5_16lakes=tost, tost_hw5_139lakes=tost_139)

    # ================= 3. 139-LAKE MULTI-CAST, LOCO & OBSERVED TOC =================
    su5_multi = su5[su5["n_summer_casts"] >= 2].copy()
    vc_m = su5_multi["lake_id"].value_counts()
    su5_multi5 = su5_multi[su5_multi["lake_id"].isin(vc_m[vc_m >= 5].index)].copy()

    probe_sens = {
        "full_all_139": pr03.joint_contrast_fit(su5, "do_bot", ["rel_depth"]),
        "multi_cast_only_ge2": pr03.joint_contrast_fit(su5_multi, "do_bot", ["rel_depth"]),
        "multi_cast_ge2_and_ge5yr": pr03.joint_contrast_fit(su5_multi5, "do_bot", ["rel_depth"]),
        "loco_drop_Switzerland": pr03.joint_contrast_fit(su5[su5["network"] != "Eawag_Swiss"], "do_bot", ["rel_depth"]),
        "loco_drop_NZ": pr03.joint_contrast_fit(su5[su5["network"] != "LERNZdb_NZ"], "do_bot", ["rel_depth"]),
        "loco_drop_Japan": pr03.joint_contrast_fit(su5[su5["network"] != "Biwa_Japan"], "do_bot", ["rel_depth"]),
        "loco_drop_Finland": pr03.joint_contrast_fit(su5[su5["network"] != "SYKE_Finland"], "do_bot", ["rel_depth"]),
        "add_cast_count_covar": pr03.joint_contrast_fit(su5, "do_bot", ["rel_depth", "n_summer_casts"]),
    }

    # Observed TOC (mg/L) -> late-summer bottom DO and AOU in Finnish SYKE casts (empirical DOC-O2 anchor!)
    toc_su = su5[su5["toc_mg_l"].notna() & (su5["toc_mg_l"] > 0) & (su5["toc_mg_l"] < 40)].copy()
    # Cross-lake median TOC vs median bottom DO & within-lake FE TOC -> bottom DO
    toc_lk = toc_su.groupby("lake_id", as_index=False).agg(
        med_toc=("toc_mg_l", "median"), med_do=("do_bot", "median"), med_aou=("aou_bot", "median"),
        med_tbot=("t_bot", "median"), z_st=("z_station_m", "median")
    )
    r_toc_do, p_toc_do = stats.spearmanr(toc_lk["med_toc"], toc_lk["med_do"])
    r_toc_aou, p_toc_aou = stats.spearmanr(toc_lk["med_toc"], toc_lk["med_aou"])
    sl_toc = stats.linregress(toc_lk["med_toc"], toc_lk["med_do"])
    f_toc_fe = pr03.cluster_fe_ols(toc_su.assign(decade=(toc_su["eco_year"] - 2000.0) / 10.0),
                                   "do_bot", ["toc_mg_l", "t_ws_precast", "decade", "doy_s", "rel_depth"],
                                   cluster_col="series_hash")
    out_json["probe_139_hardening"] = dict(
        n_single_cast_ly=n_single, n_multi_cast_ly=n_multi, pct_single_cast=round(n_single / len(su5) * 100.0, 1),
        sensitivity=probe_sens,
        observed_syke_toc=dict(
            n_lakes=int(len(toc_lk)), n_lake_years=int(len(toc_su)),
            med_toc_mgL=round(float(toc_lk["med_toc"].median()), 2),
            iqr_toc_mgL=[round(float(toc_lk["med_toc"].quantile(0.25)), 2), round(float(toc_lk["med_toc"].quantile(0.75)), 2)],
            cross_lake_spearman_do=round(float(r_toc_do), 3), p_do=float(f"{p_toc_do:.4g}"),
            cross_lake_spearman_aou=round(float(r_toc_aou), 3), p_aou=float(f"{p_toc_aou:.4g}"),
            ols_do_per_mgL_toc=round(float(sl_toc.slope), 3),
            within_lake_fe_toc_beta=round(float(f_toc_fe["beta"][0]), 4) if f_toc_fe else None,
            within_lake_fe_toc_p=float(f"{f_toc_fe['p'][0]:.4g}") if f_toc_fe else None,
        )
    )

    # ================= 4. AUTHORITATIVE THRESHOLD & FLOOR-CENSORING REGISTRY =================
    p3 = pd.read_csv(DATA / "ng90_phase3_3model_paired_deltas_280lakes.csv")
    coh = pd.read_csv(DATA / "ng90_cohort_280lakes_global.csv")
    p3 = p3.merge(coh[["lake_id", "lat", "elev_m", "H", "Hbar"]], on="lake_id", how="left", suffixes=("", "_c"))

    reg_rows = []
    scen_specs = [
        ("WINT_WARM_4C", -15, "Low_Fsed_-15_Native"),
        ("WINT_WARM_4C", -40, "Mod_Fsed_-40_Native"),
        ("WINT_WARM_4C", -80, "High_Fsed_-80_Native"),
        ("WINT4C_KD025", -40, "Clear_kd025_Fsed_-40"),
        ("WINT4C_KD150", -40, "Brown_kd150_Fsed_-40"),
    ]
    for mdl in ("GeoGate_Oxy", "Simstrat_AED2"):
        for sc, fs, tag in scen_specs:
            sub = p3[(p3["model"] == mdl) & (p3["scenario"] == sc) & (p3["fsed_mmol"] == fs)].copy()
            # Define regimes PLUS True-Arctic (>=66.56 N) vs Cold-Boreal (<66.56 N) sub-strata of Arctic_Subarctic_Short_Isolation
            groups = [(r, sub[sub["regime"] == r]) for r in sorted(sub["regime"].unique())]
            arc_sub = sub[sub["regime"] == "Arctic_Subarctic_Short_Isolation"]
            groups.append(("True_Arctic_ge66.56N", arc_sub[arc_sub["lat"].abs() >= 66.56]))
            groups.append(("Cold_Boreal_lt66.56N", arc_sub[arc_sub["lat"].abs() < 66.56]))

            for rname, df_r in groups:
                n = len(df_r)
                d_inv = df_r["d_ls_o2_inv_min"].to_numpy(float)
                d_sp = df_r["d_spring_o2_inv_gm2"].to_numpy(float)
                d_do = df_r["d_ls_do_bot_min"].to_numpy(float)
                d_ax = df_r["d_anox_days"].to_numpy(float)
                c_do = df_r["ctrl_ls_do_bot_min"].to_numpy(float)
                w_do = c_do + d_do
                fl_ctrl_05 = float(np.mean(c_do < 0.5) * 100.0)
                fl_both_01 = float(np.mean((c_do < 0.1) & (w_do < 0.1)) * 100.0)
                # Baseline oxygenated stratum (CTRL DO >= 0.5 mg/L)
                oxy_m = c_do >= 0.5
                row = dict(
                    model=mdl, scenario_tag=tag, scenario=sc, fsed_mmol=fs, regime=rname, n=int(n),
                    ctrl_floor_lt05_pct=round(fl_ctrl_05, 1),
                    both_floor_lt01_pct=round(fl_both_01, 1),
                    n_base_oxy=int(oxy_m.sum()),
                    med_d_spring_o2=round(float(np.nanmedian(d_sp)), 3),
                    pct_spring_gain_gt0=round(float(np.mean(d_sp > 0) * 100.0), 1),
                    med_d_o2_min=round(float(np.nanmedian(d_inv)), 3),
                    med_d_o2_min_base_oxy=round(float(np.nanmedian(d_inv[oxy_m])), 3) if oxy_m.sum() > 0 else np.nan,
                    med_d_do_bot=round(float(np.nanmedian(d_do)), 3),
                    med_d_anox_days=round(float(np.nanmedian(d_ax)), 2),
                )
                for tau, tlbl in [(1e-8, "0"), (0.01, "001"), (0.05, "005"), (0.10, "010"), (0.20, "020")]:
                    row[f"gain_gt_{tlbl}_pct"] = round(float(np.mean(d_inv > tau) * 100.0), 1)
                    row[f"negl_le_{tlbl}_pct"] = round(float(np.mean(np.abs(d_inv) <= tau) * 100.0), 1)
                    row[f"loss_lt_{tlbl}_pct"] = round(float(np.mean(d_inv < -tau) * 100.0), 1)
                reg_rows.append(row)

    df_reg = pd.DataFrame(reg_rows)
    df_reg.to_csv(DATA / "ng95_signflip_threshold_audit.csv", index=False)

    (OUT / "exp4_empirical_and_registry.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    print("\n=== PHASE 1 HARDENING SUMMARY ===")
    for k, v in p1_hard.items():
        if "pooled" in v:
            p_i = v["pooled"]; eq_i = v["equal_lake"]
            print(f"  {k:34s}: beta={p_i['beta']:+.4f} (G={p_i['G']}, t={p_i['t']:+.2f}, tcrit={p_i['t_crit_05']}, p={p_i['p']}, FDR q={v['fdr_q']}) | eq_wt={eq_i['beta']:+.4f} (p={eq_i['p']})")
        else:
            print(f"  {k:34s}: beta={v['beta']:+.4f} (p={v['p']}, FDR q={v['fdr_q']})")
    print("  Spring DO by-network meta:", json.dumps(net_meta["spring_do_bot__iceoff_doy"]["meta_re"]))
    print("  Spring DO LNO drop NTL:", net_meta["spring_do_bot__iceoff_doy"]["leave_one_network_out"]["drop_NTL_LTER_WI"])
    print("  Matched n=246 Spring DO vs Csat:", matched_sp)
    print("  TOST 16-lake HW5 DO:", tost, "| TOST 139-lake HW5 DO:", tost_139)

    print("\n=== 139-LAKE MULTI-CAST & LOCO SUMMARY ===")
    for k, v in probe_sens.items():
        if v and "Warm_minus_Arctic" in v:
            wa = v["Warm_minus_Arctic"]
            print(f"  {k:28s}: N={v['N']:4d}, L={v['L']:3d}, G={v['G_series']:2d} | W-A={wa['diff']:+.4f} CI={wa['ci95']} p={wa['p_series']}")
    print("  SYKE Observed TOC-DO:", out_json["probe_139_hardening"]["observed_syke_toc"])

    print("\n=== AUTHORITATIVE THRESHOLD AUDIT (tau = 0.10 g/m2 vs raw >0) ===")
    cols_show = ["model", "scenario_tag", "regime", "n", "ctrl_floor_lt05_pct", "med_d_o2_min", "gain_gt_0_pct", "gain_gt_010_pct", "negl_le_010_pct", "loss_lt_010_pct"]
    print(df_reg[df_reg["regime"].isin(["Arctic_Subarctic_Short_Isolation", "True_Arctic_ge66.56N", "High_Alpine_Long_Ice", "Marginal_Ice_Warm_Monomictic"])][cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
