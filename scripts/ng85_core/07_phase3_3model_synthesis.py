#!/usr/bin/env python3
"""Phase 3 — 3-Independent-Model (SymMix-Oxy, Simstrat+AED2, GLM v3.05) Cross-Regime Synthesis,
Two-Stage Ventilation-Demand Sign-Flip Analysis, & Leave-Regime/Leave-High-Influence Robustness."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

P3 = Path(r"d:\Gemini project\nature_sod_manuscript\.v11_work\phase3_gate3")


def boot_median_ci(arr, clusters=None, n_boot=4000, seed=20261204):
    x = np.asarray(arr, dtype=float)
    ok = np.isfinite(x)
    x = x[ok]
    if len(x) < 3:
        return {"n": int(len(x)), "median": None, "mean": None, "ci95_med": [None, None], "ci95_med_wcell": [None, None], "p_wilcox": None}
    rng = np.random.default_rng(seed)
    bs = np.median(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
    ci_wc = [None, None]
    n_wc = None
    if clusters is not None:
        cl = np.asarray(clusters)[ok]
        uniq = np.unique(cl)
        n_wc = int(len(uniq))
        by_c = [x[cl == u] for u in uniq]
        bs_c = np.empty(n_boot)
        for bi in range(n_boot):
            idx = rng.integers(0, len(uniq), size=len(uniq))
            samp = np.concatenate([by_c[i] for i in idx])
            bs_c[bi] = np.median(samp)
        ci_wc = [round(float(np.quantile(bs_c, 0.025)), 4), round(float(np.quantile(bs_c, 0.975)), 4)]
    try:
        nz = x[np.abs(x) > 1e-12]
        pw = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 5 else np.nan
    except Exception:
        pw = np.nan
    return {
        "n": int(len(x)),
        "n_wcells": n_wc,
        "median": round(float(np.median(x)), 4),
        "mean": round(float(np.mean(x)), 4),
        "iqr": [round(float(np.quantile(x, 0.25)), 4), round(float(np.quantile(x, 0.75)), 4)],
        "ci95_med": [round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)],
        "ci95_med_wcell": ci_wc,
        "frac_pos": round(float(np.mean(x > 0.0)), 4),
        "frac_neg": round(float(np.mean(x < 0.0)), 4),
        "p_wilcox": None if not np.isfinite(pw) else float(f"{pw:.3e}"),
    }


def paired_delta_table(df_ann, model_name, has_do=True):
    """Compute per-lake 8-year mean paired differences (scenario - CTRL) at matching fsed_mmol."""
    d = df_ann.copy()
    if "fsed_mmol" not in d.columns:
        d["fsed_mmol"] = -40.0
    # Isolated single-year 2019 episodic pulses/heatwaves (zero multi-year carryover!);
    # sustained climate warming (WINT_WARM_2C/4C) evaluated over full 8-year window 2016-2023!
    isolated_2019_scens = {"SPRING_PULSE_14D", "SUMMER_PULSE_14D", "SUMMER_HW5_4C", "SUMMER_HW5_6C"}
    val_cols = [c for c in [
        "iceoff_doy", "ice_days", "ls_t_surf", "ls_t_bot", "ls_qh_mjm2",
        "ls_z_t17", "ls_z_t20", "hw10_t_surf", "hw10_t_bot", "hw10_z_t17",
        "spring_o2_inv_gm2", "spring_do_bot", "isol_drawdown_gm2",
        "ls_do_bot_mean", "ls_do_bot_min", "ls_o2_inv_mean", "ls_o2_inv_min",
        "ls_h17_oxy", "first_anox_doy", "anox_days", "hw10_do_bot", "hw10_h17_oxy",
    ] if c in d.columns]

    rows = []
    for (sc, fs), g in d.groupby(["scenario", "fsed_mmol"]):
        if sc == "CTRL":
            continue
        yrs_use = [2019] if sc in isolated_2019_scens else list(range(2016, 2024))
        gs_yr = g[g["year"].isin(yrs_use)]
        gc_yr = d[(d["scenario"] == "CTRL") & (d["fsed_mmol"] == fs) & (d["year"].isin(yrs_use))]
        mp = gs_yr.merge(gc_yr, on=["lake_id", "regime", "year"], suffixes=("_sc", "_ct"))
        for (lid, rg), grp in mp.groupby(["lake_id", "regime"]):
            rec = {"model": model_name, "lake_id": lid, "regime": rg, "scenario": sc, "fsed_mmol": fs}
            # Explicit ice-presence counts (paired years vs years becoming ice-free!)
            c_io = grp["iceoff_doy_ct"].to_numpy(float)
            s_io = grp["iceoff_doy_sc"].to_numpy(float)
            rec["n_ctrl_iced"] = int(np.sum(np.isfinite(c_io)))
            rec["n_scen_iced"] = int(np.sum(np.isfinite(s_io)))
            rec["n_paired_iced"] = int(np.sum(np.isfinite(c_io) & np.isfinite(s_io)))
            rec["n_became_ice_free"] = int(np.sum(np.isfinite(c_io) & ~np.isfinite(s_io)))
            for c in val_cols:
                vc = grp[f"{c}_ct"].to_numpy(float)
                vs = grp[f"{c}_sc"].to_numpy(float)
                both = np.isfinite(vc) & np.isfinite(vs)
                rec[f"ctrl_{c}"] = float(np.nanmean(vc)) if np.any(np.isfinite(vc)) else np.nan
                # Strict paired-year difference (evaluated on identical years where both CTRL and scenario are finite!)
                rec[f"d_{c}"] = float(np.mean(vs[both] - vc[both])) if np.any(both) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def main():
    coh = pd.read_csv(P3 / "cohort_150lakes_ng85.csv")
    sym = pd.read_csv(P3 / "phase3_symmix_oxy_150lakes_annual.csv")
    sim = pd.read_csv(P3 / "phase3_simstrat_aed2_150lakes_annual.csv")
    glm = pd.read_csv(P3 / "phase3_glm_150lakes_annual.csv")

    d_sym = paired_delta_table(sym, "SymMix_Oxy", has_do=True).merge(coh[["lake_id", "wj"]], on="lake_id", how="left")
    d_sim = paired_delta_table(sim, "Simstrat_AED2", has_do=True).merge(coh[["lake_id", "wj"]], on="lake_id", how="left")
    d_glm = paired_delta_table(glm, "GLM_v305", has_do=False).merge(coh[["lake_id", "wj"]], on="lake_id", how="left")

    # Hard verification: exact zref_common_m match across ALL 3 engines & exact 2019 pre-HW ice-off invariance!
    zref_exp = coh.set_index("lake_id")["zref_common_m"].round(3).to_dict()
    invariance_audit = {}
    for mod, raw_df in [("SymMix_Oxy", sym), ("Simstrat_AED2", sim), ("GLM_v305", glm)]:
        max_zr_diff = float(np.max(np.abs(raw_df["zref_m"] - raw_df["lake_id"].map(zref_exp))))
        assert max_zr_diff < 1e-6, f"zref mismatch in {mod}: {max_zr_diff}"
        c19 = raw_df[(raw_df["scenario"] == "CTRL") & (raw_df["year"] == 2019)]
        if "fsed_mmol" in c19.columns:
            c19 = c19[c19["fsed_mmol"] == -40.0]
        c19 = c19.set_index("lake_id")["iceoff_doy"]
        inv_m = {}
        hemi_map = coh.set_index("lake_id")["hemisphere"].to_dict()
        for sc_su, pstart_nh in (("SUMMER_PULSE_14D", 201), ("SUMMER_HW5_4C", 213), ("SUMMER_HW5_6C", 213)):
            s19 = raw_df[(raw_df["scenario"] == sc_su) & (raw_df["year"] == 2019)]
            if "fsed_mmol" in s19.columns:
                s19 = s19[s19["fsed_mmol"] == -40.0]
            s19 = s19.set_index("lake_id")["iceoff_doy"]
            cm = c19.index.intersection(s19.index)
            # Separate lakes whose 2019 ice-off strictly preceded the summer perturbation start vs still-iced high-Arctic lakes!
            pre_ids = [lid for lid in cm if pd.notna(c19[lid]) and (hemi_map[lid] == "SH" or float(c19[lid]) < pstart_nh)]
            still_iced_ids = [lid for lid in cm if pd.notna(c19[lid]) and hemi_map[lid] == "NH" and float(c19[lid]) >= pstart_nh]
            diff_pre = (s19.loc[pre_ids] - c19.loc[pre_ids]).dropna() if pre_ids else pd.Series(dtype=float)
            both_nan = int((c19.loc[cm].isna() & s19.loc[cm].isna()).sum())
            one_nan = int((c19.loc[cm].isna() ^ s19.loc[cm].isna()).sum())
            inv_m[sc_su] = {
                "n_lakes": int(len(cm)), "n_pre_pert_iced": int(len(pre_ids)),
                "n_still_iced_at_pert_start": int(len(still_iced_ids)), "still_iced_lakes": still_iced_ids,
                "n_both_icefree": both_nan, "n_status_flip": one_nan,
                "max_abs_diff_days_pre_pert": float(np.max(np.abs(diff_pre))) if len(diff_pre) else 0.0,
                "exact_zero_pre_pert": bool(one_nan == 0 and (len(diff_pre) == 0 or float(np.max(np.abs(diff_pre))) == 0.0)),
            }
        invariance_audit[mod] = {"max_zref_diff_m": max_zr_diff, "pre_summer_2019_iceoff": inv_m}

    d_all = pd.concat([d_sym, d_sim, d_glm], ignore_index=True)
    d_all = d_all.merge(coh[["lake_id", "lat", "lon", "H", "Hbar", "A0_km2", "elev_m", "kd_m1", "t_wint_C", "zref_common_m"]], on="lake_id", how="left")
    d_all.to_csv(P3 / "phase3_3model_paired_deltas_150lakes.csv", index=False)

    # 1. Core Regime x Scenario x Model Summary (Locked Idea #1 & #2, with wcell clustering + ice-free counts!)
    regimes = ["Temperate_Boreal_Seasonal_Ice", "Arctic_Subarctic_Short_Isolation", "High_Alpine_Long_Ice", "Marginal_Ice_Warm_Monomictic"]
    core_summary = {}
    for mod, ddf in [("SymMix_Oxy", d_sym), ("Simstrat_AED2", d_sim), ("GLM_v305", d_glm)]:
        core_summary[mod] = {}
        for sc in ["WINT_WARM_2C", "WINT_WARM_4C", "SPRING_PULSE_14D", "SUMMER_PULSE_14D", "SUMMER_HW5_4C", "SUMMER_HW5_6C"]:
            core_summary[mod][sc] = {}
            sub_s = ddf[(ddf["scenario"] == sc) & (ddf["fsed_mmol"] == -40.0)]
            for rg in regimes:
                sub_r = sub_s[sub_s["regime"] == rg]
                mets = ["d_iceoff_doy", "d_ice_days", "d_ls_t_surf", "d_ls_t_bot", "d_ls_qh_mjm2", "d_hw10_t_surf", "d_hw10_t_bot", "d_hw10_z_t17"]
                if mod != "GLM_v305":
                    mets += ["d_spring_o2_inv_gm2", "d_isol_drawdown_gm2", "d_ls_o2_inv_min", "d_ls_do_bot_min", "d_ls_h17_oxy", "d_first_anox_doy", "d_hw10_do_bot", "d_hw10_h17_oxy"]
                entry = {m: boot_median_ci(sub_r[m], clusters=sub_r["wj"]) for m in mets if m in sub_r.columns}
                entry["ice_transition_counts"] = {
                    "n_lakes": int(len(sub_r)),
                    "total_ctrl_iced_ly": int(sub_r["n_ctrl_iced"].sum()),
                    "total_scen_iced_ly": int(sub_r["n_scen_iced"].sum()),
                    "total_paired_iced_ly": int(sub_r["n_paired_iced"].sum()),
                    "total_became_ice_free_ly": int(sub_r["n_became_ice_free"].sum()),
                    "n_lakes_with_any_ice_free_transition": int((sub_r["n_became_ice_free"] > 0).sum()),
                }
                core_summary[mod][sc][rg] = entry

    # 1b. Pre-specified Near-Null Summer Heatwave Bottom-DO Equivalence Margin (|dDO| <= 0.15 mg/L) by Regime!
    EQ_MARGIN = 0.15
    summer_hw_equiv = {}
    for mod, ddf in [("SymMix_Oxy", d_sym), ("Simstrat_AED2", d_sim)]:
        summer_hw_equiv[mod] = {}
        for sc in ("SUMMER_HW5_4C", "SUMMER_HW5_6C"):
            summer_hw_equiv[mod][sc] = {}
            sub_s = ddf[(ddf["scenario"] == sc) & (ddf["fsed_mmol"] == -40.0)]
            for rg in regimes:
                sr = sub_s[sub_s["regime"] == rg]
                rec_eq = {}
                for col in ("d_hw10_do_bot", "d_ls_do_bot_min"):
                    v = sr[col].to_numpy(float); v = v[np.isfinite(v)]
                    st_b = boot_median_ci(sr[col], clusters=sr["wj"])
                    ci_w = st_b["ci95_med_wcell"]
                    rec_eq[col] = {
                        **st_b,
                        "equiv_margin_mgl": EQ_MARGIN,
                        "frac_within_equiv_margin": round(float(np.mean(np.abs(v) <= EQ_MARGIN)), 4) if len(v) else None,
                        "n_exceed_margin": int(np.sum(np.abs(v) > EQ_MARGIN)),
                        "max_abs_mgl": round(float(np.max(np.abs(v))), 4) if len(v) else None,
                        "wcell_ci95_inside_margin": bool(ci_w[0] is not None and ci_w[0] >= -EQ_MARGIN and ci_w[1] <= EQ_MARGIN),
                    }
                summer_hw_equiv[mod][sc][rg] = rec_eq

    # 2. Seasonal Diode Comparison: SPRING_PULSE_14D (+4C) vs SUMMER_PULSE_14D (+4C) across ALL 3 MODELS!
    diode_3m = {}
    for mod, ddf in [("SymMix_Oxy", d_sym), ("Simstrat_AED2", d_sim), ("GLM_v305", d_glm)]:
        sp = ddf[(ddf["scenario"] == "SPRING_PULSE_14D") & (ddf["fsed_mmol"] == -40.0)].set_index("lake_id")
        su = ddf[(ddf["scenario"] == "SUMMER_PULSE_14D") & (ddf["fsed_mmol"] == -40.0)].set_index("lake_id")
        common = sp.index.intersection(su.index)
        m = sp.loc[common, ["regime", "wj", "d_ls_qh_mjm2", "d_ls_t_bot"]].join(su.loc[common, ["d_ls_qh_mjm2", "d_ls_t_bot"]], lsuffix="_sp", rsuffix="_su")
        m["diode_diff_qh"] = m["d_ls_qh_mjm2_sp"] - m["d_ls_qh_mjm2_su"]
        m["diode_diff_tbot"] = m["d_ls_t_bot_sp"] - m["d_ls_t_bot_su"]
        diode_3m[mod] = {}
        for rg in regimes:
            mr = m[m["regime"] == rg]
            diode_3m[mod][rg] = {
                "n": int(len(mr)),
                "spring_dQh": boot_median_ci(mr["d_ls_qh_mjm2_sp"], clusters=mr["wj"]),
                "summer_dQh": boot_median_ci(mr["d_ls_qh_mjm2_su"], clusters=mr["wj"]),
                "spring_minus_summer_dQh": boot_median_ci(mr["diode_diff_qh"], clusters=mr["wj"]),
                "spring_minus_summer_dTbot": boot_median_ci(mr["diode_diff_tbot"], clusters=mr["wj"]),
            }

    # 3. Two-Stage Ventilation-Demand Sign-Flip Matrix (Regime x Trophic Fsed under WINT_WARM_4C vs CTRL)!
    sign_flip = {}
    for mod, ddf in [("SymMix_Oxy", d_sym), ("Simstrat_AED2", d_sim)]:
        sign_flip[mod] = {}
        for fs in [-15.0, -40.0, -80.0]:
            k_fs = f"Fsed_{int(abs(fs))}mmol"
            sign_flip[mod][k_fs] = {}
            sub = ddf[(ddf["scenario"] == "WINT_WARM_4C") & (ddf["fsed_mmol"] == fs)]
            for rg in regimes:
                sr = sub[sub["regime"] == rg]
                unc = sr[sr["ctrl_first_anox_doy"] > 136.0]
                sign_flip[mod][k_fs][rg] = {
                    "n": int(len(sr)),
                    "d_iceoff_doy": boot_median_ci(sr["d_iceoff_doy"], clusters=sr["wj"]),
                    "d_spring_o2_inv_gain": boot_median_ci(sr["d_spring_o2_inv_gm2"], clusters=sr["wj"]),
                    "d_isol_drawdown_cost": boot_median_ci(sr["d_isol_drawdown_gm2"], clusters=sr["wj"]),
                    "d_net_ls_o2_inv_min": boot_median_ci(sr["d_ls_o2_inv_min"], clusters=sr["wj"]),
                    "d_net_ls_do_bot_min": boot_median_ci(sr["d_ls_do_bot_min"], clusters=sr["wj"]),
                    "d_anox_days": boot_median_ci(sr["d_anox_days"], clusters=sr["wj"]),
                    "d_first_anox_doy_all": boot_median_ci(sr["d_first_anox_doy"], clusters=sr["wj"]),
                    "d_first_anox_doy_uncensored_after_may15": boot_median_ci(unc["d_first_anox_doy"], clusters=unc["wj"]),
                }

    # 4. Pairwise Inter-Model Agreement on Common Lake Coordinates (SymMix vs Simstrat vs GLM!)
    agreement = {}
    pairs = [("SymMix_Oxy", d_sym, "Simstrat_AED2", d_sim), ("SymMix_Oxy", d_sym, "GLM_v305", d_glm), ("Simstrat_AED2", d_sim, "GLM_v305", d_glm)]
    for m1, df1, m2, df2 in pairs:
        k_p = f"{m1}_vs_{m2}"
        agreement[k_p] = {}
        for sc in ["WINT_WARM_4C", "SPRING_PULSE_14D", "SUMMER_HW5_6C"]:
            s1 = df1[(df1["scenario"] == sc) & (df1["fsed_mmol"] == -40.0)].set_index("lake_id")
            s2 = df2[(df2["scenario"] == sc) & (df2["fsed_mmol"] == -40.0)].set_index("lake_id")
            cm = s1.index.intersection(s2.index)
            vars_c = ["d_iceoff_doy", "d_ls_qh_mjm2", "d_ls_t_bot", "d_hw10_t_surf", "d_hw10_z_t17"]
            if m1 != "GLM_v305" and m2 != "GLM_v305":
                vars_c += ["d_spring_o2_inv_gm2", "d_ls_o2_inv_min", "d_ls_do_bot_min", "d_hw10_do_bot"]
            agreement[k_p][sc] = {}
            for vc in vars_c:
                x = s1.loc[cm, vc].to_numpy(float)
                y = s2.loc[cm, vc].to_numpy(float)
                ok = np.isfinite(x) & np.isfinite(y)
                if np.sum(ok) < 10:
                    continue
                x, y = x[ok], y[ok]
                nz = (np.abs(x) > 1e-4) & (np.abs(y) > 1e-4)
                agreement[k_p][sc][vc] = {
                    "n": int(len(x)),
                    "spearman_rho": round(float(stats.spearmanr(x, y)[0]), 4),
                    "pearson_r": round(float(stats.pearsonr(x, y)[0]), 4),
                    "sign_agree_frac": round(float(np.mean(np.sign(x[nz]) == np.sign(y[nz]))), 4) if np.sum(nz) >= 5 else None,
                    "med_diff_m1_minus_m2": round(float(np.median(x - y)), 4),
                }

    # 5. Leave-One-Regime-Out & Leave-Top-5-High-Influence-Lakes-Out Robustness (on WINT_WARM_4C seasonal-ice core!)
    robustness = {}
    for mod, ddf in [("SymMix_Oxy", d_sym), ("Simstrat_AED2", d_sim), ("GLM_v305", d_glm)]:
        ice_lakes = ddf[(ddf["scenario"] == "WINT_WARM_4C") & (ddf["fsed_mmol"] == -40.0) & (ddf["regime"] != "Marginal_Ice_Warm_Monomictic")].copy()
        # Drop top 5 largest |d_ls_qh_mjm2| leverage lakes
        top5 = ice_lakes.reindex(ice_lakes["d_ls_qh_mjm2"].abs().sort_values(ascending=False).index).head(5)["lake_id"]
        trimmed = ice_lakes[~ice_lakes["lake_id"].isin(top5)]
        robustness[mod] = {
            "all_ice_regimes_dQh": boot_median_ci(ice_lakes["d_ls_qh_mjm2"], clusters=ice_lakes["wj"]),
            "drop_top5_leverage_dQh": boot_median_ci(trimmed["d_ls_qh_mjm2"], clusters=trimmed["wj"]),
            "all_ice_regimes_dTbot": boot_median_ci(ice_lakes["d_ls_t_bot"], clusters=ice_lakes["wj"]),
            "drop_top5_leverage_dTbot": boot_median_ci(trimmed["d_ls_t_bot"], clusters=trimmed["wj"]),
        }

    report = {
        "n_cohort_lakes": int(len(coh)),
        "n_unique_weather_cells": int(coh["wj"].nunique()),
        "model_lake_counts": {
            "SymMix_Oxy": int(sym["lake_id"].nunique()),
            "Simstrat_AED2": int(sim["lake_id"].nunique()),
            "GLM_v305": int(glm["lake_id"].nunique()),
        },
        "glm_attrition_lakes": sorted(list(set(coh["lake_id"]) - set(glm["lake_id"]))),
        "protocol_invariance_and_zref_audit": invariance_audit,
        "core_regime_scenario_summary": core_summary,
        "summer_hw_bottom_do_equivalence_015mgl": summer_hw_equiv,
        "seasonal_diode_3model": diode_3m,
        "ventilation_demand_sign_flip": sign_flip,
        "inter_model_agreement": agreement,
        "leverage_robustness": robustness,
    }
    (P3 / "phase3_3model_synthesis_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("[Phase 3 Synthesis] Saved phase3_3model_synthesis_report.json!")
    print("Model lake counts:", report["model_lake_counts"])
    print("\n--- SEASONAL DIODE (SPRING - SUMMER +4C 14d dQh MJ/m2, Temperate/Boreal) ---")
    for m in ("SymMix_Oxy", "Simstrat_AED2", "GLM_v305"):
        print(f"  {m:<15}:", diode_3m[m]["Temperate_Boreal_Seasonal_Ice"]["spring_minus_summer_dQh"])
    print("\n--- SUMMER HW5 +6C TOP SQUEEZE vs BOTTOM DECOUPLING (Temperate/Boreal) ---")
    for m in ("SymMix_Oxy", "Simstrat_AED2", "GLM_v305"):
        c = core_summary[m]["SUMMER_HW5_6C"]["Temperate_Boreal_Seasonal_Ice"]
        print(f"  {m:<15}: hw10_dTs={c['d_hw10_t_surf']['median']}, hw10_dzT17={c['d_hw10_z_t17']['median']}, hw10_dTb={c['d_hw10_t_bot']['median']}, hw10_dDOb={c.get('d_hw10_do_bot', {}).get('median')}")
    print("\n--- VENTILATION-DEMAND SIGN FLIP (WINT_WARM_4C net dO2_inv_min g/m2) ---")
    for m in ("SymMix_Oxy", "Simstrat_AED2"):
        for fs in ("Fsed_15mmol", "Fsed_40mmol", "Fsed_80mmol"):
            tb_v = sign_flip[m][fs]["Temperate_Boreal_Seasonal_Ice"]["d_net_ls_o2_inv_min"]
            ar_v = sign_flip[m][fs]["Arctic_Subarctic_Short_Isolation"]["d_net_ls_o2_inv_min"]
            print(f"  {m:<14} {fs}: Temp/Bor med={tb_v['median']} (neg={tb_v['frac_neg']}) | Arctic med={ar_v['median']} (pos={ar_v['frac_pos']})")


if __name__ == "__main__":
    main()
