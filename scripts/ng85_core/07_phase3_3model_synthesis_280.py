#!/usr/bin/env python3
"""Phase 3 (Global 280-Lake Benchmark) — 3-Independent-Model (GeoGate-Oxy, Simstrat+AED2, GLM v3.05)
Cross-Regime Synthesis, Zero-Floor-Free Heatwave Verification, Optical Browning Factorial (kd=0.25 vs 1.50),
and Non-US/Europe Regional Replication Audit."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"d:\Gemini project\nature_sod_manuscript")
P3 = ROOT / ".v11_work/phase3_280"
DATA = ROOT / "data"


def boot_median_ci(arr, clusters=None, n_boot=2000, seed=20261207):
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
        uniq, inv, cnts = np.unique(cl, return_inverse=True, return_counts=True)
        n_wc = int(len(uniq))
        if np.all(cnts == 1):
            # Each lake has its own unique native MERRA-2 cell -> identical to lake bootstrap!
            ci_wc = [round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)]
        else:
            # Fast vectorized weighted-cluster bootstrap using exact cluster member counts
            idx_m = rng.integers(0, n_wc, size=(n_boot, n_wc))
            by_c = [x[inv == u] for u in range(n_wc)]
            bs_c = np.fromiter((np.median(np.concatenate([by_c[i] for i in row])) for row in idx_m), dtype=float, count=n_boot)
            ci_wc = [round(float(np.quantile(bs_c, 0.025)), 4), round(float(np.quantile(bs_c, 0.975)), 4)]
    try:
        nz = x[np.abs(x) > 1e-12]
        pw = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 5 else np.nan
    except Exception:
        pw = np.nan
    return {
        "n": int(len(x)),
        "n_wcells": n_wc,
        "median": round(float(np.median(x)), 6),
        "mean": round(float(np.mean(x)), 6),
        "iqr": [round(float(np.quantile(x, 0.25)), 4), round(float(np.quantile(x, 0.75)), 4)],
        "ci95_med": [round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)],
        "ci95_med_wcell": ci_wc,
        "frac_pos": round(float(np.mean(x > 0.0)), 6),
        "frac_neg": round(float(np.mean(x < 0.0)), 6),
        "p_wilcox": None if not np.isfinite(pw) else float(f"{pw:.3e}"),
    }


def paired_delta_table(df_ann, model_name, has_do=True):
    d = df_ann.copy()
    if "fsed_mmol" not in d.columns:
        d["fsed_mmol"] = -40.0
    isolated_2019_scens = {"SPRING_PULSE_14D", "SUMMER_PULSE_14D", "SUMMER_HW5_4C", "SUMMER_HW5_6C"}
    # Map each scenario to its exact baseline control (matching optical clarity for KD025/KD150!)
    ctrl_map = {
        "WINT_WARM_2C": "CTRL",
        "WINT_WARM_4C": "CTRL",
        "SPRING_PULSE_14D": "CTRL",
        "SUMMER_PULSE_14D": "CTRL",
        "SUMMER_HW5_4C": "CTRL",
        "SUMMER_HW5_6C": "CTRL",
        "WINT4C_KD025": "CTRL_KD025",
        "WINT4C_KD150": "CTRL_KD150",
    }
    val_cols = [c for c in [
        "iceoff_doy", "ice_days", "ls_t_surf", "ls_t_bot", "ls_qh_mjm2",
        "ls_z_t17", "ls_z_t20", "hw10_t_surf", "hw10_t_bot", "hw10_z_t17",
        "spring_o2_inv_gm2", "spring_do_bot", "isol_drawdown_gm2",
        "ls_do_bot_mean", "ls_do_bot_min", "ls_o2_inv_mean", "ls_o2_inv_min",
        "ls_h17_oxy", "first_anox_doy", "anox_days", "hw10_do_bot", "hw10_h17_oxy",
    ] if c in d.columns]

    rows = []
    for (sc, fs), g in d.groupby(["scenario", "fsed_mmol"]):
        if sc not in ctrl_map:
            continue
        ctrl_sc = ctrl_map[sc]
        yrs_use = [2019] if sc in isolated_2019_scens else list(range(2016, 2024))
        gs_yr = g[g["year"].isin(yrs_use)]
        gc_yr = d[(d["scenario"] == ctrl_sc) & (d["fsed_mmol"] == fs) & (d["year"].isin(yrs_use))]
        mp = gs_yr.merge(gc_yr, on=["lake_id", "regime", "year"], suffixes=("_sc", "_ct"))
        for (lid, rg), grp in mp.groupby(["lake_id", "regime"]):
            rec = {"model": model_name, "lake_id": lid, "regime": rg, "scenario": sc, "fsed_mmol": fs}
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
                rec[f"d_{c}"] = float(np.mean(vs[both] - vc[both])) if np.any(both) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def main():
    coh = pd.read_csv(DATA / "ng90_cohort_280lakes_global.csv")
    geo = pd.read_csv(DATA / "ng90_phase3_geogate_280lakes_annual.csv")
    sim = pd.read_csv(DATA / "ng90_phase3_simstrat_280lakes_annual.csv")
    glm = pd.read_csv(DATA / "ng90_phase3_glm_280lakes_annual.csv")

    d_geo = paired_delta_table(geo, "GeoGate_Oxy", has_do=True).merge(coh[["lake_id", "wj", "macro_region", "country", "is_us_or_europe"]], on="lake_id", how="left")
    d_sim = paired_delta_table(sim, "Simstrat_AED2", has_do=True).merge(coh[["lake_id", "wj", "macro_region", "country", "is_us_or_europe"]], on="lake_id", how="left")
    d_glm = paired_delta_table(glm, "GLM_v305", has_do=False).merge(coh[["lake_id", "wj", "macro_region", "country", "is_us_or_europe"]], on="lake_id", how="left")

    # Hard verification: zref parity & pre-summer 2019 ice-off invariance
    zref_exp = coh.set_index("lake_id")["zref_common_m"].round(3).to_dict()
    hemi_map = coh.set_index("lake_id")["hemisphere"].to_dict()
    invariance_audit = {}
    for mod, raw_df in [("GeoGate_Oxy", geo), ("Simstrat_AED2", sim), ("GLM_v305", glm)]:
        max_zr = float(np.max(np.abs(raw_df["zref_m"] - raw_df["lake_id"].map(zref_exp))))
        assert max_zr < 1e-6, f"zref mismatch in {mod}: {max_zr}"
        c19 = raw_df[(raw_df["scenario"] == "CTRL") & (raw_df["year"] == 2019)]
        if "fsed_mmol" in c19.columns:
            c19 = c19[c19["fsed_mmol"] == -40.0]
        c19 = c19.set_index("lake_id")["iceoff_doy"]
        inv_m = {}
        for sc_su, pstart_nh in (("SUMMER_PULSE_14D", 201), ("SUMMER_HW5_4C", 213), ("SUMMER_HW5_6C", 213)):
            s19 = raw_df[(raw_df["scenario"] == sc_su) & (raw_df["year"] == 2019)]
            if "fsed_mmol" in s19.columns:
                s19 = s19[s19["fsed_mmol"] == -40.0]
            s19 = s19.set_index("lake_id")["iceoff_doy"]
            cm = c19.index.intersection(s19.index)
            pre_ids = [lid for lid in cm if pd.notna(c19[lid]) and (hemi_map[lid] == "SH" or float(c19[lid]) < pstart_nh)]
            diff_pre = (s19.loc[pre_ids] - c19.loc[pre_ids]).dropna() if pre_ids else pd.Series(dtype=float)
            inv_m[sc_su] = {
                "n_pre_pert_iced": int(len(pre_ids)),
                "max_abs_diff_days_pre_pert": float(np.max(np.abs(diff_pre))) if len(diff_pre) else 0.0,
            }
        invariance_audit[mod] = {"max_zref_diff_m": max_zr, "pre_summer_2019_iceoff": inv_m}

    d_all = pd.concat([d_geo, d_sim, d_glm], ignore_index=True)
    d_all = d_all.merge(coh[["lake_id", "lat", "lon", "H", "Hbar", "A0_km2", "elev_m", "kd_m1", "kd_source", "t_wint_C", "zref_common_m"]], on="lake_id", how="left")
    d_all.to_csv(DATA / "ng90_phase3_3model_paired_deltas_280lakes.csv", index=False)

    regimes = ["Temperate_Boreal_Seasonal_Ice", "Arctic_Subarctic_Short_Isolation", "High_Alpine_Long_Ice", "Marginal_Ice_Warm_Monomictic"]

    # 1. Core Regime x Scenario x Model Summary
    core_summary = {}
    for mod, ddf in [("GeoGate_Oxy", d_geo), ("Simstrat_AED2", d_sim), ("GLM_v305", d_glm)]:
        core_summary[mod] = {}
        for sc in ["WINT_WARM_2C", "WINT_WARM_4C", "SPRING_PULSE_14D", "SUMMER_PULSE_14D", "SUMMER_HW5_4C", "SUMMER_HW5_6C", "WINT4C_KD025", "WINT4C_KD150"]:
            core_summary[mod][sc] = {}
            sub_s = ddf[(ddf["scenario"] == sc) & (ddf["fsed_mmol"] == -40.0)]
            for rg in regimes:
                sub_r = sub_s[sub_s["regime"] == rg]
                mets = ["d_iceoff_doy", "d_ice_days", "d_ls_t_surf", "d_ls_t_bot", "d_ls_qh_mjm2", "d_hw10_t_surf", "d_hw10_t_bot", "d_hw10_z_t17"]
                if mod != "GLM_v305":
                    mets += ["d_spring_o2_inv_gm2", "d_isol_drawdown_gm2", "d_ls_o2_inv_min", "d_ls_o2_inv_mean", "d_ls_do_bot_min", "d_ls_h17_oxy", "d_first_anox_doy", "d_anox_days", "d_hw10_do_bot", "d_hw10_h17_oxy"]
                core_summary[mod][sc][rg] = {m: boot_median_ci(sub_r[m], clusters=sub_r["wj"]) for m in mets if m in sub_r.columns}
                core_summary[mod][sc][rg]["ice_transition_counts"] = {
                    "total_ctrl_iced_ly": int(sub_r["n_ctrl_iced"].sum()),
                    "total_became_ice_free_ly": int(sub_r["n_became_ice_free"].sum()),
                }

    # Leverage robustness: drop top-5 seasonal-ice leverage lakes (by |d_ls_qh_mjm2|) under WINT_WARM_4C
    leverage_rob = {}
    for mod, ddf in [("GeoGate_Oxy", d_geo), ("Simstrat_AED2", d_sim), ("GLM_v305", d_glm)]:
        si = ddf[(ddf["scenario"] == "WINT_WARM_4C") & (ddf["fsed_mmol"] == -40.0) & (ddf["regime"] != "Marginal_Ice_Warm_Monomictic")].copy()
        si = si.dropna(subset=["d_ls_qh_mjm2"])
        si_trim = si.iloc[np.argsort(np.abs(si["d_ls_qh_mjm2"].to_numpy()))[:-5]]
        leverage_rob[mod] = {
            "drop_top5_leverage_dQh": boot_median_ci(si_trim["d_ls_qh_mjm2"], clusters=si_trim["wj"]),
        }

    # Export stratification diode CSV (with zero-floor-free oxy05 flag!) for Fig. 2c
    diode_rows = []
    for mod, ddf in [("GeoGate_Oxy", d_geo), ("Simstrat_AED2", d_sim)]:
        for fs in (-40.0, -15.0):
            sub = ddf[(ddf["scenario"] == "SUMMER_HW5_6C") & (ddf["fsed_mmol"] == fs)].merge(
                coh[["lake_id", "lat", "H", "A0_km2"]], on="lake_id", how="left"
            )
            sub["ctrl_dt_strat_C"] = sub["ctrl_ls_t_surf"] - sub["ctrl_ls_t_bot"]
            sub["exceeds_015_hw10"] = sub["d_hw10_do_bot"].abs() > 0.15
            sub["exceeds_015_lsmin"] = sub["d_ls_do_bot_min"].abs() > 0.15
            sub["ctrl_oxy_ge_05"] = sub["ctrl_ls_do_bot_min"] >= 0.5
            diode_rows.append(sub[[
                "model", "fsed_mmol", "lake_id", "regime", "macro_region", "lat", "H", "A0_km2", "ctrl_ice_days",
                "ctrl_ls_t_surf", "ctrl_ls_t_bot", "ctrl_dt_strat_C", "ctrl_ls_do_bot_min", "ctrl_oxy_ge_05",
                "d_hw10_t_surf", "d_hw10_t_bot", "d_hw10_do_bot", "d_ls_do_bot_min", "d_ls_o2_inv_mean",
                "d_hw10_z_t17", "d_hw10_h17_oxy", "exceeds_015_hw10", "exceeds_015_lsmin"
            ]])
    pd.concat(diode_rows, ignore_index=True).to_csv(DATA / "ng90_phase3_stratification_diode_280lakes.csv", index=False)

    # 2. P0-2 ZERO-FLOOR-FREE INITIALLY OXYGENATED HEATWAVE AUDIT!
    hw_floor_audit = {}
    for mod, ddf in [("GeoGate_Oxy", d_geo), ("Simstrat_AED2", d_sim)]:
        hw_floor_audit[mod] = {}
        for fs in [-15.0, -40.0, -80.0]:
            k_fs = f"Fsed_{int(abs(fs))}mmol"
            g = ddf[(ddf["scenario"] == "SUMMER_HW5_6C") & (ddf["fsed_mmol"] == fs)].copy()
            g["dT_ctrl"] = g["ctrl_ls_t_surf"] - g["ctrl_ls_t_bot"]
            oxy05 = g[g["ctrl_ls_do_bot_min"] >= 0.5]
            oxy05_st = oxy05[oxy05["dT_ctrl"] >= 5.0]
            oxy05_wk = oxy05[oxy05["dT_ctrl"] < 5.0]
            inv10 = g[g["ctrl_ls_o2_inv_mean"] >= 10.0]
            inv10_st = inv10[inv10["dT_ctrl"] >= 5.0]
            inv10_st_and_oxy = inv10_st[inv10_st["ctrl_ls_do_bot_min"] >= 0.5]
            hw_floor_audit[mod][k_fs] = {
                "n_total": int(len(g)),
                "n_floor_lt_001": int((g["ctrl_ls_do_bot_min"] < 0.01).sum()),
                "n_ctrl_min_ge_05": int(len(oxy05)),
                "n_ctrl_min_ge_05_strat": int(len(oxy05_st)),
                "n_ctrl_min_ge_05_weak": int(len(oxy05_wk)),
                "n_inv10_strat_separate": int(len(inv10_st)),
                "n_inv10_strat_also_oxy05": int(len(inv10_st_and_oxy)),
                "all_d_do_min": boot_median_ci(g["d_ls_do_bot_min"], clusters=g["wj"]),
                "oxy05_all_d_do_min": boot_median_ci(oxy05["d_ls_do_bot_min"], clusters=oxy05["wj"]),
                "oxy05_strat_d_do_min": boot_median_ci(oxy05_st["d_ls_do_bot_min"], clusters=oxy05_st["wj"]),
                "oxy05_strat_d_o2_inv_mean": boot_median_ci(oxy05_st["d_ls_o2_inv_mean"], clusters=oxy05_st["wj"]),
                "oxy05_strat_d_hw10_do": boot_median_ci(oxy05_st["d_hw10_do_bot"], clusters=oxy05_st["wj"]),
                "oxy05_strat_worst_d_do_min": round(float(oxy05_st["d_ls_do_bot_min"].min()), 4) if len(oxy05_st) else None,
                "oxy05_weak_d_do_min": boot_median_ci(oxy05_wk["d_ls_do_bot_min"], clusters=oxy05_wk["wj"]),
                "oxy05_weak_worst_d_do_min": round(float(oxy05_wk["d_ls_do_bot_min"].min()), 4) if len(oxy05_wk) else None,
                "inv10_strat_d_o2_inv_mean": boot_median_ci(inv10_st["d_ls_o2_inv_mean"], clusters=inv10_st["wj"]),
                "inv10_strat_d_drawdown": boot_median_ci(inv10_st["d_isol_drawdown_gm2"], clusters=inv10_st["wj"]),
                "n_exceed_015_min_all": int((g["d_ls_do_bot_min"].abs() > 0.15).sum()),
                "n_exceed_015_hw10_all": int((g["d_hw10_do_bot"].abs() > 0.15).sum()),
            }

    # 3. Two-Stage Ventilation-Demand Sign-Flip Matrix (Regime x Fsed + Optical Browning kd=0.25 vs 1.50!)
    sign_flip = {}
    for mod, ddf in [("GeoGate_Oxy", d_geo), ("Simstrat_AED2", d_sim)]:
        sign_flip[mod] = {}
        for label, sc, fs in [
            ("Fsed_15mmol", "WINT_WARM_4C", -15.0),
            ("Fsed_40mmol", "WINT_WARM_4C", -40.0),
            ("Fsed_80mmol", "WINT_WARM_4C", -80.0),
            ("Optical_Clear_kd025_F40", "WINT4C_KD025", -40.0),
            ("Optical_Brown_kd150_F40", "WINT4C_KD150", -40.0),
        ]:
            sign_flip[mod][label] = {}
            sub = ddf[(ddf["scenario"] == sc) & (ddf["fsed_mmol"] == fs)]
            for rg in regimes:
                sr = sub[sub["regime"] == rg]
                unc = sr[sr["ctrl_first_anox_doy"] > 136.0]
                sign_flip[mod][label][rg] = {
                    "n": int(len(sr)),
                    "d_iceoff_doy": boot_median_ci(sr["d_iceoff_doy"], clusters=sr["wj"]),
                    "d_spring_o2_inv_gain": boot_median_ci(sr["d_spring_o2_inv_gm2"], clusters=sr["wj"]),
                    "d_isol_drawdown_cost": boot_median_ci(sr["d_isol_drawdown_gm2"], clusters=sr["wj"]),
                    "d_net_ls_o2_inv_min": boot_median_ci(sr["d_ls_o2_inv_min"], clusters=sr["wj"]),
                    "d_net_ls_do_bot_min": boot_median_ci(sr["d_ls_do_bot_min"], clusters=sr["wj"]),
                    "d_anox_days": boot_median_ci(sr["d_anox_days"], clusters=sr["wj"]),
                    "d_first_anox_doy_uncensored": boot_median_ci(unc["d_first_anox_doy"], clusters=unc["wj"]),
                }

    # 4. Non-US/Europe Regional Replication Breakdown (Siberia, Canada, Alaska, QTP, East Asia, SH vs US & Europe!)
    regional_rep = {}
    for mod, ddf in [("GeoGate_Oxy", d_geo), ("Simstrat_AED2", d_sim), ("GLM_v305", d_glm)]:
        sub = ddf[(ddf["scenario"] == "WINT_WARM_4C") & (ddf["fsed_mmol"] == -40.0)]
        regional_rep[mod] = {}
        for mreg, g in sub.groupby("macro_region"):
            rec = {
                "n": int(len(g)),
                "d_ls_qh_mjm2": boot_median_ci(g["d_ls_qh_mjm2"], clusters=g["wj"]),
                "d_iceoff_doy": boot_median_ci(g["d_iceoff_doy"], clusters=g["wj"]),
            }
            if mod != "GLM_v305":
                rec["d_spring_o2_inv_gm2"] = boot_median_ci(g["d_spring_o2_inv_gm2"], clusters=g["wj"])
                rec["d_ls_o2_inv_min"] = boot_median_ci(g["d_ls_o2_inv_min"], clusters=g["wj"])
                rec["d_anox_days"] = boot_median_ci(g["d_anox_days"], clusters=g["wj"])
            regional_rep[mod][mreg] = rec
        # Explicit US (incl. Alaska) + Europe vs Strictly Outside US & Europe split by regime
        for split_name, mask_fn in [("US_Europe", lambda s: s["is_us_or_europe"].astype(bool)),
                                     ("Non_US_Europe", lambda s: ~s["is_us_or_europe"].astype(bool))]:
            sp = sub[mask_fn(sub)]
            for rg in regimes:
                sr = sp[sp["regime"] == rg]
                if len(sr) >= 3:
                    key = f"{split_name}__{rg}"
                    rec = {"n": int(len(sr)), "d_ls_qh_mjm2": boot_median_ci(sr["d_ls_qh_mjm2"], clusters=sr["wj"])}
                    if mod != "GLM_v305":
                        rec["d_spring_o2_inv_gm2"] = boot_median_ci(sr["d_spring_o2_inv_gm2"], clusters=sr["wj"])
                        rec["d_ls_o2_inv_min"] = boot_median_ci(sr["d_ls_o2_inv_min"], clusters=sr["wj"])
                    regional_rep[mod][key] = rec

    # 5. Pairwise Inter-Model Agreement (with strict >1e-4 eligibility rule!)
    agreement = {}
    for m1, df1, m2, df2 in [("GeoGate_Oxy", d_geo, "Simstrat_AED2", d_sim), ("GeoGate_Oxy", d_geo, "GLM_v305", d_glm), ("Simstrat_AED2", d_sim, "GLM_v305", d_glm)]:
        kp = f"{m1}_vs_{m2}"
        agreement[kp] = {}
        for sc in ["WINT_WARM_4C", "WINT4C_KD025", "WINT4C_KD150", "SUMMER_HW5_6C"]:
            s1 = df1[(df1["scenario"] == sc) & (df1["fsed_mmol"] == -40.0)].set_index("lake_id")
            s2 = df2[(df2["scenario"] == sc) & (df2["fsed_mmol"] == -40.0)].set_index("lake_id")
            cm = s1.index.intersection(s2.index)
            vars_c = ["d_iceoff_doy", "d_ls_qh_mjm2", "d_ls_t_bot", "d_hw10_t_surf"]
            if m1 != "GLM_v305" and m2 != "GLM_v305":
                vars_c += ["d_spring_o2_inv_gm2", "d_ls_o2_inv_min", "d_ls_do_bot_min", "d_anox_days"]
            agreement[kp][sc] = {}
            for vc in vars_c:
                x = s1.loc[cm, vc].to_numpy(float); y = s2.loc[cm, vc].to_numpy(float)
                ok = np.isfinite(x) & np.isfinite(y)
                if np.sum(ok) < 10:
                    continue
                x, y = x[ok], y[ok]
                nz = (np.abs(x) > 1e-4) & (np.abs(y) > 1e-4)
                rho_v = float(stats.spearmanr(x, y)[0])
                agreement[kp][sc][vc] = {
                    "n": int(len(x)),
                    "n_sign_elig": int(np.sum(nz)),
                    "n_sign_agree": int(np.sum(np.sign(x[nz]) == np.sign(y[nz]))),
                    "spearman_rho": round(rho_v, 4) if np.isfinite(rho_v) else None,
                    "sign_agree_frac": round(float(np.mean(np.sign(x[nz]) == np.sign(y[nz]))), 4) if np.sum(nz) >= 5 else None,
                }

    # Exact GLM completeness & seasonal-ice positive dQh lake counts across all 3 engines
    glm_n_scens = glm.groupby("lake_id")["scenario"].nunique()
    glm_w4_paired = d_glm[d_glm["scenario"] == "WINT_WARM_4C"]["lake_id"].nunique()
    seas_pos_qh = {}
    for mod, ddf in [("GeoGate_Oxy", d_geo), ("Simstrat_AED2", d_sim), ("GLM_v305", d_glm)]:
        si = ddf[(ddf["scenario"] == "WINT_WARM_4C") & (ddf["fsed_mmol"] == -40.0) & (ddf["regime"] != "Marginal_Ice_Warm_Monomictic")].dropna(subset=["d_ls_qh_mjm2"])
        seas_pos_qh[mod] = {"n_pos": int((si["d_ls_qh_mjm2"] > 0).sum()), "n_total": int(len(si))}

    report = {
        "n_cohort_lakes": int(len(coh)),
        "n_unique_native_weather_cells": int(coh["wj"].nunique()),
        "non_us_eu_count": int((~coh["is_us_or_europe"].astype(bool)).sum()),
        "non_us_eu_frac": round(float((~coh["is_us_or_europe"].astype(bool)).mean()), 4),
        "model_lake_counts": {
            "GeoGate_Oxy": int(geo["lake_id"].nunique()),
            "Simstrat_AED2": int(sim["lake_id"].nunique()),
            "GLM_v305": int(glm["lake_id"].nunique()),
            "GLM_v305_w4_paired": int(glm_w4_paired),
            "GLM_v305_complete_all_11_scenarios": int((glm_n_scens == glm["scenario"].nunique()).sum()),
        },
        "seasonal_ice_positive_dQh_counts": seas_pos_qh,
        "glm_attrition_lakes": sorted(list(set(coh["lake_id"]) - set(glm["lake_id"]))),
        "protocol_invariance_and_zref_audit": invariance_audit,
        "core_regime_scenario_summary": core_summary,
        "hw_zero_floor_free_audit": hw_floor_audit,
        "ventilation_demand_and_optical_sign_flip": sign_flip,
        "non_us_eu_regional_replication": regional_rep,
        "leverage_robustness": leverage_rob,
        "inter_model_agreement": agreement,
    }
    out_p = DATA / "ng90_phase3_3model_synthesis_280lakes.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Phase 3 280-Lake Synthesis COMPLETE] -> {out_p}")
    print("Model lake counts:", report["model_lake_counts"])
    print("\n--- ZERO-FLOOR-FREE HW5 +6C (Fsed=-40 & -15, Stratified Initially Oxygenated) ---")
    for m in ("GeoGate_Oxy", "Simstrat_AED2"):
        for fs in ("Fsed_15mmol", "Fsed_40mmol"):
            a = hw_floor_audit[m][fs]
            print(f"  {m:13s} {fs}: floor(<0.01)={a['n_floor_lt_001']}/{a['n_total']} | oxy05_strat(n={a['n_ctrl_min_ge_05_strat']}): med_dDO={a['oxy05_strat_d_do_min']['median']}, worst={a['oxy05_strat_worst_d_do_min']} | inv10_strat: med_dInv={a['inv10_strat_d_o2_inv_mean']['median']}")
    print("\n--- 4-REGIME + OPTICAL BROWNING SIGN FLIP (WINT_WARM_4C net dO2_inv_min g/m2) ---")
    for m in ("GeoGate_Oxy", "Simstrat_AED2"):
        for lbl in ("Fsed_15mmol", "Fsed_40mmol", "Fsed_80mmol", "Optical_Clear_kd025_F40", "Optical_Brown_kd150_F40"):
            ar = sign_flip[m][lbl]["Arctic_Subarctic_Short_Isolation"]["d_net_ls_o2_inv_min"]
            tb = sign_flip[m][lbl]["Temperate_Boreal_Seasonal_Ice"]["d_net_ls_o2_inv_min"]
            wm = sign_flip[m][lbl]["Marginal_Ice_Warm_Monomictic"]["d_net_ls_o2_inv_min"]
            wm_sp = sign_flip[m][lbl]["Marginal_Ice_Warm_Monomictic"]["d_spring_o2_inv_gain"]
            print(f"  {m:13s} {lbl:23s}: Arc_pos={ar['frac_pos']*100:5.1f}% ({ar['median']:+.2f}) | Tmp={tb['median']:+.2f} | Warm={wm['median']:+.2f} (sp_pos={wm_sp['frac_pos']*100:4.1f}%)")
    print("\n--- INTER-MODEL CONVERGENCE (WINT_WARM_4C) ---")
    for kp, dkp in agreement.items():
        w4 = dkp.get("WINT_WARM_4C", {})
        print(f"  {kp}:", {k: f"rho={v['spearman_rho']}, sign={v['n_sign_agree']}/{v['n_sign_elig']}" for k, v in w4.items()})


if __name__ == "__main__":
    main()
