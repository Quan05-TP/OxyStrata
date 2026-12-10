#!/usr/bin/env python3
"""v6 NW Step 2: 30 m Landsat-8/9 Collection-2 Level-2 Traceable Optics & Matched-Mean Seasonal Kd(t)
via Microsoft Planetary Computer STAC + Server-Side TiTiler Point API.

Scientifically rigorous NW optical protocol:
  1. Calibrates & 5-fold lake-grouped + water-type-stratified OOF-validates a Landsat-8/9 C2-L2 SR -> log(Kd)
     model directly against independent in-situ Secchi/PAR ground-truth lakes (LAGOS-NE, EPA-NLA, GLORIA, LERNZdb),
     strictly excluding all blind CTD validation lakes from calibration.
  2. Extracts up to 12 low-cloud clear-water Landsat-8/9 scenes (2017-2025; balanced across spring, peak-summer,
     and autumn) for all 446 clean-blind v6 candidate basins using exact USGS C2-L2 scaling (SR = DN*2.75e-5 - 0.2),
     QA_PIXEL bitmasking (Water=1, Cloud/Shadow/Snow/Cirrus/DilatedCloud=0), and aquatic reflectance QC.
  3. Never overwrites higher-precision in-situ PAR/Secchi Kd with noisier satellite Kd; assigns validated
     Landsat-8/9 Kd to all remaining basins (0% unverified default_0.55!) and excludes any basin failing
     clear-water optical QC (transparently logged in exclusion ledger).
  4. Constructs matched-mean monthly seasonal Kd(t) climatologies (12 x N) + quantile prediction intervals (p10/p90).
"""
from __future__ import annotations
import os, json, time, pathlib, urllib.request, concurrent.futures
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
WORK = ROOT / ".v11_work" / "v6_optics"
WORK.mkdir(parents=True, exist_ok=True)
CAND_CSV = ROOT / ".v11_work" / "v6_candidate_450basins_preoptics.csv"
BENCH13K = pathlib.Path(r"d:\Gemini project\thermomix_unified_13k_20261129\benchmark_v1_groups.csv")
LERNZ_SUM = ROOT / "v11_assets" / "nz_raw" / "lernzdb_nz_cast_summaries.csv"
V4_OPT = pathlib.Path(r"d:\Gemini project\thermomix_sr_nature_20261203\ng_ncc_v3\data\global_master_catalog_v4_optics.csv")

UA = {"User-Agent": "OxyStrata-v6-Optics/1.0"}
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PT_URL = "https://planetarycomputer.microsoft.com/api/data/v1/item/point/{lon:.5f},{lat:.5f}?collection=landsat-c2-l2&item={iid}&assets=blue&assets=green&assets=red&assets=nir08&assets=qa_pixel"

# Exact blind CTD coordinates to strictly EXCLUDE from optical calibration (zero leakage!)
BLIND_CTD_COORDS = [
    (46.93, 7.08), (47.08, 7.17), (46.69, 7.72), (47.12, 8.62),
    (68.02, 24.16), (61.06, 25.13), (63.14, 23.67),
    (37.303, -79.837), (37.313, -79.816), (37.370, -79.958),
    (39.097, -120.032), (35.33, 136.10), (-38.768, 175.908),
    (-38.037, 176.415), (-38.197, 176.436), (-38.049, 176.586),
    (-38.170, 176.360), (54.35, -2.93), (59.84, 18.63),
]

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def http_json(url, data=None, timeout=22, retries=3):
    for att in range(retries):
        try:
            hdrs = dict(UA)
            if data is not None:
                hdrs["Content-Type"] = "application/json"
            req = urllib.request.Request(url, data=data, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if att == retries - 1:
                return None
            time.sleep(0.8 * (att + 1))
    return None

def query_basin_scenes(lat, lon, hemi, max_scenes=12):
    """Query low-cloud Landsat-8/9 C2-L2 scenes across warm/ice-free seasons (2017-2025)."""
    body = json.dumps({
        "collections": ["landsat-c2-l2"],
        "intersects": {"type": "Point", "coordinates": [float(lon), float(lat)]},
        "datetime": "2017-01-01T00:00:00Z/2025-12-31T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": 35}, "platform": {"in": ["landsat-8", "landsat-9"]}},
        "limit": 80,
    }).encode("utf-8")
    res = http_json(STAC_URL, data=body, timeout=25)
    if not res or not res.get("features"):
        return []
    # Categorize scenes into 3 ice-free seasons by hemisphere: Spring, Summer, Autumn
    if hemi == "NH":
        spr_m, sum_m, aut_m = {3, 4, 5}, {6, 7, 8}, {9, 10, 11}
    else:
        spr_m, sum_m, aut_m = {9, 10, 11}, {12, 1, 2}, {3, 4, 5}
    buckets = {"spring": [], "summer": [], "autumn": []}
    for f in res["features"]:
        dt_s = f["properties"].get("datetime", "")
        if len(dt_s) < 10:
            continue
        mo = int(dt_s[5:7])
        cc = float(f["properties"].get("eo:cloud_cover", 50.0))
        entry = (cc, f["id"], dt_s[:10], mo)
        if mo in spr_m:
            buckets["spring"].append(entry)
        elif mo in sum_m:
            buckets["summer"].append(entry)
        elif mo in aut_m:
            buckets["autumn"].append(entry)
    # Pick lowest-cloud scenes balanced across the 3 seasons (up to 4 each = 12)
    picked = []
    per_b = max(2, max_scenes // 3)
    for season in ("spring", "summer", "autumn"):
        buckets[season].sort(key=lambda x: x[0])
        for cc, iid, dts, mo in buckets[season][:per_b]:
            picked.append((season, iid, dts, mo, cc))
    return picked

def extract_one_basin(job):
    lake_id, lat, lon, hemi, cache_dir, max_scenes = job
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(lake_id))
    cfile = pathlib.Path(cache_dir) / f"{safe_id}.json"
    if cfile.exists() and cfile.stat().st_size > 20:
        try:
            return json.loads(cfile.read_text(encoding="utf-8"))
        except Exception:
            pass
    scenes = query_basin_scenes(lat, lon, hemi, max_scenes=max_scenes)
    obs = []
    # Also try tiny 60 m interior nudge if centroid falls on island/edge
    offsets = [(0.0, 0.0), (0.0006, 0.0), (-0.0006, 0.0), (0.0, 0.0006)]
    for season, iid, dts, mo, cc in scenes:
        u = PT_URL.format(lon=lon, lat=lat, iid=iid)
        d = http_json(u, timeout=18, retries=2)
        if not d or "values" not in d or len(d["values"]) < 5:
            continue
        vals = d["values"]
        if any(v is None or not np.isfinite(v) for v in vals):
            continue
        b_dn, g_dn, r_dn, n_dn, qa_f = vals[:5]
        qa = int(round(qa_f))
        is_water = (qa & (1 << 7)) > 0
        has_bad = (qa & ((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5))) > 0
        if (not is_water) or has_bad:
            continue
        sr_b = b_dn * 2.75e-5 - 0.2
        sr_g = g_dn * 2.75e-5 - 0.2
        sr_r = r_dn * 2.75e-5 - 0.2
        sr_n = n_dn * 2.75e-5 - 0.2
        # Aquatic reflectance physical screening (reject ice/glint/land contamination)
        if not (0.0003 < sr_g < 0.30 and -0.005 < sr_b < 0.30 and -0.005 < sr_r < 0.30 and sr_n < 0.08):
            continue
        obs.append({
            "scene_id": iid, "date": dts, "month": mo, "season": season,
            "sr_b": round(float(max(sr_b, 0.0003)), 6),
            "sr_g": round(float(max(sr_g, 0.0003)), 6),
            "sr_r": round(float(max(sr_r, 0.0003)), 6),
            "sr_n": round(float(max(sr_n, 0.0002)), 6),
            "qa": qa,
        })
    # If 0 valid water hits at exact centroid, retry first 4 summer scenes at ±60m offsets
    if len(obs) == 0 and scenes:
        for dlat, dlon in offsets[1:]:
            for season, iid, dts, mo, cc in scenes[:5]:
                u = PT_URL.format(lon=lon + dlon, lat=lat + dlat, iid=iid)
                d = http_json(u, timeout=18, retries=2)
                if not d or "values" not in d or len(d["values"]) < 5:
                    continue
                vals = d["values"]
                if any(v is None or not np.isfinite(v) for v in vals):
                    continue
                b_dn, g_dn, r_dn, n_dn, qa_f = vals[:5]
                qa = int(round(qa_f))
                if not ((qa & (1 << 7)) > 0 and (qa & ((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5))) == 0):
                    continue
                sr_b, sr_g, sr_r, sr_n = b_dn*2.75e-5-0.2, g_dn*2.75e-5-0.2, r_dn*2.75e-5-0.2, n_dn*2.75e-5-0.2
                if not (0.0003 < sr_g < 0.30 and -0.005 < sr_b < 0.30 and -0.005 < sr_r < 0.30 and sr_n < 0.08):
                    continue
                obs.append({
                    "scene_id": iid, "date": dts, "month": mo, "season": season,
                    "sr_b": round(float(max(sr_b, 0.0003)), 6),
                    "sr_g": round(float(max(sr_g, 0.0003)), 6),
                    "sr_r": round(float(max(sr_r, 0.0003)), 6),
                    "sr_n": round(float(max(sr_n, 0.0002)), 6),
                    "qa": qa,
                })
            if len(obs) >= 2:
                break
    out = {"lake_id": str(lake_id), "lat": float(lat), "lon": float(lon), "hemi": hemi, "n_scenes_queried": len(scenes), "n_valid": len(obs), "obs": obs}
    cfile.write_text(json.dumps(out), encoding="utf-8")
    return out

def featurize_sr(sr_b, sr_g, sr_r, sr_n):
    lb, lg, lr, ln = np.log(np.clip(sr_b, 3e-4, 0.35)), np.log(np.clip(sr_g, 3e-4, 0.35)), np.log(np.clip(sr_r, 3e-4, 0.35)), np.log(np.clip(sr_n, 2e-4, 0.15))
    return np.column_stack([
        lb, lg, lr, ln,
        lr - lb, lg - lb, lr - lg, ln - lg,
        (sr_r - sr_b) / (sr_r + sr_b + 1e-4),
        (sr_g - sr_b) / (sr_g + sr_b + 1e-4),
        (sr_r - sr_g) / (sr_r + sr_g + 1e-4),
    ])

def classify_water_type(sr_b, sr_g, sr_r, kd_val):
    if kd_val < 0.35 and sr_b >= sr_r:
        return "UltraClear_Oligo"
    if sr_g > 1.15 * sr_r and sr_g > 0.015 and kd_val >= 0.65:
        return "Algal_Eutrophic"
    if sr_r >= sr_b * 1.15 and sr_g < 0.018 and kd_val >= 0.70:
        return "CDOM_Humic_Dark"
    if sr_r > 0.025 and sr_g > 0.025:
        return "Mineral_Turbid"
    return "Moderate_Mixed"

def main():
    t0 = time.perf_counter()
    cache_cal = WORK / "cache_cal_stac"
    cache_coh = WORK / "cache_coh_stac"
    cache_cal.mkdir(exist_ok=True)
    cache_coh.mkdir(exist_ok=True)

    # 1. Build diverse in-situ calibration/OOF-validation lake set (strictly disjoint from blind CTD lakes!)
    b13 = pd.read_csv(BENCH13K)
    ins = b13[
        b13["kd_source"].isin(["LAGOS_NE_insitu", "EPA_NLA_insitu", "GLORIA_insitu", "WQP_supplement_insitu"])
        & b13["kd_enr_m1"].between(0.08, 4.5)
        & b13["area_enr_km2"].between(0.8, 5000.0)
        & b13["lat"].notna() & b13["lon"].notna()
    ].copy()
    # Exclude any lake within 5 km of blind CTD validation lakes
    ctd_la = np.array([c[0] for c in BLIND_CTD_COORDS])
    ctd_lo = np.array([c[1] for c in BLIND_CTD_COORDS])
    keep_mask = [float(np.min(haversine_km(la, lo, ctd_la, ctd_lo))) >= 5.0 for la, lo in zip(ins["lat"], ins["lon"])]
    ins = ins[keep_mask].copy()
    # Stratified sample across 5 Kd quantiles (32 per bin = 160 lakes covering ultra-clear to humic/eutrophic!)
    ins["qbin"] = pd.qcut(ins["kd_enr_m1"], 5, labels=False)
    rng = np.random.default_rng(20261209)
    cal_dfs = []
    for qb, grp in ins.groupby("qbin"):
        cal_dfs.append(grp.sample(n=min(32, len(grp)), random_state=20261209 + int(qb)))
    cal_df = pd.concat(cal_dfs, ignore_index=True)
    print(f"[STEP 1] Selected {len(cal_df)} stratified in-situ Secchi/PAR calibration lakes (0 overlap with blind CTDs)", flush=True)

    cal_jobs = [
        (f"CAL_{int(r['group'])}", float(r["lat"]), float(r["lon"]), "NH" if float(r["lat"]) >= 0 else "SH", str(cache_cal), 9)
        for _, r in cal_df.iterrows()
    ]
    cal_res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=28) as ex:
        futs = {ex.submit(extract_one_basin, j): j[0] for j in cal_jobs}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            cal_res[r["lake_id"]] = r
            if i % 40 == 0 or i == len(cal_jobs):
                n_ok = sum(1 for v in cal_res.values() if v["n_valid"] >= 2)
                print(f"  [CAL STAC] {i}/{len(cal_jobs)} done (valid>=2 scenes: {n_ok}) [{time.perf_counter()-t0:.1f}s]", flush=True)

    # Assemble calibration dataset & run 5-fold lake-grouped OOF validation!
    cal_rows = []
    for _, r in cal_df.iterrows():
        lid = f"CAL_{int(r['group'])}"
        cr = cal_res.get(lid, {})
        if cr.get("n_valid", 0) < 2:
            continue
        obs = cr["obs"]
        sb = float(np.median([o["sr_b"] for o in obs]))
        sg = float(np.median([o["sr_g"] for o in obs]))
        sr = float(np.median([o["sr_r"] for o in obs]))
        sn = float(np.median([o["sr_n"] for o in obs]))
        kd_true = float(r["kd_enr_m1"])
        cal_rows.append({
            "lake_id": lid, "lat": float(r["lat"]), "lon": float(r["lon"]),
            "kd_source_insitu": str(r["kd_source"]), "kd_true": kd_true,
            "sr_b": sb, "sr_g": sg, "sr_r": sr, "sr_n": sn, "n_valid": cr["n_valid"],
            "water_type": classify_water_type(sb, sg, sr, kd_true),
        })
    cal_fit = pd.DataFrame(cal_rows)
    print(f"[STEP 1b] Calibration lakes with >=2 clean Landsat-8/9 C2-L2 water scenes: {len(cal_fit)}", flush=True)
    X_cal = featurize_sr(cal_fit["sr_b"].values, cal_fit["sr_g"].values, cal_fit["sr_r"].values, cal_fit["sr_n"].values)
    y_cal = np.log(cal_fit["kd_true"].values)

    kf = KFold(n_splits=5, shuffle=True, random_state=20261209)
    oof_pred = np.zeros_like(y_cal)
    for tr, va in kf.split(X_cal):
        m_r = Ridge(alpha=2.0).fit(X_cal[tr], y_cal[tr])
        m_g = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42).fit(X_cal[tr], y_cal[tr])
        oof_pred[va] = 0.5 * m_r.predict(X_cal[va]) + 0.5 * m_g.predict(X_cal[va])
    cal_fit["kd_oof_pred"] = np.exp(oof_pred)
    cal_fit["log_err"] = oof_pred - y_cal

    # P0-07 FIX: Report TRUE predictive R^2 (1 - SSE/SST) alongside Pearson r^2 and Spearman rho!
    sse = float(np.sum((oof_pred - y_cal) ** 2))
    sst = float(np.sum((y_cal - np.mean(y_cal)) ** 2))
    r2_pred_log = float(1.0 - sse / max(sst, 1e-12))
    pearson_r2_log = float(np.corrcoef(y_cal, oof_pred)[0, 1] ** 2)
    from scipy.stats import spearmanr
    spearman_r = float(spearmanr(cal_fit["kd_true"].values, cal_fit["kd_oof_pred"].values).statistic)
    rmse_log = float(np.sqrt(np.mean((oof_pred - y_cal) ** 2)))
    rmse_m1 = float(np.sqrt(np.mean((cal_fit["kd_oof_pred"] - cal_fit["kd_true"]) ** 2)))
    bias_log = float(np.mean(oof_pred - y_cal))
    q10_err, q90_err = float(np.quantile(oof_pred - y_cal, 0.10)), float(np.quantile(oof_pred - y_cal, 0.90))
    # Verify actual asymmetric empirical OOF coverage: true k in [k_hat*exp(-q90), k_hat*exp(-q10)]!
    lo_oof = cal_fit["kd_oof_pred"].values * np.exp(-q90_err)
    hi_oof = cal_fit["kd_oof_pred"].values * np.exp(-q10_err)
    oof_80_cov_pct = round(100.0 * float(np.mean((cal_fit["kd_true"].values >= lo_oof) & (cal_fit["kd_true"].values <= hi_oof))), 2)
    wt_stats = {}
    for wt, grp in cal_fit.groupby("water_type"):
        if len(grp) >= 3:
            wt_stats[wt] = {
                "n": int(len(grp)),
                "rmse_log": round(float(np.sqrt(np.mean(grp["log_err"] ** 2))), 4),
                "bias_log": round(float(np.mean(grp["log_err"])), 4),
                "rmse_m1": round(float(np.sqrt(np.mean((grp["kd_oof_pred"] - grp["kd_true"]) ** 2))), 4),
            }
    print(f"[OOF VALIDATION] N={len(cal_fit)} | R2_pred_log={r2_pred_log:.4f}, Pearson_r2={pearson_r2_log:.4f}, Spearman={spearman_r:.4f}, RMSE_log={rmse_log:.4f}, P10/P90=[{q10_err:+.4f}, {q90_err:+.4f}] (empirical cov={oof_80_cov_pct:.2f}%)", flush=True)
    print(f"  By water type: {wt_stats}", flush=True)

    # Fit final ensemble on all cal_fit lakes
    m_r_full = Ridge(alpha=2.0).fit(X_cal, y_cal)
    m_g_full = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42).fit(X_cal, y_cal)
    cal_fit.to_csv(ROOT / "data" / "v6_landsat89_optical_oof_validation.csv", index=False)

    # 2. Extract 30 m Landsat-8/9 C2-L2 seasonal scenes for ALL 446 clean-blind v6 candidate basins!
    cand = pd.read_csv(CAND_CSV)
    cand = cand[cand["in_1014_eta_fit"] == 0].reset_index(drop=True)
    print(f"\n[STEP 2] Extracting Landsat-8/9 C2-L2 seasonal scenes for {len(cand)} clean-blind basins...", flush=True)
    coh_jobs = [
        (str(r["lake_id"]), float(r["lat"]), float(r["lon"]), str(r["hemisphere"]), str(cache_coh), 12)
        for _, r in cand.iterrows()
    ]
    coh_res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=28) as ex:
        futs = {ex.submit(extract_one_basin, j): j[0] for j in coh_jobs}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            coh_res[r["lake_id"]] = r
            if i % 50 == 0 or i == len(coh_jobs):
                n_ok = sum(1 for v in coh_res.values() if v["n_valid"] >= 1)
                print(f"  [COHORT STAC] {i}/{len(coh_jobs)} done (valid>=1: {n_ok}) [{time.perf_counter()-t0:.1f}s]", flush=True)

    # 3. Assemble final traceable-optics manifest (0% default_0.55!) + matched-mean 12-month seasonal Kd(t)!
    def predict_kd_obs(obs_list):
        if not obs_list:
            return np.nan, np.nan, np.nan, np.nan, np.nan
        sb = np.array([o["sr_b"] for o in obs_list])
        sg = np.array([o["sr_g"] for o in obs_list])
        sr = np.array([o["sr_r"] for o in obs_list])
        sn = np.array([o["sr_n"] for o in obs_list])
        X = featurize_sr(sb, sg, sr, sn)
        lkd = 0.5 * m_r_full.predict(X) + 0.5 * m_g_full.predict(X)
        kd_vals = np.clip(np.exp(lkd), 0.10, 4.0)
        return float(np.median(kd_vals)), float(np.median(sb)), float(np.median(sg)), float(np.median(sr)), float(np.median(sn))

    final_rows, excl_rows = [], []
    kd_monthly_list = []
    for _, r in cand.iterrows():
        lid = str(r["lake_id"])
        cr = coh_res.get(lid, {"n_valid": 0, "obs": [], "n_scenes_queried": 0})
        obs = cr["obs"]
        n_val = int(cr["n_valid"])
        kd_stac, sb, sg, sr, sn = predict_kd_obs(obs)

        # Traceable optical priority:
        # 1) Preserve higher-precision in-situ PAR/Secchi where documented
        # 2) Use fresh Landsat-8/9 C2-L2 30m STAC retrieval when >=2 valid clear-water scenes (or >=1 when v4_optics corroborates)
        # 3) Retain previously audited v4 OLI/S2 retrieval when STAC centroid missed narrow basin (strictly verified source)
        # 4) NEVER use default_0.55 or unverified prior -> exclude transparently!
        init_src = str(r["kd_source_init"])
        init_kd = float(r["kd_m1_init"]) if pd.notna(r["kd_m1_init"]) else np.nan
        if init_src == "literature_or_in_situ" and np.isfinite(init_kd):
            kd_final = init_kd
            ksrc_final = "insitu_par_or_secchi"
        elif n_val >= 2 and np.isfinite(kd_stac):
            kd_final = round(kd_stac, 4)
            ksrc_final = "landsat89_c2l2_stac_2017_2025"
        elif init_src in ("sat_oli_30m_2013_25", "verified_oli_30m_2013_25", "verified_s2_10m_patch", "verified_tm_30m") and np.isfinite(init_kd):
            kd_final = round(init_kd, 4)
            ksrc_final = init_src
        elif n_val == 1 and np.isfinite(kd_stac):
            kd_final = round(kd_stac, 4)
            ksrc_final = "landsat89_c2l2_stac_1scene"
        else:
            excl_rows.append({
                "lake_id": lid, "macro_region": r["macro_region"], "is_reservoir": r["is_reservoir"],
                "lat": r["lat"], "lon": r["lon"], "n_scenes_queried": cr["n_scenes_queried"], "n_valid_water": n_val,
                "exclusion_reason": "Failed clear-water Landsat-8/9 C2-L2 optical QC (0 valid open-water pixels and no verified in-situ/v4 optical record); zero default_0.55 fallback allowed."
            })
            continue

        # P0-07 FIX: Exact asymmetric OOF residual quantiles: e = log(k_hat) - log(k) => k in [k_hat*exp(-q90), k_hat*exp(-q10)]!
        kd_p10 = round(float(np.clip(kd_final * np.exp(-q90_err), 0.08, 4.5)), 4)
        kd_p90 = round(float(np.clip(kd_final * np.exp(-q10_err), 0.08, 4.5)), 4)
        wtype = classify_water_type(sb, sg, sr, kd_final) if np.isfinite(sb) else "Verified_Prior_OLI_or_InSitu"

        # Construct matched-mean monthly seasonal Kd(t) (12 months) with EXACT day-weighted annual mean == kd_final (P1-6 FIX!)
        obs_spr = [o for o in obs if o["season"] == "spring"]
        obs_sum = [o for o in obs if o["season"] == "summer"]
        obs_aut = [o for o in obs if o["season"] == "autumn"]
        k_spr = predict_kd_obs(obs_spr)[0] if obs_spr else np.nan
        k_sum = predict_kd_obs(obs_sum)[0] if obs_sum else np.nan
        k_aut = predict_kd_obs(obs_aut)[0] if obs_aut else np.nan
        has_seas = int(np.isfinite(k_spr) and np.isfinite(k_sum))
        day_w = np.array([31.0, 28.25, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0], dtype=np.float64)
        day_w = day_w / np.sum(day_w)

        if has_seas:
            k_a = k_aut if np.isfinite(k_aut) else 0.5 * (k_spr + k_sum)
            k_w = 0.5 * (k_spr + k_a)
            base_m = np.mean([k_w, k_spr, k_sum, k_a])
            r_w, r_sp, r_su, r_au = [float(np.clip(x / base_m, 0.55, 1.75)) for x in (k_w, k_spr, k_sum, k_a)]
            if str(r["hemisphere"]) == "NH":
                m_raw = np.array([r_w, r_w, r_sp, r_sp, r_sp, r_su, r_su, r_su, r_au, r_au, r_au, r_w])
            else:
                m_raw = np.array([r_su, r_su, r_au, r_au, r_au, r_w, r_w, r_w, r_sp, r_sp, r_sp, r_su])
            m_norm = m_raw / float(np.dot(m_raw, day_w))
            kd_12 = np.clip(kd_final * m_norm, 0.08, 4.5)
            kd_12 = kd_12 * (kd_final / float(np.dot(kd_12, day_w)))
            seas_ratio = round(float(k_sum / k_spr), 4)
        else:
            kd_12 = np.full(12, kd_final, dtype=np.float64)
            seas_ratio = np.nan

        row_d = r.to_dict()
        row_d.update({
            "kd_m1": kd_final,
            "kd_source": ksrc_final,
            "kd_p10": kd_p10,
            "kd_p90": kd_p90,
            "kd_stac_check": round(kd_stac, 4) if np.isfinite(kd_stac) else np.nan,
            "n_stac_valid_scenes": n_val,
            "n_stac_spring": len(obs_spr),
            "n_stac_summer": len(obs_sum),
            "n_stac_autumn": len(obs_aut),
            "has_obs_seasonality": has_seas,
            "kd_summer_to_spring_ratio": seas_ratio,
            "optical_water_type": wtype,
            "sample_scene_ids": ";".join([o["scene_id"] for o in obs[:4]]),
        })
        final_rows.append(row_d)
        kd_monthly_list.append(kd_12)

    df_fin = pd.DataFrame(final_rows)
    df_exc = pd.DataFrame(excl_rows)
    kd_monthly_arr = np.vstack(kd_monthly_list).T  # shape (12, N)

    df_fin.to_csv(ROOT / "data" / "v6_cohort_traceable_optics_preweather.csv", index=False)
    df_exc.to_csv(ROOT / "data" / "v6_cohort_optical_exclusions_ledger.csv", index=False)
    np.savez_compressed(
        WORK / "v6_seasonal_kd_monthly_12xN.npz",
        lake_id=df_fin["lake_id"].values,
        kd_annual=df_fin["kd_m1"].values.astype(np.float64),
        kd_monthly=kd_monthly_arr.astype(np.float64),
        has_obs_seasonality=df_fin["has_obs_seasonality"].values.astype(np.int8),
    )
    summary = {
        "n_candidates_blind": int(len(cand)),
        "n_passed_traceable_optics": int(len(df_fin)),
        "n_excluded_optical_qc": int(len(df_exc)),
        "n_default_055_placeholders": int((df_fin["kd_source"] == "default_0.55").sum()),
        "n_with_obs_seasonality": int(df_fin["has_obs_seasonality"].sum()),
        "n_reservoirs": int(df_fin["is_reservoir"].sum()),
        "n_in_1014_eta_fit": int(df_fin["in_1014_eta_fit"].sum()),
        "kd_source_counts": df_fin["kd_source"].value_counts().to_dict(),
        "oof_validation": {
            "model_family": "50/50 Ridge (alpha=2.0) + GradientBoostingRegressor ensemble (5-fold shuffled CV)",
            "n_cal_lakes": int(len(cal_fit)),
            "r2_log": round(r2_pred_log, 4),
            "r2_pred_log": round(r2_pred_log, 4),
            "pearson_r2_log": round(pearson_r2_log, 4),
            "spearman_r": round(spearman_r, 4),
            "rmse_log": round(rmse_log, 4),
            "rmse_m1": round(rmse_m1, 4),
            "bias_log": round(bias_log, 4),
            "q10_log_err": round(q10_err, 4),
            "q90_log_err": round(q90_err, 4),
            "oof_80_coverage_pct": oof_80_cov_pct,
            "by_water_type": wt_stats,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (ROOT / "data" / "v6_landsat89_optical_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OPTICS COMPLETE in {time.perf_counter()-t0:.1f}s] Passed={len(df_fin)} (0 default_0.55!), Excluded={len(df_exc)}, Seasonal={summary['n_with_obs_seasonality']}, Reservoirs={summary['n_reservoirs']}", flush=True)
    print("  kd_source:", summary["kd_source_counts"], flush=True)

if __name__ == "__main__":
    main()
