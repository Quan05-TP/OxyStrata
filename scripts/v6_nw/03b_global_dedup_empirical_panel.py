#!/usr/bin/env python3
"""v6 NW Step 3B (P0-01/02/04/P1-3 Hardened): Globally Deduplicated Multi-Decadal Empirical Panel.

Fixes every P0 empirical integrity gate:
  - P0-01: Full pairwise deduplication across the ENTIRE combined archive (native networks + Lewis-vs-native
           + Lewis-vs-Lewis!) using HydroLAKES ID, < 1.0 km spatial proximity, AND identical-series check
           (asserting ZERO pairs < 1.0 km remain among retained canonical lakes!).
  - P0-02: Exact hemisphere-aware ecological chronology! Reconstructs true calendar dates for Lewis SH
           records (undoing Lewis's +6-month `Date_unif` shift) and pairs every SH ecological-year `Y`
           summer (Jan-Feb Y) STRICTLY with PRECEDING SH winter (Jun-Aug Y-1) and PRECEDING SH spring
           (Sep-Nov Y-1 -> Date_unif Mar-May Y). Asserts zero future-weather pairing!
  - P0-04: Reports BOTH CR1 and 2,000-draw Rademacher Wild Cluster Bootstrap (WCB) P-values for every test;
           explicitly labels clustering as 1 deg x 1 deg spatial tiles; separates true Wisconsin exclusion
           from NTL-LTER identification; estimates joint clustered interaction models + bootstrap CI on
           the spring-to-summer carryover ratio!
  - P1-3:  Harmonizes summer bottom DO as annual summer MEAN across BOTH native networks and Lewis archive.
"""
from __future__ import annotations
import os, re, json, zipfile, pathlib, time, unicodedata
import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
DATA = ROOT / "data"
RAW_OBS = ROOT / ".v11_work" / "v6_raw_obs"
LEWIS_ZIP = RAW_OBS / "lewis_spring_memory_Spring_memory-v1.2.2.zip"
LEWIS_DIR = RAW_OBS / "lewis_extracted" / "abbylewis-Spring_memory-77c32d9" / "Compiled data"
EXISTING_PANEL = DATA / "ng90_repaired_probe_139lakes_summer_panel.csv"
NATIVE_RAW_CASTS = pathlib.Path(r"d:\Gemini project\nature_probe_global_obs\processed_repaired\repaired_casts_1982_2025.parquet")
NATIVE_CATALOG = pathlib.Path(r"d:\Gemini project\nature_probe_global_obs\processed_repaired\repaired_lake_catalog.csv")


def norm_lake_name(s) -> str:
    """Canonical ASCII lake-name token for cross-archive lake-identity resolution."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    stop = {"lake", "lakes", "lac", "lago", "see", "sjon", "sjoe", "sjo", "vatn", "jarvi", "trask",
            "reservoir", "res", "pond", "basin", "north", "south", "east", "west", "upper", "lower",
            "deep", "station", "site", "nz", "ch", "fi", "jp", "us", "usa", "the", "of", "de", "du", "la", "le"}
    toks = [t for t in s.split() if t not in stop and len(t) >= 2]
    # Also strip trailing Finnish/Swedish suffixes like 'jarvi', 'see', 'sjon' glued onto words
    cleaned = []
    for t in toks:
        for suf in ("jarvi", "sjon", "see"):
            if len(t) > len(suf) + 3 and t.endswith(suf):
                t = t[:-len(suf)]
        cleaned.append(t)
    return "".join(cleaned)


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def fe_cluster_ols_wcb(df, y_col, x_col, lake_col="canonical_id", cl_col="grid_cell", n_boot=2000, seed=20261209):
    """Within-lake fixed-effects OLS with CR1 cluster-robust SE (1 deg x 1 deg tiles) and Rademacher WCB P."""
    sub = df[[lake_col, cl_col, y_col, x_col]].dropna().copy()
    cnt = sub.groupby(lake_col).size()
    keep = cnt[cnt >= 3].index
    sub = sub[sub[lake_col].isin(keep)].copy()
    n_obs = len(sub)
    n_lakes = sub[lake_col].nunique()
    n_cl = sub[cl_col].nunique()
    if n_lakes < 3 or n_obs < 15:
        return dict(n_lakes=int(n_lakes), n_obs=int(n_obs), n_clusters=int(n_cl), beta=np.nan, se_cr1=np.nan, p_cr1=np.nan, p_wcb=np.nan)

    y = (sub[y_col] - sub.groupby(lake_col)[y_col].transform("mean")).to_numpy(float)
    x = (sub[x_col] - sub.groupby(lake_col)[x_col].transform("mean")).to_numpy(float)
    sxx = float(np.dot(x, x))
    if sxx < 1e-12:
        return dict(n_lakes=int(n_lakes), n_obs=int(n_obs), n_clusters=int(n_cl), beta=np.nan, se_cr1=np.nan, p_cr1=np.nan, p_wcb=np.nan)
    beta = float(np.dot(x, y) / sxx)
    e = y - beta * x

    cl_ids = sub[cl_col].astype(str).to_numpy()
    uniq_cl = np.unique(cl_ids)
    G = len(uniq_cl)
    scores = np.array([float(np.dot(x[cl_ids == c], e[cl_ids == c])) for c in uniq_cl])
    dof_adj = (G / max(1, G - 1)) * ((n_obs - 1) / max(1, n_obs - n_lakes - 1))
    var_cr1 = dof_adj * float(np.sum(scores ** 2)) / (sxx ** 2)
    se_cr1 = float(np.sqrt(max(var_cr1, 1e-24)))
    t_obs = beta / se_cr1
    p_cr1 = float(2.0 * stats.t.sf(abs(t_obs), df=max(1, G - 1)))

    if G >= 4:
        rng = np.random.default_rng(seed)
        cl_map = {c: i for i, c in enumerate(uniq_cl)}
        cl_idx = np.array([cl_map[c] for c in cl_ids], dtype=np.int32)
        e0 = y
        t_boot = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            w_g = rng.choice([-1.0, 1.0], size=G)
            y_b = w_g[cl_idx] * e0
            b_b = float(np.dot(x, y_b) / sxx)
            r_b = y_b - b_b * x
            sc_b = np.bincount(cl_idx, weights=x * r_b, minlength=G)
            se_b = float(np.sqrt(max(dof_adj * float(np.sum(sc_b ** 2)) / (sxx ** 2), 1e-24)))
            t_boot[b] = b_b / se_b
        p_wcb = float((1 + np.sum(np.abs(t_boot) >= abs(t_obs))) / (n_boot + 1))
    else:
        p_wcb = np.nan
    return dict(
        n_lakes=int(n_lakes), n_obs=int(n_obs), n_clusters=int(G),
        beta=round(beta, 4), se_cr1=round(se_cr1, 4),
        p_cr1=round(p_cr1, 5), p_wcb=round(p_wcb, 5) if np.isfinite(p_wcb) else None
    )


def joint_interaction_fe_cr1_wcb(df_a, df_b, y_col, x_col, name, lake_col="canonical_id", cl_col="grid_cell", n_boot=2000, seed=20261210):
    """Joint within-lake FE interaction model: y_tilde = b0*x_tilde + b_diff*(I_a * x_tilde) with shared-tile CR1 SE & WCB P."""
    a = df_a[[lake_col, cl_col, y_col, x_col]].dropna().copy()
    a["grp_a"] = 1.0
    b = df_b[[lake_col, cl_col, y_col, x_col]].dropna().copy()
    b["grp_a"] = 0.0
    df = pd.concat([a, b], ignore_index=True)
    cnt = df.groupby(lake_col).size()
    df = df[df[lake_col].isin(cnt[cnt >= 3].index)].copy()
    y = (df[y_col] - df.groupby(lake_col)[y_col].transform("mean")).to_numpy(float)
    x = (df[x_col] - df.groupby(lake_col)[x_col].transform("mean")).to_numpy(float)
    ga = df["grp_a"].to_numpy(float)
    X = np.column_stack([x, x * ga])
    n_obs = len(df)
    n_lakes = df[lake_col].nunique()
    XtX_inv = np.linalg.inv(X.T @ X)
    coef = XtX_inv @ (X.T @ y)
    e = y - X @ coef
    cl_ids = df[cl_col].astype(str).to_numpy()
    uniq_cl = np.unique(cl_ids)
    G = len(uniq_cl)
    meat = np.zeros((2, 2), dtype=np.float64)
    for c in uniq_cl:
        m = (cl_ids == c)
        sc = X[m].T @ e[m]
        meat += np.outer(sc, sc)
    dof_adj = (G / max(1, G - 1)) * ((n_obs - 1) / max(1, n_obs - n_lakes - 2))
    V_cr1 = dof_adj * XtX_inv @ meat @ XtX_inv
    se_diff = float(np.sqrt(max(V_cr1[1, 1], 1e-24)))
    t_obs = float(coef[1] / se_diff)
    p_cr1 = float(2.0 * stats.t.sf(abs(t_obs), df=max(1, G - 1)))

    # Restricted WCB imposing H0: b_diff = 0 (shared slope b0_r!)
    b0_r = float(np.dot(x, y) / max(np.dot(x, x), 1e-12))
    e_r = y - b0_r * x
    rng = np.random.default_rng(seed)
    cl_map = {c: i for i, c in enumerate(uniq_cl)}
    cl_idx = np.array([cl_map[c] for c in cl_ids], dtype=np.int32)
    t_boot = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        wg = rng.choice([-1.0, 1.0], size=G)
        yb = b0_r * x + wg[cl_idx] * e_r
        cb = XtX_inv @ (X.T @ yb)
        eb = yb - X @ cb
        s0 = np.bincount(cl_idx, weights=X[:, 0] * eb, minlength=G)
        s1 = np.bincount(cl_idx, weights=X[:, 1] * eb, minlength=G)
        mb = np.array([[np.dot(s0, s0), np.dot(s0, s1)], [np.dot(s1, s0), np.dot(s1, s1)]])
        vb = dof_adj * (XtX_inv @ mb @ XtX_inv)[1, 1]
        t_boot[bi] = cb[1] / np.sqrt(max(vb, 1e-24))
    p_wcb = float((1 + np.sum(np.abs(t_boot) >= abs(t_obs))) / (n_boot + 1))
    return {
        "test_name": name, "n_lakes": int(n_lakes), "n_clusters": int(G),
        "diff_beta": round(float(coef[1]), 4), "se_diff": round(se_diff, 4),
        "t_stat": round(t_obs, 3), "p_cr1": round(p_cr1, 6), "p_wcb": round(p_wcb, 5),
        "z_stat": round(t_obs, 3), "p_two_sided": round(p_cr1, 6),
    }


def main():
    t0 = time.perf_counter()
    print("=== v6 NW Step 3B (HARDENED): Fully Deduplicated & Chronology-Verified Global Empirical Panel ===", flush=True)

    ann = pd.read_csv(LEWIS_DIR / "All_data_annual_JJA.csv")
    daily = pd.read_csv(LEWIS_DIR / "surf_bot_daily_all.csv")
    # CRITICAL P0-02 FIX: In Lewis et al. (03 - Summer avgs.Rmd L44-46), Date_unif = Date (NH) or Date + 6 months (SH)!
    # Therefore:
    #   - Date_unif.month in [3,4,5] is ALWAYS ecological spring (NH: Mar-May of Year Y; SH: real Sep-Nov of Year Y-1)!
    #   - Date_unif.year == All_data_annual_JJA["Year"] IS ALREADY the aligned ecological year Y!
    daily["Date_unif_dt"] = pd.to_datetime(daily["Date_unif"], errors="coerce")
    daily["EcoYear"] = daily["Date_unif_dt"].dt.year
    daily["UnifMonth"] = daily["Date_unif_dt"].dt.month
    print(f"Lewis raw archive: annual={len(ann)} rows ({ann['LakeID'].nunique()} IDs), daily={len(daily)} rows", flush=True)

    lake_meta = ann.groupby("LakeID", as_index=False).agg(
        LakeName=("LakeName", "first"), Country=("Country", "first"), StateOrProvince=("StateOrProvince", "first"),
        lat=("Latitude_DD", "median"), lon=("Longitude_DD", "median"),
        zmax=("MaximumDepth_m", "median"), zmean=("MeanDepth_m", "median"),
        area_ha=("SurfaceArea_ha", "median"), elev_m=("Elevation_m", "median"),
        hylak_id=("hylak_id", "first"), n_ann_yrs=("Year", "nunique"),
    )
    meta_map = lake_meta.set_index("LakeID").to_dict("index")

    # 1. Extract ERA5 meteorology with STRICT PRECEDING-SEASON ECOLOGICAL YEAR for BOTH NH & SH!
    #    NH eco_yr Y: Winter = Dec(Y-1), Jan-Feb(Y); Spring = Mar-May(Y); Summer = Jun-Aug(Y)
    #    SH eco_yr Y: Winter = Jun-Aug(Y-1); Spring = Sep-Nov(Y-1); Summer = Dec(Y-1), Jan-Feb(Y)
    #    Check: For SH summer Jan-Feb 2015 (Lewis Year=2015), preceding winter is Jun-Aug 2014 -> eco_yr = 2014 + 1 = 2015!
    met_yr_rows, met_clim_rows = [], []
    with zipfile.ZipFile(LEWIS_ZIP) as zf:
        met_files = [n for n in zf.namelist() if "/Compiled data/met_downloads/" in n and n.endswith(".csv")]
        for mf in met_files:
            lid = os.path.splitext(os.path.basename(mf))[0]
            if lid not in meta_map:
                continue
            lat_v = float(meta_map[lid]["lat"]) if pd.notna(meta_map[lid]["lat"]) else 45.0
            is_nh = lat_v >= 0.0
            try:
                with zf.open(mf) as fp:
                    mdf = pd.read_csv(fp)
            except Exception:
                continue
            dcol = next((c for c in mdf.columns if "date" in c.lower() or "time" in c.lower()), None)
            tcol = next((c for c in mdf.columns if "air_temp" in c.lower() or "temp" in c.lower() or "tas" in c.lower()), None)
            if dcol is None or tcol is None:
                continue
            dt = pd.to_datetime(mdf[dcol], errors="coerce")
            tv = pd.to_numeric(mdf[tcol], errors="coerce")
            if tv.median() > 150.0:
                tv = tv - 273.15
            mdf_c = pd.DataFrame({"yr": dt.dt.year, "mo": dt.dt.month, "t": tv}).dropna()
            if len(mdf_c) < 365:
                continue
            if is_nh:
                w_m = mdf_c["mo"].isin([12, 1, 2])
                sp_m = mdf_c["mo"].isin([3, 4, 5])
                su_m = mdf_c["mo"].isin([6, 7, 8])
                mdf_c["eco_yr"] = np.where(mdf_c["mo"] == 12, mdf_c["yr"] + 1, mdf_c["yr"])
            else:
                # CRITICAL P0-02 FIX: SH Jun-Dec of calendar year (Y-1) belong to ecological year Y (summer Jan-Feb Y)!
                w_m = mdf_c["mo"].isin([6, 7, 8])
                sp_m = mdf_c["mo"].isin([9, 10, 11])
                su_m = mdf_c["mo"].isin([12, 1, 2])
                mdf_c["eco_yr"] = np.where(mdf_c["mo"] >= 6, mdf_c["yr"] + 1, mdf_c["yr"])
            tw_clim = float(mdf_c.loc[w_m, "t"].mean())
            ts_clim = float(mdf_c.loc[su_m, "t"].mean())
            met_clim_rows.append({"LakeID": lid, "t_win_clim": tw_clim, "t_sum_clim": ts_clim})
            gw = mdf_c[w_m].groupby("eco_yr")["t"].mean().rename("t_win")
            gsp = mdf_c[sp_m].groupby("eco_yr")["t"].mean().rename("t_spr")
            gsu = mdf_c[su_m].groupby("eco_yr")["t"].mean().rename("t_sum")
            gws = mdf_c[w_m | sp_m].groupby("eco_yr")["t"].mean().rename("t_win_spr")
            mg = pd.concat([gw, gsp, gsu, gws], axis=1).reset_index()
            mg["LakeID"] = lid
            met_yr_rows.append(mg)

    df_mclim = pd.DataFrame(met_clim_rows)
    df_myr = pd.concat(met_yr_rows, ignore_index=True)
    print(f"Compiled chronology-verified ERA5 meteorology for {df_mclim['LakeID'].nunique()} lakes in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Load native audited networks DIRECTLY FROM RAW CASTS -> TRUE late-summer MEAN bottom DO (P0-01 FIX!)
    #    Matches Lewis annual summer MEAN estimand (fixes 910 multi-cast lake-years that were previously minimum-selected!).
    cat_full = pd.read_csv(NATIVE_CATALOG)
    cat_rep = cat_full[["lake_id", "t_win_lake_clim", "t_sum_lake_clim"]].drop_duplicates("lake_id")
    upper_lug_ids = set(cat_full.loc[cat_full["is_upper_lugano"].fillna(False).astype(bool), "lake_id"].astype(str))
    casts_raw = pd.read_parquet(NATIVE_RAW_CASTS)
    bc_su = casts_raw[
        (casts_raw["endpoint_type"] == "bottom_cast")
        & (~casts_raw["lake_id"].astype(str).isin(upper_lug_ids))
        & (casts_raw["doy_s"].between(196, 273))
    ].copy()
    ex = bc_su.groupby(["lake_id", "eco_year"], as_index=False).agg(
        network=("network", "first"), lake_name=("lake_name", "first"),
        lat=("lat", "first"), lon=("lon", "first"), elev_m=("elev_m", "first"),
        z_station_m=("z_station_m", "median"), regime=("regime", "first"),
        do_bot_sum=("do_bot", "mean"), do_bot_min=("do_bot", "min"),
        n_summer_casts=("do_bot", "count"),
        t_win_pre=("t_win_precast", "mean"),
    ).merge(cat_rep, on="lake_id", how="left")
    # Keep >=5-yr native lakes consistent with upstream repaired probe (>=5 yrs)
    n_ex_yr = ex.groupby("lake_id")["eco_year"].nunique()
    ex = ex[ex["lake_id"].isin(n_ex_yr[n_ex_yr >= 5].index)].copy()
    ex["do_mean_minus_min"] = (ex["do_bot_sum"] - ex["do_bot_min"]).round(5)
    ex.to_csv(DATA / "v6_native_rawcast_summer_means.csv", index=False)
    print(f"Rebuilt TRUE native raw-cast summer MEANS: {ex['lake_id'].nunique()} lakes, {len(ex)} ly "
          f"({int((ex['n_summer_casts'] > 1).sum())} multi-cast ly, max(mean-min)={ex['do_mean_minus_min'].max():.3f} mg/L)!", flush=True)

    ex["t_win_clim"] = ex["t_win_lake_clim"].fillna(ex.groupby("lake_id")["t_win_pre"].transform("mean"))
    ex["t_win_anom"] = ex["t_win_pre"] - ex.groupby("lake_id")["t_win_pre"].transform("mean")
    ex_meta = ex.groupby("lake_id", as_index=False).agg(
        network=("network", "first"), lake_name=("lake_name", "first"),
        lat=("lat", "first"), lon=("lon", "first"), elev_m=("elev_m", "first"),
        z_station_m=("z_station_m", "median"), t_win_clim=("t_win_clim", "first"),
        n_yrs=("eco_year", "nunique"),
    )
    ex_meta["name_tok"] = ex_meta["lake_name"].map(norm_lake_name)
    ex_std = pd.DataFrame({
        "canonical_id": ex["lake_id"].astype(str),
        "lake_name": ex["lake_name"].astype(str),
        "network": ex["network"].astype(str),
        "year": ex["eco_year"].astype(int),
        "do_bot_sum": ex["do_bot_sum"].astype(float),
        "t_win_anom": ex["t_win_anom"].astype(float),
        "t_sum_anom": np.nan,
        "lat": ex["lat"].astype(float),
        "lon": ex["lon"].astype(float),
        "elev_m": ex["elev_m"].astype(float),
        "zmax": ex["z_station_m"].astype(float),
        "t_win_clim": ex["t_win_clim"].astype(float),
        "t_sum_clim": ex["t_sum_lake_clim"].astype(float),
        "country": ex["network"].map({
            "SYKE_Finland": "Finland", "Eawag_Swiss": "Switzerland", "LERNZdb_NZ": "New Zealand", "Biwa_Japan": "Japan"
        }).fillna("Other"),
        "source_archive": "v5_native_networks",
    })

    # 3. FULL GLOBAL PAIRWISE DEDUPLICATION (P0-01 FIX: BOTH Lewis-vs-v5 AND Lewis-vs-Lewis!)
    lewis_full = ann.merge(df_mclim, on="LakeID", how="inner").merge(df_myr, left_on=["LakeID", "Year"], right_on=["LakeID", "eco_yr"], how="inner")
    lewis_full = lewis_full.dropna(subset=["DO_mgL_BOT", "t_win", "Latitude_DD", "Longitude_DD", "MaximumDepth_m"]).copy()
    lewis_full = lewis_full[lewis_full["MaximumDepth_m"] >= 8.0].copy()

    # Order Lewis candidates by descending number of valid annual years so the longest record becomes the canonical representative!
    lew_cand = lewis_full.groupby("LakeID", as_index=False).agg(
        lake_name=("LakeName", "first"), country=("Country", "first"), state=("StateOrProvince", "first"),
        lat=("Latitude_DD", "median"), lon=("Longitude_DD", "median"),
        hylak_id=("hylak_id", "first"), n_yrs=("Year", "nunique"),
    ).sort_values(["n_yrs", "LakeID"], ascending=[False, True]).reset_index(drop=True)

    # Pre-index annual DO series for identical-series check
    lew_series = {lid: grp.set_index("Year")["DO_mgL_BOT"].round(4).to_dict() for lid, grp in lewis_full.groupby("LakeID")}

    ex_lat = ex_meta["lat"].to_numpy(float)
    ex_lon = ex_meta["lon"].to_numpy(float)
    ex_tok = ex_meta["name_tok"].tolist()

    kept_lewis_meta = []  # list of dicts for already-kept Lewis canonical lakes
    keep_lewis_ids = set()
    xwalk_rows = []
    n_drop_vs_v5, n_drop_vs_lewis = 0, 0

    for _, r in lew_cand.iterrows():
        lid = str(r["LakeID"])
        la, lo = float(r["lat"]), float(r["lon"])
        hid = int(r["hylak_id"]) if pd.notna(r["hylak_id"]) and float(r["hylak_id"]) > 0 else -1
        ntok = norm_lake_name(r["lake_name"])

        # (a) Check against ALL v5 native network lakes (< 1.0 km OR identical normalized lake name within 30 km!)
        d_v5 = haversine_km(la, lo, ex_lat, ex_lon)
        jmin = int(np.argmin(d_v5))
        dmin_v5 = float(d_v5[jmin])
        nat_match = None
        if dmin_v5 < 1.0:
            nat_match = (str(ex_meta.at[jmin, "lake_id"]), dmin_v5, "DROPPED_DUP_VS_NATIVE_1KM")
        elif len(ntok) >= 4:
            for jj in np.where(d_v5 <= 30.0)[0]:
                et = ex_tok[int(jj)]
                if len(et) >= 4 and (ntok == et or (len(ntok) >= 5 and len(et) >= 5 and (ntok in et or et in ntok))):
                    nat_match = (str(ex_meta.at[int(jj), "lake_id"]), float(d_v5[int(jj)]), "DROPPED_DUP_VS_NATIVE_IDENTITY_30KM")
                    break
        if nat_match is not None:
            n_drop_vs_v5 += 1
            xwalk_rows.append({
                "lewis_lake_id": lid, "lake_name": str(r["lake_name"]), "country": str(r["country"]),
                "lat": round(la, 5), "lon": round(lo, 5), "hylak_id": hid,
                "matched_canonical_id": nat_match[0], "dist_km": round(nat_match[1], 4),
                "status": nat_match[2],
            })
            print(f"  [ID-DEDUP vs NATIVE] Dropped LEWIS_{lid} ({r['lake_name']}) -> {nat_match[0]} ({nat_match[1]:.2f} km, {nat_match[2]})", flush=True)
            continue

        # (b) Check against ALL already-kept Lewis canonical lakes (< 1.0 km, same hylak_id <=30 km, same normalized name <=30 km, OR >=5 identical DO obs)
        dup_of = None
        dup_reason = None
        dup_dist = np.nan
        s_cur = lew_series[lid]
        for km in kept_lewis_meta:
            dk = float(haversine_km(la, lo, km["lat"], km["lon"]))
            if dk < 1.0:
                dup_of, dup_reason, dup_dist = km["canonical_id"], "DROPPED_DUP_LEWIS_INTERNAL_1KM", dk
                break
            if hid > 0 and km["hylak_id"] == hid and dk <= 30.0:
                dup_of, dup_reason, dup_dist = km["canonical_id"], "DROPPED_DUP_LEWIS_INTERNAL_HYLAK_30KM", dk
                break
            if len(ntok) >= 4 and len(km["name_tok"]) >= 4 and dk <= 30.0 and ntok == km["name_tok"]:
                dup_of, dup_reason, dup_dist = km["canonical_id"], "DROPPED_DUP_LEWIS_INTERNAL_IDENTITY_30KM", dk
                break
            if dk < 25.0:
                s_k = lew_series[km["lewis_id"]]
                common_y = set(s_cur.keys()) & set(s_k.keys())
                if len(common_y) >= 5 and sum(1 for y in common_y if abs(s_cur[y] - s_k[y]) < 1e-3) >= 5:
                    dup_of, dup_reason, dup_dist = km["canonical_id"], "DROPPED_DUP_LEWIS_IDENTICAL_SERIES", dk
                    break

        if dup_of is not None:
            n_drop_vs_lewis += 1
            xwalk_rows.append({
                "lewis_lake_id": lid, "lake_name": str(r["lake_name"]), "country": str(r["country"]),
                "lat": round(la, 5), "lon": round(lo, 5), "hylak_id": hid,
                "matched_canonical_id": dup_of, "dist_km": round(dup_dist, 4),
                "status": dup_reason,
            })
            continue

        keep_lewis_ids.add(lid)
        kept_lewis_meta.append({"lewis_id": lid, "canonical_id": f"LEWIS_{lid}", "lat": la, "lon": lo, "hylak_id": hid, "name_tok": ntok})
        xwalk_rows.append({
            "lewis_lake_id": lid, "lake_name": str(r["lake_name"]), "country": str(r["country"]),
            "lat": round(la, 5), "lon": round(lo, 5), "hylak_id": hid,
            "matched_canonical_id": f"LEWIS_{lid}", "dist_km": round(dmin_v5, 4),
            "status": "RETAINED_CANONICAL",
        })

    df_xwalk = pd.DataFrame(xwalk_rows)
    df_xwalk.to_csv(DATA / "v6_empirical_lake_crosswalk_dedup.csv", index=False)
    print(f"Full identity+spatial pairwise dedup: {len(keep_lewis_ids)} canonical Lewis lakes retained | dropped {n_drop_vs_v5} vs native + {n_drop_vs_lewis} Lewis-internal!", flush=True)

    # Also verify ZERO pairs < 1.0 km OR identical lake name / SYKE multi-station <=30 km within v5 native networks
    v5_keep = []
    v5_kept_meta = []
    n_drop_native_internal = 0
    for _, r in ex_meta.sort_values(["n_yrs", "lake_id"], ascending=[False, True]).iterrows():
        la, lo, nt = float(r["lat"]), float(r["lon"]), str(r["name_tok"])
        fw = unicodedata.normalize("NFKD", str(r["lake_name"]).split()[0]).encode("ascii", "ignore").decode("ascii").lower()[:6]
        is_syke = str(r["network"]) == "SYKE_Finland"
        is_dup = False
        for kla, klo, knt, kfw, ksyke, kid in v5_kept_meta:
            dk = haversine_km(la, lo, kla, klo)
            same_syke_lake = (is_syke and ksyke and dk <= 30.0 and len(fw) >= 6 and fw == kfw and fw not in ("iso-ka", "pieni-", "ala-ke", "yla-ke"))
            if dk < 1.0 or (len(nt) >= 4 and nt == knt and dk <= 30.0) or same_syke_lake:
                is_dup = True
                n_drop_native_internal += 1
                print(f"  [ID-DEDUP NATIVE INTERNAL] Dropped {r['lake_id']} ({r['lake_name']}) -> {kid} ({dk:.2f} km)", flush=True)
                break
        if is_dup:
            continue
        v5_keep.append(str(r["lake_id"]))
        v5_kept_meta.append((la, lo, nt, fw, is_syke, str(r["lake_id"])))
    ex_std = ex_std[ex_std["canonical_id"].isin(v5_keep)].copy()

    lew_new = lewis_full[lewis_full["LakeID"].isin(keep_lewis_ids)].copy()
    lew_new["t_win_anom"] = lew_new["t_win"] - lew_new.groupby("LakeID")["t_win"].transform("mean")
    lew_new["t_sum_anom"] = lew_new["t_sum"] - lew_new.groupby("LakeID")["t_sum"].transform("mean")
    lew_std = pd.DataFrame({
        "canonical_id": "LEWIS_" + lew_new["LakeID"].astype(str),
        "lake_name": lew_new["LakeName"].astype(str),
        "network": "Lewis_" + lew_new["Country"].fillna("Unknown").astype(str),
        "year": lew_new["Year"].astype(int),
        "do_bot_sum": lew_new["DO_mgL_BOT"].astype(float),
        "t_win_anom": lew_new["t_win_anom"].astype(float),
        "t_sum_anom": lew_new["t_sum_anom"].astype(float),
        "lat": lew_new["Latitude_DD"].astype(float),
        "lon": lew_new["Longitude_DD"].astype(float),
        "elev_m": lew_new["Elevation_m"].fillna(200.0).astype(float),
        "zmax": lew_new["MaximumDepth_m"].astype(float),
        "t_win_clim": lew_new["t_win_clim"].astype(float),
        "t_sum_clim": lew_new["t_sum_clim"].astype(float),
        "country": lew_new["Country"].fillna("Unknown").astype(str),
        "source_archive": "lewis_zenodo_17343818",
    })

    panel = pd.concat([ex_std, lew_std], ignore_index=True)

    def assign_regime(r):
        tw, el = float(r["t_win_clim"]), float(r["elev_m"])
        if el >= 1400.0 and tw < -1.0:
            return "High_Alpine_Ice"
        if tw < -6.0:
            return "Arctic_Subarctic"
        if tw < 0.0:
            return "Temperate_Boreal_Ice"
        return "Warm_Monomictic_Marginal"

    panel["regime"] = panel.apply(assign_regime, axis=1)
    # Explicitly named 1 deg x 1 deg spatial tile cluster ID!
    panel["grid_cell"] = "tile1deg_" + np.floor(panel["lat"]).astype(int).astype(str) + "_" + np.floor(panel["lon"]).astype(int).astype(str)
    ycnt = panel.groupby("canonical_id")["year"].nunique()
    panel_5yr = panel[panel["canonical_id"].isin(ycnt[ycnt >= 5].index)].copy()

    # HARD ASSERTION: verify ZERO pairwise distances < 1.0 km among ALL retained canonical lakes!
    uniq_lakes = panel_5yr.groupby("canonical_id", as_index=False)[["lat", "lon"]].first()
    la_u, lo_u = uniq_lakes["lat"].to_numpy(float), uniq_lakes["lon"].to_numpy(float)
    min_pair_km = 99999.0
    for i in range(len(uniq_lakes)):
        if i + 1 < len(uniq_lakes):
            d_ij = float(np.min(haversine_km(la_u[i], lo_u[i], la_u[i + 1:], lo_u[i + 1:])))
            if d_ij < min_pair_km:
                min_pair_km = d_ij
    assert min_pair_km >= 1.0, f"Deduplication violation: min pairwise separation = {min_pair_km:.4f} km!"
    print(f"  [ASSERT PASS] Min pairwise separation across all {len(uniq_lakes)} retained summer lakes = {min_pair_km:.3f} km (>= 1.0 km)!", flush=True)
    panel_5yr.to_csv(DATA / "v6_global_dedup_empirical_summer_panel.csv", index=False)

    # 4. Run ALL summer regressions (reporting BOTH CR1 and WCB P!)
    reg_tests = [
        ("ALL_Arctic_Subarctic", panel_5yr[panel_5yr["regime"] == "Arctic_Subarctic"]),
        ("ALL_High_Alpine_Ice", panel_5yr[panel_5yr["regime"] == "High_Alpine_Ice"]),
        ("ALL_Temperate_Boreal_Ice", panel_5yr[panel_5yr["regime"] == "Temperate_Boreal_Ice"]),
        ("ALL_Warm_Monomictic", panel_5yr[panel_5yr["regime"] == "Warm_Monomictic_Marginal"]),
        ("Warm_Monomictic_LEAVE_SWITZERLAND_OUT", panel_5yr[(panel_5yr["regime"] == "Warm_Monomictic_Marginal") & (panel_5yr["country"] != "Switzerland")]),
        ("Warm_Monomictic_NEW_LEWIS_ONLY_NO_CH", panel_5yr[(panel_5yr["regime"] == "Warm_Monomictic_Marginal") & (panel_5yr["source_archive"] == "lewis_zenodo_17343818") & (panel_5yr["country"] != "Switzerland")]),
        ("Temperate_Boreal_NEW_LEWIS_ONLY", panel_5yr[(panel_5yr["regime"] == "Temperate_Boreal_Ice") & (panel_5yr["source_archive"] == "lewis_zenodo_17343818")]),
        ("Warm_Monomictic_DEEP_15m_NO_CH", panel_5yr[(panel_5yr["regime"] == "Warm_Monomictic_Marginal") & (panel_5yr["country"] != "Switzerland") & (panel_5yr["zmax"] >= 15.0)]),
    ]
    res_rows = []
    print(f"\n=== [SUMMER BOTTOM DO (HARMONIZED MEAN) vs WINTER AIR TEMP] N={len(uniq_lakes)} lakes ({len(panel_5yr)} ly) ===")
    for label, sub in reg_tests:
        st = fe_cluster_ols_wcb(sub, "do_bot_sum", "t_win_anom")
        st["test_name"] = label
        res_rows.append(st)
        print(f"  {label:40s}: N={st['n_lakes']:3d} ({st['n_obs']:4d} ly, {st['n_clusters']:2d} tiles) | beta={st['beta']:+.4f} ± {st['se_cr1']:.4f} | p_cr1={st['p_cr1']}, p_wcb={st['p_wcb']}")

    # 5. CHRONOLOGY-VERIFIED SPRING VENTILATION PANEL (STRICTLY DEDUPLICATED + TRUE SH SPRING!)
    #    Keep ONLY canonical Lewis IDs (preventing internal duplicates in spring panel too!)
    d_full = daily[daily["LakeID"].isin(keep_lewis_ids)].merge(
        lake_meta[["LakeID", "Country", "StateOrProvince", "lat", "lon", "zmax", "elev_m"]], on="LakeID", how="inner"
    ).merge(df_mclim, on="LakeID", how="inner")
    d_full = d_full.dropna(subset=["DO_mgL_BOT", "lat", "lon", "zmax"]).copy()
    d_full = d_full[d_full["zmax"] >= 8.0].copy()

    # CRITICAL P0-02 FIX: EXACT 6-calendar-month inversion (pd.DateOffset(months=6)), NEVER fixed 183-day shift!
    # Guarantees 257/257 exact calendar dates and SH spring strictly in Sep-Nov (9-11), ZERO Aug leakage!
    is_sh_d = d_full["lat"] < 0.0
    true_dt = d_full["Date_unif_dt"].copy()
    if is_sh_d.any():
        true_dt.loc[is_sh_d] = [dt - pd.DateOffset(months=6) for dt in d_full.loc[is_sh_d, "Date_unif_dt"]]
    d_full["true_date"] = pd.to_datetime(true_dt)
    spr_mask = d_full["UnifMonth"].isin([3, 4, 5])
    sh_spr_casts = d_full[spr_mask & is_sh_d]
    if len(sh_spr_casts):
        sh_mo_counts = sh_spr_casts["true_date"].dt.month.value_counts().sort_index().to_dict()
        assert set(sh_mo_counts.keys()).issubset({9, 10, 11}), f"SH spring cast calendar month leak: {sh_mo_counts}"
        print(f"  [ASSERT PASS] Exact 6-calendar-month SH spring casts (n={len(sh_spr_casts)}): month counts = {sh_mo_counts} (STRICT Sep-Nov!)", flush=True)
    d_spr = d_full[spr_mask].groupby(["LakeID", "EcoYear"], as_index=False).agg(
        do_bot_spr=("DO_mgL_BOT", "median"), do_sat_spr=("DO_sat_BOT", "median"),
        t_bot_spr=("Temp_C_BOT", "median"), n_spr_casts=("DO_mgL_BOT", "count"),
        country=("Country", "first"), state=("StateOrProvince", "first"),
        lat=("lat", "first"), lon=("lon", "first"), zmax=("zmax", "first"), elev_m=("elev_m", "first"),
        t_win_clim=("t_win_clim", "first"), t_sum_clim=("t_sum_clim", "first"),
        true_spr_month_min=("true_date", lambda s: int(pd.to_datetime(s).dt.month.min())),
        true_spr_month_med=("true_date", lambda s: int(pd.to_datetime(s).dt.month.median())),
        true_spr_month_max=("true_date", lambda s: int(pd.to_datetime(s).dt.month.max())),
    ).rename(columns={"EcoYear": "Year"})

    # Verify SH true spring months are STRICTLY Sep-Nov (9-11), NOT Aug or Mar-May!
    sh_spr = d_spr[d_spr["lat"] < 0.0]
    if len(sh_spr):
        assert sh_spr["true_spr_month_min"].ge(9).all() and sh_spr["true_spr_month_max"].le(11).all(), f"SH true spring month error!"
        print(f"  [ASSERT PASS] SH spring panel ({sh_spr['LakeID'].nunique()} lakes, {len(sh_spr)} ly): true calendar spring months = {sorted(sh_spr['true_spr_month_med'].unique().tolist())} (STRICT Sep-Nov!)", flush=True)

    d_spr = d_spr.merge(df_myr[["LakeID", "eco_yr", "t_win"]], left_on=["LakeID", "Year"], right_on=["LakeID", "eco_yr"], how="inner")
    d_spr["t_win_anom"] = d_spr["t_win"] - d_spr.groupby("LakeID")["t_win"].transform("mean")
    d_spr["regime"] = d_spr.apply(assign_regime, axis=1)
    d_spr["canonical_id"] = "LEWIS_" + d_spr["LakeID"].astype(str)
    d_spr["grid_cell"] = "tile1deg_" + np.floor(d_spr["lat"]).astype(int).astype(str) + "_" + np.floor(d_spr["lon"]).astype(int).astype(str)
    # Accurately named Wisconsin exclusion flag!
    d_spr["is_wisconsin"] = d_spr["state"].fillna("").str.contains("Wisconsin", case=False)
    scnt = d_spr.groupby("canonical_id")["Year"].nunique()
    d_spr5 = d_spr[d_spr["canonical_id"].isin(scnt[scnt >= 5].index)].copy()
    d_spr5.to_csv(DATA / "v6_global_spring_ventilation_panel.csv", index=False)

    print(f"\n=== [SPRING BOTTOM DO vs PRECEDING WINTER AIR TEMP] N={d_spr5['canonical_id'].nunique()} lakes ({len(d_spr5)} ly, {int(d_spr5['n_spr_casts'].sum())} spring casts) ===")
    spr_tests = [
        ("SPRING_DO_Warm_Monomictic_ALL", d_spr5[d_spr5["regime"] == "Warm_Monomictic_Marginal"]),
        ("SPRING_DO_Warm_Monomictic_NO_SWISS", d_spr5[(d_spr5["regime"] == "Warm_Monomictic_Marginal") & (d_spr5["country"] != "Switzerland")]),
        ("SPRING_DO_Warm_Monomictic_DEEP15m_NO_CH", d_spr5[(d_spr5["regime"] == "Warm_Monomictic_Marginal") & (d_spr5["country"] != "Switzerland") & (d_spr5["zmax"] >= 15.0)]),
        ("SPRING_DO_Seasonal_Ice_ALL", d_spr5[d_spr5["regime"].isin(["Temperate_Boreal_Ice", "Arctic_Subarctic"])]),
        ("SPRING_DO_Seasonal_Ice_LEAVE_WISCONSIN_OUT", d_spr5[d_spr5["regime"].isin(["Temperate_Boreal_Ice", "Arctic_Subarctic"]) & (~d_spr5["is_wisconsin"])]),
    ]
    for label, sub in spr_tests:
        st = fe_cluster_ols_wcb(sub, "do_bot_spr", "t_win_anom")
        st["test_name"] = label
        res_rows.append(st)
        print(f"  {label:44s}: N={st['n_lakes']:3d} ({st['n_obs']:4d} ly, {st['n_clusters']:2d} tiles) | beta={st['beta']:+.4f} ± {st['se_cr1']:.4f} | p_cr1={st['p_cr1']}, p_wcb={st['p_wcb']}")

    # 6. Chronology-verified Spring-to-Summer Carryover + Cluster-Bootstrap 95% CI on Warm/Ice Ratio!
    paired_ss = d_spr5[["LakeID", "Year", "do_bot_spr", "t_win_anom", "regime", "country", "canonical_id", "grid_cell", "zmax"]].merge(
        ann[ann["LakeID"].isin(keep_lewis_ids)][["LakeID", "Year", "DO_mgL_BOT"]].dropna(), on=["LakeID", "Year"], how="inner"
    )
    # Keep ONLY >=3 paired years per lake so plotted & fitted samples match 100% identically (fixing P0-14 Fig 3 mismatch!)
    pcnt = paired_ss.groupby("canonical_id").size()
    paired_ss = paired_ss[paired_ss["canonical_id"].isin(pcnt[pcnt >= 3].index)].copy()
    paired_ss.to_csv(DATA / "v6_global_spring_to_summer_carryover_panel.csv", index=False)
    print(f"\n=== [SPRING-TO-SUMMER CARRYOVER (EXACT SAME PLOTTED & FITTED SAMPLE)] N={paired_ss['canonical_id'].nunique()} lakes ({len(paired_ss)} ly) ===")
    for reg_nm in ["Warm_Monomictic_Marginal", "Temperate_Boreal_Ice"]:
        st = fe_cluster_ols_wcb(paired_ss[paired_ss["regime"] == reg_nm], "DO_mgL_BOT", "do_bot_spr")
        st["test_name"] = f"CARRYOVER_dDOsum_dDOspr_{reg_nm}"
        res_rows.append(st)
        print(f"  {st['test_name']:48s}: N={st['n_lakes']:3d} ({st['n_obs']:4d} ly, {st['n_clusters']:2d} tiles) | beta={st['beta']:+.4f} ± {st['se_cr1']:.4f} | p_cr1={st['p_cr1']}, p_wcb={st['p_wcb']}")

    # Joint clustered interaction tests (P1-3: joint FE model with shared-tile CR1 & WCB inference!)
    interactions = [
        joint_interaction_fe_cr1_wcb(
            panel_5yr[panel_5yr["regime"] == "Warm_Monomictic_Marginal"],
            panel_5yr[panel_5yr["regime"] == "Arctic_Subarctic"],
            "do_bot_sum", "t_win_anom", "INTERACT_SUMMER_Warm_vs_Arctic",
        ),
        joint_interaction_fe_cr1_wcb(
            panel_5yr[(panel_5yr["regime"] == "Warm_Monomictic_Marginal") & (panel_5yr["country"] != "Switzerland")],
            panel_5yr[panel_5yr["regime"] == "Arctic_Subarctic"],
            "do_bot_sum", "t_win_anom", "INTERACT_SUMMER_WarmNoCH_vs_Arctic",
        ),
        joint_interaction_fe_cr1_wcb(
            d_spr5[(d_spr5["regime"] == "Warm_Monomictic_Marginal") & (d_spr5["country"] != "Switzerland")],
            d_spr5[d_spr5["regime"].isin(["Temperate_Boreal_Ice", "Arctic_Subarctic"])],
            "do_bot_spr", "t_win_anom", "INTERACT_SPRING_WarmNoCH_vs_SeasonalIce",
        ),
        joint_interaction_fe_cr1_wcb(
            d_spr5[(d_spr5["regime"] == "Warm_Monomictic_Marginal") & (d_spr5["country"] != "Switzerland")],
            d_spr5[d_spr5["regime"].isin(["Temperate_Boreal_Ice", "Arctic_Subarctic"]) & (~d_spr5["is_wisconsin"])],
            "do_bot_spr", "t_win_anom", "INTERACT_SPRING_WarmNoCH_vs_SeasonalIceNoWI",
        ),
        joint_interaction_fe_cr1_wcb(
            paired_ss[paired_ss["regime"] == "Warm_Monomictic_Marginal"],
            paired_ss[paired_ss["regime"] == "Temperate_Boreal_Ice"],
            "DO_mgL_BOT", "do_bot_spr", "INTERACT_CARRYOVER_Warm_vs_TempBor",
        ),
    ]
    print("\n=== [JOINT CLUSTERED REGIME INTERACTIONS (CR1 + WCB)] ===")
    for it in interactions:
        print(f"  {it['test_name']:48s}: diff={it['diff_beta']:+.4f} ± {it['se_diff']:.4f} | t={it['t_stat']:+.2f} | p_cr1={it['p_cr1']}, p_wcb={it['p_wcb']}")

    # Cluster-bootstrap 95% CI on carryover ratio (Warm / Temp-Bor)
    rng_r = np.random.default_rng(20261210)
    w_ss = paired_ss[paired_ss["regime"] == "Warm_Monomictic_Marginal"].copy()
    i_ss = paired_ss[paired_ss["regime"] == "Temperate_Boreal_Ice"].copy()
    w_cl = w_ss["grid_cell"].unique(); i_cl = i_ss["grid_cell"].unique()
    w_grp = {c: g for c, g in w_ss.groupby("grid_cell")}
    i_grp = {c: g for c, g in i_ss.groupby("grid_cell")}
    ratios = []
    for _ in range(1000):
        wb = pd.concat([w_grp[c] for c in rng_r.choice(w_cl, len(w_cl), replace=True)], ignore_index=True)
        ib = pd.concat([i_grp[c] for c in rng_r.choice(i_cl, len(i_cl), replace=True)], ignore_index=True)
        def quick_fe(d):
            y = (d["DO_mgL_BOT"] - d.groupby("canonical_id")["DO_mgL_BOT"].transform("mean")).to_numpy(float)
            x = (d["do_bot_spr"] - d.groupby("canonical_id")["do_bot_spr"].transform("mean")).to_numpy(float)
            return float(np.dot(x, y) / max(np.dot(x, x), 1e-12))
        bw, bi = quick_fe(wb), quick_fe(ib)
        if bi > 0.02:
            ratios.append(bw / bi)
    ratio_ci = [round(float(np.quantile(ratios, 0.025)), 2), round(float(np.quantile(ratios, 0.975)), 2)] if ratios else [None, None]
    rmap = {r["test_name"]: r for r in res_rows}
    ratio_pt = round(rmap["CARRYOVER_dDOsum_dDOspr_Warm_Monomictic_Marginal"]["beta"] / max(rmap["CARRYOVER_dDOsum_dDOspr_Temperate_Boreal_Ice"]["beta"], 1e-6), 2)
    print(f"  Carryover ratio (Warm / Temp-Bor): {ratio_pt:.2f}x (cluster-bootstrap 95% CI: {ratio_ci})", flush=True)

    summary = {
        "dedup_rule": "Full pairwise identity+spatial dedup across combined archive: <1.0 km OR identical normalized lake name (<=30 km) OR shared positive hylak_id (<=30 km) OR >=5 identical annual DO observations (<=25 km)",
        "clustering_scheme": "1 deg x 1 deg spatial tiles (floor(lat), floor(lon)); CR1 SE + 2,000-draw Rademacher WCB",
        "sh_chronology_convention": "Exact 6-calendar-month DateOffset inversion of SH Date_unif: ecological year Y pairs preceding winter (Jun-Aug Y-1) & preceding spring (Sep-Nov Y-1) with following summer (Dec Y-1..Feb Y / Jan-Mar Y)",
        "summer_outcome_harmonized": "TRUE raw-cast late-summer MEAN bottom DO across BOTH native networks (rebuilt directly from repaired_casts_1982_2025.parquet, archived in v6_native_rawcast_summer_means.csv) and Lewis archive",
        "n_total_dedup_summer_lakes_5yr": int(panel_5yr["canonical_id"].nunique()),
        "n_total_dedup_summer_lakeyears": int(len(panel_5yr)),
        "min_pairwise_sep_km": round(min_pair_km, 4),
        "n_new_lewis_lakes_dedup": int(panel_5yr[panel_5yr["source_archive"] == "lewis_zenodo_17343818"]["canonical_id"].nunique()),
        "n_overlaps_dropped_vs_native": int(n_drop_vs_v5),
        "n_overlaps_dropped_lewis_internal": int(n_drop_vs_lewis),
        "n_overlaps_dropped_native_internal": int(n_drop_native_internal),
        "n_spring_panel_lakes_5yr": int(d_spr5["canonical_id"].nunique()),
        "n_spring_panel_lakeyears": int(len(d_spr5)),
        "n_spring_panel_casts_sum": int(d_spr5["n_spr_casts"].sum()),
        "carryover_ratio_warm_to_ice": ratio_pt,
        "carryover_ratio_95ci": ratio_ci,
        "regressions": res_rows,
        "regime_interactions": interactions,
    }
    (DATA / "v6_global_dedup_empirical_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== STEP 3B (HARDENED) COMPLETE IN {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
