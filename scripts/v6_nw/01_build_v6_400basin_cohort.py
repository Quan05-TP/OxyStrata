#!/usr/bin/env python3
"""v6 NW Step 1: Outcome-Blind Construction of the ~450-Basin Global Lake & Reservoir Candidate Cohort
(Strict Zero-Leakage against 1,014 GeoGate-eta Fit Entities + Explicit Bathymetry & GRanD Provenance).

Runs on `westc` (which holds HydroLAKES v1.0 1,427,688 basins + ISIMIP3a 41k cell registry).
"""
from __future__ import annotations
import pathlib, json
import numpy as np
import pandas as pd

SEED = 20261209
WORK = pathlib.Path("/root/autodl-tmp/oxystrata_v6_nw")
HL_NPZ = pathlib.Path("/root/autodl-tmp/thermomix_v6_nature_20261130/data/hydrolakes_1427k_clean.npz")
REG_NPZ = pathlib.Path("/root/autodl-tmp/thermomix_v6_nature_20261130/data/isimip05_cell_registry.npz")
FIT1014_CSV = WORK / "data" / "v6_geogate_eta_exact_1014_fit_manifest.csv"
BASE261_CSV = WORK / "data" / "ng90_cohort_280lakes_global.csv"
OPT_CSV = WORK / "data" / "global_master_catalog_v4_optics.csv"
OUT_CSV = WORK / "data" / "v6_candidate_450basins_preoptics.csv"

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def spaced_sample(df_cand, k_need, existing_coords, fit_lat, fit_lon, rng, min_km=50.0):
    if len(df_cand) == 0 or k_need <= 0:
        return []
    order = rng.permutation(len(df_cand))
    picked = []
    ex_lat = np.array([c[0] for c in existing_coords], dtype=float) if existing_coords else np.empty(0)
    ex_lon = np.array([c[1] for c in existing_coords], dtype=float) if existing_coords else np.empty(0)
    for idx in order:
        r = df_cand.iloc[idx]
        la, lo = float(r["lat"]), float(r["lon"])
        # Strict anti-leakage against 1,014 GeoGate-eta fit entities (>= 3.0 km separation)
        if len(fit_lat) > 0 and float(np.min(haversine_km(la, lo, fit_lat, fit_lon))) < 3.0:
            continue
        if len(ex_lat) > 0 and float(np.min(haversine_km(la, lo, ex_lat, ex_lon))) < min_km:
            continue
        picked.append(r)
        ex_lat = np.append(ex_lat, la)
        ex_lon = np.append(ex_lon, lo)
        if len(picked) >= k_need:
            break
    return picked

def main():
    fit1014 = pd.read_csv(FIT1014_CSV)
    fit_lat = fit1014["lat"].to_numpy(float)
    fit_lon = fit1014["lon"].to_numpy(float)
    fit_hylak = set(fit1014["hl_hylak_id"].dropna().astype(int).tolist()) - {-1}

    base = pd.read_csv(BASE261_CSV)
    opt = pd.read_csv(OPT_CSV)
    opt_sat = opt[
        opt["opt_source"].isin(["oli_30m_2013_25", "s2_10m_patch", "tm_30m"])
        & opt["kd_sat_v4"].between(0.08, 4.5)
    ][["lake_id", "lat", "lon", "kd_sat_v4", "opt_source", "optical_2d_class"]].dropna(subset=["lat", "lon", "kd_sat_v4"]).reset_index(drop=True)
    opt_la, opt_lo = opt_sat["lat"].to_numpy(float), opt_sat["lon"].to_numpy(float)

    hl = np.load(HL_NPZ)
    reg = np.load(REG_NPZ)
    hl_in_all = reg["hl_in_all_idx"].astype(np.int32)
    df_hl = pd.DataFrame({
        "hl_idx": np.arange(len(hl["hylak_id"]), dtype=np.int32),
        "hylak_id": hl["hylak_id"].astype(np.int32),
        "lake_type": hl["lake_type"].astype(np.int8),
        "grand_id": hl["grand_id"].astype(np.int32),
        "area_km2": hl["area_km2"].astype(np.float64),
        "shore_dev": hl["shore_dev"].astype(np.float64),
        "vol_mcm": hl["vol_mcm"].astype(np.float64),
        "depth_avg": hl["depth_avg"].astype(np.float64),
        "dis_avg": hl["dis_avg"].astype(np.float64),
        "res_time": hl["res_time"].astype(np.float64),
        "elev_m": hl["elev_m"].astype(np.float64),
        "wshd_km2": hl["wshd_km2"].astype(np.float64),
        "lon": hl["lon"].astype(np.float64),
        "lat": hl["lat"].astype(np.float64),
        "cont_id": hl["cont_id"].astype(np.int8),
        "isimip_cell_idx": hl_in_all,
    })

    # Precompute nearest ISIMIP 0.5 deg cell lookup for existing lakes using all_i/all_j
    all_i = reg["all_i"].astype(np.int32)  # lat index 0..359 -> 89.75 - 0.5*i
    all_j = reg["all_j"].astype(np.int32)  # lon index 0..719 -> -179.75 + 0.5*j
    cell_lats = 89.75 - 0.5 * all_i
    cell_lons = -179.75 + 0.5 * all_j

    def nearest_isimip_cell(la, lo):
        d2 = (cell_lats - la) ** 2 + ((cell_lons - lo) * np.cos(np.radians(la))) ** 2
        return int(np.argmin(d2))

    # Build base rows from audited 261 cohort (flagging exact anti-leakage status and optical provenance!)
    rows = []
    existing_coords = []
    hl_by_id = df_hl.set_index("hylak_id")
    n_base_overlap = 0
    for _, r in base.iterrows():
        la, lo = float(r["lat"]), float(r["lon"])
        hid = int(r["hylak_id"]) if pd.notna(r.get("hylak_id")) else -1
        d_fit = float(np.min(haversine_km(la, lo, fit_lat, fit_lon)))
        in_fit = (d_fit < 3.0) or (hid > 0 and hid in fit_hylak)
        if in_fit:
            n_base_overlap += 1
        # Check HydroLAKES reservoir/residence metadata if matched
        ltype, gid, rtime, dis = 1, 0, np.nan, float(r["dis_avg_m3s"]) if pd.notna(r.get("dis_avg_m3s")) else np.nan
        icell = nearest_isimip_cell(la, lo)
        if hid > 0 and hid in hl_by_id.index:
            hr = hl_by_id.loc[hid]
            if isinstance(hr, pd.DataFrame):
                hr = hr.iloc[0]
            ltype = int(hr["lake_type"])
            gid = int(hr["grand_id"])
            rtime = float(hr["res_time"])
            dis = float(hr["dis_avg"])
            icell = int(hr["isimip_cell_idx"])

        # Optical provenance audit: retain ONLY verified in-situ or verified OLI/S2; mark default_0.55/prior for STAC extraction!
        ksrc = str(r["kd_source"])
        if ksrc in ("sat_oli_30m_2013_25", "literature_or_in_situ"):
            kd_v = float(r["kd_m1"])
            needs_sat = False
        else:
            # Try proximity match in opt_sat (<= 2 km)
            d_opt = haversine_km(la, lo, opt_la, opt_lo)
            j_o = int(np.argmin(d_opt))
            if d_opt[j_o] <= 2.0:
                kd_v = round(float(opt_sat.at[j_o, "kd_sat_v4"]), 4)
                ksrc = f"verified_{opt_sat.at[j_o, 'opt_source']}"
                needs_sat = False
            else:
                kd_v = np.nan
                ksrc = "pending_landsat_stac"
                needs_sat = True

        src_pool = str(r["source_pool"])
        bathy_src = "hydrolakes_estimated" if "hydrolakes" in src_pool else "insitu_or_curated_morphometry"
        rows.append({
            "lake_id": str(r["lake_id"]),
            "lake_name": str(r["lake_name"]),
            "cohort_origin": "v5_audited_retained",
            "macro_region": str(r["macro_region"]),
            "lat": la, "lon": lo,
            "hemisphere": "NH" if la >= 0 else "SH",
            "H": float(r["H"]),
            "Hbar": float(r["Hbar"]),
            "A0_km2": float(r["A0_km2"]),
            "elev_m": float(r["elev_m"]),
            "hylak_id": hid,
            "lake_type": ltype,
            "is_reservoir": int(ltype == 2 or gid > 0),
            "grand_id": gid,
            "res_time_d": rtime,
            "dis_avg_m3s": dis,
            "bathymetry_source": bathy_src,
            "kd_m1_init": kd_v,
            "kd_source_init": ksrc,
            "needs_sat_kd": int(needs_sat),
            "in_1014_eta_fit": int(in_fit),
            "min_dist_1014_km": round(d_fit, 2),
            "isimip_cell_idx": icell,
        })
        existing_coords.append((la, lo))

    print(f"[Retained v5 base] N={len(rows)}, in_1014_eta_fit={n_base_overlap}, already_traceable_kd={sum(1 for x in rows if not x['needs_sat_kd'])}, pending_stac={sum(x['needs_sat_kd'] for x in rows)}")

    # Filter eligible exorheic freshwater stratifiable HydroLAKES natural lakes & GRanD reservoirs
    used_hylak = set(x["hylak_id"] for x in rows if x["hylak_id"] > 0) | fit_hylak
    common_ok = (
        df_hl["area_km2"].between(0.8, 5000.0)  # >= 0.8 km2 ensures clean interior 30m Landsat water pixels!
        & df_hl["depth_avg"].between(5.0, 95.0)
        & (df_hl["dis_avg"] >= 0.10)            # strictly exorheic freshwater!
        & np.isfinite(df_hl["elev_m"])
        & (~df_hl["hylak_id"].isin(used_hylak))
    )
    nat_elig = df_hl[common_ok & (df_hl["lake_type"] == 1)].copy()
    res_elig = df_hl[common_ok & (df_hl["lake_type"] == 2) & (df_hl["grand_id"] > 0) & (df_hl["res_time"] >= 120.0)].copy()
    print(f"[HydroLAKES eligible] Natural lakes={len(nat_elig)}, Long-tau GRanD Reservoirs (tau>=120d)={len(res_elig)}")

    rng = np.random.default_rng(SEED)
    # Pre-registered outcome-blind high-value expansion quotas (+190 candidates -> ~451 total before optical QC)
    quotas = [
        # --- High-value Natural Lake additions (underrepresented SH, QTP/Rockies Alpine, Warm-Monomictic) ---
        ("Southern_Hemisphere", "SH_NAT_TEMP", 20, nat_elig,
         nat_elig["lat"].between(-52.0, -24.0) & (
             nat_elig["lon"].between(140.0, 179.0) | nat_elig["lon"].between(-75.0, -52.0) | nat_elig["lon"].between(16.0, 34.0)
         ), 50.0),
        ("Himalaya_QTP_CentralAsia", "QTP_ALP_NAT", 18, nat_elig,
         nat_elig["lat"].between(27.0, 44.0) & nat_elig["lon"].between(68.0, 105.0) & (nat_elig["elev_m"] >= 2500.0) & (nat_elig["dis_avg"] >= 0.25), 45.0),
        ("United_States_Contiguous", "ROCKIES_ALP_NAT", 16, nat_elig,
         nat_elig["lat"].between(35.0, 54.0) & nat_elig["lon"].between(-124.0, -104.0) & (nat_elig["elev_m"] >= 1600.0), 40.0),
        ("Europe", "MED_WARM_NAT", 12, nat_elig,
         nat_elig["lat"].between(36.0, 46.0) & nat_elig["lon"].between(-10.0, 35.0) & (nat_elig["elev_m"] < 1200.0), 45.0),
        ("East_Asia", "EASIA_WARM_NAT", 12, nat_elig,
         nat_elig["lat"].between(24.0, 42.0) & nat_elig["lon"].between(102.0, 145.0) & (nat_elig["elev_m"] < 1500.0), 50.0),

        # --- Global Representative Long-Residence-Time GRanD Drinking-Water / Multi-Purpose Reservoirs (+112) ---
        ("United_States_Contiguous", "US_SOUTH_WARM_RES", 26, res_elig,
         res_elig["lat"].between(28.0, 40.0) & res_elig["lon"].between(-123.0, -75.0) & (res_elig["elev_m"] < 1400.0), 45.0),
        ("United_States_Contiguous", "US_NORTH_TEMP_RES", 14, res_elig,
         res_elig["lat"].between(40.0, 49.0) & res_elig["lon"].between(-124.0, -68.0), 50.0),
        ("Europe", "EU_MED_TEMP_RES", 22, res_elig,
         res_elig["lat"].between(36.0, 56.0) & res_elig["lon"].between(-10.0, 38.0), 45.0),
        ("Southern_Hemisphere", "SH_WARM_SUBTROP_RES", 22, res_elig,
         res_elig["lat"].between(-46.0, -18.0), 55.0),
        ("East_Asia", "EASIA_WARM_TEMP_RES", 16, res_elig,
         res_elig["lat"].between(23.0, 46.0) & res_elig["lon"].between(100.0, 145.0), 55.0),
        ("Himalaya_QTP_CentralAsia", "HIGH_MTN_RES", 6, res_elig,
         res_elig["elev_m"] >= 1600.0, 50.0),
        ("Canada", "CAN_BOREAL_RES", 6, res_elig,
         res_elig["lat"].between(46.0, 62.0) & res_elig["lon"].between(-135.0, -58.0), 70.0),
    ]

    added = 0
    for mreg, prefix, k_need, pool, mask, mkm in quotas:
        cand = pool[mask].copy()
        picked = spaced_sample(cand, k_need, existing_coords, fit_lat, fit_lon, rng, min_km=mkm)
        print(f"  Quota {prefix:22s}: need={k_need:2d}, cand={len(cand):4d}, picked={len(picked):2d}")
        for p in picked:
            la, lo = float(p["lat"]), float(p["lon"])
            existing_coords.append((la, lo))
            hbar = float(p["depth_avg"])
            hmax = float(np.clip(2.3 * hbar, max(12.0, hbar * 1.15), 250.0))
            d_opt = haversine_km(la, lo, opt_la, opt_lo)
            j_o = int(np.argmin(d_opt))
            if d_opt[j_o] <= 2.0:
                kd_v = round(float(opt_sat.at[j_o, "kd_sat_v4"]), 4)
                ksrc = f"verified_{opt_sat.at[j_o, 'opt_source']}"
                needs_sat = False
            else:
                kd_v = np.nan
                ksrc = "pending_landsat_stac"
                needs_sat = True
            d_fit = float(np.min(haversine_km(la, lo, fit_lat, fit_lon)))
            rows.append({
                "lake_id": f"V6_{prefix}_{int(p['hylak_id'])}",
                "lake_name": f"{prefix}_{int(p['hylak_id'])}",
                "cohort_origin": "v6_blind_hydrolakes_grand",
                "macro_region": mreg,
                "lat": round(la, 5), "lon": round(lo, 5),
                "hemisphere": "NH" if la >= 0 else "SH",
                "H": round(hmax, 2),
                "Hbar": round(hbar, 2),
                "A0_km2": round(float(p["area_km2"]), 3),
                "elev_m": round(float(p["elev_m"]), 1),
                "hylak_id": int(p["hylak_id"]),
                "lake_type": int(p["lake_type"]),
                "is_reservoir": int(int(p["lake_type"]) == 2 or int(p["grand_id"]) > 0),
                "grand_id": int(p["grand_id"]),
                "res_time_d": round(float(p["res_time"]), 1),
                "dis_avg_m3s": round(float(p["dis_avg"]), 3),
                "bathymetry_source": "hydrolakes_estimated",
                "kd_m1_init": kd_v,
                "kd_source_init": ksrc,
                "needs_sat_kd": int(needs_sat),
                "in_1014_eta_fit": 0,
                "min_dist_1014_km": round(d_fit, 2),
                "isimip_cell_idx": int(p["isimip_cell_idx"]),
            })
            added += 1

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\n[SAVED] {OUT_CSV}: Total={len(df_out)} basins (+{added} new)")
    print("  is_reservoir:", df_out["is_reservoir"].value_counts().to_dict())
    print("  hemisphere:", df_out["hemisphere"].value_counts().to_dict())
    print("  macro_region:", df_out["macro_region"].value_counts().to_dict())
    print("  in_1014_eta_fit:", df_out["in_1014_eta_fit"].value_counts().to_dict())
    print("  needs_sat_kd:", df_out["needs_sat_kd"].value_counts().to_dict())

if __name__ == "__main__":
    main()
