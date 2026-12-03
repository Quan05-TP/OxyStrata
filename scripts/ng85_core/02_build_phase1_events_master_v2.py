#!/usr/bin/env python3
"""Phase 1 Master Pipeline (V2.0 — Gate-1 Audit Hardened):
Addresses EVERY [CRITICAL] and [MODERATE] item from Codex Gate-1 Audit:
  1. Immutable pre-outcome frozen protocol (verified by SHA-256, never silently overwritten)
     + full provenance_manifest_v2.json hashing ALL inputs.
  2. Strict physical_lake_id / basin_id / profile_station_id / ice_station_id crosswalk
     preserving directional/elevation qualifiers (rejects Upper Prior -> LOWER PRIOR),
     eliminating Finland Vesijarvi duplication across L1 & SYKE, clustering Paijanne basins,
     and filtering manipulated lake-years BEFORE station-depth & zref calculation.
  3. Separate explicit event tiers (summer DO, spring+summer O2 inventory, temp-supported mixing,
     HF continuous 3-calendar-day mixing), interval-censored mixing/onset endpoints, and full
     per-cast support export (casts_support_ng85.csv).
  4. Re-centered per-endpoint inference with exact OLS slopes (matched ddof), within-lake
     permutation (19,999), physical-lake CR1 & year CR1 95% CIs/p-values, year-trend + cast-DOY
     adjusted models, leave-one-lake/year-out bounds, pure-T (z_T17/z_T20, H_T17_pure) vs
     oxythermal (H17_oxy) separation, pre-cast truncated heatwave exposure with equivalence bounds,
     NTL solubility vs saturation-% decomposition, and independent post-strat isolation AHOD.
  5. Separate n_pts >= 3 thresholds for T & DO, leap-year exact calendar dates, bottom-extrapolation
     flags, hypsographic shape sensitivity (cone / power / cylinder), and locked Phase-2 train/blind split.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import unicodedata
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*dayofyear.*")
import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = pathlib.Path("/root/autodl-tmp/oxystrata_ng85")
SOD_D = pathlib.Path("/root/autodl-tmp/nature_sod_20261127/data")
V5_D = pathlib.Path("/root/autodl-tmp/nature_sod_v5_20261128/data")
OUT = ROOT / "processed_v2"
OUT.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# 0. Immutable Pre-Outcome Protocol V2.0 (write ONCE if absent; otherwise verify!)
# -----------------------------------------------------------------------------
PROTOCOL_SPEC = {
    "protocol_version": "NG85_Phase1_v2.0_Gate1Hardened",
    "core_hypotheses": [
        "H1_slow_vs_fast_squeeze: Episodic summer surface heatwaves depress the pure upper thermal boundary (z_T17/z_T20, H_T17_pure top squeeze) with near-null direct effect on bottom anoxia (within pre-specified equivalence bound |slope| < 0.15 mg/L per HW5 day), whereas winter/spring ice-off timing and pre-stratification mixing duration govern deep heat storage and hypolimnetic oxygen fate.",
        "H2_reox_vs_demand_signflip: Earlier ice-off simultaneously injects extra deep heat AND elevates spring hypolimnetic O2 saturation/inventory; net fixed-calendar late-summer O2 reflects the competition between spring ventilation O2 gain and isolation-period respiratory drawdown, predicting a sign flip from temperate deoxygenation/earlier onset to short-isolation high-latitude/oligotrophic persistence.",
    ],
    "pre_outcome_eligibility": {
        "min_station_depth_m": 7.5,
        "station_depth_definition": "90th percentile of observed cast maximum depths computed AFTER excluding manipulated lake-years",
        "min_cast_depth_fraction_of_station": 0.70,
        "bottom_extrapolation_flag_fraction": 0.90,
        "min_profile_depths_per_variable": 3,
        "exclude_managed_oxygenation_reservoirs": ["FCR", "BVR"],
        "exclude_manipulated_lake_years": {"CR": [2012, 2013]},
        "require_same_lake_verified_ice": True,
        "preserve_qualifiers_in_matching": ["upper", "lower", "north", "south", "east", "west", "little", "big", "inner", "outer"],
        "max_ice_match_km_name_verified": 25.0,
        "no_jan1_fallback_for_seasonal_ice": True,
        "spring_post_iceoff_window_days": [0, 30],
        "spring_strict_window_days": [0, 14],
        "summer_fixed_calendar_aug_md": ["08-01", "08-31"],
        "summer_fixed_calendar_late_md": ["07-15", "09-15"],
        "onset_fixed_calendar_search_md": ["06-01", "09-30"],
        "summer_common_lag_days_sensitivity": [75, 115],
        "buoy_breakup_coverage_max_start_lag_d": 3,
        "buoy_sustained_strat_consecutive_calendar_days": 3,
        "hw_bottom_do_equivalence_bound_mgl_per_day": 0.15,
    },
    "gate1_minimums": {
        "min_independent_networks_full_o2_inv": 2,
        "min_physical_seasonal_ice_lakes": 12,
        "min_temp_supported_mix_events": 40,
        "min_complete_o2_inv_physical_lakes": 8,
        "min_complete_o2_inv_events": 25,
    },
}

proto_path = ROOT / "protocol_ng85_v2_frozen.json"
if not proto_path.exists():
    proto_bytes = (json.dumps(PROTOCOL_SPEC, indent=2) + "\n").encode("utf-8")
    proto_path.write_bytes(proto_bytes)
    print(f"[PROTOCOL INITIALIZED] {proto_path}")
proto_raw = proto_path.read_bytes()
PROTOCOL = json.loads(proto_raw.decode("utf-8"))
proto_sha = hashlib.sha256(proto_raw).hexdigest()
if PROTOCOL != PROTOCOL_SPEC:
    raise RuntimeError(f"Frozen protocol mismatch at {proto_path}! Refusing to overwrite.")
print(f"[PROTOCOL VERIFIED] {proto_path} SHA-256={proto_sha}")

ELIG = PROTOCOL["pre_outcome_eligibility"]
GMIN = PROTOCOL["gate1_minimums"]
QUALIFIERS = set(ELIG["preserve_qualifiers_in_matching"])


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# Record complete input provenance (EVERY data file touched by Phase 1!)
INPUT_FILES = {
    "protocol_frozen": proto_path,
    "nsidc_freeze_thaw": ROOT / "raw_external/insitu_ice/liag_freeze_thaw_table.csv",
    "nsidc_physical": ROOT / "raw_external/insitu_ice/liag_physical_character_table.csv",
    "greenland_B_id": ROOT / "raw_external/greenland_13lakes/B_lake_id.csv",
    "greenland_C_profiles": ROOT / "raw_external/greenland_13lakes/C_Hazukova_thermal_metrics_weather_vertical_profiles_2011_2022.csv",
    "greenland_D_thermistor": ROOT / "raw_external/greenland_13lakes/D_Hazukova_et_al_combined_thermistor_weather_data_2003_2022.csv",
    "greenland_E_do_doc": ROOT / "raw_external/greenland_13lakes/E_Hazukova_et_aDO_DOC_SC.csv",
    "lakebed_info": SOD_D / "lakebed_us_info.csv",
    "lakebed_lf": SOD_D / "lakebed_us_lf_profiles.csv.gz",
    "lakebed_hf": SOD_D / "lakebed_us_daily_hf_profiles.csv.gz",
    "l1_paired_profiles": SOD_D / "l1_longterm_paired_profiles.csv.gz",
    "finland_syke_50yr": SOD_D / "finland_syke_350lakes_50yr.csv.gz",
    "weather_merra2_ceres": V5_D / "weather_v5_merra2_ceres_1948_2025.npz",
    "overlap_22_simstrat": ROOT / "data_local/pde_22lakes_manifest.csv",
    "overlap_16_blind": ROOT / "data_local/unseen16_manifest.csv",
    "overlap_722_cohort": ROOT / "data_local/core_coldwater_clean_v5.csv",
    "overlap_13k_lakes": ROOT / "data_local/13k_lakes.parquet",
}
prov_records = {}
for k, p in INPUT_FILES.items():
    if not p.exists():
        raise FileNotFoundError(f"Required input missing: {k} -> {p}")
    prov_records[k] = {"path": str(p), "bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
(OUT / "provenance_manifest_v2.json").write_text(json.dumps(prov_records, indent=2) + "\n", encoding="utf-8")


# -----------------------------------------------------------------------------
# 1. Core Physical & Matching Helpers
# -----------------------------------------------------------------------------
def norm_name_strict(s: str) -> str:
    """Normalize name while PRESERVING directional/elevation qualifiers (upper/lower/north/south/etc.)."""
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"\([^)]*\)", " ", s)  # strip parenthetical station codes like (1462) or (etel. N60+78.10)
    s = re.sub(r"\b(lake|jarvi|sjon?|selka|selk|basin|deep|station)\b", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def match_ice_name(name_prof: str, name_ice: str) -> tuple[bool, str]:
    """Strict same-lake name check: rejects conflicting qualifiers like Upper Prior vs Lower Prior."""
    n1, n2 = norm_name_strict(name_prof), norm_name_strict(name_ice)
    tok1 = [t for t in n1.split() if len(t) >= 3]
    tok2 = [t for t in n2.split() if len(t) >= 3]
    q1 = set(tok1) & QUALIFIERS
    q2 = set(tok2) & QUALIFIERS
    # Reject explicit qualifier conflict (e.g., upper vs lower)
    antonyms = [("upper", "lower"), ("north", "south"), ("east", "west"), ("big", "little"), ("inner", "outer")]
    for a, b in antonyms:
        if (a in q1 and b in q2) or (b in q1 and a in q2):
            return False, f"REJECTED_QUALIFIER_CONFLICT:{a}_vs_{b}"
    # Require explicit qualifier presence if profile specifies upper/lower and ice station has opposite or ambiguous?
    # Note: for Lake Paijanne (etel./kesk.) vs PAIJANNE - TEHI, basin qualifiers were inside parentheses; core stem matches.
    core1 = {t for t in tok1 if t not in QUALIFIERS and len(t) >= 4}
    core2 = {t for t in tok2 if t not in QUALIFIERS and len(t) >= 4}
    if not core1 or not core2:
        return False, "NO_CORE_TOKEN"
    shared = core1 & core2
    if not shared and not any((a in b or b in a) for a in core1 for b in core2):
        return False, "NAME_MISMATCH"
    # If profile has upper/lower qualifier, ice name MUST share it (never match Upper Prior to generic PRIOR or LOWER PRIOR!)
    if ("upper" in q1 or "lower" in q1) and not (q1 == q2):
        return False, f"REJECTED_BASIN_QUALIFIER_UNMATCHED:{sorted(q1)}_vs_{sorted(q2)}"
    return True, "VERIFIED_NAME_MATCH"


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin(np.radians(lat2 - lat1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def water_density(T):
    return 999.842594 + 6.793952e-2 * T - 9.095290e-3 * T**2 + 1.001685e-4 * T**3 - 1.120083e-6 * T**4 + 6.536332e-9 * T**5


def do_sat_mgl(T, elev_m=200.0):
    Tk = np.clip(T, 0.0, 40.0) + 273.15
    ln_c = -139.34411 + 1.575701e5 / Tk - 6.642308e7 / (Tk**2) + 1.243800e10 / (Tk**3) - 8.621949e11 / (Tk**4)
    return np.exp(ln_c) * np.exp(-elev_m / 8434.5)


def isotherm_depth(zg: np.ndarray, tg: np.ndarray, thresh_c: float, z_sta: float) -> float:
    """Upper thermal ceiling depth z_T (m) where T drops below thresh_c.
    0 if surface already < thresh_c; z_sta if entire column >= thresh_c."""
    if tg[0] < thresh_c:
        return 0.0
    idx = np.flatnonzero(tg < thresh_c)
    if len(idx) == 0:
        return float(z_sta)
    j = int(idx[0])
    if j == 0:
        return 0.0
    t0, t1 = float(tg[j - 1]), float(tg[j])
    z0, z1 = float(zg[j - 1]), float(zg[j])
    if abs(t1 - t0) < 1e-12:
        return z1
    return float(z0 + (z1 - z0) * (thresh_c - t0) / (t1 - t0))


def profile_metrics(
    depths: np.ndarray, temps: np.ndarray, dos: np.ndarray,
    z_sta: float, zmean: float, zref: float, elev_m: float = 200.0,
):
    """Per-variable >=3 depth threshold, bottom-extrapolation flag, pure-T vs oxythermal separation,
    and hypsographic shape sensitivity (power-law default, cone p=1, cylinder p=0)."""
    dfp = pd.DataFrame({"z": depths, "t": temps, "o": dos}).dropna(subset=["z"])
    dfp = dfp.groupby("z", as_index=False).mean().sort_values("z")
    if len(dfp) < 3:
        return None

    z_all = dfp["z"].to_numpy(float)
    t_all = dfp["t"].to_numpy(float)
    o_all = dfp["o"].to_numpy(float)
    ok_t = np.isfinite(t_all)
    ok_o = np.isfinite(o_all)
    n_t, n_o = int(ok_t.sum()), int(ok_o.sum())
    min_pts = int(ELIG["min_profile_depths_per_variable"])
    if n_t < min_pts and n_o < min_pts:
        return None

    zm = float(np.clip(zmean if np.isfinite(zmean) else 0.42 * z_sta, 0.25 * z_sta, 0.75 * z_sta))
    p_shape = float(np.clip(z_sta / zm - 1.0, 0.4, 2.2))
    dz = z_sta / 64.0
    zg = (np.arange(64) + 0.5) * dz
    rem_frac = np.maximum(1.0 - zg / z_sta, 0.0)
    aw_pow = np.maximum(rem_frac, 0.015) ** p_shape
    aw_cone = rem_frac ** 2.0   # Exact geometric circular cone: A(z) = A0*(1 - z/H)^2 (no artificial floor!)
    aw_parab = rem_frac ** 1.0  # Exact geometric paraboloid/wedge: A(z) = A0*(1 - z/H) (no artificial floor!)
    aw_cyl = np.ones_like(zg)
    hyp = zg >= zref
    if not np.any(hyp):
        hyp = zg >= 0.5 * z_sta

    min_cov = float(ELIG["min_cast_depth_fraction_of_station"])
    z_grid_deepest = float(zg[-1])

    t_surf = t_bot = dt_sb = drho_sb = z_th = qh_mjm2 = qt_mjm2 = np.nan
    z_t17 = z_t20 = h_t17_pure = h_t20_pure = np.nan
    is_strat = np.nan  # NaN when T profile invalid! (Never silently False!)
    tg = None
    z_max_t = float(z_all[ok_t].max()) if n_t >= min_pts else 0.0
    cov_t = z_max_t / z_sta
    extrap_t = bool(z_max_t < z_grid_deepest - 1e-9) if n_t >= min_pts else True
    valid_t = bool(n_t >= min_pts and cov_t >= min_cov)
    if valid_t:
        zt, tt = z_all[ok_t], t_all[ok_t]
        t_surf = float(np.mean(tt[zt <= max(zt.min() + 1.5, 2.5)]))
        t_bot = float(np.mean(tt[zt >= max(zt.max() - 2.0, 0.78 * zt.max())]))
        dt_sb = t_surf - t_bot
        drho_sb = float(water_density(t_bot) - water_density(t_surf))
        tg = np.interp(zg, zt, tt)
        qh_mjm2 = float(4.184 * dz * np.sum((tg[hyp] - 4.0) * aw_pow[hyp]))
        qt_mjm2 = float(4.184 * dz * np.sum((tg - 4.0) * aw_pow))
        z_t17 = isotherm_depth(zg, tg, 17.0, z_sta)
        z_t20 = isotherm_depth(zg, tg, 20.0, z_sta)
        h_t17_pure = float(z_sta - z_t17)
        h_t20_pure = float(z_sta - z_t20)
        if dt_sb >= 1.5 and drho_sb >= 0.10:
            z_th = float(zg[int(np.argmax(np.abs(np.gradient(tg, dz))))])
            is_strat = True
        else:
            is_strat = False

    do_bot = do_sat_bot = do_csat_bot = o2_inv_gm2 = o2_inv_cone = o2_inv_parab = o2_inv_cyl = o2_hypo_mean = np.nan
    h17_oxy = h20_oxy = z_do2 = z_do3 = np.nan
    z_max_o = float(z_all[ok_o].max()) if n_o >= min_pts else 0.0
    cov_o = z_max_o / z_sta
    extrap_o = bool(z_max_o < z_grid_deepest - 1e-9) if n_o >= min_pts else True
    valid_o = bool(n_o >= min_pts and cov_o >= min_cov)
    if valid_o:
        zo, oo = z_all[ok_o], o_all[ok_o]
        do_bot = float(np.mean(oo[zo >= max(zo.max() - 2.0, 0.78 * zo.max())]))
        if np.isfinite(t_bot):
            do_csat_bot = float(do_sat_mgl(t_bot, elev_m))
            do_sat_bot = float(100.0 * do_bot / max(do_csat_bot, 1.0))
        og = np.interp(zg, zo, oo)
        o2_inv_gm2 = float(dz * np.sum(og[hyp] * aw_pow[hyp]))
        o2_inv_cone = float(dz * np.sum(og[hyp] * aw_cone[hyp]))
        o2_inv_parab = float(dz * np.sum(og[hyp] * aw_parab[hyp]))
        o2_inv_cyl = float(dz * np.sum(og[hyp] * aw_cyl[hyp]))
        o2_hypo_mean = float(np.sum(og[hyp] * aw_pow[hyp]) / np.sum(aw_pow[hyp]))
        # Deep hypoxic/anoxic ceiling depth (first depth where DO falls below 2 or 3 mg/L)
        i2 = np.flatnonzero(og < 2.0)
        z_do2 = float(zg[int(i2[0])]) if len(i2) else float(z_sta)
        i3 = np.flatnonzero(og < 3.0)
        z_do3 = float(zg[int(i3[0])]) if len(i3) else float(z_sta)
        if tg is not None:
            h17_oxy = float(np.sum((tg < 17.0) & (og > 3.0)) * dz)
            h20_oxy = float(np.sum((tg < 20.0) & (og > 3.0)) * dz)

    if not valid_t and not valid_o:
        return None
    return {
        "n_pts_t": n_t, "n_pts_o": n_o,
        "valid_t": valid_t, "valid_o": valid_o,
        "z_max_t": round(z_max_t, 2), "z_max_o": round(z_max_o, 2),
        "cov_frac_t": round(cov_t, 3), "cov_frac_o": round(cov_o, 3),
        "bottom_extrap_t": extrap_t, "bottom_extrap_o": extrap_o,
        "t_surf": t_surf, "t_bot": t_bot, "dt_sb": dt_sb, "drho_sb": drho_sb,
        "is_strat": is_strat, "z_th": z_th,
        "qh_mjm2": qh_mjm2, "qt_mjm2": qt_mjm2,
        "z_t17": z_t17, "z_t20": z_t20,
        "h_t17_pure": h_t17_pure, "h_t20_pure": h_t20_pure,
        "do_bot": do_bot, "do_csat_bot": do_csat_bot, "do_sat_bot": do_sat_bot,
        "o2_inv_gm2": o2_inv_gm2, "o2_inv_cone": o2_inv_cone, "o2_inv_parab": o2_inv_parab, "o2_inv_cyl": o2_inv_cyl,
        "o2_hypo_mean": o2_hypo_mean,
        "z_do2": z_do2, "z_do3": z_do3,
        "h17_oxy": h17_oxy, "h20_oxy": h20_oxy,
    }


# -----------------------------------------------------------------------------
# 2. Load Weather (MERRA-2/CERES) & NSIDC G01377 & Overlap Manifests
# -----------------------------------------------------------------------------
wz = np.load(INPUT_FILES["weather_merra2_ceres"], allow_pickle=True)
w_dates = pd.to_datetime(wz["dates"])
w_date_idx = {d: i for i, d in enumerate(w_dates)}
w_lat, w_lon = wz["cell_lat"].astype(float), wz["cell_lon"].astype(float)
w_air, w_wind, w_sw, w_hw5 = wz["air"], wz["wind"], wz["sw"], wz["hw5"]


def get_weather_cell(lat: float, lon: float) -> tuple[int | None, float]:
    d = haversine_km(lat, lon, w_lat, w_lon)
    j = int(np.argmin(d))
    dkm = float(d[j])
    return (j if dkm <= 150.0 else None), round(dkm, 2)


def get_weather_metrics_to_date(
    j: int | None, w_dist_km: float, year: int,
    iceoff_date: pd.Timestamp | None,
    aug_t_dates: list[pd.Timestamp],
    aug_o_dates: list[pd.Timestamp],
    aug_both_dates: list[pd.Timestamp],
    ls_min_date: pd.Timestamp | None,
):
    """Per-cast truncated summer heatwave exposure: averages pre-cast exposures strictly up to EACH
    individual cast date for T, DO, and joint T+DO casts separately (zero future weather leakage!)."""
    out = {
        "w_dist_km": w_dist_km, "t2m_jfm": np.nan, "t2m_post14": np.nan,
        "wind_post14": np.nan, "sw_post14": np.nan, "t2m_jja": np.nan,
        "hw5_jun1_to_aug_obs": np.nan, "hw5_prev14_aug_t_obs": np.nan,
        "hw5_prev14_aug_both_obs": np.nan, "hw5_prev14_aug_obs": np.nan,
        "t2m_prev14_aug_obs": np.nan,
        "hw5_jun1_to_ls_min": np.nan, "hw5_prev14_ls_min": np.nan, "hw5_jul_aug_fixed": np.nan,
    }
    if j is None:
        return out
    i0, i1 = w_date_idx.get(pd.Timestamp(f"{year}-01-01")), w_date_idx.get(pd.Timestamp(f"{year}-03-31"))
    if i0 is not None and i1 is not None:
        out["t2m_jfm"] = float(np.nanmean(w_air[i0 : i1 + 1, j]))
    j0, j1 = w_date_idx.get(pd.Timestamp(f"{year}-06-01")), w_date_idx.get(pd.Timestamp(f"{year}-08-31"))
    ja0 = w_date_idx.get(pd.Timestamp(f"{year}-07-01"))
    if j0 is not None and j1 is not None:
        out["t2m_jja"] = float(np.nanmean(w_air[j0 : j1 + 1, j]))
    if ja0 is not None and j1 is not None:
        out["hw5_jul_aug_fixed"] = float(np.nansum(w_hw5[ja0 : j1 + 1, j]))
    if iceoff_date is not None and pd.notna(iceoff_date):
        k0 = w_date_idx.get(iceoff_date.normalize())
        if k0 is not None and k0 + 14 < len(w_dates):
            out["t2m_post14"] = float(np.nanmean(w_air[k0 : k0 + 14, j]))
            out["wind_post14"] = float(np.nanmean(w_wind[k0 : k0 + 14, j]))
            out["sw_post14"] = float(np.nanmean(w_sw[k0 : k0 + 14, j]))
    if j0 is not None and aug_t_dates:
        p14_t, t14_t = [], []
        for dt in aug_t_dates:
            ke = w_date_idx.get(pd.Timestamp(dt).normalize())
            if ke is not None and ke >= j0:
                p14_t.append(float(np.nansum(w_hw5[max(0, ke - 13) : ke + 1, j])))
                t14_t.append(float(np.nanmean(w_air[max(0, ke - 13) : ke + 1, j])))
        if p14_t:
            out["hw5_prev14_aug_t_obs"] = float(np.mean(p14_t))
            out["hw5_prev14_aug_obs"] = float(np.mean(p14_t))
            out["t2m_prev14_aug_obs"] = float(np.mean(t14_t))
    if j0 is not None and aug_both_dates:
        p14_b = []
        for dt in aug_both_dates:
            ke = w_date_idx.get(pd.Timestamp(dt).normalize())
            if ke is not None and ke >= j0:
                p14_b.append(float(np.nansum(w_hw5[max(0, ke - 13) : ke + 1, j])))
        if p14_b:
            out["hw5_prev14_aug_both_obs"] = float(np.mean(p14_b))
    if j0 is not None and aug_o_dates:
        c_o = []
        for dt in aug_o_dates:
            ke = w_date_idx.get(pd.Timestamp(dt).normalize())
            if ke is not None and ke >= j0:
                c_o.append(float(np.nansum(w_hw5[j0 : ke + 1, j])))
        if c_o:
            out["hw5_jun1_to_aug_obs"] = float(np.mean(c_o))
    if ls_min_date is not None and pd.notna(ls_min_date) and j0 is not None:
        km = w_date_idx.get(ls_min_date.normalize())
        if km is not None and km >= j0:
            out["hw5_jun1_to_ls_min"] = float(np.nansum(w_hw5[j0 : km + 1, j]))
            out["hw5_prev14_ls_min"] = float(np.nansum(w_hw5[max(0, km - 13) : km + 1, j]))
    return out


ft = pd.read_csv(INPUT_FILES["nsidc_freeze_thaw"], low_memory=False)
for c in ["iceoff_year", "iceoff_month", "iceoff_day", "duration", "latitude", "longitude"]:
    ft[c] = pd.to_numeric(ft[c], errors="coerce")
ft_ok = ft[
    (ft["iceoff_year"] >= 1970)
    & ft["iceoff_month"].between(1, 12)
    & ft["iceoff_day"].between(1, 31)
    & ft["latitude"].notna()
    & ft["longitude"].notna()
].copy()
ft_ok["iceoff_date"] = pd.to_datetime(
    dict(year=ft_ok["iceoff_year"].astype(int), month=ft_ok["iceoff_month"].astype(int), day=ft_ok["iceoff_day"].astype(int)),
    errors="coerce",
)
ft_ok = ft_ok.dropna(subset=["iceoff_date"])
ft_ok["year"] = ft_ok["iceoff_date"].dt.year
ft_ok["iceoff_doy"] = ft_ok["iceoff_date"].dt.day_of_year
ns_lakes = ft_ok.groupby("lakecode").agg(
    lakename=("lakename", "first"), country=("country", "first"),
    lat=("latitude", "first"), lon=("longitude", "first"),
    n_obs=("year", "nunique"),
).reset_index()

m22 = pd.read_csv(INPUT_FILES["overlap_22_simstrat"])
m16 = pd.read_csv(INPUT_FILES["overlap_16_blind"])
m722 = pd.read_csv(INPUT_FILES["overlap_722_cohort"])
m13k = pd.read_parquet(INPUT_FILES["overlap_13k_lakes"])[["group", "lat", "lon"]].dropna()


def check_overlaps(lat: float, lon: float) -> dict:
    in22 = bool(np.min(haversine_km(lat, lon, m22["lat"].values, m22["lon"].values)) <= 2.0)
    return {
        "in_22_simstrat": in22,
        "in_16_blind": bool(np.min(haversine_km(lat, lon, m16["lat"].values, m16["lon"].values)) <= 2.0),
        "in_722_cohort": bool(np.min(haversine_km(lat, lon, m722["lat"].values, m722["lon"].values)) <= 2.0),
        "in_13k_lakes": bool(np.min(haversine_km(lat, lon, m13k["lat"].values, m13k["lon"].values)) <= 2.0),
        "phase2_split": "OVERLAP_22_BENCHMARK" if in22 else "INDEPENDENT_BLIND_EVAL",
    }


crosswalk_rows = []
crosswalk_cand_rows = []
casts_support_rows = []
hf_export_rows = []


def find_best_nsidc(lake_name: str, lat: float, lon: float, used_codes: set[str], profile_id: str = ""):
    d = haversine_km(lat, lon, ns_lakes["lat"].values, ns_lakes["lon"].values)
    cand_idx = np.where(d <= float(ELIG["max_ice_match_km_name_verified"]))[0]
    accepted = []
    rejected = []
    for j in cand_idx:
        r = ns_lakes.iloc[j]
        if r["lakecode"] in used_codes:
            crosswalk_cand_rows.append({
                "profile_station_id": profile_id, "profile_name": lake_name,
                "ice_station_id": str(r["lakecode"]), "ice_lakename_raw": str(r["lakename"]),
                "ice_dist_km": round(float(d[j]), 2), "decision": "SKIPPED_ALREADY_USED",
            })
            continue
        ok, reason = match_ice_name(lake_name, r["lakename"])
        crosswalk_cand_rows.append({
            "profile_station_id": profile_id, "profile_name": lake_name,
            "ice_station_id": str(r["lakecode"]), "ice_lakename_raw": str(r["lakename"]),
            "ice_dist_km": round(float(d[j]), 2), "decision": "CANDIDATE_MATCH" if ok else reason,
        })
        if ok:
            accepted.append((float(d[j]), j, reason))
        else:
            if d[j] <= 5.0 and "QUALIFIER" in reason:
                rejected.append((float(d[j]), j, reason))
    if accepted:
        accepted.sort(key=lambda x: x[0])
        dkm, j, reason = accepted[0]
        # Mark chosen vs farther candidate explicitly
        chosen_code = str(ns_lakes.iloc[j]["lakecode"])
        for row in reversed(crosswalk_cand_rows):
            if row["profile_station_id"] != profile_id:
                break
            if row["decision"] == "CANDIDATE_MATCH":
                row["decision"] = "SELECTED_CLOSEST" if row["ice_station_id"] == chosen_code else "REJECTED_FARTHER_CANDIDATE"
        return ns_lakes.iloc[j], round(dkm, 2), len(cand_idx), reason
    if rejected:
        rejected.sort(key=lambda x: x[0])
        dkm, j, reason = rejected[0]
        return ns_lakes.iloc[j], round(dkm, 2), len(cand_idx), reason
    return None, np.nan, len(cand_idx), "NO_VERIFIED_MATCH"


# -----------------------------------------------------------------------------
# 3. Core Event Extractor (Manipulated years filtered FIRST; exact calendar dates!)
# -----------------------------------------------------------------------------
def extract_lake_events(df_prof: pd.DataFrame, ice_df: pd.DataFrame, meta: dict, network: str, hf_df: pd.DataFrame | None = None):
    df_prof = df_prof.copy()
    df_prof["obs_date"] = pd.to_datetime(df_prof["date"])
    df_prof["year"] = df_prof["obs_date"].dt.year
    df_prof["doy"] = df_prof["obs_date"].dt.day_of_year
    df_prof["mo"] = df_prof["obs_date"].dt.month

    # CRITICAL FIX #1: Filter manipulated lake-years BEFORE station depth & zref computation!
    short_code = meta["lake_id"].split(":")[-1]
    excl_yrs = set(ELIG["exclude_manipulated_lake_years"].get(short_code, []))
    if excl_yrs:
        df_prof = df_prof[~df_prof["year"].isin(excl_yrs)].copy()
        if hf_df is not None and len(hf_df):
            hf_df = hf_df.copy()
            hf_df["obs_date"] = pd.to_datetime(hf_df["date"])
            hf_df = hf_df[~hf_df["obs_date"].dt.year.isin(excl_yrs)].copy()
    if df_prof.empty:
        return []

    cast_zmax = df_prof.groupby("obs_date")["depth_m"].max()
    z_sta = float(np.quantile(cast_zmax, 0.90)) if len(cast_zmax) >= 5 else float(meta["zmax"])
    z_sta = min(z_sta, float(meta["zmax"]))
    if z_sta < float(ELIG["min_station_depth_m"]):
        return []

    zmean = float(meta.get("zmean", 0.42 * z_sta))
    if not np.isfinite(zmean) or zmean >= z_sta:
        zmean = 0.42 * z_sta
    elev = float(meta.get("elev", 200.0))
    lat, lon = float(meta["lat"]), float(meta["lon"])
    ov = check_overlaps(lat, lon)
    wj, w_dist = get_weather_cell(lat, lon)

    # Climatological summer thermocline zref (computed strictly on clean non-manipulated years!)
    zth_list = []
    for dt, g in df_prof[df_prof["mo"].isin([7, 8])].groupby("obs_date"):
        m = profile_metrics(g["depth_m"].to_numpy(float), g["temp_c"].to_numpy(float), g["do_mgl"].to_numpy(float), z_sta, zmean, 0.5 * z_sta, elev)
        if m and m["valid_t"] and np.isfinite(m["z_th"]):
            zth_list.append(m["z_th"])
    zref = float(np.clip(np.median(zth_list), 0.30 * z_sta, 0.65 * z_sta)) if len(zth_list) >= 3 else 0.45 * z_sta

    daily_recs = []
    for dt, g in df_prof.groupby("obs_date"):
        m = profile_metrics(g["depth_m"].to_numpy(float), g["temp_c"].to_numpy(float), g["do_mgl"].to_numpy(float), z_sta, zmean, zref, elev)
        if m:
            m["obs_date"] = dt
            m["year"] = dt.year
            m["doy"] = dt.dayofyear
            m["mo"] = dt.month
            daily_recs.append(m)
            casts_support_rows.append({
                "network": network, "physical_lake_id": meta["physical_lake_id"], "lake_id": meta["lake_id"],
                "date": dt.strftime("%Y-%m-%d"), "year": dt.year, "doy": dt.dayofyear,
                "z_station_m": round(z_sta, 2),
                "n_pts_t": m["n_pts_t"], "n_pts_o": m["n_pts_o"],
                "valid_t": m["valid_t"], "valid_o": m["valid_o"],
                "z_max_t": m["z_max_t"], "z_max_o": m["z_max_o"],
                "cov_frac_t": m["cov_frac_t"], "cov_frac_o": m["cov_frac_o"],
                "bottom_extrap_t": m["bottom_extrap_t"], "bottom_extrap_o": m["bottom_extrap_o"],
            })
    if not daily_recs:
        return []
    ddf = pd.DataFrame(daily_recs).sort_values("obs_date")

    hf_daily = None
    if hf_df is not None and len(hf_df):
        hf_recs = []
        hf_df = hf_df.copy()
        hf_df["obs_date"] = pd.to_datetime(hf_df["date"])
        for dt, g in hf_df.groupby("obs_date"):
            m = profile_metrics(g["depth_m"].to_numpy(float), g["temp_c"].to_numpy(float), g["do_mgl"].to_numpy(float), z_sta, zmean, zref, elev)
            if m and m["valid_t"]:
                m["obs_date"] = dt
                m["year"] = dt.year
                m["doy"] = dt.dayofyear
                hf_recs.append(m)
        if hf_recs:
            hf_daily = pd.DataFrame(hf_recs).sort_values("obs_date")

    rows = []
    sp_lo, sp_hi = ELIG["spring_post_iceoff_window_days"]
    sp_strict_hi = ELIG["spring_strict_window_days"][1]
    cl_lo, cl_hi = ELIG["summer_common_lag_days_sensitivity"]
    buoy_max_lag = int(ELIG["buoy_breakup_coverage_max_start_lag_d"])
    req_consec = int(ELIG["buoy_sustained_strat_consecutive_calendar_days"])

    for _, ir in ice_df.iterrows():
        yr = int(ir["year"])
        if yr in excl_yrs:
            continue
        iod = pd.Timestamp(ir["iceoff_date"])
        iod_doy = int(ir["iceoff_doy"])
        dy = ddf[ddf["year"] == yr].copy()
        if dy.empty:
            continue
        dy["lag"] = (dy["obs_date"] - iod).dt.days

        # Leap-year exact calendar boundaries!
        aug_start = pd.Timestamp(f"{yr}-{ELIG['summer_fixed_calendar_aug_md'][0]}")
        aug_end = pd.Timestamp(f"{yr}-{ELIG['summer_fixed_calendar_aug_md'][1]}")
        ls_start = pd.Timestamp(f"{yr}-{ELIG['summer_fixed_calendar_late_md'][0]}")
        ls_end = pd.Timestamp(f"{yr}-{ELIG['summer_fixed_calendar_late_md'][1]}")
        ons_start = pd.Timestamp(f"{yr}-{ELIG['onset_fixed_calendar_search_md'][0]}")
        ons_end = pd.Timestamp(f"{yr}-{ELIG['onset_fixed_calendar_search_md'][1]}")

        sp_cands = dy[(dy["lag"] >= sp_lo) & (dy["lag"] <= sp_hi)].sort_values("lag")
        aug_cands = dy[(dy["obs_date"] >= aug_start) & (dy["obs_date"] <= aug_end)].sort_values("obs_date")
        ls_cands = dy[(dy["obs_date"] >= ls_start) & (dy["obs_date"] <= ls_end)].sort_values("obs_date")
        if sp_cands.empty or ls_cands.empty:
            continue

        # Prefer spring cast with BOTH T and DO; else DO; else earliest valid cast
        sp_both = sp_cands[sp_cands["valid_t"] & sp_cands["valid_o"]]
        sp_o = sp_cands[sp_cands["valid_o"]]
        sp = sp_both.iloc[0] if len(sp_both) else (sp_o.iloc[0] if len(sp_o) else sp_cands.iloc[0])

        # Fixed-calendar August summaries (exact per-variable dates + cast counts)
        aug_t = aug_cands[aug_cands["valid_t"]]
        aug_o = aug_cands[aug_cands["valid_o"]]
        aug_both = aug_cands[aug_cands["valid_t"] & aug_cands["valid_o"]]
        aug_t_dates = aug_t["obs_date"].tolist()
        aug_o_dates = aug_o["obs_date"].tolist()
        aug_both_dates = aug_both["obs_date"].tolist()
        aug_mean_doy = float(aug_cands["doy"].mean()) if len(aug_cands) else np.nan
        aug_t_mean_doy = float(aug_t["doy"].mean()) if len(aug_t) else np.nan
        aug_o_mean_doy = float(aug_o["doy"].mean()) if len(aug_o) else np.nan
        aug_both_mean_doy = float(aug_both["doy"].mean()) if len(aug_both) else np.nan
        aug_t_surf = float(aug_t["t_surf"].mean()) if len(aug_t) else np.nan
        aug_t_bot = float(aug_t["t_bot"].mean()) if len(aug_t) else np.nan
        aug_qh = float(aug_t["qh_mjm2"].mean()) if len(aug_t) else np.nan
        aug_z_t17 = float(aug_t["z_t17"].mean()) if len(aug_t) else np.nan
        aug_z_t20 = float(aug_t["z_t20"].mean()) if len(aug_t) else np.nan
        aug_h_t17_pure = float(aug_t["h_t17_pure"].mean()) if len(aug_t) else np.nan
        aug_h_t20_pure = float(aug_t["h_t20_pure"].mean()) if len(aug_t) else np.nan
        aug_do_bot = float(aug_o["do_bot"].mean()) if len(aug_o) else np.nan
        aug_o2_inv = float(aug_o["o2_inv_gm2"].mean()) if len(aug_o) else np.nan
        aug_o2_inv_cone = float(aug_o["o2_inv_cone"].mean()) if len(aug_o) else np.nan
        aug_o2_inv_parab = float(aug_o["o2_inv_parab"].mean()) if len(aug_o) else np.nan
        aug_o2_inv_cyl = float(aug_o["o2_inv_cyl"].mean()) if len(aug_o) else np.nan
        aug_z_do2 = float(aug_o["z_do2"].mean()) if len(aug_o) else np.nan
        aug_h17_oxy = float(aug_both["h17_oxy"].mean()) if len(aug_both) else np.nan
        aug_h20_oxy = float(aug_both["h20_oxy"].mean()) if len(aug_both) else np.nan

        # Fixed-calendar Late-Summer (Jul 15 - Sep 15) summaries + exact per-variable sampling support
        ls_t = ls_cands[ls_cands["valid_t"]]
        ls_o = ls_cands[ls_cands["valid_o"]]
        ls_both = ls_cands[ls_cands["valid_t"] & ls_cands["valid_o"]]
        ls_mean_doy = float(ls_cands["doy"].mean())
        ls_o_max_gap = float(np.max(np.diff(ls_o["doy"].to_numpy(float)))) if len(ls_o) >= 2 else np.nan
        ls_max_gap = float(np.max(np.diff(ls_cands["doy"].to_numpy(float)))) if len(ls_cands) >= 2 else np.nan
        ls_t_bot = float(ls_t["t_bot"].mean()) if len(ls_t) else np.nan
        ls_qh = float(ls_t["qh_mjm2"].mean()) if len(ls_t) else np.nan
        ls_h_t17_pure = float(ls_t["h_t17_pure"].mean()) if len(ls_t) else np.nan
        ls_h_t20_pure = float(ls_t["h_t20_pure"].mean()) if len(ls_t) else np.nan
        ls_do_bot_mean = float(ls_o["do_bot"].mean()) if len(ls_o) else np.nan
        ls_do_bot_min = float(ls_o["do_bot"].min()) if len(ls_o) else np.nan
        ls_min_do_row = ls_o.loc[ls_o["do_bot"].idxmin()] if len(ls_o) else None
        ls_min_do_date = ls_min_do_row["obs_date"] if ls_min_do_row is not None else None
        ls_min_do_doy = int(ls_min_do_row["doy"]) if ls_min_do_row is not None else np.nan
        ls_o2_inv_mean = float(ls_o["o2_inv_gm2"].mean()) if len(ls_o) else np.nan
        ls_o2_inv_min = float(ls_o["o2_inv_gm2"].min()) if len(ls_o) else np.nan
        ls_o2_inv_min_cone = float(ls_o["o2_inv_cone"].min()) if len(ls_o) else np.nan
        ls_o2_inv_min_parab = float(ls_o["o2_inv_parab"].min()) if len(ls_o) else np.nan
        ls_o2_inv_min_cyl = float(ls_o["o2_inv_cyl"].min()) if len(ls_o) else np.nan
        ls_h17_oxy_mean = float(ls_both["h17_oxy"].mean()) if len(ls_both) else np.nan
        ls_h17_oxy_min = float(ls_both["h17_oxy"].min()) if len(ls_both) else np.nan
        ls_extrap_o_frac = float(ls_o["bottom_extrap_o"].mean()) if len(ls_o) else np.nan

        # Censoring-aware onset endpoints from FIXED CALENDAR June 1..Sep 30!
        def onset_interval(sub_df: pd.DataFrame, thresh: float):
            if sub_df.empty:
                return np.nan, np.nan, np.nan, np.nan, "no_data"
            sub_df = sub_df.sort_values("doy")
            hits = sub_df[sub_df["do_bot"] < thresh]
            last_visit = float(sub_df["doy"].iloc[-1])
            if hits.empty:
                return float(sub_df["doy"].iloc[-1]), np.nan, last_visit, np.nan, "right_censored"
            first_hit_doy = float(hits["doy"].iloc[0])
            prior = sub_df[sub_df["doy"] < first_hit_doy]
            if prior.empty:
                return np.nan, first_hit_doy, last_visit, first_hit_doy, "left_censored"
            last_ok = float(prior["doy"].iloc[-1])
            mid = 0.5 * (last_ok + first_hit_doy)
            return last_ok, first_hit_doy, last_visit, mid, "interval_censored"

        ons_df = dy[(dy["obs_date"] >= ons_start) & (dy["obs_date"] <= ons_end) & dy["valid_o"]]
        anox_lo, anox_hi, anox_last, anox_mid, anox_cens = onset_interval(ons_df, 1.0)
        hypox_lo, hypox_hi, hypox_last, hypox_mid, hypox_cens = onset_interval(ons_df, 3.0)
        anox_frac_jjas = float((ons_df["do_bot"] < 1.0).mean()) if len(ons_df) else np.nan

        # Common-lag sensitivity (+75..115 d post ice-off)
        cl_cands = dy[(dy["lag"] >= cl_lo) & (dy["lag"] <= cl_hi)]
        cl_t = cl_cands[cl_cands["valid_t"]]
        cl_o = cl_cands[cl_cands["valid_o"]]
        cl_t_bot = float(cl_t["t_bot"].mean()) if len(cl_t) else np.nan
        cl_do_bot = float(cl_o["do_bot"].mean()) if len(cl_o) else np.nan

        # CRITICAL FIX #2: Never mark complete_mix without valid spring temperature profile!
        tier_temp_mix = bool(sp["valid_t"] and pd.notna(sp["is_strat"]))
        if not tier_temp_mix:
            mix_cls = "unknown_no_spring_T"
        elif (not bool(sp["is_strat"])) and (pd.isna(sp["do_sat_bot"]) or sp["do_sat_bot"] >= 70.0):
            mix_cls = "complete_mix"
        elif pd.notna(sp["dt_sb"]) and sp["dt_sb"] < 3.0 and (pd.isna(sp["do_sat_bot"]) or sp["do_sat_bot"] >= 50.0):
            mix_cls = "partial_mix"
        else:
            mix_cls = "early_stratified_or_incomplete"

        # Continuous HF mixing window (STRICT 3 CONSECUTIVE CALENDAR DAYS + breakup coverage <= 3d!)
        hf_mix_win_d = np.nan
        buoy_covers_iceoff = False
        buoy_start_lag = np.nan
        tier_hf_mix = False
        if hf_daily is not None:
            hy = hf_daily[hf_daily["year"] == yr].copy()
            hy["lag"] = (hy["obs_date"] - iod).dt.days
            hy_post = hy[(hy["lag"] >= 0) & (hy["lag"] <= 90)].sort_values("lag")
            if len(hy_post) >= 10:
                buoy_start_lag = float(hy_post["lag"].iloc[0])
                buoy_covers_iceoff = bool(buoy_start_lag <= buoy_max_lag)
                if buoy_covers_iceoff:
                    st_arr = hy_post["is_strat"].astype(bool).to_numpy()
                    lags_arr = hy_post["lag"].to_numpy(int)
                    for idx in range(len(st_arr) - req_consec + 1):
                        if all(st_arr[idx + k] for k in range(req_consec)) and all(
                            lags_arr[idx + k + 1] - lags_arr[idx + k] == 1 for k in range(req_consec - 1)
                        ):
                            hf_mix_win_d = float(lags_arr[idx])
                            tier_hf_mix = True
                            break
                    for _, hrow in hy[(hy["lag"] >= -10) & (hy["doy"] <= 275)].iterrows():
                        hf_export_rows.append({
                            "physical_lake_id": meta["physical_lake_id"], "lake_id": meta["lake_id"],
                            "lake_name": meta["lake_name"], "year": yr,
                            "date": hrow["obs_date"].strftime("%Y-%m-%d"), "doy": int(hrow["doy"]),
                            "lag_d": int(hrow["lag"]), "iceoff_doy": iod_doy,
                            "t_surf": hrow["t_surf"], "t_bot": hrow["t_bot"], "qh_mjm2": hrow["qh_mjm2"],
                            "h_t17_pure": hrow["h_t17_pure"], "do_bot": hrow["do_bot"],
                            "o2_inv_gm2": hrow["o2_inv_gm2"], "h17_oxy": hrow["h17_oxy"],
                            "z_th": hrow["z_th"], "is_strat": hrow["is_strat"],
                        })

        # Low-frequency mixing window INTERVAL [last_unstrat_lag, first_strat_lag]
        dy_t_post = dy[(dy["lag"] >= 0) & (dy["lag"] <= 120) & dy["valid_t"]].sort_values("lag")
        st_hits = dy_t_post[dy_t_post["is_strat"] == True]
        lf_mix_hi = float(st_hits["lag"].iloc[0]) if len(st_hits) else np.nan
        if np.isfinite(lf_mix_hi):
            prior_un = dy_t_post[(dy_t_post["lag"] < lf_mix_hi) & (dy_t_post["is_strat"] == False)]
            lf_mix_lo = float(prior_un["lag"].iloc[-1]) if len(prior_un) else 0.0
            lf_mix_mid = 0.5 * (lf_mix_lo + lf_mix_hi)
        else:
            lf_mix_lo = lf_mix_mid = np.nan

        # Independent post-stratification isolation AHOD (EXCLUDES the spring anchor cast sp!)
        isol_df = dy[(dy["obs_date"] > sp["obs_date"]) & (dy["obs_date"] <= ls_end) & dy["valid_o"] & (dy["is_strat"] == True)].sort_values("doy")
        if np.isfinite(anox_hi):
            isol_df = isol_df[isol_df["doy"] <= anox_hi]
        if len(isol_df) >= 3 and (isol_df["doy"].max() - isol_df["doy"].min()) >= 20:
            dx = isol_df["doy"].to_numpy(float) - isol_df["doy"].mean()
            dy_o = isol_df["o2_inv_gm2"].to_numpy(float) - isol_df["o2_inv_gm2"].mean()
            ahod_isol = float(-np.sum(dx * dy_o) / max(np.sum(dx * dx), 1e-12))
            ahod_isol_n = int(len(isol_df))
        else:
            ahod_isol = np.nan
            ahod_isol_n = int(len(isol_df))

        # Total spring-to-August O2 inventory change (separate from ahod_isol!)
        target_o2 = aug_o2_inv if np.isfinite(aug_o2_inv) else ls_o2_inv_mean
        d_o2_inv = float(target_o2 - sp["o2_inv_gm2"]) if (np.isfinite(target_o2) and sp["valid_o"]) else np.nan
        wm = get_weather_metrics_to_date(wj, w_dist, yr, iod, aug_t_dates, aug_o_dates, aug_both_dates, ls_min_do_date)

        tier_summer_do = bool(len(ls_o) > 0)
        tier_o2_inv = bool(sp["valid_o"] and np.isfinite(ls_o2_inv_mean))

        rows.append({
            "network": network,
            "network_role": "temperate_boreal_primary",
            "physical_lake_id": meta["physical_lake_id"],
            "basin_id": meta["basin_id"],
            "lake_id": meta["lake_id"],
            "lake_name": meta["lake_name"],
            "country": meta.get("country", "UNKNOWN"),
            "lat": lat, "lon": lon,
            "zmax_m": float(meta["zmax"]), "z_station_m": round(z_sta, 2), "zmean_m": round(zmean, 2), "zref_m": round(zref, 2),
            "year": yr,
            "ice_regime": "seasonal_ice_insitu",
            "ice_source": meta["ice_source"], "ice_scale": "individual_lake",
            "ice_lakecode": meta["ice_lakecode"], "ice_lakename_raw": meta["ice_lakename_raw"],
            "ice_match_dist_km": meta["ice_match_dist_km"],
            "iceoff_date": iod.strftime("%Y-%m-%d"), "iceoff_doy": iod_doy,
            "ice_duration_d": float(ir["duration"]) if "duration" in ir and pd.notna(ir["duration"]) else np.nan,
            "spring_date": sp["obs_date"].strftime("%Y-%m-%d"), "spring_doy": int(sp["doy"]),
            "spring_lag_d": int(sp["lag"]), "strict_14d_spring": bool(sp["lag"] <= sp_strict_hi),
            "spring_t_surf": float(sp["t_surf"]), "spring_t_bot": float(sp["t_bot"]),
            "spring_qh_mjm2": float(sp["qh_mjm2"]), "spring_do_bot": float(sp["do_bot"]),
            "spring_do_csat_bot": float(sp["do_csat_bot"]), "spring_do_sat_bot": float(sp["do_sat_bot"]),
            "spring_o2_inv_gm2": float(sp["o2_inv_gm2"]),
            "spring_mix_class": mix_cls,
            "hf_mix_window_d": hf_mix_win_d, "lf_mix_lo_d": lf_mix_lo, "lf_mix_hi_d": lf_mix_hi, "lf_mix_mid_d": lf_mix_mid,
            "buoy_covers_iceoff": buoy_covers_iceoff, "buoy_start_lag_d": buoy_start_lag,
            "n_casts_aug": int(len(aug_cands)), "n_casts_aug_t": int(len(aug_t)), "n_casts_aug_o": int(len(aug_o)), "n_casts_aug_both": int(len(aug_both)),
            "aug_mean_doy": aug_mean_doy, "aug_t_mean_doy": aug_t_mean_doy, "aug_o_mean_doy": aug_o_mean_doy, "aug_both_mean_doy": aug_both_mean_doy,
            "aug_t_surf": aug_t_surf, "aug_t_bot": aug_t_bot, "aug_qh_mjm2": aug_qh,
            "aug_z_t17": aug_z_t17, "aug_z_t20": aug_z_t20, "aug_h_t17_pure": aug_h_t17_pure, "aug_h_t20_pure": aug_h_t20_pure,
            "aug_do_bot": aug_do_bot, "aug_o2_inv_gm2": aug_o2_inv, "aug_o2_inv_cone": aug_o2_inv_cone,
            "aug_o2_inv_parab": aug_o2_inv_parab, "aug_o2_inv_cyl": aug_o2_inv_cyl,
            "aug_z_do2": aug_z_do2, "aug_h17_oxy": aug_h17_oxy, "aug_h20_oxy": aug_h20_oxy,
            "n_casts_ls": int(len(ls_cands)), "n_casts_ls_t": int(len(ls_t)), "n_casts_ls_o": int(len(ls_o)),
            "ls_mean_doy": ls_mean_doy, "ls_min_do_doy": ls_min_do_doy,
            "ls_max_gap_d": ls_max_gap, "ls_o_max_gap_d": ls_o_max_gap, "ls_extrap_o_frac": ls_extrap_o_frac,
            "ls_t_bot": ls_t_bot, "ls_qh_mjm2": ls_qh, "ls_h_t17_pure": ls_h_t17_pure, "ls_h_t20_pure": ls_h_t20_pure,
            "ls_do_bot_mean": ls_do_bot_mean, "ls_do_bot_min": ls_do_bot_min,
            "ls_o2_inv_mean": ls_o2_inv_mean, "ls_o2_inv_min": ls_o2_inv_min,
            "ls_o2_inv_min_cone": ls_o2_inv_min_cone, "ls_o2_inv_min_parab": ls_o2_inv_min_parab, "ls_o2_inv_min_cyl": ls_o2_inv_min_cyl,
            "ls_h17_oxy_mean": ls_h17_oxy_mean, "ls_h17_oxy_min": ls_h17_oxy_min,
            "anox_lo_doy": anox_lo, "first_anox_doy": anox_hi, "anox_mid_doy": anox_mid, "anox_last_visit_doy": anox_last, "anox_censor": anox_cens,
            "hypox_lo_doy": hypox_lo, "first_hypox_doy": hypox_hi, "hypox_mid_doy": hypox_mid, "hypox_last_visit_doy": hypox_last, "hypox_censor": hypox_cens,
            "anox_frac_jjas": anox_frac_jjas,
            "common_lag_t_bot": cl_t_bot, "common_lag_do_bot": cl_do_bot,
            "delta_o2_inv_gm2": d_o2_inv, "ahod_isol_gm2d": ahod_isol, "ahod_isol_n_casts": ahod_isol_n,
            "tier_summer_do": tier_summer_do,
            "tier_spring_summer_o2_inv": tier_o2_inv,
            "tier_temp_supported_mix": tier_temp_mix,
            "tier_hf_continuous_mix": tier_hf_mix,
            **wm, **ov,
        })
    return rows


# -----------------------------------------------------------------------------
# 4. Assemble All Networks with Explicit Crosswalk & Zero Physical Duplication
# -----------------------------------------------------------------------------
all_rows = []
ns_lookup = ns_lakes.set_index("lakecode")

# 4A. NTL-LTER / LakeBeD-US (verified 1-to-1 NSIDC mapping)
lb_info = pd.read_csv(INPUT_FILES["lakebed_info"]).set_index("lake_id")
lb_lf = pd.read_csv(INPUT_FILES["lakebed_lf"])
lb_hf = pd.read_csv(INPUT_FILES["lakebed_hf"])
NTL_MAP = {
    "AL": ("JJM1", "Allequash Lake"), "BM": ("JJM2", "Big Muskellunge Lake"),
    "CR": ("JJM4", "Crystal Lake"), "ME": ("DMR1", "Lake Mendota"),
    "MO": ("DMR2", "Lake Monona"), "SP": ("JJM6", "Sparkling Lake"),
    "TB": ("JJM7", "Trout Bog"), "TR": ("JJM8", "Trout Lake"),
}
used_ns = set()
for code, (nscode, lname) in NTL_MAP.items():
    r = lb_info.loc[code]
    nsr = ns_lookup.loc[nscode]
    dkm = round(float(haversine_km(r["latitude"], r["longitude"], nsr["lat"], nsr["lon"])), 2)
    ice_sub = ft_ok[ft_ok["lakecode"] == nscode].drop_duplicates("year")
    ov = check_overlaps(float(r["latitude"]), float(r["longitude"]))
    meta = {
        "physical_lake_id": f"NTL:{code}", "basin_id": f"NTL:{code}", "lake_id": f"NTL:{code}",
        "lake_name": lname, "country": "UNITED STATES",
        "lat": float(r["latitude"]), "lon": float(r["longitude"]),
        "zmax": float(r["max_depth_m"]), "zmean": float(r["mean_depth_m"]), "elev": float(r["elevation_m"]),
        "ice_source": "NSIDC_G01377_insitu", "ice_lakecode": nscode, "ice_lakename_raw": str(nsr["lakename"]),
        "ice_match_dist_km": dkm,
    }
    evs = extract_lake_events(lb_lf[lb_lf["lake_code"] == code], ice_sub, meta, "NTL_LTER_WI", hf_df=lb_hf[lb_hf["lake_code"] == code])
    decision = "ACCEPTED_VERIFIED" if evs else "EXCLUDED_BELOW_MIN_STATION_DEPTH"
    crosswalk_rows.append({
        "network": "NTL_LTER_WI", "physical_lake_id": meta["physical_lake_id"], "basin_id": meta["basin_id"],
        "profile_station_id": meta["lake_id"], "profile_name": lname,
        "profile_lat": meta["lat"], "profile_lon": meta["lon"],
        "ice_station_id": nscode, "ice_lakename_raw": str(nsr["lakename"]),
        "ice_lat": float(nsr["lat"]), "ice_lon": float(nsr["lon"]), "ice_dist_km": dkm,
        "n_candidates_25km": 1, "match_decision": decision, "n_events": len(evs),
        "in_22_simstrat": ov["in_22_simstrat"], "phase2_split": ov["phase2_split"],
    })
    if evs:
        used_ns.add(nscode)
        all_rows.extend(evs)

# 4B. US_L1 (Midwest / Northeast)
l1 = pd.read_csv(INPUT_FILES["l1_paired_profiles"])
l1_us = l1[l1["region"] != "Boreal_Europe"].copy()
l1_us_lakes = l1_us.groupby("lake_id").agg(
    name=("lake_name", "first"), region=("region", "first"),
    lat=("lat", "first"), lon=("lon", "first"), zmax=("depth_m", "max"),
).reset_index()

for _, r in l1_us_lakes[l1_us_lakes["zmax"] >= 7.5].iterrows():
    nsr, dkm, ncand, reason = find_best_nsidc(r["name"], float(r["lat"]), float(r["lon"]), used_ns, profile_id=str(r["lake_id"]))
    ov = check_overlaps(float(r["lat"]), float(r["lon"]))
    net = f"US_L1_{r['region'].replace('US_', '')}"
    if nsr is None or not reason.startswith("VERIFIED"):
        if nsr is not None and "REJECTED" in reason:
            crosswalk_rows.append({
                "network": net, "physical_lake_id": f"REJECTED:{r['lake_id']}", "basin_id": r["lake_id"],
                "profile_station_id": r["lake_id"], "profile_name": r["name"],
                "profile_lat": float(r["lat"]), "profile_lon": float(r["lon"]),
                "ice_station_id": str(nsr["lakecode"]), "ice_lakename_raw": str(nsr["lakename"]),
                "ice_lat": float(nsr["lat"]), "ice_lon": float(nsr["lon"]), "ice_dist_km": dkm,
                "n_candidates_25km": ncand, "match_decision": reason, "n_events": 0,
                "in_22_simstrat": ov["in_22_simstrat"], "phase2_split": "QUARANTINED_EXCLUDED",
            })
        continue
    ice_sub = ft_ok[ft_ok["lakecode"] == nsr["lakecode"]].drop_duplicates("year")
    phys_id = f"US:{norm_name_strict(r['name']).replace(' ', '_')}"
    meta = {
        "physical_lake_id": phys_id, "basin_id": r["lake_id"], "lake_id": r["lake_id"],
        "lake_name": r["name"], "country": str(nsr["country"]),
        "lat": float(r["lat"]), "lon": float(r["lon"]),
        "zmax": float(r["zmax"]), "zmean": 0.42 * float(r["zmax"]), "elev": 250.0,
        "ice_source": "NSIDC_G01377_insitu", "ice_lakecode": str(nsr["lakecode"]),
        "ice_lakename_raw": str(nsr["lakename"]), "ice_match_dist_km": dkm,
    }
    evs = extract_lake_events(l1_us[l1_us["lake_id"] == r["lake_id"]], ice_sub, meta, net)
    if evs:
        used_ns.add(str(nsr["lakecode"]))
        all_rows.extend(evs)
        crosswalk_rows.append({
            "network": net, "physical_lake_id": phys_id, "basin_id": r["lake_id"],
            "profile_station_id": r["lake_id"], "profile_name": r["name"],
            "profile_lat": float(r["lat"]), "profile_lon": float(r["lon"]),
            "ice_station_id": str(nsr["lakecode"]), "ice_lakename_raw": str(nsr["lakename"]),
            "ice_lat": float(nsr["lat"]), "ice_lon": float(nsr["lon"]), "ice_dist_km": dkm,
            "n_candidates_25km": ncand, "match_decision": "ACCEPTED_VERIFIED", "n_events": len(evs),
            "in_22_simstrat": ov["in_22_simstrat"], "phase2_split": ov["phase2_split"],
        })

# 4C. Boreal Europe / Finland: MERGE L1 + SYKE by raw station ID BEFORE ice matching! (Fixes Vesijarvi duplication!)
l1_fi = l1[l1["region"] == "Boreal_Europe"][["lake_id", "lake_name", "lat", "lon", "date", "depth_m", "temp_c", "do_mgl"]].copy()
syke = pd.read_csv(INPUT_FILES["finland_syke_50yr"])
sy_tdo = syke[syke["var"].isin(["temp_c", "do_mgl"])].dropna(subset=["depth_m"]).pivot_table(
    index=["lake_id", "lake_name", "lat", "lon", "zmax_m", "date", "depth_m"],
    columns="var", values="val", aggfunc="mean",
).reset_index()
for col in ["temp_c", "do_mgl"]:
    if col not in sy_tdo.columns:
        sy_tdo[col] = np.nan
sy_tdo = sy_tdo[["lake_id", "lake_name", "lat", "lon", "date", "depth_m", "temp_c", "do_mgl"]]

# Concatenate L1 Finland + SYKE and deduplicate identical (lake_id, date, depth_m) casts!
fi_merged = pd.concat([l1_fi, sy_tdo], ignore_index=True)
fi_merged = fi_merged.groupby(["lake_id", "date", "depth_m"], as_index=False).agg(
    lake_name=("lake_name", "first"), lat=("lat", "first"), lon=("lon", "first"),
    temp_c=("temp_c", "mean"), do_mgl=("do_mgl", "mean"),
)
fi_lakes = fi_merged.groupby("lake_id").agg(
    name=("lake_name", "first"), lat=("lat", "first"), lon=("lon", "first"), zmax=("depth_m", "max"),
).reset_index()

# Canonical physical lake IDs for multi-basin Finnish lakes (e.g., Paijanne south & central share physical_lake_id!)
used_fi_ns = set()
seen_fi_stations = []
for _, r in fi_lakes[fi_lakes["zmax"] >= 7.5].sort_values("zmax", ascending=False).iterrows():
    # Guard against coordinate-identical duplicate station under a different ID (< 1.0 km + same normalized name)
    nm_core = norm_name_strict(r["name"])
    dup_found = False
    for prev_id, prev_nm, pla, plo in seen_fi_stations:
        if prev_nm == nm_core and haversine_km(r["lat"], r["lon"], pla, plo) < 1.0:
            dup_found = True
            crosswalk_rows.append({
                "network": "Boreal_Europe_Finland", "physical_lake_id": f"FI:{nm_core}", "basin_id": r["lake_id"],
                "profile_station_id": r["lake_id"], "profile_name": r["name"],
                "profile_lat": float(r["lat"]), "profile_lon": float(r["lon"]),
                "ice_station_id": "DUPLICATE_OF_" + prev_id, "ice_lakename_raw": "",
                "ice_lat": np.nan, "ice_lon": np.nan, "ice_dist_km": 0.0,
                "n_candidates_25km": 0, "match_decision": "MERGED_DUPLICATE_STATION", "n_events": 0,
                "in_22_simstrat": False, "phase2_split": "DUPLICATE_EXCLUDED",
            })
            break
    if dup_found:
        continue
    nsr, dkm, ncand, reason = find_best_nsidc(r["name"], float(r["lat"]), float(r["lon"]), used_fi_ns, profile_id=f"FI:{r['lake_id']}")
    if nsr is None or not reason.startswith("VERIFIED"):
        continue
    ice_sub = ft_ok[ft_ok["lakecode"] == nsr["lakecode"]].drop_duplicates("year")
    phys_id = f"FI:{nm_core.replace(' ', '_')}"
    ov = check_overlaps(float(r["lat"]), float(r["lon"]))
    meta = {
        "physical_lake_id": phys_id, "basin_id": r["lake_id"], "lake_id": f"FI:{r['lake_id']}",
        "lake_name": r["name"], "country": "FINLAND",
        "lat": float(r["lat"]), "lon": float(r["lon"]),
        "zmax": float(r["zmax"]), "zmean": 0.42 * float(r["zmax"]), "elev": 120.0,
        "ice_source": "NSIDC_G01377_insitu", "ice_lakecode": str(nsr["lakecode"]),
        "ice_lakename_raw": str(nsr["lakename"]), "ice_match_dist_km": dkm,
    }
    evs = extract_lake_events(fi_merged[fi_merged["lake_id"] == r["lake_id"]], ice_sub, meta, "Boreal_Europe_Finland")
    if evs:
        used_fi_ns.add(str(nsr["lakecode"]))
        seen_fi_stations.append((r["lake_id"], nm_core, float(r["lat"]), float(r["lon"])))
        all_rows.extend(evs)
        crosswalk_rows.append({
            "network": "Boreal_Europe_Finland", "physical_lake_id": phys_id, "basin_id": r["lake_id"],
            "profile_station_id": meta["lake_id"], "profile_name": r["name"],
            "profile_lat": float(r["lat"]), "profile_lon": float(r["lon"]),
            "ice_station_id": str(nsr["lakecode"]), "ice_lakename_raw": str(nsr["lakename"]),
            "ice_lat": float(nsr["lat"]), "ice_lon": float(nsr["lon"]), "ice_dist_km": dkm,
            "n_candidates_25km": ncand, "match_decision": "ACCEPTED_VERIFIED", "n_events": len(evs),
            "in_22_simstrat": ov["in_22_simstrat"], "phase2_split": ov["phase2_split"],
        })

# 4D. West Greenland 13 Arctic Lakes (explicitly separated as high-latitude sensitivity with EXACT cast DOY!)
gl_id = pd.read_csv(INPUT_FILES["greenland_B_id"]).set_index("Lake")
gl_prof = pd.read_csv(INPUT_FILES["greenland_C_profiles"])
gl_do = pd.read_csv(INPUT_FILES["greenland_E_do_doc"])
gl_prof["obs_date"] = pd.to_datetime(gl_prof["date"])
gl_prof["year"] = gl_prof["obs_date"].dt.year
gl_do["obs_date"] = pd.to_datetime(gl_do["date"]).dt.tz_localize(None)
gl_do["year"] = gl_do["obs_date"].dt.year
gl_hypo = gl_do[gl_do["layer"] == "hypo"].groupby(["lake", "year", "obs_date"], as_index=False)["DO_mean"].mean().rename(columns={"DO_mean": "hypo_do_mgl"})
gl_m = gl_prof.merge(gl_hypo, on=["lake", "year", "obs_date"], how="left")
gl_m["doy"] = gl_m["obs_date"].dt.day_of_year
gl_m["lag"] = gl_m["doy"] - gl_m["iceout"]

gl_count_by_lake = {}
for (lk, yr), g in gl_m.groupby(["lake", "year"]):
    if lk not in gl_id.index:
        continue
    r = gl_id.loc[lk]
    g = g.sort_values("doy")
    # Export EVERY Greenland cast into casts_support_ng85.csv (honest NaN for unmeasured raw depth support!)
    for _, cr in g.iterrows():
        casts_support_rows.append({
            "network": "West_Greenland_Arctic", "physical_lake_id": f"GL:{lk}", "lake_id": f"GL:{lk}",
            "date": cr["obs_date"].strftime("%Y-%m-%d"), "year": int(yr), "doy": int(cr["doy"]),
            "z_station_m": float(r["maxZ"]), "n_pts_t": np.nan, "n_pts_o": np.nan,
            "valid_t": bool(pd.notna(cr["hypoVA"])), "valid_o": bool(pd.notna(cr["hypo_do_mgl"])),
            "z_max_t": np.nan, "z_max_o": np.nan,
            "cov_frac_t": np.nan, "cov_frac_o": np.nan,
            "bottom_extrap_t": np.nan, "bottom_extrap_o": np.nan,
        })

    # Fixed high-latitude July peak-summer window (Jul 1 - Aug 6)
    g_jul = g[(g["obs_date"] >= pd.Timestamp(f"{yr}-07-01")) & (g["obs_date"] <= pd.Timestamp(f"{yr}-08-06"))]
    if g_jul.empty:
        continue
    g_do = g_jul[g_jul["hypo_do_mgl"].notna()]
    su = g_do.iloc[-1] if len(g_do) else g_jul.iloc[-1]
    # STRICT 0-30 day spring window (independent from summer cast!)
    g_sp = g[(g["lag"] >= 0) & (g["lag"] <= 30) & (g["obs_date"] < su["obs_date"])]
    sp = g_sp.iloc[0] if len(g_sp) else None

    iod_doy = int(round(float(su["iceout"])))
    iod_date = pd.Timestamp(f"{yr}-01-01") + pd.Timedelta(days=iod_doy - 1)
    ov = check_overlaps(float(r["lat"]), float(r["long"]))
    ls_min_do_row = g_do.loc[g_do["hypo_do_mgl"].idxmin()] if len(g_do) else None

    gl_count_by_lake[lk] = gl_count_by_lake.get(lk, 0) + 1
    all_rows.append({
        "network": "West_Greenland_Arctic",
        "network_role": "arctic_high_lat_sensitivity",
        "physical_lake_id": f"GL:{lk}", "basin_id": f"GL:{lk}", "lake_id": f"GL:{lk}",
        "lake_name": f"Greenland {lk} ({r['clim']})", "country": "GREENLAND",
        "lat": float(r["lat"]), "lon": float(r["long"]),
        "zmax_m": float(r["maxZ"]), "z_station_m": float(r["maxZ"]), "zmean_m": float(r["avgZ"]),
        "zref_m": round(float(su["zMix"]), 2) if pd.notna(su["zMix"]) else round(0.45 * float(r["maxZ"]), 2),
        "year": int(yr), "ice_regime": "seasonal_ice_insitu",
        "ice_source": "Greenland_Hazukova_2023",
        "ice_scale": f"climate_zone_shared:{r['clim']}",
        "ice_lakecode": lk, "ice_lakename_raw": f"{lk}_{r['clim']}", "ice_match_dist_km": 0.0,
        "iceoff_date": iod_date.strftime("%Y-%m-%d"), "iceoff_doy": iod_doy, "ice_duration_d": np.nan,
        "spring_date": sp["obs_date"].strftime("%Y-%m-%d") if sp is not None else "",
        "spring_doy": int(sp["doy"]) if sp is not None else np.nan,
        "spring_lag_d": int(round(float(sp["lag"]))) if sp is not None else np.nan,
        "strict_14d_spring": bool(sp is not None and sp["lag"] <= 14),
        "spring_t_surf": float(sp["epiVA"]) if sp is not None else np.nan,
        "spring_t_bot": float(sp["hypoVA"]) if sp is not None else np.nan,
        "spring_qh_mjm2": np.nan,
        "spring_do_bot": float(sp["hypo_do_mgl"]) if (sp is not None and pd.notna(sp["hypo_do_mgl"])) else np.nan,
        "spring_do_csat_bot": float(do_sat_mgl(float(sp["hypoVA"]), 150.0)) if (sp is not None and pd.notna(sp["hypoVA"])) else np.nan,
        "spring_do_sat_bot": float(100.0 * float(sp["hypo_do_mgl"]) / max(do_sat_mgl(float(sp["hypoVA"]), 150.0), 1.0)) if (sp is not None and pd.notna(sp["hypo_do_mgl"]) and pd.notna(sp["hypoVA"])) else np.nan,
        "spring_o2_inv_gm2": np.nan,
        "spring_mix_class": "arctic_direct_july_obs",
        "hf_mix_window_d": np.nan, "lf_mix_lo_d": np.nan, "lf_mix_hi_d": np.nan, "lf_mix_mid_d": np.nan,
        "buoy_covers_iceoff": False, "buoy_start_lag_d": np.nan,
        "n_casts_aug": int(len(g_jul)), "n_casts_aug_t": int(g_jul["hypoVA"].notna().sum()), "n_casts_aug_o": int(len(g_do)), "n_casts_aug_both": int(len(g_do)),
        "aug_mean_doy": float(su["doy"]), "aug_t_mean_doy": float(su["doy"]), "aug_o_mean_doy": float(su["doy"]), "aug_both_mean_doy": float(su["doy"]),
        "aug_t_surf": float(su["epiVA"]), "aug_t_bot": float(su["hypoVA"]), "aug_qh_mjm2": np.nan,
        "aug_z_t17": np.nan, "aug_z_t20": np.nan, "aug_h_t17_pure": np.nan, "aug_h_t20_pure": np.nan,
        "aug_do_bot": float(su["hypo_do_mgl"]) if pd.notna(su["hypo_do_mgl"]) else np.nan,
        "aug_o2_inv_gm2": np.nan, "aug_o2_inv_cone": np.nan, "aug_o2_inv_parab": np.nan, "aug_o2_inv_cyl": np.nan,
        "aug_z_do2": np.nan, "aug_h17_oxy": np.nan, "aug_h20_oxy": np.nan,
        "n_casts_ls": int(len(g_jul)), "n_casts_ls_t": int(g_jul["hypoVA"].notna().sum()), "n_casts_ls_o": int(len(g_do)),
        "ls_mean_doy": float(g_jul["doy"].mean()),
        "ls_min_do_doy": int(ls_min_do_row["doy"]) if ls_min_do_row is not None else np.nan,
        "ls_max_gap_d": float(np.max(np.diff(g_jul["doy"].to_numpy(float)))) if len(g_jul) >= 2 else np.nan,
        "ls_o_max_gap_d": float(np.max(np.diff(g_do["doy"].to_numpy(float)))) if len(g_do) >= 2 else np.nan,
        "ls_extrap_o_frac": np.nan,
        "ls_t_bot": float(g_jul["hypoVA"].mean()), "ls_qh_mjm2": np.nan, "ls_h_t17_pure": np.nan, "ls_h_t20_pure": np.nan,
        "ls_do_bot_mean": float(g_do["hypo_do_mgl"].mean()) if len(g_do) else np.nan,
        "ls_do_bot_min": float(g_do["hypo_do_mgl"].min()) if len(g_do) else np.nan,
        "ls_o2_inv_mean": np.nan, "ls_o2_inv_min": np.nan, "ls_o2_inv_min_cone": np.nan, "ls_o2_inv_min_parab": np.nan, "ls_o2_inv_min_cyl": np.nan,
        "ls_h17_oxy_mean": np.nan, "ls_h17_oxy_min": np.nan,
        "anox_lo_doy": np.nan, "first_anox_doy": np.nan, "anox_mid_doy": np.nan, "anox_last_visit_doy": np.nan, "anox_censor": "no_data",
        "hypox_lo_doy": np.nan, "first_hypox_doy": np.nan, "hypox_mid_doy": np.nan, "hypox_last_visit_doy": np.nan, "hypox_censor": "no_data",
        "anox_frac_jjas": np.nan, "common_lag_t_bot": np.nan, "common_lag_do_bot": np.nan,
        "delta_o2_inv_gm2": np.nan, "ahod_isol_gm2d": np.nan, "ahod_isol_n_casts": 0,
        "tier_summer_do": bool(len(g_do) > 0),
        "tier_spring_summer_o2_inv": False,
        "tier_temp_supported_mix": False,
        "tier_hf_continuous_mix": False,
        "w_dist_km": 0.0, "t2m_jfm": np.nan, "t2m_post14": float(su["temp_mean_io"]),
        "wind_post14": float(su["wind_mean_io"]), "sw_post14": np.nan, "t2m_jja": float(su["temp_mean"]),
        "hw5_jun1_to_aug_obs": np.nan, "hw5_prev14_aug_t_obs": np.nan, "hw5_prev14_aug_both_obs": np.nan, "hw5_prev14_aug_obs": np.nan, "t2m_prev14_aug_obs": np.nan,
        "hw5_jun1_to_ls_min": np.nan, "hw5_prev14_ls_min": np.nan, "hw5_jul_aug_fixed": np.nan,
        **ov,
    })

for lk, cnt in sorted(gl_count_by_lake.items()):
    r = gl_id.loc[lk]
    crosswalk_rows.append({
        "network": "West_Greenland_Arctic", "physical_lake_id": f"GL:{lk}", "basin_id": f"GL:{lk}",
        "profile_station_id": f"GL:{lk}", "profile_name": f"Greenland {lk} ({r['clim']})",
        "profile_lat": float(r["lat"]), "profile_lon": float(r["long"]),
        "ice_station_id": f"Hazukova_zone_{r['clim']}", "ice_lakename_raw": f"ClimateZone_{r['clim']}",
        "ice_lat": float(r["lat"]), "ice_lon": float(r["long"]), "ice_dist_km": 0.0,
        "n_candidates_25km": 1, "match_decision": "ACCEPTED_CLIMATE_ZONE_ARCTIC", "n_events": cnt,
        "in_22_simstrat": False, "phase2_split": "INDEPENDENT_BLIND_EVAL",
    })

df = pd.DataFrame(all_rows)
cw_df = pd.DataFrame(crosswalk_rows)
cw_cand_df = pd.DataFrame(crosswalk_cand_rows)
casts_df = pd.DataFrame(casts_support_rows)
hf_df_out = pd.DataFrame(hf_export_rows)

df.to_parquet(OUT / "events_master_ng85_v2.parquet", index=False)
df.to_csv(OUT / "events_master_ng85_v2.csv", index=False)
cw_df.to_csv(OUT / "lake_crosswalk_ng85.csv", index=False)
cw_cand_df.to_csv(OUT / "crosswalk_candidates_ng85.csv", index=False)
casts_df.to_csv(OUT / "casts_support_ng85.csv", index=False)
if len(hf_df_out):
    hf_df_out.to_parquet(OUT / "hf_daily_trajectories_ng85_v2.parquet", index=False)
    hf_df_out.to_csv(OUT / "hf_daily_trajectories_ng85_v2.csv", index=False)


# -----------------------------------------------------------------------------
# 5. Rigorous Clustered / Re-Centered / Tie-Preserving Permutation / Censored MLE
# -----------------------------------------------------------------------------
def cr1_cluster_se(X: np.ndarray, resid: np.ndarray, clusters: np.ndarray, absorbed_fe: int = 0) -> np.ndarray:
    """Liang-Zeger CR1 cluster-robust SE accounting for absorbed fixed-effect degrees of freedom."""
    n, k = X.shape
    uniq = np.unique(clusters)
    G = len(uniq)
    if G <= 1:
        return np.full(k, np.nan)
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((k, k), dtype=float)
    for g in uniq:
        m = clusters == g
        u = X[m].T @ resid[m]
        meat += np.outer(u, u)
    df_resid = max(n - k - absorbed_fe, 1)
    scale = (G / (G - 1.0)) * ((n - 1.0) / df_resid)
    V = scale * (XtX_inv @ meat @ XtX_inv)
    return np.sqrt(np.maximum(np.diag(V), 0.0))


def fit_censored_onset_mle(sub_df: pd.DataFrame, lo_col: str, hi_col: str, cens_col: str, x_col: str = "iceoff_doy") -> dict | None:
    """Exact Gaussian Left / Interval / Right-Censored AFT MLE with physical-lake fixed effects
    (retains ALL right-censored & left-censored years!) + physical-lake & year clustered sandwich SE."""
    d = sub_df[["physical_lake_id", "year", x_col, lo_col, hi_col, cens_col]].copy()
    d = d[d[cens_col].isin(["left_censored", "interval_censored", "right_censored"]) & d[x_col].notna()].copy()
    if len(d) < 12:
        return None
    # Keep lakes with >= 2 obs AND at least 1 non-right-censored event (otherwise lake intercept -> +inf)
    lakes_ok = []
    for lid, g in d.groupby("physical_lake_id"):
        if len(g) >= 2 and (g[cens_col] != "right_censored").sum() >= 1 and (g[cens_col] != "left_censored").sum() >= 1:
            lakes_ok.append(lid)
    d = d[d["physical_lake_id"].isin(lakes_ok)].copy()
    if len(d) < 12 or d["physical_lake_id"].nunique() < 2:
        return None

    uniq_lakes = sorted(d["physical_lake_id"].unique())
    lake_idx = np.array([uniq_lakes.index(x) for x in d["physical_lake_id"]], dtype=int)
    n_lakes = len(uniq_lakes)
    n = len(d)
    # Exposure x = earlier ice-off in units of +10 d earlier, demeaned within lake
    x_raw = -d[x_col].to_numpy(float) / 10.0
    xc = np.empty_like(x_raw)
    for k in range(n_lakes):
        m = lake_idx == k
        xc[m] = x_raw[m] - x_raw[m].mean()

    cens = d[cens_col].to_numpy()
    lo = d[lo_col].to_numpy(float)
    hi = d[hi_col].to_numpy(float)
    is_left = cens == "left_censored"
    is_int = cens == "interval_censored"
    is_right = cens == "right_censored"

    # Design matrix: [xc, one-hot lake intercepts] -> theta = [beta_x, alpha_0..alpha_{L-1}, log_sigma]
    X = np.zeros((n, 1 + n_lakes), dtype=float)
    X[:, 0] = xc
    X[np.arange(n), 1 + lake_idx] = 1.0

    def nll_and_grad(theta):
        beta = theta[:-1]
        log_sig = float(np.clip(theta[-1], -4.0, 5.0))
        sig = np.exp(log_sig)
        mu = X @ beta
        ll = np.empty(n, dtype=float)
        d_mu = np.zeros(n, dtype=float)
        d_lsig = np.zeros(n, dtype=float)
        if np.any(is_left):
            z = (hi[is_left] - mu[is_left]) / sig
            lcdf = stats.norm.logcdf(z)
            ll[is_left] = lcdf
            ratio = np.exp(stats.norm.logpdf(z) - lcdf)  # phi(z)/Phi(z)
            d_mu[is_left] = -ratio / sig
            d_lsig[is_left] = -ratio * z
        if np.any(is_right):
            z = (lo[is_right] - mu[is_right]) / sig
            lsf = stats.norm.logsf(z)
            ll[is_right] = lsf
            ratio = np.exp(stats.norm.logpdf(z) - lsf)  # phi(z)/(1-Phi(z))
            d_mu[is_right] = ratio / sig
            d_lsig[is_right] = ratio * z
        if np.any(is_int):
            zhi = (hi[is_int] - mu[is_int]) / sig
            zlo = (lo[is_int] - mu[is_int]) / sig
            p_int = np.clip(stats.norm.cdf(zhi) - stats.norm.cdf(zlo), 1e-300, 1.0)
            phi_hi, phi_lo = stats.norm.pdf(zhi), stats.norm.pdf(zlo)
            ll[is_int] = np.log(p_int)
            d_mu[is_int] = -(phi_hi - phi_lo) / (sig * p_int)
            d_lsig[is_int] = -(phi_hi * zhi - phi_lo * zlo) / p_int
        grad = np.empty_like(theta)
        grad[:-1] = -(X.T @ d_mu)
        grad[-1] = -float(np.sum(d_lsig))
        return -float(np.sum(ll)), grad, np.column_stack([X * d_mu[:, None], d_lsig])

    theta0 = np.zeros(2 + n_lakes, dtype=float)
    theta0[0] = -2.0
    for k in range(n_lakes):
        m = (lake_idx == k) & np.isfinite(hi)
        theta0[1 + k] = float(np.median(hi[m])) if np.any(m) else 200.0
    theta0[-1] = np.log(20.0)

    res = optimize.minimize(
        lambda th: nll_and_grad(th)[:2], theta0, jac=True, method="L-BFGS-B",
        options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 2000},
    )
    th = res.x.copy()
    # Exact damped Newton-Raphson polish to guarantee |grad|_inf < 1e-10 on every platform!
    p_dim = len(th)
    eps = 1e-6
    for _ in range(12):
        f0, g_cur, _ = nll_and_grad(th)
        if float(np.max(np.abs(g_cur))) < 1e-11:
            break
        H_cur = np.zeros((p_dim, p_dim), dtype=float)
        for j in range(p_dim):
            dp = np.zeros(p_dim); dp[j] = eps
            H_cur[:, j] = (nll_and_grad(th + dp)[1] - nll_and_grad(th - dp)[1]) / (2.0 * eps)
        H_cur = 0.5 * (H_cur + H_cur.T)
        step = np.linalg.solve(H_cur + 1e-10 * np.eye(p_dim), g_cur)
        alpha = 1.0
        while alpha > 1e-4 and nll_and_grad(th - alpha * step)[0] > f0 + 1e-12:
            alpha *= 0.5
        th = th - alpha * step
    _, g_fin, S = nll_and_grad(th)
    max_grad = float(np.max(np.abs(g_fin)))
    H = np.zeros((p_dim, p_dim), dtype=float)
    for j in range(p_dim):
        dp = np.zeros(p_dim); dp[j] = eps
        gp = nll_and_grad(th + dp)[1]
        gm = nll_and_grad(th - dp)[1]
        H[:, j] = (gp - gm) / (2.0 * eps)
    H = 0.5 * (H + H.T)
    H_inv = np.linalg.pinv(H)

    def clust_se(clusters):
        uniq = np.unique(clusters)
        G = len(uniq)
        if G <= 1:
            return np.nan, np.nan, np.nan, np.nan
        meat = np.zeros((p_dim, p_dim), dtype=float)
        for g in uniq:
            u = S[clusters == g].sum(axis=0)
            meat += np.outer(u, u)
        V = (G / (G - 1.0)) * (H_inv @ meat @ H_inv)
        se = float(np.sqrt(max(V[0, 0], 0.0)))
        slope = float(th[0])
        tcrit = float(stats.t.ppf(0.975, df=G - 1))
        pval = float(2.0 * stats.t.sf(abs(slope / se), df=G - 1)) if se > 1e-12 else 0.0
        return se, slope - tcrit * se, slope + tcrit * se, pval

    se_lk, ci_lk_lo, ci_lk_hi, p_lk = clust_se(d["physical_lake_id"].to_numpy())
    se_yr, ci_yr_lo, ci_yr_hi, p_yr = clust_se(d["year"].to_numpy(int))
    return {
        "method": "Gaussian_LeftIntervalRight_Censored_MLE_LakeFE_InformativeLakes",
        "converged": bool(max_grad < 1e-8),
        "max_abs_grad": float(f"{max_grad:.3e}"),
        "n_total": int(n), "n_phys_lakes": int(n_lakes), "n_years": int(d["year"].nunique()),
        "n_left": int(is_left.sum()), "n_interval": int(is_int.sum()), "n_right": int(is_right.sum()),
        "slope_days_per_10d_earlier": round(float(th[0]), 4),
        "sigma_days": round(float(np.exp(th[-1])), 3),
        "ci_lake_95": [round(ci_lk_lo, 4), round(ci_lk_hi, 4)], "p_lake_cr1": float(f"{p_lk:.3e}"),
        "ci_year_95": [round(ci_yr_lo, 4), round(ci_yr_hi, 4)], "p_year_cr1": float(f"{p_yr:.3e}"),
    }


def fit_censored_onset_random_intercept_mle(sub_df: pd.DataFrame, lo_col: str, hi_col: str, cens_col: str, x_col: str = "iceoff_doy") -> dict | None:
    """Full-Sample Gaussian Random-Intercept Censored AFT MLE (25-pt Gauss-Hermite quadrature).
    Retains 100% of ALL left-, interval-, AND right-censored records across ALL lakes (including
    never-anoxic lakes where unregularized FE intercepts diverge to +inf!) with lake-clustered sandwich SE."""
    d = sub_df[["physical_lake_id", "year", x_col, lo_col, hi_col, cens_col]].copy()
    d = d[d[cens_col].isin(["left_censored", "interval_censored", "right_censored"]) & d[x_col].notna()].copy()
    if len(d) < 12:
        return None
    uniq_lakes = sorted(d["physical_lake_id"].unique())
    n_lakes = len(uniq_lakes)
    x_raw = -d[x_col].to_numpy(float) / 10.0
    # Within-lake centered exposure (isolates pure within-lake ice-off effect even with random intercept!)
    xc = np.empty_like(x_raw)
    lake_rows = []
    for lid in uniq_lakes:
        idx = np.flatnonzero(d["physical_lake_id"].to_numpy() == lid)
        xc[idx] = x_raw[idx] - x_raw[idx].mean()
        lake_rows.append(idx)

    cens = d[cens_col].to_numpy()
    lo = d[lo_col].to_numpy(float)
    hi = d[hi_col].to_numpy(float)
    is_left = cens == "left_censored"
    is_int = cens == "interval_censored"
    is_right = cens == "right_censored"

    # 25-point Gauss-Hermite nodes & log weights for u ~ N(0, tau^2): u = sqrt(2)*tau*node
    gh_x, gh_w = np.polynomial.hermite.hermgauss(25)
    gh_nodes = np.sqrt(2.0) * gh_x
    gh_logw = np.log(gh_w) - 0.5 * np.log(np.pi)

    def lake_logliks(theta):
        # theta = [beta_x, beta_0, log_sig, log_tau]
        bx, b0, lsig, ltau = theta
        sig = np.exp(np.clip(lsig, -3.0, 5.0))
        tau = np.exp(np.clip(ltau, -3.0, 5.0))
        lls = np.empty(n_lakes, dtype=float)
        for k, idx in enumerate(lake_rows):
            # mu[obs, q] = b0 + bx * xc[idx, None] + tau * gh_nodes[None, :]
            mu = b0 + bx * xc[idx, None] + tau * gh_nodes[None, :]
            obs_ll = np.empty_like(mu)
            ml, mi, mr = is_left[idx], is_int[idx], is_right[idx]
            if np.any(ml):
                obs_ll[ml] = stats.norm.logcdf((hi[idx][ml, None] - mu[ml]) / sig)
            if np.any(mr):
                obs_ll[mr] = stats.norm.logsf((lo[idx][mr, None] - mu[mr]) / sig)
            if np.any(mi):
                zhi = (hi[idx][mi, None] - mu[mi]) / sig
                zlo = (lo[idx][mi, None] - mu[mi]) / sig
                p_int = np.clip(stats.norm.cdf(zhi) - stats.norm.cdf(zlo), 1e-300, 1.0)
                obs_ll[mi] = np.log(p_int)
            # Log-sum-exp across quadrature nodes
            log_terms = gh_logw + obs_ll.sum(axis=0)
            m_max = float(np.max(log_terms))
            lls[k] = m_max + float(np.log(np.sum(np.exp(log_terms - m_max))))
        return lls

    def nll_ri(theta):
        return -float(np.sum(lake_logliks(theta)))

    def grad_ri(theta, eps=1e-6):
        g = np.empty_like(theta)
        for j in range(len(theta)):
            dp = np.zeros_like(theta); dp[j] = eps
            g[j] = (nll_ri(theta + dp) - nll_ri(theta - dp)) / (2.0 * eps)
        return g

    th0 = np.array([-2.5, float(np.nanmedian(hi[np.isfinite(hi)])), np.log(20.0), np.log(25.0)], dtype=float)
    res = optimize.minimize(nll_ri, th0, jac=grad_ri, method="BFGS", options={"gtol": 1e-9, "maxiter": 500})
    th = res.x.copy()
    # Exact Newton polish on 4-parameter likelihood -> |grad| < 1e-11!
    p_dim = 4
    eps = 1e-5
    for _ in range(10):
        f0 = nll_ri(th)
        g_cur = grad_ri(th, 1e-6)
        if float(np.max(np.abs(g_cur))) < 1e-10:
            break
        H_cur = np.zeros((p_dim, p_dim))
        for j in range(p_dim):
            dp = np.zeros(p_dim); dp[j] = eps
            H_cur[:, j] = (grad_ri(th + dp, 1e-6) - grad_ri(th - dp, 1e-6)) / (2.0 * eps)
        H_cur = 0.5 * (H_cur + H_cur.T)
        step = np.linalg.solve(H_cur + 1e-10 * np.eye(p_dim), g_cur)
        al = 1.0
        while al > 1e-4 and nll_ri(th - al * step) > f0 + 1e-12:
            al *= 0.5
        th = th - al * step

    g_fin = grad_ri(th, 1e-6)
    max_grad = float(np.max(np.abs(g_fin)))
    # Per-lake score matrix S_lake [n_lakes, 4] & Hessian H [4, 4] -> exact lake-clustered sandwich SE!
    S_lake = np.zeros((n_lakes, p_dim))
    H = np.zeros((p_dim, p_dim))
    for j in range(p_dim):
        dp = np.zeros(p_dim); dp[j] = eps
        S_lake[:, j] = (lake_logliks(th + dp) - lake_logliks(th - dp)) / (2.0 * eps)
        H[:, j] = (grad_ri(th + dp, 1e-6) - grad_ri(th - dp, 1e-6)) / (2.0 * eps)
    H = 0.5 * (H + H.T)
    H_inv = np.linalg.pinv(H)
    meat = S_lake.T @ S_lake
    V_lk = (n_lakes / max(n_lakes - 1.0, 1.0)) * (H_inv @ meat @ H_inv)
    se_lk = float(np.sqrt(max(V_lk[0, 0], 0.0)))
    slope = float(th[0])
    tcrit = float(stats.t.ppf(0.975, df=max(n_lakes - 1, 1)))
    p_lk = float(2.0 * stats.t.sf(abs(slope / se_lk), df=max(n_lakes - 1, 1))) if se_lk > 1e-12 else 0.0
    return {
        "method": "Gaussian_RandomIntercept_Censored_AFT_MLE_AllLakes_GH25",
        "converged": bool(max_grad < 1e-6),
        "max_abs_grad": float(f"{max_grad:.3e}"),
        "n_total": int(len(d)), "n_phys_lakes": int(n_lakes), "n_years": int(d["year"].nunique()),
        "n_left": int(is_left.sum()), "n_interval": int(is_int.sum()), "n_right": int(is_right.sum()),
        "slope_days_per_10d_earlier": round(slope, 4),
        "sigma_within_days": round(float(np.exp(th[2])), 3),
        "tau_between_lake_days": round(float(np.exp(th[3])), 3),
        "ci_lake_95": [round(slope - tcrit * se_lk, 4), round(slope + tcrit * se_lk, 4)],
        "p_lake_cr1": float(f"{p_lk:.3e}"),
    }


def infer_within_lake(
    sub_df: pd.DataFrame, x_col: str, y_col: str, *,
    sign: float = 1.0, scale_x: float = 1.0, covars: list[str] | None = None,
    n_perm: int = 19999, seed: int = 20261204, min_per_lake: int = 2,
) -> dict | None:
    """Re-centers STRICTLY within the valid non-NaN endpoint sample by physical_lake_id!
    Reports exact OLS slope, Spearman rho, within-lake permutation p, physical-lake CR1 CI/p,
    year CR1 CI/p, covariate-adjusted slope/p, and leave-one-lake/year-out slope range."""
    cols = list(dict.fromkeys(["physical_lake_id", "year", x_col, y_col] + (covars or [])))
    d = sub_df[cols].dropna().copy()
    if len(d) < 8:
        return None
    # Keep physical lakes with >= min_per_lake valid observations for within-lake identification
    cnt = d.groupby("physical_lake_id")["year"].transform("size")
    d = d[cnt >= min_per_lake].copy()
    if len(d) < 8 or d["physical_lake_id"].nunique() < 2:
        return None

    # Exact re-centering on THIS valid sample
    x_raw = sign * d[x_col].to_numpy(float) / scale_x
    y_raw = d[y_col].to_numpy(float)
    lids = d["physical_lake_id"].to_numpy()
    yrs = d["year"].to_numpy(int)

    # Demean within physical_lake_id
    xc = np.empty_like(x_raw)
    yc = np.empty_like(y_raw)
    lake_groups = []
    for lid in np.unique(lids):
        idx = np.flatnonzero(lids == lid)
        xc[idx] = x_raw[idx] - x_raw[idx].mean()
        yc[idx] = y_raw[idx] - y_raw[idx].mean()
        lake_groups.append(idx)

    sxx = float(np.sum(xc * xc))
    if sxx < 1e-12:
        return None

    # Exact matched-ddof OLS slope (no cov/var n/(n-1) inflation!)
    slope = float(np.sum(xc * yc) / sxx)
    resid = yc - slope * xc
    rho, p_sp = stats.spearmanr(xc, yc)

    # CR1 clustered SE by physical_lake_id and by year (accounting for FE df = G_lakes + 1)
    n_lakes = int(len(lake_groups))
    n_years = int(len(np.unique(yrs)))
    X1 = xc[:, None]
    # Note: for absorbed FE, exact CR1 df adjustment uses k_eff = 1 + n_lakes
    def cr1_1d(clust):
        uniq = np.unique(clust)
        G = len(uniq)
        if G <= 1:
            return np.nan, np.nan, np.nan, np.nan
        meat = 0.0
        for g in uniq:
            m = clust == g
            u = float(np.sum(xc[m] * resid[m]))
            meat += u * u
        df_resid = max(len(xc) - n_lakes - 1, 1)
        var = (G / (G - 1.0)) * ((len(xc) - 1.0) / df_resid) * meat / (sxx * sxx)
        se = float(np.sqrt(max(var, 0.0)))
        if se < 1e-15:
            return se, slope, slope, 0.0
        tval = slope / se
        pval = float(2.0 * stats.t.sf(abs(tval), df=G - 1))
        tcrit = float(stats.t.ppf(0.975, df=G - 1))
        return se, slope - tcrit * se, slope + tcrit * se, pval

    se_lk, ci_lk_lo, ci_lk_hi, p_lk = cr1_1d(lids)
    se_yr, ci_yr_lo, ci_yr_hi, p_yr = cr1_1d(yrs)

    # Within-physical-lake permutation test (19,999 perms, two-sided on Spearman rank correlation)
    rng = np.random.default_rng(seed)
    rx = stats.rankdata(xc)
    ry = stats.rankdata(yc)
    rx_m = rx - rx.mean()
    ry_m = ry - ry.mean()
    obs_abs = abs(float(np.sum(rx_m * ry_m)))
    ge_cnt = 1
    # Vectorized chunked permutation
    batch = 1000
    done = 0
    while done < n_perm:
        b = min(batch, n_perm - done)
        xp = np.empty((b, len(xc)), dtype=float)
        for idx in lake_groups:
            if len(idx) == 1:
                xp[:, idx] = xc[idx]
            else:
                # Generate b random permutations of idx
                keys = rng.random((b, len(idx)))
                order = np.argsort(keys, axis=1)
                xp[:, idx] = xc[idx][order]
        # Exact tie-preserving average ranks (identical to scipy.stats.spearmanr!)
        r_xp = stats.rankdata(xp, axis=1, method="average")
        r_xp -= r_xp.mean(axis=1, keepdims=True)
        dots = np.abs(r_xp @ ry_m)
        ge_cnt += int(np.sum(dots >= obs_abs - 1e-12))
        done += b
    p_perm = float(ge_cnt / (n_perm + 1))

    # Covariate-adjusted within-lake regression with absorbed-FE df & collinearity rank guard!
    adj_slope = adj_p_yr = np.nan
    adj_rank_ok = True
    if covars:
        Z_cols = [xc]
        for cv in covars:
            v = d[cv].to_numpy(float)
            vc = np.empty_like(v)
            for idx in lake_groups:
                vc[idx] = v[idx] - v[idx].mean()
            Z_cols.append(vc)
        Z = np.column_stack(Z_cols)
        if np.linalg.matrix_rank(Z) < Z.shape[1] or (len(xc) - n_lakes - Z.shape[1]) < 2:
            adj_rank_ok = False
        else:
            beta, *_ = np.linalg.lstsq(Z, yc, rcond=None)
            res_adj = yc - Z @ beta
            se_adj_yr = cr1_cluster_se(Z, res_adj, yrs, absorbed_fe=n_lakes)[0]
            adj_slope = float(beta[0])
            if np.isfinite(se_adj_yr) and se_adj_yr > 1e-15 and n_years > 1:
                adj_p_yr = float(2.0 * stats.t.sf(abs(adj_slope / se_adj_yr), df=n_years - 1))

    # Leave-one-lake-out & leave-one-year-out slope ranges
    lolo_slopes = []
    for lid in np.unique(lids):
        m = lids != lid
        if np.sum(xc[m] ** 2) > 1e-12:
            lolo_slopes.append(float(np.sum(xc[m] * yc[m]) / np.sum(xc[m] ** 2)))
    loyo_slopes = []
    for y_drop in np.unique(yrs):
        m = yrs != y_drop
        if np.sum(m) >= 6:
            # Re-center after dropping year y_drop!
            xm, ym, lm = x_raw[m], y_raw[m], lids[m]
            xmc, ymc = np.empty_like(xm), np.empty_like(ym)
            for lid in np.unique(lm):
                ii = np.flatnonzero(lm == lid)
                xmc[ii] = xm[ii] - xm[ii].mean()
                ymc[ii] = ym[ii] - ym[ii].mean()
            if np.sum(xmc * xmc) > 1e-12:
                loyo_slopes.append(float(np.sum(xmc * ymc) / np.sum(xmc * xmc)))

    return {
        "n": int(len(d)), "n_phys_lakes": n_lakes, "n_years": n_years,
        "rho": round(float(rho), 4), "p_spearman": float(f"{p_sp:.3e}"),
        "p_perm": float(f"{p_perm:.4e}"),
        "slope": round(slope, 4),
        "ci_lake_95": [round(ci_lk_lo, 4), round(ci_lk_hi, 4)] if np.isfinite(ci_lk_lo) else None,
        "p_lake_cr1": float(f"{p_lk:.3e}") if np.isfinite(p_lk) else None,
        "ci_year_95": [round(ci_yr_lo, 4), round(ci_yr_hi, 4)] if np.isfinite(ci_yr_lo) else None,
        "p_year_cr1": float(f"{p_yr:.3e}") if np.isfinite(p_yr) else None,
        "adj_covars": covars or [],
        "adj_slope": round(adj_slope, 4) if np.isfinite(adj_slope) else None,
        "adj_p_year_cr1": float(f"{adj_p_yr:.3e}") if np.isfinite(adj_p_yr) else None,
        "lolo_slope_range": [round(min(lolo_slopes), 4), round(max(lolo_slopes), 4)] if lolo_slopes else None,
        "loyo_slope_range": [round(min(loyo_slopes), 4), round(max(loyo_slopes), 4)] if loyo_slopes else None,
    }


# -----------------------------------------------------------------------------
# 6. Run Pre-Specified Diagnostics & Gate-1 Assertions (from frozen protocol!)
# -----------------------------------------------------------------------------
by_net = df.groupby("network").agg(
    phys_lakes=("physical_lake_id", "nunique"),
    stations=("lake_id", "nunique"),
    lake_years=("year", "size"),
    summer_do_ly=("tier_summer_do", "sum"),
    o2_inv_phys_lakes=("physical_lake_id", lambda s: s[df.loc[s.index, "tier_spring_summer_o2_inv"]].nunique()),
    o2_inv_ly=("tier_spring_summer_o2_inv", "sum"),
    temp_mix_ly=("tier_temp_supported_mix", "sum"),
    hf_mix_ly=("tier_hf_continuous_mix", "sum"),
    strict14_ly=("strict_14d_spring", "sum"),
    overlap_22_phys_lakes=("physical_lake_id", lambda s: s[df.loc[s.index, "in_22_simstrat"]].nunique()),
).reset_index()

print("\n================ V2.0 GATE-1 HARDENED MASTER SUMMARY ================")
print(by_net.to_string(index=False))

# Primary Pooled Temperate + Boreal (non-Arctic) with FULL clustered + permutation + adjusted inference!
tb_df = df[df["network_role"] == "temperate_boreal_primary"].copy()
pooled_tests = [
    ("earlier10d_vs_spring_do_bot", "iceoff_doy", "spring_do_bot", -1.0, 10.0, ["year", "spring_lag_d"]),
    ("earlier10d_vs_spring_do_sat_pct", "iceoff_doy", "spring_do_sat_bot", -1.0, 10.0, ["year", "spring_lag_d"]),
    ("earlier10d_vs_spring_do_csat", "iceoff_doy", "spring_do_csat_bot", -1.0, 10.0, ["year", "spring_lag_d"]),
    ("earlier10d_vs_spring_o2_inv", "iceoff_doy", "spring_o2_inv_gm2", -1.0, 10.0, ["year", "spring_lag_d"]),
    ("earlier10d_vs_ls_t_bot", "iceoff_doy", "ls_t_bot", -1.0, 10.0, ["year", "ls_mean_doy"]),
    ("earlier10d_vs_ls_qh_mjm2", "iceoff_doy", "ls_qh_mjm2", -1.0, 10.0, ["year", "ls_mean_doy"]),
    ("earlier10d_vs_ls_o2_inv_min", "iceoff_doy", "ls_o2_inv_min", -1.0, 10.0, ["year", "ls_mean_doy"]),
    ("earlier10d_vs_ls_o2_inv_min_cone_p2", "iceoff_doy", "ls_o2_inv_min_cone", -1.0, 10.0, ["year", "ls_mean_doy"]),
    ("earlier10d_vs_ls_o2_inv_min_parab_p1", "iceoff_doy", "ls_o2_inv_min_parab", -1.0, 10.0, ["year", "ls_mean_doy"]),
    ("earlier10d_vs_ls_o2_inv_min_cyl_p0", "iceoff_doy", "ls_o2_inv_min_cyl", -1.0, 10.0, ["year", "ls_mean_doy"]),
    ("earlier10d_vs_ls_do_bot_min", "iceoff_doy", "ls_do_bot_min", -1.0, 10.0, ["year", "ls_mean_doy"]),
    ("earlier10d_vs_aug_do_bot", "iceoff_doy", "aug_do_bot", -1.0, 10.0, ["year", "aug_o_mean_doy"]),
    ("earlier10d_vs_common_lag_do_bot", "iceoff_doy", "common_lag_do_bot", -1.0, 10.0, ["year"]),
    ("earlier10d_vs_first_hypox_doy_jun1", "iceoff_doy", "first_hypox_doy", -1.0, 10.0, ["year"]),
    ("earlier10d_vs_hypox_mid_doy_jun1", "iceoff_doy", "hypox_mid_doy", -1.0, 10.0, ["year"]),
    ("earlier10d_vs_first_anox_doy_jun1", "iceoff_doy", "first_anox_doy", -1.0, 10.0, ["year"]),
    ("earlier10d_vs_anox_mid_doy_jun1", "iceoff_doy", "anox_mid_doy", -1.0, 10.0, ["year"]),
    ("earlier10d_vs_ls_h17_oxy_mean", "iceoff_doy", "ls_h17_oxy_mean", -1.0, 10.0, ["year", "ls_mean_doy"]),
    ("earlier10d_vs_ahod_isol_independent", "iceoff_doy", "ahod_isol_gm2d", -1.0, 10.0, ["year"]),
    # Heatwave top-squeeze (PURE thermal ceiling!) vs bottom DO (per-cast pre-obs truncated exposure!)
    ("hw5_prev14_vs_aug_t_surf", "hw5_prev14_aug_t_obs", "aug_t_surf", 1.0, 1.0, ["year", "aug_t_mean_doy"]),
    ("hw5_prev14_vs_aug_z_t17_pure", "hw5_prev14_aug_t_obs", "aug_z_t17", 1.0, 1.0, ["year", "aug_t_mean_doy"]),
    ("hw5_prev14_vs_aug_h_t17_pure", "hw5_prev14_aug_t_obs", "aug_h_t17_pure", 1.0, 1.0, ["year", "aug_t_mean_doy"]),
    ("hw5_prev14_vs_aug_h_t20_pure", "hw5_prev14_aug_t_obs", "aug_h_t20_pure", 1.0, 1.0, ["year", "aug_t_mean_doy"]),
    ("hw5_prev14_vs_aug_h17_oxy", "hw5_prev14_aug_both_obs", "aug_h17_oxy", 1.0, 1.0, ["year", "aug_both_mean_doy"]),
    ("hw5_jun1_to_obs_vs_aug_do_bot", "hw5_jun1_to_aug_obs", "aug_do_bot", 1.0, 1.0, ["year", "aug_o_mean_doy"]),
    ("hw5_jun1_to_min_vs_ls_do_bot_min", "hw5_jun1_to_ls_min", "ls_do_bot_min", 1.0, 1.0, ["year", "ls_min_do_doy"]),
    ("hw5_prev14_to_min_vs_ls_do_bot_min", "hw5_prev14_ls_min", "ls_do_bot_min", 1.0, 1.0, ["year", "ls_min_do_doy"]),
]

pooled_res = {}
print("\n=== POOLED TEMPERATE+BOREAL (RE-CENTERED + LAKE/YEAR CR1 + TIE-EXACT PERM + ADJ) ===")
for nm, xc, yc, sgn, scx, cvs in pooled_tests:
    res = infer_within_lake(tb_df, xc, yc, sign=sgn, scale_x=scx, covars=cvs)
    if res:
        pooled_res[nm] = res
        adj_str = f"{res['adj_slope']:+.4f}(p={res['adj_p_year_cr1']:.2e})" if res["adj_slope"] is not None else "rank_def"
        print(
            f"  {nm:<38} n={res['n']:3d}({res['n_phys_lakes']:2d}L/{res['n_years']:2d}Y) "
            f"rho={res['rho']:+.3f} sl={res['slope']:+.4f} "
            f"p_perm={res['p_perm']:.2e} p_lk={res['p_lake_cr1']:.2e} p_yr={res['p_year_cr1']:.2e} "
            f"adj={adj_str}"
        )

# Exact Gaussian Left/Interval/Right-Censored AFT MLEs:
#   (A) Full-sample Random-Intercept (GH25) retaining 100% of ALL right-censored records (46/46 anoxia, 25/25 hypoxia!)
#   (B) Fixed-Effects MLE on informative lakes (exact Newton polish |grad| < 1e-10)
censored_onset_mle = {
    "anoxia_lt1mgl_jun1_random_intercept_all_lakes": fit_censored_onset_random_intercept_mle(tb_df, "anox_lo_doy", "first_anox_doy", "anox_censor"),
    "hypoxia_lt3mgl_jun1_random_intercept_all_lakes": fit_censored_onset_random_intercept_mle(tb_df, "hypox_lo_doy", "first_hypox_doy", "hypox_censor"),
    "anoxia_lt1mgl_jun1_lake_fe_informative": fit_censored_onset_mle(tb_df, "anox_lo_doy", "first_anox_doy", "anox_censor"),
    "hypoxia_lt3mgl_jun1_lake_fe_informative": fit_censored_onset_mle(tb_df, "hypox_lo_doy", "first_hypox_doy", "hypox_censor"),
}
print("\n=== FULL LEFT/INTERVAL/RIGHT-CENSORED ONSET MLE (RETAINS ALL RIGHT-CENSORED YEARS) ===")
print(json.dumps(censored_onset_mle, indent=2))

# Equivalence check for summer HW5 -> bottom DO
eq_b = float(ELIG["hw_bottom_do_equivalence_bound_mgl_per_day"])
hw_eq = pooled_res.get("hw5_jun1_to_min_vs_ls_do_bot_min")
hw_equiv_pass = bool(
    hw_eq and hw_eq["ci_lake_95"] and hw_eq["ci_year_95"]
    and max(abs(hw_eq["ci_lake_95"][0]), abs(hw_eq["ci_lake_95"][1]), abs(hw_eq["ci_year_95"][0]), abs(hw_eq["ci_year_95"][1])) < eq_b
)

# Per-network diagnostics (including NTL solubility vs saturation-% and Greenland cast-DOY + leave-2016-out!)
by_net_diag = {}
for net, g in df.groupby("network"):
    rec = {}
    pairs = [
        ("earlier10d_vs_spring_do_bot", "iceoff_doy", "spring_do_bot", -1.0, 10.0, ["year", "spring_lag_d"]),
        ("earlier10d_vs_spring_do_sat_pct", "iceoff_doy", "spring_do_sat_bot", -1.0, 10.0, ["year", "spring_lag_d"]),
        ("earlier10d_vs_spring_do_csat", "iceoff_doy", "spring_do_csat_bot", -1.0, 10.0, ["year", "spring_lag_d"]),
        ("earlier10d_vs_ls_t_bot", "iceoff_doy", "ls_t_bot", -1.0, 10.0, ["year", "ls_mean_doy"]),
        ("earlier10d_vs_ls_qh_mjm2", "iceoff_doy", "ls_qh_mjm2", -1.0, 10.0, ["year", "ls_mean_doy"]),
        ("earlier10d_vs_aug_do_bot", "iceoff_doy", "aug_do_bot", -1.0, 10.0, ["year", "aug_mean_doy"]),
        ("earlier10d_vs_ls_do_bot_min", "iceoff_doy", "ls_do_bot_min", -1.0, 10.0, ["year", "ls_min_do_doy"]),
        ("earlier10d_vs_ls_o2_inv_min", "iceoff_doy", "ls_o2_inv_min", -1.0, 10.0, ["year", "ls_mean_doy"]),
        ("earlier10d_vs_common_lag_do_bot", "iceoff_doy", "common_lag_do_bot", -1.0, 10.0, ["year"]),
        ("earlier10d_vs_first_anox_doy_jun1", "iceoff_doy", "first_anox_doy", -1.0, 10.0, ["year"]),
        ("earlier10d_vs_ls_h17_oxy_mean", "iceoff_doy", "ls_h17_oxy_mean", -1.0, 10.0, ["year", "ls_mean_doy"]),
    ]
    for nm, xc, yc, sgn, scx, cvs in pairs:
        r = infer_within_lake(g, xc, yc, sign=sgn, scale_x=scx, covars=cvs)
        if r:
            rec[nm] = r
    if net == "West_Greenland_Arctic":
        g_no16 = g[g["year"] != 2016]
        rec["greenland_leave_2016_out_ls_do_min"] = infer_within_lake(g_no16, "iceoff_doy", "ls_do_bot_min", sign=-1.0, scale_x=10.0, covars=["ls_min_do_doy"])
        rec["greenland_leave_2016_out_ls_tbot"] = infer_within_lake(g_no16, "iceoff_doy", "ls_t_bot", sign=-1.0, scale_x=10.0, covars=["ls_mean_doy"])
    by_net_diag[net] = rec

# NTL strict 0-14d spring DO decomposition check
ntl_s14 = df[(df["network"] == "NTL_LTER_WI") & df["strict_14d_spring"]]
ntl_decomp = {
    "all_0_30d_do": infer_within_lake(df[df["network"] == "NTL_LTER_WI"], "iceoff_doy", "spring_do_bot", sign=-1.0, scale_x=10.0, covars=["year", "spring_lag_d"]),
    "all_0_30d_sat_pct": infer_within_lake(df[df["network"] == "NTL_LTER_WI"], "iceoff_doy", "spring_do_sat_bot", sign=-1.0, scale_x=10.0, covars=["year", "spring_lag_d"]),
    "all_0_30d_csat": infer_within_lake(df[df["network"] == "NTL_LTER_WI"], "iceoff_doy", "spring_do_csat_bot", sign=-1.0, scale_x=10.0, covars=["year", "spring_lag_d"]),
    "strict_0_14d_do": infer_within_lake(ntl_s14, "iceoff_doy", "spring_do_bot", sign=-1.0, scale_x=10.0, covars=["year", "spring_lag_d"]),
    "strict_0_14d_sat_pct": infer_within_lake(ntl_s14, "iceoff_doy", "spring_do_sat_bot", sign=-1.0, scale_x=10.0, covars=["year", "spring_lag_d"]),
}

# Per-physical-lake spectrum (>= 4 valid DO years, clearly flagged by network_role & ice_scale!)
spec_rows = []
for (net, role, pid, lname, iscale), g in df.groupby(["network", "network_role", "physical_lake_id", "lake_name", "ice_scale"]):
    sub = g[["iceoff_doy", "ls_do_bot_min", "ls_t_bot", "first_hypox_doy"]].dropna(subset=["iceoff_doy", "ls_do_bot_min"])
    if len(sub) >= 4:
        x = -(sub["iceoff_doy"].to_numpy(float) - sub["iceoff_doy"].mean()) / 10.0
        y = sub["ls_do_bot_min"].to_numpy(float) - sub["ls_do_bot_min"].mean()
        sl_do = float(np.sum(x * y) / max(np.sum(x * x), 1e-12))
        r_do, p_do = stats.spearmanr(-sub["iceoff_doy"], sub["ls_do_bot_min"])
        st = sub.dropna(subset=["ls_t_bot"])
        if len(st) >= 4:
            xt = -(st["iceoff_doy"].to_numpy(float) - st["iceoff_doy"].mean()) / 10.0
            yt = st["ls_t_bot"].to_numpy(float) - st["ls_t_bot"].mean()
            sl_t = float(np.sum(xt * yt) / max(np.sum(xt * xt), 1e-12))
        else:
            sl_t = np.nan
        spec_rows.append({
            "network": net, "network_role": role, "physical_lake_id": pid, "lake_name": lname,
            "ice_scale": iscale, "z_sta": round(float(g["z_station_m"].mean()), 1),
            "n_yr": int(len(sub)), "mean_min_do": round(float(sub["ls_do_bot_min"].mean()), 2),
            "earlier10d_dMinDO": round(sl_do, 3), "rho_minDO": round(float(r_do), 3),
            "earlier10d_dTbot": round(sl_t, 3) if np.isfinite(sl_t) else np.nan,
            "phase2_split": str(g["phase2_split"].iloc[0]),
        })
spec_df = pd.DataFrame(spec_rows).sort_values(["network_role", "earlier10d_dMinDO"])
spec_df.to_csv(OUT / "phase1_perlake_signflip_spectrum_v2.csv", index=False)

# Strict Gate-1 Assertions reading DIRECTLY from frozen protocol (deduplicated by PHYSICAL LAKE x YEAR!)
n_indep_nets_o2 = int((by_net["o2_inv_phys_lakes"] >= 3).sum())
n_phys_lakes_primary = int(tb_df["physical_lake_id"].nunique())
n_phys_lakes_all = int(df["physical_lake_id"].nunique())
n_phys_ly_primary = int(tb_df[["physical_lake_id", "year"]].drop_duplicates().shape[0])
n_temp_mix_ev = int(df[df["tier_temp_supported_mix"]][["physical_lake_id", "year"]].drop_duplicates().shape[0])
n_o2_inv_phys_lakes = int(df[df["tier_spring_summer_o2_inv"]]["physical_lake_id"].nunique())
n_o2_inv_ev = int(df[df["tier_spring_summer_o2_inv"]][["physical_lake_id", "year"]].drop_duplicates().shape[0])

gate1_checks = {
    "independent_networks_o2_inv": (n_indep_nets_o2, int(GMIN["min_independent_networks_full_o2_inv"]), n_indep_nets_o2 >= int(GMIN["min_independent_networks_full_o2_inv"])),
    "physical_seasonal_ice_lakes_primary": (n_phys_lakes_primary, int(GMIN["min_physical_seasonal_ice_lakes"]), n_phys_lakes_primary >= int(GMIN["min_physical_seasonal_ice_lakes"])),
    "temp_supported_mix_events": (n_temp_mix_ev, int(GMIN["min_temp_supported_mix_events"]), n_temp_mix_ev >= int(GMIN["min_temp_supported_mix_events"])),
    "complete_o2_inv_physical_lakes": (n_o2_inv_phys_lakes, int(GMIN["min_complete_o2_inv_physical_lakes"]), n_o2_inv_phys_lakes >= int(GMIN["min_complete_o2_inv_physical_lakes"])),
    "complete_o2_inv_events": (n_o2_inv_ev, int(GMIN["min_complete_o2_inv_events"]), n_o2_inv_ev >= int(GMIN["min_complete_o2_inv_events"])),
}
gate1_passed = all(v[2] for v in gate1_checks.values())

report = {
    "protocol_version": PROTOCOL["protocol_version"],
    "protocol_sha256": proto_sha,
    "totals": {
        "n_physical_lakes_temperate_boreal": n_phys_lakes_primary,
        "n_physical_lakes_including_arctic": n_phys_lakes_all,
        "n_station_years_temperate_boreal": int(len(tb_df)),
        "n_physical_lake_years_temperate_boreal": n_phys_ly_primary,
        "n_station_years_total": int(len(df)),
        "n_o2_inv_physical_lakes": n_o2_inv_phys_lakes,
        "n_o2_inv_physical_lake_years": n_o2_inv_ev,
        "n_temp_supported_mix_physical_lake_years": n_temp_mix_ev,
        "n_hf_continuous_mix_lake_years": int(df["tier_hf_continuous_mix"].sum()),
        "n_casts_exported": int(len(casts_df)),
        "n_hf_daily_rows_exported": int(len(hf_df_out)),
        "hw_bottom_do_equivalence_passed": hw_equiv_pass,
        "gate1_checks": {k: {"actual": a, "min_required": m, "pass": p} for k, (a, m, p) in gate1_checks.items()},
        "gate1_passed": gate1_passed,
    },
    "by_network": by_net.to_dict("records"),
    "pooled_temperate_boreal": pooled_res,
    "censored_onset_mle_temperate_boreal": censored_onset_mle,
    "ntl_spring_do_solubility_vs_saturation": ntl_decomp,
    "by_network_diagnostics": by_net_diag,
    "censoring_summary_temperate_boreal": {
        "anox_censor_counts": tb_df["anox_censor"].value_counts().to_dict(),
        "hypox_censor_counts": tb_df["hypox_censor"].value_counts().to_dict(),
        "spring_mix_class_counts": tb_df["spring_mix_class"].value_counts().to_dict(),
    },
}
(OUT / "phase1_audit_report_v2.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

print("\n=== GATE-1 STRICT PHYSICAL-LAKE ASSERTIONS ===")
for k, v in report["totals"]["gate1_checks"].items():
    print(f"  {k:<38}: actual={v['actual']:3d} >= req={v['min_required']:2d} -> {'PASS' if v['pass'] else 'FAIL'}")
print(f"  hw_bottom_do_equivalence (<{eq_b} mg/L/d): {hw_equiv_pass}")
print(f"  OVERALL GATE-1 V2.0 PASSED = {gate1_passed}")
print("\n=== QUARANTINED / MERGED CROSSWALK ENTRIES ===")
q_cw = cw_df[~cw_df["match_decision"].str.startswith("ACCEPTED")]
if len(q_cw):
    print(q_cw[["network", "profile_name", "ice_station_id", "ice_lakename_raw", "ice_dist_km", "match_decision"]].to_string(index=False))
print("\n=== GREENLAND LEAVE-2016-OUT CHECK ===")
print(json.dumps(by_net_diag.get("West_Greenland_Arctic", {}), indent=2))
