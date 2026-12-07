#!/usr/bin/env python3
r"""Step 4B: Fetch 100% Native 0.5 deg x 0.625 deg MERRA-2/CERES Daily Meteorology (2014-2023)
from NASA POWER API for ALL 280 Global Extratropical Freshwater Lakes & Assign Physical Regimes.

Outputs:
  - d:\Gemini project\nature_sod_manuscript\.v11_work\phase3_280\phase3_weather_280lakes_2014_2023.npz
  - d:\Gemini project\nature_sod_manuscript\data\ng90_cohort_280lakes_global.csv
  - d:\Gemini project\nature_sod_manuscript\.v11_work\phase3_280\weather_280_provenance.json
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
IN_CSV = ROOT / ".v11_work" / "cohort_280lakes_preweather.csv"
OUT_DIR = ROOT / ".v11_work" / "phase3_280"
CACHE_DIR = OUT_DIR / "native_power_cells_2014_2023"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

OUT_COHORT = ROOT / "data" / "ng90_cohort_280lakes_global.csv"
OUT_NPZ = OUT_DIR / "phase3_weather_280lakes_2014_2023.npz"
OUT_PROV = OUT_DIR / "weather_280_provenance.json"

POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
HEADERS = {"User-Agent": "OxyStrata-GeoGate-Global280/1.0"}


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin(np.radians(lat2 - lat1) / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def fetch_cell_2014_2023(lat_c: float, lon_c: float) -> dict:
    tag = f"{lat_c:.2f}_{lon_c:.3f}"
    cp = CACHE_DIR / f"{tag}.npz"
    if cp.exists():
        z = np.load(cp, allow_pickle=False)
        # Only trust cached SW if already verified in W/m2 (mean > 40 W/m2)!
        if float(np.mean(z["sw"])) > 40.0:
            return {
                "tag": tag, "lat": lat_c, "lon": lon_c, "elev": float(z["elevation"]),
                "dates": z["dates"], "air": z["air"], "wind": z["wind"], "sw": z["sw"], "rh": z["rh"],
            }

    params = {
        "parameters": "T2M,WS10M,ALLSKY_SFC_SW_DWN,RH2M",
        "community": "RE",
        "longitude": f"{lon_c:.4f}",
        "latitude": f"{lat_c:.4f}",
        "start": "20140101",
        "end": "20231231",
        "format": "JSON",
    }
    url = POWER_URL + "?" + urllib.parse.urlencode(params)
    data = None
    last_err = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    if data is None:
        raise RuntimeError(f"NASA POWER failed for {tag}: {last_err}")

    p = data["properties"]["parameter"]
    elev = float(data["geometry"]["coordinates"][2])
    keys = sorted(p["T2M"].keys())
    dates = np.array([f"{k[:4]}-{k[4:6]}-{k[6:8]}" for k in keys], dtype="<U10")

    def clean_arr(dmap, lo, hi, scale=1.0):
        arr = np.array([float(dmap[k]) for k in keys], dtype=np.float64)
        bad = (arr <= -900.0) | ~np.isfinite(arr)
        if np.any(bad):
            gi = np.flatnonzero(~bad)
            arr[bad] = np.interp(np.flatnonzero(bad), gi, arr[gi])
        return np.clip(arr * scale, lo, hi).astype(np.float32)

    air = clean_arr(p["T2M"], -65.0, 50.0, 1.0)
    wind = clean_arr(p["WS10M"], 0.2, 35.0, 1.0)
    # NASA POWER RE community returns ALLSKY_SFC_SW_DWN in kW-hr/m^2/day -> multiply by 1000/24 = 41.6667 to W/m^2!
    sw_unit = str(data.get("parameters", {}).get("ALLSKY_SFC_SW_DWN", {}).get("units", "")).lower()
    if "kw" in sw_unit:
        sw_scale = 1000.0 / 24.0
    elif "mj" in sw_unit:
        sw_scale = 1.0e6 / 86400.0
    else:
        # Fallback auto-check on raw median (< 15 means kWh/m2/d or MJ/m2/d, never W/m2!)
        raw_vals = [float(v) for v in p["ALLSKY_SFC_SW_DWN"].values() if float(v) > -900.0]
        sw_scale = (1000.0 / 24.0) if (np.median(raw_vals) < 15.0) else 1.0
    sw = clean_arr(p["ALLSKY_SFC_SW_DWN"], 5.0, 450.0, sw_scale)
    rh = clean_arr(p["RH2M"], 10.0, 99.0, 1.0)

    np.savez_compressed(cp, dates=dates, air=air, wind=wind, sw=sw, rh=rh, elevation=np.float64(elev))
    return {"tag": tag, "lat": lat_c, "lon": lon_c, "elev": elev, "dates": dates, "air": air, "wind": wind, "sw": sw, "rh": rh}


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(IN_CSV)
    df["nat_lat"] = np.round(df["lat"] * 2.0) / 2.0
    df["nat_lon"] = np.round(df["lon"] / 0.625) * 0.625
    cells = sorted({(round(float(r.nat_lat), 2), round(float(r.nat_lon), 3)) for r in df[["nat_lat", "nat_lon"]].drop_duplicates().itertuples(index=False)})
    print(f"[Weather 280] Fetching {len(cells)} native 0.5x0.625 MERRA-2/CERES cells (2014-2023) for {len(df)} lakes...", flush=True)

    results = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(fetch_cell_2014_2023, la, lo): (la, lo) for la, lo in cells}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results[(res["lat"], res["lon"])] = res
            done += 1
            if done % 30 == 0 or done == len(cells):
                print(f"  progress {done}/{len(cells)} native cells", flush=True)

    ordered = [results[k] for k in cells]
    key_to_wj = {k: i for i, k in enumerate(cells)}
    dates_str = ordered[0]["dates"]
    dates = pd.to_datetime(dates_str)
    T = len(dates_str)
    C = len(ordered)
    assert T == 3652, f"Expected 3652 days (2014-2023), got {T}"

    air_m = np.column_stack([r["air"] for r in ordered]).astype(np.float32)
    wind_m = np.column_stack([r["wind"] for r in ordered]).astype(np.float32)
    sw_m = np.column_stack([r["sw"] for r in ordered]).astype(np.float32)
    rh_m = np.column_stack([r["rh"] for r in ordered]).astype(np.float32)
    cell_lat = np.array([r["lat"] for r in ordered], dtype=np.float64)
    cell_lon = np.array([r["lon"] for r in ordered], dtype=np.float64)
    cell_elev = np.array([r["elev"] for r in ordered], dtype=np.float64)

    # Sanity-check SW mean (should be ~70-240 W/m2 globally, never ~3-6 kWh!)
    assert 50.0 < float(np.mean(sw_m)) < 250.0, f"SW unit sanity failed: mean={np.mean(sw_m)}"
    assert np.isfinite(air_m).all() and np.isfinite(wind_m).all() and np.isfinite(sw_m).all() and np.isfinite(rh_m).all()

    # Assign wj, distance, elevation-adjusted winter/summer/annual T, and 4 physical thermal regimes!
    m_nh_w = dates.month.isin([12, 1, 2])
    m_sh_w = dates.month.isin([6, 7, 8])
    m_nh_s = dates.month.isin([6, 7, 8])
    m_sh_s = dates.month.isin([12, 1, 2])

    wjs, wdists, t_wints, t_sums, t_anns, regimes, zrefs = [], [], [], [], [], [], []
    # Keep consistent lake-level temperature lapse adjustment ONLY for regime classification (forcing passed identically to all 3 models!)
    for r in df.itertuples(index=False):
        k = (round(float(r.nat_lat), 2), round(float(r.nat_lon), 3))
        wj = key_to_wj[k]
        wjs.append(wj)
        wdists.append(round(float(haversine_km(r.lat, r.lon, k[0], k[1])), 2))
        ta = air_m[:, wj].astype(np.float64)
        lapse = -0.0065 * (float(r.elev_m) - float(cell_elev[wj]))
        tw = float(np.mean(ta[m_nh_w if r.hemisphere == "NH" else m_sh_w])) + lapse
        ts = float(np.mean(ta[m_nh_s if r.hemisphere == "NH" else m_sh_s])) + lapse
        tann = float(np.mean(ta)) + lapse
        t_wints.append(round(tw, 3))
        t_sums.append(round(ts, 3))
        t_anns.append(round(tann, 3))
        # Physical thermal regime taxonomy (consistent across all 280 lakes)
        if (float(r.elev_m) >= 1400.0 and tw < 0.0) or (float(r.elev_m) >= 950.0 and r.macro_region in ("QTP_CentralAsia", "Europe") and tw < -2.0):
            rg = "High_Alpine_Long_Ice"
        elif tw >= 0.0:
            rg = "Marginal_Ice_Warm_Monomictic"
        elif (abs(float(r.lat)) >= 60.5 and tw <= -6.0) or (abs(float(r.lat)) >= 58.0 and ts <= 14.5) or tw <= -13.0:
            rg = "Arctic_Subarctic_Short_Isolation"
        else:
            rg = "Temperate_Boreal_Seasonal_Ice"
        regimes.append(rg)
        # Common hypolimnetic reference depth zref_common_m = 0.50 * H (clean analytical parity across all 3 models!)
        zrefs.append(round(0.50 * float(r.H), 3))

    df["wj"] = wjs
    df["w_dist_km"] = wdists
    df["t_wint_C"] = t_wints
    df["t_sum_C"] = t_sums
    df["t_ann_C"] = t_anns
    df["regime"] = regimes
    df["zref_common_m"] = zrefs

    df.to_csv(OUT_COHORT, index=False)
    np.savez_compressed(
        OUT_NPZ,
        dates=dates_str,
        cell_lat=cell_lat,
        cell_lon=cell_lon,
        cell_elev=cell_elev,
        air=air_m,
        wind=wind_m,
        sw=sw_m,
        rh=rh_m,
    )
    prov = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_lakes": int(len(df)),
        "n_native_cells": int(C),
        "max_cell_dist_km": float(df["w_dist_km"].max()),
        "median_cell_dist_km": float(df["w_dist_km"].median()),
        "sw_mean_wm2": round(float(np.mean(sw_m)), 2),
        "regime_counts": df["regime"].value_counts().to_dict(),
        "macro_region_counts": df["macro_region"].value_counts().to_dict(),
        "regime_x_macro": pd.crosstab(df["macro_region"], df["regime"]).to_dict(),
    }
    OUT_PROV.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"[Weather 280 DONE] {len(df)} lakes, {C} native cells, max_dist={prov['max_cell_dist_km']} km, SW_mean={prov['sw_mean_wm2']} W/m2 in {prov['elapsed_sec']}s!")
    print("\nRegime x Macro-Region table:")
    print(pd.crosstab(df["macro_region"], df["regime"], margins=True).to_string())


if __name__ == "__main__":
    main()
