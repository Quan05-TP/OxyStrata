#!/usr/bin/env python3
"""P0-5 Step 2: Fetch exact native 0.5 deg x 0.625 deg MERRA-2 daily meteorology from NASA POWER
for all 551 observational probe lakes (fixing the 0.5-deg longitude rounding error flagged in audit).

Writes to `raw/nasa_power_native_cells/` + provenance manifest `raw/nasa_power_native_manifest.json`.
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

ROOT = pathlib.Path(r"d:\Gemini project\nature_probe_global_obs")
CAT_CSV = ROOT / "processed" / "all_lakes_with_merra2_regime.csv"
OUT_DIR = ROOT / "raw" / "nasa_power_native_cells"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_JSON = ROOT / "raw" / "nasa_power_native_manifest.json"

POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
HEADERS = {"User-Agent": "OxyStrata-Scientific-Audit/1.0"}


def fetch_native_cell(lat_c: float, lon_c: float) -> dict:
    tag = f"{lat_c:.2f}_{lon_c:.3f}"
    out_p = OUT_DIR / f"{tag}.npz"
    if out_p.exists():
        z = np.load(out_p, allow_pickle=False)
        h = hashlib.sha256(z["tmean"].tobytes() + z["tmax"].tobytes() + z["wind"].tobytes()).hexdigest()[:16]
        return {"cell_tag": tag, "lat": lat_c, "lon": lon_c, "n_days": int(len(z["dates"])), "elevation": float(z["elevation"]), "series_hash": h, "cached": True}

    params = {
        "parameters": "T2M,T2M_MAX,WS10M",
        "community": "RE",
        "longitude": f"{lon_c:.4f}",
        "latitude": f"{lat_c:.4f}",
        "start": "19810101",
        "end": "20251231",
        "format": "JSON",
    }
    url = POWER_URL + "?" + urllib.parse.urlencode(params)
    data = None
    last_err = None
    for attempt in range(5):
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
    tmean = np.array([float(p["T2M"][k]) for k in keys], dtype=np.float32)
    tmax = np.array([float(p["T2M_MAX"][k]) for k in keys], dtype=np.float32)
    wind = np.array([float(p["WS10M"][k]) for k in keys], dtype=np.float32)
    # Replace NASA POWER -999 fill values via linear interpolation if any at tail
    for arr in (tmean, tmax, wind):
        bad = arr <= -900.0
        if np.any(bad):
            good_i = np.flatnonzero(~bad)
            arr[bad] = np.interp(np.flatnonzero(bad), good_i, arr[good_i]).astype(np.float32)

    np.savez_compressed(out_p, dates=dates, tmean=tmean, tmax=tmax, wind=wind, elevation=np.float64(elev))
    h = hashlib.sha256(tmean.tobytes() + tmax.tobytes() + wind.tobytes()).hexdigest()[:16]
    return {"cell_tag": tag, "lat": lat_c, "lon": lon_c, "n_days": int(len(dates)), "elevation": elev, "series_hash": h, "cached": False}


def main():
    t0 = time.perf_counter()
    cat = pd.read_csv(CAT_CSV)
    cat["nat_lat"] = np.round(cat["lat"] * 2.0) / 2.0
    cat["nat_lon"] = np.round(cat["lon"] / 0.625) * 0.625
    cells = sorted({(float(r.nat_lat), float(r.nat_lon)) for r in cat[["nat_lat", "nat_lon"]].drop_duplicates().itertuples(index=False)})
    print(f"[MERRA-2 Native Repair] Fetching {len(cells)} native 0.5x0.625 cells from NASA POWER...", flush=True)

    metas = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_native_cell, la, lo) for la, lo in cells]
        done = 0
        for fut in as_completed(futs):
            metas.append(fut.result())
            done += 1
            if done % 20 == 0 or done == len(cells):
                print(f"  progress {done}/{len(cells)} cells", flush=True)

    uniq_hashes = len({m["series_hash"] for m in metas})
    manifest = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_native_cells": len(metas),
        "n_unique_series_hashes": uniq_hashes,
        "cells": sorted(metas, key=lambda x: x["cell_tag"]),
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MERRA-2 Native Repair DONE] {len(metas)} cells fetched ({uniq_hashes} unique series hashes) in {manifest['elapsed_sec']}s!")


if __name__ == "__main__":
    main()
