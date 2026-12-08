#!/usr/bin/env python3
"""Fetch real daily MERRA-2 PRECTOTCORR (mm/day, 2014-2023) from NASA POWER for all 266 native cells
used by the 261-lake global benchmark, saving into .v11_work/ng95_revision/prectotcorr_266cells_2014_2023.npz.
Also fetches 2014-2023 full daily meteorology (T2M, WS10M, ALLSKY_SFC_SW_DWN, RH2M, PRECTOTCORR) for the
independent seasonally ice-covered True-Arctic SYKE validation lake Pallasjarvi (68.03 N, 24.18 E)
and Cold-Boreal SYKE Paajarvi (61.06 N, 25.13 E).
"""
from __future__ import annotations

import concurrent.futures
import json
import pathlib
import time
import urllib.request
import numpy as np
import pandas as pd

ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
P3 = ROOT / ".v11_work" / "phase3_280"
OUT = ROOT / ".v11_work" / "ng95_revision"
OUT.mkdir(parents=True, exist_ok=True)


def fetch_one_precip(idx_lat_lon):
    idx, lat, lon = idx_lat_lon
    url = (
        f"https://power.larc.nasa.gov/api/temporal/daily/point?"
        f"parameters=PRECTOTCORR&community=RE&longitude={lon:.4f}&latitude={lat:.4f}"
        f"&start=20140101&end=20231231&format=JSON"
    )
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "OxyStrata-NG95/1.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                d = json.loads(resp.read().decode("utf-8"))
                pm = d["properties"]["parameter"]["PRECTOTCORR"]
                keys = sorted(pm.keys())
                vals = np.array([max(0.0, float(pm[k])) if float(pm[k]) > -90 else 0.0 for k in keys], dtype=np.float64)
                return idx, vals, None
        except Exception as e:
            time.sleep(1.5 * (attempt + 1))
            err = str(e)
    return idx, None, err


def fetch_full_point(name, lat, lon):
    url = (
        f"https://power.larc.nasa.gov/api/temporal/daily/point?"
        f"parameters=T2M,WS10M,ALLSKY_SFC_SW_DWN,RH2M,PRECTOTCORR&community=RE"
        f"&longitude={lon:.4f}&latitude={lat:.4f}&start=20140101&end=20231231&format=JSON"
    )
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "OxyStrata-NG95/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                d = json.loads(resp.read().decode("utf-8"))
                p = d["properties"]["parameter"]
                elev = float(d["geometry"]["coordinates"][2])
                keys = sorted(p["T2M"].keys())
                def arr(k):
                    v = np.array([float(p[k][dt]) for dt in keys], dtype=np.float64)
                    bad = v < -90
                    if bad.any():
                        v[bad] = np.nan
                        v = pd.Series(v).interpolate().bfill().ffill().to_numpy()
                    return v
                out = OUT / f"met_{name}_2014_2023.npz"
                np.savez_compressed(
                    out,
                    dates=np.array([f"{k[:4]}-{k[4:6]}-{k[6:8]}" for k in keys]),
                    air=arr("T2M"), wind=np.maximum(0.2, arr("WS10M")),
                    sw=np.maximum(0.0, arr("ALLSKY_SFC_SW_DWN") * 11.574074),  # MJ/m2/d -> W/m2
                    rh=np.clip(arr("RH2M"), 5.0, 100.0),
                    pr_mm_d=np.maximum(0.0, arr("PRECTOTCORR")),
                    elevation=elev,
                )
                print(f"  [MET OK] {name}: elev={elev:.1f}m, Tmean={arr('T2M').mean():.2f}C, SWmean={arr('ALLSKY_SFC_SW_DWN').mean()*11.574:.1f} W/m2, PR={arr('PRECTOTCORR').mean():.2f} mm/d", flush=True)
                return True
        except Exception as e:
            time.sleep(2.0 * (attempt + 1))
    print(f"  [MET FAIL] {name}", flush=True)
    return False


def main():
    t0 = time.perf_counter()
    # 1. Fetch full meteorology for SYKE True-Arctic Pallasjarvi & Cold-Boreal Paajarvi & Lappajarvi
    for nm, la, lo in [("pallasjarvi", 68.0301, 24.1813), ("paajarvi", 61.0578, 25.1275), ("lappajarvi", 63.1035, 23.6369)]:
        if not (OUT / f"met_{nm}_2014_2023.npz").exists():
            fetch_full_point(nm, la, lo)

    # 2. Fetch PRECTOTCORR for all 266 weather cells (unique cells used by 261 audited lakes)
    out_npz = OUT / "prectotcorr_266cells_2014_2023.npz"
    if out_npz.exists():
        print(f"[SKIP] {out_npz} already exists")
        return
    wz = np.load(P3 / "phase3_weather_280lakes_2014_2023.npz", allow_pickle=True)
    coh = pd.read_csv(ROOT / "data" / "ng90_cohort_280lakes_global.csv")
    active_wjs = sorted(set(coh["wj"].astype(int).tolist()))
    n_days = len(wz["dates"])
    n_cells = len(wz["cell_lat"])
    pr_mat = np.zeros((n_days, n_cells), dtype=np.float64)
    tasks = [(j, float(wz["cell_lat"][j]), float(wz["cell_lon"][j])) for j in active_wjs]
    print(f"[FETCH] Fetching daily MERRA-2 PRECTOTCORR for {len(tasks)} active native cells (2014-2023)...", flush=True)
    ok = 0
    fails = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for idx, vals, err in ex.map(fetch_one_precip, tasks):
            if vals is not None and len(vals) == n_days:
                pr_mat[:, idx] = vals
                ok += 1
            else:
                fails.append((idx, err))
            if (ok + len(fails)) % 50 == 0:
                print(f"  progress: {ok}/{len(tasks)} OK ({len(fails)} fails) in {time.perf_counter()-t0:.1f}s", flush=True)
    # Retry any transient fails sequentially
    if fails:
        print(f"  Retrying {len(fails)} cells...", flush=True)
        for idx, _ in fails:
            _, vals, err = fetch_one_precip((idx, float(wz["cell_lat"][idx]), float(wz["cell_lon"][idx])))
            if vals is not None and len(vals) == n_days:
                pr_mat[:, idx] = vals
                ok += 1
            else:
                print(f"    STILL FAILED cell {idx}: {err}", flush=True)
    np.savez_compressed(out_npz, dates=wz["dates"], pr_mm_d=pr_mat, active_wjs=np.array(active_wjs))
    print(f"[DONE] Saved {out_npz} ({ok}/{len(tasks)} cells OK, mean={pr_mat[:, active_wjs].mean():.2f} mm/d) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
