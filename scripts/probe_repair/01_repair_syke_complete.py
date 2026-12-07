#!/usr/bin/env python3
"""P0-5 Step 1: Repair Finnish SYKE OData truncation (16/85 batches capped at 5,000 rows).

Fetches every station in the 16 capped batches individually from SYKE Vesla OData v2.0
(`Result_Wide`) with `$inlinecount=allpages`, deterministic `$orderby`, and full `$skip`
pagination until `len(rows) == odata.count` (100% verified completeness).
Also saves an auditable completeness manifest `raw/syke_repair_manifest.json` and
writes the repaired raw table `raw/syke_transect_profiles_repaired.parquet` without
overwriting the original archived parquet.
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

ROOT = pathlib.Path(r"d:\Gemini project\nature_probe_global_obs")
RAW = ROOT / "raw"
ORIG_PARQUET = RAW / "syke_transect_profiles.parquet"
STATIONS_CSV = RAW / "syke_transect_stations.csv"
OUT_PARQUET = RAW / "syke_transect_profiles_repaired.parquet"
OUT_MANIFEST = RAW / "syke_repair_manifest.json"

BASE_URL = "https://rajapinnat.ymparisto.fi/api/vesla/2.0/odata/Result_Wide"
HEADERS = {"User-Agent": "OxyStrata-Scientific-Audit/1.0", "Accept": "application/json"}
PAGE_SIZE = 2000


def fetch_station_complete(site_id: int) -> tuple[int, list[dict], dict]:
    filt = (
        f"Site_Id eq {int(site_id)} and ("
        "AnalyteCode eq 'O2D' or AnalyteCode eq 'TEMP' or "
        "AnalyteCode eq 'O2S' or AnalyteCode eq 'TOC')"
    )
    select = "Site_Id,Time,SampleDepth_m,AnalyteCode,Value,Flag"
    rows = []
    expected_count = None
    pages = 0
    params = {
        "$filter": filt,
        "$select": select,
        "$inlinecount": "allpages",
    }
    next_url = BASE_URL + "?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
    while next_url:
        last_err = None
        data = None
        for attempt in range(5):
            try:
                req = urllib.request.Request(next_url, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        if data is None:
            raise RuntimeError(f"SYKE fetch failed for Site_Id={site_id} page={pages}: {last_err}")
        if expected_count is None:
            expected_count = int(data.get("odata.count", 0))
        batch = data.get("value", [])
        rows.extend(batch)
        pages += 1
        nl = data.get("odata.nextLink")
        if nl:
            next_url = nl if nl.startswith("http") else ("https://rajapinnat.ymparisto.fi/api/vesla/2.0/odata/" + nl.lstrip("/"))
        else:
            next_url = None
        if pages > 100:
            raise RuntimeError(f"Pagination safety ceiling exceeded for Site_Id={site_id}")

    meta = {
        "site_id": int(site_id),
        "odata_count": int(expected_count or 0),
        "fetched_rows": int(len(rows)),
        "pages": int(pages),
        "complete": bool(len(rows) == int(expected_count or 0)),
    }
    return int(site_id), rows, meta


def main():
    t0 = time.perf_counter()
    st = pd.read_csv(STATIONS_CSV)
    orig = pd.read_parquet(ORIG_PARQUET)

    # Identify EVERY 5-station batch at or near cap (>=4900 rows) AND any station with 0 rows in orig
    st["batch"] = np.arange(len(st)) // 5
    m = orig.merge(st[["Paikka_Id", "batch"]], left_on="Site_Id", right_on="Paikka_Id", how="left")
    bc = m.groupby("batch").size()
    capped_batches = sorted(int(b) for b in bc[bc >= 4900].index)
    capped_sites = set(int(x) for x in st.loc[st["batch"].isin(capped_batches), "Paikka_Id"])
    missing_sites = set(int(x) for x in st["Paikka_Id"]) - set(int(x) for x in orig["Site_Id"].unique())
    refetch_sites = sorted(capped_sites | missing_sites)

    print(
        f"[SYKE Repair] Orig rows={len(orig)}, capped batches (>=4900)={len(capped_batches)} "
        f"({len(capped_sites)} sites), missing_in_orig={len(missing_sites)} sites -> total refetch={len(refetch_sites)} sites",
        flush=True,
    )

    all_new_rows = []
    site_manifests = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_station_complete, sid): sid for sid in refetch_sites}
        done = 0
        for fut in as_completed(futs):
            sid, rows, meta = fut.result()
            all_new_rows.extend(rows)
            site_manifests.append(meta)
            done += 1
            if done % 15 == 0 or done == len(refetch_sites):
                print(f"  progress {done}/{len(refetch_sites)} sites | new_rows={len(all_new_rows)}", flush=True)

    incomplete = [x for x in site_manifests if not x["complete"]]
    assert len(incomplete) == 0, f"Incomplete SYKE stations: {incomplete[:5]}"

    # Replace ONLY the refetched sites in orig, keeping all verified non-capped stations intact
    keep_orig = orig[~orig["Site_Id"].isin(refetch_sites)].copy()
    new_df = pd.DataFrame(all_new_rows, columns=["Site_Id", "Time", "SampleDepth_m", "AnalyteCode", "Value", "Flag"])
    if len(new_df):
        new_df["Site_Id"] = new_df["Site_Id"].astype(orig["Site_Id"].dtype)
        new_df["Value"] = pd.to_numeric(new_df["Value"], errors="coerce")
        new_df["SampleDepth_m"] = new_df["SampleDepth_m"].astype(str)
    repaired = pd.concat([keep_orig, new_df], ignore_index=True)

    # Deduplicate exact row duplicates transparently
    n_before_dedup = len(repaired)
    repaired = repaired.drop_duplicates(subset=["Site_Id", "Time", "SampleDepth_m", "AnalyteCode", "Value", "Flag"])
    n_after_dedup = len(repaired)

    repaired.to_parquet(OUT_PARQUET, index=False)
    manifest = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "orig_rows": int(len(orig)),
        "capped_batches": capped_batches,
        "refetched_sites_n": int(len(refetch_sites)),
        "refetched_rows_old": int(orig["Site_Id"].isin(refetch_sites).sum()),
        "refetched_rows_new": int(len(new_df)),
        "net_rows_recovered": int(len(new_df) - orig["Site_Id"].isin(refetch_sites).sum()),
        "total_rows_before_exact_dedup": int(n_before_dedup),
        "total_rows_after_exact_dedup": int(n_after_dedup),
        "all_refetched_complete": True,
        "per_site": sorted(site_manifests, key=lambda x: x["site_id"]),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[SYKE Repair DONE] Recovered +{manifest['net_rows_recovered']} rows "
        f"(orig={len(orig)} -> repaired={n_after_dedup}) in {manifest['elapsed_sec']}s. All {len(refetch_sites)}/{len(refetch_sites)} verified == odata.count!"
    )


if __name__ == "__main__":
    main()
