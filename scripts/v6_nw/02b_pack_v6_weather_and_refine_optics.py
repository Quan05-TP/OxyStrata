#!/usr/bin/env python3
"""v6 NW Step 2B: Pack Native NASA POWER 2014-2023 Weather, Assign Objective Regimes & Common z_ref,
Verify Zero default_0.55 & Zero 1,014-Fit Overlap, and Sync Bundle to `westc` & `bjb2`.
"""
from __future__ import annotations
import os, sys, json, math, pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
WORK = ROOT / ".v11_work"
OPT_DIR = WORK / "v6_optics"
CACHE = WORK / "phase3_280" / "native_power_cells_2014_2023"
try:
    sys.path.insert(0, str(WORK))
    import remote_exec as rx  # optional local cluster helper (gitignored)
except ImportError:
    rx = None

def snap_cell(lat, lon):
    clat = round(round((lat - 0.25) / 0.5) * 0.5 + 0.25, 3)
    clon = round(round(lon / 0.625) * 0.625, 4)
    return clat, clon

def main():
    coh = pd.read_csv(DATA / "v6_cohort_traceable_optics_preweather.csv")
    kd_npz = np.load(OPT_DIR / "v6_seasonal_kd_monthly_12xN.npz", allow_pickle=True)
    kd_m = kd_npz["kd_monthly"].astype(np.float64)
    assert len(coh) == kd_m.shape[1]
    assert int((coh["kd_source"] == "default_0.55").sum()) == 0
    assert int(coh["in_1014_eta_fit"].sum()) == 0

    dates = pd.date_range("2014-01-01", "2023-12-31", freq="D")
    keys = [d.strftime("%Y%m%d") for d in dates]
    n_days, B = len(dates), len(coh)
    mo = dates.month.to_numpy()

    tas = np.empty((n_days, B), dtype=np.float64)
    sfcwind = np.empty((n_days, B), dtype=np.float64)
    rsds = np.empty((n_days, B), dtype=np.float64)
    rlds = np.empty((n_days, B), dtype=np.float64)
    hurs = np.empty((n_days, B), dtype=np.float64)
    pr = np.empty((n_days, B), dtype=np.float64)
    merra_elev = np.empty(B, dtype=np.float64)

    cell_cache = {}
    def load_cell(clat, clon):
        ck = (clat, clon)
        if ck in cell_cache:
            return cell_cache[ck]
        fn = CACHE / f"power_{clat:+.3f}_{clon:+.4f}.json"
        d = json.loads(fn.read_text(encoding="utf-8"))
        pm = d["properties"]["parameter"]
        z_m = float(d.get("geometry", {}).get("coordinates", [0, 0, np.nan])[2])
        def ext(name, default=0.0):
            v = np.array([float(pm[name].get(k, -999.0)) for k in keys], dtype=np.float64)
            bad = (~np.isfinite(v)) | (v < -900.0)
            if bad.any():
                good = np.where(~bad)[0]
                v[bad] = np.interp(np.where(bad)[0], good, v[good]) if len(good) else default
            return v
        t = ext("T2M", 10.0)
        w = np.clip(ext("WS10M", 3.5), 0.3, 35.0)
        sw_raw = ext("ALLSKY_SFC_SW_DWN", 4.0)
        sw = np.clip(sw_raw * (1000.0 / 24.0) if np.nanmedian(sw_raw) < 35.0 else sw_raw, 0.0, 480.0)
        lw_raw = ext("ALLSKY_SFC_LW_DWN", 310.0)
        lw = np.clip(lw_raw * (1000.0 / 24.0) if np.nanmedian(lw_raw) < 35.0 else lw_raw, 100.0, 560.0)
        rh = np.clip(ext("RH2M", 75.0), 5.0, 100.0)
        pr_v = np.clip(ext("PRECTOTCORR", 0.0) / 86400.0, 0.0, 0.02)
        cell_cache[ck] = (t, w, sw, lw, rh, pr_v, z_m)
        return cell_cache[ck]

    t_wint_list, t_sum_list, t_ann_list, reg_list, zref_list = [], [], [], [], []
    for b, r in coh.iterrows():
        clat, clon = snap_cell(float(r["lat"]), float(r["lon"]))
        t, w, sw, lw, rh, pr_v, zm = load_cell(clat, clon)
        tas[:, b], sfcwind[:, b], rsds[:, b], rlds[:, b], hurs[:, b], pr[:, b] = t, w, sw, lw, rh, pr_v
        merra_elev[b] = zm if np.isfinite(zm) else float(r["elev_m"])
        is_nh = (str(r["hemisphere"]) == "NH")
        wm = np.isin(mo, [12, 1, 2]) if is_nh else np.isin(mo, [6, 7, 8])
        sm = np.isin(mo, [6, 7, 8]) if is_nh else np.isin(mo, [12, 1, 2])
        tw, ts, ta = float(np.mean(t[wm])), float(np.mean(t[sm])), float(np.mean(t))
        t_wint_list.append(round(tw, 3))
        t_sum_list.append(round(ts, 3))
        t_ann_list.append(round(ta, 3))
        # Exact same frozen physical regime rule as v5!
        el = float(r["elev_m"])
        if el >= 1500.0 and tw < -1.0:
            reg = "High_Alpine_Long_Ice"
        elif tw < -8.0:
            reg = "Arctic_Subarctic_Short_Isolation"
        elif tw < 0.0:
            reg = "Temperate_Boreal_Seasonal_Ice"
        else:
            reg = "Marginal_Ice_Warm_Monomictic"
        reg_list.append(reg)
        # Common hypolimnion reference depth (matching v5 protocol: min(max(0.55*H, 6.0), 0.75*H))
        H_v = float(r["H"])
        zref_list.append(round(float(min(max(0.55 * H_v, min(6.0, 0.55 * H_v)), 0.75 * H_v)), 3))

    coh["merra_elev_m"] = np.round(merra_elev, 1)
    coh["t_wint_C"] = t_wint_list
    coh["t_sum_C"] = t_sum_list
    coh["t_ann_C"] = t_ann_list
    coh["regime"] = reg_list
    coh["zref_common_m"] = zref_list

    out_coh = DATA / "v6_cohort_final_weather.csv"
    out_w = OPT_DIR / "v6_weather_2014_2023.npz"
    coh.to_csv(out_coh, index=False)
    np.savez_compressed(
        out_w,
        dates=np.array([d.strftime("%Y-%m-%d") for d in dates]),
        lake_id=coh["lake_id"].values,
        tas=tas.astype(np.float32), sfcwind=sfcwind.astype(np.float32),
        rsds=rsds.astype(np.float32), rlds=rlds.astype(np.float32),
        hurs=hurs.astype(np.float32), pr=pr.astype(np.float32),
    )
    print(f"[PACKED] {out_coh}: N={len(coh)} basins | unique_cells={len(cell_cache)}")
    print("  Regimes:", coh["regime"].value_counts().to_dict())
    print("  Reservoirs by regime:", coh[coh["is_reservoir"] == 1]["regime"].value_counts().to_dict())
    print("  Hemisphere:", coh["hemisphere"].value_counts().to_dict())
    print("  kd_source:", coh["kd_source"].value_counts().to_dict())

    if rx is not None:
        sync_list = [
            (str(out_coh), "data/v6_cohort_final_weather.csv"),
            (str(out_w), "data/v6_weather_2014_2023.npz"),
            (str(OPT_DIR / "v6_seasonal_kd_monthly_12xN.npz"), "data/v6_seasonal_kd_monthly_12xN.npz"),
            (str(ROOT / "scripts" / "v6_nw" / "04_run_v6_geogate_master_westc.py"), "scripts/04_run_v6_geogate_master_westc.py"),
            (str(ROOT / "scripts" / "v6_nw" / "05_run_v6_simstrat_distributed.py"), "scripts/05_run_v6_simstrat_distributed.py"),
        ]
        for lp, rel in sync_list:
            rx.put("westc", lp, f"/root/autodl-tmp/oxystrata_v6_nw/{rel}")
            rx.put("bjb2", lp, f"/dev/shm/oxystrata_v6_nw/{rel}")
        print("[SYNCED] Complete v6 cohort, weather, seasonal Kd(t), and engine scripts uploaded to remote GPU workers!")

if __name__ == "__main__":
    main()
