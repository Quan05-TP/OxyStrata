#!/usr/bin/env python3
"""Phase 3 (Global 280-Lake Benchmark) — Model 3: Independent GLM v3.05 (Local 20-Core Windows).

Runs the EXACT SAME 280 globally balanced extratropical freshwater lakes, EXACT SAME native
0.5x0.625 MERRA-2/CERES forcing (2014-2023), 7 core thermal climate scenarios + 4 optical
browning sensitivity runs (kd=0.25 vs 1.50 on CTRL & WINT_WARM_4C) as GeoGate-Oxy and Simstrat!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import netCDF4 as nc
import numpy as np
import pandas as pd

NC_LOCK = threading.Lock()

ROOT = Path(r"d:\Gemini project\nature_sod_manuscript")
GLM_EXE = ROOT / "v11_assets/glm_305/glm.exe"
P3 = ROOT / ".v11_work/phase3_280"
CACHE_TMP = P3 / "_glm_tmp"
RAIN_RATE_M_D = 0.0025
SNOW_RATE_M_D = 0.0000
WIND_10M_SCALE = 1.00


def clearsky_sw_wm2(lat_deg, doy_arr):
    lat = np.radians(lat_deg)
    decl = np.radians(23.45 * np.sin(2.0 * np.pi * (284.0 + doy_arr) / 365.0))
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0))
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy_arr / 365.0)
    I0 = 1361.0 * dr / np.pi * (ws * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(ws))
    return np.maximum(0.75 * I0, 10.0)


def compute_rlds(lat, t, sw, rh, doy_arr):
    ics = clearsky_sw_wm2(lat, doy_arr)
    cld = np.clip(1.12 - sw / ics, 0.10, 0.90)
    ea = (rh / 100.0) * 6.112 * np.exp(17.67 * t / (t + 243.5))
    tk = t + 273.15
    eps_eff = np.clip(1.24 * (ea / tk) ** (1.0 / 7.0) * (1.0 - cld) + cld, 0.5, 1.0)
    return eps_eff * 5.670374e-8 * (tk ** 4)


def hypso_vol_over_a0(h0, h1, H, Hbar):
    p = max(H / Hbar - 1.0, 0.0)
    h0c = np.clip(h0, 0.0, H)
    h1c = np.clip(h1, 0.0, H)
    return (H / (p + 1.0)) * ((h1c / H) ** (p + 1.0) - (h0c / H) ** (p + 1.0))


def apply_scenario_temp(t_base, dates, hemi, scen, base_iceoff_doy=None):
    t = t_base.copy()
    doy = dates.dayofyear.to_numpy()
    yrs = dates.year.to_numpy()
    mons = dates.month.to_numpy()
    if scen in ("CTRL", "CTRL_KD025", "CTRL_KD150"):
        return t
    if scen in ("WINT_WARM_2C", "WINT_WARM_4C", "WINT4C_KD025", "WINT4C_KD150"):
        amp = 2.0 if scen == "WINT_WARM_2C" else 4.0
        wmask = np.isin(mons, [11, 12, 1, 2, 3, 4, 5]) if hemi == "NH" else np.isin(mons, [5, 6, 7, 8, 9, 10, 11])
        t[wmask] += amp
        return t
    if scen == "SPRING_PULSE_14D":
        c_doy = int(round(base_iceoff_doy)) if (base_iceoff_doy is not None and np.isfinite(base_iceoff_doy)) else (105 if hemi == "NH" else 285)
        d0 = max(1, c_doy - 7)
        d1 = min(365, d0 + 13)
        t[(yrs == 2019) & (doy >= d0) & (doy <= d1)] += 4.0
        return t
    if scen == "SUMMER_PULSE_14D":
        d0, d1 = (201, 214) if hemi == "NH" else (20, 33)
        t[(yrs == 2019) & (doy >= d0) & (doy <= d1)] += 4.0
        return t
    if scen in ("SUMMER_HW5_4C", "SUMMER_HW5_6C"):
        amp = 4.0 if scen == "SUMMER_HW5_4C" else 6.0
        d0, d1 = (213, 217) if hemi == "NH" else (32, 36)
        t[(yrs == 2019) & (doy >= d0) & (doy <= d1)] += amp
        return t
    raise ValueError(f"Unknown scenario {scen}")


def run_one_glm(lake_row, dates, t_base, wind, sw, rh, scen, kd_override=None, fixed_zref=None, base_iceoff=None):
    hemi = str(lake_row["hemisphere"])
    H = float(lake_row["H"])
    Hbar = float(lake_row["Hbar"])
    area = float(lake_row["A0_km2"]) * 1e6
    lat = float(lake_row["lat"])
    lon = float(lake_row["lon"])
    kd = float(lake_row["kd_m1"]) if kd_override is None else float(kd_override)
    p_shape = max(H / Hbar - 1.0, 0.0)
    t0_init = float(np.clip(lake_row["t_ann_C"], 4.0, 24.0)) if float(lake_row["t_wint_C"]) > 1.0 else 3.5

    extra_dates = pd.date_range("2024-01-01", "2024-01-02", freq="D")
    dates_pad = dates.append(extra_dates)
    t_b_pad = np.concatenate([t_base, t_base[-2:]])
    w_pad = np.concatenate([wind, wind[-2:]])
    sw_pad = np.concatenate([sw, sw[-2:]])
    rh_pad = np.concatenate([rh, rh[-2:]])
    doy_pad = dates_pad.dayofyear.to_numpy(float)

    rain = np.where(t_b_pad > 0.0, RAIN_RATE_M_D, 0.0)
    snow = np.where(t_b_pad <= 0.0, SNOW_RATE_M_D, 0.0)
    t_pert = apply_scenario_temp(t_b_pad, dates_pad, hemi, scen, base_iceoff_doy=base_iceoff)
    lw_pert = compute_rlds(lat, t_pert, sw_pad, rh_pad, doy_pad)

    h_nodes = np.linspace(0.0, H, 16)
    a_nodes = area * ((h_nodes / H) ** p_shape)
    a_nodes[0] = 0.0

    with tempfile.TemporaryDirectory(dir=CACHE_TMP, ignore_cleanup_errors=True) as d:
        dp = Path(d)
        (dp / "output").mkdir()
        pd.DataFrame({
            "Time": dates_pad.strftime("%Y-%m-%d"),
            "AirTemp": np.round(t_pert, 3),
            "ShortWave": np.round(sw_pad, 2),
            "LongWave": np.round(lw_pert, 2),
            "RelHum": np.round(rh_pad, 2),
            "WindSpeed": np.round(w_pad * WIND_10M_SCALE, 3),
            "Rain": rain,
            "Snow": snow,
        }).to_csv(dp / "met.csv", index=False)

        nml = f"""&glm_setup
   sim_name = '{lake_row["lake_id"]}'
   max_layers = 500
   min_layer_vol = 0.1
   min_layer_thick = 0.15
   max_layer_thick = 2.0
   density_model = 1
/
&mixing
   surface_mixing = 1
   coef_mix_conv = 0.2
   coef_wind_stir = 0.23
   coef_mix_shear = 0.3
   coef_mix_turb = 0.51
   coef_mix_KH = 0.3
   coef_mix_hyp = 0.5
   deep_mixing = 2
/
&morphometry
   lake_name = '{lake_row["lake_id"]}'
   latitude = {lat:.4f}
   longitude = {lon:.4f}
   bsn_len = {np.sqrt(area):.1f}
   bsn_wid = {np.sqrt(area):.1f}
   bsn_vals = {len(h_nodes)}
   H = {', '.join(f'{h:.3f}' for h in h_nodes)}
   A = {', '.join(f'{a:.1f}' for a in a_nodes)}
/
&time
   timefmt = 2
   start = '2014-01-01 00:00:00'
   stop  = '2024-01-02 00:00:00'
   dt = 3600.0
   timezone = 0.0
/
&output
   out_dir = 'output'
   out_fn = 'output'
   nsave = 24
   csv_lake_fname = 'lake'
/
&init_profiles
   lake_depth = {H:.3f}
   num_depths = 2
   the_depths = 0.0, {H:.3f}
   the_temps  = {t0_init:.2f}, {t0_init:.2f}
   the_sals   = 0.0, 0.0
/
&meteorology
   met_sw = .true.
   lw_type = 'LW_IN'
   rain_sw = .false.
   atm_stab = 1
   catchrain = .false.
   rad_mode = 1
   albedo_mode = 1
   cloud_mode = 4
   meteo_fl = 'met.csv'
   subdaily = .false.
   wind_factor = 1.0
   ce = 0.0013
   ch = 0.0013
   cd = 0.0013
   time_fmt = 'YYYY-MM-DD'
/
&light
   light_mode = 0
   Kw = {kd:.4f}
/
&snowice
   snow_albedo_factor = 1.0
   snow_rho_max = 500.0
   snow_rho_min = 100.0
/
"""
        (dp / "glm3.nml").write_text(nml, encoding="utf-8")
        proc = subprocess.run([str(GLM_EXE)], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        nc_path = dp / "output/output.nc"
        csv_path = dp / "output/lake.csv"
        if proc.returncode != 0 or not nc_path.is_file() or not csv_path.is_file():
            return None
        with NC_LOCK:
            ds = nc.Dataset(nc_path)
            ns = np.asarray(ds.variables["NS"][:], dtype=int)
            z_raw = np.asarray(ds.variables["z"][:, :, 0, 0], dtype=float)
            t_raw = np.asarray(ds.variables["temp"][:, :, 0, 0], dtype=float)
            time_hrs = np.asarray(ds.variables["time"][:], dtype=float)
            ds.close()
        lc = pd.read_csv(csv_path)

    day_offsets = np.rint(time_hrs / 24.0).astype(int)
    if len(day_offsets) and day_offsets[0] == 1:
        day_offsets = day_offsets - 1
    idx_map = {int(do): i for i, do in enumerate(day_offsets)}
    n_days = len(dates)
    if not all(k in idx_map for k in range(730, n_days)):
        return None

    lc_dates = pd.to_datetime(lc["time"].str.replace(" 24:00:00", "", regex=False).str.slice(0, 10))
    native = lc.assign(date_norm=lc_dates).drop_duplicates(subset=["date_norm"]).set_index("date_norm")
    lc_eval = native.reindex(dates)
    ice_total = (lc_eval["Blue Ice Thickness"] + lc_eval["White Ice Thickness"]).to_numpy(float)

    yrs = dates.year.to_numpy()
    doy = dates.dayofyear.to_numpy()
    if fixed_zref is None:
        fixed_zref = float(lake_row["zref_common_m"])

    t_surf = np.full(n_days, np.nan)
    t_bot = np.full(n_days, np.nan)
    qh = np.full(n_days, np.nan)
    z_t17 = np.full(n_days, np.nan)
    z_t20 = np.full(n_days, np.nan)

    for k in range(730, n_days):
        ti = idx_map[int(k)]
        nl = int(ns[ti])
        ht = z_raw[ti, :nl]; tl = t_raw[ti, :nl]
        v = np.isfinite(ht) & np.isfinite(tl) & (ht < 1e20) & (tl < 1e20)
        ht, tl = ht[v], tl[v]
        if len(ht) < 2:
            continue
        lvl = float(ht[-1])
        hb = np.concatenate(([0.0], ht[:-1]))
        t_surf[k] = float(tl[-1])
        h_bot_top = min(2.0, 0.22 * lvl)
        vb_seg = np.where(hb < h_bot_top, hypso_vol_over_a0(hb, np.minimum(ht, h_bot_top), H, Hbar), 0.0)
        t_bot[k] = float(np.sum(tl * vb_seg) / max(np.sum(vb_seg), 1e-12)) if np.sum(vb_seg) > 0 else float(tl[0])

        h_split = max(0.0, lvl - fixed_zref)
        vh_seg = np.where(hb < h_split, hypso_vol_over_a0(hb, np.minimum(ht, h_split), H, Hbar), 0.0)
        qh[k] = 4.184 * float(np.sum((tl - 4.0) * vh_seg))

        d_mid = lvl - 0.5 * (hb + ht)
        ord_d = np.argsort(d_mid)
        dm, tm = d_mid[ord_d], tl[ord_d]
        for thr, arr in ((17.0, z_t17), (20.0, z_t20)):
            if tm[0] <= thr: arr[k] = 0.0
            elif tm[-1] >= thr: arr[k] = lvl
            else:
                j = int(np.flatnonzero(tm <= thr)[0])
                arr[k] = float(dm[j - 1] + (dm[j] - dm[j - 1]) * (tm[j - 1] - thr) / max(tm[j - 1] - tm[j], 1e-9))

    yr_rows = []
    iceoff_vals = []
    for yr in range(2016, 2024):
        ym = yrs == yr
        if hemi == "NH":
            sp_m = ym & (doy <= 245)
            ls_m = ym & (dates >= pd.Timestamp(f"{yr}-07-15")) & (dates <= pd.Timestamp(f"{yr}-09-15"))
            hw_m = ym & (dates >= pd.Timestamp(f"{yr}-08-01")) & (dates <= pd.Timestamp(f"{yr}-08-10"))
            iced = doy[sp_m][ice_total[sp_m] >= 0.01]
            open_summer = np.any(ice_total[ym & (doy >= 150) & (doy <= 245)] < 0.01)
            io = float(iced[-1] + 1) if (len(iced) and open_summer) else np.nan
        else:
            ym_prev = yrs == (yr - 1)
            sp_m = ym_prev & (doy >= 150) & (doy <= 360)
            ls_m = ym & (dates >= pd.Timestamp(f"{yr}-01-15")) & (dates <= pd.Timestamp(f"{yr}-03-15"))
            hw_m = ym & (dates >= pd.Timestamp(f"{yr}-02-01")) & (dates <= pd.Timestamp(f"{yr}-02-10"))
            iced = doy[sp_m][ice_total[sp_m] >= 0.01]
            open_summer = np.any(ice_total[ym_prev & (doy >= 270) & (doy <= 360)] < 0.01)
            io = float(iced[-1] + 1) if (len(iced) and open_summer) else np.nan
        if np.isfinite(io):
            iceoff_vals.append(io)
        yr_rows.append({
            "lake_id": lake_row["lake_id"], "regime": lake_row["regime"], "macro_region": lake_row["macro_region"],
            "scenario": scen, "year": yr, "zref_m": round(fixed_zref, 3),
            "iceoff_doy": io, "ice_days": int(np.sum(ice_total[ym] >= 0.01)),
            "ls_t_surf": float(np.nanmean(t_surf[ls_m])), "ls_t_bot": float(np.nanmean(t_bot[ls_m])),
            "ls_qh_mjm2": float(np.nanmean(qh[ls_m])),
            "ls_z_t17": float(np.nanmean(z_t17[ls_m])), "ls_z_t20": float(np.nanmean(z_t20[ls_m])),
            "hw10_t_surf": float(np.nanmean(t_surf[hw_m])), "hw10_t_bot": float(np.nanmean(t_bot[hw_m])),
            "hw10_z_t17": float(np.nanmean(z_t17[hw_m])), "hw10_z_t20": float(np.nanmean(z_t20[hw_m])),
        })
    return yr_rows, fixed_zref, (float(np.median(iceoff_vals)) if iceoff_vals else np.nan)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-csv", type=str, default=str(ROOT / "data/ng90_cohort_280lakes_global.csv"))
    ap.add_argument("--out-csv", type=str, default=str(P3 / "phase3_glm_280lakes_annual.csv"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    CACHE_TMP.mkdir(parents=True, exist_ok=True)
    coh = pd.read_csv(args.cohort_csv)
    wz = np.load(P3 / "phase3_weather_280lakes_2014_2023.npz", allow_pickle=True)
    dates = pd.to_datetime(wz["dates"])
    w_air, w_wind, w_sw, w_rh = wz["air"].astype(np.float64), wz["wind"].astype(np.float64), wz["sw"].astype(np.float64), wz["rh"].astype(np.float64)
    wjs = coh["wj"].to_numpy(int)

    ctrl_rows, zref_map, io_map = [], {}, {}
    print(f"[Phase 3 GLM v3.05 280] Pass 1 (CTRL) across {len(coh)} lakes on 20 CPU workers...", flush=True)
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = {
            ex.submit(run_one_glm, coh.iloc[j], dates, w_air[:, wjs[j]], w_wind[:, wjs[j]], w_sw[:, wjs[j]], w_rh[:, wjs[j]], "CTRL"): j
            for j in range(len(coh))
        }
        for fut in as_completed(futs):
            j = futs[fut]
            res = fut.result()
            if res is not None:
                rows, zr, io = res
                lid = coh.iloc[j]["lake_id"]
                zref_map[lid] = zr; io_map[lid] = io
                ctrl_rows.extend(rows)
    print(f"[Phase 3 GLM v3.05 280] Pass 1 done: {len(zref_map)}/{len(coh)} lakes in {time.perf_counter()-t0:.1f}s!", flush=True)

    scens = [
        ("WINT_WARM_2C", None), ("WINT_WARM_4C", None),
        ("SPRING_PULSE_14D", None), ("SUMMER_PULSE_14D", None),
        ("SUMMER_HW5_4C", None), ("SUMMER_HW5_6C", None),
        ("CTRL_KD025", 0.25), ("WINT4C_KD025", 0.25),
        ("CTRL_KD150", 1.50), ("WINT4C_KD150", 1.50),
    ]
    all_rows = list(ctrl_rows)
    tasks = []
    for j in range(len(coh)):
        lid = coh.iloc[j]["lake_id"]
        if lid not in zref_map:
            continue
        for sc, kd_ov in scens:
            tasks.append((j, sc, kd_ov, zref_map[lid], io_map[lid]))

    print(f"[Phase 3 GLM v3.05 280] Pass 2 ({len(tasks)} runs) on 20 CPU workers...", flush=True)
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = {
            ex.submit(run_one_glm, coh.iloc[j], dates, w_air[:, wjs[j]], w_wind[:, wjs[j]], w_sw[:, wjs[j]], w_rh[:, wjs[j]], sc, kd_ov, zr, io): (j, sc)
            for (j, sc, kd_ov, zr, io) in tasks
        }
        done_n = 0
        for fut in as_completed(futs):
            res = fut.result()
            done_n += 1
            if res is not None:
                all_rows.extend(res[0])
            if done_n % 300 == 0 or done_n == len(tasks):
                print(f"  [GLM 280] {done_n}/{len(tasks)} completed ({time.perf_counter()-t0:.1f}s)...", flush=True)

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(args.out_csv, index=False)
    print(f"[Phase 3 GLM v3.05 280] COMPLETE in {time.perf_counter()-t0:.1f}s! Saved {len(df_out)} rows ({df_out['lake_id'].nunique()} lakes).", flush=True)


if __name__ == "__main__":
    main()
