#!/usr/bin/env python3
"""v6 NW Step 5B: Independent Third Physical Thermal-Ice Engine (GLM v3.05, Local 20-Thread Windows).

Uses the exact battle-tested v5 GLM v3.05 configuration (`NC_LOCK`, `Time`, `time_fmt='YYYY-MM-DD'`,
2-day padded forcing, `csv_lake_fname='lake'` for ice thickness, `max_layers=500`, `a_nodes[0]=0.0`)
with unified calendar windows (`Jul 15-Sep 15` NH / `Jan 15-Mar 15` SH).

NOTE (Strict Methodological Accuracy per Codex NW Audit):
  GLM v3.05 is executed strictly as an independent THIRD physical thermal-stratification and ice-phenology
  engine (without AED2 oxygen coupling), complementing our TWO independent coupled physical-oxygen engines
  (GeoGate-Oxy and Simstrat v3.05 + AED2).
"""
from __future__ import annotations
import os, sys, math, time, shutil, pathlib, tempfile, threading, subprocess, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import netCDF4 as nc

NC_LOCK = threading.Lock()
ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
DATA = ROOT / "data"
OPT_DIR = ROOT / ".v11_work" / "v6_optics"
CACHE_TMP = OPT_DIR / "_glm_tmp"
CACHE_TMP.mkdir(parents=True, exist_ok=True)
GLM_EXE = ROOT / "v11_assets" / "glm_305" / "glm.exe"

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

def apply_scen_1d(tas_b, dates, is_nh, scen):
    tas = tas_b.copy()
    mo = dates.month.to_numpy()
    doy = dates.dayofyear.to_numpy()
    if scen == "CTRL":
        return tas
    elif scen == "WINT_WARM_4C":
        m = np.isin(mo, [11, 12, 1, 2, 3, 4, 5]) if is_nh else np.isin(mo, [5, 6, 7, 8, 9, 10, 11])
        tas[m] += 4.0
        return tas
    elif scen == "ANNUAL_WARM_4C":
        return tas + 4.0
    elif scen == "HW_5D_6C":
        m = ((doy >= 206) & (doy <= 210)) if is_nh else ((doy >= 25) & (doy <= 29))
        tas[m] += 6.0
        return tas
    raise ValueError(scen)

def run_one_glm(task):
    lake_d, dates_str, tas_b, wind_b, sw_b, rh_b, scen, kd_ov = task
    dates = pd.to_datetime(dates_str)
    is_nh = (lake_d["hemisphere"] == "NH")
    H = float(lake_d["H"])
    Hbar = float(lake_d["Hbar"])
    area = float(lake_d["A0_km2"]) * 1e6
    lat = float(lake_d["lat"])
    lon = float(lake_d["lon"])
    kd = float(kd_ov) if kd_ov is not None else float(lake_d["kd_m1"])
    p_shape = max(H / Hbar - 1.0, 0.0)
    t0_init = float(np.clip(np.mean(tas_b[:60]), 2.0, 14.0))

    extra_dates = pd.date_range("2024-01-01", "2024-01-02", freq="D")
    dates_pad = dates.append(extra_dates)
    t_pad = np.concatenate([tas_b, tas_b[-2:]])
    w_pad = np.concatenate([wind_b, wind_b[-2:]])
    sw_pad = np.concatenate([sw_b, sw_b[-2:]])
    rh_pad = np.concatenate([rh_b, rh_b[-2:]])
    doy_pad = dates_pad.dayofyear.to_numpy(float)
    rain = np.where(t_pad > 0.0, 0.0025, 0.0)
    snow = np.zeros_like(t_pad)

    t_pert = apply_scen_1d(t_pad, dates_pad, is_nh, scen)
    lw_pert = compute_rlds(lat, t_pert, sw_pad, rh_pad, doy_pad)

    h_nodes = np.linspace(0.0, H, 16)
    a_nodes = area * ((h_nodes / H) ** p_shape)
    a_nodes[0] = 0.0

    with tempfile.TemporaryDirectory(dir=CACHE_TMP, ignore_cleanup_errors=True) as d:
        dp = pathlib.Path(d)
        (dp / "output").mkdir()
        pd.DataFrame({
            "Time": dates_pad.strftime("%Y-%m-%d"),
            "AirTemp": np.round(t_pert, 3),
            "ShortWave": np.round(sw_pad, 2),
            "LongWave": np.round(lw_pert, 2),
            "RelHum": np.round(rh_pad, 2),
            "WindSpeed": np.round(w_pad, 3),
            "Rain": rain,
            "Snow": snow,
        }).to_csv(dp / "met.csv", index=False)

        nml = f"""&glm_setup
   sim_name = 'glmv6'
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
   lake_name = 'lake'
   latitude = {lat:.4f}
   longitude = {lon:.4f}
   bsn_len = {math.sqrt(area):.1f}
   bsn_wid = {math.sqrt(area):.1f}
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
        nc_path = dp / "output" / "output.nc"
        csv_path = dp / "output" / "lake.csv"
        if proc.returncode != 0 or not nc_path.is_file() or not csv_path.is_file():
            return None
        try:
            with NC_LOCK:
                ds = nc.Dataset(nc_path)
                ns = np.asarray(ds.variables["NS"][:], dtype=int)
                t_raw = np.asarray(ds.variables["temp"][:, :, 0, 0], dtype=float)
                time_hrs = np.asarray(ds.variables["time"][:], dtype=float)
                ds.close()
            lc = pd.read_csv(csv_path)
        except Exception:
            return None

    day_offsets = np.rint(time_hrs / 24.0).astype(int)
    if len(day_offsets) and day_offsets[0] == 1:
        day_offsets = day_offsets - 1
    s_dates = pd.Timestamp("2014-01-01") + pd.to_timedelta(day_offsets, unit="D")
    n_r = min(len(s_dates), len(ns), len(lc))
    s_dates = s_dates[:n_r]
    ns = ns[:n_r]
    t_surf = np.full(n_r, np.nan)
    t_bot = np.full(n_r, np.nan)
    for i in range(n_r):
        k = int(ns[i])
        if k <= 0: continue
        t_bot[i] = float(t_raw[i, 0])
        t_surf[i] = float(t_raw[i, k - 1])
    b_col = [c for c in lc.columns if "Blue Ice" in c]
    w_col = [c for c in lc.columns if "White Ice" in c]
    ice_arr = (lc[b_col[0]].to_numpy(float)[:n_r] if b_col else 0.0) + (lc[w_col[0]].to_numpy(float)[:n_r] if w_col else 0.0)

    scen_tag = scen if kd_ov is None else f"{scen}_KD{kd_ov:.2f}"
    rows = []
    yrs = s_dates.year.to_numpy()
    for yr in range(2016, 2024):
        ym = (yrs == yr)
        if is_nh:
            lm = (s_dates >= pd.Timestamp(f"{yr}-07-15")) & (s_dates <= pd.Timestamp(f"{yr}-09-15"))
        else:
            lm = (s_dates >= pd.Timestamp(f"{yr}-01-15")) & (s_dates <= pd.Timestamp(f"{yr}-03-15"))
        if not np.any(lm) or not np.any(np.isfinite(t_surf[lm])):
            continue
        strat_d = float(np.sum((ice_arr[ym] < 0.01) & ((t_surf[ym] - t_bot[ym]) >= 1.5)))
        rows.append({
            "lake_id": lake_d["lake_id"], "regime": lake_d["regime"],
            "macro_region": lake_d["macro_region"], "is_reservoir": int(lake_d["is_reservoir"]),
            "scenario": scen_tag, "year": yr,
            "ice_days": round(float(np.sum(ice_arr[ym] >= 0.01)), 2),
            "strat_days": round(strat_d, 2),
            "t_surf_sum": round(float(np.nanmean(t_surf[lm])), 3),
            "t_bot_sum": round(float(np.nanmean(t_bot[lm])), 3),
            "delta_t_sum": round(float(np.nanmean(t_surf[lm] - t_bot[lm])), 3),
        })
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    coh = pd.read_csv(DATA / "v6_cohort_final_weather.csv")
    w = np.load(OPT_DIR / "v6_weather_2014_2023.npz")
    dates_str = w["dates"].astype(str)

    if args.smoke:
        r = run_one_glm((coh.iloc[0].to_dict(), dates_str, w["tas"][:, 0], w["sfcwind"][:, 0], w["rsds"][:, 0], w["hurs"][:, 0], "CTRL", None))
        print(f"SMOKE GLM: {len(r) if r else 0} yrs, sample={r[0] if r else None}")
        assert r and len(r) == 8
        return

    specs = [
        ("CTRL", None), ("WINT_WARM_4C", None), ("ANNUAL_WARM_4C", None), ("HW_5D_6C", None),
        ("CTRL", 0.25), ("WINT_WARM_4C", 0.25), ("CTRL", 1.50), ("WINT_WARM_4C", 1.50),
    ]
    tasks = []
    for i in range(len(coh)):
        ld = coh.iloc[i].to_dict()
        tb, wb, swb, rhb = w["tas"][:, i], w["sfcwind"][:, i], w["rsds"][:, i], w["hurs"][:, i]
        for sc, kdv in specs:
            tasks.append((ld, dates_str, tb, wb, swb, rhb, sc, kdv))
    print(f"[GLM v3.05 Thermal-Ice v6] Running {len(tasks)} runs ({len(coh)} basins x {len(specs)} scens) on 20 CPU threads...", flush=True)
    all_rows, n_ok, n_fail = [], 0, 0
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(run_one_glm, t) for t in tasks]
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r is not None:
                all_rows.extend(r); n_ok += 1
            else:
                n_fail += 1
            if k % 300 == 0 or k == len(tasks):
                print(f"  [{time.perf_counter()-t0:.1f}s] {k}/{len(tasks)} done (ok={n_ok}, fail={n_fail})", flush=True)
    df = pd.DataFrame(all_rows)
    out_p = DATA / "v6_glm_thermal_ice_400basins_annual.csv"
    df.to_csv(out_p, index=False)
    print(f"[DONE] Saved {out_p} ({len(df)} rows, ok={n_ok}, fail={n_fail}) in {time.perf_counter()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
