#!/usr/bin/env python3
"""Phase 3 (Global 280-Lake Benchmark) — Model 2: Independent Simstrat v3.05 + AED2
(Parallel across 160 CPU cores on westc).

Runs the EXACT SAME 280 global extratropical freshwater lakes, EXACT SAME native 0.5x0.625 MERRA-2/CERES
forcing (2014-2023), 13 core climate x Fsed (-15/-40/-80) scenarios, PLUS 4 optical browning sensitivity
runs (kd=0.25 vs 1.50 on CTRL & WINT_WARM_4C) as GeoGate-Oxy and GLM v3.05!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import pathlib
import subprocess
import tempfile
import time
import numpy as np
import pandas as pd

ROOT = pathlib.Path("/root/autodl-tmp/oxystrata_ng85")
_SIM_CANDS = [
    pathlib.Path("/root/autodl-tmp/nature_sod_v5_20261128/simstrat/simstrat_linux_305"),
    ROOT / "bin/simstrat_linux_305",
]
SIMSTRAT_EXE = next((p for p in _SIM_CANDS if p.exists()), _SIM_CANDS[0])
P3 = ROOT / "phase3_280"
P3.mkdir(parents=True, exist_ok=True)


def clearsky_sw_wm2(lat_deg, doy_arr):
    lat = np.radians(lat_deg)
    decl = np.radians(23.45 * np.sin(2.0 * np.pi * (284.0 + doy_arr) / 365.0))
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0))
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy_arr / 365.0)
    I0 = 1361.0 * dr / np.pi * (ws * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(ws))
    return np.maximum(0.75 * I0, 10.0)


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


def run_one_simstrat(task):
    lake_d, dates_str, t_base, wind, sw, rh, scen, fsed_mmol, kd_override, fixed_zref, base_iceoff = task
    dates = pd.to_datetime(dates_str)
    n_days = len(dates)
    hemi = str(lake_d["hemisphere"])
    H = float(lake_d["H"])
    Hbar = float(lake_d["Hbar"])
    area = float(lake_d["A0_km2"]) * 1e6
    lat = float(lake_d["lat"])
    elev = float(lake_d["elev_m"])
    kd = float(lake_d["kd_m1"]) if kd_override is None else float(kd_override)
    doy_f = dates.dayofyear.to_numpy(float)

    t_pert = apply_scenario_temp(t_base, dates, hemi, scen, base_iceoff_doy=base_iceoff)
    es_pert = 6.112 * np.exp(17.67 * t_pert / (t_pert + 243.5))
    vap = np.clip((rh / 100.0) * es_pert, 0.5, 45.0)
    cld = np.clip(1.12 - sw / clearsky_sw_wm2(lat, doy_f), 0.10, 0.90)
    p_air = float(1013.25 * (1.0 - 2.25577e-5 * max(elev, 0.0)) ** 5.25588)
    p_shape = float(max(H / Hbar - 1.0, 0.0))
    t0_init = float(np.clip(lake_d["t_ann_C"], 4.0, 24.0)) if float(lake_d["t_wint_C"]) > 1.0 else 3.5
    z_b = np.linspace(0.0, -H, 33)
    a_b = area * np.maximum(1.0 - np.abs(z_b) / H, 0.0) ** p_shape
    a_b[-1] = max(a_b[-1], 1e-3)
    n_grid = int(np.clip(round(H / (0.5 if H <= 35 else 1.5)), 20, 90))
    time_d = np.arange(n_days, dtype=float)

    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "AED2_initcond"), exist_ok=True)
        os.makedirs(os.path.join(d, "AED2_inflow"), exist_ok=True)
        os.makedirs(os.path.join(d, "Results"), exist_ok=True)
        with open(os.path.join(d, "Bathymetry.dat"), "w") as f:
            f.write("Depth [m]\tArea [m^2]\n")
            f.write(f"1.000\t{area*1.03:.3f}\n")
            for zb, ab in zip(z_b, a_b):
                f.write(f"{zb:.4f}\t{ab:.3f}\n")
        with open(os.path.join(d, "Grid.dat"), "w") as f:
            f.write(f"Grid\n{n_grid}\n")
        with open(os.path.join(d, "InitialConditions.dat"), "w") as f:
            f.write("z [m]\tu [m/s]\tv [m/s]\tT [degC]\tS [g/kg]\tk [J/kg]\teps [W/kg]\n")
            f.write(f"0.0\t0.0\t0.0\t{t0_init:.2f}\t0.0\t1e-6\t1e-9\n{-H:.3f}\t0.0\t0.0\t{t0_init:.2f}\t0.0\t1e-6\t1e-9\n")
        with open(os.path.join(d, "Absorption.dat"), "w") as f:
            f.write(f"Time [d]\tz [m]\tAbsorption [m-1]\n1\n-1\t0.00\n-1.0\t{kd:.4f}\n{n_days+5:.1f}\t{kd:.4f}\n")
        for fn, hdr in [("Qinp.dat", "Time [d]\tz [m]\tQ [m3/s]"), ("Qout.dat", "Time [d]\tz [m]\tQ [m3/s]"),
                        ("Tinp.dat", "Time [d]\tz [m]\tT [degC]"), ("Sinp.dat", "Time [d]\tz [m]\tS [g/kg]")]:
            with open(os.path.join(d, fn), "w") as f:
                f.write(f"{hdr}\n1\n-1\t0.0\n-1.0\t0.0\n{n_days+5:.1f}\t0.0\n")
        with open(os.path.join(d, "MeteoForcing.dat"), "w") as f:
            f.write("Time [d]\tu [m/s]\tv [m/s]\tTair [degC]\tsol [W/m2]\tvap [mbar]\tcloud [-]\train [m/hr]\n")
            for td, wv, ta, sv, vp, cl in zip(time_d, wind, t_pert, sw, vap, cld):
                f.write(f"{td:.4f}\t{wv:.3f}\t0.000\t{ta:.3f}\t{sv:.2f}\t{vp:.3f}\t{cl:.3f}\t0.0000\n")
        with open(os.path.join(d, "aed2.nml"), "w") as f:
            f.write(
                f"&aed2_models\n   models = 'aed2_oxygen',\n/\n&aed2_oxygen\n   oxy_initial = 360.0\n"
                f"   Fsed_oxy = {fsed_mmol:.3f}\n   Ksed_oxy = 30.0\n   theta_sed_oxy = 1.08\n"
                f"   oxy_min = 0.0\n   oxy_max = 600.0\n/\n"
            )
        with open(os.path.join(d, "AED2_initcond", "OXY_oxy_ini.dat"), "w") as f:
            f.write(f"depth [m], conc. [mmol/m3]\n0\t360.0\n{-H:.3f}\t360.0\n")
        par = {
            "Input": {
                "Initial conditions": "InitialConditions.dat", "Grid": "Grid.dat",
                "Morphology": "Bathymetry.dat", "Forcing": "MeteoForcing.dat", "Absorption": "Absorption.dat",
                "Inflow": "Qinp.dat", "Outflow": "Qout.dat", "Inflow temperature": "Tinp.dat", "Inflow salinity": "Sinp.dat",
            },
            "Output": {"Path": "Results/", "Depths": 1, "Times": 48, "OutputDepthReference": "surface", "All": False, "Variables": ["T", "TotalIceH"]},
            "ModelConfig": {
                "MaxLengthInputData": 1000, "CoupleAED2": True, "TurbulenceModel": 1,
                "SplitSeicheParameter": False, "StabilityFunction": 2, "FluxCondition": 1,
                "Forcing": 3, "UserDefinedWaterAlbedo": False, "UseFilteredWind": False,
                "SeicheNormalization": 2, "WindDragModel": 3, "InflowMode": 0,
                "BottomFriction": False, "IceModel": 1, "SnowModel": 1,
            },
            "AED2Config": {
                "AED2ConfigFile": "aed2.nml", "PathAED2initial": "AED2_initcond/",
                "PathAED2inflow": "AED2_inflow/", "ParticleMobility": 0, "BioshadeFeedback": 0,
                "BackgroundExtinction": kd, "BenthicMode": 1, "OutputDiagnosticVars": False,
            },
            "Simulation": {
                "Timestep s": 1800, "Reference year": 2014, "Start d": 0.0, "End d": float(n_days - 1),
                "DisplaySimulation": 0, "Continue from last snapshot": False,
                "Show progress bar": False, "Save text restart": False, "Use text restart": False,
            },
            "ModelParameters": {
                "lat": float(lat), "p_air": round(p_air, 1), "a_seiche": 0.002,
                "a_seiche_w": 0.0, "strat_sumr": 0.0, "q_nn": 1.1, "f_wind": 1.0,
                "c10": 1.0, "cd": 0.002, "hgeo": 0.08, "p_sw_water": 1.0, "p_lw": 1.0,
                "p_windf": 1.0, "p_absorb": 1.0, "beta_sol": 0.45, "wat_albedo": 0.09,
                "p_sw_ice": 1.0, "freez_temp": 0.0, "snow_temp": 0.5, "seiche_ini": 0.0,
                "b_ice_ini": 0.0, "w_ice_ini": 0.0, "snow_ini": 0.0,
            },
        }
        with open(os.path.join(d, "sim.par"), "w") as f:
            json.dump(par, f)
        proc = subprocess.run([str(SIMSTRAT_EXE), "sim.par"], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240)
        out_d = os.path.join(d, "Results")
        if proc.returncode != 0 or not os.path.exists(os.path.join(out_d, "OXY_oxy_out.dat")):
            return None
        tdf = pd.read_csv(os.path.join(out_d, "T_out.dat"), index_col=0)
        odf = pd.read_csv(os.path.join(out_d, "OXY_oxy_out.dat"), index_col=0)
        idf = pd.read_csv(os.path.join(out_d, "TotalIceH_out.dat"), index_col=0)
        depths = np.abs(tdf.columns.astype(float).to_numpy())
        valid = (depths <= H + 0.05) & tdf.notna().all(axis=0).to_numpy() & odf.notna().all(axis=0).to_numpy()
        ind = np.flatnonzero(valid)[np.argsort(depths[valid])]
        z = depths[ind]
        t_mat = tdf.to_numpy(float)[:, ind]
        o_mat = odf.to_numpy(float)[:, ind] * 0.032
        ice_arr = idf.iloc[:, -1].to_numpy(float)
        ti = np.rint(tdf.index.to_numpy(float)).astype(int)

    s_dates = pd.Timestamp("2014-01-01") + pd.to_timedelta(ti, unit="D")
    yrs = s_dates.year.to_numpy()
    doy = s_dates.dayofyear.to_numpy()
    if fixed_zref is None:
        fixed_zref = float(lake_d["zref_common_m"])

    edges64 = np.linspace(0.0, H, 65)
    zg = 0.5 * (edges64[:-1] + edges64[1:])
    zref_eff = fixed_zref if fixed_zref < H - 1e-6 else 0.5 * H
    z_lo = np.maximum(edges64[:-1], zref_eff)
    z_hi = np.maximum(edges64[1:], zref_eff)
    r0 = np.clip(1.0 - z_lo / H, 0.0, 1.0)
    r1 = np.clip(1.0 - z_hi / H, 0.0, 1.0)
    v64_hyp = (H / (p_shape + 1.0)) * (r0 ** (p_shape + 1.0) - r1 ** (p_shape + 1.0))
    dz = H / 64.0
    bot_m = z >= max(z[-1] - 2.0, 0.78 * z[-1])
    n_t = len(ti)
    t_surf = t_mat[:, 0]
    t_bot = np.mean(t_mat[:, bot_m], axis=1)
    do_bot = np.mean(o_mat[:, bot_m], axis=1)
    qh = np.empty(n_t); o2_inv = np.empty(n_t)
    z_t17 = np.empty(n_t); z_t20 = np.empty(n_t); z_do2 = np.empty(n_t)
    for k in range(n_t):
        tg = np.interp(zg, z, t_mat[k])
        og = np.interp(zg, z, o_mat[k])
        qh[k] = 4.184 * float(np.sum((tg - 4.0) * v64_hyp))
        o2_inv[k] = float(np.sum(og * v64_hyp))
        for thr, arr in ((17.0, z_t17), (20.0, z_t20)):
            if tg[0] <= thr: arr[k] = 0.0
            elif tg[-1] >= thr: arr[k] = H
            else:
                jc = int(np.flatnonzero(tg <= thr)[0])
                arr[k] = float(zg[jc - 1] + dz * (tg[jc - 1] - thr) / max(tg[jc - 1] - tg[jc], 1e-9))
        ok_o = np.flatnonzero(og >= 2.0)
        z_do2[k] = float(zg[ok_o[-1]]) if len(ok_o) else 0.0
    h17_oxy = np.maximum(0.0, z_do2 - z_t17)

    yr_rows = []
    io_list = []
    for yr in range(2016, 2024):
        ym = yrs == yr
        if hemi == "NH":
            sp_ice_m = ym & (doy <= 245)
            ls_m = ym & (s_dates >= pd.Timestamp(f"{yr}-07-15")) & (s_dates <= pd.Timestamp(f"{yr}-09-15"))
            hw_m = ym & (s_dates >= pd.Timestamp(f"{yr}-08-01")) & (s_dates <= pd.Timestamp(f"{yr}-08-10"))
            ons_m = ym & (s_dates >= pd.Timestamp(f"{yr}-05-15")) & (s_dates <= pd.Timestamp(f"{yr}-09-30"))
            iced = doy[sp_ice_m][ice_arr[sp_ice_m] >= 0.01]
            open_summer = np.any(ice_arr[ym & (doy >= 150) & (doy <= 245)] < 0.01)
            io = float(iced[-1] + 1) if (len(iced) and open_summer) else np.nan
            sp_doy_t = int(min(io + 14, 250)) if np.isfinite(io) else 115
            sp_idx = np.flatnonzero(ym & (doy == sp_doy_t))
        else:
            ym_prev = yrs == (yr - 1)
            sp_ice_m = ym_prev & (doy >= 150) & (doy <= 360)
            ls_m = ym & (s_dates >= pd.Timestamp(f"{yr}-01-15")) & (s_dates <= pd.Timestamp(f"{yr}-03-15"))
            hw_m = ym & (s_dates >= pd.Timestamp(f"{yr}-02-01")) & (s_dates <= pd.Timestamp(f"{yr}-02-10"))
            ons_m = (s_dates >= pd.Timestamp(f"{yr-1}-11-15")) & (s_dates <= pd.Timestamp(f"{yr}-03-31"))
            iced = doy[sp_ice_m][ice_arr[sp_ice_m] >= 0.01]
            open_summer = np.any(ice_arr[ym_prev & (doy >= 270) & (doy <= 360)] < 0.01)
            io = float(iced[-1] + 1) if (len(iced) and open_summer) else np.nan
            sp_doy_t = int(min(io + 14, 355)) if np.isfinite(io) else 295
            sp_idx = np.flatnonzero(ym_prev & (doy == sp_doy_t))
        if np.isfinite(io):
            io_list.append(io)
        sp_inv = float(o2_inv[sp_idx[0]]) if len(sp_idx) else np.nan
        sp_do = float(do_bot[sp_idx[0]]) if len(sp_idx) else np.nan
        ls_inv_min = float(np.min(o2_inv[ls_m]))
        ls_inv_mean = float(np.mean(o2_inv[ls_m]))
        anox_hits = doy[ons_m][do_bot[ons_m] < 1.0]
        yr_rows.append({
            "lake_id": lake_d["lake_id"], "regime": lake_d["regime"], "macro_region": lake_d["macro_region"],
            "scenario": scen, "fsed_mmol": float(fsed_mmol), "year": yr, "zref_m": round(fixed_zref, 3),
            "iceoff_doy": io, "ice_days": int(np.sum(ice_arr[ym] >= 0.01)),
            "spring_o2_inv_gm2": sp_inv, "spring_do_bot": sp_do,
            "isol_drawdown_gm2": float(sp_inv - ls_inv_min) if np.isfinite(sp_inv) else np.nan,
            "ls_t_surf": float(np.mean(t_surf[ls_m])), "ls_t_bot": float(np.mean(t_bot[ls_m])),
            "ls_qh_mjm2": float(np.mean(qh[ls_m])),
            "ls_do_bot_mean": float(np.mean(do_bot[ls_m])), "ls_do_bot_min": float(np.min(do_bot[ls_m])),
            "ls_o2_inv_mean": ls_inv_mean, "ls_o2_inv_min": ls_inv_min,
            "ls_z_t17": float(np.mean(z_t17[ls_m])), "ls_z_t20": float(np.mean(z_t20[ls_m])),
            "ls_h17_oxy": float(np.mean(h17_oxy[ls_m])),
            "first_anox_doy": float(anox_hits[0]) if len(anox_hits) else np.nan,
            "anox_days": int(np.sum(do_bot[ym] < 1.0)),
            "hw10_t_surf": float(np.mean(t_surf[hw_m])), "hw10_t_bot": float(np.mean(t_bot[hw_m])),
            "hw10_do_bot": float(np.mean(do_bot[hw_m])),
            "hw10_z_t17": float(np.mean(z_t17[hw_m])), "hw10_h17_oxy": float(np.mean(h17_oxy[hw_m])),
        })
    med_io = float(np.median(io_list)) if io_list else np.nan
    return lake_d["lake_id"], scen, fsed_mmol, yr_rows, fixed_zref, med_io


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=180)
    ap.add_argument("--cohort-csv", type=str, default=str(P3 / "ng90_cohort_280lakes_global.csv"))
    ap.add_argument("--out-csv", type=str, default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    coh_full = pd.read_csv(args.cohort_csv)
    coh = coh_full.iloc[args.shard_idx::args.n_shards].reset_index(drop=True)
    wz = np.load(P3 / "phase3_weather_280lakes_2014_2023.npz", allow_pickle=True)
    dates_str = wz["dates"].tolist()
    w_air, w_wind, w_sw, w_rh = wz["air"].astype(np.float64), wz["wind"].astype(np.float64), wz["sw"].astype(np.float64), wz["rh"].astype(np.float64)
    wjs = coh["wj"].to_numpy(int)

    tasks_p1 = [
        (coh.iloc[j].to_dict(), dates_str, w_air[:, wjs[j]], w_wind[:, wjs[j]], w_sw[:, wjs[j]], w_rh[:, wjs[j]], "CTRL", -40.0, None, None, None)
        for j in range(len(coh))
    ]
    all_rows, zref_map, io_map = [], {}, {}
    print(f"[Phase 3 Simstrat+AED2 280 shard {args.shard_idx}/{args.n_shards}] Pass 1 (CTRL, {len(coh)} lakes) on {args.workers} CPU cores...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(run_one_simstrat, tasks_p1):
            if res is None:
                continue
            lid, sc, fs, rows, zr, io = res
            zref_map[lid] = zr; io_map[lid] = io
            all_rows.extend(rows)
    print(f"[Phase 3 Simstrat+AED2 280 shard {args.shard_idx}] Pass 1 done: {len(zref_map)}/{len(coh)} lakes in {time.perf_counter()-t0:.1f}s!", flush=True)

    combos = [
        ("WINT_WARM_2C", -40.0, None), ("WINT_WARM_4C", -40.0, None),
        ("SPRING_PULSE_14D", -40.0, None), ("SUMMER_PULSE_14D", -40.0, None),
        ("SUMMER_HW5_4C", -40.0, None), ("SUMMER_HW5_6C", -40.0, None),
        ("CTRL", -15.0, None), ("WINT_WARM_4C", -15.0, None), ("SUMMER_HW5_6C", -15.0, None),
        ("CTRL", -80.0, None), ("WINT_WARM_4C", -80.0, None), ("SUMMER_HW5_6C", -80.0, None),
        ("CTRL_KD025", -40.0, 0.25), ("WINT4C_KD025", -40.0, 0.25),
        ("CTRL_KD150", -40.0, 1.50), ("WINT4C_KD150", -40.0, 1.50),
    ]
    tasks_p2 = []
    for j in range(len(coh)):
        ld = coh.iloc[j].to_dict()
        lid = ld["lake_id"]
        if lid not in zref_map:
            continue
        wj = int(wjs[j])
        for sc, fs, kd_ov in combos:
            tasks_p2.append((ld, dates_str, w_air[:, wj], w_wind[:, wj], w_sw[:, wj], w_rh[:, wj], sc, fs, kd_ov, zref_map[lid], io_map[lid]))

    print(f"[Phase 3 Simstrat+AED2 280 shard {args.shard_idx}] Pass 2 ({len(tasks_p2)} runs) on {args.workers} CPU cores...", flush=True)
    done_n = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one_simstrat, t) for t in tasks_p2]
        for fut in as_completed(futs):
            res = fut.result()
            done_n += 1
            if res is not None:
                all_rows.extend(res[3])
            if done_n % 400 == 0 or done_n == len(tasks_p2):
                print(f"  [Simstrat+AED2 shard {args.shard_idx}] {done_n}/{len(tasks_p2)} complete ({time.perf_counter()-t0:.1f}s)...", flush=True)

    df_out = pd.DataFrame(all_rows)
    suffix = "" if args.n_shards == 1 else f"_shard{args.shard_idx}"
    out_p = pathlib.Path(args.out_csv) if args.out_csv else (P3 / f"phase3_simstrat_aed2_280lakes_annual{suffix}.csv")
    df_out.to_csv(out_p, index=False)
    print(f"[Phase 3 Simstrat+AED2 shard {args.shard_idx}] COMPLETE in {time.perf_counter()-t0:.1f}s! Saved {len(df_out)} rows ({df_out['lake_id'].nunique()} lakes) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
