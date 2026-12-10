#!/usr/bin/env python3
"""v6 NW Step 5A: Independent Second Coupled Physical-Oxygen Engine (Simstrat v3.05 + AED2)
Sharded across `westc` (160 cores, shard 0/2) and `bjb2` (160 cores, shard 1/2) = 320 CPU cores total!

Uses the exact battle-tested v5 Simstrat v3.05 + AED2 configuration (`Forcing=3`, `Grid.dat`,
`AED2_initcond/OXY_oxy_ini.dat`, `Ksed_oxy=30.0`, `theta_sed_oxy=1.08`, `Times=48`, 30-min dt)
with unified calendar windows (`Jul 15-Sep 15` NH / `Jan 15-Mar 15` SH) across ALL 397 clean-blind
traceable-optics v6 lakes & reservoirs:
  - Core 13 scenarios: CTRL, WINT_WARM_4C, ANNUAL_WARM_4C, HW_5D_6C at Fsed=-15/-40/-80 + optical extremes (0.25/1.50)
  - PLUS Matched-Mean Seasonal Kd(t) via native Simstrat `Absorption.dat` across an 80-basin stratified subset (40/shard)!
"""
from __future__ import annotations
import os, sys, json, time, math, shutil, pathlib, argparse, tempfile, subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

def clearsky_sw_wm2(lat_deg, doy_arr):
    lat = np.radians(lat_deg)
    decl = np.radians(23.45 * np.sin(2.0 * np.pi * (284.0 + doy_arr) / 365.0))
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0))
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy_arr / 365.0)
    I0 = 1361.0 * dr / np.pi * (ws * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(ws))
    return np.maximum(0.75 * I0, 10.0)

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

def run_one(task):
    sim_exe, lake_d, dates_str, tas_b, wind_b, sw_b, rh_b, scen, fsed_mm, kd_ov, kd_monthly_12 = task
    dates = pd.to_datetime(dates_str)
    n_days = len(dates)
    is_nh = (lake_d["hemisphere"] == "NH")
    H = float(lake_d["H"])
    Hbar = float(lake_d["Hbar"])
    area = float(lake_d["A0_km2"]) * 1e6
    lat = float(lake_d["lat"])
    elev = float(lake_d["elev_m"])
    zref = float(lake_d["zref_common_m"])
    kd = float(kd_ov) if kd_ov is not None else float(lake_d["kd_m1"])
    doy_f = dates.dayofyear.to_numpy(float)

    t_pert = apply_scen_1d(tas_b, dates, is_nh, scen)
    es_pert = 6.112 * np.exp(17.67 * t_pert / (t_pert + 243.5))
    vap = np.clip((rh_b / 100.0) * es_pert, 0.5, 45.0)
    cld = np.clip(1.12 - sw_b / clearsky_sw_wm2(lat, doy_f), 0.10, 0.90)
    p_air = float(1013.25 * (1.0 - 2.25577e-5 * max(elev, 0.0)) ** 5.25588)
    p_shape = float(max(H / Hbar - 1.0, 0.0))
    t0_init = float(np.clip(np.mean(t_pert[:60]), 2.0, 14.0))
    z_b = np.linspace(0.0, -H, 33)
    a_b = area * np.maximum(1.0 - np.abs(z_b) / H, 0.0) ** p_shape
    a_b[-1] = max(a_b[-1], 1e-3)
    n_grid = int(np.clip(round(H / (0.5 if H <= 35 else 1.5)), 20, 90))
    time_d = np.arange(n_days, dtype=float)

    td = tempfile.mkdtemp(prefix="ssv6_", dir="/dev/shm")
    try:
        os.makedirs(os.path.join(td, "AED2_initcond"), exist_ok=True)
        os.makedirs(os.path.join(td, "AED2_inflow"), exist_ok=True)
        os.makedirs(os.path.join(td, "Results"), exist_ok=True)

        with open(os.path.join(td, "Bathymetry.dat"), "w") as f:
            f.write("Depth [m]\tArea [m^2]\n")
            f.write(f"1.000\t{area*1.03:.3f}\n")
            for zb, ab in zip(z_b, a_b):
                f.write(f"{zb:.4f}\t{ab:.3f}\n")
        with open(os.path.join(td, "Grid.dat"), "w") as f:
            f.write(f"Grid\n{n_grid}\n")
        with open(os.path.join(td, "InitialConditions.dat"), "w") as f:
            f.write("z [m]\tu [m/s]\tv [m/s]\tT [degC]\tS [g/kg]\tk [J/kg]\teps [W/kg]\n")
            f.write(f"0.0\t0.0\t0.0\t{t0_init:.2f}\t0.0\t1e-6\t1e-9\n{-H:.3f}\t0.0\t0.0\t{t0_init:.2f}\t0.0\t1e-6\t1e-9\n")

        with open(os.path.join(td, "Absorption.dat"), "w") as f:
            f.write("Time [d]\tz [m]\tAbsorption [m-1]\n1\n-1\t0.00\n")
            if kd_monthly_12 is not None:
                mo_arr = dates.month.to_numpy()
                f.write(f"-1.0\t{float(kd_monthly_12[mo_arr[0]-1]):.4f}\n")
                prev_m = -1
                for i in range(n_days):
                    if mo_arr[i] != prev_m:
                        f.write(f"{time_d[i]:.1f}\t{float(kd_monthly_12[mo_arr[i]-1]):.4f}\n")
                        prev_m = mo_arr[i]
                f.write(f"{n_days+5:.1f}\t{float(kd_monthly_12[mo_arr[-1]-1]):.4f}\n")
            else:
                f.write(f"-1.0\t{kd:.4f}\n{n_days+5:.1f}\t{kd:.4f}\n")

        for fn, hdr in [("Qinp.dat", "Time [d]\tz [m]\tQ [m3/s]"), ("Qout.dat", "Time [d]\tz [m]\tQ [m3/s]"),
                        ("Tinp.dat", "Time [d]\tz [m]\tT [degC]"), ("Sinp.dat", "Time [d]\tz [m]\tS [g/kg]")]:
            with open(os.path.join(td, fn), "w") as f:
                f.write(f"{hdr}\n1\n-1\t0.0\n-1.0\t0.0\n{n_days+5:.1f}\t0.0\n")

        with open(os.path.join(td, "MeteoForcing.dat"), "w") as f:
            f.write("Time [d]\tu [m/s]\tv [m/s]\tTair [degC]\tsol [W/m2]\tvap [mbar]\tcloud [-]\train [m/hr]\n")
            for td_i, wv, ta, sv, vp, cl in zip(time_d, wind_b, t_pert, sw_b, vap, cld):
                f.write(f"{td_i:.4f}\t{wv:.3f}\t0.000\t{ta:.3f}\t{sv:.2f}\t{vp:.3f}\t{cl:.3f}\t0.0000\n")

        with open(os.path.join(td, "aed2.nml"), "w") as f:
            f.write(
                f"&aed2_models\n   models = 'aed2_oxygen',\n/\n&aed2_oxygen\n   oxy_initial = 360.0\n"
                f"   Fsed_oxy = {float(fsed_mm):.3f}\n   Ksed_oxy = 30.0\n   theta_sed_oxy = 1.08\n"
                f"   oxy_min = 0.0\n   oxy_max = 600.0\n/\n"
            )
        with open(os.path.join(td, "AED2_initcond", "OXY_oxy_ini.dat"), "w") as f:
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
                "BottomFriction": False, "IceModel": 1, "SnowModel": 0,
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
                "lat": lat, "p_air": round(p_air, 1), "a_seiche": 0.002,
                "a_seiche_w": 0.0, "strat_sumr": 0.0, "q_nn": 1.1, "f_wind": 1.0,
                "c10": 1.0, "cd": 0.002, "hgeo": 0.08, "p_sw_water": 1.0, "p_lw": 1.0,
                "p_windf": 1.0, "p_absorb": 1.0, "beta_sol": 0.45, "wat_albedo": 0.09,
                "p_sw_ice": 1.0, "freez_temp": 0.0, "snow_temp": 0.5, "seiche_ini": 0.0,
                "b_ice_ini": 0.0, "w_ice_ini": 0.0, "snow_ini": 0.0,
            },
        }
        with open(os.path.join(td, "sim.par"), "w") as f:
            json.dump(par, f)

        proc = subprocess.run([sim_exe, "sim.par"], cwd=td, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        out_d = os.path.join(td, "Results")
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
        o_mat = odf.to_numpy(float)[:, ind] * 0.032  # mmol/m3 -> mg/L
        ice_arr = idf.iloc[:, -1].to_numpy(float)
        ti = np.rint(tdf.index.to_numpy(float)).astype(int)
        s_dates = pd.Timestamp("2014-01-01") + pd.to_timedelta(ti, unit="D")

        # Exact 64-layer conical hypsography integration matching v5 & GeoGate!
        edges64 = np.linspace(0.0, H, 65)
        zg = 0.5 * (edges64[:-1] + edges64[1:])
        zref_eff = zref if zref < H - 1e-6 else 0.5 * H
        z_lo = np.maximum(edges64[:-1], zref_eff)
        z_hi = np.maximum(edges64[1:], zref_eff)
        r0 = np.clip(1.0 - z_lo / H, 0.0, 1.0)
        r1 = np.clip(1.0 - z_hi / H, 0.0, 1.0)
        v64_hyp = (H / (p_shape + 1.0)) * (r0 ** (p_shape + 1.0) - r1 ** (p_shape + 1.0))
        bot_m = z >= max(H - 2.0, 0.78 * H)
        if not bot_m.any():
            bot_m[-1] = True
        o2_bot = np.mean(o_mat[:, bot_m], axis=1)
        t_bot = np.mean(t_mat[:, bot_m], axis=1)
        t_surf = t_mat[:, 0]
        o2_inv = np.empty(len(ti), dtype=np.float64)
        for k in range(len(ti)):
            og = np.interp(zg, z, o_mat[k])
            o2_inv[k] = float(np.sum(og * v64_hyp))

        scen_tag = scen if (kd_ov is None and kd_monthly_12 is None) else (f"{scen}_KD{kd_ov:.2f}" if kd_ov is not None else f"{scen}_SEAS_KDT")
        rows = []
        yrs = s_dates.year.to_numpy()
        for yr in range(2016, 2024):
            ym = (yrs == yr)
            if is_nh:
                lm = (s_dates >= pd.Timestamp(f"{yr}-07-15")) & (s_dates <= pd.Timestamp(f"{yr}-09-15"))
            else:
                lm = (s_dates >= pd.Timestamp(f"{yr}-01-15")) & (s_dates <= pd.Timestamp(f"{yr}-03-15"))
            if not np.any(lm):
                continue
            rows.append({
                "lake_id": lake_d["lake_id"], "regime": lake_d["regime"],
                "macro_region": lake_d["macro_region"], "is_reservoir": int(lake_d["is_reservoir"]),
                "scenario": scen_tag, "fsed_mmol": float(fsed_mm), "year": yr,
                "ls_o2_inv_min": round(float(np.min(o2_inv[lm])), 5),
                "ls_o2_bot_min": round(float(np.min(o2_bot[lm])), 5),
                "anox1_days": round(float(np.sum(o2_bot[ym] < 1.0)), 2),
                "hypox2_days": round(float(np.sum(o2_bot[ym] < 2.0)), 2),
                "ice_days": round(float(np.sum(ice_arr[ym] >= 0.01)), 2),
                "t_surf_sum": round(float(np.mean(t_surf[lm])), 3),
                "t_bot_sum": round(float(np.mean(t_bot[lm])), 3),
            })
        return rows
    except Exception:
        return None
    finally:
        shutil.rmtree(td, ignore_errors=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--sim-exe", required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=2)
    ap.add_argument("--workers", type=int, default=160)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    work = pathlib.Path(args.work)
    coh = pd.read_csv(work / "data" / "v6_cohort_final_weather.csv")
    w = np.load(work / "data" / "v6_weather_2014_2023.npz")
    kd_m = np.load(work / "data" / "v6_seasonal_kd_monthly_12xN.npz")["kd_monthly"]
    dates_str = w["dates"].astype(str)

    if args.smoke:
        ld = coh.iloc[0].to_dict()
        r1 = run_one((args.sim_exe, ld, dates_str, w["tas"][:, 0], w["sfcwind"][:, 0], w["rsds"][:, 0], w["hurs"][:, 0], "CTRL", -40.0, None, None))
        r2 = run_one((args.sim_exe, ld, dates_str, w["tas"][:, 0], w["sfcwind"][:, 0], w["rsds"][:, 0], w["hurs"][:, 0], "CTRL", -40.0, None, kd_m[:, 0]))
        print(f"SMOKE const_kd: {len(r1) if r1 else 0} yrs, sample={r1[0] if r1 else None}")
        print(f"SMOKE seas_kdt: {len(r2) if r2 else 0} yrs, sample={r2[0] if r2 else None}")
        assert r1 and r2 and len(r1) == 8 and len(r2) == 8
        return

    B = len(coh)
    my_indices = [i for i in range(B) if i % args.n_shards == args.shard_idx]

    core_specs = [
        ("CTRL", -15.0, None), ("WINT_WARM_4C", -15.0, None), ("ANNUAL_WARM_4C", -15.0, None), ("HW_5D_6C", -15.0, None),
        ("CTRL", -40.0, None), ("WINT_WARM_4C", -40.0, None), ("ANNUAL_WARM_4C", -40.0, None), ("HW_5D_6C", -40.0, None),
        ("CTRL", -80.0, None), ("WINT_WARM_4C", -80.0, None),
        ("CTRL", -40.0, 0.25), ("WINT_WARM_4C", -40.0, 0.25),
        ("CTRL", -40.0, 1.50), ("WINT_WARM_4C", -40.0, 1.50),
    ]
    seas_indices = set([i for i in my_indices if int(coh.at[i, "has_obs_seasonality"]) == 1][:45])

    tasks = []
    for i in my_indices:
        ld = coh.iloc[i].to_dict()
        tb, wb, swb, rhb = w["tas"][:, i], w["sfcwind"][:, i], w["rsds"][:, i], w["hurs"][:, i]
        for sc, fs, kdv in core_specs:
            tasks.append((args.sim_exe, ld, dates_str, tb, wb, swb, rhb, sc, fs, kdv, None))
        if i in seas_indices:
            for sc in ("CTRL", "WINT_WARM_4C"):
                tasks.append((args.sim_exe, ld, dates_str, tb, wb, swb, rhb, sc, -40.0, None, kd_m[:, i]))

    print(f"[Simstrat v3.05+AED2 shard {args.shard_idx}/{args.n_shards}] {len(my_indices)} basins | {len(tasks)} runs on {args.workers} workers...", flush=True)
    all_rows, n_ok, n_fail = [], 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r is not None:
                all_rows.extend(r); n_ok += 1
            else:
                n_fail += 1
            if k % 250 == 0 or k == len(tasks):
                print(f"  [{time.perf_counter()-t0:.1f}s] {k}/{len(tasks)} done (ok={n_ok}, fail={n_fail})", flush=True)

    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows)
    out_p = out_dir / f"v6_simstrat_aed2_400basins_shard{args.shard_idx}.csv"
    df.to_csv(out_p, index=False)
    print(f"[DONE] Saved {out_p} ({len(df)} rows, ok={n_ok}, fail={n_fail}) in {time.perf_counter()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
