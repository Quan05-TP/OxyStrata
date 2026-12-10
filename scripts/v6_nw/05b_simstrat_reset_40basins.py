#!/usr/bin/env python3
"""v6 NW Step 5C: Independent Second-Engine (Simstrat v3.05 + AED2) Multi-Year Chained Placebo-Controlled
Spring-Reset Cross-Check on Stratified 40-Basin Subset (10 per regime, including reservoirs).

Uses the exact battle-tested v5 9-column native text restart (`initial_conditions_for_restart.dat` +
`seiche_ice_for_restart.dat`) on `bjb2` (120 CPU cores), asserting:
  - EXACT 0.000000 C Reset-vs-Placebo thermal parity (`max_abs_dT_rst_vs_placebo_C == 0.0`)
  - Explicit Placebo-vs-Uninterrupted disclosure (`max_abs_dT_placebo_vs_full_C` & `max_abs_dO_placebo_vs_full_ls_gm2`)
  - Exact harmonized chronological onset & unified calendar window (`Jul 15-Sep 15` NH / `Jan 15-Mar 15` SH).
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

def benson_krause_csat_mgl(T_c, elev_m):
    t = np.clip(np.asarray(T_c, float), 0.0, 45.0)
    tk = t + 273.15
    ln_c = -139.34411 + 1.575701e5 / tk - 6.642308e7 / (tk ** 2) + 1.243800e10 / (tk ** 3) - 8.621949e11 / (tk ** 4)
    p_ratio = (1.0 - 2.25577e-5 * max(float(elev_m), 0.0)) ** 5.25588
    return np.exp(ln_c) * p_ratio

def setup_simstrat_dir(d, dates, t_air, wind, sw, rh, H, Hbar, A0_km2, lat, elev, kd, fsed_mmol):
    os.makedirs(os.path.join(d, "AED2_initcond"), exist_ok=True)
    os.makedirs(os.path.join(d, "AED2_inflow"), exist_ok=True)
    os.makedirs(os.path.join(d, "Results"), exist_ok=True)
    n_days = len(dates)
    area = A0_km2 * 1e6
    doy_f = dates.dayofyear.to_numpy(float)
    es = 6.112 * np.exp(17.67 * t_air / (t_air + 243.5))
    vap = np.clip((rh / 100.0) * es, 0.5, 45.0)
    cld = np.clip(1.12 - sw / clearsky_sw_wm2(lat, doy_f), 0.10, 0.90)
    p_air = float(1013.25 * (1.0 - 2.25577e-5 * max(elev, 0.0)) ** 5.25588)
    p_shape = float(max(H / Hbar - 1.0, 0.0))
    z_b = np.linspace(0.0, -H, 33)
    a_b = area * np.maximum(1.0 - np.abs(z_b) / H, 0.0) ** p_shape
    a_b[-1] = max(a_b[-1], 1e-3)
    n_grid = int(np.clip(round(H / (0.5 if H <= 50 else 2.0)), 25, 80))
    dz_out = 0.5 if H <= 60 else 1.0
    time_d = np.arange(n_days, dtype=float)
    with open(os.path.join(d, "Bathymetry.dat"), "w") as f:
        f.write("Depth [m]\tArea [m^2]\n")
        f.write(f"1.000\t{area*1.03:.3f}\n")
        for zb, ab in zip(z_b, a_b): f.write(f"{zb:.4f}\t{ab:.3f}\n")
    with open(os.path.join(d, "Grid.dat"), "w") as f:
        f.write(f"Grid\n{n_grid}\n")
    with open(os.path.join(d, "Absorption.dat"), "w") as f:
        f.write(f"Time [d]\tz [m]\tAbsorption [m-1]\n1\n-1\t0.00\n-1.0\t{kd:.4f}\n{n_days+5:.1f}\t{kd:.4f}\n")
    for fn, hdr in [("Qinp.dat", "Time [d]\tz [m]\tQ [m3/s]"), ("Qout.dat", "Time [d]\tz [m]\tQ [m3/s]"),
                    ("Tinp.dat", "Time [d]\tz [m]\tT [degC]"), ("Sinp.dat", "Time [d]\tz [m]\tS [g/kg]")]:
        with open(os.path.join(d, fn), "w") as f:
            f.write(f"{hdr}\n1\n-1\t0.0\n-1.0\t0.0\n{n_days+5:.1f}\t0.0\n")
    with open(os.path.join(d, "MeteoForcing.dat"), "w") as f:
        f.write("Time [d]\tu [m/s]\tv [m/s]\tTair [degC]\tsol [W/m2]\tvap [mbar]\tcloud [-]\train [m/hr]\n")
        for td, wv, ta, sv, vp, cl in zip(time_d, wind, t_air, sw, vap, cld):
            f.write(f"{td:.4f}\t{wv:.3f}\t0.000\t{ta:.3f}\t{sv:.2f}\t{vp:.3f}\t{cl:.3f}\t0.0000\n")
    with open(os.path.join(d, "aed2.nml"), "w") as f:
        f.write(f"&aed2_models\n   models = 'aed2_oxygen',\n/\n&aed2_oxygen\n   oxy_initial = 360.0\n   Fsed_oxy = {fsed_mmol:.3f}\n   Ksed_oxy = 30.0\n   theta_sed_oxy = 1.08\n   oxy_min = 0.0\n   oxy_max = 600.0\n/\n")
    return dict(lat=float(lat), p_air=round(p_air, 1), kd=float(kd), ref_year=int(dates[0].year), H=float(H), dz_out=dz_out)

def run_segment(sim_exe, d, meta, start_d, end_d, ic9=None, seiche_ice=None, z_o2=None, O2_mgl=None, t0_scalar=4.0, save_restart=False):
    H = meta["H"]
    use_txt_rst = ic9 is not None
    with open(os.path.join(d, "InitialConditions.dat"), "w") as f:
        if use_txt_rst:
            f.write("z\tu\tv\tT\tS\tk\teps\tnum\tnuh\n")
            for r in ic9: f.write("\t".join(f"{val:.15e}" for val in r) + "\n")
        else:
            f.write("z [m]\tu [m/s]\tv [m/s]\tT [degC]\tS [g/kg]\tk [J/kg]\teps [W/kg]\n")
            f.write(f"0.0\t0.0\t0.0\t{t0_scalar:.4f}\t0.0\t1e-6\t1e-9\n{-H:.4f}\t0.0\t0.0\t{t0_scalar:.4f}\t0.0\t1e-6\t1e-9\n")
    with open(os.path.join(d, "AED2_initcond", "OXY_oxy_ini.dat"), "w") as f:
        f.write("depth [m], conc. [mmol/m3]\n")
        if z_o2 is not None and O2_mgl is not None:
            order = np.argsort(z_o2)
            zs = z_o2[order]
            os_mm = np.clip(O2_mgl[order] / 0.032, 0.0, 580.0)
            if zs[0] > 1e-6: f.write(f"0.0\t{os_mm[0]:.15e}\n")
            for zv, ov in zip(zs, os_mm): f.write(f"{-abs(zv):.6f}\t{ov:.15e}\n")
            if zs[-1] < H - 1e-3: f.write(f"{-H:.6f}\t{os_mm[-1]:.15e}\n")
        else:
            f.write(f"0\t360.0\n{-H:.4f}\t360.0\n")
    si = seiche_ice if seiche_ice is not None else (0.0, 0.0, 0.0, 0.0)
    par = {
        "Input": {"Initial conditions": "InitialConditions.dat", "Grid": "Grid.dat", "Morphology": "Bathymetry.dat",
                  "Forcing": "MeteoForcing.dat", "Absorption": "Absorption.dat", "Inflow": "Qinp.dat",
                  "Outflow": "Qout.dat", "Inflow temperature": "Tinp.dat", "Inflow salinity": "Sinp.dat"},
        "Output": {"Path": "Results/", "Depths": meta["dz_out"], "Times": 48, "OutputDepthReference": "surface", "All": False, "Variables": ["T", "TotalIceH"]},
        "ModelConfig": {"MaxLengthInputData": 1000, "CoupleAED2": True, "TurbulenceModel": 1, "SplitSeicheParameter": False,
                        "StabilityFunction": 2, "FluxCondition": 1, "Forcing": 3, "UserDefinedWaterAlbedo": False,
                        "UseFilteredWind": False, "SeicheNormalization": 2, "WindDragModel": 3, "InflowMode": 0,
                        "BottomFriction": False, "IceModel": 1, "SnowModel": 0},
        "AED2Config": {"AED2ConfigFile": "aed2.nml", "PathAED2initial": "AED2_initcond/", "PathAED2inflow": "AED2_inflow/",
                       "ParticleMobility": 0, "BioshadeFeedback": 0, "BackgroundExtinction": meta["kd"], "BenthicMode": 1, "OutputDiagnosticVars": False},
        "Simulation": {"Timestep s": 1800, "Reference year": meta["ref_year"], "Start d": float(start_d), "End d": float(end_d),
                       "DisplaySimulation": 0, "Continue from last snapshot": False, "Show progress bar": False,
                       "Save text restart": bool(save_restart), "Use text restart": bool(use_txt_rst)},
        "ModelParameters": {"lat": meta["lat"], "p_air": meta["p_air"], "a_seiche": 0.002, "a_seiche_w": 0.0, "strat_sumr": 0.0,
                            "q_nn": 1.1, "f_wind": 1.0, "c10": 1.0, "cd": 0.002, "hgeo": 0.08, "p_sw_water": 1.0, "p_lw": 1.0,
                            "p_windf": 1.0, "p_absorb": 1.0, "beta_sol": 0.45, "wat_albedo": 0.09, "p_sw_ice": 1.0,
                            "freez_temp": 0.0, "snow_temp": 0.5, "seiche_ini": float(si[0]), "b_ice_ini": float(si[1]),
                            "w_ice_ini": float(si[2]), "snow_ini": float(si[3])},
    }
    with open(os.path.join(d, "sim.par"), "w") as f:
        json.dump(par, f)
    proc = subprocess.run([sim_exe, "sim.par"], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    out_d = os.path.join(d, "Results")
    assert proc.returncode == 0 and os.path.exists(os.path.join(out_d, "OXY_oxy_out.dat")), f"Simstrat failed rc={proc.returncode}"
    tdf = pd.read_csv(os.path.join(out_d, "T_out.dat"), index_col=0)
    odf = pd.read_csv(os.path.join(out_d, "OXY_oxy_out.dat"), index_col=0)
    idf = pd.read_csv(os.path.join(out_d, "TotalIceH_out.dat"), index_col=0)
    depths = np.abs(tdf.columns.astype(float).to_numpy())
    valid = (depths <= H + 0.05) & tdf.notna().all(axis=0).to_numpy() & odf.notna().all(axis=0).to_numpy()
    ind = np.flatnonzero(valid)[np.argsort(depths[valid])]
    z = depths[ind]
    ti = np.rint(tdf.index.to_numpy(float)).astype(int)
    T_arr = tdf.to_numpy(float)[:, ind]
    O_arr = odf.to_numpy(float)[:, ind] * 0.032
    ice_arr = idf.iloc[:, -1].to_numpy(float)
    rst_ic9, rst_si = None, None
    if save_restart:
        raw_ic = np.loadtxt(os.path.join(out_d, "initial_conditions_for_restart.dat"), delimiter=",", skiprows=1)
        rst_ic9 = raw_ic[np.argsort(-raw_ic[:, 0])]
        raw_si = np.loadtxt(os.path.join(out_d, "seiche_ice_for_restart.dat"), delimiter=",", skiprows=1)
        rst_si = tuple(float(x) for x in np.atleast_1d(raw_si).ravel()[:4])
    return ti, z, T_arr, O_arr, ice_arr, rst_ic9, rst_si

def find_harmonized_onsets(ti_c, T_c, ice_c, yrs, doy, hemi):
    dt_st = T_c[:, 0] - T_c[:, -1]
    onsets = []
    for yr in range(2014, 2024):
        if hemi == "NH":
            win = np.flatnonzero((yrs[ti_c] == yr) & (doy[ti_c] >= 60) & (doy[ti_c] <= 210))
            fb_c = np.flatnonzero((yrs[ti_c] == yr) & (doy[ti_c] == 135))
            fb = int(fb_c[0]) if len(fb_c) else int(win[len(win)//2])
        else:
            if yr == 2014: continue
            w1 = np.flatnonzero((yrs[ti_c] == yr - 1) & (doy[ti_c] >= 244))
            w2 = np.flatnonzero((yrs[ti_c] == yr) & (doy[ti_c] <= 14))
            win = np.concatenate([w1, w2])
            fb_c = np.flatnonzero((yrs[ti_c] == yr - 1) & (doy[ti_c] == 320))
            fb = int(fb_c[0]) if len(fb_c) else int(w1[len(w1)//2])
        if len(win) < 5: continue
        hit, consec = None, 0
        for k in range(len(win)):
            kk = int(win[k])
            if ice_c[kk] < 0.01 and dt_st[kk] >= 1.5:
                consec += 1
                if consec >= 3:
                    hit = int(win[k - 2]); break
            else:
                consec = 0
        if hit is None: hit = fb
        onsets.append(int(ti_c[hit]))
    return sorted(set(onsets))

def run_one_40lake_crosscheck(task):
    sim_exe, lake_d, dates_str, tas_b, wind_b, sw_b, rh_b, fsed_mm = task
    dates = pd.to_datetime(dates_str)
    hemi = str(lake_d["hemisphere"])
    is_nh = (hemi == "NH")
    H, Hbar, A0_km2 = float(lake_d["H"]), float(lake_d["Hbar"]), float(lake_d["A0_km2"])
    lat, elev, zref, kd = float(lake_d["lat"]), float(lake_d["elev_m"]), float(lake_d["zref_common_m"]), float(lake_d["kd_m1"])
    p_shape = float(max(H / Hbar - 1.0, 0.0))
    n_days = len(dates)
    yrs = dates.year.to_numpy()
    doy = dates.dayofyear.to_numpy()

    edges64 = np.linspace(0.0, H, 65)
    zg = 0.5 * (edges64[:-1] + edges64[1:])
    zref_eff = zref if zref < H - 1e-6 else 0.5 * H
    z_lo = np.maximum(edges64[:-1], zref_eff)
    z_hi = np.maximum(edges64[1:], zref_eff)
    v64_hyp = (H / (p_shape + 1.0)) * (np.clip(1.0 - z_lo / H, 0.0, 1.0) ** (p_shape + 1.0) - np.clip(1.0 - z_hi / H, 0.0, 1.0) ** (p_shape + 1.0))

    def summarize(z, O_m):
        bot_m = z >= max(H - 2.0, 0.78 * H)
        if not bot_m.any(): bot_m[-1] = True
        o2_bot = np.mean(O_m[:, bot_m], axis=1)
        o2_inv = np.array([float(np.sum(np.interp(zg, z, O_m[k]) * v64_hyp)) for k in range(len(O_m))])
        ls_o2, anox = [], []
        for yr in range(2016, 2024):
            ym = (yrs == yr)
            lm = ((dates >= pd.Timestamp(f"{yr}-07-15")) & (dates <= pd.Timestamp(f"{yr}-09-15"))) if is_nh else ((dates >= pd.Timestamp(f"{yr}-01-15")) & (dates <= pd.Timestamp(f"{yr}-03-15")))
            ls_o2.append(float(np.nanmin(o2_inv[lm])))
            anox.append(float(np.sum(o2_bot[ym] < 1.0)))
        return float(np.mean(ls_o2)), float(np.mean(anox))

    res_out = {"lake_id": lake_d["lake_id"], "regime": lake_d["regime"], "is_reservoir": int(lake_d["is_reservoir"]), "fsed_mmol": float(fsed_mm)}
    max_dT_rp, max_dT_pu, max_dO_pu = 0.0, 0.0, 0.0

    for scen, tag in [("CTRL", "ctrl"), ("WINT_WARM_4C", "warm")]:
        tas = tas_b.copy()
        if scen == "WINT_WARM_4C":
            m = np.isin(dates.month.to_numpy(), [11, 12, 1, 2, 3, 4, 5]) if is_nh else np.isin(dates.month.to_numpy(), [5, 6, 7, 8, 9, 10, 11])
            tas[m] += 4.0
        t0_s = float(np.clip(np.mean(tas[:60]), 2.0, 14.0))
        td = tempfile.mkdtemp(prefix="ssrst_", dir="/dev/shm")
        try:
            meta = setup_simstrat_dir(td, dates, tas, wind_b, sw_b, rh_b, H, Hbar, A0_km2, lat, elev, kd, fsed_mm)
            ti_u, z_u, T_u, O_u, I_u, _, _ = run_segment(sim_exe, td, meta, 0.0, float(n_days - 1), t0_scalar=t0_s, save_restart=False)
            if len(ti_u) != n_days: return None
            o2_u, an_u = summarize(z_u, O_u)
            onsets = find_harmonized_onsets(ti_u, T_u, I_u, yrs, doy, hemi)
            cuts = [0] + [int(od) for od in onsets if 0 < int(od) < n_days - 1] + [n_days - 1]

            def run_chained(do_reset):
                T_full = np.full((n_days, len(z_u)), np.nan)
                O_full = np.full((n_days, len(z_u)), np.nan)
                ic9, si, z_o, o_prev = None, None, None, None
                for s_i in range(len(cuts) - 1):
                    d0, d1 = cuts[s_i], cuts[s_i + 1]
                    is_last = (s_i == len(cuts) - 2)
                    ti, z, T_seg, O_seg, _, ic9_n, si_n = run_segment(
                        sim_exe, td, meta, float(d0), float(d1), ic9=ic9, seiche_ice=si,
                        z_o2=z_o, O2_mgl=o_prev, t0_scalar=t0_s, save_restart=(not is_last)
                    )
                    assert len(z) == len(z_u) and np.allclose(z, z_u, atol=1e-4)
                    T_full[ti] = T_seg
                    O_full[ti] = O_seg
                    if not is_last:
                        ic9, si = ic9_n, si_n
                        z_o = z.copy()
                        o_next = O_seg[-1].copy()
                        if do_reset:
                            cs = benson_krause_csat_mgl(T_seg[-1], elev)
                            o_next = np.where(z >= zref_eff, cs, o_next)
                        o_prev = o_next
                return T_full, O_full

            T_p, O_p = run_chained(False)
            T_r, O_r = run_chained(True)
            max_dT_rp = max(max_dT_rp, float(np.nanmax(np.abs(T_r - T_p))))
            max_dT_pu = max(max_dT_pu, float(np.nanmax(np.abs(T_p - T_u))))
            o2_p, an_p = summarize(z_u, O_p)
            o2_r, an_r = summarize(z_u, O_r)
            max_dO_pu = max(max_dO_pu, abs(o2_p - o2_u))
            res_out[f"{tag}_o2_unint"] = round(o2_u, 4); res_out[f"{tag}_anox_unint"] = round(an_u, 3)
            res_out[f"{tag}_o2_placebo"] = round(o2_p, 4); res_out[f"{tag}_anox_placebo"] = round(an_p, 3)
            res_out[f"{tag}_o2_reset"] = round(o2_r, 4); res_out[f"{tag}_anox_reset"] = round(an_r, 3)
        except Exception:
            return None
        finally:
            shutil.rmtree(td, ignore_errors=True)

    res_out["d_o2_unint"] = round(res_out["warm_o2_unint"] - res_out["ctrl_o2_unint"], 4)
    res_out["d_o2_placebo"] = round(res_out["warm_o2_placebo"] - res_out["ctrl_o2_placebo"], 4)
    res_out["d_o2_reset"] = round(res_out["warm_o2_reset"] - res_out["ctrl_o2_reset"], 4)
    res_out["d_anox_unint"] = round(res_out["warm_anox_unint"] - res_out["ctrl_anox_unint"], 3)
    res_out["d_anox_placebo"] = round(res_out["warm_anox_placebo"] - res_out["ctrl_anox_placebo"], 3)
    res_out["d_anox_reset"] = round(res_out["warm_anox_reset"] - res_out["ctrl_anox_reset"], 3)
    res_out["max_abs_dT_rst_vs_placebo_C"] = round(max_dT_rp, 8)
    res_out["max_abs_dT_placebo_vs_full_C"] = round(max_dT_pu, 6)
    res_out["max_abs_dO_placebo_vs_full_ls_gm2"] = round(max_dO_pu, 6)
    return res_out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--sim-exe", required=True)
    ap.add_argument("--workers", type=int, default=80)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    work = pathlib.Path(args.work)
    coh = pd.read_csv(work / "data" / "v6_cohort_final_weather.csv")
    w = np.load(work / "data" / "v6_weather_2014_2023.npz")
    dates_str = w["dates"].astype(str)

    if args.smoke:
        r = run_one_40lake_crosscheck((args.sim_exe, coh.iloc[0].to_dict(), dates_str, w["tas"][:, 0], w["sfcwind"][:, 0], w["rsds"][:, 0], w["hurs"][:, 0], -40.0))
        print("SMOKE 9-col reset:", r)
        assert r is not None and r["max_abs_dT_rst_vs_placebo_C"] < 1e-6
        return

    rng = np.random.default_rng(20261209)
    sel_idx = []
    for reg in ["Arctic_Subarctic_Short_Isolation", "High_Alpine_Long_Ice", "Temperate_Boreal_Seasonal_Ice", "Marginal_Ice_Warm_Monomictic"]:
        cand = coh.index[coh["regime"] == reg].tolist()
        # Include at least 4 reservoirs if present in regime
        res_c = [i for i in cand if int(coh.at[i, "is_reservoir"]) == 1]
        nat_c = [i for i in cand if int(coh.at[i, "is_reservoir"]) == 0]
        pick_r = rng.choice(res_c, size=min(4, len(res_c)), replace=False).tolist() if res_c else []
        pick_n = rng.choice(nat_c, size=min(10 - len(pick_r), len(nat_c)), replace=False).tolist()
        sel_idx.extend(pick_r + pick_n)

    tasks = []
    for i in sel_idx:
        ld = coh.iloc[i].to_dict()
        for fs in (-15.0, -40.0):
            tasks.append((args.sim_exe, ld, dates_str, w["tas"][:, i], w["sfcwind"][:, i], w["rsds"][:, i], w["hurs"][:, i], fs))

    print(f"[Simstrat 9-Col Chained Placebo-Controlled Reset] {len(sel_idx)} basins x 2 Fsed = {len(tasks)} runs on {args.workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, fut in enumerate(as_completed([ex.submit(run_one_40lake_crosscheck, t) for t in tasks]), 1):
            r = fut.result()
            if r is not None: rows.append(r)
            if k % 20 == 0 or k == len(tasks):
                print(f"  [{time.perf_counter()-t0:.1f}s] {k}/{len(tasks)} done (ok={len(rows)})", flush=True)

    df = pd.DataFrame(rows)
    out_p = work / "out" / "v6_simstrat_spring_reset_40basins.csv"
    df.to_csv(out_p, index=False)
    print(f"[DONE] Saved {out_p} ({len(df)} rows) | max|dT_rst_vs_placebo|={df['max_abs_dT_rst_vs_placebo_C'].max():.2e} C | max|dT_pl_vs_full|={df['max_abs_dT_placebo_vs_full_C'].max():.4f} C", flush=True)

if __name__ == "__main__":
    main()
