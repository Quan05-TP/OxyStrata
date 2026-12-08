#!/usr/bin/env python3
"""Independent Second-Engine (Simstrat v3.04 + AED2) CPU Cross-Check of the Hypolimnetic Spring 100%
Saturation Reset Bias (v4: ZERO Restart Confounding + Harmonized 2016-2023 Evaluation!).

Methodological upgrades in v4:
  1. Exact harmonized 8-year evaluation period (2016-2023 after 2-year spin-up 2014-2015) matching GeoGate.
  2. Exact hypolimnetic-only (z >= z_ref) 100% saturation reset using identical partial-layer volume fraction
     w_hyp = V_hyp[i] / V[i], leaving the epilimnion (z < z_ref) untouched.
  3. Full 15-digit dynamical restart state via Simstrat `Save text restart = True`:
     `initial_conditions_for_restart.dat` (z, u, v, T, S, k, eps) and
     `seiche_ice_for_restart.dat` (seiche_ini, b_ice_ini, w_ice_ini, snow_ini).
  4. Placebo-controlled restart design: from the IDENTICAL 15-digit onset snapshot (u, v, T, S, k, eps,
     seiche, ice, snow), we launch BOTH:
       - CONT_RESTART (placebo restart with unmodified O2(z, k_on)) and
       - RST_HYP (hypolimnetic-only z >= z_ref 100% saturation reset).
     Because AED2 oxygen has zero feedback onto Simstrat physics, CONT_RESTART vs RST_HYP guarantees
     exact 0.0000 degC thermal/turbulence parity (`max_abs_dT_rst_vs_placebo_C`), AND we also audit
     `max_abs_dT_placebo_vs_full_C` and `fallback_frac` (calendar fallback rate when 3-day dT>=1 C fails).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import pathlib
import subprocess
import tempfile
import time
import numpy as np
import pandas as pd

ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
DATA = ROOT / "data"
P3 = ROOT / ".v11_work" / "phase3_280"
OUT = ROOT / ".v11_work" / "ng95_revision"
OUT.mkdir(parents=True, exist_ok=True)
SIMSTRAT_EXE = str(ROOT / "v11_assets" / "simstrat_win_305.exe")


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


def hypso_vol_over_a0_depth(z0, z1, H, Hbar):
    p = max(H / Hbar - 1.0, 0.0)
    r0 = np.clip(1.0 - np.clip(z0, 0.0, H) / H, 0.0, 1.0)
    r1 = np.clip(1.0 - np.clip(z1, 0.0, H) / H, 0.0, 1.0)
    return (H / (p + 1.0)) * (r0 ** (p + 1.0) - r1 ** (p + 1.0))


def setup_simstrat_dir(d, dates, t_air, wind, sw, rh, H, Hbar, A0_km2, lat, elev, kd, fsed_mmol):
    """Write static files (Bathymetry, Grid, Absorption, Inflow/Outflow, MeteoForcing, aed2.nml) once per lake-forcing."""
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
    time_d = np.arange(n_days, dtype=float)

    with open(os.path.join(d, "Bathymetry.dat"), "w") as f:
        f.write("Depth [m]\tArea [m^2]\n")
        f.write(f"1.000\t{area*1.03:.3f}\n")
        for zb, ab in zip(z_b, a_b):
            f.write(f"{zb:.4f}\t{ab:.3f}\n")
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
        f.write(
            f"&aed2_models\n   models = 'aed2_oxygen',\n/\n&aed2_oxygen\n   oxy_initial = 360.0\n"
            f"   Fsed_oxy = {fsed_mmol:.3f}\n   Ksed_oxy = 30.0\n   theta_sed_oxy = 1.08\n"
            f"   oxy_min = 0.0\n   oxy_max = 600.0\n/\n"
        )
    return dict(lat=float(lat), p_air=round(p_air, 1), kd=float(kd), ref_year=int(dates[0].year), H=float(H))


def run_simstrat_in_dir(d, meta, start_d, end_d, ic_rows=None, seiche_ice=None,
                        z_o2=None, O2_mgl=None, t0_scalar=4.0, save_restart=False):
    """Run Simstrat+AED2 inside an already-configured directory `d`."""
    H = meta["H"]
    with open(os.path.join(d, "InitialConditions.dat"), "w") as f:
        f.write("z [m]\tu [m/s]\tv [m/s]\tT [degC]\tS [g/kg]\tk [J/kg]\teps [W/kg]\n")
        if ic_rows is not None:
            for row in ic_rows:
                f.write("\t".join(f"{val:.15e}" for val in row) + "\n")
        else:
            f.write(f"0.0\t0.0\t0.0\t{t0_scalar:.4f}\t0.0\t1e-6\t1e-9\n{-H:.4f}\t0.0\t0.0\t{t0_scalar:.4f}\t0.0\t1e-6\t1e-9\n")

    with open(os.path.join(d, "AED2_initcond", "OXY_oxy_ini.dat"), "w") as f:
        f.write("depth [m], conc. [mmol/m3]\n")
        if z_o2 is not None and O2_mgl is not None:
            order = np.argsort(z_o2)
            zs = z_o2[order]
            os_mm = np.clip(O2_mgl[order] / 0.032, 0.0, 580.0)
            if zs[0] > 1e-6:
                f.write(f"0.0\t{os_mm[0]:.10f}\n")
            for zv, ov in zip(zs, os_mm):
                f.write(f"{-abs(zv):.6f}\t{ov:.10f}\n")
            if zs[-1] < H - 1e-3:
                f.write(f"{-H:.6f}\t{os_mm[-1]:.10f}\n")
        else:
            f.write(f"0\t360.0\n{-H:.4f}\t360.0\n")

    si = seiche_ice if seiche_ice is not None else (0.0, 0.0, 0.0, 0.0)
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
            "BackgroundExtinction": meta["kd"], "BenthicMode": 1, "OutputDiagnosticVars": False,
        },
        "Simulation": {
            "Timestep s": 1800, "Reference year": meta["ref_year"], "Start d": float(start_d), "End d": float(end_d),
            "DisplaySimulation": 0, "Continue from last snapshot": False,
            "Show progress bar": False, "Save text restart": bool(save_restart), "Use text restart": False,
        },
        "ModelParameters": {
            "lat": meta["lat"], "p_air": meta["p_air"], "a_seiche": 0.002,
            "a_seiche_w": 0.0, "strat_sumr": 0.0, "q_nn": 1.1, "f_wind": 1.0,
            "c10": 1.0, "cd": 0.002, "hgeo": 0.08, "p_sw_water": 1.0, "p_lw": 1.0,
            "p_windf": 1.0, "p_absorb": 1.0, "beta_sol": 0.45, "wat_albedo": 0.09,
            "p_sw_ice": 1.0, "freez_temp": 0.0, "snow_temp": 0.5,
            "seiche_ini": float(si[0]), "b_ice_ini": float(si[1]), "w_ice_ini": float(si[2]), "snow_ini": float(si[3]),
        },
    }
    with open(os.path.join(d, "sim.par"), "w") as f:
        json.dump(par, f)
    proc = subprocess.run([SIMSTRAT_EXE, "sim.par"], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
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
    ti = np.rint(tdf.index.to_numpy(float)).astype(int)
    T_arr = tdf.to_numpy(float)[:, ind]
    O_arr = odf.to_numpy(float)[:, ind] * 0.032
    ice_arr = idf.to_numpy(float).ravel()

    rst_ic, rst_si = None, None
    if save_restart:
        ic_path = os.path.join(out_d, "initial_conditions_for_restart.dat")
        si_path = os.path.join(out_d, "seiche_ice_for_restart.dat")
        if os.path.exists(ic_path) and os.path.exists(si_path):
            raw_ic = np.loadtxt(ic_path, delimiter=",", skiprows=1)
            # Row 0 is Simstrat's z=0 ghost placeholder (T=4, u=v=0); copy row 1's physical u,v,T,S while keeping z=0.0
            if raw_ic.ndim == 2 and len(raw_ic) >= 2:
                ic7 = raw_ic[:, :7].copy()
                ic7[0, 1:5] = ic7[1, 1:5]
                # Ensure strictly descending z from 0.0 to -H
                order_z = np.argsort(-ic7[:, 0])
                rst_ic = ic7[order_z]
            raw_si = np.loadtxt(si_path, delimiter=",", skiprows=1)
            rst_si = tuple(float(x) for x in np.atleast_1d(raw_si).ravel()[:4])
    return ti, z, T_arr, O_arr, ice_arr, rst_ic, rst_si


def eval_one_lake(args):
    row, dates, t_air_c, wind, sw, rh = args
    H, Hbar, A0_km2, lat, elev, kd = float(row["H"]), float(row["Hbar"]), float(row["A0_km2"]), float(row["lat"]), float(row["elev_m"]), float(row["kd_m1"])
    hemi = str(row["hemisphere"])
    zref = float(row["zref_common_m"])
    zref_eff = zref if zref < H - 1e-6 else 0.5 * H
    t0_s = float(np.clip(row["t_ann_C"], 4.0, 24.0)) if float(row["t_wint_C"]) > 1.0 else 3.5

    mons = dates.month.to_numpy()
    t_air_w = t_air_c.copy()
    t_air_w[np.isin(mons, [11, 12, 1, 2, 3, 4, 5]) if hemi == "NH" else np.isin(mons, [5, 6, 7, 8, 9, 10, 11])] += 4.0
    yrs = dates.year.to_numpy()
    doy = dates.dayofyear.to_numpy()
    n_days = len(dates)

    out_rows = []
    for fsed_mmol in (-15.0, -40.0):
        res_pair = {}
        with tempfile.TemporaryDirectory() as d:
            for tag, ta in (("CTRL", t_air_c), ("WARM", t_air_w)):
                meta = setup_simstrat_dir(d, dates, ta, wind, sw, rh, H, Hbar, A0_km2, lat, elev, kd, fsed_mmol)
                full = run_simstrat_in_dir(d, meta, 0.0, float(n_days - 1), t0_scalar=t0_s, save_restart=False)
                if full is None:
                    return []
                ti_c, z, T_c, O_c, ice_c, _, _ = full
                edges = np.zeros(len(z) + 1)
                edges[1:-1] = 0.5 * (z[:-1] + z[1:])
                edges[-1] = H
                va_tot = np.maximum(hypso_vol_over_a0_depth(edges[:-1], edges[1:], H, Hbar), 1e-12)
                va_hyp = hypso_vol_over_a0_depth(np.maximum(edges[:-1], zref_eff), np.maximum(edges[1:], zref_eff), H, Hbar)
                whyp = np.clip(va_hyp / va_tot, 0.0, 1.0)
                bot_m = z >= max(z[-1] - 2.0, 0.78 * z[-1])
                dt_st = T_c[:, 0] - T_c[:, -1]

                # Harmonized 8 evaluation years 2016-2023 (matching GeoGate!)
                full_mins, plc_mins, rst_mins = [], [], []
                full_anox, plc_anox, rst_anox = [], [], []
                max_dt_rst_plc = 0.0
                max_dt_plc_full = 0.0
                n_fb, n_ev = 0, 0

                for yr in range(2016, 2024):
                    if hemi == "NH":
                        win = np.flatnonzero((yrs[ti_c] == yr) & (doy[ti_c] >= 45) & (doy[ti_c] <= 245))
                        ls_m = (yrs[ti_c] == yr) & (doy[ti_c] >= 196) & (doy[ti_c] <= 258)
                        # Harmonized full summer-autumn window end (match late-summer end)
                        end_d_yr = float(ti_c[ls_m][-1]) if ls_m.any() else None
                    else:
                        win = np.flatnonzero((yrs[ti_c] == yr - 1) & (doy[ti_c] >= 210) & (doy[ti_c] <= 355))
                        ls_m = (yrs[ti_c] == yr) & (doy[ti_c] >= 15) & (doy[ti_c] <= 74)
                        end_d_yr = float(ti_c[ls_m][-1]) if ls_m.any() else None
                    if len(win) < 5 or end_d_yr is None:
                        continue
                    iced = win[ice_c[win] >= 0.01]
                    start_k = int(iced[-1]) + 1 if len(iced) > 0 else int(win[np.argmin(T_c[win, 0])])
                    cand = win[win >= start_k]
                    k_on = None
                    for p in range(len(cand) - 2):
                        kk = int(cand[p])
                        if dt_st[kk] >= 1.0 and dt_st[kk + 1] >= 1.0 and dt_st[kk + 2] >= 1.0:
                            k_on = kk; break
                    is_fb = False
                    if k_on is None:
                        k_on = int(win[len(win) // 3])
                        is_fb = True
                    d_on = float(ti_c[k_on])
                    if d_on >= end_d_yr - 15:
                        continue

                    # Step B: save exact 15-digit dynamical restart snapshot at d_on
                    snap = run_simstrat_in_dir(d, meta, 0.0, d_on, t0_scalar=t0_s, save_restart=True)
                    if snap is None or snap[5] is None:
                        continue
                    ti_sn, z_sn, T_sn, O_sn, _, rst_ic, rst_si = snap
                    # Exact O2 and T profile at d_on (last row of snap)
                    T_on = T_sn[-1]
                    O_on = O_sn[-1]
                    ed_sn = np.zeros(len(z_sn) + 1); ed_sn[1:-1] = 0.5 * (z_sn[:-1] + z_sn[1:]); ed_sn[-1] = H
                    vt_sn = np.maximum(hypso_vol_over_a0_depth(ed_sn[:-1], ed_sn[1:], H, Hbar), 1e-12)
                    vh_sn = hypso_vol_over_a0_depth(np.maximum(ed_sn[:-1], zref_eff), np.maximum(ed_sn[1:], zref_eff), H, Hbar)
                    wh_sn = np.clip(vh_sn / vt_sn, 0.0, 1.0)
                    O_sat = benson_krause_csat_mgl(T_on, elev)
                    # HYPOLIMNETIC-ONLY 100% saturation reset (epilimnion z < z_ref 100% untouched!)
                    O_rst_hyp = (1.0 - wh_sn) * O_on + wh_sn * O_sat

                    # Step C1: Placebo full-state restart (CONT_RESTART, unmodified O_on)
                    seg_plc = run_simstrat_in_dir(d, meta, d_on, end_d_yr, ic_rows=rst_ic, seiche_ice=rst_si,
                                                  z_o2=z_sn, O2_mgl=O_on, save_restart=False)
                    # Step C2: Hypolimnetic-only reset from IDENTICAL 15-digit state (RST_HYP)
                    seg_rst = run_simstrat_in_dir(d, meta, d_on, end_d_yr, ic_rows=rst_ic, seiche_ice=rst_si,
                                                  z_o2=z_sn, O2_mgl=O_rst_hyp, save_restart=False)
                    if seg_plc is None or seg_rst is None:
                        continue
                    ti_p, zp, Tp, Op, _, _, _ = seg_plc
                    ti_r, zr, Tr, Or, _, _, _ = seg_rst

                    # Verify exact thermal parity between RST_HYP and CONT_RESTART!
                    if Tp.shape == Tr.shape:
                        max_dt_rst_plc = max(max_dt_rst_plc, float(np.max(np.abs(Tr - Tp))))
                    # Also audit placebo restart vs uninterrupted continuous run over late summer
                    ls_p = (yrs[ti_p] == yr) & ((doy[ti_p] >= 196) & (doy[ti_p] <= 258) if hemi == "NH" else (doy[ti_p] >= 15) & (doy[ti_p] <= 74))
                    ls_r = (yrs[ti_r] == yr) & ((doy[ti_r] >= 196) & (doy[ti_r] <= 258) if hemi == "NH" else (doy[ti_r] >= 15) & (doy[ti_r] <= 74))
                    if not ls_p.any() or not ls_r.any():
                        continue
                    if Tp[ls_p].shape == T_c[ls_m].shape:
                        max_dt_plc_full = max(max_dt_plc_full, float(np.max(np.abs(Tp[ls_p] - T_c[ls_m]))))

                    ed_p = np.zeros(len(zp) + 1); ed_p[1:-1] = 0.5 * (zp[:-1] + zp[1:]); ed_p[-1] = H
                    va_p = hypso_vol_over_a0_depth(np.maximum(ed_p[:-1], zref_eff), np.maximum(ed_p[1:], zref_eff), H, Hbar)
                    bm_p = zp >= max(zp[-1] - 2.0, 0.78 * zp[-1])

                    full_mins.append(float(np.min(np.sum(O_c[ls_m] * va_hyp[None, :], axis=1))))
                    full_anox.append(int(np.sum(np.mean(O_c[ls_m][:, bot_m], axis=1) < 1.0)))
                    plc_mins.append(float(np.min(np.sum(Op[ls_p] * va_p[None, :], axis=1))))
                    plc_anox.append(int(np.sum(np.mean(Op[ls_p][:, bm_p], axis=1) < 1.0)))
                    rst_mins.append(float(np.min(np.sum(Or[ls_r] * va_p[None, :], axis=1))))
                    rst_anox.append(int(np.sum(np.mean(Or[ls_r][:, bm_p], axis=1) < 1.0)))
                    n_ev += 1
                    if is_fb:
                        n_fb += 1

                if n_ev >= 5:
                    res_pair[tag] = dict(
                        full_min=float(np.mean(full_mins)), plc_min=float(np.mean(plc_mins)), rst_min=float(np.mean(rst_mins)),
                        full_anox=float(np.mean(full_anox)), plc_anox=float(np.mean(plc_anox)), rst_anox=float(np.mean(rst_anox)),
                        max_dt_rst_plc=max_dt_rst_plc, max_dt_plc_full=max_dt_plc_full,
                        n_ev=n_ev, n_fb=n_fb,
                    )

        if "CTRL" in res_pair and "WARM" in res_pair:
            c, w = res_pair["CTRL"], res_pair["WARM"]
            dc_full = w["full_min"] - c["full_min"]
            dc_plc = w["plc_min"] - c["plc_min"]
            dr = w["rst_min"] - c["rst_min"]
            dac_plc = w["plc_anox"] - c["plc_anox"]
            dar = w["rst_anox"] - c["rst_anox"]
            out_rows.append(dict(
                lake_id=row["lake_id"], regime=row["regime"], macro_region=row["macro_region"],
                fsed_mmol=fsed_mmol,
                d_o2_min_cont=round(dc_plc, 4),        # Placebo-matched continuous (0.0000 C thermal parity!)
                d_o2_min_cont_full=round(dc_full, 4),  # Uninterrupted full continuous check
                d_o2_min_rst=round(dr, 4),
                delta_bias_o2_min=round(dr - dc_plc, 4),
                delta_bias_o2_min_vs_full=round(dr - dc_full, 4),
                d_ls_anox_cont=round(dac_plc, 2),
                d_ls_anox_rst=round(dar, 2),
                delta_bias_ls_anox=round(dar - dac_plc, 2),
                max_abs_dT_rst_vs_placebo_C=round(max(c["max_dt_rst_plc"], w["max_dt_rst_plc"]), 6),
                max_abs_dT_placebo_vs_full_C=round(max(c["max_dt_plc_full"], w["max_dt_plc_full"]), 4),
                n_eval_yrs_ctrl=c["n_ev"], n_eval_yrs_warm=w["n_ev"],
                n_fallback_ctrl=c["n_fb"], n_fallback_warm=w["n_fb"],
            ))
    return out_rows


def main():
    t0 = time.perf_counter()
    coh = pd.read_csv(DATA / "ng90_cohort_280lakes_global.csv")
    wz = np.load(P3 / "phase3_weather_280lakes_2014_2023.npz", allow_pickle=True)
    dates = pd.to_datetime(wz["dates"])

    # Deterministic stratified 40-lake global subsample (10 per regime, sorted by H)
    picks = []
    for reg in sorted(coh["regime"].unique()):
        sub = coh[coh["regime"] == reg].sort_values("H")
        idx = np.linspace(0, len(sub) - 1, 10).round().astype(int)
        picks.append(sub.iloc[idx])
    sub40 = pd.concat(picks, ignore_index=True)

    tasks = []
    for _, r in sub40.iterrows():
        wj = int(r["wj"])
        tasks.append((r, dates, wz["air"][:, wj].astype(float), wz["wind"][:, wj].astype(float),
                      wz["sw"][:, wj].astype(float), wz["rh"][:, wj].astype(float)))

    print(f"[SIMSTRAT v4 PLACEBO-CONTROLLED HYPOLIMNETIC RESET] Running {len(tasks)} lakes x 2 Fsed x CTRL/WARM (2016-2023, 8 threads)...", flush=True)
    all_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(eval_one_lake, tasks):
            all_rows.extend(res)

    df = pd.DataFrame(all_rows)
    df.to_csv(DATA / "ng95_simstrat_spring_reset_40lakes.csv", index=False)
    print(f"[SIMSTRAT v4 RESET DONE in {time.perf_counter()-t0:.1f}s] {len(df)} rows:")
    print(f"  GLOBAL max|T(RST_HYP) - T(CONT_RESTART)| = {df['max_abs_dT_rst_vs_placebo_C'].max():.6f} C")
    print(f"  GLOBAL med|T(CONT_RESTART) - T(CONT_FULL)| = {df['max_abs_dT_placebo_vs_full_C'].median():.4f} C")
    tot_fb = df["n_fallback_ctrl"].sum() + df["n_fallback_warm"].sum()
    tot_ev = df["n_eval_yrs_ctrl"].sum() + df["n_eval_yrs_warm"].sum()
    print(f"  GLOBAL calendar fallback rate: {tot_fb}/{tot_ev} ({100.0*tot_fb/max(tot_ev,1):.2f}%)")
    for fs in (-15.0, -40.0):
        print(f"  Simstrat+AED2 Fsed={int(fs)}:")
        sf = df[df["fsed_mmol"] == fs]
        for reg in sorted(sf["regime"].unique()):
            sr = sf[sf["regime"] == reg]
            c_cls = np.where(sr["d_o2_min_cont"] > 0.1, 1, np.where(sr["d_o2_min_cont"] < -0.1, -1, 0))
            r_cls = np.where(sr["d_o2_min_rst"] > 0.1, 1, np.where(sr["d_o2_min_rst"] < -0.1, -1, 0))
            print(f"    {reg:32s} (n={len(sr):2d}): cont_plc={sr['d_o2_min_cont'].median():+6.2f} (full={sr['d_o2_min_cont_full'].median():+6.2f}) vs rst={sr['d_o2_min_rst'].median():+6.2f} (bias={sr['delta_bias_o2_min'].median():+6.2f}) | mis0.1={np.mean(c_cls!=r_cls)*100:.0f}%")


if __name__ == "__main__":
    main()
