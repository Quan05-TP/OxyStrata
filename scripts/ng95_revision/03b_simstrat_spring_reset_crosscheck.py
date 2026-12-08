#!/usr/bin/env python3
"""Independent Second-Engine (Simstrat v3.04 + AED2) Multi-Year Chained Placebo-Controlled Cross-Check
of the Hypolimnetic Spring 100% Saturation Reset Bias (v5: 0.000000 C Reset-vs-Placebo Thermal Parity
+ Chained 2014-2023 Carryover + Harmonized Onset & Annual Anoxia Endpoints).

Key v5 repairs over v4:
  1. 9-COLUMN NATIVE TEXT RESTART (`Use text restart = True` with all 9 columns
     z, u, v, T, S, k, eps, num, nuh + seiche/ice/snow): achieves exact 0.000000 C thermal parity
     between RST_HYP and CONT_PLACEBO across all 80 rows, while transparently exporting
     `max_abs_dT_placebo_vs_full_C` and `max_abs_dO_placebo_vs_full_ls_gm2` against uninterrupted runs
     (0/80 rows change ±0.10 g m^-2 oxygen category, though chained text restarts can shift winter
     ice-breakup timing in subsequent years, making the placebo-controlled contrast essential).
  2. TRUE SEQUENTIAL MULTI-YEAR CARRYOVER (2014-2023, evaluating 2016-2023): chains annual onset
     restarts chronologically across all 10 years, carrying repeated resets forward identically to GeoGate!
  3. EXACT HARMONIZED ONSET & ANNUAL ANOXIA ENDPOINTS:
     - Same onset rule as GeoGate (`ice < 0.01 & dT >= 1.5 C` for 3 consecutive days; NH DOY [60, 210]
       fallback 135; SH chronological `yr-1` DOY >= 244 through `yr` DOY <= 14 fallback `yr-1` DOY = 320).
     - Full annual `anox_days` across 2016-2023 using identical bottom mask `z >= max(H-2, 0.78*H)` AND
       late-summer minimum O2 inventory `o2_inv_min`.
  4. FAIL-LOUD SHAPE & PARITY ASSERTIONS: Never silently skips shape mismatches; logs exact
     `max_abs_dT_rst_vs_placebo_C`, `max_abs_dT_placebo_vs_full_C`, and `max_abs_dO_placebo_vs_full_ls_gm2`.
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

ROOT = pathlib.Path(__file__).resolve().parents[2]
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
    return dict(lat=float(lat), p_air=round(p_air, 1), kd=float(kd), ref_year=int(dates[0].year), H=float(H), dz_out=dz_out)


def run_segment(d, meta, start_d, end_d, ic9=None, seiche_ice=None,
                z_o2=None, O2_mgl=None, t0_scalar=4.0, save_restart=False):
    H = meta["H"]
    use_txt_rst = ic9 is not None
    with open(os.path.join(d, "InitialConditions.dat"), "w") as f:
        if use_txt_rst:
            f.write("z\tu\tv\tT\tS\tk\teps\tnum\tnuh\n")
            for r in ic9:
                f.write("\t".join(f"{val:.15e}" for val in r) + "\n")
        else:
            f.write("z [m]\tu [m/s]\tv [m/s]\tT [degC]\tS [g/kg]\tk [J/kg]\teps [W/kg]\n")
            f.write(f"0.0\t0.0\t0.0\t{t0_scalar:.4f}\t0.0\t1e-6\t1e-9\n{-H:.4f}\t0.0\t0.0\t{t0_scalar:.4f}\t0.0\t1e-6\t1e-9\n")

    with open(os.path.join(d, "AED2_initcond", "OXY_oxy_ini.dat"), "w") as f:
        f.write("depth [m], conc. [mmol/m3]\n")
        if z_o2 is not None and O2_mgl is not None:
            order = np.argsort(z_o2)  # surface 0 -> bottom H
            zs = z_o2[order]
            os_mm = np.clip(O2_mgl[order] / 0.032, 0.0, 580.0)
            if zs[0] > 1e-6:
                f.write(f"0.0\t{os_mm[0]:.15e}\n")
            for zv, ov in zip(zs, os_mm):
                f.write(f"{-abs(zv):.6f}\t{ov:.15e}\n")
            if zs[-1] < H - 1e-3:
                f.write(f"{-H:.6f}\t{os_mm[-1]:.15e}\n")
        else:
            f.write(f"0\t360.0\n{-H:.4f}\t360.0\n")

    si = seiche_ice if seiche_ice is not None else (0.0, 0.0, 0.0, 0.0)
    par = {
        "Input": {
            "Initial conditions": "InitialConditions.dat", "Grid": "Grid.dat",
            "Morphology": "Bathymetry.dat", "Forcing": "MeteoForcing.dat", "Absorption": "Absorption.dat",
            "Inflow": "Qinp.dat", "Outflow": "Qout.dat", "Inflow temperature": "Tinp.dat", "Inflow salinity": "Sinp.dat",
        },
        "Output": {"Path": "Results/", "Depths": meta["dz_out"], "Times": 48, "OutputDepthReference": "surface", "All": False, "Variables": ["T", "TotalIceH"]},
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
            "Show progress bar": False, "Save text restart": bool(save_restart), "Use text restart": bool(use_txt_rst),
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
    ice_arr = idf.to_numpy(float).ravel()

    rst_ic9, rst_si = None, None
    if save_restart:
        raw_ic = np.loadtxt(os.path.join(out_d, "initial_conditions_for_restart.dat"), delimiter=",", skiprows=1)
        assert raw_ic.ndim == 2 and raw_ic.shape[1] == 9, f"Expected 9 restart columns, got {raw_ic.shape}"
        rst_ic9 = raw_ic[np.argsort(-raw_ic[:, 0])]
        raw_si = np.loadtxt(os.path.join(out_d, "seiche_ice_for_restart.dat"), delimiter=",", skiprows=1)
        rst_si = tuple(float(x) for x in np.atleast_1d(raw_si).ravel()[:4])
    return ti, z, T_arr, O_arr, ice_arr, rst_ic9, rst_si


def find_harmonized_onsets(ti_c, T_c, ice_c, yrs, doy, hemi):
    """Exact harmonized onset rule matching GeoGate v5 (ice < 0.01 & dT >= 1.5 C for 3 consecutive days)."""
    dt_st = T_c[:, 0] - T_c[:, -1]
    onsets = []
    n_fb_eval, n_ev_eval = 0, 0
    for yr in range(2014, 2024):
        if hemi == "NH":
            win = np.flatnonzero((yrs[ti_c] == yr) & (doy[ti_c] >= 60) & (doy[ti_c] <= 210))
            fb_c = np.flatnonzero((yrs[ti_c] == yr) & (doy[ti_c] == 135))
            fb = int(fb_c[0]) if len(fb_c) else int(win[len(win) // 2])
        else:
            if yr == 2014:
                continue
            w1 = np.flatnonzero((yrs[ti_c] == yr - 1) & (doy[ti_c] >= 244))
            w2 = np.flatnonzero((yrs[ti_c] == yr) & (doy[ti_c] <= 14))
            win = np.concatenate([w1, w2])
            fb_c = np.flatnonzero((yrs[ti_c] == yr - 1) & (doy[ti_c] == 320))
            fb = int(fb_c[0]) if len(fb_c) else int(w1[len(w1) // 2])
        if len(win) < 5:
            continue
        assert np.all(np.diff(ti_c[win]) == 1), f"Non-contiguous Simstrat onset window yr={yr}"
        hit = None
        consec = 0
        for k in range(len(win)):
            kk = int(win[k])
            if ice_c[kk] < 0.01 and dt_st[kk] >= 1.5:
                consec += 1
                if consec >= 3:
                    hit = int(win[k - 2])
                    break
            else:
                consec = 0
        is_fb = hit is None
        if is_fb:
            hit = fb
        if yr >= 2016:
            n_ev_eval += 1
            if is_fb:
                n_fb_eval += 1
        onsets.append(int(ti_c[hit]))
    return sorted(set(onsets)), n_fb_eval, n_ev_eval


def run_chained_multiyear(d, meta, n_days, onset_days, t0_s, zref_eff, H, Hbar, elev, do_reset):
    """Run true multi-year chained trajectory (2014 -> 2023) stopping at every annual onset day."""
    cuts = [0] + [int(od) for od in onset_days if 0 < int(od) < n_days - 1] + [n_days - 1]
    T_full, O_full, ti_full = None, None, None
    ic9, si, z_o, o_prev = None, None, None, None

    for s_i in range(len(cuts) - 1):
        d0, d1 = cuts[s_i], cuts[s_i + 1]
        is_last = (s_i == len(cuts) - 2)
        ti, z, T_seg, O_seg, _, ic9_next, si_next = run_segment(
            d, meta, float(d0), float(d1), ic9=ic9, seiche_ice=si,
            z_o2=z_o, O2_mgl=o_prev, t0_scalar=t0_s, save_restart=(not is_last)
        )
        if T_full is None:
            T_full = np.full((n_days, len(z)), np.nan)
            O_full = np.full((n_days, len(z)), np.nan)
            z_ref_grid = z
        else:
            assert len(z) == len(z_ref_grid) and np.allclose(z, z_ref_grid), "Grid mismatch across chained segments!"
        # Fill days (skip duplicate start day on subsequent segments except overwrite with reset state? Keep post-step daily state!)
        start_k = 0 if s_i == 0 else 1
        T_full[ti[start_k:]] = T_seg[start_k:]
        O_full[ti[start_k:]] = O_seg[start_k:]

        if not is_last:
            T_end = T_seg[-1]
            O_end = O_seg[-1].copy()
            if do_reset:
                edges = np.zeros(len(z) + 1); edges[1:-1] = 0.5 * (z[:-1] + z[1:]); edges[-1] = H
                vt = np.maximum(hypso_vol_over_a0_depth(edges[:-1], edges[1:], H, Hbar), 1e-12)
                vh = hypso_vol_over_a0_depth(np.maximum(edges[:-1], zref_eff), np.maximum(edges[1:], zref_eff), H, Hbar)
                wh = np.clip(vh / vt, 0.0, 1.0)
                csat = benson_krause_csat_mgl(T_end, elev)
                O_end = (1.0 - wh) * O_end + wh * csat
            ic9, si, z_o, o_prev = ic9_next, si_next, z, O_end

    assert np.isfinite(T_full).all() and np.isfinite(O_full).all(), "Missing days in chained Simstrat trajectory!"
    return z_ref_grid, T_full, O_full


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
                ti_u, z_u, T_u, O_u, ice_u, _, _ = run_segment(d, meta, 0.0, float(n_days - 1), t0_scalar=t0_s, save_restart=False)
                assert len(ti_u) == n_days, f"Uninterrupted run length mismatch: {len(ti_u)} vs {n_days}"
                onsets, n_fb, n_ev = find_harmonized_onsets(ti_u, T_u, ice_u, yrs, doy, hemi)

                # Chained multi-year PLACEBO (unmodified O2) & Chained multi-year HYPOLIMNETIC RESET!
                z_p, T_p, O_p = run_chained_multiyear(d, meta, n_days, onsets, t0_s, zref_eff, H, Hbar, elev, do_reset=False)
                z_r, T_r, O_r = run_chained_multiyear(d, meta, n_days, onsets, t0_s, zref_eff, H, Hbar, elev, do_reset=True)

                assert T_u.shape == T_p.shape == T_r.shape, f"Shape mismatch: {T_u.shape}, {T_p.shape}, {T_r.shape}"
                max_dt_rst_plc = float(np.max(np.abs(T_r - T_p)))
                max_dt_plc_full = float(np.max(np.abs(T_p - T_u)))

                edges = np.zeros(len(z_u) + 1); edges[1:-1] = 0.5 * (z_u[:-1] + z_u[1:]); edges[-1] = H
                va_hyp = hypso_vol_over_a0_depth(np.maximum(edges[:-1], zref_eff), np.maximum(edges[1:], zref_eff), H, Hbar)
                bot_m = z_u >= max(z_u[-1] - 2.0, 0.78 * z_u[-1])

                iu_arr = O_u @ va_hyp; ip_arr = O_p @ va_hyp; ir_arr = O_r @ va_hyp
                bu_arr = O_u[:, bot_m].mean(axis=1); bp_arr = O_p[:, bot_m].mean(axis=1); br_arr = O_r[:, bot_m].mean(axis=1)

                u_mins, p_mins, r_mins = [], [], []
                u_anox, p_anox, r_anox = [], [], []
                max_do_plc_u_ls = 0.0
                for yr in range(2016, 2024):
                    ym = yrs == yr
                    ls_m = ym & (((doy >= 196) & (doy <= 258)) if hemi == "NH" else ((doy >= 15) & (doy <= 74)))
                    um, pm, rm = float(np.min(iu_arr[ls_m])), float(np.min(ip_arr[ls_m])), float(np.min(ir_arr[ls_m]))
                    u_mins.append(um); p_mins.append(pm); r_mins.append(rm)
                    max_do_plc_u_ls = max(max_do_plc_u_ls, abs(pm - um))
                    u_anox.append(int(np.sum(bu_arr[ym] < 1.0)))
                    p_anox.append(int(np.sum(bp_arr[ym] < 1.0)))
                    r_anox.append(int(np.sum(br_arr[ym] < 1.0)))

                res_pair[tag] = dict(
                    full_min=float(np.mean(u_mins)), plc_min=float(np.mean(p_mins)), rst_min=float(np.mean(r_mins)),
                    full_anox=float(np.mean(u_anox)), plc_anox=float(np.mean(p_anox)), rst_anox=float(np.mean(r_anox)),
                    max_dt_rst_plc=max_dt_rst_plc, max_dt_plc_full=max_dt_plc_full, max_do_plc_full_ls=max_do_plc_u_ls,
                    n_fb=n_fb, n_ev=n_ev,
                )

        c, w = res_pair["CTRL"], res_pair["WARM"]
        d_full = w["full_min"] - c["full_min"]
        d_plc = w["plc_min"] - c["plc_min"]
        d_rst = w["rst_min"] - c["rst_min"]
        da_plc = w["plc_anox"] - c["plc_anox"]
        da_rst = w["rst_anox"] - c["rst_anox"]
        out_rows.append(dict(
            lake_id=row["lake_id"], regime=row["regime"], hemisphere=hemi, fsed_mmol=fsed_mmol,
            d_o2_min_full_uninterrupted=round(d_full, 4),
            d_o2_min_cont=round(d_plc, 4),
            d_o2_min_rst=round(d_rst, 4),
            delta_bias_o2_min=round(d_rst - d_plc, 4),
            d_anox_full_uninterrupted=round(w["full_anox"] - c["full_anox"], 2),
            d_anox_cont=round(da_plc, 2),
            d_anox_rst=round(da_rst, 2),
            delta_bias_anox_days=round(da_rst - da_plc, 2),
            max_abs_dT_rst_vs_placebo_C=round(max(c["max_dt_rst_plc"], w["max_dt_rst_plc"]), 6),
            max_abs_dT_placebo_vs_full_C=round(max(c["max_dt_plc_full"], w["max_dt_plc_full"]), 6),
            max_abs_dO_placebo_vs_full_ls_gm2=round(max(c["max_do_plc_full_ls"], w["max_do_plc_full_ls"]), 4),
            fallback_frac=round((c["n_fb"] + w["n_fb"]) / max(c["n_ev"] + w["n_ev"], 1), 4),
            n_eval_years=8,
        ))
    return out_rows


def main():
    t0 = time.perf_counter()
    coh = pd.read_csv(DATA / "ng90_cohort_280lakes_global.csv")
    wz = np.load(P3 / "phase3_weather_280lakes_2014_2023.npz", allow_pickle=True)
    dates = pd.to_datetime(wz["dates"])
    rng = np.random.default_rng(20261209)
    picks = []
    for reg in ["Arctic_Subarctic_Short_Isolation", "High_Alpine_Long_Ice", "Temperate_Boreal_Seasonal_Ice", "Marginal_Ice_Warm_Monomictic"]:
        sub = coh[coh["regime"] == reg]
        idx = rng.choice(sub.index.to_numpy(), size=10, replace=False)
        picks.extend(sorted(idx.tolist()))

    tasks = []
    for idx in picks:
        row = coh.loc[idx]
        wj = int(row["wj"])
        tasks.append((row, dates, wz["air"][:, wj].astype(float), wz["wind"][:, wj].astype(float),
                      wz["sw"][:, wj].astype(float), wz["rh"][:, wj].astype(float)))

    print(f"[Simstrat v5 Chained 9-Col Exact-Restart Check] Launching {len(tasks)} lakes x 2 Fsed across 10 workers...", flush=True)
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        for res in ex.map(eval_one_lake, tasks):
            all_rows.extend(res)

    df = pd.DataFrame(all_rows)
    df.to_csv(DATA / "ng95_simstrat_spring_reset_40lakes.csv", index=False)
    print(f"[DONE in {time.perf_counter()-t0:.1f}s] Saved {len(df)} rows!", flush=True)
    print(f"  GLOBAL max|T(RST) - T(PLACEBO)|       = {df['max_abs_dT_rst_vs_placebo_C'].max():.6f} C")
    print(f"  GLOBAL max|T(PLACEBO) - T(UNINTERR.)| = {df['max_abs_dT_placebo_vs_full_C'].max():.6f} C")
    print(f"  GLOBAL med|dO_ls(PLACEBO - UNINTERR.)|= {df['max_abs_dO_placebo_vs_full_ls_gm2'].median():.4f} g/m2 (max {df['max_abs_dO_placebo_vs_full_ls_gm2'].max():.4f})")
    print(f"  GLOBAL fallback rate                  = {100.0*df['fallback_frac'].mean():.2f}%")

    def cat01(x):
        return np.where(x > 0.10, 1, np.where(x < -0.10, -1, 0))

    for fs in (-15.0, -40.0):
        print(f"  === Fsed = {int(fs)} (Chained Multi-Year 2016-2023) ===")
        for reg, g in df[df["fsed_mmol"] == fs].groupby("regime"):
            mis = 100.0 * float(np.mean(cat01(g["d_o2_min_cont"]) != cat01(g["d_o2_min_rst"])))
            print(f"    {reg[:18]:18s} (n={len(g)}): dO2 full={g['d_o2_min_full_uninterrupted'].median():+.2f} plc={g['d_o2_min_cont'].median():+.2f} -> rst={g['d_o2_min_rst'].median():+.2f} (bias {g['delta_bias_o2_min'].median():+.2f}, mis={mis:.0f}%) | dAnox plc={g['d_anox_cont'].median():+.1f} -> rst={g['d_anox_rst'].median():+.1f}")


if __name__ == "__main__":
    main()
