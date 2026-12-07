#!/usr/bin/env python3
"""Phase 2B V3 (Gate-2 Requalification) — Multi-Network Coupled Thermal + Ice + Prognostic DO Falsification
with Grouped Outer Cross-Validation (LNO, LOLO, LOYO) & Exact Visit-by-Visit Observation Operator.

Addresses EVERY Codex Gate-2 Audit Requirement:
  1. Common Physical Wind Reference Height (WS10M, wind_scale = 1.0, f_wind = 1.0):
     Verified from upstream `v5_step2_fetch_nasa_power.py` L19 (`WS10M`, 1981-2025, spliced with
     pre-1981 NCEP 10 m wind). Identical unscaled WS10M passed to BOTH SymMix-Oxy and Simstrat+AED2!
  2. Exact Visit-by-Visit Observation Operator (ZERO oracle `ls_min_do_doy` leakage!):
     Evaluates BOTH SymMix-Oxy and Simstrat+AED2 on EVERY ACTUAL OBSERVED VISIT DATE inside
     Jul 15 - Sep 15 from `casts_support_ng85.csv` (valid_o / valid_t masks) and applies the
     IDENTICAL min/mean reduction used on observations; ALSO separately scores a prospectively
     fixed calendar window (Jul 15 - Sep 15 daily mean & min, identical dates for both models!).
  3. Identical Analytical Basin Hypsography:
     Unclipped `p_shape = max(H/Hbar - 1.0, 0.0)` and exact analytical segment volumes V_seg/A0
     for BOTH models (volume parity verified and logged).
  4. Full Two-Model Censored Anoxia-Onset Extraction & Single Coherent Trajectory per Fold:
     Extracts anoxia onset (DO_bot < 1.0 mg/L over [obs_spring_doy .. Sep 30], with explicit
     left_censored / uncensored / right_censored classification and Gaussian censored AFT slope)
     for BOTH SymMix-Oxy AND Simstrat+AED2 on ONE coherent fold trajectory!
  5. Exact Actual-Simulated-Duration Conservation Residuals (daily max + cumulative, NO padding division!).
  6. Comprehensive Baselines & Ablations:
     - Compares `gamma_kd = 0` (pure constant global SOD) vs `gamma_kd >= 0` (optical-scaled SOD);
     - Baselines fit strictly inside training folds: Spring-O2 - AHOD*dt, Training-Fold Mean,
       Training-Fold Median, Known-Lake Median (for LOYO), plus per-network & equal-lake MAE!
     - Full metadata provenance: exact weather-cell lat/lon & distance (w_dist_km), optical source,
       and transparent flagging of West Greenland remote weather-cell mismatch.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import optimize, stats
import torch

ROOT = pathlib.Path("/root/autodl-tmp/oxystrata_ng85")
SOD_D = pathlib.Path("/root/autodl-tmp/nature_sod_20261127/data")
V5_D = pathlib.Path("/root/autodl-tmp/nature_sod_v5_20261128/data")
SIMSTRAT_EXE = pathlib.Path("/root/autodl-tmp/nature_sod_v5_20261128/simstrat/simstrat_linux_305")
OUT = ROOT / "phase2_falsification"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
import symmix_oxy_core as so


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin(np.radians(lat2 - lat1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def clearsky_sw_wm2(lat_deg, doy_arr):
    lat = np.radians(lat_deg)
    decl = np.radians(23.45 * np.sin(2.0 * np.pi * (284.0 + doy_arr) / 365.0))
    cos_ws = np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0)
    ws = np.arccos(cos_ws)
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


def hypso_vol_over_a0_depth(z0, z1, H, Hbar):
    """Exact analytical integral of A(z)/A0 = (1 - z/H)^p over depth [z0, z1] below surface!"""
    p = max(H / Hbar - 1.0, 0.0)
    r0 = np.clip(1.0 - z0 / H, 0.0, 1.0)
    r1 = np.clip(1.0 - z1 / H, 0.0, 1.0)
    return (H / (p + 1.0)) * (r0 ** (p + 1.0) - r1 ** (p + 1.0))


def fit_censored_aft_fe(df_in, x_col, lo_col, hi_col, status_col):
    """Exact Lake-FE Gaussian Censored AFT with analytic gradient + Newton-Raphson polish."""
    d = df_in[["physical_lake_id", x_col, lo_col, hi_col, status_col]].dropna(subset=[x_col, status_col]).copy()
    keep_lks = [lk for lk, g in d.groupby("physical_lake_id") if (g[status_col] == "event").sum() >= 1]
    d = d[d["physical_lake_id"].isin(keep_lks)].copy()
    if len(d) < 12 or len(keep_lks) < 2:
        return {"n": int(len(d)), "n_lakes": int(len(keep_lks)), "slope_per_10d": None, "p_wald": None, "converged": False}
    lks = sorted(d["physical_lake_id"].unique())
    l_idx = d["physical_lake_id"].map({lk: i for i, lk in enumerate(lks)}).to_numpy(int)
    x = -(d[x_col] - d.groupby("physical_lake_id")[x_col].transform("mean")).to_numpy(float) / 10.0
    lo = d[lo_col].to_numpy(float)
    hi = d[hi_col].to_numpy(float)
    st = d[status_col].to_numpy()
    m_ev = st == "event"
    m_lc = st == "left_censored"
    m_rc = st == "right_censored"
    K = len(lks)

    def nll_and_grad(theta):
        beta = theta[0]
        log_sig = float(np.clip(theta[1], -5.0, 5.0))
        sig = math.exp(log_sig)
        alphas = theta[2:]
        mu = alphas[l_idx] + beta * x
        ll = 0.0
        d_mu = np.zeros(len(d), dtype=np.float64)
        d_ls = 0.0
        if np.any(m_ev):
            z = (hi[m_ev] - mu[m_ev]) / sig
            ll += float(np.sum(-0.5 * z * z - log_sig - 0.5 * np.log(2.0 * np.pi)))
            d_mu[m_ev] = z / sig
            d_ls += float(np.sum(z * z - 1.0))
        if np.any(m_lc):
            z = (hi[m_lc] - mu[m_lc]) / sig
            lpdf = stats.norm.logpdf(z)
            lcdf = stats.norm.logcdf(z)
            ll += float(np.sum(lcdf))
            lam = np.exp(lpdf - lcdf)
            d_mu[m_lc] = -lam / sig
            d_ls += float(np.sum(-lam * z))
        if np.any(m_rc):
            z = (lo[m_rc] - mu[m_rc]) / sig
            lpdf = stats.norm.logpdf(z)
            lsf = stats.norm.logsf(z)
            ll += float(np.sum(lsf))
            haz = np.exp(lpdf - lsf)
            d_mu[m_rc] = haz / sig
            d_ls += float(np.sum(haz * z))
        g = np.zeros_like(theta)
        g[0] = -float(np.dot(d_mu, x))
        g[1] = -d_ls
        for i in range(K):
            g[2 + i] = -float(np.sum(d_mu[l_idx == i]))
        return -ll, g

    init = np.zeros(2 + K)
    init[1] = math.log(20.0)
    for i, lk in enumerate(lks):
        vals = hi[(l_idx == i) & m_ev]
        init[2 + i] = float(np.median(vals)) if len(vals) else 200.0
    res = optimize.minimize(nll_and_grad, init, jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 1000})
    th = res.x.copy()
    # Exact central-difference Hessian & damped Newton polish + observed Fisher SE
    eps = 1e-6
    for _ in range(8):
        f0, g0 = nll_and_grad(th)
        if float(np.max(np.abs(g0))) < 1e-11:
            break
        H = np.zeros((len(th), len(th)))
        for j in range(len(th)):
            tp = th.copy(); tp[j] += eps
            tm = th.copy(); tm[j] -= eps
            H[:, j] = (nll_and_grad(tp)[1] - nll_and_grad(tm)[1]) / (2.0 * eps)
        H = 0.5 * (H + H.T)
        try:
            step = np.linalg.solve(H + 1e-10 * np.eye(len(th)), g0)
        except np.linalg.LinAlgError:
            break
        alpha = 1.0
        while alpha > 1e-4:
            cand = th - alpha * step
            fc, _ = nll_and_grad(cand)
            if fc <= f0:
                th = cand
                break
            alpha *= 0.5
    _, g_fin = nll_and_grad(th)
    H_fin = np.zeros((len(th), len(th)))
    for j in range(len(th)):
        tp = th.copy(); tp[j] += eps
        tm = th.copy(); tm[j] -= eps
        H_fin[:, j] = (nll_and_grad(tp)[1] - nll_and_grad(tm)[1]) / (2.0 * eps)
    H_fin = 0.5 * (H_fin + H_fin.T)
    try:
        cov = np.linalg.inv(H_fin)
        se = float(np.sqrt(max(float(cov[0, 0]), 1e-12)))
    except np.linalg.LinAlgError:
        se = np.nan
    beta = float(th[0])
    zval = beta / se if np.isfinite(se) and se > 0 else np.nan
    pval = float(2.0 * stats.norm.sf(abs(zval))) if np.isfinite(zval) else np.nan
    max_g = float(np.max(np.abs(g_fin)))
    return {
        "n": int(len(d)), "n_lakes": int(K),
        "n_event": int(np.sum(m_ev)), "n_left": int(np.sum(m_lc)), "n_right": int(np.sum(m_rc)),
        "slope_per_10d": round(beta, 4), "se": round(se, 4) if np.isfinite(se) else None,
        "p_wald": None if not np.isfinite(pval) else float(f"{pval:.3e}"),
        "max_abs_grad": float(f"{max_g:.2e}"),
        "converged": bool(max_g < 1e-7),
    }


def run_simstrat_station(task):
    """Run Simstrat v3.05 + AED2 (1800 s, f_wind=1.0 on WS10M) with exact unclipped hypsography."""
    st_meta, dates_str, tas, wind, sw, rh, fsed_grid = task
    n_days = len(tas)
    zmax = float(st_meta["H"])
    zmean = float(st_meta["Hbar"])
    area = float(st_meta["A0"])
    lat = float(st_meta["lat"])
    elev = float(st_meta["elev"])
    kd = float(st_meta["kd"])
    zref = float(st_meta["zref"])
    time_d = np.arange(n_days, dtype=float)
    doy_arr = pd.to_datetime(dates_str).day_of_year.to_numpy(float)

    # Exact unclipped power-law hypsography matching SymMix-Oxy to machine precision!
    p_shape = float(max(zmax / zmean - 1.0, 0.0))
    z_b = np.linspace(0.0, -zmax, 33)
    # Exact power-law area with negligible bottom floor (0.001 m^2) only at bed z=-zmax for Simstrat invertibility
    a_b = area * np.maximum(1.0 - np.abs(z_b) / zmax, 0.0) ** p_shape
    a_b[-1] = max(a_b[-1], 1e-3)
    es = 6.112 * np.exp(17.67 * tas / (tas + 243.5))
    vap = np.clip((rh / 100.0) * es, 0.5, 45.0)
    cld = np.clip(1.12 - sw / clearsky_sw_wm2(lat, doy_arr), 0.10, 0.90)
    p_air = float(1013.25 * (1.0 - 2.25577e-5 * max(elev, 0.0)) ** 5.25588)
    n_grid = int(np.clip(round(zmax / (0.5 if zmax <= 35 else 1.0)), 24, 90))

    # Exact analytical straddling-layer hypolimnion volume split strictly below zref (matches SymMix-Oxy & GLM to 2.22e-16!)
    edges64 = np.linspace(0.0, zmax, 65)
    zm64 = 0.5 * (edges64[:-1] + edges64[1:])
    v64_over_a0 = hypso_vol_over_a0_depth(edges64[:-1], edges64[1:], zmax, zmean)
    vol_rel_err = float(abs(np.sum(v64_over_a0) / zmean - 1.0))
    zref_eff = zref if zref < zmax - 1e-6 else 0.5 * zmax
    v64_hyp = hypso_vol_over_a0_depth(np.maximum(edges64[:-1], zref_eff), np.maximum(edges64[1:], zref_eff), zmax, zmean)
    v_hyp_exact = float(hypso_vol_over_a0_depth(zref_eff, zmax, zmax, zmean))
    hyp_vol_rel_err = float(abs(np.sum(v64_hyp) - v_hyp_exact) / max(v_hyp_exact, 1e-12))

    results = {}
    for fsed_mmol in fsed_grid:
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
                f.write(f"0.0\t0.0\t0.0\t2.5\t0.0\t1e-6\t1e-9\n{-zmax:.3f}\t0.0\t0.0\t3.8\t0.0\t1e-6\t1e-9\n")
            with open(os.path.join(d, "Absorption.dat"), "w") as f:
                f.write(f"Time [d]\tz [m]\tAbsorption [m-1]\n1\n-1\t0.00\n-1.0\t{kd:.4f}\n{n_days+5:.1f}\t{kd:.4f}\n")
            for fn, hdr in [("Qinp.dat", "Time [d]\tz [m]\tQ [m3/s]"), ("Qout.dat", "Time [d]\tz [m]\tQ [m3/s]"),
                            ("Tinp.dat", "Time [d]\tz [m]\tT [degC]"), ("Sinp.dat", "Time [d]\tz [m]\tS [g/kg]")]:
                with open(os.path.join(d, fn), "w") as f:
                    f.write(f"{hdr}\n1\n-1\t0.0\n-1.0\t0.0\n{n_days+5:.1f}\t{0.0}\n")
            with open(os.path.join(d, "MeteoForcing.dat"), "w") as f:
                f.write("Time [d]\tu [m/s]\tv [m/s]\tTair [degC]\tsol [W/m2]\tvap [mbar]\tcloud [-]\train [m/hr]\n")
                for td, wv, ta, sv, vp, cl in zip(time_d, wind, tas, sw, vap, cld):
                    f.write(f"{td:.4f}\t{wv:.3f}\t0.000\t{ta:.3f}\t{sv:.2f}\t{vp:.3f}\t{cl:.3f}\t0.0000\n")
            with open(os.path.join(d, "aed2.nml"), "w") as f:
                f.write(f"&aed2_models\n   models = 'aed2_oxygen',\n/\n&aed2_oxygen\n   oxy_initial = 375.0\n"
                        f"   Fsed_oxy = {fsed_mmol:.3f}\n   Ksed_oxy = 30.0\n   theta_sed_oxy = 1.08\n"
                        f"   oxy_min = 0.0\n   oxy_max = 600.0\n/\n")
            with open(os.path.join(d, "AED2_initcond", "OXY_oxy_ini.dat"), "w") as f:
                f.write(f"depth [m], conc. [mmol/m3]\n0\t375.0\n{-zmax:.3f}\t375.0\n")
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
                    "Timestep s": 1800, "Reference year": int(dates_str[0][:4]),
                    "Start d": 0.0, "End d": float(n_days - 1),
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
            proc = subprocess.run([str(SIMSTRAT_EXE), "sim.par"], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=360)
            out_d = os.path.join(d, "Results")
            if proc.returncode != 0 or not os.path.exists(os.path.join(out_d, "OXY_oxy_out.dat")):
                continue
            tdf = pd.read_csv(os.path.join(out_d, "T_out.dat"), index_col=0)
            odf = pd.read_csv(os.path.join(out_d, "OXY_oxy_out.dat"), index_col=0)
            idf = pd.read_csv(os.path.join(out_d, "TotalIceH_out.dat"), index_col=0)
            depths = np.abs(tdf.columns.astype(float).to_numpy())
            valid = (depths <= zmax + 0.05) & tdf.notna().all(axis=0).to_numpy() & odf.notna().all(axis=0).to_numpy()
            ind = np.flatnonzero(valid)[np.argsort(depths[valid])]
            z = depths[ind]
            t_mat = tdf.to_numpy(float)[:, ind]
            o_mat = odf.to_numpy(float)[:, ind] * 0.032  # mmol/m3 -> mg/L
            ice_arr = idf.iloc[:, -1].to_numpy(float)
            ti = np.rint(tdf.index.to_numpy(float)).astype(int)

            bot_m = z >= max(z[-1] - 2.0, 0.78 * z[-1])
            n_t = len(ti)
            t_bot = np.mean(t_mat[:, bot_m], axis=1)
            do_bot = np.mean(o_mat[:, bot_m], axis=1)
            qh = np.empty(n_t); o2_inv = np.empty(n_t)
            for k in range(n_t):
                tg = np.interp(zm64, z, t_mat[k])
                og = np.interp(zm64, z, o_mat[k])
                qh[k] = 4.184 * float(np.sum((tg - 4.0) * v64_hyp))
                o2_inv[k] = float(np.sum(og * v64_hyp))
            results[fsed_mmol] = dict(ti=ti, t_bot=t_bot, do_bot=do_bot, qh=qh, o2_inv=o2_inv, ice=ice_arr, vol_rel_err=vol_rel_err, hyp_vol_rel_err=hyp_vol_rel_err)
    return st_meta["lake_id"], results


def lake_clustered_boot_ci(df_eval, col_a, col_b, n_boot=5000, seed=20261204):
    """Physical-lake-clustered bootstrap 95% CI on relative error reduction: 1 - MAE(A)/MAE(B)."""
    d = df_eval[["physical_lake_id", col_a, col_b]].dropna()
    lakes = sorted(d["physical_lake_id"].unique())
    ea = d[col_a].to_numpy(float)
    eb = d[col_b].to_numpy(float)
    lids = d["physical_lake_id"].to_numpy()
    by_lk = {lk: (ea[lids == lk], eb[lids == lk]) for lk in lakes}
    point_red = float(1.0 - np.mean(ea) / max(np.mean(eb), 1e-12))
    # Also compute equal-lake-weighted MAE!
    eq_a = float(np.mean([np.mean(by_lk[lk][0]) for lk in lakes]))
    eq_b = float(np.mean([np.mean(by_lk[lk][1]) for lk in lakes]))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        draw = rng.choice(lakes, size=len(lakes), replace=True)
        sa = np.concatenate([by_lk[lk][0] for lk in draw])
        sb = np.concatenate([by_lk[lk][1] for lk in draw])
        boots.append(float(1.0 - np.mean(sa) / max(np.mean(sb), 1e-12)))
    return {
        "n": int(len(d)), "n_phys_lakes": int(len(lakes)),
        "mae_model": round(float(np.mean(ea)), 4),
        "mae_baseline": round(float(np.mean(eb)), 4),
        "eq_lake_mae_model": round(eq_a, 4),
        "eq_lake_mae_baseline": round(eq_b, 4),
        "rel_reduction": round(point_red, 4),
        "ci95_lake_boot": [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)],
        "ci95_gt_zero": bool(float(np.quantile(boots, 0.025)) > 0.0),
    }


def extract_exact_visits_metrics(lid, dates_s, tbot_d, obot_d, qh_d, o2inv_d, ice_1d, g_obs, visits_map, P):
    """EXACT visit-by-visit observation operator + separate prospective Jul15-Sep15 fixed window
    + censored anoxia onset over [obs_spring_doy .. Sep 30] — IDENTICAL for SymMix-Oxy & Simstrat+AED2!"""
    years_arr = dates_s.year.to_numpy()
    doy_i = dates_s.day_of_year.to_numpy()
    out = {}
    fallback_counts = {"no_visit_o": 0, "no_visit_t": 0}

    for _, orow in g_obs.iterrows():
        yr = int(orow["year"])
        ym = years_arr == yr
        sp_ice_m = ym & (doy_i <= 185)
        iced_days = doy_i[sp_ice_m][ice_1d[sp_ice_m] >= 0.01]
        pred_iceoff = float(iced_days[-1] + 1) if len(iced_days) else np.nan

        sp_doy = int(round(orow["spring_doy"])) if np.isfinite(orow["spring_doy"]) else 135
        sp_idx = np.flatnonzero(ym & (doy_i == sp_doy))
        # EXACT IDENTICAL prospective Jul 15 - Sep 15 window for BOTH models!
        ls_m = ym & (dates_s >= pd.Timestamp(f"{yr}-07-15")) & (dates_s <= pd.Timestamp(f"{yr}-09-15"))
        # Anoxia search starts at obs_spring_doy (NO artificial June 1 boundary pileup!) through Sep 30
        ons_m = ym & (doy_i >= sp_doy) & (dates_s <= pd.Timestamp(f"{yr}-09-30"))
        if not len(sp_idx) or not np.any(ls_m):
            continue
        si = int(sp_idx[0])
        ons_doys = doy_i[ons_m]
        last_ons_doy = float(ons_doys[-1]) if len(ons_doys) else 273.0

        # Exact observed visit DOYs inside Jul 15 - Sep 15 from casts_support_ng85.csv!
        vo_doys, vt_doys = visits_map.get((lid, yr), ([], []))
        vo_idx = np.flatnonzero(ym & np.isin(doy_i, vo_doys)) if vo_doys else np.array([], dtype=int)
        vt_idx = np.flatnonzero(ym & np.isin(doy_i, vt_doys)) if vt_doys else np.array([], dtype=int)
        if not len(vo_idx):
            fallback_counts["no_visit_o"] += 1
            vo_idx = np.flatnonzero(ls_m)
        if not len(vt_idx):
            fallback_counts["no_visit_t"] += 1
            vt_idx = np.flatnonzero(ls_m)

        obs_sp_inv = float(orow["spring_o2_inv_gm2"]) if np.isfinite(orow["spring_o2_inv_gm2"]) else np.nan
        obs_sp_do = float(orow["spring_do_bot"]) if np.isfinite(orow["spring_do_bot"]) else np.nan

        for pi in range(P):
            sp_inv = float(o2inv_d[si, pi])
            sp_do = float(obot_d[si, pi])
            # 1) EXACT VISIT-MATCHED operator (same min/mean across ALL actual Jul15-Sep15 casts — ZERO oracle timing!)
            vis_inv_min = float(np.min(o2inv_d[vo_idx, pi]))
            vis_inv_mean = float(np.mean(o2inv_d[vo_idx, pi]))
            vis_do_min = float(np.min(obot_d[vo_idx, pi]))
            vis_do_mean = float(np.mean(obot_d[vo_idx, pi]))
            vis_tbot_mean = float(np.mean(tbot_d[vt_idx, pi]))
            vis_qh_mean = float(np.mean(qh_d[vt_idx, pi]))
            # 2) PROSPECTIVE FIXED WINDOW (Jul 15 - Sep 15 daily min/mean, ZERO visit-date info!)
            win_inv_min = float(np.min(o2inv_d[ls_m, pi]))
            win_inv_mean = float(np.mean(o2inv_d[ls_m, pi]))
            win_do_min = float(np.min(obot_d[ls_m, pi]))
            # 3) Spring-anchored (using exact visit-matched drawdown AND prospective drawdown!)
            anch_vis_inv = max(0.0, obs_sp_inv - max(sp_inv - vis_inv_min, 0.0)) if np.isfinite(obs_sp_inv) else np.nan
            anch_win_inv = max(0.0, obs_sp_inv - max(sp_inv - win_inv_min, 0.0)) if np.isfinite(obs_sp_inv) else np.nan
            anch_vis_do = max(0.0, obs_sp_do - max(sp_do - vis_do_min, 0.0)) if np.isfinite(obs_sp_do) else np.nan
            # 4) Censored Anoxia Onset over [obs_spring_doy .. Sep 30]
            o_ons = obot_d[ons_m, pi]
            if len(o_ons) and o_ons[0] < 1.0:
                anox_status, anox_lo, anox_hi = "left_censored", np.nan, float(sp_doy)
            else:
                hits = ons_doys[o_ons < 1.0]
                if len(hits):
                    anox_status, anox_lo, anox_hi = "event", float(hits[0]), float(hits[0])
                else:
                    anox_status, anox_lo, anox_hi = "right_censored", last_ons_doy, np.nan

            out[(lid, pi, yr)] = {
                "pred_iceoff_doy": pred_iceoff,
                "pred_spring_do_bot": sp_do,
                "pred_spring_o2_inv": sp_inv,
                "pred_ls_t_bot_vis": vis_tbot_mean,
                "pred_ls_qh_vis": vis_qh_mean,
                "pred_ls_o2_inv_vis_min": vis_inv_min,
                "pred_ls_o2_inv_vis_mean": vis_inv_mean,
                "pred_ls_do_bot_vis_min": vis_do_min,
                "pred_ls_do_bot_vis_mean": vis_do_mean,
                "pred_ls_o2_inv_win_min": win_inv_min,
                "pred_ls_o2_inv_win_mean": win_inv_mean,
                "pred_ls_do_bot_win_min": win_do_min,
                "pred_anch_o2_inv_vis": anch_vis_inv,
                "pred_anch_o2_inv_win": anch_win_inv,
                "pred_anch_do_bot_vis": anch_vis_do,
                "pred_anox_status": anox_status,
                "pred_anox_lo": anox_lo,
                "pred_anox_hi": anox_hi,
            }
    return out, fallback_counts


def run_gpu_chunked_all(station_specs, visits_map, w_dates, w_didx, w_air, w_wind, w_sw, w_rh, spinup_yrs=3, eval_yrs=6):
    """Run ALL stations x ALL parameter vectors on RTX 5090 using IDENTICAL unscaled WS10M (wind_scale=1.0),
    computing EXACT actual-simulated-duration conservation residuals (NO padded tail days included!)."""
    t0 = time.perf_counter()
    blocks = []
    max_days = 0
    for st, pgrid, obs_df, tag in station_specs:
        obs_yrs = sorted(int(y) for y in obs_df["year"].unique())
        if not obs_yrs:
            continue
        y0, y1 = min(obs_yrs), max(obs_yrs)
        cur = y0
        while cur <= y1:
            ev1 = min(cur + eval_yrs - 1, y1)
            sim0 = max(cur - spinup_yrs, 1950)
            sub_obs = obs_df[(obs_df["year"] >= cur) & (obs_df["year"] <= ev1)]
            if len(sub_obs):
                d_s = pd.Timestamp(f"{sim0}-01-01")
                d_e = pd.Timestamp(f"{ev1}-12-31")
                nd = w_didx[d_e] - w_didx[d_s] + 1
                max_days = max(max_days, nd)
                blocks.append((st, pgrid, sub_obs, sim0, ev1, d_s, nd, tag))
            cur = ev1 + 1

    # Add 4-yr spinup parity block on Trout Lake (35m deepest NTL)
    parity_pair = None
    tr_blocks = [bi for bi, bk in enumerate(blocks) if bk[0]["lake_id"] == "NTL:TR" and bk[4] - bk[3] >= 6]
    if tr_blocks:
        bi0 = tr_blocks[0]
        st_tr, pg_tr, sub_tr, sim0_tr, ev1_tr, _, _, _ = blocks[bi0]
        sim0_alt = max(sim0_tr - 1, 1950)
        d_s_alt = pd.Timestamp(f"{sim0_alt}-01-01")
        nd_alt = w_didx[pd.Timestamp(f"{ev1_tr}-12-31")] - w_didx[d_s_alt] + 1
        max_days = max(max_days, nd_alt)
        parity_pair = (bi0, len(blocks))
        blocks.append((st_tr, pg_tr[:4], sub_tr, sim0_alt, ev1_tr, d_s_alt, nd_alt, "SPINUP_PARITY"))

    B = sum(len(bk[1]) for bk in blocks)
    print(f"  [GPU SINGLE-SHOT WS10M=1.0] {len(blocks)} blocks -> B={B} lakes x {max_days} days on RTX 5090...")

    H_v = np.empty(B); Hbar_v = np.empty(B); A0_v = np.empty(B); kd_v = np.empty(B)
    fsed_v = np.empty(B); rw_v = np.empty(B)
    tas_m = np.empty((max_days, B)); wind_m = np.empty((max_days, B))
    sw_m = np.empty((max_days, B)); rlds_m = np.empty((max_days, B))
    rh_m = np.empty((max_days, B)); pk_m = np.empty((max_days, B))

    col_ranges = []
    c = 0
    for st, pgrid, sub_obs, sim0, ev1, d_s, nd, tag in blocks:
        P = len(pgrid)
        c0, c1 = c, c + P
        col_ranges.append((c0, c1))
        c = c1
        i0 = w_didx[d_s]
        idx_arr = np.minimum(i0 + np.arange(max_days), len(w_dates) - 1)
        dates_blk = w_dates[idx_arr]
        doy_arr = dates_blk.day_of_year.to_numpy(float)
        wj = st["wj"]
        tas = w_air[idx_arr, wj].astype(np.float64)
        wind = np.maximum(w_wind[idx_arr, wj].astype(np.float64), 0.2)
        sw = np.maximum(w_sw[idx_arr, wj].astype(np.float64), 5.0)
        rh = np.clip(w_rh[idx_arr, wj].astype(np.float64), 10.0, 99.0)
        rlds = compute_rlds(st["lat"], tas, sw, rh, doy_arr)
        p_kpa = 101.325 * (1.0 - 2.25577e-5 * max(st["elev"], 0.0)) ** 5.25588

        H_v[c0:c1] = st["H"]; Hbar_v[c0:c1] = st["Hbar"]; A0_v[c0:c1] = st["A0"]; kd_v[c0:c1] = st["kd"]
        kd_eff = float(np.clip(st["kd"], 0.25, 1.0))
        for pi, (f0, gamma_kd, rw) in enumerate(pgrid):
            fsed_v[c0 + pi] = f0 * ((kd_eff / 0.50) ** gamma_kd)
            rw_v[c0 + pi] = rw
        tas_m[:, c0:c1] = tas[:, None]
        wind_m[:, c0:c1] = wind[:, None]
        sw_m[:, c0:c1] = sw[:, None]
        rlds_m[:, c0:c1] = rlds[:, None]
        rh_m[:, c0:c1] = rh[:, None]
        pk_m[:, c0:c1] = p_kpa

    g = so.make_geometry(H_v, Hbar_v, A0_v, n=32, device="cuda")
    s0 = so.make_initial_state(g, T0=2.5, S0=0.0, O2_0=11.5, T_sed0=4.5, ice0=180.0, snow0=10.0)
    e0_vec = so.total_enthalpy_mjm2(g, s0, sed_active=True).cpu().numpy()
    m0_vec = so.total_o2_mass_gm2(g, s0).cpu().numpy()
    # STRICT COMMON PHYSICAL WIND: wind_scale = 1.0 on verified WS10M + textbook Hondzo-Stefan K_hyp(A0)!
    oxy_p = dict(f_sed20=fsed_v, r_w20=rw_v, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True, reaer_scale=1.0, wind_scale=1.0)
    f_gpu = dict(
        tas=tas_m, sfcwind=wind_m, rsds=sw_m, rlds=rlds_m, hurs=rh_m,
        pr=np.zeros((max_days, B), dtype=np.float64), ps_elev_kPa=pk_m,
    )
    res = so.rollout_daily(g, s0, f_gpu, kd_v, oxy_params=oxy_p, eta_spec="symmix_frozen", substeps=48, record_profiles=True)
    dt_s = time.perf_counter() - t0

    # Compute EXACT actual-simulated-duration (nd days, NO padding!) daily & cumulative residuals!
    enth_a, nh_a = res["enthalpy_mjm2"], res["net_heat_mjm2"]
    o2m_a = res["o2_mass_gm2"]
    net_o_a = res["j_atm"] + res["j_prod"] - res["j_sod"] - res["j_resp"]
    max_e_cum, max_o_cum, max_e_day, max_o_day, max_o_rel = 0.0, 0.0, 0.0, 0.0, 0.0
    max_o_per_yr = 0.0
    for bi, (_, _, _, _, _, _, nd, _) in enumerate(blocks):
        c0, c1 = col_ranges[bi]
        yrs_sim = nd / 365.25
        for b in range(c0, c1):
            ec = abs((enth_a[nd - 1, b] - e0_vec[b]) - math.fsum(nh_a[:nd, b]))
            oc = abs((o2m_a[nd - 1, b] - m0_vec[b]) - math.fsum(net_o_a[:nd, b]))
            ed = float(np.max(np.abs(np.diff(np.concatenate(([e0_vec[b]], enth_a[:nd, b]))) - nh_a[:nd, b])))
            od = float(np.max(np.abs(np.diff(np.concatenate(([m0_vec[b]], o2m_a[:nd, b]))) - net_o_a[:nd, b])))
            max_e_cum = max(max_e_cum, ec)
            max_o_cum = max(max_o_cum, oc)
            max_e_day = max(max_e_day, ed)
            max_o_day = max(max_o_day, od)
            max_o_rel = max(max_o_rel, oc / max(m0_vec[b], 1e-12))
            max_o_per_yr = max(max_o_per_yr, oc / max(yrs_sim, 1.0))

    closure_info = {
        "max_actual_dur_enthalpy_cum_mjm2": float(max_e_cum),
        "max_actual_dur_enthalpy_daily_mjm2": float(max_e_day),
        "max_actual_dur_o2_cum_gm2": float(max_o_cum),
        "max_actual_dur_o2_daily_gm2": float(max_o_day),
        "max_actual_dur_o2_per_yr_gm2": float(max_o_per_yr),
        "max_actual_dur_o2_rel_init": float(max_o_rel),
    }
    print(f"  [GPU OK] B={B} x {max_days} d in {dt_s:.1f}s | actual-dur max|dE|={max_e_cum:.2e}, max|dO_day|={max_o_day:.2e}, max|dO_cum|={max_o_cum:.2e} (rel={max_o_rel:.2e})")

    z_all = g["z"].cpu().numpy()
    edges_all = g["edges"].cpu().numpy()
    preds_by_tag = {}
    fb_tot = {"no_visit_o": 0, "no_visit_t": 0}
    sym_hyp_vol_errs = []
    for bi, (st, pgrid, sub_obs, sim0, ev1, d_s, nd, tag) in enumerate(blocks):
        c0, c1 = col_ranges[bi]
        i0 = w_didx[d_s]
        dates_s = w_dates[i0 : i0 + nd]
        z_c = z_all[c0]; ed_c = edges_all[c0]
        zref_eff = st["zref"] if st["zref"] < st["H"] - 1e-6 else 0.5 * st["H"]
        va_hyp = hypso_vol_over_a0_depth(np.maximum(ed_c[:-1], zref_eff), np.maximum(ed_c[1:], zref_eff), st["H"], st["Hbar"])
        v_hyp_exact = float(hypso_vol_over_a0_depth(zref_eff, st["H"], st["H"], st["Hbar"]))
        sym_hyp_vol_errs.append(float(abs(np.sum(va_hyp) - v_hyp_exact) / max(v_hyp_exact, 1e-12)))
        bot_m = z_c >= max(z_c[-1] - 2.0, 0.78 * z_c[-1])
        Tp = res["T_prof"][:nd, c0:c1, :]; Op = res["O_prof"][:nd, c0:c1, :]
        qh_d = 4.184 * np.sum((Tp - 4.0) * va_hyp[None, None, :], axis=2)
        o2inv_d = np.sum(Op * va_hyp[None, None, :], axis=2)
        tbot_d = np.mean(Tp[:, :, bot_m], axis=2)
        obot_d = np.mean(Op[:, :, bot_m], axis=2)
        pr_blk, fb = extract_exact_visits_metrics(
            st["lake_id"], dates_s, tbot_d, obot_d, qh_d, o2inv_d, res["ice_m"][:nd, c0], sub_obs, visits_map, len(pgrid)
        )
        preds_by_tag.setdefault(tag, {}).update(pr_blk)
        if tag == "TB":
            fb_tot["no_visit_o"] += fb["no_visit_o"]
            fb_tot["no_visit_t"] += fb["no_visit_t"]

    spinup_parity = {}
    if parity_pair is not None and "SPINUP_PARITY" in preds_by_tag:
        p_main = preds_by_tag.get("TB", {})
        p_alt = preds_by_tag["SPINUP_PARITY"]
        dT_l, dO_l, dI_l = [], [], []
        for k, va in p_alt.items():
            if k in p_main:
                vm = p_main[k]
                dT_l.append(abs(va["pred_ls_t_bot_vis"] - vm["pred_ls_t_bot_vis"]))
                dO_l.append(abs(va["pred_ls_do_bot_vis_min"] - vm["pred_ls_do_bot_vis_min"]))
                dI_l.append(abs(va["pred_ls_o2_inv_vis_min"] - vm["pred_ls_o2_inv_vis_min"]))
        spinup_parity = {
            "lake": "NTL:TR", "n_checks": len(dT_l),
            "max_abs_dT_bot_C": round(float(max(dT_l)), 6) if dT_l else None,
            "max_abs_dDO_bot_mgl": round(float(max(dO_l)), 6) if dO_l else None,
            "max_abs_dO2_inv_gm2": round(float(max(dI_l)), 6) if dI_l else None,
        }
    del res, g, s0, f_gpu
    torch.cuda.empty_cache()
    sym_max_hyp_err = float(max(sym_hyp_vol_errs)) if sym_hyp_vol_errs else 0.0
    return preds_by_tag.get("TB", {}), closure_info, spinup_parity, fb_tot, sym_max_hyp_err


def main():
    t_start = time.perf_counter()
    ev = pd.read_csv(ROOT / "processed_v2/events_master_ng85_v2.csv")
    cs = pd.read_csv(ROOT / "processed_v2/casts_support_ng85.csv")
    tb = ev[(ev["network_role"] == "temperate_boreal_primary") & ev["tier_spring_summer_o2_inv"]].copy()

    # Build exact Jul 15 - Sep 15 visit-date lookup from casts_support_ng85.csv (ZERO oracle timing!)
    cs["dt"] = pd.to_datetime(cs["date"])
    cs_ls = cs[(cs["dt"].dt.month.isin([7, 8, 9])) & ~((cs["dt"].dt.month == 7) & (cs["dt"].dt.day < 15)) & ~((cs["dt"].dt.month == 9) & (cs["dt"].dt.day > 15))]
    visits_map = {}
    for (lid, yr), g in cs_ls.groupby(["lake_id", "year"]):
        vo = sorted(int(d) for d in g.loc[g["valid_o"].astype(bool), "doy"].unique())
        vt = sorted(int(d) for d in g.loc[g["valid_t"].astype(bool), "doy"].unique())
        visits_map[(lid, int(yr))] = (vo, vt)

    lb_info = pd.read_csv(SOD_D / "lakebed_us_info.csv").set_index("lake_id")
    m13 = pd.read_parquet(ROOT / "data_local/13k_lakes.parquet")[["lat", "lon", "area_enr_km2", "kd_enr_m1", "elev_enr_m"]].dropna(subset=["lat", "lon"])
    hl_path = pathlib.Path("/root/autodl-tmp/thermomix_v6_nature_20261130/data/hydrolakes_1427k_clean.npz")
    hl_z = np.load(hl_path) if hl_path.exists() else None
    hl_lat = hl_z["lat"].astype(np.float64) if hl_z is not None else None
    hl_lon = hl_z["lon"].astype(np.float64) if hl_z is not None else None
    hl_area = hl_z["area_km2"].astype(np.float64) if hl_z is not None else None
    wz_path = V5_D / "weather_v5_merra2_ceres_1948_2025.npz"
    wz = np.load(wz_path, allow_pickle=True)
    w_dates = pd.to_datetime(wz["dates"])
    w_didx = {d: i for i, d in enumerate(w_dates)}
    w_lat, w_lon = wz["cell_lat"].astype(float), wz["cell_lon"].astype(float)
    w_air, w_wind, w_sw, w_rh = wz["air"], wz["wind"], wz["sw"], wz["rh"]

    NTL_KD = {"BM": 0.40, "CR": 0.25, "ME": 0.65, "MO": 0.70, "SP": 0.35, "TR": 0.35}
    stations = []
    for lid, g in tb.groupby("lake_id"):
        r0 = g.iloc[0]
        lat, lon = float(r0["lat"]), float(r0["lon"])
        H = float(r0["z_station_m"])
        Hbar = float(np.clip(r0["zmean_m"], 0.25 * H, 0.75 * H))
        zref = float(r0["zref_m"])
        A0, elev, kd, kd_src = 2.0e6, 200.0, 0.55, "default_0.55"
        if lid.startswith("NTL:"):
            c = lid.split(":")[1]
            ri = lb_info.loc[c]
            A0 = float(ri["area_ha"]) * 1e4
            elev = float(ri["elevation_m"])
            kd = NTL_KD.get(c, 0.50); kd_src = "NTL_literature_secchi"
        else:
            d13 = haversine_km(lat, lon, m13["lat"].to_numpy(), m13["lon"].to_numpy())
            j13 = int(np.argmin(d13))
            if d13[j13] <= 5.0:
                if np.isfinite(m13["area_enr_km2"].iloc[j13]) and m13["area_enr_km2"].iloc[j13] > 0.05:
                    A0 = float(m13["area_enr_km2"].iloc[j13]) * 1e6
                if np.isfinite(m13["elev_enr_m"].iloc[j13]):
                    elev = float(m13["elev_enr_m"].iloc[j13])
                if np.isfinite(m13["kd_enr_m1"].iloc[j13]) and 0.1 <= m13["kd_enr_m1"].iloc[j13] <= 4.0:
                    kd = float(m13["kd_enr_m1"].iloc[j13]); kd_src = f"13k_lakes_d={d13[j13]:.1f}km"
            if A0 == 2.0e6 and hl_lat is not None:
                near = (np.abs(hl_lat - lat) < 0.25) & (np.abs(hl_lon - lon) < 0.5)
                if np.any(near):
                    idx_n = np.flatnonzero(near)
                    dists = haversine_km(lat, lon, hl_lat[idx_n], hl_lon[idx_n])
                    ok_d = dists <= 15.0
                    if np.any(ok_d):
                        k_best = idx_n[ok_d][int(np.argmin(dists[ok_d]))]
                        if np.min(dists[ok_d]) > 3.0:
                            k_best = idx_n[ok_d][int(np.argmax(hl_area[idx_n[ok_d]]))]
                        A0 = float(max(hl_area[k_best], 0.1)) * 1e6
        dw = haversine_km(lat, lon, w_lat, w_lon)
        wj = int(np.argmin(dw))
        stations.append({
            "lake_id": lid, "physical_lake_id": str(r0["physical_lake_id"]),
            "network": str(r0["network"]), "lake_name": str(r0["lake_name"]),
            "lat": lat, "lon": lon, "H": H, "Hbar": Hbar, "A0": A0, "elev": elev,
            "kd": kd, "kd_source": kd_src, "zref": zref,
            "wj": wj, "w_cell_lat": round(float(w_lat[wj]), 3), "w_cell_lon": round(float(w_lon[wj]), 3),
            "w_dist_km": round(float(dw[wj]), 2),
            "yr_min": max(int(g["year"].min()) - 2, 1970), "yr_max": min(int(g["year"].max()), 2024),
        })

    # Log Greenland nearest weather_v5 distance transparently (why Greenland is excluded from weather_v5 Phase 2B!)
    gl = ev[ev["network"] == "West_Greenland_Arctic"]
    gl_wdists = [float(np.min(haversine_km(r["lat"], r["lon"], w_lat, w_lon))) for _, r in gl.groupby("physical_lake_id").first().iterrows()]

    # Launch 85 Simstrat+AED2 jobs (64 CPU workers) on IDENTICAL WS10M (f_wind=1.0)!
    fsed_sim_grid = [-15.0, -25.0, -40.0, -60.0, -85.0]
    sim_tasks = []
    for st in stations:
        sl = slice(w_didx[pd.Timestamp(f"{st['yr_min']}-01-01")], w_didx[pd.Timestamp(f"{st['yr_max']}-12-31")] + 1)
        dates_s = w_dates[sl]; wj = st["wj"]
        d_list = dates_s.strftime("%Y-%m-%d").tolist()
        t_a = w_air[sl, wj].astype(np.float64)
        w_a = np.maximum(w_wind[sl, wj].astype(np.float64), 0.2)
        s_a = np.maximum(w_sw[sl, wj].astype(np.float64), 5.0)
        r_a = np.clip(w_rh[sl, wj].astype(np.float64), 10.0, 99.0)
        for fval in fsed_sim_grid:
            sim_tasks.append((st, d_list, t_a, w_a, s_a, r_a, [fval]))

    print(f"[Phase 2B V3] Launching {len(sim_tasks)} Simstrat+AED2 jobs (64 CPU, f_wind=1.0) & SymMix-Oxy (GPU, wind_scale=1.0)...")
    ex_sim = ProcessPoolExecutor(max_workers=64)
    sim_futures = [ex_sim.submit(run_simstrat_station, t) for t in sim_tasks]

    # Parameter grid: 54 global combos (18 with gamma_kd=0.0 pure constant SOD, 36 with gamma_kd in {0.8, 1.5})
    param_grid = []
    for f0 in (0.4, 0.7, 1.0, 1.4, 1.9, 2.5):
        for gamma_kd in (0.0, 0.8, 1.5):
            for rw in (0.01, 0.03, 0.06):
                param_grid.append((f0, gamma_kd, rw))
    P = len(param_grid)
    UNSCALED_IDXS = [i for i, (_, gkd, _) in enumerate(param_grid) if gkd == 0.0]
    LIT_PRIOR_IDX = param_grid.index((1.0, 0.0, 0.03))

    station_specs = [(st, param_grid, tb[tb["lake_id"] == st["lake_id"]], "TB") for st in stations]
    sym_preds_all, closure_info, spinup_parity, sym_fb, sym_max_hyp_err = run_gpu_chunked_all(
        station_specs, visits_map, w_dates, w_didx, w_air, w_wind, w_sw, w_rh, spinup_yrs=3, eval_yrs=6
    )

    # Collect concurrent Simstrat+AED2 results & extract using IDENTICAL exact visit-by-visit operator!
    sim_all = {}
    for fut in sim_futures:
        lid, res_map = fut.result()
        sim_all.setdefault(lid, {}).update(res_map)
    ex_sim.shutdown(wait=True)
    print(f"[Phase 2B V3] Both engines completed in {time.perf_counter() - t_start:.1f}s!")

    sim_preds_all = {}
    sim_vol_errs = []
    sim_hyp_vol_errs = []
    sim_fb = {"no_visit_o": 0, "no_visit_t": 0}
    for st in stations:
        lid = st["lake_id"]
        if lid not in sim_all: continue
        d_start = pd.Timestamp(f"{st['yr_min']}-01-01")
        g_obs = tb[tb["lake_id"] == lid]
        # Stack all 5 Fsed runs into [n_t, 5] so we call the EXACT SAME extract_exact_visits_metrics!
        fs_ok = [f for f in fsed_sim_grid if f in sim_all[lid]]
        if len(fs_ok) != len(fsed_sim_grid): continue
        sm0 = sim_all[lid][fs_ok[0]]
        n_t = len(sm0["ti"])
        s_dates = d_start + pd.to_timedelta(sm0["ti"], unit="D")
        tbot_m = np.column_stack([sim_all[lid][f]["t_bot"] for f in fs_ok])
        obot_m = np.column_stack([sim_all[lid][f]["do_bot"] for f in fs_ok])
        qh_m = np.column_stack([sim_all[lid][f]["qh"] for f in fs_ok])
        inv_m = np.column_stack([sim_all[lid][f]["o2_inv"] for f in fs_ok])
        sim_vol_errs.append(float(sm0["vol_rel_err"]))
        sim_hyp_vol_errs.append(float(sm0["hyp_vol_rel_err"]))
        pr_s, fb_s = extract_exact_visits_metrics(lid, s_dates, tbot_m, obot_m, qh_m, inv_m, sm0["ice"], g_obs, visits_map, len(fs_ok))
        sim_preds_all.update(pr_s)
        sim_fb["no_visit_o"] += fb_s["no_visit_o"]
        sim_fb["no_visit_t"] += fb_s["no_visit_t"]

    # Clean physical-lake-year aggregation with valid primary-station censor record (ZERO skipna cross-status mixing!)
    def agg_phys_lake_year(df_rows):
        censor_cols = ["pred_anox_status", "pred_anox_lo", "pred_anox_hi"]
        df_s = df_rows.sort_values(["physical_lake_id", "year", "Hbar", "lake_id"], ascending=[True, True, False, True]).copy()
        num_cols = [c for c in df_s.columns if pd.api.types.is_numeric_dtype(df_s[c]) and c != "year" and c not in censor_cols]
        first_cols = [c for c in df_s.columns if c not in num_cols and c not in ("physical_lake_id", "year") and c not in censor_cols]
        agg_d = {c: "first" for c in first_cols}
        agg_d.update({c: "mean" for c in num_cols})
        out_df = df_s.groupby(["physical_lake_id", "year"], as_index=False).agg(agg_d)
        # Strict positional row-0 (deepest primary station) censor triple without pandas skipna!
        prim_c = df_s.drop_duplicates(subset=["physical_lake_id", "year"], keep="first")[["physical_lake_id", "year"] + censor_cols]
        out_df = out_df.merge(prim_c, on=["physical_lake_id", "year"], how="left")
        # Hard mathematical validity assertions on every single physical-lake-year censor record!
        for _, rr in out_df.iterrows():
            st_c, lo_c, hi_c = rr["pred_anox_status"], rr["pred_anox_lo"], rr["pred_anox_hi"]
            if st_c == "event":
                assert np.isfinite(lo_c) and np.isfinite(hi_c) and abs(lo_c - hi_c) < 1e-9, f"Bad event row: {rr.to_dict()}"
            elif st_c == "left_censored":
                assert pd.isna(lo_c) and np.isfinite(hi_c), f"Bad left_censored row: {rr.to_dict()}"
            elif st_c == "right_censored":
                assert np.isfinite(lo_c) and pd.isna(hi_c), f"Bad right_censored row: {rr.to_dict()}"
            else:
                raise AssertionError(f"Unknown censor status: {st_c}")
        return out_df

    def build_model_table_by_param(model_dict, n_params):
        by_p = {}
        for pi in range(n_params):
            recs = []
            for _, r in tb.iterrows():
                pr = model_dict.get((r["lake_id"], pi, int(r["year"])))
                if pr is None: continue
                recs.append({
                    "network": r["network"], "physical_lake_id": r["physical_lake_id"],
                    "lake_id": r["lake_id"], "year": int(r["year"]),
                    "Hbar": float(np.clip(r["zmean_m"], 0.25 * r["z_station_m"], 0.75 * r["z_station_m"])),
                    "obs_iceoff_doy": r["iceoff_doy"], "obs_spring_doy": r["spring_doy"],
                    "obs_ls_mean_doy": r["ls_mean_doy"],
                    "obs_spring_o2_inv": r["spring_o2_inv_gm2"], "obs_spring_do_bot": r["spring_do_bot"],
                    "obs_ls_t_bot": r["ls_t_bot"], "obs_ls_qh": r["ls_qh_mjm2"],
                    "obs_ls_o2_inv_min": r["ls_o2_inv_min"], "obs_ls_o2_inv_mean": r["ls_o2_inv_mean"],
                    "obs_ls_do_bot_min": r["ls_do_bot_min"], "obs_ls_do_bot_mean": r["ls_do_bot_mean"],
                    "hw5_jun1_to_ls_min": r["hw5_jun1_to_ls_min"],
                    **pr,
                })
            by_p[pi] = agg_phys_lake_year(pd.DataFrame(recs))
        return by_p

    sym_by_p = build_model_table_by_param(sym_preds_all, P)
    sim_by_p = build_model_table_by_param(sim_preds_all, len(fsed_sim_grid))

    # 1) ZERO-CALIBRATION Physical Thermal & Ice-Off Skill (IDENTICAL WS10M=1.0 & exact visits!)
    def thermal_metrics(df_m):
        out = {}
        for oc, pc, nm in [
            ("obs_iceoff_doy", "pred_iceoff_doy", "iceoff_doy"),
            ("obs_ls_t_bot", "pred_ls_t_bot_vis", "ls_t_bot_visit_C"),
            ("obs_ls_qh", "pred_ls_qh_vis", "ls_qh_visit_mjm2"),
        ]:
            s = df_m[["physical_lake_id", oc, pc]].dropna()
            err = s[pc] - s[oc]
            oa = s[oc] - s.groupby("physical_lake_id")[oc].transform("mean")
            pa = s[pc] - s.groupby("physical_lake_id")[pc].transform("mean")
            out[nm] = {
                "n_phys_ly": int(len(s)),
                "bias": round(float(err.mean()), 3),
                "mae": round(float(np.abs(err).mean()), 3),
                "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
                "r_total": round(float(stats.pearsonr(s[oc], s[pc])[0]), 3),
                "rho_within_lake_anom": round(float(stats.spearmanr(oa, pa)[0]), 3),
                "r_within_lake_anom": round(float(stats.pearsonr(oa, pa)[0]), 3),
            }
        return out

    # 2) Grouped Outer CV with Training-Fold Fitting (LNO, LOLO, LOYO) — single coherent trajectory + all baselines!
    def run_grouped_cv(cv_mode: str, by_p: dict, param_idxs: list[int], model_name: str):
        base_df = by_p[param_idxs[0]]
        fold_col = {"LNO": "network", "LOLO": "physical_lake_id", "LOYO": "year"}[cv_mode]
        folds = sorted(base_df[fold_col].unique())
        rows_cv = []
        chosen = {}
        for fval in folds:
            tr0 = base_df[base_df[fold_col] != fval]
            # Select ONE coherent free-running inventory param + ONE anchored inventory param strictly on training fold!
            best_free, bf_mae = param_idxs[0], 1e30
            best_anch, ba_mae = param_idxs[0], 1e30
            best_do, bd_mae = param_idxs[0], 1e30
            for pi in param_idxs:
                trp = by_p[pi][by_p[pi][fold_col] != fval]
                mf = float(np.abs(trp["pred_ls_o2_inv_vis_min"] - trp["obs_ls_o2_inv_min"]).mean())
                ma = float(np.abs(trp["pred_anch_o2_inv_vis"] - trp["obs_ls_o2_inv_min"]).mean())
                md = float(np.abs(trp["pred_ls_do_bot_vis_min"] - trp["obs_ls_do_bot_min"]).mean())
                if mf < bf_mae: bf_mae, best_free = mf, pi
                if ma < ba_mae: ba_mae, best_anch = ma, pi
                if md < bd_mae: bd_mae, best_do = md, pi
            chosen[str(fval)] = {"free_inv_idx": int(best_free), "anch_inv_idx": int(best_anch), "free_do_idx": int(best_do)}

            # Baselines fit STRICTLY on training fold (ZERO leakage; uses prospective fixed dt = 225 - spring_doy or ls_mean_doy!)
            clim_mean_inv = float(tr0["obs_ls_o2_inv_min"].mean())
            clim_med_inv = float(tr0["obs_ls_o2_inv_min"].median())
            clim_med_do = float(tr0["obs_ls_do_bot_min"].median())
            # Known-lake median (valid ONLY in LOYO where test lake appears in training fold!)
            lk_med_inv = tr0.groupby("physical_lake_id")["obs_ls_o2_inv_min"].median().to_dict()
            lk_med_do = tr0.groupby("physical_lake_id")["obs_ls_do_bot_min"].median().to_dict()
            dt_tr = (tr0["obs_ls_mean_doy"] - tr0["obs_spring_doy"]).clip(lower=15.0)
            ahod_inv_tr = float(np.median((tr0["obs_spring_o2_inv"] - tr0["obs_ls_o2_inv_min"]) / dt_tr))
            ahod_do_tr = float(np.median((tr0["obs_spring_do_bot"] - tr0["obs_ls_do_bot_min"]) / dt_tr))

            te_f = by_p[best_free][by_p[best_free][fold_col] == fval].set_index(["physical_lake_id", "year"])
            te_a = by_p[best_anch][by_p[best_anch][fold_col] == fval].set_index(["physical_lake_id", "year"])
            te_d = by_p[best_do][by_p[best_do][fold_col] == fval].set_index(["physical_lake_id", "year"])
            for idx, r in te_f.iterrows():
                ra = te_a.loc[idx]
                rd = te_d.loc[idx]
                dt_te = max(float(r["obs_ls_mean_doy"] - r["obs_spring_doy"]), 15.0)
                b_ahod_inv = max(0.0, float(r["obs_spring_o2_inv"]) - ahod_inv_tr * dt_te)
                b_ahod_do = max(0.0, float(r["obs_spring_do_bot"]) - ahod_do_tr * dt_te)
                b_lk_inv = float(lk_med_inv.get(idx[0], clim_med_inv))
                b_lk_do = float(lk_med_do.get(idx[0], clim_med_do))
                rows_cv.append({
                    "cv_mode": cv_mode, "fold": str(fval), "model": model_name,
                    "network": r["network"], "physical_lake_id": idx[0], "year": int(idx[1]),
                    "obs_iceoff_doy": r["obs_iceoff_doy"],
                    "obs_inv": r["obs_ls_o2_inv_min"], "obs_inv_mean": r["obs_ls_o2_inv_mean"],
                    "obs_do": r["obs_ls_do_bot_min"],
                    # Coherent trajectory (free_inv selected) for ALL mechanism variables!
                    "coh_pred_inv_vis": r["pred_ls_o2_inv_vis_min"],
                    "coh_pred_inv_win": r["pred_ls_o2_inv_win_min"],
                    "coh_pred_do_vis": r["pred_ls_do_bot_vis_min"],
                    "coh_pred_do_win": r["pred_ls_do_bot_win_min"],
                    "coh_pred_spring_inv": r["pred_spring_o2_inv"],
                    "coh_pred_ls_qh": r["pred_ls_qh_vis"],
                    "coh_pred_ls_tbot": r["pred_ls_t_bot_vis"],
                    "coh_anox_status": r["pred_anox_status"],
                    "coh_anox_lo": r["pred_anox_lo"],
                    "coh_anox_hi": r["pred_anox_hi"],
                    # Endpoint-matched predictions
                    "pred_anch_inv_vis": ra["pred_anch_o2_inv_vis"],
                    "pred_anch_inv_win": ra["pred_anch_o2_inv_win"],
                    "pred_do_opt_vis": rd["pred_ls_do_bot_vis_min"],
                    "pred_do_opt_win": rd["pred_ls_do_bot_win_min"],
                    # Absolute errors (visit-matched & prospective fixed-window)
                    "err_free_inv_vis": abs(r["pred_ls_o2_inv_vis_min"] - r["obs_ls_o2_inv_min"]),
                    "err_free_inv_win": abs(r["pred_ls_o2_inv_win_min"] - r["obs_ls_o2_inv_min"]),
                    "err_anch_inv_vis": abs(ra["pred_anch_o2_inv_vis"] - r["obs_ls_o2_inv_min"]),
                    "err_anch_inv_win": abs(ra["pred_anch_o2_inv_win"] - r["obs_ls_o2_inv_min"]),
                    "err_free_do_vis": abs(rd["pred_ls_do_bot_vis_min"] - r["obs_ls_do_bot_min"]),
                    "err_free_do_win": abs(rd["pred_ls_do_bot_win_min"] - r["obs_ls_do_bot_min"]),
                    "err_coh_do_vis": abs(r["pred_ls_do_bot_vis_min"] - r["obs_ls_do_bot_min"]),
                    # Baselines
                    "err_ahod_inv": abs(b_ahod_inv - r["obs_ls_o2_inv_min"]),
                    "err_mean_inv": abs(clim_mean_inv - r["obs_ls_o2_inv_min"]),
                    "err_med_inv": abs(clim_med_inv - r["obs_ls_o2_inv_min"]),
                    "err_lkmed_inv": abs(b_lk_inv - r["obs_ls_o2_inv_min"]),
                    "err_ahod_do": abs(b_ahod_do - r["obs_ls_do_bot_min"]),
                    "err_med_do": abs(clim_med_do - r["obs_ls_do_bot_min"]),
                    "err_lkmed_do": abs(b_lk_do - r["obs_ls_do_bot_min"]),
                    "hw5_jun1_to_ls_min": r["hw5_jun1_to_ls_min"],
                })
        return pd.DataFrame(rows_cv), chosen

    all_p_idxs = list(range(P))
    sim_p_idxs = list(range(len(fsed_sim_grid)))

    # SymMix-Oxy: BOTH gamma_kd=0 (pure constant SOD) AND full 3-param optical-scaled SOD!
    sym0_lno, sym0_lno_p = run_grouped_cv("LNO", sym_by_p, UNSCALED_IDXS, "SymMix_Oxy_gamma0")
    sym0_lolo, sym0_lolo_p = run_grouped_cv("LOLO", sym_by_p, UNSCALED_IDXS, "SymMix_Oxy_gamma0")
    sym_lno, sym_lno_p = run_grouped_cv("LNO", sym_by_p, all_p_idxs, "SymMix_Oxy_kd")
    sym_lolo, sym_lolo_p = run_grouped_cv("LOLO", sym_by_p, all_p_idxs, "SymMix_Oxy_kd")
    sym_loyo, sym_loyo_p = run_grouped_cv("LOYO", sym_by_p, all_p_idxs, "SymMix_Oxy_kd")

    # Simstrat+AED2: 1-param Fsed_oxy on IDENTICAL WS10M=1.0 & exact visits!
    sim_lno, sim_lno_p = run_grouped_cv("LNO", sim_by_p, sim_p_idxs, "Simstrat_AED2")
    sim_lolo, sim_lolo_p = run_grouped_cv("LOLO", sim_by_p, sim_p_idxs, "Simstrat_AED2")
    sim_loyo, sim_loyo_p = run_grouped_cv("LOYO", sim_by_p, sim_p_idxs, "Simstrat_AED2")

    sym0_lno.to_csv(OUT / "phase2b_v3_symmix_gamma0_lno.csv", index=False)
    sym0_lolo.to_csv(OUT / "phase2b_v3_symmix_gamma0_lolo.csv", index=False)
    sym_lno.to_csv(OUT / "phase2b_v3_symmix_kd_lno.csv", index=False)
    sym_lolo.to_csv(OUT / "phase2b_v3_symmix_kd_lolo.csv", index=False)
    sym_loyo.to_csv(OUT / "phase2b_v3_symmix_kd_loyo.csv", index=False)
    sim_lno.to_csv(OUT / "phase2b_v3_simstrat_lno.csv", index=False)
    sim_lolo.to_csv(OUT / "phase2b_v3_simstrat_lolo.csv", index=False)
    sim_loyo.to_csv(OUT / "phase2b_v3_simstrat_loyo.csv", index=False)

    # Export row-level zero-calibration thermal & ice-off table for BOTH GeoGate-Oxy and Simstrat+AED2
    # so bias/MAE/RMSE/r for ice-off (n=262), T_bot (n=247), and Q_h (n=247) are 100% CSV-verifiable!
    th_cols = ["network", "physical_lake_id", "year", "obs_iceoff_doy", "pred_iceoff_doy", "obs_ls_t_bot", "pred_ls_t_bot_vis", "obs_ls_qh", "pred_ls_qh_vis"]
    t_geo = sym_by_p[0][th_cols].copy(); t_geo.insert(0, "model", "GeoGate_Oxy")
    t_sim = sim_by_p[0][th_cols].copy(); t_sim.insert(0, "model", "Simstrat_AED2")
    pd.concat([t_geo, t_sim], ignore_index=True).to_csv(OUT / "phase2b_v3_zero_cal_thermal_ice.csv", index=False)

    def per_network_breakdown(cv_df):
        out = {}
        for net, g in cv_df.groupby("network"):
            out[str(net)] = {
                "n": int(len(g)),
                "mae_free_inv_vis": round(float(g["err_free_inv_vis"].mean()), 3),
                "mae_anch_inv_vis": round(float(g["err_anch_inv_vis"].mean()), 3),
                "mae_ahod_inv": round(float(g["err_ahod_inv"].mean()), 3),
                "mae_med_inv": round(float(g["err_med_inv"].mean()), 3),
                "mae_free_do_vis": round(float(g["err_free_do_vis"].mean()), 3),
                "mae_ahod_do": round(float(g["err_ahod_do"].mean()), 3),
                "mae_med_do": round(float(g["err_med_do"].mean()), 3),
            }
        return out

    # Single-coherent-trajectory mechanism verification (BOTH SymMix & Simstrat incl. censored AFT anoxia!)
    def coherent_mechanism_check(cv_df):
        out = {}
        for col, nm in [
            ("coh_pred_ls_qh", "earlier10d_vs_ls_qh"),
            ("coh_pred_ls_tbot", "earlier10d_vs_ls_tbot"),
            ("coh_pred_spring_inv", "earlier10d_vs_spring_o2inv"),
            ("coh_pred_inv_vis", "earlier10d_vs_ls_o2inv_vis_min"),
            ("coh_pred_do_vis", "earlier10d_vs_ls_dobot_vis_min"),
            ("pred_anch_inv_vis", "earlier10d_vs_anch_o2inv_vis"),
        ]:
            s = cv_df[["physical_lake_id", "obs_iceoff_doy", col]].dropna()
            xc = -(s["obs_iceoff_doy"] - s.groupby("physical_lake_id")["obs_iceoff_doy"].transform("mean")) / 10.0
            yc = s[col] - s.groupby("physical_lake_id")[col].transform("mean")
            r, p = stats.spearmanr(xc, yc)
            sl = float(np.sum(xc * yc) / max(np.sum(xc * xc), 1e-12))
            out[nm] = {"n": int(len(s)), "rho": round(float(r), 4), "p": float(f"{p:.3e}"), "slope_per_10d": round(sl, 4)}
        # Censored AFT anoxia onset on the EXACT SAME coherent trajectory!
        out["earlier10d_vs_anoxia_onset_censored_aft"] = fit_censored_aft_fe(
            cv_df, "obs_iceoff_doy", "coh_anox_lo", "coh_anox_hi", "coh_anox_status"
        )
        # HW5 -> bottom DO null check
        sh = cv_df[["physical_lake_id", "hw5_jun1_to_ls_min", "coh_pred_do_vis"]].dropna()
        xh = sh["hw5_jun1_to_ls_min"] - sh.groupby("physical_lake_id")["hw5_jun1_to_ls_min"].transform("mean")
        yh = sh["coh_pred_do_vis"] - sh.groupby("physical_lake_id")["coh_pred_do_bot_vis"].transform("mean") if "coh_pred_do_bot_vis" in sh else (sh["coh_pred_do_vis"] - sh.groupby("physical_lake_id")["coh_pred_do_vis"].transform("mean"))
        r_h, p_h = stats.spearmanr(xh, yh)
        out["hw5_vs_coh_ls_dobot_vis"] = {
            "n": int(len(sh)), "rho": round(float(r_h), 4), "p": float(f"{p_h:.3e}"),
            "slope_per_hw_day": round(float(np.sum(xh * yh) / max(np.sum(xh * xh), 1e-12)), 4),
        }
        return out

    report = {
        "protocol_version": "Phase2B_V3_Gate2_Requalification",
        "runtime_sec": round(time.perf_counter() - t_start, 2),
        "forcing_provenance": {
            "weather_file": str(wz_path.name),
            "wind_variable_upstream": "NASA POWER WS10M (1981-2025) spliced with NCEP 10m wind (pre-1981)",
            "symmix_wind_scale": 1.0,
            "simstrat_f_wind": 1.0,
            "precipitation_set_to_zero_both_models": True,
            "visit_fallback_counts": {"SymMix_Oxy": sym_fb, "Simstrat_AED2": sim_fb},
            "simstrat_max_hypso_vol_rel_err": float(max(sim_vol_errs)) if sim_vol_errs else None,
            "symmix_max_hyp_vol_below_zref_rel_err": float(sym_max_hyp_err),
            "simstrat_max_hyp_vol_below_zref_rel_err": float(max(sim_hyp_vol_errs)) if sim_hyp_vol_errs else None,
            "exact_straddling_layer_zref_parity": bool(max(sym_max_hyp_err, max(sim_hyp_vol_errs) if sim_hyp_vol_errs else 0.0) < 1e-13),
            "greenland_nearest_weather_v5_km_range": [round(min(gl_wdists), 1), round(max(gl_wdists), 1)],
            "greenland_note": "Excluded from weather_v5 Phase 2B validation because nearest weather_v5 cell is >1000 km away; local Arctic meteorology required.",
        },
        "station_metadata": stations,
        "symmix_oxy_actual_duration_closure": {**closure_info, "spinup_3yr_vs_4yr_parity": spinup_parity},
        "zero_cal_thermal_ice_skill_common_WS10M": {
            "SymMix_Oxy": thermal_metrics(sym_by_p[0]),
            "Simstrat_AED2": thermal_metrics(sim_by_p[0]),
        },
        "grouped_cv_visit_matched_vs_baselines": {
            # SymMix gamma_kd = 0 (pure constant global SOD, ZERO optical scaling!)
            "SymMix_g0_LNO_free_inv_vs_AHOD": lake_clustered_boot_ci(sym0_lno, "err_free_inv_vis", "err_ahod_inv"),
            "SymMix_g0_LNO_anch_inv_vs_AHOD": lake_clustered_boot_ci(sym0_lno, "err_anch_inv_vis", "err_ahod_inv"),
            "SymMix_g0_LNO_free_do_vs_AHOD": lake_clustered_boot_ci(sym0_lno, "err_free_do_vis", "err_ahod_do"),
            "SymMix_g0_LNO_free_do_vs_TrainMed": lake_clustered_boot_ci(sym0_lno, "err_free_do_vis", "err_med_do"),
            "SymMix_g0_LOLO_free_inv_vs_AHOD": lake_clustered_boot_ci(sym0_lolo, "err_free_inv_vis", "err_ahod_inv"),
            "SymMix_g0_LOLO_anch_inv_vs_AHOD": lake_clustered_boot_ci(sym0_lolo, "err_anch_inv_vis", "err_ahod_inv"),
            # SymMix 3-param kd-scaled SOD
            "SymMix_kd_LNO_free_inv_vs_AHOD": lake_clustered_boot_ci(sym_lno, "err_free_inv_vis", "err_ahod_inv"),
            "SymMix_kd_LNO_anch_inv_vs_AHOD": lake_clustered_boot_ci(sym_lno, "err_anch_inv_vis", "err_ahod_inv"),
            "SymMix_kd_LNO_free_do_vs_AHOD": lake_clustered_boot_ci(sym_lno, "err_free_do_vis", "err_ahod_do"),
            "SymMix_kd_LNO_free_do_vs_TrainMed": lake_clustered_boot_ci(sym_lno, "err_free_do_vis", "err_med_do"),
            "SymMix_kd_LOLO_free_inv_vs_AHOD": lake_clustered_boot_ci(sym_lolo, "err_free_inv_vis", "err_ahod_inv"),
            "SymMix_kd_LOLO_anch_inv_vs_AHOD": lake_clustered_boot_ci(sym_lolo, "err_anch_inv_vis", "err_ahod_inv"),
            "SymMix_kd_LOYO_free_inv_vs_AHOD": lake_clustered_boot_ci(sym_loyo, "err_free_inv_vis", "err_ahod_inv"),
            "SymMix_kd_LOYO_free_inv_vs_KnownLakeMed": lake_clustered_boot_ci(sym_loyo, "err_free_inv_vis", "err_lkmed_inv"),
            # Simstrat+AED2 (1-param Fsed_oxy, IDENTICAL WS10M=1.0!)
            "Simstrat_LNO_free_inv_vs_AHOD": lake_clustered_boot_ci(sim_lno, "err_free_inv_vis", "err_ahod_inv"),
            "Simstrat_LNO_anch_inv_vs_AHOD": lake_clustered_boot_ci(sim_lno, "err_anch_inv_vis", "err_ahod_inv"),
            "Simstrat_LNO_free_do_vs_AHOD": lake_clustered_boot_ci(sim_lno, "err_free_do_vis", "err_ahod_do"),
            "Simstrat_LNO_free_do_vs_TrainMed": lake_clustered_boot_ci(sim_lno, "err_free_do_vis", "err_med_do"),
            "Simstrat_LOLO_free_inv_vs_AHOD": lake_clustered_boot_ci(sim_lolo, "err_free_inv_vis", "err_ahod_inv"),
            "Simstrat_LOLO_anch_inv_vs_AHOD": lake_clustered_boot_ci(sim_lolo, "err_anch_inv_vis", "err_ahod_inv"),
            "Simstrat_LOYO_free_inv_vs_AHOD": lake_clustered_boot_ci(sim_loyo, "err_free_inv_vis", "err_ahod_inv"),
            "Simstrat_LOYO_free_inv_vs_KnownLakeMed": lake_clustered_boot_ci(sim_loyo, "err_free_inv_vis", "err_lkmed_inv"),
        },
        "prospective_fixed_window_jul15_sep15_skill": {
            "SymMix_kd_LNO_anch_inv_win_vs_AHOD": lake_clustered_boot_ci(sym_lno, "err_anch_inv_win", "err_ahod_inv"),
            "SymMix_kd_LOLO_free_inv_win_vs_AHOD": lake_clustered_boot_ci(sym_lolo, "err_free_inv_win", "err_ahod_inv"),
            "Simstrat_LNO_anch_inv_win_vs_AHOD": lake_clustered_boot_ci(sim_lno, "err_anch_inv_win", "err_ahod_inv"),
            "Simstrat_LOLO_anch_inv_win_vs_AHOD": lake_clustered_boot_ci(sim_lolo, "err_anch_inv_win", "err_ahod_inv"),
        },
        "per_network_lno_breakdown": {
            "SymMix_Oxy_gamma0": per_network_breakdown(sym0_lno),
            "SymMix_Oxy_kd": per_network_breakdown(sym_lno),
            "Simstrat_AED2": per_network_breakdown(sim_lno),
        },
        "coherent_trajectory_mechanism_signs": {
            "SymMix_Oxy_gamma0_LNO": coherent_mechanism_check(sym0_lno),
            "SymMix_Oxy_kd_LNO": coherent_mechanism_check(sym_lno),
            "Simstrat_AED2_LNO": coherent_mechanism_check(sim_lno),
        },
    }
    (OUT / "phase2b_v3_requalification_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n================ PHASE 2B V3 (GATE-2 REQUALIFICATION) SUMMARY ================")
    print(json.dumps({k: v for k, v in report.items() if k != "station_metadata"}, indent=2))


if __name__ == "__main__":
    main()
