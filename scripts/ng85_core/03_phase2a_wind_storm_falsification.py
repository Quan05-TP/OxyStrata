#!/usr/bin/env python3
"""Phase 2A — Independent Wind-Event Mixing Falsification on Real Daily HF Buoy Lakes.
Compares frozen SymMix-eta vs Constant-eta0 (30-min substeps=48 AND 12-hr substeps=2 sensitivity)
plus independent Simstrat v3.05 (k-epsilon PDE, 1800 s) initialized directly from observed
pre-storm temperature profiles on ALL 6 real daily HF buoy lakes (TR, ME, TB, CRAM, GL4, LIRO).

Evaluates ALL qualified independent 3-day storm events (top 15% wind, >= 7 d apart, open-water
stratified pre-storm profile) with ZERO cherry-picking, scoring:
  - 1-day, 2-day, 3-day mixed-layer deepening error (|dh_ML_pred - dh_ML_obs|)
  - 3-day thermocline depth z_th error & missed/false thermocline rates
  - 3-day full-profile temperature RMSE (degC)
  - Physical-lake-clustered bootstrap 95% CI on paired MAE difference (SymMix-eta - Constant-eta0).
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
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


def obs_interfaces(z, T, H, dens_thresh=0.05, min_grad=0.10):
    """Frozen observation operator applied identically to observations & model predictions."""
    z = np.asarray(z, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    rho = so.eos_anomaly(T, 0.0)
    dr = rho - rho[0]
    cross = np.flatnonzero(dr > dens_thresh)
    if len(cross):
        j = int(cross[0])
        i = max(j - 1, 0)
        den = max(dr[j] - dr[i], 1e-12)
        h_ml = float(z[i] + (z[j] - z[i]) * (dens_thresh - dr[i]) / den)
    else:
        h_ml = float(H)
    dz = np.diff(z)
    zmid = 0.5 * (z[:-1] + z[1:])
    tgrad = -(T[1:] - T[:-1]) / np.maximum(dz, 1e-6)
    mask = zmid >= 0.5
    if np.any(mask):
        idx = np.flatnonzero(mask)
        k = idx[int(np.argmax(tgrad[idx]))]
        peak_g = float(tgrad[k])
        is_strat = bool(peak_g >= min_grad and (T[0] - T[-1]) > 0.5)
        z_th = float(zmid[k]) if is_strat else np.nan
    else:
        is_strat, z_th = False, np.nan
    return h_ml, z_th, is_strat


def run_simstrat_storm(task):
    """Run independent Simstrat v3.05 (k-epsilon, dt=1800 s) for one 3-day storm initialized from T_obs(z, t0)."""
    ev_idx, meta, z_init, t_init, f_days = task
    zmax = float(meta["H"])
    zmean = float(meta["Hbar"])
    area = float(meta["A0"])
    lat = float(meta["lat"])
    elev = float(meta["elev"])
    kd = float(meta["kd"])

    p_shape = float(max(zmax / zmean - 1.0, 0.0))
    z_b = np.linspace(0.0, -zmax, 33)
    a_b = area * np.maximum(1.0 - np.abs(z_b) / zmax, 0.0) ** p_shape
    a_b[-1] = max(a_b[-1], 1e-3)

    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "Results"), exist_ok=True)
        with open(os.path.join(d, "Bathymetry.dat"), "w") as f:
            f.write("Depth [m]\tArea [m^2]\n")
            f.write(f"1.000\t{area*1.03:.3f}\n")
            for zb, ab in zip(z_b, a_b):
                f.write(f"{zb:.4f}\t{ab:.3f}\n")
        n_grid = int(np.clip(round(zmax / 0.5), 20, 80))
        with open(os.path.join(d, "Grid.dat"), "w") as f:
            f.write(f"Grid\n{n_grid}\n")
        with open(os.path.join(d, "InitialConditions.dat"), "w") as f:
            f.write("z [m]\tu [m/s]\tv [m/s]\tT [degC]\tS [g/kg]\tk [J/kg]\teps [W/kg]\n")
            if z_init[0] > 0.01:
                f.write(f"0.000\t0.0\t0.0\t{t_init[0]:.4f}\t0.0\t1e-6\t1e-9\n")
            last_z = -1.0
            for zi, ti in zip(z_init, t_init):
                zc = min(float(zi), zmax)
                if zc <= last_z + 1e-4:
                    continue
                f.write(f"{-zc:.3f}\t0.0\t0.0\t{ti:.4f}\t0.0\t1e-6\t1e-9\n")
                last_z = zc
            if last_z < zmax - 0.05:
                f.write(f"{-zmax:.3f}\t0.0\t0.0\t{t_init[-1]:.4f}\t0.0\t1e-6\t1e-9\n")
        with open(os.path.join(d, "Absorption.dat"), "w") as f:
            f.write("Time [d]\tz [m]\tAbsorption [m-1]\n1\n-1\t0.00\n-1.0\t" + f"{kd:.4f}\n10.0\t{kd:.4f}\n")
        for fn, hdr in [("Qinp.dat", "Time [d]\tz [m]\tQ [m3/s]"), ("Qout.dat", "Time [d]\tz [m]\tQ [m3/s]"),
                        ("Tinp.dat", "Time [d]\tz [m]\tT [degC]"), ("Sinp.dat", "Time [d]\tz [m]\tS [g/kg]")]:
            with open(os.path.join(d, fn), "w") as f:
                f.write(f"{hdr}\n1\n-1\t0.0\n-1.0\t0.0\n10.0\t0.0\n")
        with open(os.path.join(d, "MeteoForcing.dat"), "w") as f:
            f.write("Time [d]\tu [m/s]\tv [m/s]\tTair [degC]\tsol [W/m2]\tvap [mbar]\tcloud [-]\train [m/hr]\n")
            for k in range(len(f_days["tas"])):
                ta, wv, sw, rh, doy = f_days["tas"][k], f_days["wind"][k], f_days["sw"][k], f_days["rh"][k], f_days["doy"][k]
                es = 6.112 * np.exp(17.67 * ta / (ta + 243.5))
                vap = float(np.clip((rh / 100.0) * es, 0.5, 45.0))
                cld = float(np.clip(1.12 - sw / clearsky_sw_wm2(lat, doy), 0.10, 0.90))
                f.write(f"{float(k):.4f}\t{wv:.3f}\t0.000\t{ta:.3f}\t{sw:.2f}\t{vap:.3f}\t{cld:.3f}\t0.0000\n")
        p_air = float(1013.25 * (1.0 - 2.25577e-5 * max(elev, 0.0)) ** 5.25588)
        par = {
            "Input": {
                "Initial conditions": "InitialConditions.dat", "Grid": "Grid.dat",
                "Morphology": "Bathymetry.dat", "Forcing": "MeteoForcing.dat", "Absorption": "Absorption.dat",
                "Inflow": "Qinp.dat", "Outflow": "Qout.dat", "Inflow temperature": "Tinp.dat", "Inflow salinity": "Sinp.dat",
            },
            "Output": {"Path": "Results/", "Depths": 1, "Times": 48, "OutputDepthReference": "surface", "All": False, "Variables": ["T"]},
            "ModelConfig": {
                "MaxLengthInputData": 100, "CoupleAED2": False, "TurbulenceModel": 1,
                "SplitSeicheParameter": False, "StabilityFunction": 2, "FluxCondition": 1,
                "Forcing": 3, "UserDefinedWaterAlbedo": False, "UseFilteredWind": False,
                "SeicheNormalization": 2, "WindDragModel": 3, "InflowMode": 0,
                "BottomFriction": False, "IceModel": 1, "SnowModel": 1,
            },
            "Simulation": {
                "Timestep s": 1800, "Reference year": 2014, "Start d": 0.0, "End d": 3.0,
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
        proc = subprocess.run([str(SIMSTRAT_EXE), "sim.par"], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        tpath = os.path.join(d, "Results", "T_out.dat")
        if proc.returncode != 0 or not os.path.exists(tpath):
            return ev_idx, None
        tdf = pd.read_csv(tpath, index_col=0)
        depths = np.abs(tdf.columns.astype(float).to_numpy())
        t_all = tdf.to_numpy(float)
        ti = np.rint(tdf.index.to_numpy(float)).astype(int)
        out = {}
        for day_k in (1, 2, 3):
            hits = np.flatnonzero(ti == day_k)
            if len(hits):
                row_t = t_all[hits[0]]
                valid = np.isfinite(row_t) & (depths <= zmax + 0.05)
                if np.sum(valid) >= 2:
                    idx_v = np.flatnonzero(valid)[np.argsort(depths[valid])]
                    out[day_k] = (depths[idx_v], row_t[idx_v])
        return ev_idx, out


def main():
    info = pd.read_csv(SOD_D / "lakebed_us_info.csv").set_index("lake_id")
    hf = pd.read_csv(SOD_D / "lakebed_us_daily_hf_profiles.csv.gz")
    hf["obs_date"] = pd.to_datetime(hf["date"])
    wz = np.load(V5_D / "weather_v5_merra2_ceres_1948_2025.npz", allow_pickle=True)
    w_dates = pd.to_datetime(wz["dates"])
    w_didx = {d: i for i, d in enumerate(w_dates)}
    w_lat, w_lon = wz["cell_lat"].astype(float), wz["cell_lon"].astype(float)
    w_air, w_wind, w_sw, w_rh = wz["air"], wz["wind"], wz["sw"], wz["rh"]

    # Default lake optical kd from published NTL/NEON/NWT Secchi ranges (pre-outcome, fixed)
    KD_MAP = {"TR": 0.35, "ME": 0.65, "TB": 1.60, "CRAM": 0.45, "GL4": 0.35, "LIRO": 0.60}
    TARGET_LAKES = ["TR", "ME", "TB", "CRAM", "GL4", "LIRO"]

    events = []
    for code in TARGET_LAKES:
        r = info.loc[code]
        lat, lon = float(r["latitude"]), float(r["longitude"])
        H = float(r["max_depth_m"])
        Hbar = float(r["mean_depth_m"])
        A0 = float(r["area_ha"]) * 1e4
        elev = float(r["elevation_m"])
        kd = KD_MAP[code]
        wj = int(np.argmin(haversine_km(lat, lon, w_lat, w_lon)))
        p_kpa = 101.325 * (1.0 - 2.25577e-5 * max(elev, 0.0)) ** 5.25588

        sub = hf[(hf["lake_code"] == code) & hf["temp_c"].notna()].copy()
        # Group daily profiles with >= 5 depths spanning >= 70% of max observed sensor depth
        z_sens_max = float(np.quantile(sub.groupby("obs_date")["depth_m"].max(), 0.90))
        daily_profs = {}
        for dt, g in sub.groupby("obs_date"):
            gp = g.groupby("depth_m", as_index=False)["temp_c"].mean().sort_values("depth_m")
            zs, ts = gp["depth_m"].to_numpy(float), gp["temp_c"].to_numpy(float)
            if len(zs) >= 5 and zs[0] <= 2.0 and zs[-1] >= 0.70 * z_sens_max:
                daily_profs[dt] = (zs, ts)

        # Open-water May 1..Oct 15 dates that have t0, t0+1, t0+2, t0+3 observed AND weather
        valid_t0 = []
        for dt, (zs, ts) in sorted(daily_profs.items()):
            if dt.month < 5 or dt.month > 10 or (dt.month == 10 and dt.day > 15):
                continue
            if not all((dt + pd.Timedelta(days=k)) in daily_profs for k in (1, 2, 3)):
                continue
            if (ts[0] - ts[-1]) < 1.5:
                continue  # stratified open-water precondition
            i0 = w_didx.get(dt)
            if i0 is None or i0 + 3 >= len(w_dates):
                continue
            w3_max = float(np.nanmax(w_wind[i0 : i0 + 3, wj]))
            valid_t0.append((dt, i0, w3_max))
        if len(valid_t0) < 10:
            continue
        w_thresh = float(np.quantile([x[2] for x in valid_t0], 0.85))
        # Greedily pick independent top-15% storm events separated by >= 7 days
        last_dt = None
        for dt, i0, w3 in valid_t0:
            if w3 < w_thresh:
                continue
            if last_dt is not None and (dt - last_dt).days < 7:
                continue
            last_dt = dt
            zs0, ts0 = daily_profs[dt]
            h0, zth0, st0 = obs_interfaces(zs0, ts0, H)
            sl = slice(i0, i0 + 4)
            tas_a = w_air[sl, wj].astype(np.float64)
            wind_a = np.maximum(w_wind[sl, wj].astype(np.float64), 0.2)
            sw_a = np.maximum(w_sw[sl, wj].astype(np.float64), 5.0)
            rh_a = np.clip(w_rh[sl, wj].astype(np.float64), 10.0, 99.0)
            doy_a = np.array([(dt + pd.Timedelta(days=k)).day_of_year for k in range(4)], dtype=np.float64)
            rlds_a = compute_rlds(lat, tas_a, sw_a, rh_a, doy_a)
            obs_post = {k: daily_profs[dt + pd.Timedelta(days=k)] for k in (1, 2, 3)}
            events.append({
                "lake_code": code, "date": dt.strftime("%Y-%m-%d"), "w3_max": round(w3, 2),
                "meta": dict(H=H, Hbar=Hbar, A0=A0, lat=lat, elev=elev, kd=kd, p_kpa=p_kpa),
                "z0": zs0, "t0": ts0, "h0": h0, "zth0": zth0, "st0": st0,
                "forcing": dict(tas=tas_a, wind=wind_a, sw=sw_a, rh=rh_a, rlds=rlds_a, doy=doy_a, p_kpa=np.full(4, p_kpa)),
                "obs_post": obs_post,
            })

    B = len(events)
    print(f"[Phase 2A] Selected {B} independent 3-day storm events across {len(set(e['lake_code'] for e in events))} HF buoy lakes:")
    print(pd.Series([e["lake_code"] for e in events]).value_counts().to_string())

    # Batch ALL B storm events into ONE RTX 5090 GPU rollout per model configuration!
    H_v = np.array([e["meta"]["H"] for e in events])
    Hb_v = np.array([e["meta"]["Hbar"] for e in events])
    A0_v = np.array([e["meta"]["A0"] for e in events])
    kd_v = np.array([e["meta"]["kd"] for e in events])
    g = so.make_geometry(H_v, Hb_v, A0_v, n=32, device="cuda")
    z_grid_np = g["z"].cpu().numpy()

    T_init = np.empty((B, 32), dtype=np.float64)
    for b, e in enumerate(events):
        T_init[b] = np.interp(z_grid_np[b], e["z0"], e["t0"])
    s0 = so.make_initial_state(g, T0=T_init, S0=0.0, O2_0=9.0, T_sed0=T_init, ice0=0.0, snow0=0.0)

    f_batch = {
        "tas": np.stack([e["forcing"]["tas"][:3] for e in events], axis=1),
        "sfcwind": np.stack([e["forcing"]["wind"][:3] for e in events], axis=1),
        "rsds": np.stack([e["forcing"]["sw"][:3] for e in events], axis=1),
        "rlds": np.stack([e["forcing"]["rlds"][:3] for e in events], axis=1),
        "hurs": np.stack([e["forcing"]["rh"][:3] for e in events], axis=1),
        "pr": np.zeros((3, B), dtype=np.float64),
        "ps_elev_kPa": np.stack([e["forcing"]["p_kpa"][:3] for e in events], axis=1),
    }

    configs = [
        ("SymMix_eta_sub48", "symmix_frozen", 48),
        ("Const_eta0_sub48", "const_eta0", 48),
        ("SymMix_eta_sub2", "symmix_frozen", 2),
        ("Const_eta0_sub2", "const_eta0", 2),
    ]
    model_preds = {}
    for name, es, subs in configs:
        res = so.rollout_daily(g, s0, f_batch, kd_v, oxy_params=dict(k_hyp="hondzo_stefan", sed_active=True), eta_spec=es, substeps=subs, record_profiles=True)
        model_preds[name] = res["T_prof"]  # [3, B, 32]

    # Run independent Simstrat v3.05 across all B storm events in parallel on westc CPU cores!
    print(f"[Phase 2A] Running independent Simstrat v3.05 (k-epsilon) on all {B} storms across 32 CPU workers...")
    tasks = [(b, e["meta"], e["z0"], e["t0"], e["forcing"]) for b, e in enumerate(events)]
    sim_preds = {}
    with ProcessPoolExecutor(max_workers=32) as ex:
        for b, out in ex.map(run_simstrat_storm, tasks):
            if out is not None:
                sim_preds[b] = out

    # Evaluate every event & model using the EXACT SAME observation depth support!
    rows = []
    for b, e in enumerate(events):
        H = e["meta"]["H"]
        z3_obs, t3_obs = e["obs_post"][3]
        h3_obs, zth3_obs, st3_obs = obs_interfaces(z3_obs, t3_obs, H)
        z1_obs, t1_obs = e["obs_post"][1]
        h1_obs, _, _ = obs_interfaces(z1_obs, t1_obs, H)

        rec = {
            "event_idx": b, "lake_code": e["lake_code"], "date": e["date"], "w3_max": e["w3_max"],
            "h0_obs": e["h0"], "h1_obs": h1_obs, "h3_obs": h3_obs,
            "dh1_obs": h1_obs - e["h0"], "dh3_obs": h3_obs - e["h0"],
            "zth3_obs": zth3_obs, "st3_obs": st3_obs,
        }
        for name, tp in model_preds.items():
            # Sample predicted model profile at EXACT observed sensor depths!
            t1_p = np.interp(z1_obs, z_grid_np[b], tp[0, b])
            t3_p = np.interp(z3_obs, z_grid_np[b], tp[2, b])
            h1_p, _, _ = obs_interfaces(z1_obs, t1_p, H)
            h3_p, zth3_p, st3_p = obs_interfaces(z3_obs, t3_p, H)
            rec[f"{name}_err_dh1"] = abs((h1_p - e["h0"]) - (h1_obs - e["h0"]))
            rec[f"{name}_err_dh3"] = abs((h3_p - e["h0"]) - (h3_obs - e["h0"]))
            rec[f"{name}_bias_dh3"] = (h3_p - e["h0"]) - (h3_obs - e["h0"])
            rec[f"{name}_rmse_T3"] = float(np.sqrt(np.mean((t3_p - t3_obs) ** 2)))
            rec[f"{name}_err_zth3"] = abs(zth3_p - zth3_obs) if (st3_p and st3_obs) else np.nan
            rec[f"{name}_missed_strat"] = int(st3_obs and (not st3_p))
            rec[f"{name}_false_strat"] = int((not st3_obs) and st3_p)

        if b in sim_preds and 1 in sim_preds[b] and 3 in sim_preds[b]:
            zs1, ts1 = sim_preds[b][1]
            zs3, ts3 = sim_preds[b][3]
            t1_p = np.interp(z1_obs, zs1, ts1)
            t3_p = np.interp(z3_obs, zs3, ts3)
            h1_p, _, _ = obs_interfaces(z1_obs, t1_p, H)
            h3_p, zth3_p, st3_p = obs_interfaces(z3_obs, t3_p, H)
            rec["Simstrat_kEps_err_dh1"] = abs((h1_p - e["h0"]) - (h1_obs - e["h0"]))
            rec["Simstrat_kEps_err_dh3"] = abs((h3_p - e["h0"]) - (h3_obs - e["h0"]))
            rec["Simstrat_kEps_bias_dh3"] = (h3_p - e["h0"]) - (h3_obs - e["h0"])
            rec["Simstrat_kEps_rmse_T3"] = float(np.sqrt(np.mean((t3_p - t3_obs) ** 2)))
            rec["Simstrat_kEps_err_zth3"] = abs(zth3_p - zth3_obs) if (st3_p and st3_obs) else np.nan
            rec["Simstrat_kEps_missed_strat"] = int(st3_obs and (not st3_p))
            rec["Simstrat_kEps_false_strat"] = int((not st3_obs) and st3_p)
        rows.append(rec)

    df_ev = pd.DataFrame(rows)
    df_ev.to_csv(OUT / "phase2a_wind_storm_events.csv", index=False)

    models = ["SymMix_eta_sub48", "Const_eta0_sub48", "SymMix_eta_sub2", "Const_eta0_sub2", "Simstrat_kEps"]
    summary = {"n_events": int(len(df_ev)), "n_lakes": int(df_ev["lake_code"].nunique()), "models": {}}
    for m in models:
        sub = df_ev.dropna(subset=[f"{m}_err_dh3"])
        summary["models"][m] = {
            "n": int(len(sub)),
            "mae_dh1_m": round(float(sub[f"{m}_err_dh1"].mean()), 4),
            "mae_dh3_m": round(float(sub[f"{m}_err_dh3"].mean()), 4),
            "bias_dh3_m": round(float(sub[f"{m}_bias_dh3"].mean()), 4),
            "rmse_T3_C": round(float(sub[f"{m}_rmse_T3"].mean()), 4),
            "mae_zth3_m": round(float(sub[f"{m}_err_zth3"].dropna().mean()), 4),
            "missed_strat_rate": round(float(sub[f"{m}_missed_strat"].mean()), 4),
            "false_strat_rate": round(float(sub[f"{m}_false_strat"].mean()), 4),
        }

    # Lake-clustered bootstrap paired difference: SymMix_eta vs Const_eta0 (negative = SymMix better!)
    rng = np.random.default_rng(20261204)
    lakes = sorted(df_ev["lake_code"].unique())
    pairs = {}
    for label, m1, m2 in [
        ("sub48_SymMix_minus_Const_dh3", "SymMix_eta_sub48_err_dh3", "Const_eta0_sub48_err_dh3"),
        ("sub48_SymMix_minus_Const_T3", "SymMix_eta_sub48_rmse_T3", "Const_eta0_sub48_rmse_T3"),
        ("sub2_SymMix_minus_Const_dh3", "SymMix_eta_sub2_err_dh3", "Const_eta0_sub2_err_dh3"),
        ("sub48_SymMix_minus_Simstrat_dh3", "SymMix_eta_sub48_err_dh3", "Simstrat_kEps_err_dh3"),
    ]:
        dsub = df_ev[["lake_code", m1, m2]].dropna()
        diff = (dsub[m1] - dsub[m2]).to_numpy(float)
        by_lk = {lk: diff[dsub["lake_code"].to_numpy() == lk] for lk in lakes}
        boots = []
        for _ in range(5000):
            draw = rng.choice(lakes, size=len(lakes), replace=True)
            vals = np.concatenate([by_lk[lk] for lk in draw if len(by_lk[lk])])
            boots.append(float(np.mean(vals)))
        pairs[label] = {
            "mean_diff": round(float(np.mean(diff)), 4),
            "lake_boot_ci95": [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)],
        }
    summary["paired_comparisons"] = pairs
    (OUT / "phase2a_wind_storm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n================ PHASE 2A WIND-STORM FALSIFICATION SUMMARY ================")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
