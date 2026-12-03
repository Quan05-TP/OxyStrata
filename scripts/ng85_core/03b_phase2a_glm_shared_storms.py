#!/usr/bin/env python3
"""Phase 2A 3-Engine Shared-Storm Verification: runs independent GLM v3.05 (WS10M=1.0, exact hypsography)
on the EXACT SAME 219 real HF buoy 3-day wind storms already scored by SymMix-eta, Const-eta0, and Simstrat k-eps!"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json, pathlib, subprocess, sys, tempfile, threading, time
import netCDF4 as nc
import numpy as np
import pandas as pd

NC_LOCK = threading.Lock()

ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
GLM_EXE = ROOT / "v11_assets/glm_305/glm.exe"
P2 = ROOT / ".v11_work/phase2_gate2"
sys.path.insert(0, str(P2))
import symmix_oxy_core as so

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
    z = np.asarray(z, dtype=np.float64); T = np.asarray(T, dtype=np.float64)
    rho = so.eos_anomaly(T, 0.0); dr = rho - rho[0]
    cross = np.flatnonzero(dr > dens_thresh)
    if len(cross):
        j = int(cross[0]); i = max(j - 1, 0)
        h_ml = float(z[i] + (z[j] - z[i]) * (dens_thresh - dr[i]) / max(dr[j] - dr[i], 1e-12))
    else:
        h_ml = float(H)
    dz = np.diff(z); zmid = 0.5 * (z[:-1] + z[1:])
    tgrad = -(T[1:] - T[:-1]) / np.maximum(dz, 1e-6)
    mask = zmid >= 0.5
    if np.any(mask):
        idx = np.flatnonzero(mask); k = idx[int(np.argmax(tgrad[idx]))]
        is_strat = bool(float(tgrad[k]) >= min_grad and (T[0] - T[-1]) > 0.5)
        z_th = float(zmid[k]) if is_strat else np.nan
    else:
        is_strat, z_th = False, np.nan
    return h_ml, z_th, is_strat

def run_glm_storm(item):
    H = float(item["H"]); Hbar = float(item["Hbar"]); area = float(item["A0"])
    lat = float(item["lat"]); lon = float(item["lon"]); kd = float(item["kd"])
    p_shape = max(H / Hbar - 1.0, 0.0)
    h_nodes = np.linspace(0.0, H, 16)
    a_nodes = area * ((h_nodes / H) ** p_shape); a_nodes[0] = 0.0
    dt0 = pd.Timestamp(item["date"])
    dates = pd.date_range(dt0, periods=6, freq="D")
    tas = np.array(item["tas"] + item["tas"][-2:], float)
    wind = np.array(item["wind"] + item["wind"][-2:], float)
    sw = np.array(item["sw"] + item["sw"][-2:], float)
    rh = np.array(item["rh"] + item["rh"][-2:], float)
    doy = dates.dayofyear.to_numpy(float)
    lw = compute_rlds(lat, tas, sw, rh, doy)
    z0 = np.asarray(item["z0"], float); t0 = np.asarray(item["t0"], float)
    # Build strictly increasing depth profile from 0 to H
    dp_z, dp_t = [], []
    if z0[0] > 0.01:
        dp_z.append(0.0); dp_t.append(float(t0[0]))
    for zi, ti in zip(z0, t0):
        zc = min(float(zi), H)
        if not dp_z or zc > dp_z[-1] + 0.02:
            dp_z.append(zc); dp_t.append(float(ti))
    if dp_z[-1] < H - 0.05:
        dp_z.append(H); dp_t.append(float(t0[-1]))
    with tempfile.TemporaryDirectory() as d:
        dp = pathlib.Path(d); (dp / "output").mkdir()
        pd.DataFrame({
            "Time": dates.strftime("%Y-%m-%d"), "AirTemp": np.round(tas, 3), "ShortWave": np.round(sw, 2),
            "LongWave": np.round(lw, 2), "RelHum": np.round(rh, 2), "WindSpeed": np.round(wind, 3),
            "Rain": 0.0, "Snow": 0.0,
        }).to_csv(dp / "met.csv", index=False)
        nml = f"""&glm_setup
   sim_name = 's{item["event_idx"]}'
   max_layers = 400
   min_layer_vol = 0.05
   min_layer_thick = 0.15
   max_layer_thick = 1.0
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
   lake_name = '{item["lake_code"]}'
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
   start = '{dates[0].strftime("%Y-%m-%d")} 00:00:00'
   stop  = '{dates[4].strftime("%Y-%m-%d")} 00:00:00'
   dt = 1800.0
   timezone = 0.0
/
&output
   out_dir = 'output'
   out_fn = 'output'
   nsave = 48
   csv_lake_fname = 'lake'
/
&init_profiles
   lake_depth = {H:.3f}
   num_depths = {len(dp_z)}
   the_depths = {', '.join(f'{z:.3f}' for z in dp_z)}
   the_temps  = {', '.join(f'{t:.3f}' for t in dp_t)}
   the_sals   = {', '.join('0.0' for _ in dp_z)}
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
"""
        (dp / "glm3.nml").write_text(nml, encoding="utf-8")
        proc = subprocess.run([str(GLM_EXE)], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        ncp = dp / "output/output.nc"
        if proc.returncode != 0 or not ncp.is_file():
            return item["event_idx"], None
        with NC_LOCK:
            ds = nc.Dataset(ncp)
            ns = np.asarray(ds.variables["NS"][:], int)
            zr = np.asarray(ds.variables["z"][:, :, 0, 0], float)
            tr = np.asarray(ds.variables["temp"][:, :, 0, 0], float)
            th = np.asarray(ds.variables["time"][:], float)
            ds.close()
    doff = np.rint(th / 24.0).astype(int)
    if len(doff) and doff[0] == 1:
        doff = doff - 1
    imap = {int(k): i for i, k in enumerate(doff)}
    h0_obs, _, _ = obs_interfaces(z0, t0, H)
    h1_obs, _, _ = obs_interfaces(item["z1"], item["t1"], H)
    h3_obs, zth3_obs, st3_obs = obs_interfaces(item["z3"], item["t3"], H)
    out = {"event_idx": item["event_idx"], "lake_code": item["lake_code"]}
    for dk, z_obs, t_obs, h_o in ((1, item["z1"], item["t1"], h1_obs), (3, item["z3"], item["t3"], h3_obs)):
        if dk not in imap:
            return item["event_idx"], None
        ti = imap[dk]; nl = int(ns[ti])
        ht, tl = zr[ti, :nl], tr[ti, :nl]
        v = np.isfinite(ht) & np.isfinite(tl) & (ht < 1e20) & (tl < 1e20)
        ht, tl = ht[v], tl[v]; lvl = float(ht[-1])
        hb = np.concatenate(([0.0], ht[:-1]))
        dm = lvl - 0.5 * (hb + ht); ord_d = np.argsort(dm)
        dm, tm = dm[ord_d], tl[ord_d]
        tp_i = np.interp(z_obs, dm, tm)
        h_p, zth_p, st_p = obs_interfaces(z_obs, tp_i, H)
        if dk == 1:
            out["GLM_err_dh1"] = abs((h_p - h0_obs) - (h_o - h0_obs))
        else:
            out["GLM_err_dh3"] = abs((h_p - h0_obs) - (h_o - h0_obs))
            out["GLM_bias_dh3"] = (h_p - h0_obs) - (h_o - h0_obs)
            out["GLM_rmse_T3"] = float(np.sqrt(np.mean((tp_i - np.asarray(t_obs, float)) ** 2)))
            out["GLM_err_zth3"] = abs(zth_p - zth3_obs) if (np.isfinite(zth_p) and np.isfinite(zth3_obs)) else np.nan
    return item["event_idx"], out

def main():
    t0 = time.perf_counter()
    bundle = json.loads((P2 / "audit_provenance/phase2a_219storms_bundle.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(P2 / "phase2a_wind_storm_events.csv")
    rows = []
    with ThreadPoolExecutor(max_workers=20) as ex:
        for _, res in ex.map(run_glm_storm, bundle):
            if res is not None:
                rows.append(res)
    gdf = pd.DataFrame(rows).sort_values("event_idx")
    m = ev.merge(gdf, on=["event_idx", "lake_code"], how="left")
    m.to_csv(P2 / "phase2a_3model_shared_storms.csv", index=False)
    summary = {
        "n_events_total": int(len(m)),
        "n_glm_ok": int(m["GLM_err_dh3"].notna().sum()),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "common_forcing": "Identical 219 real HF buoy 3-day wind storms, WS10M=1.0, exact power-law hypsography, zero rain/snow",
        "models": {
            "SymMix_eta_sub48": {
                "dh1_mae_m": round(float(m["SymMix_eta_sub48_err_dh1"].mean()), 4),
                "dh3_mae_m": round(float(m["SymMix_eta_sub48_err_dh3"].mean()), 4),
                "T3_rmse_C": round(float(m["SymMix_eta_sub48_rmse_T3"].mean()), 4),
                "zth3_mae_m": round(float(m["SymMix_eta_sub48_err_zth3"].mean()), 4),
            },
            "Const_eta0_sub48": {
                "dh1_mae_m": round(float(m["Const_eta0_sub48_err_dh1"].mean()), 4),
                "dh3_mae_m": round(float(m["Const_eta0_sub48_err_dh3"].mean()), 4),
                "T3_rmse_C": round(float(m["Const_eta0_sub48_rmse_T3"].mean()), 4),
                "zth3_mae_m": round(float(m["Const_eta0_sub48_err_zth3"].mean()), 4),
            },
            "Simstrat_kEps": {
                "dh1_mae_m": round(float(m["Simstrat_kEps_err_dh1"].mean()), 4),
                "dh3_mae_m": round(float(m["Simstrat_kEps_err_dh3"].mean()), 4),
                "T3_rmse_C": round(float(m["Simstrat_kEps_rmse_T3"].mean()), 4),
                "zth3_mae_m": round(float(m["Simstrat_kEps_err_zth3"].mean()), 4),
            },
            "GLM_v305": {
                "dh1_mae_m": round(float(m["GLM_err_dh1"].mean()), 4),
                "dh3_mae_m": round(float(m["GLM_err_dh3"].mean()), 4),
                "T3_rmse_C": round(float(m["GLM_rmse_T3"].mean()), 4),
                "zth3_mae_m": round(float(m["GLM_err_zth3"].mean()), 4),
            },
        },
    }
    (P2 / "phase2a_3model_shared_storms_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
