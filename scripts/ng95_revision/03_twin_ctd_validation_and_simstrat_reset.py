#!/usr/bin/env python3
"""NG95 Revision Experiment 4 (v4: 100% Self-Contained Full-7-Lake Twin Ice-Covered + Ice-Free CTD Validation):
  - Uniform >= 2-year spin-up for ALL 7 lakes: initialized on 2017-01-01 (2017-2018 spin-up for 2019-2023 Finnish
    lakes; 2017-2019 spin-up for 2020-2023 Aegeri; 2017-2020 spin-up for 2021-2023 Murten, Biel, Thun).
  - Exports BOTH GeoGate-Oxy snow-model ice (`ice_gg_snow`) AND Simstrat+AED2's own modeled ice (`ice_ss`)
    so Main Fig. 4 labels each engine's modeled ice strictly on its own row (zero cross-attribution onto Obs!).
  - Full 4-lake Swiss perialpine audit (Murten, Biel, Thun, Aegeri) + 3 seasonally ice-covered Finnish lakes
    (Pallasjarvi 68.03 N True Arctic, Paajarvi 61.06 N Cold-Boreal, Lappajarvi 63.10 N Cold-Boreal).
"""
from __future__ import annotations

import glob
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import numpy as np
import pandas as pd
import xarray as xr

ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
DATA = ROOT / "data"
P3 = ROOT / ".v11_work" / "phase3_280"
OUT = ROOT / ".v11_work" / "ng95_revision"
OUT.mkdir(parents=True, exist_ok=True)
SIMSTRAT_EXE = str(ROOT / "v11_assets" / "simstrat_win_305.exe")
EAWAG_DIR = pathlib.Path(r"d:\Gemini project\nature_probe_global_obs\raw\eawag_swiss")
NATIVE_DIR = pathlib.Path(r"d:\Gemini project\nature_probe_global_obs\raw\nasa_power_native_cells")
SYKE_PQ = pathlib.Path(r"d:\Gemini project\nature_probe_global_obs\raw\syke_transect_profiles_repaired.parquet")

sys.path.insert(0, str(ROOT / "scripts" / "ng85_core"))
import symmix_oxy_core as so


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


def run_simstrat_local(dates, t_air, wind, sw, rh, H, Hbar, A0_km2, lat, elev, kd, fsed_mmol, t0_init=6.0):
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
    n_grid = int(np.clip(round(H / (0.5 if H <= 50 else 2.0)), 25, 90))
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
            for td, wv, ta, sv, vp, cl in zip(time_d, wind, t_air, sw, vap, cld):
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
                "Timestep s": 1800, "Reference year": int(dates[0].year), "Start d": 0.0, "End d": float(n_days - 1),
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
        proc = subprocess.run([SIMSTRAT_EXE, "sim.par"], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240)
        out_d = os.path.join(d, "Results")
        if proc.returncode != 0 or not os.path.exists(os.path.join(out_d, "OXY_oxy_out.dat")):
            raise RuntimeError(f"Simstrat failed: {proc.stdout.decode(errors='ignore')[-500:]}")
        tdf = pd.read_csv(os.path.join(out_d, "T_out.dat"), index_col=0)
        odf = pd.read_csv(os.path.join(out_d, "OXY_oxy_out.dat"), index_col=0)
        idf = pd.read_csv(os.path.join(out_d, "TotalIceH_out.dat"), index_col=0)
        depths = np.abs(tdf.columns.astype(float).to_numpy())
        valid = (depths <= H + 0.05) & tdf.notna().all(axis=0).to_numpy() & odf.notna().all(axis=0).to_numpy()
        ind = np.flatnonzero(valid)[np.argsort(depths[valid])]
        z = depths[ind]
        t_mat = tdf.to_numpy(float)[:, ind]
        o_mat = odf.to_numpy(float)[:, ind] * 0.032
        ice_arr = idf.to_numpy(float).ravel()
        ti = np.rint(tdf.index.to_numpy(float)).astype(int)
        s_dates = dates[0] + pd.to_timedelta(ti, unit="D")
    return s_dates, z, t_mat, o_mat, ice_arr


def load_syke_lake_casts(syke_df, site_id, yr0, yr1, z_eval):
    sub = syke_df[(syke_df["Site_Id"].astype(int) == int(site_id)) & (syke_df["yr"].between(yr0, yr1))].copy()
    dates_u = sorted(set(sub[sub["AnalyteCode"] == "O2D"]["date_str"]).intersection(
                     set(sub[sub["AnalyteCode"] == "TEMP"]["date_str"])))
    obs_dates, T_rows, O_rows = [], [], []
    for ds in dates_u:
        g = sub[sub["date_str"] == ds]
        gt = g[g["AnalyteCode"] == "TEMP"].groupby("depth")["val"].mean().sort_index()
        go = g[g["AnalyteCode"] == "O2D"].groupby("depth")["val"].mean().sort_index()
        if len(gt) >= 3 and len(go) >= 3:
            obs_dates.append(pd.Timestamp(ds))
            T_rows.append(np.interp(z_eval, gt.index.to_numpy(float), gt.to_numpy(float), left=np.nan, right=np.nan))
            O_rows.append(np.interp(z_eval, go.index.to_numpy(float), np.clip(go.to_numpy(float), 0.0, 25.0), left=np.nan, right=np.nan))
    return pd.DatetimeIndex(obs_dates), np.array(T_rows, dtype=float), np.array(O_rows, dtype=float)


def main():
    t0 = time.perf_counter()
    coh = pd.read_csv(DATA / "ng90_cohort_280lakes_global.csv").set_index("lake_id")
    wz = np.load(P3 / "phase3_weather_280lakes_2014_2023.npz", allow_pickle=True)
    dates_p3 = pd.to_datetime(wz["dates"])
    # Uniform 2017-01-01 start -> >= 2 full spin-up years for ALL 7 lakes (2017-2018 for FI; 2017-2019/2020 for CH)!
    m_1723 = (dates_p3 >= "2017-01-01") & (dates_p3 <= "2023-12-31")
    dts = dates_p3[m_1723]
    doy_s = dts.dayofyear.to_numpy(float)
    n_d = len(dts)

    wj_thun = int(coh.loc["CH_1336", "wj"])
    wj_aeg = int(coh.loc["CH_1324", "wj"])
    w_nat = np.load(NATIVE_DIR / "47.00_6.875.npz", allow_pickle=True)
    nat_dates = pd.to_datetime(w_nat["dates"])
    m_n = (nat_dates >= "2017-01-01") & (nat_dates <= "2023-12-31")
    air_pl = w_nat["tmean"][m_n].astype(float)[:n_d] + 0.0065 * (float(w_nat["elevation"]) - 429.0)
    wind_pl = w_nat["wind"][m_n].astype(float)[:n_d]
    sw_ch = wz["sw"][m_1723, wj_thun].astype(float)
    rh_ch = wz["rh"][m_1723, wj_thun].astype(float)
    pz = np.load(OUT / "prectotcorr_266cells_2014_2023.npz", allow_pickle=True)
    pr_ch = pz["pr_mm_d"][m_1723, wj_thun].astype(float)

    def load_fi_met(nm, elev_lake):
        z = np.load(OUT / f"met_{nm}_2014_2023.npz", allow_pickle=True)
        d = pd.to_datetime(z["dates"])
        m = (d >= "2017-01-01") & (d <= "2023-12-31")
        dt_l = -0.0065 * (elev_lake - float(z["elevation"]))
        return (z["air"][m].astype(float) + dt_l, z["wind"][m].astype(float),
                z["sw"][m].astype(float), z["rh"][m].astype(float), z["pr_mm_d"][m].astype(float))

    a_pal, w_pal, s_pal, r_pal, p_pal = load_fi_met("pallasjarvi", 267.0)
    a_paa, w_paa, s_paa, r_paa, p_paa = load_fi_met("paajarvi", 103.0)
    a_lap, w_lap, s_lap, r_lap, p_lap = load_fi_met("lappajarvi", 70.0)

    specs = [
        dict(key="murten", src="eawag", ds="ds1338", name="Lake Murten (CH, ice-free)",
             H=44.0, Hbar=23.3, A0_km2=22.8, lat=46.93, elev=429.0, kd=0.55, fsed=-40.0,
             air=air_pl, wind=wind_pl, sw=sw_ch, rh=rh_ch, pr=pr_ch, yr0=2021, yr1=2023, t0=5.5),
        dict(key="biel", src="eawag", ds="ds1337", name="Lake Biel (CH, ice-free)",
             H=74.0, Hbar=30.0, A0_km2=39.3, lat=47.08, elev=429.0, kd=0.45, fsed=-25.0,
             air=air_pl, wind=wind_pl, sw=sw_ch, rh=rh_ch, pr=pr_ch, yr0=2021, yr1=2023, t0=5.5),
        dict(key="thun", src="eawag", ds="ds1336", name="Lake Thun (CH, ultra-deep)",
             H=207.5, Hbar=87.15, A0_km2=48.3, lat=46.69, elev=558.0, kd=0.28, fsed=-15.0,
             air=wz["air"][m_1723, wj_thun].astype(float), wind=wz["wind"][m_1723, wj_thun].astype(float),
             sw=sw_ch, rh=rh_ch, pr=pr_ch, yr0=2021, yr1=2023, t0=5.5),
        dict(key="aegeri", src="eawag", ds="ds1324", name="Lake Aegeri (CH, sub-alpine)",
             H=77.0, Hbar=18.48, A0_km2=6.82, lat=47.12, elev=723.0, kd=0.30, fsed=-25.0,
             air=wz["air"][m_1723, wj_aeg].astype(float), wind=wz["wind"][m_1723, wj_aeg].astype(float),
             sw=wz["sw"][m_1723, wj_aeg].astype(float), rh=wz["rh"][m_1723, wj_aeg].astype(float),
             pr=pz["pr_mm_d"][m_1723, wj_aeg].astype(float), yr0=2020, yr1=2023, t0=5.0),
        dict(key="pallasjarvi", src="syke", site_id=37657, name="Lake Pallasjarvi (FI, 68.0 N True Arctic)",
             H=36.0, Hbar=8.9, A0_km2=17.3, lat=68.03, elev=267.0, kd=0.45, fsed=-15.0,
             air=a_pal, wind=w_pal, sw=s_pal, rh=r_pal, pr=p_pal, yr0=2019, yr1=2023, t0=3.5),
        dict(key="paajarvi", src="syke", site_id=2100, name="Lake Paajarvi (FI, 61.1 N Cold-Boreal)",
             H=78.9, Hbar=14.8, A0_km2=13.4, lat=61.06, elev=103.0, kd=0.80, fsed=-15.0,
             air=a_paa, wind=w_paa, sw=s_paa, rh=r_paa, pr=p_paa, yr0=2019, yr1=2023, t0=3.5),
        dict(key="lappajarvi", src="syke", site_id=4996, name="Lake Lappajarvi (FI, 63.1 N Cold-Boreal)",
             H=35.3, Hbar=6.9, A0_km2=145.5, lat=63.10, elev=70.0, kd=0.90, fsed=-20.0,
             air=a_lap, wind=w_lap, sw=s_lap, rh=r_lap, pr=p_lap, yr0=2019, yr1=2023, t0=3.5),
    ]

    n_l = len(specs)
    H_v = np.array([s["H"] for s in specs])
    Hb_v = np.array([s["Hbar"] for s in specs])
    A0_v = np.array([s["A0_km2"] * 1e6 for s in specs])
    kd_v = np.array([s["kd"] for s in specs])
    fs_v = np.array([abs(s["fsed"]) * 0.032 for s in specs])
    t0_v = np.array([s["t0"] for s in specs])
    pk_v = np.array([101.325 * (1.0 - 2.25577e-5 * max(s["elev"], 0.0)) ** 5.25588 for s in specs])
    tas_1 = np.column_stack([s["air"] for s in specs])
    wind_1 = np.column_stack([s["wind"] for s in specs])
    sw_1 = np.column_stack([s["sw"] for s in specs])
    rh_1 = np.column_stack([s["rh"] for s in specs])
    pr_1 = np.column_stack([s["pr"] for s in specs])
    rlds_1 = np.column_stack([compute_rlds(s["lat"], s["air"], s["sw"], s["rh"], doy_s) for s in specs])
    pk_1 = np.repeat(pk_v[None, :], n_d, axis=0)

    dev = "cuda"
    g3 = so.make_geometry(np.tile(H_v, 3), np.tile(Hb_v, 3), np.tile(A0_v, 3), n=32, device=dev)
    s0_3 = so.make_initial_state(g3, T0=np.tile(t0_v, 3), S0=0.0, O2_0=11.0, T_sed0=np.tile(t0_v + 0.5, 3), ice0=0.0, snow0=0.0)
    oxy_3 = dict(
        f_sed20=np.tile(fs_v, 3),
        r_w20=np.concatenate([np.full(n_l, 0.02), np.zeros(n_l), np.zeros(n_l)]),
        p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True, reaer_scale=1.0, wind_scale=1.0,
    )
    f_3 = dict(
        tas=np.tile(tas_1, (1, 3)), sfcwind=np.tile(wind_1, (1, 3)), rsds=np.tile(sw_1, (1, 3)),
        rlds=np.tile(rlds_1, (1, 3)), hurs=np.tile(rh_1, (1, 3)),
        pr=np.hstack([np.zeros_like(pr_1), np.zeros_like(pr_1), pr_1]),
        ps_elev_kPa=np.tile(pk_1, (1, 3)),
    )
    print(f"[TWIN CTD v4] Running 7 lakes x 3 GeoGate configs (2017-2023, >=2yr spinup, B=21, {n_d} d) on GPU...", flush=True)
    res_gg3 = so.rollout_daily(g3, s0_3, f_3, np.tile(kd_v, 3), oxy_params=oxy_3, eta_spec="geogate_frozen", substeps=48, record_profiles=True)

    g1 = so.make_geometry(H_v, Hb_v, A0_v, n=32, device=dev)
    s0_1 = so.make_initial_state(g1, T0=t0_v, S0=0.0, O2_0=11.0, T_sed0=t0_v + 0.5, ice0=0.0, snow0=0.0)
    oxy_c0 = dict(f_sed20=fs_v, r_w20=0.0, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True, reaer_scale=1.0, wind_scale=1.0)
    f_1 = dict(tas=tas_1, sfcwind=wind_1, rsds=sw_1, rlds=rlds_1, hurs=rh_1, pr=np.zeros_like(pr_1), ps_elev_kPa=pk_1)
    res_c0 = so.rollout_daily(g1, s0_1, f_1, kd_v, oxy_params=oxy_c0, eta_spec="const_eta0", substeps=48, record_profiles=True)
    z_g_all = g1["z"].cpu().numpy()
    print(f"  GPU twin CTD runs DONE in {time.perf_counter()-t0:.1f}s!", flush=True)

    syke_df = pd.read_parquet(SYKE_PQ)
    syke_df["dt"] = pd.to_datetime(syke_df["Time"], utc=True)
    syke_df["yr"] = syke_df["dt"].dt.year
    syke_df["date_str"] = syke_df["dt"].dt.strftime("%Y-%m-%d")
    syke_df["depth"] = pd.to_numeric(syke_df["SampleDepth_m"], errors="coerce")
    syke_df["val"] = pd.to_numeric(syke_df["Value"], errors="coerce")
    syke_df = syke_df.dropna(subset=["depth", "val"])

    save_npz = {}
    summary_rows = []
    for j, sp in enumerate(specs):
        if sp["src"] == "eawag":
            files = sorted(glob.glob(str(EAWAG_DIR / f"{sp['ds']}_*.nc")))
            dsets = [xr.open_dataset(f)[["Temp", "O2mgL"]] for f in files if "Temp" in xr.open_dataset(f) and "O2mgL" in xr.open_dataset(f)]
            comb = xr.concat(dsets, dim="time").sortby("time")
            tv = pd.to_datetime(comb["time"].values)
            obs_sub = comb.isel(time=(tv.year >= sp["yr0"]) & (tv.year <= sp["yr1"]))
            obs_dates = pd.to_datetime(obs_sub["time"].values)
            obs_z = obs_sub["depth"].values.astype(float)
            T_obs = obs_sub["Temp"].transpose("time", "depth").values.astype(float)
            O_obs = np.clip(obs_sub["O2mgL"].transpose("time", "depth").values.astype(float), 0.0, 25.0)
            z_eval = np.linspace(1.0, min(sp["H"] - 1.5, float(np.nanmax(obs_z)) - 1.0), 40)
            T_obs_g = np.full((len(obs_dates), len(z_eval)), np.nan)
            O_obs_g = np.full((len(obs_dates), len(z_eval)), np.nan)
            for ti in range(len(obs_dates)):
                vt = np.isfinite(T_obs[ti])
                if vt.sum() >= 5: T_obs_g[ti] = np.interp(z_eval, obs_z[vt], T_obs[ti, vt], left=np.nan, right=np.nan)
                vo = np.isfinite(O_obs[ti])
                if vo.sum() >= 5: O_obs_g[ti] = np.interp(z_eval, obs_z[vo], O_obs[ti, vo], left=np.nan, right=np.nan)
        else:
            z_eval = np.linspace(1.0, sp["H"] - 2.0, 36)
            obs_dates, T_obs_g, O_obs_g = load_syke_lake_casts(syke_df, sp["site_id"], sp["yr0"], sp["yr1"], z_eval)

        s_dates, z_s, T_s_all, O_s_all, ice_ss = run_simstrat_local(
            dts, sp["air"], sp["wind"], sp["sw"], sp["rh"],
            sp["H"], sp["Hbar"], sp["A0_km2"], sp["lat"], sp["elev"], sp["kd"], sp["fsed"], t0_init=sp["t0"]
        )

        def interp_m(m_dates, m_z, m_T, m_O):
            idx = np.clip(np.searchsorted(m_dates.values, obs_dates.values), 0, len(m_dates) - 1)
            Tm = np.empty_like(T_obs_g); Om = np.empty_like(O_obs_g)
            for ti, k in enumerate(idx):
                Tm[ti] = np.interp(z_eval, m_z, m_T[k])
                Om[ti] = np.interp(z_eval, m_z, m_O[k])
            return Tm, Om

        T_gg_rw02, O_gg_rw02 = interp_m(dts, z_g_all[j], res_gg3["T_prof"][:, j, :], res_gg3["O_prof"][:, j, :])
        T_gg_rw00, O_gg_rw00 = interp_m(dts, z_g_all[j], res_gg3["T_prof"][:, n_l + j, :], res_gg3["O_prof"][:, n_l + j, :])
        T_gg_snow, O_gg_snow = interp_m(dts, z_g_all[j], res_gg3["T_prof"][:, 2 * n_l + j, :], res_gg3["O_prof"][:, 2 * n_l + j, :])
        T_c0, O_c0 = interp_m(dts, z_g_all[j], res_c0["T_prof"][:, j, :], res_c0["O_prof"][:, j, :])
        T_ss, O_ss = interp_m(s_dates, z_s, T_s_all, O_s_all)

        mt = np.isfinite(T_obs_g); mo = np.isfinite(O_obs_g)
        rmse = lambda a, b, m: float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))
        bias = lambda a, b, m: float(np.mean(a[m] - b[m]))
        ice_days_nosnow = float(np.mean([np.sum(res_gg3["ice_m"][dts.year == y, n_l + j] >= 0.01) for y in range(sp["yr0"], sp["yr1"] + 1)]))
        ice_days_snow = float(np.mean([np.sum(res_gg3["ice_m"][dts.year == y, 2 * n_l + j] >= 0.01) for y in range(sp["yr0"], sp["yr1"] + 1)]))
        ice_days_ss = float(np.mean([np.sum(ice_ss[s_dates.year == y] >= 0.01) for y in range(sp["yr0"], sp["yr1"] + 1)]))

        row = dict(
            lake_key=sp["key"], lake_name=sp["name"], source=sp["src"],
            n_casts=int(len(obs_dates)), spinup_start="2017-01-01", years=f"{sp['yr0']}-{sp['yr1']}",
            H_m=sp["H"], kd_m1=sp["kd"], fsed_mmol=sp["fsed"],
            ice_days_nosnow=round(ice_days_nosnow, 1), ice_days_snow=round(ice_days_snow, 1), ice_days_ss=round(ice_days_ss, 1),
            T_rmse_gg=round(rmse(T_gg_rw00, T_obs_g, mt), 2),
            T_rmse_gg_snow=round(rmse(T_gg_snow, T_obs_g, mt), 2),
            T_rmse_c0=round(rmse(T_c0, T_obs_g, mt), 2),
            T_rmse_ss=round(rmse(T_ss, T_obs_g, mt), 2),
            O2_rmse_gg_rw02=round(rmse(O_gg_rw02, O_obs_g, mo), 2),
            O2_rmse_gg_rw00=round(rmse(O_gg_rw00, O_obs_g, mo), 2),
            O2_rmse_gg_snow=round(rmse(O_gg_snow, O_obs_g, mo), 2),
            O2_rmse_c0_rw00=round(rmse(O_c0, O_obs_g, mo), 2),
            O2_rmse_ss=round(rmse(O_ss, O_obs_g, mo), 2),
            O2_bias_gg_rw02=round(bias(O_gg_rw02, O_obs_g, mo), 2),
            O2_bias_gg_rw00=round(bias(O_gg_rw00, O_obs_g, mo), 2),
            O2_bias_ss=round(bias(O_ss, O_obs_g, mo), 2),
        )
        summary_rows.append(row)
        print(f"  {sp['key']:11s} ({len(obs_dates):2d} casts, ice GG_snow={ice_days_snow:5.1f}d / SS={ice_days_ss:5.1f}d): "
              f"T[GG={row['T_rmse_gg']:.2f}, Snow={row['T_rmse_gg_snow']:.2f}, C0={row['T_rmse_c0']:.2f}, SS={row['T_rmse_ss']:.2f}] | "
              f"O2[rw02={row['O2_rmse_gg_rw02']:.2f}, rw00={row['O2_rmse_gg_rw00']:.2f}, Snow={row['O2_rmse_gg_snow']:.2f}, C0={row['O2_rmse_c0_rw00']:.2f}, SS={row['O2_rmse_ss']:.2f}]", flush=True)

        p = sp["key"]
        save_npz[f"{p}_dates"] = np.array([str(d.date()) for d in obs_dates])
        save_npz[f"{p}_z"] = z_eval
        save_npz[f"{p}_T_obs"] = T_obs_g.astype(np.float32)
        save_npz[f"{p}_O_obs"] = O_obs_g.astype(np.float32)
        save_npz[f"{p}_T_gg"] = T_gg_rw00.astype(np.float32)
        save_npz[f"{p}_O_gg_rw02"] = O_gg_rw02.astype(np.float32)
        save_npz[f"{p}_O_gg_rw00"] = O_gg_rw00.astype(np.float32)
        save_npz[f"{p}_T_gg_snow"] = T_gg_snow.astype(np.float32)
        save_npz[f"{p}_O_gg_snow"] = O_gg_snow.astype(np.float32)
        save_npz[f"{p}_T_c0"] = T_c0.astype(np.float32)
        save_npz[f"{p}_O_c0"] = O_c0.astype(np.float32)
        save_npz[f"{p}_T_ss"] = T_ss.astype(np.float32)
        save_npz[f"{p}_O_ss"] = O_ss.astype(np.float32)
        save_npz[f"{p}_ice_dates"] = np.array([str(d.date()) for d in dts])
        save_npz[f"{p}_ice_gg_snow"] = res_gg3["ice_m"][:, 2 * n_l + j].astype(np.float32)
        save_npz[f"{p}_ice_ss_dates"] = np.array([str(d.date()) for d in s_dates])
        save_npz[f"{p}_ice_ss"] = ice_ss.astype(np.float32)

    pd.DataFrame(summary_rows).to_csv(DATA / "ng95_ctd_validation_7lakes_summary.csv", index=False)
    np.savez_compressed(DATA / "ng95_ctd_validation_7lakes_arrays.npz", **save_npz)
    print(f"[TWIN CTD 7-LAKE AUDIT v4 DONE in {time.perf_counter()-t0:.1f}s] Saved to data/ng95_ctd_validation_7lakes_*", flush=True)


if __name__ == "__main__":
    main()
