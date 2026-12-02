"""Offline Simstrat case IO. Case writer adapted from the staged V10 reference."""
import os, json, subprocess, tempfile
from pathlib import Path
from functools import lru_cache
import hashlib
import numpy as np
import pandas as pd

def water_density_kgm3(T):
    # UNESCO / Kell freshwater density (kg/m^3)
    return 999.842594 + 6.793952e-2*T - 9.095290e-3*T**2 + 1.001685e-4*T**3 - 1.120083e-6*T**4 + 6.536332e-9*T**5

def clearsky_sw_wm2(lat_deg, doy_arr):
    lat = np.radians(lat_deg)
    decl = np.radians(23.45 * np.sin(2.0 * np.pi * (284.0 + doy_arr) / 365.0))
    cos_ws = np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0)
    ws = np.arccos(cos_ws)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy_arr / 365.0)
    I0 = 1361.0 * dr / np.pi * (ws * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(ws))
    return np.maximum(0.75 * I0, 10.0)

def area_profile(z_arr, zmax, area_m2, zmean):
    zm_clean = float(np.clip(zmean, 0.28 * zmax, 0.72 * zmax)) if np.isfinite(zmean) else 0.42 * zmax
    p_shape = float(np.clip(zmax / zm_clean - 1.0, 0.4, 2.2))
    return area_m2 * np.maximum(1.0 - np.abs(z_arr) / zmax, 0.015) ** p_shape

def write_simstrat_case(case_dir, lat, elev_m, zmax, area_m2, zmean, kd_val, fsed_oxy, f_wind,
                        time_d, tair, wind, sw, rh, start_d, end_d):
    os.makedirs(os.path.join(case_dir, "AED2_initcond"), exist_ok=True)
    os.makedirs(os.path.join(case_dir, "AED2_inflow"), exist_ok=True)
    os.makedirs(os.path.join(case_dir, "Results"), exist_ok=True)

    zm_clean = float(np.clip(zmean, 0.28 * zmax, 0.72 * zmax)) if np.isfinite(zmean) else 0.42 * zmax
    p_shape = float(np.clip(zmax / zm_clean - 1.0, 0.4, 2.2))
    z_b = np.linspace(0.0, -zmax, 30)
    a_b = area_m2 * np.maximum(1.0 - np.abs(z_b) / zmax, 0.015) ** p_shape
    with open(os.path.join(case_dir, "Bathymetry.dat"), "w") as f:
        f.write("Depth [m]\tArea [m^2]\n")
        f.write(f"1.000\t{area_m2*1.03:.1f}\n")
        for zb, ab in zip(z_b, a_b):
            f.write(f"{zb:.3f}\t{ab:.1f}\n")

    n_grid = int(np.clip(round(zmax / (0.5 if zmax <= 40.0 else 1.0)), 20, 120))
    with open(os.path.join(case_dir, "Grid.dat"), "w") as f:
        f.write(f"Grid\n{n_grid}\n")

    with open(os.path.join(case_dir, "InitialConditions.dat"), "w") as f:
        f.write("z [m]\tu [m/s]\tv [m/s]\tT [degC]\tS [g/kg]\tk [J/kg]\teps [W/kg]\n")
        f.write("0.0\t0.0\t0.0\t3.5\t0.0\t1e-6\t1e-9\n")
        f.write(f"{-zmax:.3f}\t0.0\t0.0\t3.8\t0.0\t1e-6\t1e-9\n")

    with open(os.path.join(case_dir, "Absorption.dat"), "w") as f:
        f.write("Time [d] (1.col)\tz [m] (1.row)\tAbsorption [m-1] (rest)\n1\n-1\t0.00\n")
        f.write(f"{start_d - 1.0:.2f}\t{kd_val:.4f}\n{end_d + 5.0:.2f}\t{kd_val:.4f}\n")

    for fn, hdr in [("Qinp.dat", "Time [d]\tz [m]\tQ [m3/s]"), ("Qout.dat", "Time [d]\tz [m]\tQ [m3/s]"),
                    ("Tinp.dat", "Time [d]\tz [m]\tT [degC]"), ("Sinp.dat", "Time [d]\tz [m]\tS [g/kg]")]:
        with open(os.path.join(case_dir, fn), "w") as f:
            f.write(f"{hdr}\n1\n-1\t0.0\n{start_d-1:.1f}\t0.0\n{end_d+5:.1f}\t0.0\n")

    es = 6.112 * np.exp(17.67 * tair / (tair + 243.5))
    vap = np.clip((rh / 100.0) * es, 0.5, 45.0)
    doy_f = (time_d % 365.25) + 1.0
    ics = clearsky_sw_wm2(lat, doy_f)
    cld = np.clip(1.12 - sw / ics, 0.10, 0.90)
    with open(os.path.join(case_dir, "MeteoForcing.dat"), "w") as f:
        f.write("Time [d]\tu [m/s]\tv [m/s]\tTair [degC]\tsol [W/m2]\tvap [mbar]\tcloud [-]\train [m/hr]\n")
        for td, wv, ta, sv, vp, cl in zip(time_d, wind, tair, sw, vap, cld):
            f.write(f"{td:.4f}\t{wv:.3f}\t0.000\t{ta:.3f}\t{sv:.2f}\t{vp:.3f}\t{cl:.3f}\t0.0000\n")

    with open(os.path.join(case_dir, "aed2.nml"), "w") as f:
        f.write(f"""&aed2_models
   models =
      'aed2_oxygen',
/
&aed2_oxygen
   oxy_initial = 375.0
   Fsed_oxy = {fsed_oxy:.3f}
   Ksed_oxy = 30.0
   theta_sed_oxy = 1.08
   oxy_min = 0.0
   oxy_max = 600.0
/
""")
    with open(os.path.join(case_dir, "AED2_initcond", "OXY_oxy_ini.dat"), "w") as f:
        f.write(f"depth [m], conc. [mmol/m3]\n0\t375.0\n{-zmax:.3f}\t375.0\n")

    p_air = float(1013.25 * (1.0 - 2.25577e-5 * max(elev_m, 0.0)) ** 5.25588)
    par = {
        "Input": {
            "Initial conditions": "InitialConditions.dat",
            "Grid": "Grid.dat",
            "Morphology": "Bathymetry.dat",
            "Forcing": "MeteoForcing.dat",
            "Absorption": "Absorption.dat",
            "Inflow": "Qinp.dat", "Outflow": "Qout.dat",
            "Inflow temperature": "Tinp.dat", "Inflow salinity": "Sinp.dat",
        },
        "Output": {
            "Path": "Results/", "Depths": 1, "Times": 48,
            "OutputDepthReference": "surface", "All": False, "Variables": ["T"],
        },
        "ModelConfig": {
            "MaxLengthInputData": 1000, "CoupleAED2": True, "TurbulenceModel": 1,
            "SplitSeicheParameter": False, "StabilityFunction": 2, "FluxCondition": 1,
            "Forcing": 3, "UserDefinedWaterAlbedo": False, "UseFilteredWind": False,
            "SeicheNormalization": 2, "WindDragModel": 3, "InflowMode": 0,
            "BottomFriction": False, "IceModel": 1, "SnowModel": 1,
        },
        "AED2Config": {
            "AED2ConfigFile": "aed2.nml", "PathAED2initial": "AED2_initcond/",
            "PathAED2inflow": "AED2_inflow/", "ParticleMobility": 0,
            "BioshadeFeedback": 0, "BackgroundExtinction": float(kd_val),
            "BenthicMode": 1, "OutputDiagnosticVars": False,
        },
        "Simulation": {
            "Timestep s": 1800, "Reference year": 2014,
            "Start d": float(start_d), "End d": float(end_d),
            "DisplaySimulation": 0, "Continue from last snapshot": False,
            "Show progress bar": False, "Save text restart": False, "Use text restart": False,
        },
        "ModelParameters": {
            "lat": float(lat), "p_air": round(p_air, 1), "a_seiche": 0.002,
            "a_seiche_w": 0.0, "strat_sumr": 0.0, "q_nn": 1.1, "f_wind": float(f_wind),
            "c10": 1.0, "cd": 0.002, "hgeo": 0.08, "p_sw_water": 1.0, "p_lw": 1.0,
            "p_windf": 1.0, "p_absorb": 1.0, "beta_sol": 0.45, "wat_albedo": 0.09,
            "p_sw_ice": 1.0, "freez_temp": 0.0, "snow_temp": 0.5, "seiche_ini": 0.0,
            "b_ice_ini": 0.0, "w_ice_ini": 0.0, "snow_ini": 0.0,
        },
    }
    with open(os.path.join(case_dir, "sim.par"), "w") as f:
        json.dump(par, f, indent=2)



ROOT = Path(__file__).resolve().parents[1]
ASSETS, DATA = ROOT / "v11_assets", ROOT / "data"
CACHE = ROOT / ".v11_work"
CACHE.mkdir(exist_ok=True)
EXE = Path(os.environ["OXYSTRATA_SIMSTRAT_EXE"]) if "OXYSTRATA_SIMSTRAT_EXE" in os.environ else (ASSETS / "simstrat_win_305.exe")
DATES = pd.date_range("2014-01-01", "2023-12-31", freq="D")
EVAL = DATES.year >= 2015
DAYS = DATES[EVAL]
GAMMAS = [0., .25, .50, .85, 1.38]

def safe(lid):
    return "".join(c if c.isalnum() else "_" for c in lid)

def lakes(unseen=False):
    if not unseen:
        df = pd.read_csv(ASSETS / "pde_22lakes_calibrated_manifest.csv")
        df["met"] = df.lake_id.map(lambda k: ASSETS / "nasa_met_22lakes" / (safe(k)+".json"))
        df["hemisphere"] = "NH"
    else:
        folder = ASSETS / "unseen16_validation"
        df = pd.read_csv(folder/"unseen16_manifest.csv").rename(columns={
            "zmax_m":"zmax", "area_km2":"hl_area_km2", "zmean_m":"hl_depth_avg",
            "elev_m":"elev_eff", "kd_obs":"kd0"})
        df["met"] = df.met_file.map(lambda f: folder / "nasa_met" / f)
        df["zth_ref"] = np.nan
    assert df.lake_id.is_unique and df.met.map(Path.is_file).all()
    return df

def weather(row):
    j = json.loads(Path(row.met).read_text())
    params = j["properties"]["parameter"]
    def variable(key):
        series = pd.Series(params[key]).reindex(DATES.strftime("%Y%m%d")).astype(float)
        series = series.mask(series < -90)
        assert series.notna().mean() > .98, (row.lake_id,key)
        return series.interpolate(limit_direction="both").to_numpy()
    t = variable("T2M")
    if "RH2M" in params:
        rh = variable("RH2M")
    else:
        tmin = variable("T2M_MIN")
        rh = 100*np.exp(17.67*tmin/(243.5+tmin)-17.67*t/(243.5+t))
    unit = j["parameters"]["ALLSKY_SFC_SW_DWN"]["units"]
    factor = {"kW-hr/m^2/day":1000/24,"MJ/m^2/day":1e6/86400,"W/m^2":1}[unit]
    t -= .0065*(row.elev_eff-j["geometry"]["coordinates"][2])
    return t, variable("WS2M").clip(.3,25), (factor*variable("ALLSKY_SFC_SW_DWN")).clip(0,450), rh.clip(10,99)

def model(row, met, fw, fs, kd, pulse=None):
    t,wind,sw,rh = met
    if pulse:
        doy,amp = pulse
        t = t + amp*(EVAL & (DATES.dayofyear>=doy) & (DATES.dayofyear<doy+14))
    area = max(row.hl_area_km2,.15)*1e6 if np.isfinite(row.hl_area_km2) else 1e6
    with tempfile.TemporaryDirectory(dir=CACHE) as d:
        write_simstrat_case(d,row.lat,row.elev_eff,row.zmax,area,row.hl_depth_avg,kd,fs,fw,
                            np.arange(len(t)),t,wind,sw,rh,0,len(t)-1)
        run = subprocess.run([str(EXE),"sim.par"],cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=900)
        out = Path(d)/"Results"
        if run.returncode or not (out/"OXY_oxy_out.dat").exists():
            raise RuntimeError(f"{row.lake_id}: {list(out.glob('*'))} {run.stdout[-2600:]!r}")
        temp = pd.read_csv(out/"T_out.dat",index_col=0)
        oxy = pd.read_csv(out/"OXY_oxy_out.dat",index_col=0)
    assert temp.index.equals(oxy.index) and temp.columns.equals(oxy.columns)
    ti = np.rint(temp.index).astype(int)
    mask = (ti>=365) & (ti<len(DATES))
    assert np.array_equal(ti[mask],np.flatnonzero(EVAL)), (ti[:3],ti[-3:])
    depths = abs(temp.columns.astype(float).to_numpy())
    valid = (depths<=row.zmax+.05) & temp.notna().all(axis=0).to_numpy() & oxy.notna().all(axis=0).to_numpy()
    ind = np.flatnonzero(valid)[np.argsort(depths[valid])]
    assert len(ind)>=5
    z = depths[ind]
    def field(df):
        return df.to_numpy()[mask][:,ind]
    return z,field(temp),field(oxy)*.032

def interpolate(z,field,target):
    from scipy.interpolate import interp1d
    return interp1d(z,field,axis=1,bounds_error=False,fill_value=(field[:,0],field[:,-1]))(target)

def daily(row, fields, thermocline=None):
    z,t,o = fields
    # Integrate on 96 midpoint cells; layer thicknesses sum exactly to maximum depth.
    dz = row.zmax/96
    depth = (np.arange(96)+.5)*dz
    temp = interpolate(z,t,depth)
    oxy = interpolate(z,o,depth)
    summer = np.isin(DAYS.month,range(1,5) if row.hemisphere=="SH" else range(6,10))
    if thermocline is None:
        thermocline = row.zth_ref
    if not np.isfinite(thermocline):
        strat = summer & ((t[:,0]-t[:,-1])>=2)
        thermocline = np.clip(np.median(depth[np.argmin(np.gradient(temp[strat],axis=1),axis=1)]),2.5,.7*row.zmax) if strat.sum()>=20 else .35*row.zmax
    hyp = depth>thermocline
    weight = area_profile(depth,row.zmax,1.,row.hl_depth_avg)
    def heat(mask):
        return 4.184*dz*np.sum((temp[:,mask]-4)*weight[mask],axis=1)
    h17 = ((temp<17)&(oxy>3)).sum(axis=1)*dz
    qh,qe = heat(hyp),heat(~hyp)
    return dict(ts=t[:,0],tb=t[:,-1],ob=o[:,-1],h17=h17,c17=(h17<1).astype(float),
                zt17=(temp>=17).sum(axis=1)*dz,zo3=(oxy>3).sum(axis=1)*dz,
                avd1=100*np.sum((oxy[:,hyp]<1)*weight[hyp],axis=1)/weight[hyp].sum(),
                qh=qh,qe=qe,qt=qh+qe,profile=interpolate(z,t,np.linspace(0,row.zmax,25)),
                summer=summer,zth=thermocline)

def seasonal_means(day):
    mask = day["summer"]
    out = {k: np.mean(day[k][mask]) for k in ("ts","tb","ob","h17","zt17","zo3")}
    for k in ("c17","avd1"):
        out[k] = day[k][mask].sum()/len(np.unique(DAYS.year))
    return out

def save(df, name):
    dst = DATA / ("v11_"+name+".csv")
    temp = dst.with_suffix(".tmp")
    df.to_csv(temp,index=False)
    temp.replace(dst)


@lru_cache(maxsize=2)
def experiment_cache(suite):
    """Scope reusable checkpoints to the exact executable, inputs and analysis code."""
    driver={"gamma":"v11_run_gamma_star_and_unseen16.py","pulse":"v11_run_seasonal_diode.py"}[suite]
    paths=[Path(__file__).resolve(),ROOT/"scripts"/driver,EXE,ASSETS/"pde_22lakes_calibrated_manifest.csv",
           *(ASSETS/"nasa_met_22lakes").glob("*.json")]
    if suite=="gamma":
        paths.extend([DATA/"v6_pde_22lakes_earth_system.csv",DATA/"v10_pde_22lakes_gamma_star_law.csv",
                      ASSETS/"unseen16_validation/unseen16_manifest.csv",
                      *(ASSETS/"unseen16_validation/nasa_met").glob("*.json")])
    digest=hashlib.sha256()
    for path in sorted(paths):
        try:
            label = path.relative_to(ROOT).as_posix()
        except ValueError:
            label = path.name
        digest.update(label.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    dst=CACHE/(suite+"_"+digest.hexdigest()[:24])
    dst.mkdir(exist_ok=True)
    return dst
