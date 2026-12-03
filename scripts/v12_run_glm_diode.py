"""V12.1 Independent second-model cross-validation of the Seasonal Thermal Diode using
General Lake Model (GLM) v3.0.5 (Lagrangian variable-layer energy-balance architecture
with crest-balanced precipitation for realistic water levels, archived native ice/snow
diagnostics, fixed baseline thermocline boundary, and optional conductive sediment heat)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from v11_simstrat import ASSETS, CACHE, DATA, DATES, DAYS, area_profile, clearsky_sw_wm2, lakes, weather
from v11_run_seasonal_diode import exact

GLM_EXE = Path(os.environ["OXYSTRATA_GLM_EXE"]) if "OXYSTRATA_GLM_EXE" in os.environ else (ASSETS / "glm_305/glm.exe")
ISO_YEARS = [2017, 2019, 2021]
RAIN_RATE_M_D = 0.0040  # Compensates evaporative drawdown at natural crest overflow (T > 0 °C)
SNOW_RATE_M_D = 0.0015  # Cold-season snow mass balance (T <= 0 °C)
WIND_2M_TO_10M = 1.25   # Neutral logarithmic wind profile scaling from NASA POWER 2 m to GLM 10 m


def compute_lw_in(lat, t, sw, rh):
    doy_f = (np.arange(len(t)) % 365.25) + 1.0
    ics = clearsky_sw_wm2(lat, doy_f)
    cld = np.clip(1.12 - sw / ics, 0.10, 0.90)
    ea = (rh / 100.0) * 6.112 * np.exp(17.67 * t / (t + 243.5))
    tk = t + 273.15
    eps_eff = np.clip(1.24 * (ea / tk) ** (1.0 / 7.0) * (1.0 - cld) + cld, 0.5, 1.0)
    return eps_eff * 5.670374e-8 * (tk ** 4)


def run_glm(row, met, pulse=None, benthic_mode=0, sed_t_mean=None, fixed_zth_glm=None):
    """Run GLM 3.0.5 over 2014-2023 with crest-balanced water level and native ice diagnostics."""
    t, wind, sw, rh = met
    t = t.copy()
    if pulse is not None:
        doy, amp, target_year = pulse
        mask = (DATES.year == target_year) & (DATES.dayofyear >= doy) & (DATES.dayofyear < doy + 14)
        t = t + amp * mask
    lw = compute_lw_in(row.lat, t, sw, rh)

    area = max(row.hl_area_km2, 0.15) * 1e6 if np.isfinite(row.hl_area_km2) else 1e6
    zmax = float(row.zmax)
    zmean = float(row.hl_depth_avg) if np.isfinite(row.hl_depth_avg) else 0.42 * zmax
    z_down = np.linspace(zmax, 0.0, 12)
    H = zmax - z_down
    A = area_profile(z_down, zmax, area, zmean)
    A[0] = 0.0

    # Crest-balanced precipitation & snowfall so lake depth stays within ~0.5 m of zmax (no depth stretching!)
    rain = np.where(t > 0.0, RAIN_RATE_M_D, 0.0)
    snow = np.where(t <= 0.0, SNOW_RATE_M_D, 0.0)

    t_sed_deep = float(np.clip(sed_t_mean if sed_t_mean is not None else 5.0, 4.0, 10.0))
    sed_block = ""
    if benthic_mode == 1:
        sed_block = f"""&sediment
   sed_heat_Ksoil = 1.2
   sed_temp_depth = 0.2
   sed_temp_mean = {t_sed_deep:.2f}, {t_sed_deep + 2.0:.2f}
   sed_temp_amplitude = 0.5, 2.5
   sed_temp_peak_doy = 240, 220
   benthic_mode = 1
   n_zones = 2
   zone_heights = {0.5 * zmax:.2f}, {zmax:.2f}
/
"""

    with tempfile.TemporaryDirectory(dir=CACHE, ignore_cleanup_errors=True) as d:
        dp = Path(d)
        (dp / "output").mkdir()
        pd.DataFrame({
            "Time": DATES.strftime("%Y-%m-%d"),
            "AirTemp": np.round(t, 3),
            "ShortWave": np.round(sw, 2),
            "LongWave": np.round(lw, 2),
            "RelHum": np.round(rh, 2),
            "WindSpeed": np.round(wind * WIND_2M_TO_10M, 3),
            "Rain": rain,
            "Snow": snow,
        }).to_csv(dp / "met.csv", index=False)

        nml = f"""&glm_setup
   sim_name = '{row.lake_id}'
   max_layers = 500
   min_layer_vol = 0.1
   min_layer_thick = 0.15
   max_layer_thick = 2.0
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
   lake_name = '{row.lake_id}'
   latitude = {row.lat:.4f}
   longitude = {row.lon:.4f}
   bsn_len = {np.sqrt(area):.1f}
   bsn_wid = {np.sqrt(area):.1f}
   bsn_vals = {len(H)}
   H = {', '.join(f'{h:.3f}' for h in H)}
   A = {', '.join(f'{a:.1f}' for a in A)}
/
&time
   timefmt = 2
   start = '2014-01-01 00:00:00'
   stop  = '2023-12-31 00:00:00'
   dt = 3600.0
   timezone = 0.0
/
&output
   out_dir = 'output'
   out_fn = 'output'
   nsave = 24
   csv_lake_fname = 'lake'
/
&init_profiles
   lake_depth = {zmax:.3f}
   num_depths = 2
   the_depths = 0.0, {zmax:.3f}
   the_temps  = 3.5, 3.8
   the_sals   = 0.0, 0.0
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
   wind_factor = {row.cal_fwind:.3f}
   ce = 0.0013
   ch = 0.0013
   cd = 0.0013
   time_fmt = 'YYYY-MM-DD'
/
&light
   light_mode = 0
   Kw = {row.kd0:.4f}
/
&snowice
   snow_albedo_factor = 1.0
   snow_rho_max = 500.0
   snow_rho_min = 100.0
/
{sed_block}"""
        (dp / "glm3.nml").write_text(nml, encoding="utf-8")
        proc = subprocess.run([str(GLM_EXE)], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        nc_path = dp / "output/output.nc"
        csv_path = dp / "output/lake.csv"
        if proc.returncode != 0 or not nc_path.is_file() or not csv_path.is_file():
            raise RuntimeError(f"GLM failed on {row.lake_id}: RC={proc.returncode} {proc.stdout[-800:]!r}")

        ds = nc.Dataset(nc_path)
        ns = np.asarray(ds.variables["NS"][:], dtype=int)
        z_raw = np.asarray(ds.variables["z"][:, :, 0, 0], dtype=float)
        t_raw = np.asarray(ds.variables["temp"][:, :, 0, 0], dtype=float)
        time_hrs = np.asarray(ds.variables["time"][:], dtype=float)
        ds.close()
        lc = pd.read_csv(csv_path)

    # Verify exact native time alignment (reject unexplained missing days instead of silently duplicating)
    # GLM writes daily snapshots at 24:00 of each day (time_hrs = 24, 48, ... or 0, 24, ...)
    # Map each record cleanly to integer day offset from 2014-01-01
    day_offsets = np.rint(time_hrs / 24.0).astype(int)
    if (not len(day_offsets) or day_offsets[0] not in (0, 1)
            or not np.allclose(time_hrs, 24 * day_offsets, atol=1e-6, rtol=0)
            or not np.all(np.diff(day_offsets) == 1)):
        raise ValueError(f"Unexpected native GLM time axis for {row.lake_id}")
    if day_offsets[0] == 1:
        day_offsets = day_offsets - 1  # end-of-day convention -> 0-based index for 2014-01-01
    n_eval = len(DAYS)
    # Index lookup for 2015-01-01 (day 365) through 2023-12-30/31
    idx_map = {int(do): i for i, do in enumerate(day_offsets)}
    # Verify evaluation window covers at least 3286 of 3287 days (GLM stops at 00:00 of 2023-12-31)
    eval_offsets = np.arange(365, 365 + n_eval)
    present = [do for do in eval_offsets if int(do) in idx_map]
    if len(present) < n_eval - 1:
        raise RuntimeError(f"GLM {row.lake_id} missing evaluation days: got {len(present)}/{n_eval}")

    # Native ice, snow, and water-level diagnostics from lake.csv (drop day 0 initial header if len == len(DATES)+1)
    lc_dates = pd.to_datetime(lc["time"].str.replace(" 24:00:00", "", regex=False).str.slice(0, 10))
    cols = ["Blue Ice Thickness", "White Ice Thickness", "Snow Thickness", "Lake Level"]
    native = lc.assign(date_norm=lc_dates).set_index("date_norm")[cols]
    if native.index.has_duplicates:
        raise ValueError(f"Duplicate lake diagnostics on {row.lake_id}")
    lc_eval = native.reindex(DAYS)
    if not np.isfinite(lc_eval.to_numpy()).all():
        raise ValueError(f"Incomplete native lake diagnostics on {row.lake_id}")
    ice_total = (lc_eval["Blue Ice Thickness"] + lc_eval["White Ice Thickness"]).to_numpy()
    snow_thick = lc_eval["Snow Thickness"].to_numpy()
    lake_level = lc_eval["Lake Level"].to_numpy()
    valid_lvl = lake_level[np.isfinite(lake_level)]
    level_min, level_max = float(valid_lvl.min()), float(valid_lvl.max())

    # Interpolate on UNSTRETCHED physical depth below actual surface (0..zmax)
    dz = zmax / 96.0
    depth_grid = (np.arange(96) + 0.5) * dz
    temp_grid = np.full((n_eval, 96), np.nan, dtype=float)

    for k, do in enumerate(eval_offsets):
        if int(do) not in idx_map:
            # Only the single final boundary midnight (2023-12-31) may be absent due to stop='2023-12-31 00:00:00'
            assert k == n_eval - 1, f"Unexpected interior missing day offset {do} on {row.lake_id}"
            temp_grid[k] = temp_grid[k - 1]
            continue
        ti = idx_map[int(do)]
        nl = int(ns[ti])
        if nl < 2:
            raise RuntimeError(f"GLM {row.lake_id} collapsed to {nl} layers at day {do}")
        h_top = z_raw[ti, :nl]
        t_lay = t_raw[ti, :nl]
        valid = np.isfinite(h_top) & np.isfinite(t_lay) & (h_top < 1e20) & (t_lay < 1e20)
        h_top, t_lay = h_top[valid], t_lay[valid]
        level = h_top[-1]
        h_bot = np.concatenate(([0.0], h_top[:-1]))
        h_mid = 0.5 * (h_bot + h_top)
        # Physical depth below surface (NO depth stretching!)
        d_mid = np.clip(level - h_mid, 0.0, level)[::-1]
        t_ord = t_lay[::-1]
        temp_grid[k] = interp1d(
            d_mid, t_ord, bounds_error=False, fill_value=(t_ord[0], t_ord[-1])
        )(depth_grid)

    zth_ref = float(row.zth_ref)
    if fixed_zth_glm is not None:
        zth_glm = float(fixed_zth_glm)
    else:
        summer = np.isin(DAYS.month, [6, 7, 8, 9])
        strat = summer & ((temp_grid[:, 0] - temp_grid[:, -1]) >= 2.0)
        zth_glm = (
            float(np.clip(np.median(depth_grid[np.argmin(np.gradient(temp_grid[strat], axis=1), axis=1)]), 2.5, 0.7 * zmax))
            if strat.sum() >= 20 else 0.35 * zmax
        )

    weight = area_profile(depth_grid, zmax, 1.0, zmean)
    hyp_ref = depth_grid > zth_ref
    hyp_glm = depth_grid > zth_glm
    qh = 4.184 * dz * np.sum((temp_grid[:, hyp_ref] - 4.0) * weight[hyp_ref], axis=1)
    qe = 4.184 * dz * np.sum((temp_grid[:, ~hyp_ref] - 4.0) * weight[~hyp_ref], axis=1)
    qh_fixed_glm = 4.184 * dz * np.sum((temp_grid[:, hyp_glm] - 4.0) * weight[hyp_glm], axis=1)
    return dict(
        ts=temp_grid[:, 0], tb=temp_grid[:, -1],
        qh=qh, qe=qe, qt=qh + qe, qh_own=qh_fixed_glm,
        zth_ref=zth_ref, zth_glm=zth_glm,
        ice_total=ice_total, snow_thick=snow_thick,
        level_min=level_min, level_max=level_max,
    )


def extract_glm_metrics(base, pert, doy, target_year):
    t0 = pd.Timestamp(year=target_year, month=1, day=1) + pd.Timedelta(days=int(doy) - 1)
    t_end = t0 + pd.Timedelta(days=13)
    idx_start = int((t0 - DAYS[0]).days)
    idx_end = int((t_end - DAYS[0]).days)
    n_eval = len(DAYS)
    sl_win = slice(idx_start, min(idx_end + 1, n_eval))
    sl_post = slice(idx_end, min(idx_end + 5, n_eval))
    out = {
        "pulse_start_doy": int(doy),
        "glm_base_ice_win_m": float(np.mean(base["ice_total"][sl_win])),
        "glm_base_ice_frac_win": float(np.mean(base["ice_total"][sl_win] > 0.01)),
        "d_qt_post5": float(np.mean(pert["qt"][sl_post] - base["qt"][sl_post])),
        "d_qh_post5": float(np.mean(pert["qh"][sl_post] - base["qh"][sl_post])),
        "level_min_m": pert["level_min"],
        "level_max_m": pert["level_max"],
    }
    for lag in (7, 30, 90, 180, 365):
        il = idx_end + lag
        if il < n_eval:
            out[f"d_qh_{lag}"] = float(pert["qh"][il] - base["qh"][il])
            out[f"d_qh_own_{lag}"] = float(pert["qh_own"][il] - base["qh_own"][il])
            out[f"d_qt_{lag}"] = float(pert["qt"][il] - base["qt"][il])
            out[f"d_tb_{lag}"] = float(pert["tb"][il] - base["tb"][il])
        else:
            out[f"d_qh_{lag}"] = np.nan
            out[f"d_qh_own_{lag}"] = np.nan
            out[f"d_qt_{lag}"] = np.nan
            out[f"d_tb_{lag}"] = np.nan
    sum_mask = (DAYS.year == target_year) & np.isin(DAYS.month, [6, 7, 8, 9])
    out["d_qh_summer"] = float(np.mean(pert["qh"][sum_mask] - base["qh"][sum_mask]))
    out["d_tb_summer"] = float(np.mean(pert["tb"][sum_mask] - base["tb"][sum_mask]))
    return out


def match_glm_storage(row, met, base, doy, target_year, target_mj=25.0, tol=0.25):
    zth_fixed = base["zth_glm"]
    def eval_amp(amp):
        pert = run_glm(row, met, pulse=(doy, amp, target_year), benthic_mode=0, fixed_zth_glm=zth_fixed)
        m = extract_glm_metrics(base, pert, doy, target_year)
        return m["d_qt_post5"], m

    best_amp, best_val, best_m = None, None, None
    def record(amp, val, m):
        nonlocal best_amp, best_val, best_m
        if best_val is None or abs(val - target_mj) < abs(best_val - target_mj):
            best_amp, best_val, best_m = amp, val, m

    low_a = 0.0
    hi_a = None
    for amp in (2.0, 4.0, 8.0, 12.0, 16.0):
        val, m = eval_amp(amp)
        record(amp, val, m)
        if abs(val - target_mj) <= tol:
            return amp, val, True, m
        if val < target_mj:
            low_a = amp
        else:
            hi_a = amp
            break
    if hi_a is not None:
        lo, hi = low_a, hi_a
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            val, m = eval_amp(mid)
            record(mid, val, m)
            if abs(val - target_mj) <= tol:
                return mid, val, True, m
            if val < target_mj:
                lo = mid
            else:
                hi = mid
    return best_amp, best_val, (abs(best_val - target_mj) <= tol), best_m


def cache_fingerprint(row, sched_row) -> str:
    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes())
    h.update(GLM_EXE.read_bytes())
    h.update(Path(row.met).read_bytes())
    h.update(Path(__file__).with_name("v11_simstrat.py").read_bytes())
    h.update(row.to_json(double_precision=15, default_handler=str).encode())
    h.update(sched_row.to_json(double_precision=15).encode())
    h.update(json.dumps({
        "lake_id": str(row.lake_id), "zmax": float(row.zmax), "kd0": float(row.kd0),
        "cal_fwind": float(row.cal_fwind), "zth_ref": float(row.zth_ref),
        "doy_overturn": int(sched_row["doy_overturn"]), "doy_openmix": int(sched_row["doy_openmix"]),
        "doy_onset": int(sched_row["doy_onset"]), "doy_august": int(sched_row["doy_august"]),
        "rain": RAIN_RATE_M_D, "snow": SNOW_RATE_M_D, "wind_scale": WIND_2M_TO_10M,
    }, sort_keys=True).encode())
    return h.hexdigest()[:20]


def process_lake(row, sched_row):
    fp = cache_fingerprint(row, sched_row)
    cache_dir = CACHE / "v12_1_glm_lakes"
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(c if c.isalnum() else "_" for c in row.lake_id)
    ck = cache_dir / f"{safe_id}_{fp}.json"
    if ck.is_file():
        payload = json.loads(ck.read_text(encoding="utf-8"))
        return payload["diag"], payload["rows"]

    met = weather(row)
    base0 = run_glm(row, met, pulse=None, benthic_mode=0)
    zth_glm_fixed = base0["zth_glm"]
    sed_t = float(np.mean(base0["tb"]))
    base1 = run_glm(row, met, pulse=None, benthic_mode=1, sed_t_mean=sed_t, fixed_zth_glm=zth_glm_fixed)

    # Native GLM baseline diagnostics (ice, snow, water level, thermocline)
    doy_ov = int(sched_row["doy_overturn"])
    doy_om = int(sched_row["doy_openmix"])
    doy_on = int(sched_row["doy_onset"])
    doy_au = int(sched_row["doy_august"])
    m_ov = (DAYS.dayofyear >= doy_ov) & (DAYS.dayofyear < doy_ov + 14)
    m_om = (DAYS.dayofyear >= doy_om) & (DAYS.dayofyear < doy_om + 14)
    lake_name = str(row["name"])
    diag_rec = {
        "lake_id": row.lake_id, "name": lake_name, "zmax": float(row.zmax),
        "fallback_geometry": bool(not np.isfinite(row.hl_area_km2) or not np.isfinite(row.hl_depth_avg)),
        "simstrat_has_seasonal_ice": bool(sched_row["has_seasonal_ice"]),
        "glm_ice_days_yr": float(np.sum(base0["ice_total"] > 0.01) / 9.0),
        "glm_max_ice_m": float(np.max(base0["ice_total"])),
        "glm_max_snow_m": float(np.max(base0["snow_thick"])),
        "glm_ov_ice_m": float(np.mean(base0["ice_total"][m_ov])),
        "glm_ov_ice_frac": float(np.mean(base0["ice_total"][m_ov] > 0.01)),
        "glm_om_ice_m": float(np.mean(base0["ice_total"][m_om])),
        "glm_om_ice_frac": float(np.mean(base0["ice_total"][m_om] > 0.01)),
        "glm_level_min_m": base0["level_min"],
        "glm_level_max_m": base0["level_max"],
        "glm_max_drawdown_m": float(row.zmax) - base0["level_min"],
        "zth_ref": base0["zth_ref"],
        "zth_glm_fixed": zth_glm_fixed,
    }

    windows = [("Overturn", doy_ov), ("OpenMix", doy_om), ("Onset", doy_on), ("August", doy_au)]
    rows = []
    # Isolated fixed-forcing (+4 °C x 14 d) across 2017, 2019, 2021
    for yr in ISO_YEARS:
        for wname, wdoy in windows:
            if wname == "OpenMix" and doy_om == doy_ov:
                prev = [r for r in rows if r["protocol"] == "A_isolated_GLM" and r["target_year"] == yr and r["window"] == "Overturn"][0]
                rec = dict(prev)
                rec["window"] = "OpenMix"
                rows.append(rec)
                continue
            pert = run_glm(row, met, pulse=(wdoy, 4.0, yr), benthic_mode=0, fixed_zth_glm=zth_glm_fixed)
            m = extract_glm_metrics(base0, pert, wdoy, yr)
            rows.append({
                "lake_id": row.lake_id, "name": lake_name, "has_seasonal_ice_simstrat": bool(sched_row["has_seasonal_ice"]),
                "protocol": "A_isolated_GLM", "sediment_heat": 0, "target_year": yr, "window": wname,
                "amplitude_C": 4.0, "matched_025": None, "zth_ref": base0["zth_ref"], "zth_glm": zth_glm_fixed, **m,
            })

    # Conductive bottom-sediment heat-exchange sensitivity on 2019 isolated fixed-forcing pulse
    for wname, wdoy in [("OpenMix", doy_om), ("Onset", doy_on), ("August", doy_au)]:
        pert1 = run_glm(row, met, pulse=(wdoy, 4.0, 2019), benthic_mode=1, sed_t_mean=sed_t, fixed_zth_glm=zth_glm_fixed)
        m1 = extract_glm_metrics(base1, pert1, wdoy, 2019)
        rows.append({
            "lake_id": row.lake_id, "name": lake_name, "has_seasonal_ice_simstrat": bool(sched_row["has_seasonal_ice"]),
            "protocol": "A_isolated_GLM_sed", "sediment_heat": 1, "target_year": 2019, "window": wname,
            "amplitude_C": 4.0, "matched_025": None, "zth_ref": base1["zth_ref"], "zth_glm": zth_glm_fixed, **m1,
        })

    # Isolated Protocol B (+25.0 ± 0.25 MJ m^-2) on 2019 for OpenMix, Onset, August
    for wname, wdoy in [("OpenMix", doy_om), ("Onset", doy_on), ("August", doy_au)]:
        amp, val, ok, m = match_glm_storage(row, met, base0, wdoy, 2019)
        rows.append({
            "lake_id": row.lake_id, "name": lake_name, "has_seasonal_ice_simstrat": bool(sched_row["has_seasonal_ice"]),
            "protocol": "B_isolated_GLM", "sediment_heat": 0, "target_year": 2019, "window": wname,
            "amplitude_C": float(amp), "matched_025": bool(ok), "zth_ref": base0["zth_ref"], "zth_glm": zth_glm_fixed, **m,
        })

    ck.write_text(json.dumps({"diag": diag_rec, "rows": rows}), encoding="utf-8")
    return diag_rec, rows


def main():
    df_lakes = lakes(False)
    sched = pd.read_csv(DATA / "v12_simstrat_22lakes_ice_energy_baseline.csv").set_index("lake_id")
    all_diag, all_rows = [], []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(process_lake, row, sched.loc[row.lake_id]): row.lake_id for _, row in df_lakes.iterrows()}
        for fut in as_completed(futs):
            lid = futs[fut]
            d_rec, r_list = fut.result()
            all_diag.append(d_rec)
            all_rows.extend(r_list)
            print(f"[GLM v12.1 DONE] {lid:28s} drawdown={d_rec['glm_max_drawdown_m']:.2f}m ice={d_rec['glm_max_ice_m']:.2f}m ({d_rec['glm_ice_days_yr']:5.1f} d/yr)", flush=True)

    df_diag = pd.DataFrame(all_diag).sort_values("lake_id").reset_index(drop=True)
    df_glm = pd.DataFrame(all_rows).sort_values(["protocol", "target_year", "lake_id", "window"]).reset_index(drop=True)
    df_diag.to_csv(DATA / "v12_glm_22lakes_baseline_diagnostics.csv", index=False)
    df_glm.to_csv(DATA / "v12_glm_22lakes_isolated_pulses.csv", index=False)

    # Side-by-side summary vs Simstrat
    sim_iso = pd.read_csv(DATA / "v12_simstrat_22lakes_isolated_pulses.csv", float_precision="round_trip")
    simA = sim_iso[sim_iso.protocol == "A_isolated"].groupby(["lake_id", "window"], as_index=False)[["d_qh_7", "d_qh_30", "d_qh_90", "d_qh_summer"]].mean()
    glmA = df_glm[df_glm.protocol == "A_isolated_GLM"].groupby(["lake_id", "window"], as_index=False)[["d_qh_7", "d_qh_30", "d_qh_90", "d_qh_own_7", "d_qh_own_30", "d_qh_own_90", "d_qh_summer"]].mean()

    comp = []
    print("\n=== GLM v12.1 (CONSTANT WATER LEVEL + NATIVE ICE + FIXED BASELINE ZTH) HEADLINES ===")
    print(f"Max water-level drawdown across all 22 lakes: {df_diag.glm_max_drawdown_m.max():.3f} m (median {df_diag.glm_max_drawdown_m.median():.3f} m)")
    print(f"GLM lakes forming winter ice (>1 cm): {(df_diag.glm_ice_days_yr >= 5).sum()}/22 (max ice {df_diag.glm_max_ice_m.max():.3f} m)")
    for w1 in ("Overturn", "OpenMix"):
        for lag_col in ["d_qh_7", "d_qh_30", "d_qh_90", "d_qh_summer"]:
            sp = simA.pivot(index="lake_id", columns="window", values=lag_col)
            gp = glmA.pivot(index="lake_id", columns="window", values=lag_col)
            sd = sp[w1] - sp["Onset"]
            gd = gp[w1] - gp["Onset"]
            comp.append({
                "metric": lag_col, "protocol": f"A_isolated_{w1}_minus_Onset", "n": len(sd),
                "simstrat_mean": float(sd.mean()), "simstrat_med": float(sd.median()), "simstrat_pos": int((sd > 0).sum()), "simstrat_p": float(exact(sd.to_numpy())),
                "glm_mean": float(gd.mean()), "glm_med": float(gd.median()), "glm_pos": int((gd > 0).sum()), "glm_p": float(exact(gd.to_numpy())),
                "cross_model_spearman": float(sd.corr(gd, method="spearman")),
                "cross_model_pearson": float(sd.corr(gd, method="pearson")),
            })
            if lag_col in ("d_qh_7", "d_qh_30", "d_qh_90"):
                print(f"  {w1:8s}-Onset {lag_col:8s} | Simstrat: {sd.mean():+6.2f} ({(sd>0).sum()}/22, P={exact(sd.to_numpy()):.2e}) | GLM: {gd.mean():+6.2f} ({(gd>0).sum()}/22, P={exact(gd.to_numpy()):.2e}) | rho={sd.corr(gd, method='spearman'):.3f}")

    # Fixed baseline GLM thermocline sensitivity!
    for w1 in ("Overturn", "OpenMix"):
        gp_own = glmA.pivot(index="lake_id", columns="window", values="d_qh_own_30")
        gd_own = gp_own[w1] - gp_own["Onset"]
        print(f"  GLM FIXED-baseline-zth {w1:8s}-Onset d30: mean={gd_own.mean():+.2f}, med={gd_own.median():+.2f}, pos={(gd_own>0).sum()}/22, P={exact(gd_own.to_numpy()):.3e}")

    # Sediment heat sensitivity on 2019
    g0 = df_glm[(df_glm.protocol == "A_isolated_GLM") & (df_glm.target_year == 2019)].pivot(index="lake_id", columns="window", values="d_qh_30")
    g1 = df_glm[df_glm.protocol == "A_isolated_GLM_sed"].pivot(index="lake_id", columns="window", values="d_qh_30")
    d0 = g0["OpenMix"] - g0["Onset"]
    d1 = g1["OpenMix"] - g1["Onset"]
    print(f"  GLM 2019 sed=0 vs sed=1 d30: sed=0={d0.mean():+.2f} ({(d0>0).sum()}/22, P={exact(d0.to_numpy()):.3e}) | sed=1={d1.mean():+.2f} ({(d1>0).sum()}/22, P={exact(d1.to_numpy()):.3e}) | paired diff P={exact((d1-d0).to_numpy()):.3f}")

    # GLM Protocol B matched (2019)
    glmB = df_glm[df_glm.protocol == "B_isolated_GLM"]
    ok_b = glmB.pivot(index="lake_id", columns="window", values="matched_025")
    ids_b = ok_b.index[ok_b["OpenMix"] & ok_b["Onset"]]
    p30b = glmB.pivot(index="lake_id", columns="window", values="d_qh_30").loc[ids_b]
    d30b = p30b["OpenMix"] - p30b["Onset"]
    print(f"  GLM Protocol B matched OpenMix-Onset (n={len(ids_b)}/22): d30={d30b.mean():+.2f} (med {d30b.median():+.2f}, pos={(d30b>0).sum()}/{len(ids_b)}, P={exact(d30b.to_numpy()):.3e})")
    # Common matched subset between Simstrat & GLM!
    simB = sim_iso[sim_iso.protocol == "B_isolated"]
    ok_sb = simB.pivot(index="lake_id", columns="window", values="matched_025")
    common_ids = ok_b.index[ok_b["OpenMix"] & ok_b["Onset"] & ok_sb["OpenMix"] & ok_sb["Onset"]]
    if len(common_ids) >= 2:
        sd_c = simB.pivot(index="lake_id", columns="window", values="d_qh_30").loc[common_ids]
        gd_c = glmB.pivot(index="lake_id", columns="window", values="d_qh_30").loc[common_ids]
        s_diff = sd_c["OpenMix"] - sd_c["Onset"]
        g_diff = gd_c["OpenMix"] - gd_c["Onset"]
        print(f"  Common matched B subset (n={len(common_ids)}): Simstrat={s_diff.mean():+.2f} (P={exact(s_diff.to_numpy()):.4g}) | GLM={g_diff.mean():+.2f} (P={exact(g_diff.to_numpy()):.4g})")

    comp.append({
        "metric": "d_qh_30", "protocol": "B_isolated_25MJ_OpenMix_minus_Onset", "n": len(ids_b),
        "simstrat_mean": np.nan, "simstrat_med": np.nan, "simstrat_pos": np.nan, "simstrat_p": np.nan,
        "glm_mean": float(d30b.mean()), "glm_med": float(d30b.median()), "glm_pos": int((d30b > 0).sum()), "glm_p": float(exact(d30b.to_numpy())),
        "cross_model_spearman": np.nan, "cross_model_pearson": np.nan,
    })
    pd.DataFrame(comp).to_csv(DATA / "v12_twomodel_diode_comparison.csv", index=False)


if __name__ == "__main__":
    main()
