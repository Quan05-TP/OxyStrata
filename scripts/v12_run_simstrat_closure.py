"""V12.2 Simstrat independent enthalpy-budget closure, achieved ice-free post-breakup audit,
isolated single-year pulse decay, and realized vs prescribed sediment oxygen flux decomposition."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import pandas as pd

from v11_simstrat import (
    CACHE,
    DATA,
    DATES,
    DAYS,
    EVAL,
    EXE,
    GAMMAS,
    daily,
    lakes,
    weather,
    write_simstrat_case,
)
from v11_run_seasonal_diode import exact

DIAG_VARS = ["T", "TotalIceH", "BlackIceH", "WhiteIceH", "SnowH", "HA", "HW", "HK", "HV", "Rad0", "NN"]
ISO_YEARS = [2017, 2019, 2021]
RHO_ICE = 917.0       # kg m^-3
LF_ICE = 3.34e5       # J kg^-1 -> RHO_ICE * LF_ICE / 1e6 = 306.278 MJ m^-3
K_SED_OXY_MGL = 30.0 * 0.032  # 30 mmol m^-3 -> 0.96 mg L^-1
THETA_SED_OXY = 1.08


def run_simstrat_full(row, met, fw, fs, kd, pulse=None, end_idx=None):
    """Run Simstrat v3.05 + AED2 with full ice, native surface heat fluxes, N^2, and realized SOD.

    pulse: None, or tuple (doy, amp, target_year[, dur_days]) where dur_days defaults to 14.
    """
    t, wind, sw, rh = met
    t = t.copy()
    if pulse is not None:
        if len(pulse) == 4:
            doy, amp, target_year, dur = pulse
        else:
            doy, amp, target_year = pulse
            dur = 14
        if target_year is None:
            mask = EVAL & (DATES.dayofyear >= doy) & (DATES.dayofyear < doy + dur)
        else:
            mask = (DATES.year == target_year) & (DATES.dayofyear >= doy) & (DATES.dayofyear < doy + dur)
        t = t + amp * mask
    n_days = len(t) if end_idx is None else int(end_idx)
    area = max(row.hl_area_km2, 0.15) * 1e6 if np.isfinite(row.hl_area_km2) else 1e6
    with tempfile.TemporaryDirectory(dir=CACHE, ignore_cleanup_errors=True) as d:
        write_simstrat_case(
            d, row.lat, row.elev_eff, row.zmax, area, row.hl_depth_avg,
            kd, fs, fw, np.arange(n_days), t[:n_days], wind[:n_days], sw[:n_days], rh[:n_days], 0, n_days - 1,
        )
        par_path = Path(d) / "sim.par"
        cfg = json.loads(par_path.read_text())
        cfg["Output"]["Variables"] = DIAG_VARS
        cfg["AED2Config"]["OutputDiagnosticVars"] = True
        par_path.write_text(json.dumps(cfg, indent=2))
        proc = subprocess.run([str(EXE), "sim.par"], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
        out = Path(d) / "Results"
        if proc.returncode or not (out / "OXY_oxy_out.dat").exists():
            raise RuntimeError(f"{row.lake_id}: RC={proc.returncode} {proc.stdout[-1200:]!r}")

        temp = pd.read_csv(out / "T_out.dat", index_col=0)
        oxy = pd.read_csv(out / "OXY_oxy_out.dat", index_col=0)
        nn = pd.read_csv(out / "NN_out.dat", index_col=0)

        def read_1d(fname, col_idx=-1):
            df1 = pd.read_csv(out / fname, index_col=0)
            ti = np.rint(df1.index).astype(int)
            m = (ti >= 365) & (ti < n_days)
            return df1.iloc[:, col_idx].to_numpy(dtype=float)[m], str(df1.columns[col_idx])

        # In Simstrat-AED2, OXY_sed_oxy_out.dat outputs depth-grid columns ascending from deepest (-zmax) to surface (0);
        # column 0 is deepest benthic cell and column -1 is surface cell. Inspect non-zero benthic flux cleanly!
        sed_df = pd.read_csv(out / "OXY_sed_oxy_out.dat", index_col=0)
        ti_s = np.rint(sed_df.index).astype(int)
        ms = (ti_s >= 365) & (ti_s < n_days)
        sed_mat = sed_df.to_numpy(dtype=float)[ms]
        # Verify whether OXY_sed_oxy is 1D scalar or depth-profile (area-weighted benthic flux)
        if sed_mat.shape[1] == 1:
            oxy_sed_arr = sed_mat[:, 0]
            sed_col_desc = f"scalar_col:{sed_df.columns[0]}"
        else:
            # Take column with largest |mean| (or report deepest vs last explicitly)
            col_means = np.nanmean(np.abs(sed_mat), axis=0)
            best_c = int(np.argmax(col_means))
            oxy_sed_arr = sed_mat[:, best_c]
            sed_col_desc = f"col_{best_c}_of_{sed_mat.shape[1]}:{sed_df.columns[best_c]}"

        diag = {
            "ice_total": read_1d("TotalIceH_out.dat")[0],
            "ice_black": read_1d("BlackIceH_out.dat")[0],
            "ice_white": read_1d("WhiteIceH_out.dat")[0],
            "snow": read_1d("SnowH_out.dat")[0],
            "ha": read_1d("HA_out.dat")[0],
            "hw": read_1d("HW_out.dat")[0],
            "hk": read_1d("HK_out.dat")[0],
            "hv": read_1d("HV_out.dat")[0],
            "rad0": read_1d("Rad0_out.dat")[0],
            "oxy_sed": oxy_sed_arr,
            "oxy_sed_col": sed_col_desc,
            "oxy_atm": read_1d("OXY_atm_oxy_flux_out.dat")[0],
        }
        diag["q_net_sum"] = diag["ha"] + diag["hw"] + diag["hk"] + diag["hv"] + diag["rad0"]

    ti = np.rint(temp.index).astype(int)
    mask = (ti >= 365) & (ti < n_days)
    depths = np.abs(temp.columns.astype(float).to_numpy())
    valid = (depths <= row.zmax + 0.05) & temp.notna().all(axis=0).to_numpy() & oxy.notna().all(axis=0).to_numpy()
    ind = np.flatnonzero(valid)[np.argsort(depths[valid])]
    z = depths[ind]
    t_arr = temp.to_numpy()[mask][:, ind]
    o_arr = oxy.to_numpy()[mask][:, ind] * 0.032

    nn_vals = nn.to_numpy()[mask]
    diag["nn_max"] = np.nanmax(nn_vals, axis=1)
    diag["nn_mean"] = np.nanmean(nn_vals, axis=1)
    return (z, t_arr, o_arr), diag


def water_density(T):
    return 999.842594 + 6.793952e-2*T - 9.095290e-3*T**2 + 1.001685e-4*T**3 - 1.120083e-6*T**4 + 6.536332e-9*T**5


def classify_ice_window(ice_slice):
    n_iced = int(np.sum(ice_slice > 0.01))
    n_tot = int(len(ice_slice))
    if n_iced == 0:
        cls = "ice_free"
    elif n_iced == n_tot:
        cls = "full_ice"
    else:
        cls = "partial_ice"
    return n_iced, cls


def extract_isolated_metrics(base_day, base_diag, pert_day, pert_diag, doy, target_year, dur=14):
    """Compute post-pulse heat storage, native flux components, independent enthalpy residual, ice class, and lags."""
    t0 = pd.Timestamp(year=target_year, month=1, day=1) + pd.Timedelta(days=int(doy) - 1)
    t_end = t0 + pd.Timedelta(days=dur - 1)
    idx_start = int((t0 - DAYS[0]).days)
    idx_end = int((t_end - DAYS[0]).days)
    n_eval = len(DAYS)

    sl_win = slice(idx_start, min(idx_end + 1, n_eval))
    sl_post = slice(idx_end, min(idx_end + 5, n_eval))

    base_ice_win = base_diag["ice_total"][sl_win]
    n_iced, ice_cls = classify_ice_window(base_ice_win)

    # Independent enthalpy-vs-flux budget over the pulse window [idx_start..idx_end]
    # Integrated net water-column surface flux anomaly (MJ m^-2)
    d_qnet_daily = pert_diag["q_net_sum"][sl_win] - base_diag["q_net_sum"][sl_win]
    d_flux_int_mj = float(np.sum(d_qnet_daily) * 86400.0 / 1e6)
    # Independent change in water-column thermal enthalpy from T_out.dat (MJ m^-2)
    idx_pre = max(idx_start - 1, 0)
    d_ew_mj = float((pert_day["qt"][idx_end] - base_day["qt"][idx_end]) - (pert_day["qt"][idx_pre] - base_day["qt"][idx_pre]))
    # Independent change in ice latent heat storage from TotalIceH_out.dat (MJ m^-2, negative ice change = melt absorption)
    d_hice_end = float(pert_diag["ice_total"][idx_end] - base_diag["ice_total"][idx_end])
    d_hice_pre = float(pert_diag["ice_total"][idx_pre] - base_diag["ice_total"][idx_pre])
    d_eice_mj = float(-(d_hice_end - d_hice_pre) * (RHO_ICE * LF_ICE / 1e6))
    # Independent closure residual: integrated surface water flux minus water-column enthalpy change
    # (note: Simstrat's HA/HW/HK/HV/Rad0 are water-interface fluxes; under ice Rad0 penetrates to water while melt occurs at ice interfaces)
    water_closure_resid_mj = float(d_flux_int_mj - d_ew_mj)
    total_closure_resid_mj = float(d_flux_int_mj - (d_ew_mj + d_eice_mj))

    out = {
        "pulse_start_doy": int(doy),
        "pulse_end_doy": int(doy) + dur - 1,
        "pulse_dur_d": int(dur),
        "base_ice_win_m": float(np.mean(base_ice_win)),
        "base_ice_frac_win": float(np.mean(base_ice_win > 0.01)),
        "ice_days_in_win": n_iced,
        "win_ice_class": ice_cls,
        "d_ice_win_m": float(np.mean(pert_diag["ice_total"][sl_win] - base_ice_win)),
        "base_qnet_win_wm2": float(np.mean(base_diag["q_net_sum"][sl_win])),
        "d_qnet_win_wm2": float(np.mean(d_qnet_daily)),
        "d_ha_win_wm2": float(np.mean(pert_diag["ha"][sl_win] - base_diag["ha"][sl_win])),
        "d_hw_win_wm2": float(np.mean(pert_diag["hw"][sl_win] - base_diag["hw"][sl_win])),
        "d_hk_win_wm2": float(np.mean(pert_diag["hk"][sl_win] - base_diag["hk"][sl_win])),
        "d_hv_win_wm2": float(np.mean(pert_diag["hv"][sl_win] - base_diag["hv"][sl_win])),
        "d_rad0_win_wm2": float(np.mean(pert_diag["rad0"][sl_win] - base_diag["rad0"][sl_win])),
        "d_flux_int_mj": d_flux_int_mj,
        "d_ew_mj": d_ew_mj,
        "d_eice_mj": d_eice_mj,
        "water_closure_resid_mj": water_closure_resid_mj,
        "total_closure_resid_mj": total_closure_resid_mj,
        "d_qt_post5": float(np.mean(pert_day["qt"][sl_post] - base_day["qt"][sl_post])),
        "d_qh_post5": float(np.mean(pert_day["qh"][sl_post] - base_day["qh"][sl_post])),
        "d_qe_post5": float(np.mean(pert_day["qe"][sl_post] - base_day["qe"][sl_post])),
    }

    for lag in (7, 30, 90, 180, 365):
        il = idx_end + lag
        if il < n_eval:
            out[f"d_qh_{lag}"] = float(pert_day["qh"][il] - base_day["qh"][il])
            out[f"d_qt_{lag}"] = float(pert_day["qt"][il] - base_day["qt"][il])
            out[f"d_tb_{lag}"] = float(pert_day["tb"][il] - base_day["tb"][il])
            out[f"d_ob_{lag}"] = float(pert_day["ob"][il] - base_day["ob"][il])
            out[f"d_h17_{lag}"] = float(pert_day["h17"][il] - base_day["h17"][il])
            sl_cum = slice(idx_end + 1, il + 1)
            out[f"d_avd_{lag}"] = float(np.sum(pert_day["avd1"][sl_cum] - base_day["avd1"][sl_cum]))
            out[f"d_sed_oxy_{lag}"] = float(np.mean(pert_diag["oxy_sed"][sl_cum] - base_diag["oxy_sed"][sl_cum]))
        else:
            for pfx in ("d_qh", "d_qt", "d_tb", "d_ob", "d_h17", "d_avd", "d_sed_oxy"):
                out[f"{pfx}_{lag}"] = np.nan

    sum_mask = (DAYS.year == target_year) & np.isin(DAYS.month, [6, 7, 8, 9])
    out["d_qh_summer"] = float(np.mean(pert_day["qh"][sum_mask] - base_day["qh"][sum_mask]))
    out["d_tb_summer"] = float(np.mean(pert_day["tb"][sum_mask] - base_day["tb"][sum_mask]))
    out["d_ob_summer"] = float(np.mean(pert_day["ob"][sum_mask] - base_day["ob"][sum_mask]))
    out["d_h17_summer"] = float(np.mean(pert_day["h17"][sum_mask] - base_day["h17"][sum_mask]))
    out["d_avd_summer"] = float(np.sum(pert_day["avd1"][sum_mask] - base_day["avd1"][sum_mask]))
    out["d_sed_oxy_summer"] = float(np.mean(pert_diag["oxy_sed"][sum_mask] - base_diag["oxy_sed"][sum_mask]))
    return out


def match_isolated_storage(row, met, base_day, base_diag, doy, target_year, target_mj=25.0, tol=0.25):
    """Coarse bracket (2,4,8,12,16 °C) + 7 bisections to match 5-day post-pulse retained column heat."""
    def eval_amp(amp):
        fields, diag = run_simstrat_full(row, met, row.cal_fwind, row.cal_fsed, row.kd0, pulse=(doy, amp, target_year))
        pday = daily(row, fields, base_day["zth"])
        m = extract_isolated_metrics(base_day, base_diag, pday, diag, doy, target_year)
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


def achieved_year_windows(base_day, base_diag, target_year):
    """Detect actual lake-year ice-off DOY and actual lake-year stratification onset DOY."""
    m_yr = (DAYS.year == target_year) & (DAYS.dayofyear <= 210)
    doys = DAYS.dayofyear[m_yr]
    ice_yr = base_diag["ice_total"][m_yr]
    ts_yr = base_day["ts"][m_yr]
    tb_yr = base_day["tb"][m_yr]
    drho_yr = water_density(tb_yr) - water_density(ts_yr)

    iced = doys[ice_yr > 0.01]
    had_ice = len(iced) >= 5
    ice_off = int(iced[-1]) + 1 if had_ice else 1

    # First day >= max(ice_off, 1) with actual stratification onset (drho >= 0.10 and ts-tb >= 1.5)
    strat_mask = (doys >= ice_off) & (drho_yr >= 0.10) & ((ts_yr - tb_yr) >= 1.5)
    onset_yr = int(doys[strat_mask][0]) if np.any(strat_mask) else -1
    icefree_gap = (onset_yr - ice_off) if onset_yr > 0 else -1
    return dict(had_ice=had_ice, ice_off_yr=ice_off, onset_yr=onset_yr, icefree_gap_d=icefree_gap)


def process_lake(row, v11_sched):
    met = weather(row)
    b_fields, b_diag = run_simstrat_full(row, met, row.cal_fwind, row.cal_fsed, row.kd0, pulse=None)
    b_day = daily(row, b_fields, row.zth_ref)

    sub = v11_sched[v11_sched.lake_id == row.lake_id].set_index("window")
    doy_ov = int(sub.loc["Overturn", "start_doy"])
    doy_on = int(sub.loc["Onset", "start_doy"])
    doy_au = int(sub.loc["August", "start_doy"])

    ice = b_diag["ice_total"]
    ice_days_per_yr = float(np.sum(ice > 0.01) / 9.0)
    max_ice_m = float(np.max(ice))
    max_snow_m = float(np.max(b_diag["snow"]))

    ice_off_doys = []
    for yr in range(2015, 2024):
        m_yr = (DAYS.year == yr) & (DAYS.dayofyear <= 180)
        ice_yr = ice[m_yr]
        doys_yr = DAYS.dayofyear[m_yr]
        iced = doys_yr[ice_yr > 0.01]
        if len(iced) >= 5:
            ice_off_doys.append(int(iced[-1]) + 1)

    has_seasonal_ice = len(ice_off_doys) >= 5
    med_ice_off_doy = int(np.median(ice_off_doys)) if has_seasonal_ice else -1

    if has_seasonal_ice:
        doy_open = max(min(med_ice_off_doy + 1, doy_on - 14), 1)
    else:
        doy_open = doy_ov

    def win_stats(doy):
        m = (DAYS.dayofyear >= doy) & (DAYS.dayofyear < doy + 14)
        rho_s = water_density(b_day["ts"][m])
        rho_b = water_density(b_day["tb"][m])
        # Independent baseline window enthalpy budget averaged across 9 eval years (2015-2023)
        flux_ints, dew_list, deice_list = [], [], []
        for yr in range(2015, 2024):
            t0 = pd.Timestamp(year=yr, month=1, day=1) + pd.Timedelta(days=int(doy) - 1)
            i0 = int((t0 - DAYS[0]).days)
            i1 = min(i0 + 13, len(DAYS) - 1)
            ip = max(i0 - 1, 0)
            flux_ints.append(float(np.sum(b_diag["q_net_sum"][i0 : i1 + 1]) * 86400.0 / 1e6))
            dew_list.append(float(b_day["qt"][i1] - b_day["qt"][ip]))
            deice_list.append(float(-(ice[i1] - ice[ip]) * (RHO_ICE * LF_ICE / 1e6)))
        return dict(
            ice_m=float(np.mean(ice[m])),
            ice_frac=float(np.mean(ice[m] > 0.01)),
            snow_m=float(np.mean(b_diag["snow"][m])),
            qnet=float(np.mean(b_diag["q_net_sum"][m])),
            ha=float(np.mean(b_diag["ha"][m])),
            hw=float(np.mean(b_diag["hw"][m])),
            hk=float(np.mean(b_diag["hk"][m])),
            hv=float(np.mean(b_diag["hv"][m])),
            rad0=float(np.mean(b_diag["rad0"][m])),
            flux_int_mj=float(np.mean(flux_ints)),
            ew_change_mj=float(np.mean(dew_list)),
            eice_change_mj=float(np.mean(deice_list)),
            water_resid_mj=float(np.mean(np.array(flux_ints) - np.array(dew_list))),
            drho=float(np.mean(np.abs(rho_b - rho_s))),
            nn_max=float(np.median(b_diag["nn_max"][m])),
        )

    ws_ov = win_stats(doy_ov)
    ws_om = win_stats(doy_open)
    ws_on = win_stats(doy_on)

    sum_mask = b_day["summer"]
    base_sed_summer = float(np.mean(b_diag["oxy_sed"][sum_mask]))
    base_atm_summer = float(np.mean(b_diag["oxy_atm"][sum_mask]))

    lake_name = str(row["name"])
    base_rec = {
        "lake_id": row.lake_id, "name": lake_name, "pde_group": row.pde_group,
        "zmax": float(row.zmax), "kd0": float(row.kd0), "cal_fsed": float(row.cal_fsed),
        "ice_days_yr": ice_days_per_yr, "max_ice_m": max_ice_m, "max_snow_m": max_snow_m,
        "has_seasonal_ice": bool(has_seasonal_ice), "median_ice_off_doy": med_ice_off_doy,
        "doy_overturn": doy_ov, "doy_openmix": doy_open, "doy_onset": doy_on, "doy_august": doy_au,
        "openmix_onset_gap_d": int(doy_on - (doy_open + 13)),
        "openmix_intervening_d": int(doy_on - (doy_open + 14)),
        "ov_ice_m": ws_ov["ice_m"], "ov_ice_frac": ws_ov["ice_frac"], "ov_qnet_wm2": ws_ov["qnet"],
        "ov_ha_wm2": ws_ov["ha"], "ov_hw_wm2": ws_ov["hw"], "ov_hk_wm2": ws_ov["hk"],
        "ov_hv_wm2": ws_ov["hv"], "ov_rad0_wm2": ws_ov["rad0"],
        "ov_flux_int_mj": ws_ov["flux_int_mj"], "ov_ew_change_mj": ws_ov["ew_change_mj"],
        "ov_eice_change_mj": ws_ov["eice_change_mj"], "ov_water_resid_mj": ws_ov["water_resid_mj"],
        "ov_drho": ws_ov["drho"], "ov_nn_max": ws_ov["nn_max"],
        "om_ice_m": ws_om["ice_m"], "om_ice_frac": ws_om["ice_frac"], "om_qnet_wm2": ws_om["qnet"],
        "om_hw_wm2": ws_om["hw"], "om_drho": ws_om["drho"], "om_nn_max": ws_om["nn_max"],
        "on_ice_m": ws_on["ice_m"], "on_qnet_wm2": ws_on["qnet"], "on_hw_wm2": ws_on["hw"],
        "on_drho": ws_on["drho"], "on_nn_max": ws_on["nn_max"],
        "oxy_sed_col": b_diag["oxy_sed_col"],
        "base_sed_oxy_summer_mmol_m2_d": base_sed_summer,
        "base_atm_oxy_summer_mmol_m2_d": base_atm_summer,
    }

    iso_rows = []
    windows = [("Overturn", doy_ov), ("OpenMix", doy_open), ("Onset", doy_on), ("August", doy_au)]
    for yr in ISO_YEARS:
        for wname, wdoy in windows:
            if wname == "OpenMix" and not has_seasonal_ice:
                prev = [r for r in iso_rows if r["protocol"] == "A_isolated" and r["target_year"] == yr and r["window"] == "Overturn"][0]
                rec = dict(prev)
                rec["window"] = "OpenMix"
                iso_rows.append(rec)
                continue
            p_fields, p_diag = run_simstrat_full(row, met, row.cal_fwind, row.cal_fsed, row.kd0, pulse=(wdoy, 4.0, yr))
            p_day = daily(row, p_fields, b_day["zth"])
            m = extract_isolated_metrics(b_day, b_diag, p_day, p_diag, wdoy, yr)
            iso_rows.append({
                "lake_id": row.lake_id, "name": lake_name, "has_seasonal_ice": bool(has_seasonal_ice),
                "protocol": "A_isolated", "target_year": yr, "window": wname,
                "amplitude_C": 4.0, "matched_025": np.nan, **m,
            })

    # Isolated Protocol B (+25.0 ± 0.25 MJ m^-2 retained storage) on 2019 (fixed lake_name!)
    yr_b = 2019
    for wname, wdoy in windows:
        if wname == "OpenMix" and not has_seasonal_ice:
            prev = [r for r in iso_rows if r["protocol"] == "B_isolated" and r["target_year"] == yr_b and r["window"] == "Overturn"][0]
            rec = dict(prev)
            rec["window"] = "OpenMix"
            iso_rows.append(rec)
            continue
        amp, val, ok, m = match_isolated_storage(row, met, b_day, b_diag, wdoy, yr_b)
        iso_rows.append({
            "lake_id": row.lake_id, "name": lake_name, "has_seasonal_ice": bool(has_seasonal_ice),
            "protocol": "B_isolated", "target_year": yr_b, "window": wname,
            "amplitude_C": float(amp), "matched_025": bool(ok), **m,
        })

    # Achieved lake-year strictly ice-free post-breakup eligibility audit (7-d and 14-d windows before actual onset)
    brk_rows = []
    for yr in ISO_YEARS:
        aw = achieved_year_windows(b_day, b_diag, yr)
        elig_7 = bool(aw["onset_yr"] > 0 and aw["icefree_gap_d"] >= 7)
        elig_14 = bool(aw["onset_yr"] > 0 and aw["icefree_gap_d"] >= 14)
        rec = {
            "lake_id": row.lake_id, "name": lake_name, "has_seasonal_ice": bool(has_seasonal_ice),
            "target_year": yr, **aw, "eligible_7d": elig_7, "eligible_14d": elig_14,
            "d_qh_30_breakup7": np.nan, "d_qh_30_onset7": np.nan, "diff_qh_30_7d": np.nan,
            "d_qh_30_breakup14": np.nan, "d_qh_30_onset14": np.nan, "diff_qh_30_14d": np.nan,
        }
        if elig_7:
            pf_b, pd_b = run_simstrat_full(row, met, row.cal_fwind, row.cal_fsed, row.kd0, pulse=(aw["ice_off_yr"], 4.0, yr, 7))
            pf_o, pd_o = run_simstrat_full(row, met, row.cal_fwind, row.cal_fsed, row.kd0, pulse=(aw["onset_yr"], 4.0, yr, 7))
            mb = extract_isolated_metrics(b_day, b_diag, daily(row, pf_b, b_day["zth"]), pd_b, aw["ice_off_yr"], yr, dur=7)
            mo = extract_isolated_metrics(b_day, b_diag, daily(row, pf_o, b_day["zth"]), pd_o, aw["onset_yr"], yr, dur=7)
            assert mb["ice_days_in_win"] == 0, f"Achieved breakup 7d had ice in {row.lake_id} {yr}"
            rec["d_qh_30_breakup7"] = mb["d_qh_30"]
            rec["d_qh_30_onset7"] = mo["d_qh_30"]
            rec["diff_qh_30_7d"] = mb["d_qh_30"] - mo["d_qh_30"]
        if elig_14:
            pf_b, pd_b = run_simstrat_full(row, met, row.cal_fwind, row.cal_fsed, row.kd0, pulse=(aw["ice_off_yr"], 4.0, yr, 14))
            pf_o, pd_o = run_simstrat_full(row, met, row.cal_fwind, row.cal_fsed, row.kd0, pulse=(aw["onset_yr"], 4.0, yr, 14))
            mb = extract_isolated_metrics(b_day, b_diag, daily(row, pf_b, b_day["zth"]), pd_b, aw["ice_off_yr"], yr, dur=14)
            mo = extract_isolated_metrics(b_day, b_diag, daily(row, pf_o, b_day["zth"]), pd_o, aw["onset_yr"], yr, dur=14)
            assert mb["ice_days_in_win"] == 0, f"Achieved breakup 14d had ice in {row.lake_id} {yr}"
            rec["d_qh_30_breakup14"] = mb["d_qh_30"]
            rec["d_qh_30_onset14"] = mo["d_qh_30"]
            rec["diff_qh_30_14d"] = mb["d_qh_30"] - mo["d_qh_30"]
        brk_rows.append(rec)

    # Realized vs prescribed sediment oxygen flux + Arrhenius temperature & Michaelis-Menten hypoxia decomposition
    sod_rows = []
    kd_pert = float(row.kd0) * 1.5
    base_tb_sum = float(np.mean(b_day["tb"][sum_mask]))
    base_do_sum = float(np.mean(b_day["ob"][sum_mask]))
    for gamma in GAMMAS:
        fs_pert = float(row.cal_fsed) * (1.5 ** gamma)
        p_fields, p_diag = run_simstrat_full(row, met, row.cal_fwind, fs_pert, kd_pert, pulse=None)
        p_day = daily(row, p_fields, b_day["zth"])
        real_sed = float(np.mean(p_diag["oxy_sed"][sum_mask]))
        pert_tb_sum = float(np.mean(p_day["tb"][sum_mask]))
        pert_do_sum = float(np.mean(p_day["ob"][sum_mask]))
        d_tb = float(np.mean(p_day["tb"][sum_mask] - b_day["tb"][sum_mask]))
        # Daily-averaged theoretical AED2 Arrhenius & Michaelis-Menten scaling factors
        arr_fac = float(np.mean(THETA_SED_OXY ** (p_day["tb"][sum_mask] - b_day["tb"][sum_mask])))
        mm_base = b_day["ob"][sum_mask] / (K_SED_OXY_MGL + b_day["ob"][sum_mask])
        mm_pert = p_day["ob"][sum_mask] / (K_SED_OXY_MGL + p_day["ob"][sum_mask])
        mm_fac = float(np.mean(mm_pert) / np.mean(mm_base)) if np.mean(mm_base) > 1e-6 else np.nan
        sod_rows.append({
            "lake_id": row.lake_id, "name": lake_name, "gamma": float(gamma),
            "oxy_sed_col": b_diag["oxy_sed_col"],
            "prescribed_fsed_base": float(row.cal_fsed), "prescribed_fsed_pert": fs_pert,
            "prescribed_ratio": float(1.5 ** gamma),
            "realized_sed_base": base_sed_summer, "realized_sed_pert": real_sed,
            "realized_ratio": float(real_sed / base_sed_summer) if abs(base_sed_summer) > 1e-6 else np.nan,
            "arrhenius_temp_factor": arr_fac,
            "mm_hypoxia_factor": mm_fac,
            "base_tb": base_tb_sum, "pert_tb": pert_tb_sum,
            "base_do_bot": base_do_sum, "pert_do_bot": pert_do_sum,
            "d_h17": float(np.mean(p_day["h17"][sum_mask] - b_day["h17"][sum_mask])),
            "d_tb": d_tb,
        })

    return base_rec, iso_rows, sod_rows, brk_rows


def main():
    df_lakes = lakes(False)
    v11_sched = pd.read_csv(DATA / "v11_pde_22lakes_seasonal_diode.csv").query("protocol=='A' and clock=='post'")

    base_all, iso_all, sod_all, brk_all = [], [], [], []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(process_lake, row, v11_sched): row.lake_id for _, row in df_lakes.iterrows()}
        for fut in as_completed(futs):
            lid = futs[fut]
            b_rec, i_rows, s_rows, k_rows = fut.result()
            base_all.append(b_rec)
            iso_all.extend(i_rows)
            sod_all.extend(s_rows)
            brk_all.extend(k_rows)
            print(f"[SIM DONE] {lid:28s} ice={b_rec['ice_days_yr']:5.1f}d/yr hw={b_rec['ov_hw_wm2']:+6.1f} resid={b_rec['ov_water_resid_mj']:+6.2f}MJ sed_col={b_rec['oxy_sed_col']}", flush=True)

    df_base = pd.DataFrame(base_all).sort_values("lake_id").reset_index(drop=True)
    df_iso = pd.DataFrame(iso_all).sort_values(["protocol", "target_year", "lake_id", "window"]).reset_index(drop=True)
    df_sod = pd.DataFrame(sod_all).sort_values(["lake_id", "gamma"]).reset_index(drop=True)
    df_brk = pd.DataFrame(brk_all).sort_values(["lake_id", "target_year"]).reset_index(drop=True)

    # Assert exact ID -> name consistency everywhere
    id_to_name = dict(zip(df_lakes["lake_id"], df_lakes["name"]))
    for name_df, df_chk in [("base", df_base), ("iso", df_iso), ("sod", df_sod), ("brk", df_brk)]:
        assert (df_chk["lake_id"].map(id_to_name) == df_chk["name"]).all(), f"Name mismatch in {name_df}"

    df_base.to_csv(DATA / "v12_simstrat_22lakes_ice_energy_baseline.csv", index=False)
    df_iso.to_csv(DATA / "v12_simstrat_22lakes_isolated_pulses.csv", index=False)
    df_sod.to_csv(DATA / "v12_simstrat_22lakes_realized_sod.csv", index=False)
    df_brk.to_csv(DATA / "v12_simstrat_22lakes_achieved_breakup.csv", index=False)

    print("\n=== V12.2 SIMSTRAT INDEPENDENT CLOSURE & ACHIEVED BREAKUP HEADLINES ===")
    print("Isolated A enthalpy residual median |water_resid| (MJ/m2):", df_iso[df_iso.protocol == "A_isolated"]["water_closure_resid_mj"].abs().median())
    print("Achieved strictly ice-free lake-years (66 total): 7d eligible =", int(df_brk.eligible_7d.sum()), "| 14d eligible =", int(df_brk.eligible_14d.sum()))
    for lbl, sub in [("ALL eligible 7d", df_brk[df_brk.eligible_7d]), ("Seasonal-ice eligible 7d", df_brk[df_brk.eligible_7d & df_brk.has_seasonal_ice]), ("ALL eligible 14d", df_brk[df_brk.eligible_14d]), ("Seasonal-ice eligible 14d", df_brk[df_brk.eligible_14d & df_brk.has_seasonal_ice])]:
        col = "diff_qh_30_7d" if "7d" in lbl else "diff_qh_30_14d"
        if len(sub):
            lk = sub.groupby("lake_id")[col].mean()
            print(f"  {lbl:28s}: {len(sub):2d} lake-yrs ({len(lk):2d} lakes), mean={lk.mean():+.2f}, med={lk.median():+.2f}, pos={(lk>0).sum()}/{len(lk)}, P={exact(lk.to_numpy()):.4g}")
    print("\nRealized SOD decomposition (+50% Kd):")
    for gv, g in df_sod.groupby("gamma"):
        print(f"  gamma={gv:.2f}: pres={g.prescribed_ratio.iloc[0]:.3f} real={g.realized_ratio.median():.3f} arr_T={g.arrhenius_temp_factor.median():.3f} mm_DO={g.mm_hypoxia_factor.median():.3f}")


if __name__ == "__main__":
    main()
