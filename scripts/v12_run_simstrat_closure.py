"""V12 Simstrat energy-budget closure, two-gate thermal diode (ice-cap + stratification),
isolated single-year pulse decay, and realized vs prescribed sediment oxygen flux."""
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
    area_profile,
    daily,
    lakes,
    save,
    weather,
    write_simstrat_case,
)
from v11_run_seasonal_diode import exact

DIAG_VARS = ["T", "TotalIceH", "BlackIceH", "WhiteIceH", "SnowH", "HA", "HW", "HK", "HV", "Rad0", "NN"]
ISO_YEARS = [2017, 2019, 2021]


def run_simstrat_full(row, met, fw, fs, kd, pulse=None, end_idx=None):
    """Run Simstrat v3.05 + AED2 with full ice, surface energy flux, N^2, and realized SOD outputs.

    pulse: None, or tuple (doy, amp, target_year) where target_year=None repeats annually
           and target_year=int applies an ISOLATED single-year pulse only in that year.
    """
    t, wind, sw, rh = met
    t = t.copy()
    if pulse is not None:
        doy, amp, target_year = pulse
        if target_year is None:
            mask = EVAL & (DATES.dayofyear >= doy) & (DATES.dayofyear < doy + 14)
        else:
            mask = (DATES.year == target_year) & (DATES.dayofyear >= doy) & (DATES.dayofyear < doy + 14)
        t = t + amp * mask
    n_days = len(t) if end_idx is None else int(end_idx)
    area = max(row.hl_area_km2, 0.15) * 1e6 if np.isfinite(row.hl_area_km2) else 1e6
    with tempfile.TemporaryDirectory(dir=CACHE) as d:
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

        def read_1d(fname):
            df1 = pd.read_csv(out / fname, index_col=0)
            ti = np.rint(df1.index).astype(int)
            m = (ti >= 365) & (ti < n_days)
            return df1.iloc[:, -1].to_numpy(dtype=float)[m]

        diag = {
            "ice_total": read_1d("TotalIceH_out.dat"),
            "ice_black": read_1d("BlackIceH_out.dat"),
            "ice_white": read_1d("WhiteIceH_out.dat"),
            "snow": read_1d("SnowH_out.dat"),
            "ha": read_1d("HA_out.dat"),
            "hw": read_1d("HW_out.dat"),
            "hk": read_1d("HK_out.dat"),
            "hv": read_1d("HV_out.dat"),
            "rad0": read_1d("Rad0_out.dat"),
            "oxy_sed": read_1d("OXY_sed_oxy_out.dat"),
            "oxy_atm": read_1d("OXY_atm_oxy_flux_out.dat"),
        }
        diag["q_net"] = diag["ha"] + diag["hw"] + diag["hk"] + diag["hv"] + diag["rad0"]

    ti = np.rint(temp.index).astype(int)
    mask = (ti >= 365) & (ti < n_days)
    depths = np.abs(temp.columns.astype(float).to_numpy())
    valid = (depths <= row.zmax + 0.05) & temp.notna().all(axis=0).to_numpy() & oxy.notna().all(axis=0).to_numpy()
    ind = np.flatnonzero(valid)[np.argsort(depths[valid])]
    z = depths[ind]
    t_arr = temp.to_numpy()[mask][:, ind]
    o_arr = oxy.to_numpy()[mask][:, ind] * 0.032

    # Max column buoyancy frequency N^2 (s^-2) per day
    nn_vals = nn.to_numpy()[mask]
    diag["nn_max"] = np.nanmax(nn_vals, axis=1)
    diag["nn_mean"] = np.nanmean(nn_vals, axis=1)
    return (z, t_arr, o_arr), diag


def water_density(T):
    return 999.842594 + 6.793952e-2*T - 9.095290e-3*T**2 + 1.001685e-4*T**3 - 1.120083e-6*T**4 + 6.536332e-9*T**5


def extract_isolated_metrics(base_day, base_diag, pert_day, pert_diag, doy, target_year):
    """Compute exact post-pulse heat storage, flux, ice, realized SOD, and decay at +7/+30/+90/+180/+365 d."""
    t0 = pd.Timestamp(year=target_year, month=1, day=1) + pd.Timedelta(days=int(doy) - 1)
    t_end = t0 + pd.Timedelta(days=13)
    idx_start = int((t0 - DAYS[0]).days)
    idx_end = int((t_end - DAYS[0]).days)
    n_eval = len(DAYS)

    # Pulse-window mean flux & ice diagnostics
    sl_win = slice(idx_start, min(idx_end + 1, n_eval))
    sl_post = slice(idx_end, min(idx_end + 5, n_eval))  # 5-day retained storage window (end through +4 d)

    out = {
        "pulse_start_doy": int(doy),
        "pulse_end_doy": int(doy) + 13,
        "base_ice_win_m": float(np.mean(base_diag["ice_total"][sl_win])),
        "base_ice_frac_win": float(np.mean(base_diag["ice_total"][sl_win] > 0.01)),
        "d_ice_win_m": float(np.mean(pert_diag["ice_total"][sl_win] - base_diag["ice_total"][sl_win])),
        "base_qnet_win_wm2": float(np.mean(base_diag["q_net"][sl_win])),
        "d_qnet_win_wm2": float(np.mean(pert_diag["q_net"][sl_win] - base_diag["q_net"][sl_win])),
        "d_ha_win_wm2": float(np.mean(pert_diag["ha"][sl_win] - base_diag["ha"][sl_win])),
        "d_hw_win_wm2": float(np.mean(pert_diag["hw"][sl_win] - base_diag["hw"][sl_win])),
        "d_hk_win_wm2": float(np.mean(pert_diag["hk"][sl_win] - base_diag["hk"][sl_win])),
        "d_hv_win_wm2": float(np.mean(pert_diag["hv"][sl_win] - base_diag["hv"][sl_win])),
        "d_rad0_win_wm2": float(np.mean(pert_diag["rad0"][sl_win] - base_diag["rad0"][sl_win])),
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

    # Target-year June-September summer metrics
    sum_mask = (DAYS.year == target_year) & np.isin(DAYS.month, [6, 7, 8, 9])
    out["d_qh_summer"] = float(np.mean(pert_day["qh"][sum_mask] - base_day["qh"][sum_mask]))
    out["d_tb_summer"] = float(np.mean(pert_day["tb"][sum_mask] - base_day["tb"][sum_mask]))
    out["d_ob_summer"] = float(np.mean(pert_day["ob"][sum_mask] - base_day["ob"][sum_mask]))
    out["d_h17_summer"] = float(np.mean(pert_day["h17"][sum_mask] - base_day["h17"][sum_mask]))
    out["d_avd_summer"] = float(np.sum(pert_day["avd1"][sum_mask] - base_day["avd1"][sum_mask]))
    out["d_sed_oxy_summer"] = float(np.mean(pert_diag["oxy_sed"][sum_mask] - base_diag["oxy_sed"][sum_mask]))
    return out


def match_isolated_storage(row, met, base_day, base_diag, doy, target_year, target_mj=25.0, tol=0.25):
    """Bracket and bisect amplitude (0.25 to 16 °C) to hit target 5-day retained water-column heat storage."""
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

    low_a, low_v = 0.0, 0.0
    hi_a, hi_v = None, None
    for amp in (2.0, 4.0, 8.0, 12.0, 16.0):
        val, m = eval_amp(amp)
        record(amp, val, m)
        if abs(val - target_mj) <= tol:
            return amp, val, True, m
        if val < target_mj:
            low_a, low_v = amp, val
        else:
            hi_a, hi_v = amp, val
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


def process_lake(row, v11_sched):
    met = weather(row)
    b_fields, b_diag = run_simstrat_full(row, met, row.cal_fwind, row.cal_fsed, row.kd0, pulse=None)
    b_day = daily(row, b_fields, row.zth_ref)

    # Identify exact V11 windows
    sub = v11_sched[v11_sched.lake_id == row.lake_id].set_index("window")
    doy_ov = int(sub.loc["Overturn", "start_doy"])
    doy_on = int(sub.loc["Onset", "start_doy"])
    doy_au = int(sub.loc["August", "start_doy"])

    # Baseline ice & overturn physics across 2015-2023
    ice = b_diag["ice_total"]
    ice_days_per_yr = float(np.sum(ice > 0.01) / 9.0)
    max_ice_m = float(np.max(ice))
    max_snow_m = float(np.max(b_diag["snow"]))

    # Find median annual ice-off DOY (last day of winter-spring ice > 0.01 m before DOY 180)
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

    # Define OpenMix window:
    # - For ice-free lakes: same as Overturn
    # - For seasonally ice-covered lakes: first 14-day open-water spring mixing window right after ice-off,
    #   capped so it ends strictly before Onset starts (at least 1 day gap if possible; track exact gap!)
    if has_seasonal_ice:
        # Ensure we pick an open-water 14-d window strictly disjoint from Onset when possible
        doy_open = min(med_ice_off_doy + 1, doy_on - 14)
        doy_open = max(doy_open, 1)
    else:
        doy_open = doy_ov

    # Baseline surface flux and ice diagnostics during Overturn vs OpenMix vs Onset
    def win_stats(doy):
        m = (DAYS.dayofyear >= doy) & (DAYS.dayofyear < doy + 14)
        rho_s = water_density(b_day["ts"][m])
        rho_b = water_density(b_day["tb"][m])
        return dict(
            ice_m=float(np.mean(ice[m])),
            ice_frac=float(np.mean(ice[m] > 0.01)),
            snow_m=float(np.mean(b_diag["snow"][m])),
            qnet=float(np.mean(b_diag["q_net"][m])),
            ha=float(np.mean(b_diag["ha"][m])),
            hw=float(np.mean(b_diag["hw"][m])),
            hk=float(np.mean(b_diag["hk"][m])),
            hv=float(np.mean(b_diag["hv"][m])),
            rad0=float(np.mean(b_diag["rad0"][m])),
            drho=float(np.mean(np.abs(rho_b - rho_s))),
            nn_max=float(np.median(b_diag["nn_max"][m])),
        )

    ws_ov = win_stats(doy_ov)
    ws_om = win_stats(doy_open)
    ws_on = win_stats(doy_on)

    # Realized baseline summer sediment oxygen flux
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
        "ov_ice_m": ws_ov["ice_m"], "ov_ice_frac": ws_ov["ice_frac"], "ov_qnet_wm2": ws_ov["qnet"],
        "ov_ha_wm2": ws_ov["ha"], "ov_hk_wm2": ws_ov["hk"], "ov_hv_wm2": ws_ov["hv"], "ov_rad0_wm2": ws_ov["rad0"],
        "ov_drho": ws_ov["drho"], "ov_nn_max": ws_ov["nn_max"],
        "om_ice_m": ws_om["ice_m"], "om_ice_frac": ws_om["ice_frac"], "om_qnet_wm2": ws_om["qnet"],
        "om_drho": ws_om["drho"], "om_nn_max": ws_om["nn_max"],
        "on_ice_m": ws_on["ice_m"], "on_qnet_wm2": ws_on["qnet"], "on_drho": ws_on["drho"], "on_nn_max": ws_on["nn_max"],
        "base_sed_oxy_summer_mmol_m2_d": base_sed_summer,
        "base_atm_oxy_summer_mmol_m2_d": base_atm_summer,
    }

    # Isolated single-year fixed-forcing pulses (+4 °C x 14 d) across 3 independent years (2017, 2019, 2021)
    iso_rows = []
    windows = [("Overturn", doy_ov), ("OpenMix", doy_open), ("Onset", doy_on), ("August", doy_au)]
    for yr in ISO_YEARS:
        for wname, wdoy in windows:
            if wname == "OpenMix" and not has_seasonal_ice:
                # Copy Overturn metrics directly (identical window)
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

    # Isolated single-year Protocol B (+25.0 ± 0.25 MJ m^-2 retained storage) on target year 2019
    # Test Overturn, OpenMix, Onset, August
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

    # Realized vs prescribed sediment oxygen flux across +50% Kd and 5 gamma doses
    sod_rows = []
    kd_pert = float(row.kd0) * 1.5
    for gamma in GAMMAS:
        fs_pert = float(row.cal_fsed) * (1.5 ** gamma)
        p_fields, p_diag = run_simstrat_full(row, met, row.cal_fwind, fs_pert, kd_pert, pulse=None)
        p_day = daily(row, p_fields, b_day["zth"])
        real_sed = float(np.mean(p_diag["oxy_sed"][sum_mask]))
        sod_rows.append({
            "lake_id": row.lake_id, "name": lake_name, "gamma": float(gamma),
            "prescribed_fsed_base": float(row.cal_fsed), "prescribed_fsed_pert": fs_pert,
            "prescribed_ratio": float(1.5 ** gamma),
            "realized_sed_base": base_sed_summer, "realized_sed_pert": real_sed,
            "realized_ratio": float(real_sed / base_sed_summer) if abs(base_sed_summer) > 1e-6 else np.nan,
            "base_do_bot": float(np.mean(b_day["ob"][sum_mask])),
            "pert_do_bot": float(np.mean(p_day["ob"][sum_mask])),
            "d_h17": float(np.mean(p_day["h17"][sum_mask] - b_day["h17"][sum_mask])),
            "d_tb": float(np.mean(p_day["tb"][sum_mask] - b_day["tb"][sum_mask])),
        })

    return base_rec, iso_rows, sod_rows


def main():
    df_lakes = lakes(False)
    v11_sched = pd.read_csv(DATA / "v11_pde_22lakes_seasonal_diode.csv").query("protocol=='A' and clock=='post'")

    base_all, iso_all, sod_all = [], [], []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(process_lake, row, v11_sched): row.lake_id for _, row in df_lakes.iterrows()}
        for fut in as_completed(futs):
            lid = futs[fut]
            b_rec, i_rows, s_rows = fut.result()
            base_all.append(b_rec)
            iso_all.extend(i_rows)
            sod_all.extend(s_rows)
            print(f"[DONE] {lid:30s} ice_days={b_rec['ice_days_yr']:5.1f} max_ice={b_rec['max_ice_m']:.2f}m ov_qnet={b_rec['ov_qnet_wm2']:+6.1f}W/m2 open_doy={b_rec['doy_openmix']}", flush=True)

    df_base = pd.DataFrame(base_all).sort_values("lake_id").reset_index(drop=True)
    df_iso = pd.DataFrame(iso_all).sort_values(["protocol", "target_year", "lake_id", "window"]).reset_index(drop=True)
    df_sod = pd.DataFrame(sod_all).sort_values(["lake_id", "gamma"]).reset_index(drop=True)

    df_base.to_csv(DATA / "v12_simstrat_22lakes_ice_energy_baseline.csv", index=False)
    df_iso.to_csv(DATA / "v12_simstrat_22lakes_isolated_pulses.csv", index=False)
    df_sod.to_csv(DATA / "v12_simstrat_22lakes_realized_sod.csv", index=False)

    # Quick headline verification print!
    print("\n=== V12 SIMSTRAT CLOSURE HEADLINES ===")
    feas = pd.read_csv(DATA / "v11_seasonal_feasibility_summary.csv").query("window=='Overturn'")
    m_base = df_base.merge(feas[["lake_id", "feasibility_25"]], on="lake_id")
    for grp, g in m_base.groupby("feasibility_25"):
        print(f"  {grp:32s} (n={len(g):2d}): med ice_days={g.ice_days_yr.median():.1f}, med ov_ice={g.ov_ice_m.median():.3f}m, ov_ice_frac={g.ov_ice_frac.median():.2f}, med ov_qnet={g.ov_qnet_wm2.median():+.1f} W/m2")

    # Isolated Protocol A (averaged across 3 isolated years per lake)
    isoA = df_iso[df_iso.protocol == "A_isolated"].groupby(["lake_id", "window"], as_index=False)[
        ["d_qt_post5", "d_qh_7", "d_qh_30", "d_qh_90", "d_qh_180", "d_qh_365", "d_avd_30", "d_avd_90", "d_qh_summer", "d_avd_summer"]
    ].mean()
    for w1, w2 in [("Overturn", "Onset"), ("OpenMix", "Onset"), ("OpenMix", "August")]:
        p30 = isoA.pivot(index="lake_id", columns="window", values="d_qh_30")
        p90 = isoA.pivot(index="lake_id", columns="window", values="d_qh_90")
        p180 = isoA.pivot(index="lake_id", columns="window", values="d_qh_180")
        p365 = isoA.pivot(index="lake_id", columns="window", values="d_qh_365")
        d30 = p30[w1] - p30[w2]
        d90 = p90[w1] - p90[w2]
        d180 = p180[w1] - p180[w2]
        d365 = p365[w1] - p365[w2]
        print(f"  Isolated A {w1:8s} - {w2:6s} (22 lakes, 3-yr avg): d30={d30.mean():+.2f} (pos={(d30>0).sum()}/22, P={exact(d30.to_numpy()):.3e}) | d90={d90.mean():+.2f} (P={exact(d90.to_numpy()):.3e}) | d180={d180.mean():+.2f} | d365={d365.mean():+.2f}")

    # Isolated Protocol B (2019, matched +25 ± 0.25 MJ m^-2)
    isoB = df_iso[df_iso.protocol == "B_isolated"]
    for w in ("Overturn", "OpenMix", "Onset", "August"):
        g = isoB[isoB.window == w]
        print(f"  Isolated B {w:8s}: matched={g.matched_025.sum()}/22, med d_qt_post5={g.d_qt_post5.median():.2f} MJ/m2, med d_qh_30={g.d_qh_30.median():+.2f}")
    for w1, w2 in [("Overturn", "Onset"), ("OpenMix", "Onset")]:
        ok_w = isoB.pivot(index="lake_id", columns="window", values="matched_025")
        ids = ok_w.index[ok_w[w1] & ok_w[w2]]
        p30 = isoB.pivot(index="lake_id", columns="window", values="d_qh_30").loc[ids]
        pa30 = isoB.pivot(index="lake_id", columns="window", values="d_avd_30").loc[ids]
        d30 = p30[w1] - p30[w2]
        da30 = pa30[w1] - pa30[w2]
        print(f"  Isolated B Matched {w1:8s} - {w2:6s} (n={len(ids)}): d_qh_30={d30.mean():+.2f} (med {d30.median():+.2f}, P={exact(d30.to_numpy()):.4g}) | d_avd_30={da30.mean():+.1f} (P={exact(da30.to_numpy()):.4g})")

    # Realized vs prescribed SOD
    print("\n  Realized vs Prescribed SOD ratio (+50% Kd, median across 22 lakes):")
    for g_val, g in df_sod.groupby("gamma"):
        print(f"    gamma={g_val:.2f}: prescribed={g.prescribed_ratio.iloc[0]:.3f} vs realized_med={g.realized_ratio.median():.3f} (IQR {g.realized_ratio.quantile(.25):.3f}-{g.realized_ratio.quantile(.75):.3f})")


if __name__ == "__main__":
    main()
