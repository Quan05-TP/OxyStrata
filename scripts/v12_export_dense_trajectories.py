"""Export dense 365-day post-pulse trajectories and 25-depth x 181-day 3D thermal-diode
carpets from real Simstrat v3.05 isolated single-year (2019) pulse simulations across all 22 lakes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

from v11_simstrat import DATA, DAYS, daily, lakes, weather
from v12_run_simstrat_closure import run_simstrat_full

TARGET_YEAR = 2019
MAX_LAG = 365
CARPET_LAG = 180


def run_lake_dense(row, sched_row):
    met = weather(row)
    b_fields, b_diag = run_simstrat_full(row, met, row.cal_fwind, row.cal_fsed, row.kd0, pulse=None)
    b_day = daily(row, b_fields, row.zth_ref)
    lake_name = str(row["name"])
    has_ice = bool(sched_row["has_seasonal_ice"])

    windows = [
        ("Overturn", int(sched_row["doy_overturn"])),
        ("OpenMix", int(sched_row["doy_openmix"])),
        ("Onset", int(sched_row["doy_onset"])),
        ("August", int(sched_row["doy_august"])),
    ]
    n_eval = len(DAYS)
    daily_rows = []
    carpets = {}

    for wname, wdoy in windows:
        if wname == "OpenMix" and not has_ice:
            # Identical to Overturn for ice-free lakes
            for r in [x for x in daily_rows if x["window"] == "Overturn"]:
                c = dict(r)
                c["window"] = "OpenMix"
                daily_rows.append(c)
            carpets["OpenMix"] = carpets["Overturn"].copy()
            continue

        p_fields, p_diag = run_simstrat_full(row, met, row.cal_fwind, row.cal_fsed, row.kd0, pulse=(wdoy, 4.0, TARGET_YEAR))
        p_day = daily(row, p_fields, b_day["zth"])

        t0 = pd.Timestamp(year=TARGET_YEAR, month=1, day=1) + pd.Timedelta(days=wdoy - 1)
        t_end = t0 + pd.Timedelta(days=13)
        idx_end = int((t_end - DAYS[0]).days)

        # Save daily lags 0..365 (every single day!)
        for lag in range(0, MAX_LAG + 1):
            il = idx_end + lag
            if il >= n_eval:
                break
            daily_rows.append({
                "lake_id": row.lake_id, "name": lake_name, "has_seasonal_ice": has_ice,
                "window": wname, "lag_day": lag,
                "d_qh": float(p_day["qh"][il] - b_day["qh"][il]),
                "d_qe": float(p_day["qe"][il] - b_day["qe"][il]),
                "d_qt": float(p_day["qt"][il] - b_day["qt"][il]),
                "d_ts": float(p_day["ts"][il] - b_day["ts"][il]),
                "d_tb": float(p_day["tb"][il] - b_day["tb"][il]),
                "d_ob": float(p_day["ob"][il] - b_day["ob"][il]),
                "d_h17": float(p_day["h17"][il] - b_day["h17"][il]),
                "d_ice": float(p_diag["ice_total"][il] - b_diag["ice_total"][il]),
            })

        # Save 25-depth x 181-day vertical temperature anomaly carpet (lags 0..180)
        end_c = min(idx_end + CARPET_LAG + 1, n_eval)
        arr = p_day["profile"][idx_end:end_c] - b_day["profile"][idx_end:end_c]  # shape (L, 25)
        if arr.shape[0] < CARPET_LAG + 1:
            pad = np.full((CARPET_LAG + 1 - arr.shape[0], 25), np.nan)
            arr = np.vstack([arr, pad])
        carpets[wname] = arr

    return row.lake_id, has_ice, daily_rows, carpets


def main():
    df_lakes = lakes(False)
    sched = pd.read_csv(DATA / "v12_simstrat_22lakes_ice_energy_baseline.csv").set_index("lake_id")

    all_daily = []
    carpet_store = {w: [] for w in ("Overturn", "OpenMix", "Onset", "August")}
    carpet_open = {w: [] for w in ("Overturn", "OpenMix", "Onset", "August")}

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(run_lake_dense, row, sched.loc[row.lake_id]): row.lake_id for _, row in df_lakes.iterrows()}
        for fut in as_completed(futs):
            lid, has_ice, drows, carp = fut.result()
            all_daily.extend(drows)
            for w in carpet_store:
                carpet_store[w].append(carp[w])
                if not has_ice:
                    carpet_open[w].append(carp[w])
            print(f"[DENSE DONE] {lid}", flush=True)

    df_daily = pd.DataFrame(all_daily).sort_values(["window", "lake_id", "lag_day"]).reset_index(drop=True)
    df_daily.to_csv(DATA / "v12_simstrat_22lakes_daily_365d.csv", index=False)

    # Compute dense daily quantile summary across all 22 lakes (for nested ribbon plots!)
    qs = []
    for (w, lag), g in df_daily.groupby(["window", "lag_day"]):
        v = g["d_qh"].to_numpy()
        qs.append({
            "window": w, "lag_day": int(lag), "n": len(v),
            "mean": float(np.mean(v)), "median": float(np.median(v)),
            "q05": float(np.quantile(v, 0.05)), "q10": float(np.quantile(v, 0.10)),
            "q15": float(np.quantile(v, 0.15)), "q25": float(np.quantile(v, 0.25)),
            "q75": float(np.quantile(v, 0.75)), "q85": float(np.quantile(v, 0.85)),
            "q90": float(np.quantile(v, 0.90)), "q95": float(np.quantile(v, 0.95)),
            "tb_mean": float(np.mean(g["d_tb"])), "tb_q25": float(np.quantile(g["d_tb"], 0.25)), "tb_q75": float(np.quantile(g["d_tb"], 0.75)),
            "ts_mean": float(np.mean(g["d_ts"])),
        })
    pd.DataFrame(qs).to_csv(DATA / "v12_simstrat_daily_365d_quantiles.csv", index=False)

    # Save 3D depth x time thermal anomaly carpet (both 22-lake mean and 6 ice-free deep-lake mean)
    z_frac = np.linspace(0.0, 1.0, 25)
    c_rows = []
    for cohort, store in [("all22", carpet_store), ("icefree6", carpet_open)]:
        for w, mats in store.items():
            mean_mat = np.nanmean(np.stack(mats, axis=0), axis=0)  # (181, 25)
            for lag in range(CARPET_LAG + 1):
                for iz, zf in enumerate(z_frac):
                    c_rows.append({
                        "cohort": cohort, "window": w, "lag_day": lag,
                        "depth_frac": round(float(zf), 4), "dt_mean_C": float(mean_mat[lag, iz]),
                    })
    df_c = pd.DataFrame(c_rows)
    df_c.to_csv(DATA / "v12_simstrat_3d_depth_time_carpet.csv", index=False)
    print(f"Saved daily_365d ({len(df_daily)} rows), quantiles ({len(qs)} rows), 3d_carpet ({len(df_c)} rows)")


if __name__ == "__main__":
    main()
