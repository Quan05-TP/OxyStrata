#!/usr/bin/env python3
"""v6 NW Step 3 (ULTRA-FAST BATCHED RTX 5090 VERSION):
15-Site Strictly Blind Zero-Calibration CTD Validation,
4-Model Held-Out Predictive Benchmark (Continuous vs. Saturation-Reset vs. Observed-Spring-Init vs. Empirical Memory),
Real Drinking-Water Reservoir Mn/Fe Redox Validation (N=1,755 paired samples),
and Measured-PAR Vertical Kd(z) & Matched-Mean Seasonal Kd(t) Diagnostic.

Runs ALL 8 new non-European blind sites (3 US drinking-water reservoirs + 4 NZ SH volcanic lakes + Lake Biwa Asia)
across ALL 7 physical/optical/reset variants in ~2 minutes via batched FP64 CUDA kernels on RTX 5090!

Zero-leakage guarantees:
  - Every site is verified >= 20 km away from all 1,014 exact GeoGate-eta fitting entities.
  - All optical Kd values come directly from documented in-situ PAR/Secchi measurements (never tuned to T/O2).
  - All benthic demand Fsed values come from external trophic-class / published priors (never fitted to evaluation DO),
    bracketed by an external +/-35% uncertainty band (0.7x, 1.0x, 1.4x).
  - FCR (Falling Creek Reservoir) artificial HOx aeration is explicitly flagged and separated from unmanaged drinking-water
    reservoirs (BVR, CCR) in both summary and benchmark diagnostics!
"""
from __future__ import annotations
import os, sys, json, time, pathlib, math, argparse
import numpy as np
import pandas as pd
import torch

_AP = argparse.ArgumentParser()
_AP.add_argument("--remote-root", default="", help="Optional Linux remote workspace root (e.g. /dev/shm/oxystrata_v6_nw)")
_ARGS, _ = _AP.parse_known_args()
if _ARGS.remote_root:
    RR = pathlib.Path(_ARGS.remote_root)
    ROOT = RR
    DATA = RR / "data"
    OUT_DATA = RR / "out"
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    RAW_OBS = RR / "raw_obs"
    CTD_W = RR / "ctd_w"
    NZ_PROF_P = RAW_OBS / "lernzdb_nz_profiles_1m.csv"
    NZ_SUM_P = RAW_OBS / "lernzdb_nz_cast_summaries.csv"
    BIWA_P = RAW_OBS / "v8_asia_biwa_ctd_profiles.csv"
    sys.path.insert(0, str(RR / "scripts"))
else:
    ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
    DATA = ROOT / "data"
    OUT_DATA = DATA
    WORK = ROOT / ".v11_work"
    RAW_OBS = WORK / "v6_raw_obs"
    CTD_W = WORK / "v6_ctd_weather"
    NZ_PROF_P = ROOT / "v11_assets" / "nz_raw" / "lernzdb_nz_profiles_1m.csv"
    NZ_SUM_P = ROOT / "v11_assets" / "nz_raw" / "lernzdb_nz_cast_summaries.csv"
    BIWA_P = DATA / "v8_asia_biwa_ctd_profiles.csv"
    sys.path.insert(0, str(ROOT / "scripts" / "ng85_core"))
import symmix_oxy_core as so

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def load_power_weather(json_path, elev_m, start_date, end_date):
    d = json.loads(pathlib.Path(json_path).read_text(encoding="utf-8"))
    pm = d["properties"]["parameter"]
    dates = pd.date_range(start_date, end_date, freq="D")
    keys = [dt.strftime("%Y%m%d") for dt in dates]
    def arr(name, default=0.0):
        v = np.array([float(pm[name].get(k, -999.0)) for k in keys], dtype=np.float64)
        bad = (~np.isfinite(v)) | (v < -900.0)
        if bad.any():
            good = np.where(~bad)[0]
            v[bad] = np.interp(np.where(bad)[0], good, v[good]) if len(good) else default
        return v
    tas = arr("T2M", 10.0)
    wind = np.clip(arr("WS10M", 3.5), 0.3, 35.0)
    sw_raw = arr("ALLSKY_SFC_SW_DWN", 4.0)
    rsds = np.clip(sw_raw * (1000.0 / 24.0) if np.nanmedian(sw_raw) < 35.0 else sw_raw, 0.0, 450.0)
    lw_raw = arr("ALLSKY_SFC_LW_DWN", 320.0)
    rlds = np.clip(lw_raw * (1000.0 / 24.0) if np.nanmedian(lw_raw) < 35.0 else lw_raw, 120.0, 520.0)
    hurs = np.clip(arr("RH2M", 75.0), 5.0, 100.0)
    pr = np.clip(arr("PRECTOTCORR", 0.0) / 86400.0, 0.0, 0.02)
    ps = np.full(len(dates), 101.325 * math.exp(-float(elev_m) / 8434.5), dtype=np.float64)
    return dates, {"tas": tas, "sfcwind": wind, "rsds": rsds, "rlds": rlds, "hurs": hurs, "pr": pr, "ps_elev_kPa": ps}

def fit_par_kd(depths, par_vals):
    z = np.asarray(depths, dtype=np.float64)
    p = np.asarray(par_vals, dtype=np.float64)
    ok = np.isfinite(z) & np.isfinite(p) & (z >= 0.25) & (p >= 5.0)
    if ok.sum() < 3: return np.nan
    z, lp = z[ok], np.log(p[ok])
    if (z.max() - z.min()) < 1.5: return np.nan
    kd = -float(np.polyfit(z, lp, 1)[0])
    return kd if 0.05 <= kd <= 4.5 else np.nan

def fit_two_layer_kdz(casts_df, z_col, par_col, z_split, z_edges_mid):
    kd_up, kd_lo = [], []
    for _, grp in casts_df.groupby("date"):
        z = grp[z_col].to_numpy(float)
        p = grp[par_col].to_numpy(float)
        ok = np.isfinite(z) & np.isfinite(p) & (z >= 0.25) & (p >= 5.0)
        if ok.sum() < 4: continue
        z, lp = z[ok], np.log(p[ok])
        u = z <= z_split
        l = z >= z_split * 0.75
        if u.sum() >= 3 and (z[u].max() - z[u].min()) >= 1.0:
            ku = -float(np.polyfit(z[u], lp[u], 1)[0])
            if 0.05 <= ku <= 4.5: kd_up.append(ku)
        if l.sum() >= 3 and (z[l].max() - z[l].min()) >= 1.5:
            kl = -float(np.polyfit(z[l], lp[l], 1)[0])
            if 0.05 <= kl <= 4.5: kd_lo.append(kl)
    if len(kd_up) < 5 or len(kd_lo) < 5:
        return None, np.nan, np.nan
    ku_med, kl_med = float(np.median(kd_up)), float(np.median(kd_lo))
    w_lo = 1.0 / (1.0 + np.exp(-(z_edges_mid - z_split) / max(0.5, 0.15 * z_split)))
    return ku_med * (1.0 - w_lo) + kl_med * w_lo, ku_med, kl_med

def o2_sat_mgL(T_c, p_kpa=101.325):
    T_k = np.asarray(T_c, dtype=np.float64) + 273.15
    ln_c = -139.34411 + 1.575701e5 / T_k - 6.642308e7 / (T_k ** 2) + 1.243800e10 / (T_k ** 3) - 8.621949e11 / (T_k ** 4)
    return np.exp(ln_c) * (p_kpa / 101.325)

def pad_wdict_list(wdicts, T_max):
    keys = ["tas", "sfcwind", "rsds", "rlds", "hurs", "pr", "ps_elev_kPa"]
    B = len(wdicts)
    out = {}
    for k in keys:
        arr = np.empty((T_max, B), dtype=np.float64)
        for b, wd in enumerate(wdicts):
            n = len(wd[k])
            arr[:n, b] = wd[k]
            if n < T_max:
                arr[n:, b] = wd[k][-1]
        out[k] = arr
    return out

def eval_casts(dates, z_mid, T_mod, O_mod, casts_df, z_col, t_col, o_col, eval_start_yr):
    t_obs, t_prd, o_obs, o_prd = [], [], [], []
    date_to_i = {d.date(): i for i, d in enumerate(dates)}
    for dt_val, grp in casts_df.groupby("date"):
        if pd.Timestamp(dt_val).year < eval_start_yr: continue
        ii = date_to_i.get(pd.Timestamp(dt_val).date())
        if ii is None: continue
        z = grp[z_col].to_numpy(float)
        tm = np.interp(z, z_mid, T_mod[ii])
        om = np.interp(z, z_mid, O_mod[ii])
        if t_col in grp.columns:
            tv = grp[t_col].to_numpy(float)
            okt = np.isfinite(tv) & np.isfinite(tm)
            t_obs.extend(tv[okt]); t_prd.extend(tm[okt])
        if o_col in grp.columns:
            ov = grp[o_col].to_numpy(float)
            oko = np.isfinite(ov) & np.isfinite(om)
            o_obs.extend(ov[oko]); o_prd.extend(om[oko])
    t_obs, t_prd = np.array(t_obs), np.array(t_prd)
    o_obs, o_prd = np.array(o_obs), np.array(o_prd)
    t_rmse = float(np.sqrt(np.mean((t_prd - t_obs) ** 2))) if len(t_obs) else np.nan
    o_rmse = float(np.sqrt(np.mean((o_prd - o_obs) ** 2))) if len(o_obs) else np.nan
    o_bias = float(np.mean(o_prd - o_obs)) if len(o_obs) else np.nan
    return t_rmse, o_rmse, o_bias, len(o_obs)

def main():
    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== v6 NW BATCHED 15-SITE BLIND CTD + 4-MODEL BENCHMARK + MN/FE REDOX + PAR Kd(z) ({dev}) ===", flush=True)

    fit1014 = pd.read_csv(DATA / "v6_geogate_eta_exact_1014_fit_manifest.csv")
    fit_la, fit_lo = fit1014["lat"].to_numpy(float), fit1014["lon"].to_numpy(float)

    # ------------------------------------------------------------------
    # PART A: Real Drinking-Water Reservoir Mn/Fe Redox Validation (P0-13 HARDENED!)
    # Explicitly separates hypolimnetic (Depth >= 5 m) from all-depth samples, logs exact 2015-2022 date span,
    # unique reservoir-days, separate FCR (HOx-managed) vs BVR (unmanaged), AND BOTH US EPA Secondary MCL
    # (0.05 Mn, 0.30 Fe) AND WHO 2022 provisional health guideline (0.08 mg/L Mn, noting soluble raw-water!).
    # ------------------------------------------------------------------
    met = pd.read_csv(RAW_OBS / "careylab_MakeEMLmetals_Metals_2014_2022.csv")
    hh = pd.read_csv(RAW_OBS / "careylab_handheld-sensors_2013_2025.csv")
    met["Date"] = pd.to_datetime(met["DateTime"], errors="coerce").dt.date
    hh["Date"] = pd.to_datetime(hh["DateTime"], errors="coerce").dt.date
    met["z_r"] = met["Depth_m"].round(0)
    hh["z_r"] = hh["Depth_m"].round(0)
    hh_sub = hh[hh["Site"] == 50].groupby(["Reservoir", "Date", "z_r"], as_index=False)[["DO_mgL", "Temp_C"]].mean()
    paired_all = met[met["Site"] == 50].merge(hh_sub, on=["Reservoir", "Date", "z_r"], how="inner").dropna(subset=["DO_mgL", "SMn_mgL", "SFe_mgL"])
    paired_hyp = paired_all[paired_all["Depth_m"] >= 5.0].copy()
    redox_rows = []
    bins = [("DO >= 4.0", 4.0, 99.0), ("2.0 <= DO < 4.0", 2.0, 4.0), ("1.0 <= DO < 2.0", 1.0, 2.0), ("DO < 1.0 (Anoxia)", -1.0, 1.0)]
    for depth_scope, df_src in [("HYPOLIMNION_GE_5M", paired_hyp), ("ALL_DEPTHS", paired_all)]:
        for res_scope in ["BOTH_FCR_BVR", "FCR_HOx", "BVR_Unmanaged"]:
            if res_scope == "BOTH_FCR_BVR":
                sub = df_src
            elif res_scope == "FCR_HOx":
                sub = df_src[df_src["Reservoir"] == "FCR"]
            else:
                sub = df_src[df_src["Reservoir"] == "BVR"]
            for blab, lo, hi in bins:
                g = sub[(sub["DO_mgL"] >= lo) & (sub["DO_mgL"] < hi)]
                if len(g) == 0: continue
                n_days = int(g[["Reservoir", "Date"]].drop_duplicates().shape[0])
                redox_rows.append({
                    "depth_scope": depth_scope, "reservoir_scope": res_scope, "do_bin": blab,
                    "n_paired_samples": int(len(g)), "n_unique_res_days": n_days,
                    "date_min": str(g["Date"].min()), "date_max": str(g["Date"].max()),
                    "median_SMn_mgL": round(float(g["SMn_mgL"].median()), 4),
                    "p90_SMn_mgL": round(float(g["SMn_mgL"].quantile(0.9)), 4),
                    "exceed_EPA_SMn_005_pct": round(100.0 * float((g["SMn_mgL"] > 0.05).mean()), 1),
                    "exceed_WHO_SMn_008_pct": round(100.0 * float((g["SMn_mgL"] > 0.08).mean()), 1),
                    "median_SFe_mgL": round(float(g["SFe_mgL"].median()), 4),
                    "p90_SFe_mgL": round(float(g["SFe_mgL"].quantile(0.9)), 4),
                    "exceed_EPA_SFe_030_pct": round(100.0 * float((g["SFe_mgL"] > 0.30).mean()), 1),
                })
    df_redox = pd.DataFrame(redox_rows)
    df_redox.to_csv(OUT_DATA / "v6_reservoir_mn_fe_redox_validation.csv", index=False)
    print(f"[PART A {time.perf_counter()-t0:.1f}s] Saved Mn/Fe redox validation: HYP>=5m N={len(paired_hyp)} ({paired_hyp[['Reservoir','Date']].drop_duplicates().shape[0]} res-days), ALL N={len(paired_all)} ({paired_all['Date'].min()}..{paired_all['Date'].max()}).", flush=True)

    # ------------------------------------------------------------------
    # PART B: Prepare ALL 8 New Strictly Blind Sites
    # ------------------------------------------------------------------
    nz_prof = pd.read_csv(NZ_PROF_P)
    biwa = pd.read_csv(BIWA_P)
    hh["date"] = pd.to_datetime(hh["DateTime"], errors="coerce").dt.date
    hh["month"] = pd.to_datetime(hh["DateTime"], errors="coerce").dt.month
    hh_s50 = hh[hh["Site"] == 50].copy()

    def site_par_kd(df_s, zc, pc):
        kds = [fit_par_kd(g[zc], g[pc]) for _, g in df_s.groupby("date")]
        kds = [x for x in kds if np.isfinite(x)]
        return float(np.median(kds)), len(kds)

    kd_bvr, npar_bvr = site_par_kd(hh_s50[hh_s50["Reservoir"] == "BVR"], "Depth_m", "PAR_umolm2s")
    kd_fcr, npar_fcr = site_par_kd(hh_s50[hh_s50["Reservoir"] == "FCR"], "Depth_m", "PAR_umolm2s")
    kd_ccr, npar_ccr = site_par_kd(hh_s50[hh_s50["Reservoir"] == "CCR"], "Depth_m", "PAR_umolm2s")

    d_va, w_va = load_power_weather(CTD_W / "power_va_reservoirs_20120101_20251231.json", 507.0, "2012-01-01", "2025-12-31")
    d_rot, w_rot = load_power_weather(CTD_W / "power_nz_rotoiti_2001_2016.json", 279.0, "2001-01-01", "2016-12-31")
    d_tau, w_tau = load_power_weather(CTD_W / "power_nz_taupo_2002_2014.json", 356.0, "2002-01-01", "2014-12-31")
    d_biw, w_biw = load_power_weather(CTD_W / "power_jp_biwa_2003_2024.json", 85.0, "2003-01-01", "2024-12-31")

    biwa_rows = []
    for _, r in biwa.iterrows():
        z_obs_bot = float(r["zmax"]) if pd.notna(r.get("zmax")) else 85.0
        biwa_rows.append({"date": pd.Timestamp(r["date"]).date(), "z_m": 1.0, "T_c": float(r["t_surf"]), "DO": float(r["do_surf"])})
        biwa_rows.append({"date": pd.Timestamp(r["date"]).date(), "z_m": z_obs_bot, "T_c": float(r["t_bot"]), "DO": float(r["do_bot"])})

    new_sites = [
        dict(key="bvr_va", name="Beaverdam Reservoir (USA, Unmanaged Drinking-Water Res.)", continent="North America",
             hemi="NH", is_reservoir=1, is_hox_managed=0, cal_grp="va", lat=37.313, lon=-79.816, elev=587.0, H=13.0, Hbar=5.16, A0=0.271e6,
             kd=kd_bvr, kd_prov=f"CareyLabVT YSI-PAR (n={npar_bvr} casts, 2014-2025)", fsed=-40.0,
             fsed_prov="External eutrophic reservoir prior (Carey et al. 2022; unmanaged)",
             dates=d_va, wdict=w_va, eval_y0=2014,
             casts=hh_s50[hh_s50["Reservoir"] == "BVR"].copy(), zc="Depth_m", tc="Temp_C", oc="DO_mgL", pc="PAR_umolm2s", bathy_src="surveyed_careylab_2024"),
        dict(key="fcr_va", name="Falling Creek Reservoir (USA, HOx-Managed Drinking-Water Res.)", continent="North America",
             hemi="NH", is_reservoir=1, is_hox_managed=1, cal_grp="va", lat=37.303, lon=-79.837, elev=507.0, H=10.5, Hbar=4.03, A0=0.0818e6,
             kd=kd_fcr, kd_prov=f"CareyLabVT YSI-PAR (n={npar_fcr} casts, 2013-2025)", fsed=-40.0,
             fsed_prov="External unoxygenated FCR SOD prior (Gerling et al. 2014; artificial HOx active in managed summers)",
             dates=d_va, wdict=w_va, eval_y0=2014,
             casts=hh_s50[hh_s50["Reservoir"] == "FCR"].copy(), zc="Depth_m", tc="Temp_C", oc="DO_mgL", pc="PAR_umolm2s", bathy_src="surveyed_careylab_2024"),
        dict(key="ccr_va", name="Carvins Cove Reservoir (USA, Municipal Drinking-Water Res.)", continent="North America",
             hemi="NH", is_reservoir=1, is_hox_managed=0, cal_grp="va", lat=37.370, lon=-79.958, elev=357.0, H=23.0, Hbar=9.29, A0=2.476e6,
             kd=kd_ccr, kd_prov=f"CareyLabVT YSI-PAR (n={npar_ccr} casts, 2016-2025)", fsed=-25.0,
             fsed_prov="External mesotrophic municipal reservoir prior (CareyLabVT CCR; unmanaged)",
             dates=d_va, wdict=w_va, eval_y0=2016,
             casts=hh_s50[hh_s50["Reservoir"] == "CCR"].copy(), zc="Depth_m", tc="Temp_C", oc="DO_mgL", pc="PAR_umolm2s", bathy_src="surveyed_careylab_2024"),
        dict(key="rotoiti_nz", name="Lake Rotoiti (NZ, SH Warm-Monomictic)", continent="Oceania (SH)",
             hemi="SH", is_reservoir=0, is_hox_managed=0, cal_grp="rot", lat=-38.037, lon=176.415, elev=279.0, H=101.0, Hbar=31.5, A0=34.3e6,
             kd=0.417, kd_prov="LERNZdb in-situ PAR (n=141 casts)", fsed=-35.0,
             fsed_prov="External mesotrophic-eutrophic volcanic prior (Hamilton et al. 2010)",
             dates=d_rot, wdict=w_rot, eval_y0=2003,
             casts=nz_prof[nz_prof["lake"] == "Lake Rotoiti"].copy(), zc="z_bin", tc="temp", oc="do_mgL", pc="par", bathy_src="insitu_lernzdb"),
        dict(key="taupo_nz", name="Lake Taupo (NZ, SH Ultra-Deep Oligotrophic)", continent="Oceania (SH)",
             hemi="SH", is_reservoir=0, is_hox_managed=0, cal_grp="tau", lat=-38.768, lon=175.908, elev=356.0, H=160.0, Hbar=91.0, A0=616.0e6,
             kd=0.116, kd_prov="LERNZdb in-situ PAR (n=43 casts)", fsed=-10.0,
             fsed_prov="External ultra-oligotrophic prior (Spigel et al. 2005)",
             dates=d_tau, wdict=w_tau, eval_y0=2004,
             casts=nz_prof[nz_prof["lake"] == "Lake Taupo"].copy(), zc="z_bin", tc="temp", oc="do_mgL", pc="par", bathy_src="insitu_lernzdb"),
        dict(key="okareka_nz", name="Lake Okareka (NZ, SH Warm-Monomictic)", continent="Oceania (SH)",
             hemi="SH", is_reservoir=0, is_hox_managed=0, cal_grp="rot", lat=-38.170, lon=176.360, elev=355.0, H=34.0, Hbar=20.0, A0=3.5e6,
             kd=0.331, kd_prov="LERNZdb in-situ PAR (n=51 casts)", fsed=-25.0,
             fsed_prov="External mesotrophic volcanic prior (LERNZdb)",
             dates=d_rot, wdict=w_rot, eval_y0=2003,
             casts=nz_prof[nz_prof["lake"] == "Lake Okareka"].copy(), zc="z_bin", tc="temp", oc="do_mgL", pc="par", bathy_src="insitu_lernzdb"),
        dict(key="rotoma_nz", name="Lake Rotoma (NZ, SH Clear Warm-Monomictic)", continent="Oceania (SH)",
             hemi="SH", is_reservoir=0, is_hox_managed=0, cal_grp="rot", lat=-38.049, lon=176.586, elev=313.0, H=83.0, Hbar=36.9, A0=11.1e6,
             kd=0.137, kd_prov="LERNZdb in-situ PAR (n=49 casts)", fsed=-15.0,
             fsed_prov="External oligotrophic volcanic prior (LERNZdb)",
             dates=d_rot, wdict=w_rot, eval_y0=2004,
             casts=nz_prof[nz_prof["lake"] == "Lake Rotoma"].copy(), zc="z_bin", tc="temp", oc="do_mgL", pc="par", bathy_src="insitu_lernzdb"),
        dict(key="biwa_jp", name="Lake Biwa North Basin (Japan, Asia Deep Warm-Monomictic)", continent="Asia",
             hemi="NH", is_reservoir=0, is_hox_managed=0, cal_grp="biw", lat=35.33, lon=136.10, elev=85.0, H=90.0, Hbar=41.0, A0=670.0e6,
             kd=0.35, kd_prov="LBERI published Secchi/PAR climatology (Kumagai et al. 2003)", fsed=-18.0,
             fsed_prov="External mesotrophic deep-lake prior (Yamada et al. 2021)",
             dates=d_biw, wdict=w_biw, eval_y0=2005,
             casts=pd.DataFrame(biwa_rows), zc="z_m", tc="T_c", oc="DO", pc=None, bathy_src="insitu_lberi"),
    ]
    S = len(new_sites)
    # Pre-process casts, anti-leakage distances, vertical Kd(z) profiles, seasonal Kd(t) arrays, and obs spring inits
    g_8 = so.make_geometry([s["H"] for s in new_sites], [s["Hbar"] for s in new_sites], [s["A0"] for s in new_sites], n=32, device="cpu")
    z_mids = g_8["z"].numpy()  # (8, 32)
    for si, st in enumerate(new_sites):
        dmin_1014 = float(np.min(haversine_km(st["lat"], st["lon"], fit_la, fit_lo)))
        assert dmin_1014 >= 20.0, f"Anti-leakage violation for {st['key']}: {dmin_1014} km!"
        st["dmin_1014"] = dmin_1014
        st["z_mid"] = z_mids[si]
        cdf = st["casts"].copy()
        cdf["date"] = pd.to_datetime(cdf["date"]).dt.date
        cdf["year"] = pd.to_datetime(cdf["date"]).dt.year
        cdf["month"] = pd.to_datetime(cdf["date"]).dt.month
        cdf = cdf[cdf["year"] >= st["eval_y0"] - (0 if st["hemi"] == "NH" else 1)].copy()
        st["cdf"] = cdf
        st["p_kpa"] = 101.325 * math.exp(-st["elev"] / 8434.5)
        # P0-06 FIX: Ensure site-specific elevation pressure in weather forcing (never reused across elevations!)
        st["wdict"] = {k: (np.full(len(v), st["p_kpa"], dtype=np.float64) if k == "ps_elev_kPa" else v.copy()) for k, v in st["wdict"].items()}
        st["t0_val"] = float(np.clip(np.mean(st["wdict"]["tas"][:60]), 2.0, 14.0))
        st["o0_val"] = float(o2_sat_mgL(st["t0_val"], st["p_kpa"]))
        # Fit vertical Kd(z) & seasonal Kd(t) from measured PAR
        if st["pc"] is not None and st["pc"] in cdf.columns:
            kp, ku, kl = fit_two_layer_kdz(cdf, st["zc"], st["pc"], 0.35 * st["H"], st["z_mid"])
            st["k_prof"], st["ku"], st["kl"] = kp, ku, kl
            mo_kds = {}
            for mo, mg in cdf.groupby("month"):
                km, nkm = site_par_kd(mg, st["zc"], st["pc"])
                if nkm >= 2 and np.isfinite(km): mo_kds[int(mo)] = km
            if len(mo_kds) >= 3:
                ka = np.array([mo_kds.get(m, st["kd"]) for m in range(1, 13)], dtype=np.float64)
                d_wt = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64)
                st["kd_monthly"] = ka * (st["kd"] / float(np.sum(ka * d_wt) / np.sum(d_wt)))
            else:
                st["kd_monthly"] = None
        else:
            st["k_prof"], st["ku"], st["kl"], st["kd_monthly"] = None, np.nan, np.nan, None
        # Extract observed spring DO profiles for M3
        is_nh = (st["hemi"] == "NH")
        spr_months = {3, 4, 5} if is_nh else {9, 10, 11}
        obs_spr_inits = {}
        for yr, yg in cdf[cdf["month"].isin(spr_months)].groupby("year"):
            for dt_c, cg in yg.groupby("date"):
                ok = cg[[st["zc"], st["oc"]]].dropna().sort_values(st["zc"])
                if len(ok) >= 2:
                    obs_spr_inits[int(yr)] = (dt_c, ok[st["zc"]].to_numpy(float), ok[st["oc"]].to_numpy(float))
                    break
        st["obs_spr_inits"] = obs_spr_inits

    # ------------------------------------------------------------------
    # GPU BATCH 1 (B=40): ALL 8 sites x [1.0x rw02, 0.7x rw02, 1.4x rw02, vert Kd(z) rw02, 1.0x rw00] in ONE GPU call!
    # ------------------------------------------------------------------
    T_max = max(len(s["dates"]) for s in new_sites)
    print(f"[GPU BATCH 1] Launching B=40 (8 sites x 5 variants incl. rw20=0.00 paired sens., T_max={T_max} d) on {dev}...", flush=True)
    Hs, Hbs, A0s, t0s, o0s, kds, fseds, rw20s, wdicts_b1, kprofs = [], [], [], [], [], [], [], [], [], []
    for variant in ("cont_1p0", "cont_0p7", "cont_1p4", "vert_kdz", "cont_rw00"):
        for st in new_sites:
            Hs.append(st["H"]); Hbs.append(st["Hbar"]); A0s.append(st["A0"])
            t0s.append(st["t0_val"]); o0s.append(st["o0_val"]); kds.append(st["kd"])
            mult = 0.7 if variant == "cont_0p7" else (1.4 if variant == "cont_1p4" else 1.0)
            fseds.append(abs(st["fsed"]) * mult * 0.032)
            rw20s.append(0.00 if variant == "cont_rw00" else 0.02)
            wdicts_b1.append(st["wdict"])
            if variant == "vert_kdz" and st["k_prof"] is not None:
                kprofs.append(st["k_prof"])
            else:
                kprofs.append(np.full(32, st["kd"], dtype=np.float64))
    g32 = so.make_geometry(Hs, Hbs, A0s, n=32, device=dev)
    s0_32 = so.make_initial_state(g32, T0=np.array(t0s), O2_0=np.array(o0s))
    f32 = pad_wdict_list(wdicts_b1, T_max)
    # P0-06 + Sec C FIX: Production r_w20 = 0.02 primary + paired r_w20 = 0.00 respiration sensitivity!
    r32 = so.rollout_daily(
        g32, s0_32, f32, kds,
        oxy_params=dict(f_sed20=np.array(fseds), r_w20=np.array(rw20s), p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True),
        eta_spec="geogate_frozen", substeps=48, record_profiles=True, kd_profile=np.array(kprofs),
    )
    print(f"  [GPU BATCH 1 DONE in {time.perf_counter()-t0:.1f}s!]", flush=True)

    # ------------------------------------------------------------------
    # GPU BATCH 2 (3 tiny exact-calendar groups): Measured-PAR Matched-Mean Seasonal Kd(t) (r_w20=0.02!)
    # ------------------------------------------------------------------
    print(f"[GPU BATCH 2] Running exact-calendar Measured-PAR Seasonal Kd(t) groups...", flush=True)
    seas_res = {}
    for grp_k in ("va", "rot", "tau"):
        g_idx = [i for i, s in enumerate(new_sites) if s["cal_grp"] == grp_k and s["kd_monthly"] is not None]
        if not g_idx: continue
        dts = new_sites[g_idx[0]]["dates"]
        dm = dts.month.to_numpy(dtype=np.int32)
        gg = so.make_geometry([new_sites[i]["H"] for i in g_idx], [new_sites[i]["Hbar"] for i in g_idx], [new_sites[i]["A0"] for i in g_idx], n=32, device=dev)
        s0g = so.make_initial_state(gg, T0=np.array([new_sites[i]["t0_val"] for i in g_idx]), O2_0=np.array([new_sites[i]["o0_val"] for i in g_idx]))
        fg = pad_wdict_list([new_sites[i]["wdict"] for i in g_idx], len(dts))
        kdm_mat = np.column_stack([new_sites[i]["kd_monthly"] for i in g_idx])  # (12, Bg)
        rg = so.rollout_daily(
            gg, s0g, fg, [new_sites[i]["kd"] for i in g_idx],
            oxy_params=dict(f_sed20=np.array([abs(new_sites[i]["fsed"]) * 0.032 for i in g_idx]), r_w20=0.02, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True),
            eta_spec="geogate_frozen", substeps=48, record_profiles=True, kd_monthly=kdm_mat, dates_month=dm,
        )
        for loc_j, si in enumerate(g_idx):
            seas_res[si] = (rg["T_prof"][:, loc_j, :], rg["O_prof"][:, loc_j, :])
    print(f"  [GPU BATCH 2 DONE in {time.perf_counter()-t0:.1f}s!]", flush=True)

    # ------------------------------------------------------------------
    # GPU BATCH 3 (B=24): ALL 8 sites x [M2 Reset rw02, M3 Obs-Spring rw02, M2 Reset rw00] in ONE chunked GPU call!
    # ------------------------------------------------------------------
    print(f"[GPU BATCH 3] Running B=24 (8 sites x [M2 Reset rw02, M3 Obs-Spring rw02, M2 Reset rw00])...", flush=True)
    # Build per-column reset event dictionary: events[day_idx] = list of (col_b, mode, o_vec_or_None)
    events = {}
    for si, st in enumerate(new_sites):
        n_d = len(st["dates"])
        Tb = r32["T_prof"][:n_d, si, :]
        ib = r32["ice_m"][:n_d, si]
        years = st["dates"].year.to_numpy()
        doy = st["dates"].day_of_year.to_numpy()
        is_nh = (st["hemi"] == "NH")
        # Col si = M2 Spring 100% Saturation Reset (rw02) & Col 2*S + si = M2 Reset (rw00)
        for yr in np.unique(years)[1:]:
            if is_nh:
                idxs = np.where((years == yr) & (doy >= 60) & (doy <= 200))[0]
                fb = np.where((years == yr) & (doy == 125))[0]
            else:
                idxs = np.where(((years == yr - 1) & (doy >= 244)) | ((years == yr) & (doy <= 15)))[0]
                fb = np.where((years == yr - 1) & (doy == 305))[0]
            ch, cc = None, 0
            for ii in idxs:
                if ib[ii] < 0.01 and (Tb[ii, 0] - Tb[ii, -1]) >= 1.5:
                    cc += 1
                    if cc >= 3: ch = int(ii - 2); break
                else: cc = 0
            if ch is None and len(fb): ch = int(fb[0])
            if ch is not None and 0 < ch < n_d:
                events.setdefault(ch, []).append((si, "sat", None))
                events.setdefault(ch, []).append((2 * S + si, "sat", None))
        # Col S + si = M3 Observed Spring-DO Profile Init (rw02)
        for yr, (obs_dt, obs_z, obs_o) in st["obs_spr_inits"].items():
            idx = int(np.argmin(np.abs((st["dates"] - pd.Timestamp(obs_dt)).days)))
            if 0 < idx < n_d:
                events.setdefault(idx, []).append((S + si, "obs", np.interp(st["z_mid"], obs_z, obs_o)))

    g16 = so.make_geometry([s["H"] for s in new_sites] * 3, [s["Hbar"] for s in new_sites] * 3, [s["A0"] for s in new_sites] * 3, n=32, device=dev)
    s16 = so.make_initial_state(g16, T0=np.array([s["t0_val"] for s in new_sites] * 3), O2_0=np.array([s["o0_val"] for s in new_sites] * 3))
    f16_np = pad_wdict_list([s["wdict"] for s in new_sites] * 3, T_max)
    f16_t = {k: torch.tensor(v, dtype=torch.float64, device=dev).contiguous() for k, v in f16_np.items()}
    ox16 = dict(f_sed20=np.array([abs(s["fsed"]) * 0.032 for s in new_sites] * 3), r_w20=np.array([0.02] * (2 * S) + [0.00] * S), p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True)
    prep16 = so.prepare_column(g16, [s["kd"] for s in new_sites] * 3, oxy_params=ox16, substeps=48)
    qa16, rhoa16 = so._atmosphere(f16_t)
    qa16, rhoa16 = qa16.contiguous(), rhoa16.contiguous()
    eta_m, eta_c0, eta_c1 = so._parse_eta_spec("geogate_frozen")
    mod = so._get_fused_cuda(dev)
    out_T16 = torch.empty((T_max, 3 * S, 32), dtype=torch.float64, device=dev)
    out_O16 = torch.empty((T_max, 3 * S, 32), dtype=torch.float64, device=dev)
    dum16 = tuple(torch.empty((T_max, 3 * S), dtype=torch.float64, device=dev) for _ in range(13))
    cut_days = sorted(events.keys())
    bounds = [0] + cut_days + [T_max]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        if b0 in events:
            for col_b, mode, o_vec in events[b0]:
                si_loc = col_b % S
                st = new_sites[si_loc]
                if mode == "sat":
                    cs = o2_sat_mgL(s16["T"][col_b].cpu().numpy(), st["p_kpa"])
                    o_new = s16["O2"][col_b].cpu().numpy().copy()
                    o_new[st["z_mid"] >= 0.55 * st["H"]] = cs[st["z_mid"] >= 0.55 * st["H"]]
                    s16["O2"][col_b] = torch.tensor(o_new, dtype=torch.float64, device=dev)
                elif mode == "obs":
                    s16["O2"][col_b] = torch.tensor(np.clip(o_vec, 0.0, 20.0), dtype=torch.float64, device=dev)
        if b1 > b0:
            mod.rollout_chunk_inplace(g16, s16, prep16, f16_t, qa16, rhoa16, eta_m, eta_c0, eta_c1, dum16, out_T16, out_O16, True, b0, b1 - b0)
    O16_np = out_O16.cpu().numpy()
    print(f"  [GPU BATCH 3 DONE in {time.perf_counter()-t0:.1f}s!]", flush=True)

    # ------------------------------------------------------------------
    # PART C & D: Evaluate All 8 Sites Against Observations + Assemble 15-Site Master Table
    # ------------------------------------------------------------------
    summary_rows, bench_rows, opt_diag_rows = [], [], []
    for si, st in enumerate(new_sites):
        n_d = len(st["dates"])
        z_mid = st["z_mid"]
        cdf = st["cdf"]
        is_nh = (st["hemi"] == "NH")
        T_cont = r32["T_prof"][:n_d, si, :]
        O_cont = r32["O_prof"][:n_d, si, :]
        O_lo = r32["O_prof"][:n_d, S + si, :]
        O_hi = r32["O_prof"][:n_d, 2 * S + si, :]
        T_kdz = r32["T_prof"][:n_d, 3 * S + si, :]
        O_kdz = r32["O_prof"][:n_d, 3 * S + si, :]
        O_rw00 = r32["O_prof"][:n_d, 4 * S + si, :]
        O_rst = O16_np[:n_d, si, :]
        O_obsinit = O16_np[:n_d, S + si, :] if len(st["obs_spr_inits"]) >= 2 else None
        O_rst_rw00 = O16_np[:n_d, 2 * S + si, :]

        t_rmse, o_rmse, o_bias, n_obs = eval_casts(st["dates"], z_mid, T_cont, O_cont, cdf, st["zc"], st["tc"], st["oc"], st["eval_y0"])
        _, o_rmse_lo, _, _ = eval_casts(st["dates"], z_mid, T_cont, O_lo, cdf, st["zc"], st["tc"], st["oc"], st["eval_y0"])
        _, o_rmse_hi, _, _ = eval_casts(st["dates"], z_mid, T_cont, O_hi, cdf, st["zc"], st["tc"], st["oc"], st["eval_y0"])
        _, o_rmse_rw00, o_bias_rw00, _ = eval_casts(st["dates"], z_mid, T_cont, O_rw00, cdf, st["zc"], st["tc"], st["oc"], st["eval_y0"])
        _, o_rmse_rst, o_bias_rst, _ = eval_casts(st["dates"], z_mid, T_cont, O_rst, cdf, st["zc"], st["tc"], st["oc"], st["eval_y0"])
        if O_obsinit is not None:
            _, o_rmse_obsinit, o_bias_obsinit, _ = eval_casts(st["dates"], z_mid, T_cont, O_obsinit, cdf, st["zc"], st["tc"], st["oc"], st["eval_y0"])
        else:
            o_rmse_obsinit, o_bias_obsinit = np.nan, np.nan

        # P0-03 FIX: STRICT ECOLOGICAL-YEAR CHRONOLOGY + EXACT DEPTH-MATCHED TARGET SUPPORT!
        # NH eco_yr Y: preceding spring Mar-May(Y) & winter-spring Jan-Apr(Y) -> following summer Jul-Sep(Y)
        # SH eco_yr Y: preceding spring Sep-Nov(Y-1) & winter-spring Jul-Oct(Y-1) -> following summer Jan-Mar(Y)
        spr_months = {3, 4, 5} if is_nh else {9, 10, 11}
        sum_months = {7, 8, 9} if is_nh else {1, 2, 3}
        z_bot_thr = 0.72 * st["H"]
        date_to_i = {d.date(): i for i, d in enumerate(st["dates"])}

        # Assign explicit eco_year to every cast row (SH months >= 6 belong to NEXT ecological year Y+1!)
        cdf_eco = cdf.copy()
        cdf_eco["eco_year"] = np.where((not is_nh) & (cdf_eco["month"] >= 6), cdf_eco["year"] + 1, cdf_eco["year"])

        def matched_depth_min(sub_df, O_prof_mat):
            """Interpolate modeled profile at the EXACT observed (date, z_obs) points and take min -> exact support parity!"""
            vals = []
            for dt_c, cg in sub_df.groupby("date"):
                ii = date_to_i.get(dt_c)
                if ii is None: continue
                zz = cg[st["zc"]].to_numpy(float)
                oo = np.interp(zz, z_mid, O_prof_mat[ii])
                vals.extend(oo[np.isfinite(oo)])
            return float(np.min(vals)) if vals else np.nan

        yr_records = []
        for eyr, yg in cdf_eco.groupby("eco_year"):
            if int(eyr) < st["eval_y0"]: continue
            spr_g = yg[yg["month"].isin(spr_months) & (yg[st["zc"]] >= z_bot_thr)].dropna(subset=[st["oc"]])
            sum_g = yg[yg["month"].isin(sum_months) & (yg[st["zc"]] >= z_bot_thr)].dropna(subset=[st["oc"]])
            if len(sum_g) == 0: continue
            # Hard causality check: every spring cast MUST strictly precede the earliest summer cast!
            if len(spr_g):
                assert spr_g["date"].max() < sum_g["date"].min(), f"Causality violation in {st['key']} eco_yr={eyr}!"
            obs_sum_do = float(sum_g[st["oc"]].min())
            obs_spr_do = float(spr_g[st["oc"]].median()) if len(spr_g) else np.nan
            m1_sum = matched_depth_min(sum_g, O_cont)
            m2_sum = matched_depth_min(sum_g, O_rst)
            m3_sum = matched_depth_min(sum_g, O_obsinit) if (O_obsinit is not None and len(spr_g) > 0) else np.nan
            m1_rw00_sum = matched_depth_min(sum_g, O_rw00)
            m2_rw00_sum = matched_depth_min(sum_g, O_rst_rw00)
            m1_lo_sum = matched_depth_min(sum_g, O_lo)
            m1_hi_sum = matched_depth_min(sum_g, O_hi)
            if not np.isfinite(m1_sum): continue
            # STRICT PRECEDING winter-spring air temperature!
            if is_nh:
                w_mask = (st["dates"].year == eyr) & (st["dates"].month.isin([1, 2, 3, 4]))
            else:
                w_mask = (st["dates"].year == eyr - 1) & (st["dates"].month.isin([7, 8, 9, 10]))
            t_ws = float(np.mean(st["wdict"]["tas"][w_mask])) if w_mask.any() else np.nan
            if w_mask.any():
                assert st["dates"][w_mask].max().date() < sum_g["date"].min(), f"Future-weather leakage in {st['key']} eco_yr={eyr}!"
            yr_records.append({
                "site_key": st["key"], "site_name": st["name"], "continent": st["continent"],
                "is_reservoir": st["is_reservoir"], "is_hox_managed": st["is_hox_managed"],
                "year": int(eyr), "obs_spr_do": obs_spr_do, "obs_sum_do_min": obs_sum_do, "t_ws_C": t_ws,
                "m1_cont_do_min": m1_sum, "m2_reset_do_min": m2_sum, "m3_obsspr_do_min": m3_sum,
                "m1_rw00_do_min": m1_rw00_sum, "m2_rw00_do_min": m2_rw00_sum,
                "m1_fsed_lo_min": m1_lo_sum, "m1_fsed_hi_min": m1_hi_sum,
                "reset_err_mgL": m2_sum - obs_sum_do, "cont_err_mgL": m1_sum - obs_sum_do,
                "cont_rw00_err_mgL": m1_rw00_sum - obs_sum_do, "reset_rw00_err_mgL": m2_rw00_sum - obs_sum_do,
                "obsspr_err_mgL": m3_sum - obs_sum_do if np.isfinite(m3_sum) else np.nan,
            })
        df_yr = pd.DataFrame(yr_records)
        if len(df_yr) >= 5 and df_yr["obs_spr_do"].notna().sum() >= 5:
            valid_m4 = df_yr.dropna(subset=["obs_spr_do", "obs_sum_do_min", "t_ws_C"]).copy()
            preds_m4 = {}
            for idx_i in valid_m4.index:
                tr = valid_m4.drop(index=idx_i)
                X_tr = np.column_stack([np.ones(len(tr)), tr["obs_spr_do"].values, tr["t_ws_C"].values])
                beta = np.linalg.lstsq(X_tr, tr["obs_sum_do_min"].values, rcond=None)[0]
                x_te = np.array([1.0, valid_m4.at[idx_i, "obs_spr_do"], valid_m4.at[idx_i, "t_ws_C"]])
                preds_m4[idx_i] = float(np.clip(x_te @ beta, 0.0, 16.0))
            df_yr["m4_empmem_do_min"] = df_yr.index.map(preds_m4)
            df_yr["empmem_err_mgL"] = df_yr["m4_empmem_do_min"] - df_yr["obs_sum_do_min"]
        else:
            df_yr["m4_empmem_do_min"] = np.nan
            df_yr["empmem_err_mgL"] = np.nan
        bench_rows.extend(df_yr.to_dict("records"))

        # Measured-PAR vertical Kd(z) & seasonal Kd(t) diagnostic
        if st["pc"] is not None:
            if si in seas_res:
                tr_kdt, or_kdt, _, _ = eval_casts(st["dates"], z_mid, seas_res[si][0], seas_res[si][1], cdf, st["zc"], st["tc"], st["oc"], st["eval_y0"])
            else:
                tr_kdt, or_kdt = np.nan, np.nan
            if st["k_prof"] is not None:
                tr_kdz, or_kdz, _, _ = eval_casts(st["dates"], z_mid, T_kdz, O_kdz, cdf, st["zc"], st["tc"], st["oc"], st["eval_y0"])
                dT_max_kdz = float(np.max(np.abs(T_kdz - T_cont)))
                dO_max_kdz = float(np.max(np.abs(O_kdz - O_cont)))
            else:
                tr_kdz, or_kdz, dT_max_kdz, dO_max_kdz = np.nan, np.nan, np.nan, np.nan
            opt_diag_rows.append({
                "site_key": st["key"], "site_name": st["name"], "is_reservoir": st["is_reservoir"],
                "kd_const_m1": round(st["kd"], 4), "kd_upper_m1": round(st["ku"], 4) if np.isfinite(st["ku"]) else np.nan,
                "kd_lower_m1": round(st["kl"], 4) if np.isfinite(st["kl"]) else np.nan,
                "T_rmse_const": round(t_rmse, 3), "T_rmse_seasonal_kdt": round(tr_kdt, 3) if np.isfinite(tr_kdt) else np.nan,
                "T_rmse_vertical_kdz": round(tr_kdz, 3) if np.isfinite(tr_kdz) else np.nan,
                "O2_rmse_const": round(o_rmse, 3), "O2_rmse_seasonal_kdt": round(or_kdt, 3) if np.isfinite(or_kdt) else np.nan,
                "O2_rmse_vertical_kdz": round(or_kdz, 3) if np.isfinite(or_kdz) else np.nan,
                "max_dT_kdz_vs_const_C": round(dT_max_kdz, 3) if np.isfinite(dT_max_kdz) else np.nan,
                "max_dO_kdz_vs_const_mgL": round(dO_max_kdz, 3) if np.isfinite(dO_max_kdz) else np.nan,
            })

        summary_rows.append({
            "site_key": st["key"], "site_name": st["name"], "continent": st["continent"], "hemisphere": st["hemi"],
            "lat": round(float(st["lat"]), 4), "lon": round(float(st["lon"]), 4),
            "validation_config": "production_rw20_0.02_snowfree",
            "is_reservoir": st["is_reservoir"], "is_hox_managed": st["is_hox_managed"], "bathymetry_source": st["bathy_src"],
            "min_dist_1014_fit_km": round(st["dmin_1014"], 1),
            "n_casts": int(cdf["date"].nunique()), "n_obs_do": int(n_obs),
            "years": f"{int(cdf['year'].min())}-{int(cdf['year'].max())}",
            "H_m": st["H"], "Hbar_m": st["Hbar"], "A0_km2": round(st["A0"] / 1e6, 4),
            "kd_m1": round(st["kd"], 4), "kd_provenance": st["kd_prov"],
            "fsed_mmol": st["fsed"], "fsed_provenance": st["fsed_prov"],
            "T_rmse_gg": round(t_rmse, 2), "O2_rmse_gg_cont": round(o_rmse, 2),
            "O2_rmse_gg_fsed_lo": round(o_rmse_lo, 2), "O2_rmse_gg_fsed_hi": round(o_rmse_hi, 2),
            "O2_bias_gg_cont": round(o_bias, 2),
            "O2_rmse_gg_rw00": round(o_rmse_rw00, 2), "O2_bias_gg_rw00": round(o_bias_rw00, 2),
            "O2_rmse_gg_rw00_snow": np.nan,
            "O2_rmse_spring_reset": round(o_rmse_rst, 2), "O2_bias_spring_reset": round(o_bias_rst, 2),
            "O2_rmse_obs_spring_init": round(o_rmse_obsinit, 2) if np.isfinite(o_rmse_obsinit) else np.nan,
        })
        print(f"  [{st['key']:10s}] T={t_rmse:.2f} C | O2 Cont={o_rmse:.2f} [{o_rmse_lo:.2f}-{o_rmse_hi:.2f}] vs Rst={o_rmse_rst:.2f} vs ObsSpr={o_rmse_obsinit:.2f} (n={n_obs})", flush=True)

    # Append the 7 audited European lakes -> 15-site master table
    # EXACT PRODUCTION PARITY (P0-06): use snow-free r_w20=0.02 columns (T_rmse_gg, O2_rmse_gg_rw02, O2_bias_gg_rw02)
    # and archive O2_rmse_gg_snow (r_w20=0.00 + snow sensitivity) transparently in O2_rmse_gg_rw00_snow!
    v5_7 = pd.read_csv(DATA / "ng95_ctd_validation_7lakes_summary.csv")
    eu_meta = {
        "murten": (46.93, 7.08, 23.3, 22.8, "Eawag/Canton Fribourg Secchi climatology (Bührer & Ambühl 2001)", "External eutrophic Swiss plateau prior (Müller et al. 2012)"),
        "biel": (47.08, 7.17, 30.0, 39.3, "Eawag/AWA Bern Secchi climatology (Müller et al. 2012)", "External mesotrophic Swiss plateau prior (Müller et al. 2012)"),
        "thun": (46.69, 7.72, 136.0, 48.3, "Eawag/AWA Bern PAR/Secchi climatology (Wüest et al. 2000)", "External oligotrophic perialpine prior (Müller et al. 2012)"),
        "aegeri": (47.12, 8.62, 49.0, 7.26, "Eawag/Canton Zug monitoring climatology (AWA Zug)", "External sub-alpine mesotrophic prior (Müller et al. 2012)"),
        "pallasjarvi": (68.02, 24.16, 8.9, 17.3, "SYKE Hertta open-water Secchi records (SYKE Finland)", "External subarctic oligotrophic prior (SYKE)"),
        "paajarvi": (61.06, 25.13, 14.8, 13.4, "SYKE Hertta / Lammi humic-boreal PAR/Secchi (Arvola et al. 1996)", "External dystrophic boreal prior (SYKE)"),
        "lappajarvi": (63.14, 23.67, 6.9, 145.5, "SYKE Hertta Secchi records (SYKE Finland)", "External meso-humic boreal prior (SYKE)"),
    }
    for _, r in v5_7.iterrows():
        k = str(r["lake_key"])
        la, lo, hb, a0, kdp, fsp = eu_meta[k]
        dmin_1014 = float(np.min(haversine_km(la, lo, fit_la, fit_lo)))
        summary_rows.append({
            "site_key": k, "site_name": str(r["lake_name"]), "continent": "Europe", "hemisphere": "NH",
            "lat": round(float(la), 4), "lon": round(float(lo), 4),
            "validation_config": "production_rw20_0.02_snowfree",
            "is_reservoir": 0, "is_hox_managed": 0, "bathymetry_source": "insitu_eawag_or_syke",
            "min_dist_1014_fit_km": round(dmin_1014, 1),
            "n_casts": int(r["n_casts"]), "n_obs_do": np.nan, "years": str(r["years"]),
            "H_m": float(r["H_m"]), "Hbar_m": hb, "A0_km2": a0,
            "kd_m1": float(r["kd_m1"]), "kd_provenance": kdp,
            "fsed_mmol": float(r["fsed_mmol"]), "fsed_provenance": fsp,
            "T_rmse_gg": float(r["T_rmse_gg"]), "O2_rmse_gg_cont": float(r["O2_rmse_gg_rw02"]),
            "O2_rmse_gg_fsed_lo": np.nan, "O2_rmse_gg_fsed_hi": np.nan,
            "O2_bias_gg_cont": float(r["O2_bias_gg_rw02"]),
            "O2_rmse_gg_rw00": float(r["O2_rmse_gg_rw00"]), "O2_bias_gg_rw00": float(r["O2_bias_gg_rw00"]),
            "O2_rmse_gg_rw00_snow": float(r["O2_rmse_gg_snow"]),
            "O2_rmse_spring_reset": np.nan, "O2_bias_spring_reset": np.nan, "O2_rmse_obs_spring_init": np.nan,
        })

    df_sum = pd.DataFrame(summary_rows)
    df_bench = pd.DataFrame(bench_rows)
    df_opt = pd.DataFrame(opt_diag_rows)
    df_sum.to_csv(OUT_DATA / "v6_ctd_validation_15sites_summary.csv", index=False)
    df_bench.to_csv(OUT_DATA / "v6_heldout_4model_predictive_benchmark.csv", index=False)
    df_opt.to_csv(OUT_DATA / "v6_par_vertical_kdz_and_seasonal_kdt_diagnostic.csv", index=False)

    print("\n=== 4-MODEL HELD-OUT LATE-SUMMER HYPOLIMNETIC DO BENCHMARK (ALL 8 vs UNMANAGED 7) ===")
    for tag, sub in [("ALL 8 NON-EU SITES", df_bench), ("UNMANAGED 7 (EXCL. HOx-AERATED FCR)", df_bench[df_bench["is_hox_managed"] == 0])]:
        print(f"  -- {tag} --")
        for col, label in [
            ("cont_err_mgL", "M1 Continuous GeoGate-Oxy (zero spring DO)"),
            ("reset_err_mgL", "M2 Spring 100% Saturation Reset"),
            ("obsspr_err_mgL", "M3 Observed Spring-DO Profile Init"),
            ("empmem_err_mgL", "M4 Empirical Spring-Memory LOYO Reg"),
        ]:
            v = sub[col].dropna()
            if len(v):
                print(f"    {label:44s}: N={len(v):2d} | RMSE={np.sqrt(np.mean(v**2)):.2f}, MAE={np.mean(np.abs(v)):.2f}, Bias={np.mean(v):+.2f} mg/L")
    print("\n=== MEASURED-PAR VERTICAL Kd(z) vs SEASONAL Kd(t) DIAGNOSTIC ===")
    print(df_opt.to_string(index=False))
    print(f"\n[DONE IN {time.perf_counter()-t0:.1f}s] All 4 v6 CTD/Reservoir/Redox/PAR CSVs saved!", flush=True)

if __name__ == "__main__":
    main()
