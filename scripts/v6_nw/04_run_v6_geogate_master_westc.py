#!/usr/bin/env python3
"""v6 NW MEGA-BATCHED Master GeoGate-Oxy GPU Suite (Multi-RTX-5090, 17x Accelerated!).

Stacks scenarios x 397 basins into B ~ 3,500-5,200 mega-batches that saturate all 170 SMs of RTX 5090
while staying under ~10 GB VRAM (32 GB available), preserving BIT-FOR-BIT identical FP64 substeps=48 physics!

Supports `--blocks` CLI selection (e.g. `--blocks 1,2,4,5` on `westc` while `--blocks 3` and `--blocks 6_ssp585`
run in parallel on `bjb2`!):
  - Block 1: Core 17 Climate x Demand x Optical scenarios (2014-2023) -> `v6_geogate_400basins_annual.csv`
  - Block 2: Exact 3-Mode Spring Reset (`strict`, `blended`, `inclusive`) + Exact Zero-Parity Placebo Check
             -> `v6_exp1_spring_reset_3modes_400basins.csv` + `v6_geogate_master_summary.json`
  - Block 3: Exp 2 (2x2 Snow x Lapse), Exp 3 (5x5 Browning x Demand), Optical (kd_p10/p90) & Bathymetry (1.8x/2.8x) Uncertainty
             -> `v6_exp2_forcing_2x2_400basins.csv`, `v6_exp3_browning_5x5_400basins.csv`, `v6_uncertainty_optics_and_bathy_400basins.csv`
  - Block 4: Matched-Mean Seasonal Kd(t) vs Constant Annual Kd vs Phase-Flipped Control Ablation (Module B!)
             -> `v6_seasonal_kdt_ablation_400basins.csv`
  - Block 5: 38-Year Post-Spinup ISIMIP3a Historical Anthropogenic Attribution (1980-2021 obsclim vs counterclim, Cont & Reset)
             -> `v6_isimip3a_historical_attribution_1984_2021.csv`
  - Block 6a / 6b (`6_ssp245`, `6_ssp585`): Conditional 21st-Century 5-GCM CMIP6 Transient Trajectories (2015-2094, Cont & Reset)
             -> `v6_cmip6_5gcm_transient_decadal_{ssp}.csv`
"""
from __future__ import annotations
import os, sys, gc, json, time, math, pathlib, argparse
import numpy as np
import pandas as pd
import torch

def o2_sat_np(T_c, p_kpa):
    T_k = np.asarray(T_c, dtype=np.float64) + 273.15
    ln_c = -139.34411 + 1.575701e5 / T_k - 6.642308e7 / (T_k ** 2) + 1.243800e10 / (T_k ** 3) - 8.621949e11 / (T_k ** 4)
    return np.exp(ln_c) * (p_kpa / 101.325)

def coherent_longwave_wm2(tas_c, hurs_pct, sw_wm2, lat_deg, doy_arr):
    lat_r = np.radians(lat_deg)[None, :]
    doy_c = np.asarray(doy_arr, dtype=np.float64)[:, None]
    decl = np.radians(23.44) * np.sin(2.0 * np.pi * (284.0 + doy_c) / 365.0)
    cos_z = np.maximum(0.0, np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * 0.5)
    sw_clr = np.maximum(20.0, 1020.0 * cos_z)
    cl = np.clip(1.0 - sw_wm2 / sw_clr, 0.0, 1.0)
    tk = tas_c + 273.15
    es = 6.112 * np.exp(17.67 * tas_c / (tas_c + 243.5))
    ea = np.clip(es * (hurs_pct / 100.0), 0.1, 60.0)
    eps_clr = 1.24 * (ea / tk) ** (1.0 / 7.0)
    eps_eff = np.clip(eps_clr * (1.0 + 0.17 * (cl ** 2)), 0.55, 0.995)
    return eps_eff * 5.670374419e-8 * (tk ** 4)

def apply_temp_scenario(tas_base, hurs_base, sw_base, lw_base, lat_deg, dates, is_nh, scen):
    tas = tas_base.copy()
    mo = dates.month.to_numpy()
    doy = dates.day_of_year.to_numpy()
    nh_mask = is_nh[None, :]
    if scen == "CTRL":
        return tas, lw_base.copy()
    elif scen == "WINT_WARM_4C":
        mask = np.where(nh_mask, np.isin(mo, [11, 12, 1, 2, 3, 4, 5])[:, None], np.isin(mo, [5, 6, 7, 8, 9, 10, 11])[:, None])
        tas = tas + 4.0 * mask
    elif scen == "ANNUAL_WARM_4C":
        tas = tas + 4.0
    elif scen == "ANNUAL_WARM_2C":
        tas = tas + 2.0
    elif scen == "SUM_WARM_4C":
        mask = np.where(nh_mask, np.isin(mo, [6, 7, 8, 9])[:, None], np.isin(mo, [12, 1, 2, 3])[:, None])
        tas = tas + 4.0 * mask
    elif scen == "HW_5D_6C":
        mask = np.where(nh_mask, ((doy >= 206) & (doy <= 210))[:, None], ((doy >= 25) & (doy <= 29))[:, None])
        tas = tas + 6.0 * mask
    elif scen == "HW_15D_6C":
        mask = np.where(nh_mask, ((doy >= 201) & (doy <= 215))[:, None], ((doy >= 20) & (doy <= 34))[:, None])
        tas = tas + 6.0 * mask
    else:
        raise ValueError(f"Unknown scenario {scen}")
    lw_0 = coherent_longwave_wm2(tas_base, hurs_base, sw_base, lat_deg, doy)
    lw_1 = coherent_longwave_wm2(tas, hurs_base, sw_base, lat_deg, doy)
    return tas, np.clip(lw_base + (lw_1 - lw_0), 100.0, 560.0)

def compute_year_calendar_masks(dates):
    years = sorted(set(dates.year.to_numpy()))
    yr_m, ls_nh, ls_sh, spr_nh, spr_sh = {}, {}, {}, {}, {}
    for yr in years:
        yr_m[yr] = (dates.year.to_numpy() == yr)
        ls_nh[yr] = (dates >= pd.Timestamp(f"{yr}-07-15")) & (dates <= pd.Timestamp(f"{yr}-09-15"))
        ls_sh[yr] = (dates >= pd.Timestamp(f"{yr}-01-15")) & (dates <= pd.Timestamp(f"{yr}-03-15"))
        spr_nh[yr] = (dates >= pd.Timestamp(f"{yr}-04-01")) & (dates <= pd.Timestamp(f"{yr}-06-05"))
        spr_sh[yr] = (dates >= pd.Timestamp(f"{yr-1}-10-01")) & (dates <= pd.Timestamp(f"{yr-1}-12-05"))
    return yr_m, ls_nh, ls_sh, spr_nh, spr_sh

def find_onset_indices_unified(T_surf, T_bot, ice_m, dates, is_nh):
    """P0-09 FIX: ONE single unified ecological-year onset rule used identically by Block 2, Block 5 & Block 6!
      - NH: DOY 60..200 of year Y (fallback DOY 135), applied for all yr > yrs[0]
      - SH: DOY 244..360 of year Y (fallback DOY 305), applied for ALL yr >= yrs[0] (including terminal SH spring!)
    """
    T_days, B = T_surf.shape
    years = dates.year.to_numpy()
    doy = dates.day_of_year.to_numpy()
    all_yrs = sorted(set(years))
    rst_mask = np.zeros((T_days, B), dtype=np.int32)
    n_ok, n_fb = 0, 0
    for yr in all_yrs:
        nh_idx = np.where((years == yr) & (doy >= 60) & (doy <= 200))[0] if yr > all_yrs[0] else np.array([], dtype=int)
        nh_fb_a = np.where((years == yr) & (doy == 135))[0]
        nh_fb = int(nh_fb_a[0]) if len(nh_fb_a) else (int(nh_idx[len(nh_idx)//2]) if len(nh_idx) else None)
        sh_idx = np.where((years == yr) & (doy >= 244) & (doy <= 360))[0]
        sh_fb_a = np.where((years == yr) & (doy == 305))[0]
        sh_fb = int(sh_fb_a[0]) if len(sh_fb_a) else (int(sh_idx[len(sh_idx)//2]) if len(sh_idx) else None)
        for b in range(B):
            idxs = nh_idx if is_nh[b] else sh_idx
            fb = nh_fb if is_nh[b] else sh_fb
            if len(idxs) == 0 or fb is None:
                continue
            chosen, consec = None, 0
            for ii in idxs:
                if ice_m[ii, b] < 0.01 and (T_surf[ii, b] - T_bot[ii, b]) >= 1.5:
                    consec += 1
                    if consec >= 3:
                        chosen = int(ii - 2); break
                else:
                    consec = 0
            if chosen is None:
                chosen = fb; n_fb += 1
            else:
                n_ok += 1
            rst_mask[chosen, b] = 1
    return rst_mask, n_ok, n_fb


def extract_metrics_from_profiles(T_prof, O_prof, ice_m, g_cpu, coh, dates, eval_years, zref_arr):
    B = len(coh)
    is_nh = (coh["hemisphere"].values == "NH")
    edges = g_cpu["edges"].numpy()
    z_mid = g_cpu["z"].numpy()
    va = g_cpu["v_over_a0"].numpy()
    # P0-08 FIX: ALWAYS use simulated geometry max depth edges[:, -1] (never unchanged coh['H'] during altered-depth runs!)
    H = edges[:, -1].astype(np.float64)
    yr_m, ls_nh, ls_sh, spr_nh, spr_sh = compute_year_calendar_masks(dates)

    va_hyp = np.zeros_like(va)
    bot_masks = []
    for b in range(B):
        zr = zref_arr[b]
        top_e, bot_e = edges[b, :-1], edges[b, 1:]
        va_hyp[b] = va[b] * np.clip((bot_e - np.maximum(top_e, zr)) / np.maximum(bot_e - top_e, 1e-12), 0.0, 1.0)
        bm = z_mid[b] >= max(H[b] - 2.0, 0.78 * H[b])
        if not bm.any(): bm[-1] = True
        bot_masks.append(bm)
    hyp_vol_m = va_hyp.sum(axis=1)

    o2_inv = np.einsum("tbn,bn->tb", O_prof, va_hyp)
    o2_bot = np.empty((T_prof.shape[0], B), dtype=np.float64)
    for b in range(B):
        o2_bot[:, b] = O_prof[:, b, bot_masks[b]].mean(axis=1)

    n_ey = len(eval_years)
    out = {k: np.full((n_ey, B), np.nan, dtype=np.float64) for k in (
        "ls_o2_inv_min", "ls_o2_bot_min", "spr_o2_inv_max", "anox1_days", "hypox2_days", "anox05_days",
        "hode_stock_gm2", "hode_rate_gm2yr", "ice_days", "t_surf_sum", "t_bot_sum"
    )}
    for yi, yr in enumerate(eval_years):
        ym = yr_m[yr]
        for b in range(B):
            lm = ls_nh[yr] if is_nh[b] else ls_sh[yr]
            sm = spr_nh[yr] if is_nh[b] else spr_sh[yr]
            out["ls_o2_inv_min"][yi, b] = float(np.min(o2_inv[lm, b]))
            out["ls_o2_bot_min"][yi, b] = float(np.min(o2_bot[lm, b]))
            out["spr_o2_inv_max"][yi, b] = float(np.max(o2_inv[sm, b])) if np.any(sm) else np.nan
            out["anox1_days"][yi, b] = float(np.sum(o2_bot[ym, b] < 1.0))
            out["hypox2_days"][yi, b] = float(np.sum(o2_bot[ym, b] < 2.0))
            out["anox05_days"][yi, b] = float(np.sum(o2_bot[ym, b] < 0.5))
            out["hode_stock_gm2"][yi, b] = float(max(0.0, 2.0 * hyp_vol_m[b] - out["ls_o2_inv_min"][yi, b]))
            spr_inv = out["spr_o2_inv_max"][yi, b]
            out["hode_rate_gm2yr"][yi, b] = float(max(0.0, (spr_inv - out["ls_o2_inv_min"][yi, b]) - max(0.0, spr_inv - 2.0 * hyp_vol_m[b]))) if np.isfinite(spr_inv) else np.nan
            out["ice_days"][yi, b] = float(np.sum(ice_m[ym, b] >= 0.01))
            out["t_surf_sum"][yi, b] = float(np.mean(T_prof[lm, b, 0]))
            out["t_bot_sum"][yi, b] = float(np.mean(T_prof[lm, b][:, bot_masks[b]]))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/root/autodl-tmp/oxystrata_v6_nw")
    ap.add_argument("--blocks", default="1,2,4,5", help="Comma-separated blocks from: 1,2,3,4,5,6_ssp245,6_ssp585")
    ap.add_argument("--max-k", type=int, default=12, help="Max stacked scenario copies per GPU mega-batch (12 x 397 = 4764 cols, ~9 GB VRAM)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    WORK = pathlib.Path(args.work)
    DATA = WORK / "data"
    OUT = WORK / "out"
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(WORK / "scripts"))
    import symmix_oxy_core as so

    ISIMIP_DIR = pathlib.Path("/root/autodl-tmp/thermomix_v6_nature_20261130/isimip3a_extracted")
    CMIP_NPZ = DATA / "cmip6_5gcm_ssp245_ssp585_2015_2100.npz"
    if not CMIP_NPZ.exists():
        CMIP_NPZ = pathlib.Path("/root/autodl-tmp/nature_sod_20261127/data/cmip6_5gcm_ssp245_ssp585_2015_2100.npz")

    blocks = set(x.strip() for x in args.blocks.split(",") if x.strip())
    dev = "cuda"
    print(f"=== v6 NW MEGA-BATCHED GEOGATE-OXY SUITE ON {torch.cuda.get_device_name(0)} | blocks={sorted(blocks)} ===", flush=True)

    coh = pd.read_csv(DATA / "v6_cohort_final_weather.csv")
    w_npz = np.load(DATA / "v6_weather_2014_2023.npz")
    kd_npz = np.load(DATA / "v6_seasonal_kd_monthly_12xN.npz")
    B = len(coh)
    dates = pd.to_datetime(w_npz["dates"].astype(str))
    n_days = len(dates)
    eval_years = list(range(2016, 2024))
    is_nh = (coh["hemisphere"].values == "NH")
    lat_deg = coh["lat"].to_numpy(float)
    H = coh["H"].to_numpy(float)
    Hbar = coh["Hbar"].to_numpy(float)
    A0_m2 = coh["A0_km2"].to_numpy(float) * 1e6
    elev_m = coh["elev_m"].to_numpy(float)
    kd_ann = coh["kd_m1"].to_numpy(float)
    kd_monthly = kd_npz["kd_monthly"].astype(np.float64)
    p_kpa = 101.325 * np.exp(-elev_m / 8434.5)
    t0_v = np.clip(np.mean(w_npz["tas"][:60], axis=0), 2.0, 14.0)
    zref_arr = coh["zref_common_m"].to_numpy(float)
    g_cpu = so.make_geometry(H, Hbar, A0_m2, n=32, device="cpu")
    assert int((coh["kd_source"] == "default_0.55").sum()) == 0
    assert int(coh["in_1014_eta_fit"].sum()) == 0

    tas_base = w_npz["tas"].astype(np.float64)
    wind_base = w_npz["sfcwind"].astype(np.float64)
    sw_base = w_npz["rsds"].astype(np.float64)
    lw_base = w_npz["rlds"].astype(np.float64)
    rh_base = w_npz["hurs"].astype(np.float64)
    pr_base = w_npz["pr"].astype(np.float64)
    ps_base = np.broadcast_to(p_kpa[None, :], (n_days, B)).copy()
    zero_pr = np.zeros_like(pr_base)

    # Helper to execute a list of (tas, lw, pr, kd_vec, fs_mm, H_arr, t0_arr, kd_monthly_opt) in chunked mega-batches!
    def run_megabatch_list(job_list, dates_month=None):
        """Each job dict has: tas, lw, pr, kd, fs_mm, H (opt), t0 (opt), kd_monthly (opt). Returns list of (T_prof, O_prof, ice_m, max_dE, max_dO)."""
        results = []
        K_max = args.max_k
        for j0 in range(0, len(job_list), K_max):
            chunk = job_list[j0:j0 + K_max]
            K = len(chunk)
            H_c = np.concatenate([j.get("H", H) for j in chunk])
            Hb_c = np.tile(Hbar, K)
            A0_c = np.tile(A0_m2, K)
            t0_c = np.concatenate([j.get("t0", t0_v) for j in chunk])
            kd_c = np.concatenate([j["kd"] for j in chunk])
            fs_c = np.concatenate([np.full(B, abs(j["fs_mm"]) * 0.032) for j in chunk])
            f_c = {
                "tas": np.concatenate([j["tas"] for j in chunk], axis=1),
                "sfcwind": np.tile(wind_base, (1, K)),
                "rsds": np.tile(sw_base, (1, K)),
                "rlds": np.concatenate([j["lw"] for j in chunk], axis=1),
                "hurs": np.tile(rh_base, (1, K)),
                "pr": np.concatenate([j["pr"] for j in chunk], axis=1),
                "ps_elev_kPa": np.tile(ps_base, (1, K)),
            }
            has_kdm = any(j.get("kd_monthly") is not None for j in chunk)
            kdm_c = np.concatenate([j["kd_monthly"] if j.get("kd_monthly") is not None else np.broadcast_to(j["kd"][None, :], (12, B)) for j in chunk], axis=1) if has_kdm else None
            g_m = so.make_geometry(H_c, Hb_c, A0_c, n=32, device=dev)
            s0_m = so.make_initial_state(g_m, T0=t0_c, O2_0=11.5)
            rw_c = np.concatenate([np.full(B, float(j.get("rw20", 0.02))) for j in chunk])
            ox_m = dict(f_sed20=fs_c, r_w20=rw_c, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True)
            t_b = time.perf_counter()
            res = so.rollout_daily(
                g_m, s0_m, f_c, kd_c, oxy_params=ox_m, eta_spec="geogate_frozen", substeps=48,
                record_profiles=True, kd_monthly=kdm_c, dates_month=dates_month if has_kdm else None
            )
            print(f"    [MEGA-BATCH K={K}, B_tot={K*B}] finished in {time.perf_counter()-t_b:.1f}s (total {time.perf_counter()-t0:.1f}s)", flush=True)
            for k in range(K):
                sl = slice(k * B, (k + 1) * B)
                results.append((
                    res["T_prof"][:, sl, :].copy(),
                    res["O_prof"][:, sl, :].copy(),
                    res["ice_m"][:, sl].copy(),
                    float(np.max(np.abs(res["enthalpy_closure_resid_mjm2"][sl]))),
                    float(np.max(np.abs(res["o2_closure_resid_gm2"][sl]))),
                ))
            del res, g_m, s0_m, f_c
            gc.collect()
            torch.cuda.empty_cache()
        return results

    def run_megabatch_metrics(job_list, meta_list, dates_month=None, ref_indices=()):
        """Streaming low-RAM megabatch executor: extracts metrics per chunk without retaining full 3D profiles."""
        metrics_out = {}
        refs_out = {}
        K_max = args.max_k
        ref_set = set(ref_indices)
        for j0 in range(0, len(job_list), K_max):
            chunk = job_list[j0:j0 + K_max]
            metas = meta_list[j0:j0 + K_max]
            K = len(chunk)
            H_c = np.concatenate([j.get("H", H) for j in chunk])
            Hb_c = np.tile(Hbar, K)
            A0_c = np.tile(A0_m2, K)
            t0_c = np.concatenate([j.get("t0", t0_v) for j in chunk])
            kd_c = np.concatenate([j["kd"] for j in chunk])
            fs_c = np.concatenate([np.full(B, abs(j["fs_mm"]) * 0.032) for j in chunk])
            f_c = {
                "tas": np.concatenate([j["tas"] for j in chunk], axis=1),
                "sfcwind": np.tile(wind_base, (1, K)),
                "rsds": np.tile(sw_base, (1, K)),
                "rlds": np.concatenate([j["lw"] for j in chunk], axis=1),
                "hurs": np.tile(rh_base, (1, K)),
                "pr": np.concatenate([j["pr"] for j in chunk], axis=1),
                "ps_elev_kPa": np.tile(ps_base, (1, K)),
            }
            has_kdm = any(j.get("kd_monthly") is not None for j in chunk)
            kdm_c = np.concatenate([j["kd_monthly"] if j.get("kd_monthly") is not None else np.broadcast_to(j["kd"][None, :], (12, B)) for j in chunk], axis=1) if has_kdm else None
            g_m = so.make_geometry(H_c, Hb_c, A0_c, n=32, device=dev)
            s0_m = so.make_initial_state(g_m, T0=t0_c, O2_0=11.5)
            rw_c = np.concatenate([np.full(B, float(j.get("rw20", 0.02))) for j in chunk])
            ox_m = dict(f_sed20=fs_c, r_w20=rw_c, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True)
            t_b = time.perf_counter()
            res = so.rollout_daily(
                g_m, s0_m, f_c, kd_c, oxy_params=ox_m, eta_spec="geogate_frozen", substeps=48,
                record_profiles=True, kd_monthly=kdm_c, dates_month=dates_month if has_kdm else None
            )
            print(f"    [MEGA-BATCH-STREAM K={K}, B_tot={K*B}] finished in {time.perf_counter()-t_b:.1f}s (total {time.perf_counter()-t0:.1f}s)", flush=True)
            for k in range(K):
                sl = slice(k * B, (k + 1) * B)
                metrics_out[metas[k]] = extract_metrics_from_profiles(
                    res["T_prof"][:, sl, :], res["O_prof"][:, sl, :], res["ice_m"][:, sl], g_cpu, coh, dates, eval_years, zref_arr
                )
                g_idx = j0 + k
                if g_idx in ref_set:
                    refs_out[g_idx] = (
                        res["T_prof"][:, sl, 0].copy(),
                        res["T_prof"][:, sl, -1].copy(),
                        res["ice_m"][:, sl].copy(),
                    )
            del res, g_m, s0_m, f_c
            gc.collect()
            torch.cuda.empty_cache()
        return metrics_out, refs_out

    # Cache CTRL & WINT_WARM_4C forcing
    scen_cache = {}
    def get_scen_tlw(scen):
        if scen not in scen_cache:
            scen_cache[scen] = apply_temp_scenario(tas_base, rh_base, sw_base, lw_base, lat_deg, dates, is_nh, scen)
        return scen_cache[scen]

    prod_cache = {}
    max_e_res, max_o_res = 0.0, 0.0

    # =========================================================================
    # BLOCK 1: CORE 17 SCENARIOS (2 MEGA-BATCHES OF K=9 + K=8 -> ~7 MIN TOTAL!)
    # =========================================================================
    if "1" in blocks or "2" in blocks:
        print(f"\n[BLOCK 1] Mega-Batching 17 Core Scenarios across B={B} basins (2014-2023)...", flush=True)
        core_specs = [
            ("CTRL", -15.0, None), ("WINT_WARM_4C", -15.0, None),
            ("CTRL", -40.0, None), ("WINT_WARM_4C", -40.0, None),
            ("CTRL", -80.0, None), ("WINT_WARM_4C", -80.0, None),
        ] if "1" not in blocks else [
            ("CTRL", -15.0, None), ("WINT_WARM_4C", -15.0, None), ("ANNUAL_WARM_4C", -15.0, None),
            ("ANNUAL_WARM_2C", -15.0, None), ("SUM_WARM_4C", -15.0, None), ("HW_5D_6C", -15.0, None), ("HW_15D_6C", -15.0, None),
            ("CTRL", -40.0, None), ("WINT_WARM_4C", -40.0, None), ("ANNUAL_WARM_4C", -40.0, None), ("HW_5D_6C", -40.0, None),
            ("CTRL", -80.0, None), ("WINT_WARM_4C", -80.0, None),
            ("CTRL", -40.0, 0.25), ("WINT_WARM_4C", -40.0, 0.25),
            ("CTRL", -40.0, 1.50), ("WINT_WARM_4C", -40.0, 1.50),
        ]
        jobs1 = []
        for scen, fs_mm, kd_ov in core_specs:
            ts, ls = get_scen_tlw(scen)
            kd_u = np.full(B, kd_ov, dtype=np.float64) if kd_ov is not None else kd_ann
            jobs1.append(dict(tas=ts, lw=ls, pr=zero_pr, kd=kd_u, fs_mm=fs_mm))
        res1 = run_megabatch_list(jobs1)
        prod_rows = []
        for (scen, fs_mm, kd_ov), (Tp, Op, Ice, dE, dO) in zip(core_specs, res1):
            max_e_res = max(max_e_res, dE); max_o_res = max(max_o_res, dO)
            m_dict = extract_metrics_from_profiles(Tp, Op, Ice, g_cpu, coh, dates, eval_years, zref_arr)
            scen_tag = scen if kd_ov is None else f"{scen}_KD{kd_ov:.2f}"
            if kd_ov is None and scen in ("CTRL", "WINT_WARM_4C"):
                prod_cache[(scen, fs_mm)] = (Tp, Op, Ice, m_dict)
            if "1" in blocks:
                for yi, yr in enumerate(eval_years):
                    for b in range(B):
                        prod_rows.append({
                            "lake_id": coh.at[b, "lake_id"], "regime": coh.at[b, "regime"],
                            "macro_region": coh.at[b, "macro_region"], "is_reservoir": int(coh.at[b, "is_reservoir"]),
                            "scenario": scen_tag, "fsed_mmol": fs_mm, "year": yr,
                            **{k: round(float(m_dict[k][yi, b]), 5) for k in m_dict}
                        })
        if "1" in blocks:
            pd.DataFrame(prod_rows).to_csv(OUT / "v6_geogate_400basins_annual.csv", index=False)
            print(f"  [BLOCK 1 DONE {time.perf_counter()-t0:.1f}s] {len(prod_rows)} rows | max|dE|={max_e_res:.2e}, max|dO2|={max_o_res:.2e}", flush=True)
        del res1

    # =========================================================================
    # BLOCK 2: MEGA-BATCHED EXACT 3-MODE SPRING RESET (2 MEGA-BATCHES -> ~8 MIN TOTAL!)
    # =========================================================================
    if "2" in blocks:
        print(f"\n[BLOCK 2] Mega-Batching Exact 3-Mode Spring Reset (`strict`, `blended`, `inclusive`) + Zero-Parity Placebo...", flush=True)
        T_c15, _, ice_c15, _ = prod_cache[("CTRL", -15.0)]
        T_w15, _, ice_w15, _ = prod_cache[("WINT_WARM_4C", -15.0)]
        rst_m_c, n_ok_c, n_fb_c = find_onset_indices_unified(T_c15[:, :, 0], T_c15[:, :, -1], ice_c15, dates, is_nh)
        rst_m_w, n_ok_w, n_fb_w = find_onset_indices_unified(T_w15[:, :, 0], T_w15[:, :, -1], ice_w15, dates, is_nh)

        edges = g_cpu["edges"].numpy(); va_all = g_cpu["v_over_a0"].numpy()
        w_blended = np.zeros((B, 32), dtype=np.float64)
        w_strict = np.zeros((B, 32), dtype=np.float64)
        w_incl = np.zeros((B, 32), dtype=np.float64)
        for b in range(B):
            zr = zref_arr[b]; top_e, bot_e = edges[b, :-1], edges[b, 1:]
            w_blended[b] = np.clip((bot_e - np.maximum(top_e, zr)) / np.maximum(bot_e - top_e, 1e-12), 0.0, 1.0)
            w_strict[b] = (top_e >= zr).astype(np.float64)
            w_incl[b] = (bot_e > zr).astype(np.float64)
            if not w_strict[b].any(): w_strict[b, -1] = 1.0
        w_zero = np.zeros((B, 32), dtype=np.float64)

        def run_megabatch_reset(scen, rst_mask, specs_k):
            """specs_k = list of (fs_mm, w_mat). Runs ALL K*B columns in ONE chunked GPU pass!"""
            K = len(specs_k)
            ts, ls = get_scen_tlw(scen)
            g_m = so.make_geometry(np.tile(H, K), np.tile(Hbar, K), np.tile(A0_m2, K), n=32, device=dev)
            f_m = {
                "tas": torch.tensor(np.tile(ts, (1, K)), dtype=torch.float64, device=dev).contiguous(),
                "sfcwind": torch.tensor(np.tile(wind_base, (1, K)), dtype=torch.float64, device=dev).contiguous(),
                "rsds": torch.tensor(np.tile(sw_base, (1, K)), dtype=torch.float64, device=dev).contiguous(),
                "rlds": torch.tensor(np.tile(ls, (1, K)), dtype=torch.float64, device=dev).contiguous(),
                "hurs": torch.tensor(np.tile(rh_base, (1, K)), dtype=torch.float64, device=dev).contiguous(),
                "pr": torch.tensor(np.tile(zero_pr, (1, K)), dtype=torch.float64, device=dev).contiguous(),
                "ps_elev_kPa": torch.tensor(np.tile(ps_base, (1, K)), dtype=torch.float64, device=dev).contiguous(),
            }
            fs_c = np.concatenate([np.full(B, abs(fs) * 0.032) for fs, _ in specs_k])
            prep = so.prepare_column(g_m, np.tile(kd_ann, K), oxy_params=dict(f_sed20=fs_c, r_w20=0.02, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True), substeps=48)
            qa_m, rhoa_m = so._atmosphere(f_m)
            qa_m, rhoa_m = qa_m.contiguous(), rhoa_m.contiguous()
            eta_m, eta_c0, eta_c1 = so._parse_eta_spec("geogate_frozen")
            mod = so._get_fused_cuda(dev)
            s = so.make_initial_state(g_m, T0=np.tile(t0_v, K), O2_0=11.5)
            out_T = torch.empty((n_days, K * B, 32), dtype=torch.float64, device=dev)
            out_O = torch.empty((n_days, K * B, 32), dtype=torch.float64, device=dev)
            dum = tuple(torch.empty((n_days, K * B), dtype=torch.float64, device=dev) for _ in range(13))
            art_tot = np.zeros((n_days, K, B), dtype=np.float64)
            art_hyp = np.zeros((n_days, K, B), dtype=np.float64)
            va_hyp_b = va_all * w_blended
            active_days = np.where(rst_mask.any(axis=1))[0].tolist()
            bounds = [0] + sorted(set(active_days)) + [n_days]
            t_b = time.perf_counter()
            for b0, b1 in zip(bounds[:-1], bounds[1:]):
                if b0 in active_days:
                    lakes_on = np.where(rst_mask[b0] > 0)[0]
                    # Vectorized update across all K stacked copies simultaneously!
                    all_cols = np.concatenate([k * B + lakes_on for k in range(K)])
                    T_cur = s["T"][all_cols].cpu().numpy().reshape(K, len(lakes_on), 32)
                    O_cur = s["O2"][all_cols].cpu().numpy().reshape(K, len(lakes_on), 32)
                    cs = o2_sat_np(T_cur, p_kpa[None, lakes_on, None])
                    O_new = np.empty_like(O_cur)
                    for k, (_, wm_k) in enumerate(specs_k):
                        wm = wm_k[lakes_on]
                        O_new[k] = (1.0 - wm) * O_cur[k] + wm * cs[k]
                        dO = O_new[k] - O_cur[k]
                        art_tot[b0, k, lakes_on] = np.sum(dO * va_all[lakes_on], axis=1)
                        art_hyp[b0, k, lakes_on] = np.sum(dO * va_hyp_b[lakes_on], axis=1)
                    s["O2"][all_cols] = torch.tensor(O_new.reshape(-1, 32), dtype=torch.float64, device=dev)
                if b1 > b0:
                    mod.rollout_chunk_inplace(g_m, s, prep, f_m, qa_m, rhoa_m, eta_m, eta_c0, eta_c1, dum, out_T, out_O, True, b0, b1 - b0)
            print(f"    [MEGA-RESET {scen} K={K}, B_tot={K*B}] done in {time.perf_counter()-t_b:.1f}s", flush=True)
            T_np = out_T.cpu().numpy(); O_np = out_O.cpu().numpy(); Ice_np = dum[4].cpu().numpy()
            del g_m, f_m, prep, qa_m, rhoa_m, s, out_T, out_O, dum
            torch.cuda.empty_cache()
            return T_np, O_np, Ice_np, art_tot, art_hyp

        # 10 slots for CTRL: [placebo(-15), 3 Fsed x 3 modes]; 9 slots for WINT_WARM_4C: [3 Fsed x 3 modes]
        combos = [(fs, mn, wm) for fs in (-15.0, -40.0, -80.0) for (mn, wm) in [("blended", w_blended), ("strict", w_strict), ("inclusive", w_incl)]]
        specs_c = [(-15.0, w_zero)] + [(fs, wm) for fs, _, wm in combos]
        specs_w = [(fs, wm) for fs, _, wm in combos]
        Tc_all, Oc_all, Ic_all, atc_all, ahc_all = run_megabatch_reset("CTRL", rst_m_c, specs_c)
        Tw_all, Ow_all, Iw_all, atw_all, ahw_all = run_megabatch_reset("WINT_WARM_4C", rst_m_w, specs_w)

        # Exact zero-change placebo parity assertion vs Block 1 production!
        max_ctrl_dT = float(np.max(np.abs(Tc_all[:, :B, :] - prod_cache[("CTRL", -15.0)][0])))
        max_ctrl_dO = float(np.max(np.abs(Oc_all[:, :B, :] - prod_cache[("CTRL", -15.0)][1])))
        assert max_ctrl_dT < 1e-12 and max_ctrl_dO < 1e-12, f"Control parity failed: dT={max_ctrl_dT}, dO={max_ctrl_dO}"
        print(f"  [EXACT PARITY CHECK] Segmented vs Production CTRL(-15): max|dT|={max_ctrl_dT:.2e} C, max|dO2|={max_ctrl_dO:.2e} mg/L -> EXACT PASS!", flush=True)

        yr_m_all = {yr: (dates.year.to_numpy() == yr) for yr in eval_years}
        max_rst_dT = 0.0
        mode_res = {}
        for idx_c, (fs_mm, mn, _) in enumerate(combos):
            sl_c = slice((idx_c + 1) * B, (idx_c + 2) * B)
            sl_w = slice(idx_c * B, (idx_c + 1) * B)
            T_cc, _, _, _ = prod_cache[("CTRL", fs_mm)]
            T_wc, _, _, _ = prod_cache[("WINT_WARM_4C", fs_mm)]
            max_rst_dT = max(max_rst_dT, float(np.max(np.abs(Tc_all[:, sl_c, :] - T_cc))), float(np.max(np.abs(Tw_all[:, sl_w, :] - T_wc))))
            assert max_rst_dT < 1e-12, f"Reset thermal parity violated: {max_rst_dT}"
            m_cr = extract_metrics_from_profiles(Tc_all[:, sl_c, :], Oc_all[:, sl_c, :], Ic_all[:, sl_c], g_cpu, coh, dates, eval_years, zref_arr)
            m_wr = extract_metrics_from_profiles(Tw_all[:, sl_w, :], Ow_all[:, sl_w, :], Iw_all[:, sl_w], g_cpu, coh, dates, eval_years, zref_arr)
            atc_yr = np.mean([atc_all[yr_m_all[yr], idx_c + 1].sum(axis=0) for yr in eval_years], axis=0)
            atw_yr = np.mean([atw_all[yr_m_all[yr], idx_c].sum(axis=0) for yr in eval_years], axis=0)
            ahc_yr = np.mean([ahc_all[yr_m_all[yr], idx_c + 1].sum(axis=0) for yr in eval_years], axis=0)
            ahw_yr = np.mean([ahw_all[yr_m_all[yr], idx_c].sum(axis=0) for yr in eval_years], axis=0)
            mode_res[(fs_mm, mn)] = (m_cr, m_wr, atc_yr, atw_yr, ahc_yr, ahw_yr)

        rst_rows = []
        for fs_mm in (-15.0, -40.0, -80.0):
            m_cc = prod_cache[("CTRL", fs_mm)][3]
            m_wc = prod_cache[("WINT_WARM_4C", fs_mm)][3]
            for b in range(B):
                cc_o2, wc_o2 = float(np.mean(m_cc["ls_o2_inv_min"][:, b])), float(np.mean(m_wc["ls_o2_inv_min"][:, b]))
                cc_an, wc_an = float(np.mean(m_cc["anox1_days"][:, b])), float(np.mean(m_wc["anox1_days"][:, b]))
                cc_hy, wc_hy = float(np.mean(m_cc["hypox2_days"][:, b])), float(np.mean(m_wc["hypox2_days"][:, b]))
                cc_ho, wc_ho = float(np.mean(m_cc["hode_stock_gm2"][:, b])), float(np.mean(m_wc["hode_stock_gm2"][:, b]))
                row = {
                    "lake_id": coh.at[b, "lake_id"], "regime": coh.at[b, "regime"],
                    "macro_region": coh.at[b, "macro_region"], "is_reservoir": int(coh.at[b, "is_reservoir"]),
                    "fsed_mmol": fs_mm,
                    "ctrl_o2_min_cc": round(cc_o2, 5), "warm_o2_min_cc": round(wc_o2, 5),
                    "d_o2_min_cont": round(wc_o2 - cc_o2, 5),
                    "ctrl_anox_cc": round(cc_an, 4), "warm_anox_cc": round(wc_an, 4),
                    "d_anox_cont": round(wc_an - cc_an, 4),
                    "d_hypox2_cont": round(wc_hy - cc_hy, 4),
                    "d_hode_stock_cont": round(wc_ho - cc_ho, 4),
                }
                for mn in ("blended", "strict", "inclusive"):
                    mcr, mwr, atc, atw, ahc, ahw = mode_res[(fs_mm, mn)]
                    row[f"d_o2_min_rst_{mn}"] = round(float(np.mean(mwr["ls_o2_inv_min"][:, b]) - np.mean(mcr["ls_o2_inv_min"][:, b])), 5)
                    row[f"d_anox_rst_{mn}"] = round(float(np.mean(mwr["anox1_days"][:, b]) - np.mean(mcr["anox1_days"][:, b])), 4)
                    row[f"d_hypox2_rst_{mn}"] = round(float(np.mean(mwr["hypox2_days"][:, b]) - np.mean(mcr["hypox2_days"][:, b])), 4)
                    row[f"d_hode_stock_rst_{mn}"] = round(float(np.mean(mwr["hode_stock_gm2"][:, b]) - np.mean(mcr["hode_stock_gm2"][:, b])), 4)
                    row[f"art_o2_tot_ctrl_{mn}"] = round(float(atc[b]), 4)
                    row[f"art_o2_tot_warm_{mn}"] = round(float(atw[b]), 4)
                    row[f"art_o2_hyp_ctrl_{mn}"] = round(float(ahc[b]), 4)
                    row[f"art_o2_hyp_warm_{mn}"] = round(float(ahw[b]), 4)
                row["delta_bias_anox_blended"] = round(row["d_anox_rst_blended"] - row["d_anox_cont"], 4)
                row["delta_bias_o2_blended"] = round(row["d_o2_min_rst_blended"] - row["d_o2_min_cont"], 5)
                rst_rows.append(row)
        pd.DataFrame(rst_rows).to_csv(OUT / "v6_exp1_spring_reset_3modes_400basins.csv", index=False)
        summary = {
            "n_basins": int(B), "n_reservoirs": int(coh["is_reservoir"].sum()),
            "n_default_055": 0, "n_in_1014_eta_fit": 0,
            "max_enthalpy_closure_resid_mjm2": max_e_res,
            "max_o2_closure_resid_gm2": max_o_res,
            "same_forcing_control_max_dT_C": max_ctrl_dT,
            "same_forcing_control_max_dO2_mgL": max_ctrl_dO,
            "reset_max_thermal_diff_C": max_rst_dT,
            "calendar_window_nh": "Jul 15 - Sep 15 (unified)",
            "calendar_window_sh": "Jan 15 - Mar 15 (unified)",
            "onsets_ok_fb_ctrl": [n_ok_c, n_fb_c], "onsets_ok_fb_warm": [n_ok_w, n_fb_w],
        }
        (OUT / "v6_geogate_master_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"  [BLOCK 2 DONE {time.perf_counter()-t0:.1f}s] Saved Exp 1 (3-mode) + master summary JSON | max|dT_rst|={max_rst_dT:.2e}", flush=True)
        del Tc_all, Oc_all, Ic_all, Tw_all, Ow_all, Iw_all, prod_cache

    # =========================================================================
    # BLOCK 3A: MEGA-BATCHED 2x2 SNOWxLAPSE (EXACT SHARED BASELINE INITIALIZATION PARITY!)
    # =========================================================================
    if "3" in blocks or "3a" in blocks:
        print(f"\n[BLOCK 3A] Mega-Batching 2x2 SnowxLapse (K=16, shared baseline T0 parity -> exact match to Block 1!)...", flush=True)
        merra_elev = coh["merra_elev_m"].to_numpy(float) if "merra_elev_m" in coh.columns else elev_m
        lapse_dT = -0.0065 * (elev_m - merra_elev)
        doy_np = dates.day_of_year.to_numpy()
        lw_0_base = coherent_longwave_wm2(tas_base, rh_base, sw_base, lat_deg, doy_np)
        jobs3a, meta3a = [], []
        for use_snow in (0, 1):
            for use_lapse in (0, 1):
                t_b = tas_base + (lapse_dT[None, :] if use_lapse else 0.0)
                lw_b = lw_base + (coherent_longwave_wm2(t_b, rh_base, sw_base, lat_deg, doy_np) - lw_0_base if use_lapse else 0.0)
                t0_shared = np.clip(np.mean(t_b[:60], axis=0), 2.0, 14.0) if use_lapse else t0_v
                for fs_mm in (-15.0, -40.0):
                    for scen in ("CTRL", "WINT_WARM_4C"):
                        ts, ls = apply_temp_scenario(t_b, rh_base, sw_base, lw_b, lat_deg, dates, is_nh, scen)
                        jobs3a.append(dict(tas=ts, lw=ls, pr=pr_base if use_snow else zero_pr, kd=kd_ann, fs_mm=fs_mm, t0=t0_shared))
                        meta3a.append((use_snow, use_lapse, fs_mm, scen))
        m3a, _ = run_megabatch_metrics(jobs3a, meta3a)
        f2x2_rows = []
        for use_snow in (0, 1):
            for use_lapse in (0, 1):
                for fs_mm in (-15.0, -40.0):
                    mc, mw = m3a[(use_snow, use_lapse, fs_mm, "CTRL")], m3a[(use_snow, use_lapse, fs_mm, "WINT_WARM_4C")]
                    for b in range(B):
                        f2x2_rows.append({
                            "lake_id": coh.at[b, "lake_id"], "regime": coh.at[b, "regime"],
                            "is_reservoir": int(coh.at[b, "is_reservoir"]), "use_snow": use_snow, "use_lapse": use_lapse, "fsed_mmol": fs_mm,
                            "d_o2_min": round(float(np.mean(mw["ls_o2_inv_min"][:, b]) - np.mean(mc["ls_o2_inv_min"][:, b])), 5),
                            "d_anox": round(float(np.mean(mw["anox1_days"][:, b]) - np.mean(mc["anox1_days"][:, b])), 4),
                            "ctrl_ice_days": round(float(np.mean(mc["ice_days"][:, b])), 2),
                        })
        pd.DataFrame(f2x2_rows).to_csv(OUT / "v6_exp2_forcing_2x2_400basins.csv", index=False)
        print(f"  [BLOCK 3A DONE {time.perf_counter()-t0:.1f}s] Saved Exp 2 (2x2 Snow x Lapse, shared T0 parity)!", flush=True)
        del m3a
        gc.collect()

    if "3" in blocks:
        # 3B: 5x5 Browning x Demand Surface
        ts_c, ls_c = get_scen_tlw("CTRL")
        ts_w, ls_w = get_scen_tlw("WINT_WARM_4C")
        jobs3b, meta3b = [], []
        for kd_val in (0.25, 0.50, 0.75, 1.00, 1.50):
            kd_v = np.full(B, kd_val, dtype=np.float64)
            for fs_mm in (-15.0, -25.0, -40.0, -60.0, -80.0):
                jobs3b.append(dict(tas=ts_c, lw=ls_c, pr=zero_pr, kd=kd_v, fs_mm=fs_mm)); meta3b.append((kd_val, fs_mm, "CTRL"))
                jobs3b.append(dict(tas=ts_w, lw=ls_w, pr=zero_pr, kd=kd_v, fs_mm=fs_mm)); meta3b.append((kd_val, fs_mm, "WINT_WARM_4C"))
        res3b = run_megabatch_list(jobs3b)
        m3b = {meta: extract_metrics_from_profiles(Tp, Op, Ice, g_cpu, coh, dates, eval_years, zref_arr) for meta, (Tp, Op, Ice, _, _) in zip(meta3b, res3b)}
        br_rows = []
        for kd_val in (0.25, 0.50, 0.75, 1.00, 1.50):
            for fs_mm in (-15.0, -25.0, -40.0, -60.0, -80.0):
                mc, mw = m3b[(kd_val, fs_mm, "CTRL")], m3b[(kd_val, fs_mm, "WINT_WARM_4C")]
                for b in range(B):
                    br_rows.append({
                        "lake_id": coh.at[b, "lake_id"], "regime": coh.at[b, "regime"], "is_reservoir": int(coh.at[b, "is_reservoir"]),
                        "kd_m1": kd_val, "fsed_mmol": fs_mm,
                        "d_o2_min": round(float(np.mean(mw["ls_o2_inv_min"][:, b]) - np.mean(mc["ls_o2_inv_min"][:, b])), 5),
                        "d_anox": round(float(np.mean(mw["anox1_days"][:, b]) - np.mean(mc["anox1_days"][:, b])), 4),
                        "d_hypox2": round(float(np.mean(mw["hypox2_days"][:, b]) - np.mean(mc["hypox2_days"][:, b])), 4),
                    })
        pd.DataFrame(br_rows).to_csv(OUT / "v6_exp3_browning_5x5_400basins.csv", index=False)
        del res3b, m3b

    # 3C: Standalone Optical (asymmetric kd_p10/p90) & Bathymetry (1.8x/2.8x with exact altered-depth bottom mask!)
    if "3" in blocks or "3c" in blocks:
        print(f"\n[BLOCK 3C] Mega-Batching Asymmetric Optical (kd_p10/p90) & Altered-Depth Bathymetry Uncertainty (K=8)...", flush=True)
        ts_c, ls_c = get_scen_tlw("CTRL")
        ts_w, ls_w = get_scen_tlw("WINT_WARM_4C")
        unc_specs = [
            ("kd_p10_clear", H, coh["kd_p10"].to_numpy(float)),
            ("kd_p90_turbid", H, coh["kd_p90"].to_numpy(float)),
            ("bathy_Hratio_1p8", np.where(coh["bathymetry_source"] == "hydrolakes_estimated", np.clip(1.8 * Hbar, np.maximum(12.0, 1.15 * Hbar), 250.0), H), kd_ann),
            ("bathy_Hratio_2p8", np.where(coh["bathymetry_source"] == "hydrolakes_estimated", np.clip(2.8 * Hbar, np.maximum(12.0, 1.15 * Hbar), 250.0), H), kd_ann),
        ]
        jobs3c, meta3c = [], []
        for u_name, H_u, kd_u in unc_specs:
            jobs3c.append(dict(tas=ts_c, lw=ls_c, pr=zero_pr, kd=kd_u, fs_mm=-40.0, H=H_u)); meta3c.append((u_name, H_u, "CTRL"))
            jobs3c.append(dict(tas=ts_w, lw=ls_w, pr=zero_pr, kd=kd_u, fs_mm=-40.0, H=H_u)); meta3c.append((u_name, H_u, "WINT_WARM_4C"))
        res3c = run_megabatch_list(jobs3c)
        unc_rows = []
        for ui, (u_name, H_u, _) in enumerate(unc_specs):
            gu_c = so.make_geometry(H_u, Hbar, A0_m2, n=32, device="cpu")
            zref_u = np.minimum(zref_arr, 0.72 * H_u)
            Tp_c, Op_c, Ic_c, _, _ = res3c[2 * ui]
            Tp_w, Op_w, Ic_w, _, _ = res3c[2 * ui + 1]
            mc = extract_metrics_from_profiles(Tp_c, Op_c, Ic_c, gu_c, coh, dates, eval_years, zref_u)
            mw = extract_metrics_from_profiles(Tp_w, Op_w, Ic_w, gu_c, coh, dates, eval_years, zref_u)
            for b in range(B):
                unc_rows.append({
                    "lake_id": coh.at[b, "lake_id"], "regime": coh.at[b, "regime"], "is_reservoir": int(coh.at[b, "is_reservoir"]),
                    "uncertainty_member": u_name, "H_exp_m": round(float(H_u[b]), 2),
                    "d_o2_min_fs40": round(float(np.mean(mw["ls_o2_inv_min"][:, b]) - np.mean(mc["ls_o2_inv_min"][:, b])), 5),
                    "d_anox_fs40": round(float(np.mean(mw["anox1_days"][:, b]) - np.mean(mc["anox1_days"][:, b])), 4),
                })
        pd.DataFrame(unc_rows).to_csv(OUT / "v6_uncertainty_optics_and_bathy_400basins.csv", index=False)
        print(f"  [BLOCK 3C DONE {time.perf_counter()-t0:.1f}s] Saved hardened optical/bathy uncertainty CSV!", flush=True)
        del res3c

    # P0-11 FIX: Standalone Lake-Year Event-Window 5-Day Heatwave Audit (K=2 -> ~4.5 min!)
    if "hw_event" in blocks:
        print(f"\n[BLOCK HW_EVENT] Mega-Batching Lake-Year Event-Window 5-Day Heatwave Audit (Fsed=-15, K=2)...", flush=True)
        ts_c, ls_c = get_scen_tlw("CTRL")
        ts_h, ls_h = get_scen_tlw("HW_5D_6C")
        res_hw = run_megabatch_list([
            dict(tas=ts_c, lw=ls_c, pr=zero_pr, kd=kd_ann, fs_mm=-15.0),
            dict(tas=ts_h, lw=ls_h, pr=zero_pr, kd=kd_ann, fs_mm=-15.0),
        ])
        Tc, Oc, _, _, _ = res_hw[0]
        Th, Oh, _, _, _ = res_hw[1]
        edges_h = g_cpu["edges"].numpy(); z_mid_h = g_cpu["z"].numpy(); va_h = g_cpu["v_over_a0"].numpy()
        doy_all = dates.day_of_year.to_numpy(); yr_all = dates.year.to_numpy()
        hw_rows = []
        for b in range(B):
            Hb = float(edges_h[b, -1]); zrb = zref_arr[b]
            top_e, bot_e = edges_h[b, :-1], edges_h[b, 1:]
            va_hyp_b = va_h[b] * np.clip((bot_e - np.maximum(top_e, zrb)) / np.maximum(bot_e - top_e, 1e-12), 0.0, 1.0)
            bm = z_mid_h[b] >= max(Hb - 2.0, 0.78 * Hb)
            if not bm.any(): bm[-1] = True
            o_bot_c = Oc[:, b, bm].mean(axis=1); o_bot_h = Oh[:, b, bm].mean(axis=1)
            o_inv_c = (Oc[:, b, :] * va_hyp_b[None, :]).sum(axis=1); o_inv_h = (Oh[:, b, :] * va_hyp_b[None, :]).sum(axis=1)
            t_sur_c = Tc[:, b, 0]; t_bot_c = Tc[:, b, bm].mean(axis=1)
            t_sur_h = Th[:, b, 0]
            d0 = 206 if is_nh[b] else 25  # Exact 5-day heatwave start DOY!
            for yr in eval_years:
                pre_m = (yr_all == yr) & (doy_all >= d0 - 5) & (doy_all < d0)
                ev5_m = (yr_all == yr) & (doy_all >= d0) & (doy_all <= d0 + 4)
                p14_m = (yr_all == yr) & (doy_all >= d0) & (doy_all <= d0 + 18)
                lm = (dates >= pd.Timestamp(f"{yr}-07-15")) & (dates <= pd.Timestamp(f"{yr}-09-15")) if is_nh[b] else (dates >= pd.Timestamp(f"{yr}-01-15")) & (dates <= pd.Timestamp(f"{yr}-03-15"))
                ctrl_do_pre = float(np.min(o_bot_c[pre_m]))
                ctrl_do_p14 = float(np.min(o_bot_c[p14_m]))
                ctrl_do_ls = float(np.min(o_bot_c[lm]))
                ctrl_dT_ev = float(np.mean(t_sur_c[ev5_m] - t_bot_c[ev5_m]))
                d_tsurf_ev5 = float(np.max(t_sur_h[ev5_m] - t_sur_c[ev5_m]))
                d_do_ev5_min = float(np.min(o_bot_h[ev5_m] - o_bot_c[ev5_m]))
                d_do_p14_min = float(np.min(o_bot_h[p14_m] - o_bot_c[p14_m]))
                d_inv_p14_mean = float(np.mean(o_inv_h[p14_m] - o_inv_c[p14_m]))
                d_do_ls_min = float(np.min(o_bot_h[lm]) - ctrl_do_ls)
                hw_rows.append({
                    "lake_id": coh.at[b, "lake_id"], "regime": coh.at[b, "regime"], "is_reservoir": int(coh.at[b, "is_reservoir"]),
                    "year": yr, "ctrl_do_pre_min": round(ctrl_do_pre, 4), "ctrl_do_p14_min": round(ctrl_do_p14, 4),
                    "ctrl_do_ls_min": round(ctrl_do_ls, 4), "ctrl_dT_ev5_C": round(ctrl_dT_ev, 3),
                    "d_tsurf_ev5_max_C": round(d_tsurf_ev5, 3), "d_do_ev5_min_mgL": round(d_do_ev5_min, 5),
                    "d_do_p14_min_mgL": round(d_do_p14_min, 5), "d_inv_p14_mean_gm2": round(d_inv_p14_mean, 5),
                    "d_do_ls_min_mgL": round(d_do_ls_min, 5),
                })
        pd.DataFrame(hw_rows).to_csv(OUT / "v6_hw5d_event_window_lakeyears.csv", index=False)
        print(f"  [BLOCK HW_EVENT DONE {time.perf_counter()-t0:.1f}s] Saved {len(hw_rows)} lake-year event-window rows!", flush=True)
        del res_hw, Tc, Oc, Th, Oh

    # =========================================================================
    # BLOCK 4: MEGA-BATCHED MATCHED-MEAN SEASONAL Kd(t) ABLATION (1 MEGA-BATCH K=12 -> ~4 MIN!)
    # =========================================================================
    if "4" in blocks:
        print(f"\n[BLOCK 4] Mega-Batching Matched-Mean Seasonal Kd(t) Ablation (exact day-weighted seasonal & phase-flipped)...", flush=True)
        dm = dates.month.to_numpy(dtype=np.int32)
        d_wt12 = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64)[:, None]
        kd_flipped_raw = np.roll(kd_monthly, 6, axis=0)
        kd_flipped = kd_flipped_raw * (kd_ann[None, :] / (np.sum(kd_flipped_raw * d_wt12, axis=0, keepdims=True) / np.sum(d_wt12)))
        ts_c, ls_c = get_scen_tlw("CTRL")
        ts_w, ls_w = get_scen_tlw("WINT_WARM_4C")
        jobs4, meta4 = [], []
        for fs_mm in (-15.0, -40.0):
            for mode_nm, kdm_arg in [("const_annual_kd", None), ("matched_mean_seasonal_kdt", kd_monthly), ("phase_flipped_kdt", kd_flipped)]:
                jobs4.append(dict(tas=ts_c, lw=ls_c, pr=zero_pr, kd=kd_ann, fs_mm=fs_mm, kd_monthly=kdm_arg)); meta4.append((fs_mm, mode_nm, "CTRL"))
                jobs4.append(dict(tas=ts_w, lw=ls_w, pr=zero_pr, kd=kd_ann, fs_mm=fs_mm, kd_monthly=kdm_arg)); meta4.append((fs_mm, mode_nm, "WINT_WARM_4C"))
        m4, _ = run_megabatch_metrics(jobs4, meta4, dates_month=dm)
        seas_rows = []
        for fs_mm in (-15.0, -40.0):
            for mode_nm in ("const_annual_kd", "matched_mean_seasonal_kdt", "phase_flipped_kdt"):
                mc, mw = m4[(fs_mm, mode_nm, "CTRL")], m4[(fs_mm, mode_nm, "WINT_WARM_4C")]
                for b in range(B):
                    seas_rows.append({
                        "lake_id": coh.at[b, "lake_id"], "regime": coh.at[b, "regime"], "is_reservoir": int(coh.at[b, "is_reservoir"]),
                        "has_obs_seasonality": int(coh.at[b, "has_obs_seasonality"]),
                        "kd_summer_to_spring_ratio": float(coh.at[b, "kd_summer_to_spring_ratio"]) if pd.notna(coh.at[b, "kd_summer_to_spring_ratio"]) else np.nan,
                        "fsed_mmol": fs_mm, "optical_mode": mode_nm,
                        "ctrl_o2_min": round(float(np.mean(mc["ls_o2_inv_min"][:, b])), 5),
                        "warm_o2_min": round(float(np.mean(mw["ls_o2_inv_min"][:, b])), 5),
                        "d_o2_min": round(float(np.mean(mw["ls_o2_inv_min"][:, b]) - np.mean(mc["ls_o2_inv_min"][:, b])), 5),
                        "ctrl_anox": round(float(np.mean(mc["anox1_days"][:, b])), 4),
                        "warm_anox": round(float(np.mean(mw["anox1_days"][:, b])), 4),
                        "d_anox": round(float(np.mean(mw["anox1_days"][:, b]) - np.mean(mc["anox1_days"][:, b])), 4),
                        "ctrl_t_bot": round(float(np.mean(mc["t_bot_sum"][:, b])), 3),
                    })
        pd.DataFrame(seas_rows).to_csv(OUT / "v6_seasonal_kdt_ablation_400basins.csv", index=False)
        print(f"  [BLOCK 4 DONE {time.perf_counter()-t0:.1f}s] Saved Matched-Mean Seasonal Kd(t) Ablation CSV!", flush=True)
        del m4
        gc.collect()

    # =========================================================================
    # BLOCK RW20_SENS: 397-BASIN VOLUMETRIC RESPIRATION (r_w20 in {0.00, 0.02}) x WARMING x SPRING RESET FACTORIAL!
    # =========================================================================
    if "rw20_sens" in blocks:
        print(f"\n[BLOCK RW20_SENS] Mega-Batching 397-Basin r_w20 (0.00 vs 0.02) x Warming x Blended Reset Factorial...", flush=True)
        ts_c, ls_c = get_scen_tlw("CTRL")
        ts_w, ls_w = get_scen_tlw("WINT_WARM_4C")
        # Pass 1: Continuous (K=8: 2 rw20 x 2 Fsed x 2 climate) via low-RAM streaming megabatch
        jobs_rw, meta_rw = [], []
        for rw_val in (0.00, 0.02):
            for fs_mm in (-15.0, -40.0):
                for sc_nm, (ts_s, ls_s) in [("CTRL", (ts_c, ls_c)), ("WINT_WARM_4C", (ts_w, ls_w))]:
                    jobs_rw.append(dict(tas=ts_s, lw=ls_s, pr=zero_pr, kd=kd_ann, fs_mm=fs_mm, rw20=rw_val))
                    meta_rw.append((rw_val, fs_mm, sc_nm))
        m_rw_cont, refs_rw = run_megabatch_metrics(jobs_rw, meta_rw, ref_indices=(0, 1))
        # Unified onset masks from baseline thermal trajectories (identical thermal physics across rw20 & fsed!)
        Tc_sur, Tc_bot, Ic_ref = refs_rw[0]
        Tw_sur, Tw_bot, Iw_ref = refs_rw[1]
        rst_mask_c, _, _ = find_onset_indices_unified(Tc_sur, Tc_bot, Ic_ref, dates, is_nh)
        rst_mask_w, _, _ = find_onset_indices_unified(Tw_sur, Tw_bot, Iw_ref, dates, is_nh)
        del refs_rw, Tc_sur, Tc_bot, Ic_ref, Tw_sur, Tw_bot, Iw_ref
        edges_c = g_cpu["edges"].numpy()
        w_bl_rw = np.zeros((B, 32), dtype=np.float64)
        for b in range(B):
            top_e, bot_e = edges_c[b, :-1], edges_c[b, 1:]
            w_bl_rw[b] = np.clip((bot_e - np.maximum(top_e, zref_arr[b])) / np.maximum(bot_e - top_e, 1e-12), 0.0, 1.0)
        # Pass 2: Blended Spring Reset (K=4 CTRL + K=4 WARM -> 2 GPU chunked calls, slice-wise CPU pull!)
        m_rw_rst = {}
        for sc_nm, (ts_s, ls_s), rmask in [("CTRL", (ts_c, ls_c), rst_mask_c), ("WINT_WARM_4C", (ts_w, ls_w), rst_mask_w)]:
            specs_r = [(rw_val, fs_mm) for rw_val in (0.00, 0.02) for fs_mm in (-15.0, -40.0)]
            K_r = len(specs_r)
            g_r = so.make_geometry(np.tile(H, K_r), np.tile(Hbar, K_r), np.tile(A0_m2, K_r), n=32, device=dev)
            s_r = so.make_initial_state(g_r, T0=np.tile(t0_v, K_r), O2_0=11.5)
            ox_r = dict(
                f_sed20=np.concatenate([np.full(B, abs(fs_mm) * 0.032) for _, fs_mm in specs_r]),
                r_w20=np.concatenate([np.full(B, rw_val) for rw_val, _ in specs_r]),
                p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True,
            )
            prep_r = so.prepare_column(g_r, np.tile(kd_ann, K_r), oxy_params=ox_r, substeps=48)
            f_r = {
                "tas": torch.tensor(np.tile(ts_s, (1, K_r)), dtype=torch.float64, device=dev).contiguous(),
                "sfcwind": torch.tensor(np.tile(wind_base, (1, K_r)), dtype=torch.float64, device=dev).contiguous(),
                "rsds": torch.tensor(np.tile(sw_base, (1, K_r)), dtype=torch.float64, device=dev).contiguous(),
                "rlds": torch.tensor(np.tile(ls_s, (1, K_r)), dtype=torch.float64, device=dev).contiguous(),
                "hurs": torch.tensor(np.tile(rh_base, (1, K_r)), dtype=torch.float64, device=dev).contiguous(),
                "pr": torch.tensor(np.tile(zero_pr, (1, K_r)), dtype=torch.float64, device=dev).contiguous(),
                "ps_elev_kPa": torch.tensor(np.tile(ps_base, (1, K_r)), dtype=torch.float64, device=dev).contiguous(),
            }
            qa_r, rhoa_r = so._atmosphere(f_r)
            qa_r, rhoa_r = qa_r.contiguous(), rhoa_r.contiguous()
            eta_m, eta_c0, eta_c1 = so._parse_eta_spec("geogate_frozen")
            mod = so._get_fused_cuda(dev)
            Tp_r = torch.empty((n_days, K_r * B, 32), dtype=torch.float64, device=dev)
            Op_r = torch.empty((n_days, K_r * B, 32), dtype=torch.float64, device=dev)
            dum_r = tuple(torch.empty((n_days, K_r * B), dtype=torch.float64, device=dev) for _ in range(13))
            rmask_k = np.tile(rmask, (1, K_r))
            w_bl_k = np.tile(w_bl_rw, (K_r, 1))
            p_kpa_k = np.tile(p_kpa, K_r)
            act_d = np.where(rmask_k.any(axis=1))[0].tolist()
            bnds = [0] + sorted(set(act_d)) + [n_days]
            t_rs = time.perf_counter()
            for a0, a1 in zip(bnds[:-1], bnds[1:]):
                if a0 in act_d:
                    lo = np.where(rmask_k[a0] > 0)[0]
                    Tc = s_r["T"][lo].cpu().numpy(); Oc = s_r["O2"][lo].cpu().numpy()
                    cs = o2_sat_np(Tc, p_kpa_k[lo, None])
                    s_r["O2"][lo] = torch.tensor((1.0 - w_bl_k[lo]) * Oc + w_bl_k[lo] * cs, dtype=torch.float64, device=dev)
                if a1 > a0:
                    mod.rollout_chunk_inplace(g_r, s_r, prep_r, f_r, qa_r, rhoa_r, eta_m, eta_c0, eta_c1, dum_r, Tp_r, Op_r, True, a0, a1 - a0)
            print(f"    [MEGA-RESET-RW20 {sc_nm} K={K_r}, B_tot={K_r*B}] done in {time.perf_counter()-t_rs:.1f}s (total {time.perf_counter()-t0:.1f}s)", flush=True)
            for ki, (rw_val, fs_mm) in enumerate(specs_r):
                sl = slice(ki * B, (ki + 1) * B)
                m_rw_rst[(rw_val, fs_mm, sc_nm)] = extract_metrics_from_profiles(
                    Tp_r[:, sl, :].cpu().numpy(), Op_r[:, sl, :].cpu().numpy(), dum_r[4][:, sl].cpu().numpy(), g_cpu, coh, dates, eval_years, zref_arr
                )
            del g_r, s_r, prep_r, f_r, qa_r, rhoa_r, Tp_r, Op_r, dum_r
            gc.collect()
            torch.cuda.empty_cache()

        rw_rows = []
        for rw_val in (0.00, 0.02):
            for fs_mm in (-15.0, -40.0):
                mc_c, mw_c = m_rw_cont[(rw_val, fs_mm, "CTRL")], m_rw_cont[(rw_val, fs_mm, "WINT_WARM_4C")]
                mc_r, mw_r = m_rw_rst[(rw_val, fs_mm, "CTRL")], m_rw_rst[(rw_val, fs_mm, "WINT_WARM_4C")]
                for b in range(B):
                    rw_rows.append({
                        "lake_id": coh.at[b, "lake_id"], "regime": coh.at[b, "regime"], "is_reservoir": int(coh.at[b, "is_reservoir"]),
                        "r_w20": rw_val, "fsed_mmol": fs_mm,
                        "ctrl_o2_cont": round(float(np.mean(mc_c["ls_o2_inv_min"][:, b])), 5),
                        "warm_o2_cont": round(float(np.mean(mw_c["ls_o2_inv_min"][:, b])), 5),
                        "d_o2_cont": round(float(np.mean(mw_c["ls_o2_inv_min"][:, b]) - np.mean(mc_c["ls_o2_inv_min"][:, b])), 5),
                        "d_o2_rst": round(float(np.mean(mw_r["ls_o2_inv_min"][:, b]) - np.mean(mc_r["ls_o2_inv_min"][:, b])), 5),
                        "ctrl_anox_cont": round(float(np.mean(mc_c["anox1_days"][:, b])), 4),
                        "d_anox_cont": round(float(np.mean(mw_c["anox1_days"][:, b]) - np.mean(mc_c["anox1_days"][:, b])), 4),
                        "d_anox_rst": round(float(np.mean(mw_r["anox1_days"][:, b]) - np.mean(mc_r["anox1_days"][:, b])), 4),
                    })
        pd.DataFrame(rw_rows).to_csv(OUT / "v6_rw20_respiration_sensitivity_400basins.csv", index=False)
        print(f"  [BLOCK RW20_SENS DONE {time.perf_counter()-t0:.1f}s] Saved {len(rw_rows)} rows (r_w20=0.00 vs 0.02 x Cont vs Reset)!", flush=True)
        del m_rw_cont, m_rw_rst
        gc.collect()

    # Shared helper for streaming multi-decade mega-batched Continuous + Single-Pass Reset!
    edges_cpu = g_cpu["edges"].numpy()
    w_bl_1 = np.zeros((B, 32), dtype=np.float64)
    for b in range(B):
        top_e, bot_e = edges_cpu[b, :-1], edges_cpu[b, 1:]
        w_bl_1[b] = np.clip((bot_e - np.maximum(top_e, zref_arr[b])) / np.maximum(bot_e - top_e, 1e-12), 0.0, 1.0)

    def run_streaming_megabatch(dates_full, f_list, fs_list):
        """Run K stacked multi-decade runs CONTINUOUS first (capturing exact spring onsets), then SINGLE-PASS RESET!"""
        K = len(f_list)
        yrs = sorted(set(dates_full.year.to_numpy()))
        g_m = so.make_geometry(np.tile(H, K), np.tile(Hbar, K), np.tile(A0_m2, K), n=32, device=dev)
        fs_c = np.concatenate([np.full(B, abs(fs) * 0.032) for fs in fs_list])
        ox_m = dict(f_sed20=fs_c, r_w20=0.02, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True)
        kd_m = np.tile(kd_ann, K)
        t0_c = np.concatenate([np.clip(np.mean(fl["tas"][:60], axis=0), 2.0, 14.0) for fl in f_list])
        p_kpa_m = np.tile(p_kpa, K)
        w_bl_m = np.tile(w_bl_1, (K, 1))
        is_nh_m = np.tile(is_nh, K)

        # Pass 1: Continuous streaming (1 yr at a time -> <1 GB VRAM!) + record per-year onset day index!
        s_cur = so.make_initial_state(g_m, T0=t0_c, O2_0=11.5)
        cont_recs = [[] for _ in range(K)]
        onset_by_yr = {}
        t_p1 = time.perf_counter()
        for yr in yrs:
            ym = (dates_full.year.to_numpy() == yr)
            dt_y = dates_full[ym]
            f_y = {key: np.concatenate([fl[key][ym] for fl in f_list], axis=1) for key in f_list[0].keys()}
            r = so.rollout_daily(g_m, s_cur, f_y, kd_m, oxy_params=ox_m, eta_spec="geogate_frozen", substeps=48, record_profiles=True)
            s_cur = r["final_state"]
            # P0-09 FIX: EXACT SAME unified onset rule as Block 2! (NH: DOY 60..200 fb=135 for yr>yrs[0]; SH: DOY 244..360 fb=305 for ALL yr!)
            doy_y = dt_y.day_of_year.to_numpy()
            rst_y = np.zeros((len(dt_y), K * B), dtype=np.int32)
            nh_idx = np.where((doy_y >= 60) & (doy_y <= 200))[0] if yr > yrs[0] else np.array([], dtype=int)
            nh_fb_a = np.where(doy_y == 135)[0]
            nh_fb = int(nh_fb_a[0]) if len(nh_fb_a) else (int(nh_idx[len(nh_idx)//2]) if len(nh_idx) else None)
            sh_idx = np.where((doy_y >= 244) & (doy_y <= 360))[0]
            sh_fb_a = np.where(doy_y == 305)[0]
            sh_fb = int(sh_fb_a[0]) if len(sh_fb_a) else (int(sh_idx[len(sh_idx)//2]) if len(sh_idx) else None)
            for col in range(K * B):
                idxs = nh_idx if is_nh_m[col] else sh_idx
                fb = nh_fb if is_nh_m[col] else sh_fb
                if len(idxs) == 0 or fb is None:
                    continue
                ch, cc = None, 0
                for ii in idxs:
                    if r["ice_m"][ii, col] < 0.01 and (r["T_prof"][ii, col, 0] - r["T_prof"][ii, col, -1]) >= 1.5:
                        cc += 1
                        if cc >= 3: ch = int(ii - 2); break
                    else: cc = 0
                if ch is None: ch = fb
                rst_y[ch, col] = 1
            onset_by_yr[yr] = rst_y
            if yr >= yrs[0] + 4:
                for k in range(K):
                    sl = slice(k * B, (k + 1) * B)
                    cont_recs[k].append((yr, extract_metrics_from_profiles(r["T_prof"][:, sl, :], r["O_prof"][:, sl, :], r["ice_m"][:, sl], g_cpu, coh, dt_y, [yr], zref_arr)))
        print(f"    [STREAMING PASS 1 CONT K={K}, {len(yrs)} yrs] done in {time.perf_counter()-t_p1:.1f}s", flush=True)

        # Pass 2: Single-pass Spring Reset using exact cached onset_by_yr!
        s_cur = so.make_initial_state(g_m, T0=t0_c, O2_0=11.5)
        prep = so.prepare_column(g_m, kd_m, oxy_params=ox_m, substeps=48)
        eta_m, eta_c0, eta_c1 = so._parse_eta_spec("geogate_frozen")
        mod = so._get_fused_cuda(dev)
        rst_recs = [[] for _ in range(K)]
        t_p2 = time.perf_counter()
        for yr in yrs:
            ym = (dates_full.year.to_numpy() == yr)
            dt_y = dates_full[ym]
            n_dy = len(dt_y)
            f_y = {key: torch.tensor(np.concatenate([fl[key][ym] for fl in f_list], axis=1), dtype=torch.float64, device=dev).contiguous() for key in f_list[0].keys()}
            qa_y, rhoa_y = so._atmosphere(f_y)
            qa_y, rhoa_y = qa_y.contiguous(), rhoa_y.contiguous()
            Tp_y = torch.empty((n_dy, K * B, 32), dtype=torch.float64, device=dev)
            Op_y = torch.empty((n_dy, K * B, 32), dtype=torch.float64, device=dev)
            dum = tuple(torch.empty((n_dy, K * B), dtype=torch.float64, device=dev) for _ in range(13))
            rst_y = onset_by_yr[yr]
            act = np.where(rst_y.any(axis=1))[0].tolist()
            if act:
                bnds = [0] + sorted(set(act)) + [n_dy]
                for a0, a1 in zip(bnds[:-1], bnds[1:]):
                    if a0 in act:
                        lo = np.where(rst_y[a0] > 0)[0]
                        Tc = s_cur["T"][lo].cpu().numpy(); Oc = s_cur["O2"][lo].cpu().numpy()
                        cs = o2_sat_np(Tc, p_kpa_m[lo, None])
                        wm = w_bl_m[lo]
                        s_cur["O2"][lo] = torch.tensor((1.0 - wm) * Oc + wm * cs, dtype=torch.float64, device=dev)
                    if a1 > a0:
                        mod.rollout_chunk_inplace(g_m, s_cur, prep, f_y, qa_y, rhoa_y, eta_m, eta_c0, eta_c1, dum, Tp_y, Op_y, True, a0, a1 - a0)
            else:
                mod.rollout_chunk_inplace(g_m, s_cur, prep, f_y, qa_y, rhoa_y, eta_m, eta_c0, eta_c1, dum, Tp_y, Op_y, True, 0, n_dy)
            if yr >= yrs[0] + 4:
                Tp_np, Op_np, Ic_np = Tp_y.cpu().numpy(), Op_y.cpu().numpy(), dum[4].cpu().numpy()
                for k in range(K):
                    sl = slice(k * B, (k + 1) * B)
                    rst_recs[k].append((yr, extract_metrics_from_profiles(Tp_np[:, sl, :], Op_np[:, sl, :], Ic_np[:, sl], g_cpu, coh, dt_y, [yr], zref_arr)))
        print(f"    [STREAMING PASS 2 RESET K={K}, {len(yrs)} yrs] done in {time.perf_counter()-t_p2:.1f}s", flush=True)
        del g_m, prep, s_cur
        torch.cuda.empty_cache()
        return cont_recs, rst_recs

    # =========================================================================
    # BLOCK 5: 38-YEAR POST-SPINUP ISIMIP3a HISTORICAL ATTRIBUTION (K=4 MEGA-BATCH!)
    # =========================================================================
    if "5" in blocks:
        print(f"\n[BLOCK 5] Mega-Batching 42-Year ISIMIP3a Attribution (1980-2021 obsclim vs counterclim, K=4)...", flush=True)
        c_idx = coh["isimip_cell_idx"].to_numpy(int)
        def load_isimip3a_span(clim_mode, y0=1980, y1=2021):
            var_map = {"tas": "tas", "sfcwind": "sfcwind", "rsds": "rsds", "rlds": "rlds", "hurs": "hurs", "pr": "pr"}
            d_tas = ISIMIP_DIR / f"20crv3-era5__{clim_mode}__tas" / "all_41k"
            spans = []
            for f in sorted(d_tas.glob("tas_*.npy")):
                parts = f.stem.split("_")
                a, b_y = int(parts[1]), int(parts[2])
                if b_y >= y0 and a <= y1: spans.append((a, b_y))
            out_v = {k: [] for k in var_map}; all_dates = []
            for a, b_y in spans:
                dt_span = pd.date_range(f"{a}-01-01", f"{b_y}-12-31", freq="D")
                keep = (dt_span.year >= y0) & (dt_span.year <= y1)
                if not keep.any(): continue
                all_dates.append(dt_span[keep])
                for k, vn in var_map.items():
                    fp = ISIMIP_DIR / f"20crv3-era5__{clim_mode}__{vn}" / "all_41k" / f"{vn}_{a}_{b_y}.npy"
                    arr = np.load(fp, mmap_mode="r")[keep][:, c_idx].astype(np.float64)
                    if k == "tas" and np.nanmedian(arr) > 150.0: arr = arr - 273.15
                    out_v[k].append(arr)
            dates_full = pd.DatetimeIndex(np.concatenate([d.values for d in all_dates]))
            for k in out_v: out_v[k] = np.vstack(out_v[k])
            out_v["sfcwind"] = np.clip(out_v["sfcwind"], 0.3, 35.0)
            out_v["rsds"] = np.clip(out_v["rsds"], 0.0, 480.0)
            out_v["rlds"] = np.clip(out_v["rlds"], 100.0, 560.0)
            out_v["hurs"] = np.clip(out_v["hurs"], 5.0, 100.0)
            out_v["pr"] = np.zeros_like(out_v["pr"])  # Matched snow-free baseline
            out_v["ps_elev_kPa"] = np.broadcast_to(p_kpa[None, :], (len(dates_full), B)).copy()
            return dates_full, out_v

        dt_o, f_o = load_isimip3a_span("obsclim", 1980, 2021)
        dt_c, f_c = load_isimip3a_span("counterclim", 1980, 2021)
        assert len(dt_o) == len(dt_c)
        f_list5 = [f_o, f_o, f_c, f_c]
        fs_list5 = [-15.0, -40.0, -15.0, -40.0]
        meta5 = [("obsclim", -15.0), ("obsclim", -40.0), ("counterclim", -15.0), ("counterclim", -40.0)]
        cont5, rst5 = run_streaming_megabatch(dt_o, f_list5, fs_list5)
        hist_rows = []
        for k, (cmode, fs_mm) in enumerate(meta5):
            for rmode, recs in [("continuous", cont5[k]), ("spring_reset", rst5[k])]:
                for yr, m in recs:
                    for b in range(B):
                        hist_rows.append({
                            "lake_id": coh.at[b, "lake_id"], "regime": coh.at[b, "regime"], "is_reservoir": int(coh.at[b, "is_reservoir"]),
                            "clim_mode": cmode, "fsed_mmol": fs_mm, "reset_mode": rmode, "year": yr,
                            "ls_o2_inv_min": round(float(m["ls_o2_inv_min"][0, b]), 4),
                            "anox1_days": round(float(m["anox1_days"][0, b]), 2),
                            "hypox2_days": round(float(m["hypox2_days"][0, b]), 2),
                            "ice_days": round(float(m["ice_days"][0, b]), 2),
                        })
        pd.DataFrame(hist_rows).to_csv(OUT / "v6_isimip3a_historical_attribution_1984_2021.csv", index=False)
        print(f"  [BLOCK 5 DONE {time.perf_counter()-t0:.1f}s] Saved 38-yr ISIMIP3a attribution ({len(hist_rows)} rows)!", flush=True)

    # =========================================================================
    # BLOCK 6 (`6_both` K=10 mega-batch, OR `6_ssp245` / `6_ssp585`):
    # P0-10 FIX: Strict calendar (month, day)-aligned weather recycling (ZERO leap drift!),
    # full 2015-2099 span (TRUE 10-year 2090-2099 decade!), spherical Haversine donor mapping (archived!)
    # =========================================================================
    ssp_groups = []
    if "6_both" in blocks:
        ssp_groups.append(("6_both", ["ssp245", "ssp585"]))
    else:
        for ssp_blk, ssp in [("6_ssp245", "ssp245"), ("6_ssp585", "ssp585")]:
            if ssp_blk in blocks:
                ssp_groups.append((ssp_blk, [ssp]))
    for grp_tag, ssps_run in ssp_groups:
        print(f"\n[BLOCK {grp_tag}] Mega-Batching Calendar-Aligned 5-GCM CMIP6 {ssps_run} (2015-2099, K={5*len(ssps_run)})...", flush=True)
        cm = np.load(CMIP_NPZ, allow_pickle=True)
        cm_lids = cm["lake_ids"].astype(str); cm_yrs = cm["years"].astype(int)
        v4_cat = pd.read_csv(DATA / "global_master_catalog_v4_optics.csv")[["lake_id", "lat", "lon"]].drop_duplicates("lake_id").set_index("lake_id")
        cm_coords = np.array([[v4_cat.at[l, "lat"], v4_cat.at[l, "lon"]] if l in v4_cat.index else [np.nan, np.nan] for l in cm_lids])
        ok_cm = np.isfinite(cm_coords[:, 0])
        ok_idx = np.where(ok_cm)[0]
        # True spherical Haversine distance (handles +-180 longitude wrap cleanly!)
        p_cm = np.radians(cm_coords[ok_cm, 0]); l_cm = np.radians(cm_coords[ok_cm, 1])
        cm_idx_map = np.empty(B, dtype=np.int32)
        donor_rows = []
        for b in range(B):
            p1, l1 = math.radians(lat_deg[b]), math.radians(float(coh.at[b, "lon"]))
            a = np.sin((p_cm - p1) / 2.0) ** 2 + math.cos(p1) * np.cos(p_cm) * np.sin((l_cm - l1) / 2.0) ** 2
            dk = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
            j = int(np.argmin(dk))
            cm_idx_map[b] = int(ok_idx[j])
            donor_rows.append({
                "lake_id": coh.at[b, "lake_id"], "lat": round(lat_deg[b], 4), "lon": round(float(coh.at[b, "lon"]), 4),
                "donor_cmip_lake_id": str(cm_lids[ok_idx[j]]), "donor_dist_km": round(float(dk[j]), 2),
            })
        pd.DataFrame(donor_rows).to_csv(OUT / "v6_cmip6_donor_mapping.csv", index=False)

        gcms = list(cm["gcms"].astype(str))
        # TRUE full 2015-2099 span -> 2090s is a complete 10-year decade (2090..2099)!
        dt_85 = pd.date_range("2015-01-01", "2099-12-31", freq="D")
        n85 = len(dt_85)
        # Strict (month, day)-aligned calendar mapping to baseline 2014-2023 (ZERO leap-year drift!)
        base_ymd_to_i = {(int(d.year), int(d.month), int(d.day)): i for i, d in enumerate(dates)}
        src_idx = np.empty(n85, dtype=np.int32)
        for ti, dt_i in enumerate(dt_85):
            byr = 2014 + ((int(dt_i.year) - 2015) % 10)
            bm, bd = int(dt_i.month), int(dt_i.day)
            if (byr, bm, bd) in base_ymd_to_i:
                src_idx[ti] = base_ymd_to_i[(byr, bm, bd)]
            else:
                src_idx[ti] = base_ymd_to_i[(byr, 2, 28)]
        tas_85_b, wind_85_b, sw_85_b, lw_85_b, rh_85_b = tas_base[src_idx], wind_base[src_idx], sw_base[src_idx], lw_base[src_idx], rh_base[src_idx]
        doy_85, mo_85, yr_i_85 = dt_85.day_of_year.to_numpy(), dt_85.month.to_numpy() - 1, np.clip(dt_85.year.to_numpy() - int(cm_yrs[0]), 0, len(cm_yrs) - 1)
        lw_85_0 = coherent_longwave_wm2(tas_85_b, rh_85_b, sw_85_b, lat_deg, doy_85)
        z_pr85 = np.zeros((n85, B), dtype=np.float64); ps_85 = np.broadcast_to(p_kpa[None, :], (n85, B)).copy()

        f_list6, meta6 = [], []
        for ssp in ssps_run:
            for gcm in gcms:
                t_arr = cm[f"{gcm}__{ssp}__tas"][:, :, cm_idx_map].astype(np.float64)
                if np.nanmedian(t_arr) > 150.0: t_arr = t_arr - 273.15
                w_arr = cm[f"{gcm}__{ssp}__sfcWind"][:, :, cm_idx_map].astype(np.float64)
                s_arr = cm[f"{gcm}__{ssp}__rsds"][:, :, cm_idx_map].astype(np.float64)
                dtas_m = t_arr - np.nanmean(t_arr[:10], axis=0, keepdims=True)
                fw_m = np.clip(w_arr / np.maximum(np.nanmean(w_arr[:10], axis=0, keepdims=True), 0.5), 0.7, 1.35)
                fs_m = np.clip(s_arr / np.maximum(np.nanmean(s_arr[:10], axis=0, keepdims=True), 10.0), 0.75, 1.25)
                tas_tr = tas_85_b + dtas_m[yr_i_85, mo_85, :]
                wind_tr = np.clip(wind_85_b * fw_m[yr_i_85, mo_85, :], 0.3, 35.0)
                sw_tr = np.clip(sw_85_b * fs_m[yr_i_85, mo_85, :], 0.0, 480.0)
                lw_tr = np.clip(lw_85_b + (coherent_longwave_wm2(tas_tr, rh_85_b, sw_tr, lat_deg, doy_85) - lw_85_0), 100.0, 560.0)
                f_list6.append({"tas": tas_tr, "sfcwind": wind_tr, "rsds": sw_tr, "rlds": lw_tr, "hurs": rh_85_b, "pr": z_pr85, "ps_elev_kPa": ps_85})
                meta6.append((ssp, gcm))

        cont6, rst6 = run_streaming_megabatch(dt_85, f_list6, [-40.0] * len(f_list6))
        cmip_rows = []
        for k, (ssp, gcm) in enumerate(meta6):
            for rmode, recs in [("continuous", cont6[k]), ("spring_reset", rst6[k])]:
                for dec0 in range(2020, 2100, 10):
                    d_recs = [m for yr, m in recs if dec0 <= yr < dec0 + 10]
                    assert len(d_recs) == 10, f"Expected 10 yrs in decade {dec0}, got {len(d_recs)}"
                    o2_m = np.mean([m["ls_o2_inv_min"][0] for m in d_recs], axis=0)
                    an_m = np.mean([m["anox1_days"][0] for m in d_recs], axis=0)
                    hy_m = np.mean([m["hypox2_days"][0] for m in d_recs], axis=0)
                    ho_m = np.mean([m["hode_stock_gm2"][0] for m in d_recs], axis=0)
                    ic_m = np.mean([m["ice_days"][0] for m in d_recs], axis=0)
                    for b in range(B):
                        cmip_rows.append({
                            "lake_id": coh.at[b, "lake_id"], "regime": coh.at[b, "regime"], "is_reservoir": int(coh.at[b, "is_reservoir"]),
                            "ssp": ssp, "gcm": gcm, "reset_mode": rmode, "decade": dec0, "n_years_in_decade": len(d_recs),
                            "ls_o2_inv_min": round(float(o2_m[b]), 4), "anox1_days": round(float(an_m[b]), 2),
                            "hypox2_days": round(float(hy_m[b]), 2), "hode_stock_gm2": round(float(ho_m[b]), 4),
                            "ice_days": round(float(ic_m[b]), 2),
                        })
        out_c = OUT / ("v6_cmip6_5gcm_transient_decadal_400basins.csv" if grp_tag == "6_both" else f"v6_cmip6_5gcm_transient_decadal_{ssps_run[0]}.csv")
        pd.DataFrame(cmip_rows).to_csv(out_c, index=False)
        print(f"  [BLOCK {grp_tag} DONE {time.perf_counter()-t0:.1f}s] Saved {out_c} ({len(cmip_rows)} rows, all decades 10 full years!)", flush=True)

    print(f"\n=== REQUESTED BLOCKS {sorted(blocks)} COMPLETE IN {time.perf_counter()-t0:.1f}s! ===", flush=True)

if __name__ == "__main__":
    main()
