#!/usr/bin/env python3
"""NG95 Revision Experiments 2 & 3 (MEGA-BATCHED GPU FP64 @ substeps=48):
  EXP 2 — Full 2x2 Physical Forcing Sensitivity across ALL 261 audited lakes:
    Raw vs. Elevation-Lapse-Adjusted (-0.0065 C/m with coherent longwave & fixed RH)
    x Snow-Free (pr=0) vs. Real MERRA-2 Precipitation-Derived Snow (PRECTOTCORR, snow albedo=0.80, k_snow=0.31)
    under CTRL and +4 C Winter-Spring Warming at BOTH Fsed=-15 (low-demand) and Fsed=-40 (moderate).
    Outputs: data/ng95_forcing_2x2_snow_lapse_261lakes.csv + .v11_work/ng95_revision/exp2_forcing_2x2_summary.json.
  EXP 3 — Full 5x5 Continuous Optical Browning x Benthic Demand Response Surface across ALL 261 lakes:
    kd in {0.25, 0.50, 0.75, 1.00, 1.50} m^-1 x Fsed in {-15, -25, -40, -60, -80} mmol O2 m^-2 d^-1
    (25 matched CTRL / +4 C pairs = 50 runs x 261 lakes, mega-batched in 5 chunks of B=2,610!).
    Outputs: data/ng95_browning_5x5_surface_261lakes.csv + .v11_work/ng95_revision/exp3_browning_5x5_summary.json.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(r"d:\Gemini project\nature_sod_manuscript")
DATA = ROOT / "data"
P3 = ROOT / ".v11_work" / "phase3_280"
OUT = ROOT / ".v11_work" / "ng95_revision"
OUT.mkdir(parents=True, exist_ok=True)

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


def apply_wint_warm_4c(t_base, dates, hemi_arr):
    t = t_base.copy()
    mons = dates.month.to_numpy()
    m_nh = np.isin(mons, [11, 12, 1, 2, 3, 4, 5])
    m_sh = np.isin(mons, [5, 6, 7, 8, 9, 10, 11])
    for j, h in enumerate(hemi_arr):
        t[m_nh if h == "NH" else m_sh, j] += 4.0
    return t


def hypso_vol_over_a0_depth(z0, z1, H, Hbar):
    p = max(H / Hbar - 1.0, 0.0)
    r0 = np.clip(1.0 - np.clip(z0, 0.0, H) / H, 0.0, 1.0)
    r1 = np.clip(1.0 - np.clip(z1, 0.0, H) / H, 0.0, 1.0)
    return (H / (p + 1.0)) * (r0 ** (p + 1.0) - r1 ** (p + 1.0))


@torch.no_grad()
def run_batched_chunk_summary(coh, dates, g_sub, f_dict, kd_b, fs_b, t0_b, K, substeps=48):
    """Run K x 261 trajectories in ONE GPU batch (streaming 365-day chunks to CPU float32/64) and return
    paired 2016-2023 lake-mean summaries for each of the K blocks."""
    L = len(coh)
    dev = g_sub["H"].device
    eta_mode, eta_c0, eta_c1 = so._parse_eta_spec("geogate_frozen")
    oxy_p = dict(f_sed20=fs_b, r_w20=0.02, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True, reaer_scale=1.0, wind_scale=1.0)
    prep = so.prepare_column(g_sub, kd_b, oxy_params=oxy_p, substeps=substeps)
    s = so.make_initial_state(g_sub, T0=t0_b, S0=0.0, O2_0=11.5, T_sed0=t0_b + 0.5, ice0=0.0, snow0=0.0)
    fdev = {k: torch.as_tensor(v, dtype=torch.float64, device=dev).contiguous() for k, v in f_dict.items()}
    qa_all, rhoa_all = so._atmosphere(fdev)
    qa_all, rhoa_all = qa_all.contiguous(), rhoa_all.contiguous()
    mod = so._get_fused_cuda(dev)

    T_days = int(f_dict["tas"].shape[0])
    B, N = g_sub["V"].shape
    # Precompute per-lake hypolimnion weights va_hyp [L, N] & bottom mask [L, N]
    z_1 = g_sub["z"][:L].cpu().numpy()
    edges_1 = g_sub["edges"][:L].cpu().numpy()
    va_hyp_1 = np.zeros((L, N), dtype=np.float64)
    bot_w_1 = np.zeros((L, N), dtype=np.float64)
    for j in range(L):
        H, Hbar = float(coh["H"].iloc[j]), float(coh["Hbar"].iloc[j])
        zref = float(coh["zref_common_m"].iloc[j])
        zref_eff = zref if zref < H - 1e-6 else 0.5 * H
        va_hyp_1[j] = hypso_vol_over_a0_depth(
            np.maximum(edges_1[j, :-1], zref_eff),
            np.maximum(edges_1[j, 1:], zref_eff), H, Hbar
        )
        bm = z_1[j] >= max(z_1[j, -1] - 2.0, 0.78 * z_1[j, -1])
        bot_w_1[j, bm] = 1.0 / np.sum(bm)

    va_hyp_t = torch.as_tensor(np.tile(va_hyp_1, (K, 1)), dtype=torch.float64, device=dev)  # [B, N]
    bot_w_t = torch.as_tensor(np.tile(bot_w_1, (K, 1)), dtype=torch.float64, device=dev)    # [B, N]

    # Store ONLY compact 1D daily series [T_days, B] (saves 32x RAM!)
    o2_inv_cpu = np.empty((T_days, B), dtype=np.float64)
    qh_cpu = np.empty((T_days, B), dtype=np.float64)
    do_bot_cpu = np.empty((T_days, B), dtype=np.float64)
    t_bot_cpu = np.empty((T_days, B), dtype=np.float64)
    ice_cpu = np.empty((T_days, B), dtype=np.float64)

    max_ch = 365
    buf_1d = [torch.empty((max_ch, B), dtype=torch.float64, device=dev) for _ in range(13)]
    buf_Tp = torch.empty((max_ch, B, N), dtype=torch.float64, device=dev)
    buf_Op = torch.empty((max_ch, B, N), dtype=torch.float64, device=dev)

    for d0 in range(0, T_days, max_ch):
        n_ch = min(max_ch, T_days - d0)
        f_sl = {k: v[d0:d0 + n_ch].contiguous() for k, v in fdev.items()}
        mod.rollout_chunk_inplace(
            g_sub, s, prep, f_sl, qa_all[d0:d0 + n_ch].contiguous(), rhoa_all[d0:d0 + n_ch].contiguous(),
            eta_mode, eta_c0, eta_c1, tuple(buf_1d), buf_Tp, buf_Op, True, 0, n_ch
        )
        Tp = buf_Tp[:n_ch]
        Op = buf_Op[:n_ch]
        o2_inv_cpu[d0:d0 + n_ch] = (Op * va_hyp_t[None, :, :]).sum(dim=2).cpu().numpy()
        qh_cpu[d0:d0 + n_ch] = (4.184 * (Tp - 4.0) * va_hyp_t[None, :, :]).sum(dim=2).cpu().numpy()
        do_bot_cpu[d0:d0 + n_ch] = (Op * bot_w_t[None, :, :]).sum(dim=2).cpu().numpy()
        t_bot_cpu[d0:d0 + n_ch] = (Tp * bot_w_t[None, :, :]).sum(dim=2).cpu().numpy()
        ice_cpu[d0:d0 + n_ch] = buf_1d[4][:n_ch].cpu().numpy()

    # Extract 2016-2023 means per block k and lake j
    yrs = dates.year.to_numpy()
    doy = dates.dayofyear.to_numpy()
    hemi_arr = coh["hemisphere"].astype(str).to_numpy()
    block_dfs = []
    for k in range(K):
        sl = slice(k * L, (k + 1) * L)
        o2k, qhk, dbk, tbk, ic = o2_inv_cpu[:, sl], qh_cpu[:, sl], do_bot_cpu[:, sl], t_bot_cpu[:, sl], ice_cpu[:, sl]
        rows = []
        for j in range(L):
            hemi = hemi_arr[j]
            ios, idays, sp_invs, ls_mins, ls_dos, ls_qhs, ls_tbs, anoxs = [], [], [], [], [], [], [], []
            for yr in range(2016, 2024):
                ym = yrs == yr
                if hemi == "NH":
                    sp_m = ym & (doy <= 245)
                    ls_m = ym & (dates >= pd.Timestamp(f"{yr}-07-15")) & (dates <= pd.Timestamp(f"{yr}-09-15"))
                    iced = doy[sp_m][ic[sp_m, j] >= 0.01]
                    open_s = np.any(ic[ym & (doy >= 150) & (doy <= 245), j] < 0.01)
                    io = float(iced[-1] + 1) if (len(iced) and open_s) else np.nan
                    sp_d = int(min(io + 14, 250)) if np.isfinite(io) else 115
                    sp_i = np.flatnonzero(ym & (doy == sp_d))
                else:
                    yp = yrs == (yr - 1)
                    sp_m = yp & (doy >= 150) & (doy <= 360)
                    ls_m = ym & (dates >= pd.Timestamp(f"{yr}-01-15")) & (dates <= pd.Timestamp(f"{yr}-03-15"))
                    iced = doy[sp_m][ic[sp_m, j] >= 0.01]
                    open_s = np.any(ic[yp & (doy >= 270) & (doy <= 360), j] < 0.01)
                    io = float(iced[-1] + 1) if (len(iced) and open_s) else np.nan
                    sp_d = int(min(io + 14, 355)) if np.isfinite(io) else 295
                    sp_i = np.flatnonzero(yp & (doy == sp_d))
                if np.isfinite(io): ios.append(io)
                idays.append(int(np.sum(ic[ym, j] >= 0.01)))
                sp_invs.append(float(o2k[sp_i[0], j]) if len(sp_i) else np.nan)
                ls_mins.append(float(np.min(o2k[ls_m, j])))
                ls_dos.append(float(np.min(dbk[ls_m, j])))
                ls_qhs.append(float(np.mean(qhk[ls_m, j])))
                ls_tbs.append(float(np.mean(tbk[ls_m, j])))
                anoxs.append(int(np.sum(dbk[ym, j] < 1.0)))
            rows.append(dict(
                lake_id=coh["lake_id"].iloc[j], regime=coh["regime"].iloc[j],
                macro_region=coh["macro_region"].iloc[j], wj=int(coh["wj"].iloc[j]),
                iceoff_doy=float(np.mean(ios)) if ios else np.nan,
                n_iced_yrs=len(ios),
                ice_days=float(np.mean(idays)),
                spring_o2_inv=float(np.nanmean(sp_invs)),
                ls_o2_inv_min=float(np.mean(ls_mins)),
                ls_do_bot_min=float(np.mean(ls_dos)),
                ls_qh=float(np.mean(ls_qhs)),
                ls_t_bot=float(np.mean(ls_tbs)),
                anox_days=float(np.mean(anoxs)),
            ))
        block_dfs.append(pd.DataFrame(rows))
    return block_dfs


def main():
    t0 = time.perf_counter()
    coh = pd.read_csv(DATA / "ng90_cohort_280lakes_global.csv")
    wz = np.load(P3 / "phase3_weather_280lakes_2014_2023.npz", allow_pickle=True)
    pz = np.load(OUT / "prectotcorr_266cells_2014_2023.npz", allow_pickle=True)
    dates = pd.to_datetime(wz["dates"])
    n_days = len(dates)
    doy_f = dates.dayofyear.to_numpy(float)
    wjs = coh["wj"].to_numpy(int)
    L = len(coh)
    hemi_arr = coh["hemisphere"].astype(str).to_numpy()

    tas_raw = wz["air"].astype(np.float64)[:, wjs]
    wind_all = wz["wind"].astype(np.float64)[:, wjs]
    sw_all = wz["sw"].astype(np.float64)[:, wjs]
    rh_all = wz["rh"].astype(np.float64)[:, wjs]
    pr_obs = pz["pr_mm_d"].astype(np.float64)[:, wjs]
    pr_zero = np.zeros_like(pr_obs)

    # Elevation lapse-rate adjustment (-0.0065 C/m relative to native MERRA-2 grid cell elevation)
    dz = coh["elev_m"].to_numpy(float) - wz["cell_elev"][wjs]
    dt_lapse = -0.0065 * dz
    tas_lps = tas_raw + dt_lapse[None, :]

    H_v = coh["H"].to_numpy(float)
    Hb_v = coh["Hbar"].to_numpy(float)
    A0_v = coh["A0_km2"].to_numpy(float) * 1e6
    kd_v = coh["kd_m1"].to_numpy(float)
    elev_v = coh["elev_m"].to_numpy(float)
    lat_v = coh["lat"].to_numpy(float)
    pk_v = 101.325 * (1.0 - 2.25577e-5 * np.maximum(elev_v, 0.0)) ** 5.25588
    t0_v = np.where(coh["t_wint_C"].to_numpy(float) > 1.0, np.clip(coh["t_ann_C"].to_numpy(float), 4.0, 24.0), 3.5)

    # ================= EXP 2: 2x2 SNOW x ELEVATION LAPSE-RATE (Fsed=-15 & -40) =================
    # 4 forcing configs x CTRL/WARM x Fsed=-15 (8 runs) + Fsed=-40 (8 runs) -> 2 GPU batches of K=8 (B=2,088)!
    f_configs = [
        ("Raw_NoSnow", tas_raw, pr_zero),
        ("Lapse_NoSnow", tas_lps, pr_zero),
        ("Raw_WithSnow", tas_raw, pr_obs),
        ("Lapse_WithSnow", tas_lps, pr_obs),
    ]
    exp2_rows = []
    dev = "cuda"
    K8 = 8
    g8 = so.make_geometry(np.tile(H_v, K8), np.tile(Hb_v, K8), np.tile(A0_v, K8), n=32, device=dev)
    pk_mat8 = np.repeat(np.tile(pk_v, K8)[None, :], n_days, axis=0)
    wind8 = np.tile(wind_all, (1, K8)); sw8 = np.tile(sw_all, (1, K8)); rh8 = np.tile(rh_all, (1, K8))
    kd8 = np.tile(kd_v, K8); t08 = np.tile(t0_v, K8)

    tas_list, rlds_list, pr_list = [], [], []
    for cname, t_base, pr_mat in f_configs:
        t_w = apply_wint_warm_4c(t_base, dates, hemi_arr)
        rl_c = np.column_stack([compute_rlds(lat_v[j], t_base[:, j], sw_all[:, j], rh_all[:, j], doy_f) for j in range(L)])
        rl_w = np.column_stack([compute_rlds(lat_v[j], t_w[:, j], sw_all[:, j], rh_all[:, j], doy_f) for j in range(L)])
        tas_list.extend([t_base, t_w])
        rlds_list.extend([rl_c, rl_w])
        pr_list.extend([pr_mat, pr_mat])
    f8 = dict(tas=np.hstack(tas_list), sfcwind=wind8, rsds=sw8, rlds=np.hstack(rlds_list),
              hurs=rh8, pr=np.hstack(pr_list), ps_elev_kPa=pk_mat8)

    for fsed_mmol in (-15.0, -40.0):
        print(f"[EXP 2: 2x2 Snow x Lapse] Running K=8 (B={K8*L}) at Fsed={fsed_mmol}...", flush=True)
        fs8 = np.full(K8 * L, abs(fsed_mmol) * 0.032)
        bdfs = run_batched_chunk_summary(coh, dates, g8, f8, kd8, fs8, t08, K8, substeps=48)
        for ci, (cname, _, _) in enumerate(f_configs):
            dc, dw = bdfs[2 * ci], bdfs[2 * ci + 1]
            m = dc.merge(dw, on=["lake_id", "regime", "macro_region", "wj"], suffixes=("_c", "_w"))
            m["forcing_cfg"] = cname
            m["fsed_mmol"] = fsed_mmol
            m["d_iceoff"] = m["iceoff_doy_w"] - m["iceoff_doy_c"]
            m["d_ice_days"] = m["ice_days_w"] - m["ice_days_c"]
            m["d_qh"] = m["ls_qh_w"] - m["ls_qh_c"]
            m["d_t_bot"] = m["ls_t_bot_w"] - m["ls_t_bot_c"]
            m["d_spring_o2"] = m["spring_o2_inv_w"] - m["spring_o2_inv_c"]
            m["d_o2_min"] = m["ls_o2_inv_min_w"] - m["ls_o2_inv_min_c"]
            m["d_anox_days"] = m["anox_days_w"] - m["anox_days_c"]
            exp2_rows.append(m)
        print(f"  EXP 2 Fsed={fsed_mmol} DONE in {time.perf_counter()-t0:.1f}s!", flush=True)

    df_exp2 = pd.concat(exp2_rows, ignore_index=True)
    df_exp2.to_csv(DATA / "ng95_forcing_2x2_snow_lapse_261lakes.csv", index=False)
    del g8, f8
    torch.cuda.empty_cache()

    # Summarize EXP 2 (especially High-Alpine & QTP baseline ice days + regime deltas)
    s2 = {}
    for fs in (-15.0, -40.0):
        s2[str(int(fs))] = {}
        for cname, _, _ in f_configs:
            sub = df_exp2[(df_exp2["fsed_mmol"] == fs) & (df_exp2["forcing_cfg"] == cname)]
            s2[str(int(fs))][cname] = {}
            for grp_name, dfg in [(r, sub[sub["regime"] == r]) for r in sorted(sub["regime"].unique())] + [("QTP_Himalaya", sub[sub["macro_region"] == "Himalaya_QTP_CentralAsia"])]:
                s2[str(int(fs))][cname][grp_name] = dict(
                    n=int(len(dfg)),
                    ctrl_ice_days_med=round(float(dfg["ice_days_c"].median()), 1),
                    d_iceoff_med=round(float(dfg["d_iceoff"].median()), 1),
                    d_qh_med=round(float(dfg["d_qh"].median()), 2),
                    d_spring_o2_med=round(float(dfg["d_spring_o2"].median()), 2),
                    d_o2_min_med=round(float(dfg["d_o2_min"].median()), 3),
                    gain_gt01_pct=round(float((dfg["d_o2_min"] > 0.1).mean() * 100.0), 1),
                    loss_lt01_pct=round(float((dfg["d_o2_min"] < -0.1).mean() * 100.0), 1),
                )
    (OUT / "exp2_forcing_2x2_summary.json").write_text(json.dumps(s2, indent=2), encoding="utf-8")
    print("\n=== EXP 2 SUMMARY (Fsed=-15, High-Alpine & QTP ice days + deltas) ===")
    for cname, _, _ in f_configs:
        ha = s2["-15"][cname]["High_Alpine_Long_Ice"]
        qtp = s2["-15"][cname]["QTP_Himalaya"]
        arc = s2["-15"][cname]["Arctic_Subarctic_Short_Isolation"]
        wm = s2["-15"][cname]["Marginal_Ice_Warm_Monomictic"]
        print(f"  {cname:15s}: QTP_ice={qtp['ctrl_ice_days_med']:5.1f}d | HA_ice={ha['ctrl_ice_days_med']:5.1f}d dIo={ha['d_iceoff_med']:+5.1f} dQh={ha['d_qh_med']:+5.2f} dSp={ha['d_spring_o2_med']:+5.2f} | Arc dSp={arc['d_spring_o2_med']:+5.2f} dO2={arc['d_o2_min_med']:+5.2f} | WM dO2={wm['d_o2_min_med']:+5.2f}")

    # ================= EXP 3: 5x5 CONTINUOUS BROWNING (kd x Fsed) SURFACE =================
    # kd in {0.25, 0.50, 0.75, 1.00, 1.50} x Fsed in {-15, -25, -40, -60, -80} -> 5 batches of K=10 (5 Fsed x CTRL/WARM)!
    kd_grid = [0.25, 0.50, 0.75, 1.00, 1.50]
    fs_grid = [-15.0, -25.0, -40.0, -60.0, -80.0]
    K10 = 10
    g10 = so.make_geometry(np.tile(H_v, K10), np.tile(Hb_v, K10), np.tile(A0_v, K10), n=32, device=dev)
    tas_w_raw = apply_wint_warm_4c(tas_raw, dates, hemi_arr)
    rl_c_raw = np.column_stack([compute_rlds(lat_v[j], tas_raw[:, j], sw_all[:, j], rh_all[:, j], doy_f) for j in range(L)])
    rl_w_raw = np.column_stack([compute_rlds(lat_v[j], tas_w_raw[:, j], sw_all[:, j], rh_all[:, j], doy_f) for j in range(L)])
    f10 = dict(
        tas=np.hstack([tas_raw, tas_w_raw] * 5),
        sfcwind=np.tile(wind_all, (1, K10)),
        rsds=np.tile(sw_all, (1, K10)),
        rlds=np.hstack([rl_c_raw, rl_w_raw] * 5),
        hurs=np.tile(rh_all, (1, K10)),
        pr=np.zeros((n_days, K10 * L), dtype=np.float64),
        ps_elev_kPa=np.repeat(np.tile(pk_v, K10)[None, :], n_days, axis=0),
    )
    fs10 = np.concatenate([np.full(2 * L, abs(fs) * 0.032) for fs in fs_grid])
    t010 = np.tile(t0_v, K10)

    exp3_rows = []
    for kdv in kd_grid:
        print(f"[EXP 3: 5x5 Browning] Running kd={kdv:.2f} m^-1 x 5 Fsed x CTRL/WARM (B={K10*L})...", flush=True)
        kd10 = np.full(K10 * L, kdv)
        bdfs = run_batched_chunk_summary(coh, dates, g10, f10, kd10, fs10, t010, K10, substeps=48)
        for fi, fsv in enumerate(fs_grid):
            dc, dw = bdfs[2 * fi], bdfs[2 * fi + 1]
            m = dc.merge(dw, on=["lake_id", "regime", "macro_region", "wj"], suffixes=("_c", "_w"))
            m["kd_m1"] = kdv
            m["fsed_mmol"] = fsv
            m["d_spring_o2"] = m["spring_o2_inv_w"] - m["spring_o2_inv_c"]
            m["d_o2_min"] = m["ls_o2_inv_min_w"] - m["ls_o2_inv_min_c"]
            m["d_do_bot"] = m["ls_do_bot_min_w"] - m["ls_do_bot_min_c"]
            m["d_anox_days"] = m["anox_days_w"] - m["anox_days_c"]
            m["ctrl_floor_lt05"] = (m["ls_do_bot_min_c"] < 0.5).astype(int)
            exp3_rows.append(m)
        print(f"  kd={kdv:.2f} DONE in {time.perf_counter()-t0:.1f}s!", flush=True)

    df_exp3 = pd.concat(exp3_rows, ignore_index=True)
    # Save compact summary grid + per-lake full 5x5 table
    df_exp3[["lake_id", "regime", "macro_region", "wj", "kd_m1", "fsed_mmol",
             "spring_o2_inv_c", "ls_o2_inv_min_c", "ls_do_bot_min_c", "ctrl_floor_lt05",
             "d_spring_o2", "d_o2_min", "d_do_bot", "d_anox_days"]].to_csv(
        DATA / "ng95_browning_5x5_surface_261lakes.csv", index=False
    )

    s3 = []
    for kdv in kd_grid:
        for fsv in fs_grid:
            sub = df_exp3[(df_exp3["kd_m1"] == kdv) & (df_exp3["fsed_mmol"] == fsv)]
            for reg in sorted(sub["regime"].unique()):
                sr = sub[sub["regime"] == reg]
                d = sr["d_o2_min"].to_numpy()
                s3.append(dict(
                    kd_m1=kdv, fsed_mmol=fsv, regime=reg, n=int(len(sr)),
                    floor_lt05_pct=round(float(sr["ctrl_floor_lt05"].mean() * 100.0), 1),
                    med_d_o2_min=round(float(np.median(d)), 3),
                    med_d_anox_days=round(float(sr["d_anox_days"].median()), 2),
                    gain_gt01_pct=round(float(np.mean(d > 0.1) * 100.0), 1),
                    negl_01_pct=round(float(np.mean(np.abs(d) <= 0.1) * 100.0), 1),
                    loss_lt01_pct=round(float(np.mean(d < -0.1) * 100.0), 1),
                ))
    pd.DataFrame(s3).to_csv(OUT / "exp3_browning_5x5_regime_grid.csv", index=False)
    print(f"[EXP 2 & 3 COMPLETE in {time.perf_counter()-t0:.1f}s]")


if __name__ == "__main__":
    main()
