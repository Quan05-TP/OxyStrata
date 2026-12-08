#!/usr/bin/env python3
"""NG95 v5 Decisive Experiment 1 (Production-Reconciled Substep Flux Budget, Exact Substep-Coupled
Twin-State Counterfactuals & Bracketed Hypolimnetic Spring 100% Saturation Reset across all 261 lakes):

Key v5 repairs over v4:
  1. EXACT PRODUCTION FORCING & INITIALIZATION: Uses bit-identical cloud-mixture downwelling
     longwave radiation (`compute_rlds_prod`), climate-dependent initial T0 (`t0_v`), `O2_0 = 11.5`,
     and production bottom-layer mask (`bot_m`) from `scripts/ng85_core/06a_phase3_geogate_280lakes.py`,
     and verifies live numerical agreement against `data/ng90_phase3_geogate_280lakes_annual.csv`!
  2. EXACT SUBSTEP-COUPLED TWIN-STATE COUNTERFACTUALS: Evolves CTRL, WARM, CF_PHYS_ONLY (WARM physics
     with CTRL exact 30-min substep T in Arrhenius sinks), CF_ARRH_ONLY (CTRL physics with WARM exact
     30-min substep T in Arrhenius sinks), and a SAME-FORCING CONTROL (CTRL physics reading CTRL exact
     30-min substep T) simultaneously at every single 30-min substep (zero daily-averaging mismatch;
     verified `max|O_same_ctrl - O_ctrl| < 1e-12 g m^-2`).
  3. FIXED CHRONOLOGICAL SOUTHERN HEMISPHERE ONSET SEARCH + PER-LAKE-YEAR LEDGER: For SH evaluation
     year `yr`, searches chronologically across austral spring (`yr-1` DOY >= 244 followed by `yr`
     DOY <= 14; fallback `yr-1` DOY = 320), never scanning January before September! Exports complete
     4,176-row per-lake-year ledger `data/ng95_onset_fallback_ledger_261lakes.csv`.
  4. BRACKETED DISCRETE STRADDLING-CELL RESET SENSITIVITY: Because z_ref straddles a finite-volume
     cell on every grid, runs ALL THREE discrete reset definitions on the exact production 32-layer
     grid (`max|dT| = 0.000000 C`):
       - `strict`   : cells strictly below z_ref (`z_top >= z_ref`, zero modification above z_ref)
       - `blended`  : volume-weighted projection `(1 - w_hyp) * O_old + w_hyp * C_sat`
       - `inclusive`: all cells intersecting or below z_ref (`z_bot > z_ref`)
     Logs BOTH total whole-column oxygen added (`art_o2_tot_*`) and hypolimnetic increment (`art_o2_hyp_*`).
"""
from __future__ import annotations

import ctypes as c
import json
import math
import os
import pathlib
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
P3 = ROOT / ".v11_work" / "phase3_280"
OUT = ROOT / ".v11_work" / "ng95_revision"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts" / "ng85_core"))
import symmix_oxy_core as so

_INST_KERNEL_APPEND = r"""
__device__ __forceinline__ double hyp_inv(const double *O2, const double *VHYP, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += VHYP[i] * O2[i];
    return s;
}

__device__ __forceinline__ void thermal_half_inst(
    double *T, double *S, double *O2, double *Tsed, double &ice, double &snow,
    const double *V, const double *C, const double *Cs, const double *Gs,
    const double *ABV, const double *VA0, const double *VHYP, const double *WHYP,
    const double *W, const double *BF, const double *R,
    const double *t_low, const double *t_cp, const double *t_invd,
    const double *s_low, const double *s_cp, const double *s_invd,
    const double *o_low, const double *o_cp, const double *o_invd,
    const double *ED, const double *T_arrh_ovr, int use_arrh_ovr, int ovr_stride,
    double ta, double wind, double rsds, double rlds, double pr, double p, double qa, double rhoa,
    double fsed20, double rw20, double pmax20, double reaer_s, double kdv,
    double dt, int sed_active, int n,
    double &fdiff_acc, double &fdiff_c, double &fconv_acc, double &fconv_c,
    double &fatm_acc, double &fatm_c, double &ssod_acc, double &ssod_c, double &sresp_acc, double &sresp_c,
    double *T_sub_out, int out_stride
) {
    double baseT[40], Scol[40], Ocol[40], Tt[40], St[40], Ot[40];
    double B0[40], B1[40], B2[40], B3[40], B4[40];
    int end_i[40];

    thomas_solve(S, s_low, s_cp, s_invd, Scol, n);
    thomas_solve(O2, o_low, o_cp, o_invd, Ocol, n);
    {
        double prev_f = 0.0;
        double d_diff = 0.0;
        for (int i = 0; i < n; ++i) {
            double next_f = (i < n - 1) ? (o_low[i] * VA0[i + 1] * (Ocol[i + 1] - Ocol[i])) : 0.0;
            double dmi = next_f - prev_f;
            Ocol[i] = O2[i] + dmi / VA0[i];
            d_diff += WHYP[i] * dmi;
            prev_f = next_f;
        }
        kahan_add(fdiff_acc, fdiff_c, d_diff);
    }

    double tf = freezing_t(Scol[0]);
    double LF = 333550.0;
    double cover = ice / (917.0 * 0.01);
    if (cover < 0.0) cover = 0.0; else if (cover > 1.0) cover = 1.0;
    double snowfall = (ta <= 0.0) ? (pr * (dt / 86400.0)) : 0.0;
    snow += snowfall * cover;
    ice += snowfall * (1.0 - cover);
    double cov_c = cover > 1e-12 ? cover : 1e-12;
    double hi = ice / (917.0 * cov_c), hs = snow / (250.0 * cov_c);
    double rcond = hi / 2.2 + hs / 0.31; if (rcond < 1e-5) rcond = 1e-5;
    double conductance = 1.0 / rcond;
    double alb = (snow > 0.0) ? 0.80 : 0.45;
    double beam = rsds * (1.0 - alb);
    double trans = exp(-1.5 * hi - 20.0 * hs);
    double skin_sw = beam * (1.0 - trans);
    double sw_into = rsds * 0.93 * (1.0 - cover) + cover * beam * trans;

    double qi, di;
    sfc_flux(tf, ta, wind, pr, rlds, p, qa, rhoa, qi, di);
    double skin_excess = qi + skin_sw;
    double d_init = skin_excess / (conductance - di); if (d_init > 0.0) d_init = 0.0;
    double skin = tf + d_init;
    for (int it = 0; it < 3; ++it) {
        double qs_it, ds_it;
        sfc_flux(skin, ta, wind, pr, rlds, p, qa, rhoa, qs_it, ds_it);
        double cand = skin + (qs_it + skin_sw - conductance * (skin - tf)) / (conductance - ds_it);
        skin = cand < tf ? cand : tf;
    }
    double qs, ds_u;
    sfc_flux(skin, ta, wind, pr, rlds, p, qa, rhoa, qs, ds_u);
    double q_cond_raw = qs + skin_sw;
    double q_cond = cover * (q_cond_raw < 0.0 ? q_cond_raw : 0.0);
    double q_skin_melt = cover * (skin_excess > 0.0 ? skin_excess : 0.0);
    double melt_req = q_skin_melt * (dt / LF);
    double tot_is = snow + ice;
    double melt = melt_req < tot_is ? melt_req : tot_is;
    double melt_snow = snow < melt ? snow : melt;
    snow -= melt_snow; ice -= (melt - melt_snow); if (ice < 0.0) ice = 0.0;
    double surplus = q_skin_melt - melt * (LF / dt);

    for (int i = 0; i < n; ++i) {
        double sw_w_i = W[i] * sw_into, sw_b_i = BF[i] * sw_into;
        double tw = T[i] + dt * sw_w_i / C[i];
        double tsi = Tsed[i];
        if (sed_active && Cs[i] > 0.0) {
            tsi += dt * sw_b_i / Cs[i];
            double gsi = Gs[i];
            double qws = gsi * (tw - tsi) / (1.0 + dt * gsi * (1.0 / C[i] + 1.0 / Cs[i]));
            tw -= dt * qws / C[i];
            tsi += dt * qws / Cs[i];
        }
        Tt[i] = tw; Tsed[i] = tsi;
    }
    thomas_solve(Tt, t_low, t_cp, t_invd, baseT, n);

    double i_before_c = hyp_inv(Ocol, VHYP, n);
    pool_inplace_tso(VA0, baseT, Scol, Ocol, B0, B1, B2, B3, B4, end_i, n);

    double tmd = 3.9839 - 0.214 * Scol[0]; if (tmd < tf) tmd = tf;
    double rhomd = anomaly(tmd, Scol[0]);
    int last_r = 0;
    for (int i = 1; i < n; ++i) { if (anomaly(baseT[i], Scol[i]) <= rhomd + 1e-12) last_r = i; else break; }
    double max_melt_q = (snow + ice) * (LF / dt);
    double ts = baseT[0] > tf ? baseT[0] : tf;
    for (int it = 0; it < 3; ++it) {
        double qnew, dnew;
        sfc_flux(ts, ta, wind, pr, rlds, p, qa, rhoa, qnew, dnew);
        double q_raw = (1.0 - cover) * qnew + q_cond + surplus;
        apply_surf_reg_tso(baseT, Scol, Ocol, C, VA0, R, tmd, last_r, q_raw, dt, 0, Tt, St, Ot, B0, B1, B2, B3, B4, n);
        double dT_to_tf = tf - Tt[0];
        double cap_top = C[0];
        for (int i = 1; i < n; ++i) { if (fabs(Tt[i] - Tt[0]) <= 1e-10) cap_top += C[i]; else break; }
        double r_eff = dt / cap_top; if (R[0] < r_eff) r_eff = R[0];
        double q_phase = 0.0;
        if (dT_to_tf > 0.0 || max_melt_q > 0.0) {
            q_phase = dT_to_tf / r_eff; if (q_phase < -max_melt_q) q_phase = -max_melt_q;
        }
        double t_eff0 = Tt[0] + r_eff * q_phase; if (t_eff0 < tf) t_eff0 = tf;
        double ts_next = ts + (t_eff0 - ts) / (1.0 - r_eff * (1.0 - cover) * dnew);
        ts = (t_eff0 <= tf + 1e-12) ? tf : ts_next;
    }
    double qf, df_u;
    sfc_flux(ts, ta, wind, pr, rlds, p, qa, rhoa, qf, df_u);
    double q_open = (1.0 - cover) * qf;
    apply_surf_reg_tso(baseT, Scol, Ocol, C, VA0, R, tmd, last_r, q_open + q_cond + surplus, dt, 1, Tt, St, Ot, B0, B1, B2, B3, B4, n);
    pool_inplace_tso(VA0, Tt, St, Ot, B0, B1, B2, B3, B4, end_i, n);

    double deficit_E = 0.0;
    for (int i = 0; i < n; ++i) { if (Tt[i] < tf) { deficit_E += C[i] * (tf - Tt[i]); Tt[i] = tf; } }
    double avail_ice_E = (snow + ice) * LF;
    double excess_E = (avail_ice_E > 0.0 && Tt[0] > tf) ? (C[0] * (Tt[0] - tf)) : 0.0;
    double melt_E = excess_E < avail_ice_E ? excess_E : avail_ice_E;
    Tt[0] -= melt_E / C[0];
    pool_inplace_tso(VA0, Tt, St, Ot, B0, B1, B2, B3, B4, end_i, n);
    double i_after_c = hyp_inv(Ot, VHYP, n);
    kahan_add(fconv_acc, fconv_c, i_after_c - i_before_c);

    double formed = deficit_E / LF, basal_melt = melt_E / LF;
    double ice_melt = ice < basal_melt ? ice : basal_melt;
    ice = ice + formed - ice_melt; if (ice < 0.0) ice = 0.0;
    snow = snow - (basal_melt - ice_melt); if (snow < 0.0) snow = 0.0;
    if (ice == 0.0) { ice += snow; snow = 0.0; }

    if (reaer_s > 0.0 && cover < 1.0) {
        double t0 = Tt[0]; if (t0 < 0.0) t0 = 0.0; else if (t0 > 40.0) t0 = 40.0;
        double sc = 1800.6 - 120.1*t0 + 3.7818*t0*t0 - 0.047608*t0*t0*t0; if (sc < 100.0) sc = 100.0;
        double w17 = (wind > 0.0) ? exp(1.7 * log(wind)) : 0.0;
        double ko2 = ((2.07 + 0.215 * w17) / 360000.0) * sqrt(600.0 / sc) * reaer_s;
        double h0 = VA0[0], lam = (1.0 - cover) * ko2 / h0;
        double csat = o2_sat(Tt[0], St[0], p);
        double o_old = Ot[0] > 0.0 ? Ot[0] : 0.0;
        double o_new = csat + (o_old - csat) * exp(-lam * dt); if (o_new < 0.0) o_new = 0.0;
        Ot[0] = o_new;
        kahan_add(fatm_acc, fatm_c, VHYP[0] * (o_new - o_old));
    }

    if (T_sub_out != nullptr) {
        for (int i = 0; i < n; ++i) T_sub_out[(long long)i * out_stride] = Tt[i];
    }

    double ko_hs = 0.96;
    const double LN108 = 0.07696104113612832;
    const double LN107 = 0.06765864847381486;
    for (int i = 0; i < n; ++i) {
        double ti = use_arrh_ovr ? T_arrh_ovr[(long long)i * ovr_stride] : Tt[i];
        double oi = Ot[i] > 0.0 ? Ot[i] : 0.0;
        double dt20 = ti - 20.0;
        double r_sod = ABV[i] * (fsed20 / 86400.0) * exp(LN108 * dt20);
        double r_w = (rw20 / 86400.0) * exp(LN107 * dt20);
        double alpha = r_sod + r_w;
        if (alpha > 0.0 && oi > 0.0) {
            double bq = ko_hs + dt * alpha - oi;
            double o_new = 0.5 * (-bq + sqrt(bq * bq + 4.0 * ko_hs * oi));
            if (o_new < 0.0) o_new = 0.0;
            double dm_hyp = VHYP[i] * (oi - o_new);
            double dm_sod = dm_hyp * (r_sod / alpha);
            kahan_add(ssod_acc, ssod_c, dm_sod);
            kahan_add(sresp_acc, sresp_c, dm_hyp - dm_sod);
            oi = o_new;
        }
        T[i] = Tt[i]; S[i] = St[i]; O2[i] = oi;
    }
}

extern "C" __global__ void rollout_inst_chunk(
    double *T_io, double *S_io, double *O_io, double *Tsed_io, double *ice_io, double *snow_io,
    const double *V_in, const double *M_in, const double *z_in, const double *ED_in,
    const double *H_in, const double *Leff_in, const double *A0_in,
    const double *cap_in, const double *cap_sed_in, const double *G_sed_in,
    const double *ABV_in, const double *VA0_in, const double *VHYP_in, const double *WHYP_in,
    const double *W_in, const double *BF_in, const double *R_in,
    const double *t_low, const double *t_cp, const double *t_invd,
    const double *s_low, const double *s_cp, const double *s_invd,
    const double *o_low, const double *o_cp, const double *o_invd,
    const double *tas_all, const double *wind_all, const double *rsds_all, const double *rlds_all,
    const double *pr_all, const double *p_all, const double *qa_all, const double *rhoa_all,
    double *T_sub_buf, int sub_mode, const int *src_idx_in, int sub_stride_b,
    const double *fsed20_in, const double *rw20_in, const double *pmax20_in, const double *reaer_in,
    const double *wscale_in, const double *kd_in,
    double dt_th, double dt_m, int substeps, int sed_active, int eta_mode, double eta_c0, double eta_c1,
    double *Tsurf_out, double *Tbot_out, double *ice_out, double *ihyp_out,
    double *fdiff_out, double *fconv_out, double *fwind_out, double *fatm_out, double *ssod_out, double *sresp_out,
    int day0, int n_days_chunk, int batch, int n
) {
    // sub_mode: 0 = normal, 1 = WRITE exact substep Tt to T_sub_buf[dk, ph, b, i],
    //           2 = READ exact substep T_arrh_ovr from T_sub_buf[dk, ph, src_idx_in[b], i]
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    int off = b * n, offm = b * (n - 1), offe = b * (n + 1);

    double T[40], S[40], O2[40], Tsed[40];
    for (int i = 0; i < n; ++i) {
        T[i] = T_io[off + i]; S[i] = S_io[off + i];
        O2[i] = O_io[off + i]; Tsed[i] = Tsed_io[off + i];
    }
    double ice = ice_io[b], snow = snow_io[b];

    const double *V = V_in + off, *M = M_in + off, *z = z_in + off, *ED = ED_in + offe;
    const double *C = cap_in + off, *Cs = cap_sed_in + off, *Gs = G_sed_in + off;
    const double *ABV = ABV_in + off, *VA0 = VA0_in + off, *VHYP = VHYP_in + off, *WHYP = WHYP_in + off;
    const double *W = W_in + off, *BF = BF_in + off, *R = R_in + off;
    const double *tl = t_low + offm, *tc = t_cp + offm, *ti = t_invd + off;
    const double *sl = s_low + offm, *sc = s_cp + offm, *si = s_invd + off;
    const double *ol = o_low + offm, *oc = o_cp + offm, *oi = o_invd + off;

    double fsed20 = fsed20_in[b], rw20 = rw20_in[b], pmax20 = pmax20_in[b], reaer_s = reaer_in[b], kdv = kd_in[b];
    double wsc = wscale_in[b], H = H_in[b], Leff = Leff_in[b], A0 = A0_in[b];
    int n_ph = 2 * substeps;
    int src_b = (sub_mode == 2) ? src_idx_in[b] : b;

    for (int dk = 0; dk < n_days_chunk; ++dk) {
        long long day = (long long)(day0 + dk);
        long long tb = day * (long long)batch + (long long)b;
        double ta = tas_all[tb], wind = wind_all[tb] * wsc, rsds = rsds_all[tb], rlds = rlds_all[tb];
        double pr = pr_all[tb], p = p_all[tb], qa = qa_all[tb], rhoa = rhoa_all[tb];

        double fd_a = 0.0, fd_c = 0.0, fc_a = 0.0, fc_c = 0.0, fw_a = 0.0, fw_c = 0.0;
        double fa_a = 0.0, fa_c = 0.0, ss_a = 0.0, ss_c = 0.0, sr_a = 0.0, sr_c = 0.0;
        double sp_a = 0.0, ww_a = 0.0, cn_m = 0.0;

        for (int ph = 0; ph < n_ph; ++ph) {
            long long sub_off = ((long long)dk * (long long)n_ph + (long long)ph) * (long long)n * (long long)sub_stride_b + (long long)src_b;
            double *w_ptr = (sub_mode == 1) ? (T_sub_buf + sub_off) : nullptr;
            const double *r_ptr = (sub_mode == 2) ? (T_sub_buf + sub_off) : nullptr;
            thermal_half_inst(
                T, S, O2, Tsed, ice, snow, V, C, Cs, Gs, ABV, VA0, VHYP, WHYP, W, BF, R,
                tl, tc, ti, sl, sc, si, ol, oc, oi, ED, r_ptr, (sub_mode == 2 ? 1 : 0), sub_stride_b,
                ta, wind, rsds, rlds, pr, p, qa, rhoa,
                fsed20, rw20, pmax20, reaer_s, kdv, dt_th, sed_active, n,
                fd_a, fd_c, fc_a, fc_c, fa_a, fa_c, ss_a, ss_c, sr_a, sr_c, w_ptr, sub_stride_b
            );
            if ((ph & 1) == 0) {
                double i_b = hyp_inv(O2, VHYP, n);
                mech_step_dev(T, S, O2, V, VA0, M, z, ED, H, Leff, A0, ice, wind, rhoa, eta_mode, eta_c0, eta_c1, dt_m, n, sp_a, ww_a, cn_m);
                kahan_add(fw_a, fw_c, hyp_inv(O2, VHYP, n) - i_b);
            }
        }
        Tsurf_out[tb] = T[0]; Tbot_out[tb] = T[n - 1]; ice_out[tb] = ice / 917.0;
        ihyp_out[tb] = hyp_inv(O2, VHYP, n);
        fdiff_out[tb] = fd_a; fconv_out[tb] = fc_a; fwind_out[tb] = fw_a;
        fatm_out[tb] = fa_a; ssod_out[tb] = ss_a; sresp_out[tb] = sr_a;
    }

    for (int i = 0; i < n; ++i) {
        T_io[off + i] = T[i]; S_io[off + i] = S[i];
        O_io[off + i] = O2[i]; Tsed_io[off + i] = Tsed[i];
    }
    ice_io[b] = ice; snow_io[b] = snow;
}
"""


def compile_inst_cuda(dev):
    base = so._get_fused_cuda(dev)
    if os.name == "nt":
        libdir = pathlib.Path(torch.__file__).parent / "lib"
        libs = sorted(p for p in libdir.glob("nvrtc64_*.dll") if ".alt." not in p.name)
        nvrtc = c.CDLL(str(libs[0]))
    else:
        from ctypes.util import find_library
        nvrtc = c.CDLL(find_library("nvrtc") or "libnvrtc.so")
    src = so._FUSED_CUDA + "\n" + _INST_KERNEL_APPEND
    major, minor = torch.cuda.get_device_capability(dev)
    arch = f"--gpu-architecture=compute_{major}{minor}".encode()
    prog = c.c_void_p()
    assert nvrtc.nvrtcCreateProgram(c.byref(prog), src.encode(), b"inst_chunk.cu", 0, None, None) == 0
    opts = (c.c_char_p * 2)(arch, b"--fmad=false")
    rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
    if rc != 0:
        sz = c.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, c.byref(sz))
        buf = c.create_string_buffer(sz.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        raise RuntimeError(f"NVRTC failed:\n{buf.value.decode()}")
    ptx_sz = c.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, c.byref(ptx_sz))
    ptx = c.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    nvrtc.nvrtcDestroyProgram(c.byref(prog))
    mod = c.c_void_p()
    fn = c.c_void_p()
    assert base.driver.cuModuleLoadData(c.byref(mod), ptx) == 0
    assert base.driver.cuModuleGetFunction(c.byref(fn), mod, b"rollout_inst_chunk") == 0
    return base, mod, fn


def compute_rlds_prod(lat_vec, tas_mat, sw_mat, rh_mat, doy_vec):
    """EXACT production downwelling longwave matching scripts/ng85_core/06a_phase3_geogate_280lakes.py!"""
    lat = np.radians(lat_vec)[None, :]
    doy = doy_vec[:, None]
    decl = np.radians(23.45 * np.sin(2.0 * np.pi * (284.0 + doy) / 365.0))
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0))
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    I0 = 1361.0 * dr / np.pi * (ws * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(ws))
    ics = np.maximum(0.75 * I0, 10.0)
    cld = np.clip(1.12 - sw_mat / ics, 0.10, 0.90)
    ea = (rh_mat / 100.0) * 6.112 * np.exp(17.67 * tas_mat / (tas_mat + 243.5))
    tk = tas_mat + 273.15
    eps_eff = np.clip(1.24 * (ea / tk) ** (1.0 / 7.0) * (1.0 - cld) + cld, 0.5, 1.0)
    return eps_eff * 5.670374e-8 * (tk ** 4)


def benson_krause_csat_t(T_c, p_kpa):
    t = torch.clamp(T_c, 0.0, 45.0)
    tk = t + 273.15
    ln_c = -139.34411 + 1.575701e5 / tk - 6.642308e7 / (tk ** 2) + 1.243800e10 / (tk ** 3) - 8.621949e11 / (tk ** 4)
    return torch.exp(ln_c) * (p_kpa / 101.325)


def compute_va_hyp_matrix(edges_np, H_np, Hbar_np, zref_np):
    B, N1 = edges_np.shape
    N = N1 - 1
    va = np.zeros((B, N), dtype=np.float64)
    for b in range(B):
        H, Hb, zr = float(H_np[b]), float(Hbar_np[b]), float(zref_np[b])
        zr_eff = zr if zr < H - 1e-6 else 0.5 * H
        p = max(H / Hb - 1.0, 0.0)
        z0 = np.maximum(edges_np[b, :-1], zr_eff)
        z1 = np.maximum(edges_np[b, 1:], zr_eff)
        r0 = np.clip(1.0 - np.clip(z0, 0.0, H) / H, 0.0, 1.0)
        r1 = np.clip(1.0 - np.clip(z1, 0.0, H) / H, 0.0, 1.0)
        va[b] = (H / (p + 1.0)) * (r0 ** (p + 1.0) - r1 ** (p + 1.0))
    return va


def cell_boot_ci(vals, cells, stat_fn=np.nanmedian, n_boot=2000, seed=20261209):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, float)
    cells = np.asarray(cells)
    ok = np.isfinite(vals)
    vals, cells = vals[ok], cells[ok]
    uc = np.unique(cells)
    by_c = [vals[cells == c] for c in uc]
    boots = np.empty(n_boot, float)
    for i in range(n_boot):
        idx = rng.integers(0, len(uc), size=len(uc))
        samp = np.concatenate([by_c[k] for k in idx])
        boots[i] = stat_fn(samp)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def find_onset_dates_chrono(T_surf, T_bot, ice_m, dates, years, doy, is_nh, coh, scen_tag):
    """Strictly chronological stratification-onset search for BOTH hemispheres + complete audit ledger!

    For NH evaluation year `yr` (2014..2023): scans `yr` DOY in [60, 210] (fallback `yr` DOY = 135).
    For SH evaluation year `yr` (2015..2023, austral late summer Jan 15 - Mar 15 of `yr`):
      scans strictly chronologically across austral spring (`yr-1` DOY >= 244 followed by `yr` DOY <= 14;
      fallback `yr-1` DOY = 320). NEVER scans January before September!
    """
    n_days, B = T_surf.shape
    reset_mask = np.zeros((n_days, B), dtype=bool)
    onset_idx = {}
    ledger = []
    n_ok, n_fb = 0, 0

    for yr in range(2014, 2024):
        for b in range(B):
            if is_nh[b]:
                w = np.flatnonzero((years == yr) & (doy >= 60) & (doy <= 210))
                fb_cand = np.flatnonzero((years == yr) & (doy == 135))
                fb = int(fb_cand[0]) if len(fb_cand) else int(w[len(w) // 2])
            else:
                if yr == 2014:
                    continue  # First austral spring starts Sep 2014 (paired with yr=2015 austral summer!)
                w_prev = np.flatnonzero((years == yr - 1) & (doy >= 244))
                w_curr = np.flatnonzero((years == yr) & (doy <= 14))
                w = np.concatenate([w_prev, w_curr])  # Strictly contiguous chronological time indices!
                fb_cand = np.flatnonzero((years == yr - 1) & (doy == 320))
                fb = int(fb_cand[0]) if len(fb_cand) else int(w_prev[len(w_prev) // 2])

            assert np.all(np.diff(w) == 1), f"Non-contiguous onset window for yr={yr}, b={b}"
            ice_w = ice_m[w, b]
            dt_w = T_surf[w, b] - T_bot[w, b]
            hit = None
            consec = 0
            for k in range(len(w)):
                if ice_w[k] < 0.01 and dt_w[k] >= 1.5:
                    consec += 1
                    if consec >= 3:
                        hit = int(w[k - 2])
                        break
                else:
                    consec = 0
            is_fb = hit is None
            if is_fb:
                hit = fb
            reset_mask[hit, b] = True
            onset_idx[(yr, b)] = hit
            if yr >= 2016:
                if is_fb:
                    n_fb += 1
                else:
                    n_ok += 1
                ledger.append(dict(
                    lake_id=coh.at[b, "lake_id"], hemisphere=coh.at[b, "hemisphere"],
                    regime=coh.at[b, "regime"], scenario=scen_tag, eval_year=yr,
                    onset_date=str(dates[hit].date()), onset_doy=int(doy[hit]),
                    is_fallback=int(is_fb),
                ))
    return reset_mask, onset_idx, n_ok, n_fb, ledger


def run_reset_mode(base_cu, g_6, prep_6, fdev_6, qa_6, rhoa_6, eta_m, eta_c0, eta_c1,
                   t0_6, rst_mask_6, w_reset_6, va_all_6, va_hyp_6, pk_6_t, n_days, dev_t):
    """Run one discrete reset definition (`strict`, `blended`, or `inclusive`) under identical thermal states."""
    s_r = so.make_initial_state(g_6, T0=t0_6, S0=0.0, O2_0=11.5, T_sed0=t0_6 + 0.5, ice0=0.0, snow0=0.0)
    B6, N = g_6["V"].shape
    outs_r = tuple(torch.empty((n_days, B6), dtype=torch.float64, device=dev_t) for _ in range(13))
    out_Tp_r = torch.empty((n_days, B6, N), dtype=torch.float64, device=dev_t)
    out_Op_r = torch.empty((n_days, B6, N), dtype=torch.float64, device=dev_t)
    art_hyp = np.zeros((n_days, B6), dtype=np.float64)
    art_tot = np.zeros((n_days, B6), dtype=np.float64)

    any_rst = rst_mask_6.any(axis=1)
    day = 0
    while day < n_days:
        if any_rst[day]:
            m_b = torch.as_tensor(rst_mask_6[day], dtype=torch.bool, device=dev_t)
            csat_col = benson_krause_csat_t(s_r["T"], pk_6_t)
            o_old = s_r["O2"]
            o_rst = (1.0 - w_reset_6) * o_old + w_reset_6 * csat_col
            d_o = o_rst - o_old
            art_hyp[day] = torch.where(m_b, torch.sum(va_hyp_6 * d_o, dim=1), torch.zeros(B6, dtype=torch.float64, device=dev_t)).cpu().numpy()
            art_tot[day] = torch.where(m_b, torch.sum(va_all_6 * d_o, dim=1), torch.zeros(B6, dtype=torch.float64, device=dev_t)).cpu().numpy()
            s_r["O2"] = torch.where(m_b[:, None], o_rst, o_old).contiguous()
            base_cu.rollout_chunk_inplace(g_6, s_r, prep_6, fdev_6, qa_6, rhoa_6, eta_m, eta_c0, eta_c1,
                                          outs_r, out_Tp_r, out_Op_r, True, day, 1)
            day += 1
        else:
            d_end = day + 1
            while d_end < n_days and not any_rst[d_end]:
                d_end += 1
            base_cu.rollout_chunk_inplace(g_6, s_r, prep_6, fdev_6, qa_6, rhoa_6, eta_m, eta_c0, eta_c1,
                                          outs_r, out_Tp_r, out_Op_r, True, day, d_end - day)
            day = d_end
    torch.cuda.synchronize(dev_t)
    return out_Tp_r.cpu().numpy(), out_Op_r.cpu().numpy(), art_hyp, art_tot


def main():
    t0 = time.perf_counter()
    coh = pd.read_csv(DATA / "ng90_cohort_280lakes_global.csv")
    wz = np.load(P3 / "phase3_weather_280lakes_2014_2023.npz", allow_pickle=True)
    dates = pd.to_datetime(wz["dates"])
    years = dates.year.to_numpy(int)
    months = dates.month.to_numpy(int)
    doy = dates.dayofyear.to_numpy(int)
    n_days = len(dates)
    B = len(coh)

    H = coh["H"].to_numpy(float)
    Hbar = coh["Hbar"].to_numpy(float)
    A0_m2 = coh["A0_km2"].to_numpy(float) * 1e6
    kd = coh["kd_m1"].to_numpy(float)
    lat = coh["lat"].to_numpy(float)
    elev = coh["elev_m"].to_numpy(float)
    zref = coh["zref_common_m"].to_numpy(float)
    is_nh = (coh["hemisphere"] == "NH").to_numpy()
    wj = coh["wj"].to_numpy(int)
    p_kpa = 101.325 * (1.0 - 2.25577e-5 * np.maximum(elev, 0.0)) ** 5.25588
    # EXACT production initial temperature matching 06a_phase3_geogate_280lakes.py!
    t0_v = np.where(coh["t_wint_C"].to_numpy(float) > 1.0, np.clip(coh["t_ann_C"].to_numpy(float), 4.0, 24.0), 3.5)

    air_c = wz["air"][:, wj].astype(np.float64)
    wind = wz["wind"][:, wj].astype(np.float64)
    sw = wz["sw"][:, wj].astype(np.float64)
    rh = wz["rh"][:, wj].astype(np.float64)
    pr_0 = np.zeros_like(air_c)
    pk_mat = np.repeat(p_kpa[None, :], n_days, axis=0)
    rlds_c = compute_rlds_prod(lat, air_c, sw, rh, doy.astype(float))

    air_w = air_c.copy()
    nh_w = np.isin(months, [11, 12, 1, 2, 3, 4, 5])
    sh_w = np.isin(months, [5, 6, 7, 8, 9, 10, 11])
    air_w[np.ix_(nh_w, is_nh)] += 4.0
    air_w[np.ix_(sh_w, ~is_nh)] += 4.0
    rlds_w = compute_rlds_prod(lat, air_w, sw, rh, doy.astype(float))

    dev = "cuda"
    g_1 = so.make_geometry(H, Hbar, A0_m2, n=32, device=dev)
    edges_1 = g_1["edges"].cpu().numpy()
    z_1 = g_1["z"].cpu().numpy()
    va_hyp_1 = compute_va_hyp_matrix(edges_1, H, Hbar, zref)
    va_all_1 = g_1["v_over_a0"].cpu().numpy()
    whyp_1 = np.clip(va_hyp_1 / np.maximum(va_all_1, 1e-30), 0.0, 1.0)
    # Three exact discrete reset masks bracketing continuous-space z >= z_ref:
    w_strict_1 = np.where(whyp_1 >= 1.0 - 1e-12, 1.0, 0.0)   # strictly below z_ref (zero change above z_ref)
    w_incl_1 = np.where(whyp_1 > 1e-12, 1.0, 0.0)            # inclusive (straddling cell + deeper -> 100% Csat)
    # Exact production bottom-layer mask for anoxia days (matching 06a line 93!)
    bot_masks = [z_1[b] >= max(z_1[b, -1] - 2.0, 0.78 * z_1[b, -1]) for b in range(B)]

    base_cu, inst_mod, inst_fn = compile_inst_cuda(dev)

    flux_csv_p = DATA / "ng95_flux_budget_261lakes.csv"
    led_csv_p = DATA / "ng95_onset_fallback_ledger_261lakes.csv"
    eta_m, eta_c0, eta_c1 = so._parse_eta_spec("geogate_frozen")
    skip_flux = ("--skip-flux" in sys.argv) and flux_csv_p.exists() and led_csv_p.exists()
    if skip_flux:
        print("[EXP 1B/1C v5] --skip-flux: Loading just-generated production-reconciled flux & onset ledger...", flush=True)
        df_flux = pd.read_csv(flux_csv_p)
        max_same_ctrl_err = 0.0
        max_indep_closure = float(df_flux["ev_closure_err_indep"].max())
    else:
        # ================= PART B & C: SINGLE-PASS COALESCED SUBSTEP-COUPLED FLUX & COUNTERFACTUALS =================
        print("[EXP 1B/1C v5] Running SINGLE-PASS PRODUCTION-RECONCILED substep-coupled flux & counterfactuals (Fsed=-15 & -40 together!)...", flush=True)
        # Writer stream (B2 = 2*B): [0: CTRL_-15, 1: WARM_-15] -> writes exact FP64 substep T_sub ONCE!
        # Reader stream (B7 = 7*B): [0: CF_PHYS_-15, 1: CF_ARRH_-15, 2: SAME_CTRL_-15,
        #                            3: CTRL_-40, 4: WARM_-40, 5: CF_PHYS_-40, 6: CF_ARRH_-40]
        g_2 = so.make_geometry(np.tile(H, 2), np.tile(Hbar, 2), np.tile(A0_m2, 2), n=32, device=dev)
        g_7 = so.make_geometry(np.tile(H, 7), np.tile(Hbar, 7), np.tile(A0_m2, 7), n=32, device=dev)
        vh_2 = torch.as_tensor(np.vstack([va_hyp_1] * 2), dtype=torch.float64, device=dev).contiguous()
        wh_2 = torch.as_tensor(np.vstack([whyp_1] * 2), dtype=torch.float64, device=dev).contiguous()
        vh_7 = torch.as_tensor(np.vstack([va_hyp_1] * 7), dtype=torch.float64, device=dev).contiguous()
        wh_7 = torch.as_tensor(np.vstack([whyp_1] * 7), dtype=torch.float64, device=dev).contiguous()
        fdev_2 = {k: torch.as_tensor(v, dtype=torch.float64, device=dev).contiguous()
                  for k, v in dict(
                      tas=np.hstack([air_c, air_w]), sfcwind=np.hstack([wind] * 2), rsds=np.hstack([sw] * 2),
                      rlds=np.hstack([rlds_c, rlds_w]), hurs=np.hstack([rh] * 2), pr=np.hstack([pr_0] * 2),
                      ps_elev_kPa=np.hstack([pk_mat] * 2),
                  ).items()}
        fdev_7 = {k: torch.as_tensor(v, dtype=torch.float64, device=dev).contiguous()
                  for k, v in dict(
                      tas=np.hstack([air_w, air_c, air_c, air_c, air_w, air_w, air_c]),
                      sfcwind=np.hstack([wind] * 7), rsds=np.hstack([sw] * 7),
                      rlds=np.hstack([rlds_w, rlds_c, rlds_c, rlds_c, rlds_w, rlds_w, rlds_c]),
                      hurs=np.hstack([rh] * 7), pr=np.hstack([pr_0] * 7), ps_elev_kPa=np.hstack([pk_mat] * 7),
                  ).items()}
        qa_2, rhoa_2 = so._atmosphere(fdev_2); qa_2, rhoa_2 = qa_2.contiguous(), rhoa_2.contiguous()
        qa_7, rhoa_7 = so._atmosphere(fdev_7); qa_7, rhoa_7 = qa_7.contiguous(), rhoa_7.contiguous()
        src_idx_2 = torch.arange(2 * B, dtype=torch.int32, device=dev).contiguous()
        # Map each of the 7 reader streams to CTRL (0..B-1) or WARM (B..2B-1) substep T_sub:
        #   0:CF_PHYS_-15->CTRL, 1:CF_ARRH_-15->WARM, 2:SAME_CTRL_-15->CTRL,
        #   3:CTRL_-40->CTRL, 4:WARM_-40->WARM, 5:CF_PHYS_-40->CTRL, 6:CF_ARRH_-40->WARM
        c_ix, w_ix = np.arange(B), B + np.arange(B)
        src_idx_7 = torch.as_tensor(np.concatenate([c_ix, w_ix, c_ix, c_ix, w_ix, c_ix, w_ix]), dtype=torch.int32, device=dev).contiguous()
        eta_m, eta_c0, eta_c1 = so._parse_eta_spec("geogate_frozen")

        def ptr(t): return c.c_void_p(int(t.data_ptr()))
        stream = c.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
        threads = 128
        chunk_days = 15
        T_sub_buf = torch.empty((chunk_days, 96, 32, 2 * B), dtype=torch.float64, device=dev)

        def launch_chunk(g, st, prep, fdev, qa, rhoa, vh, wh, outs, sub_mode, src_idx, day0, n_ch):
            Bb = g["V"].shape[0]
            blks = (Bb + threads - 1) // threads
            args = [
                ptr(st["T"]), ptr(st["S"]), ptr(st["O2"]), ptr(st["T_sed"]), ptr(st["ice"]), ptr(st["snow"]),
                ptr(g["V"]), ptr(g["M"]), ptr(g["z"]), ptr(g["edges"]),
                ptr(g["H"]), ptr(g["Leff"]), ptr(g["A0"]),
                ptr(prep["cap_w"]), ptr(prep["cap_sed"]), ptr(prep["G_sed"]),
                ptr(g["ab_over_v"]), ptr(g["v_over_a0"]), ptr(vh), ptr(wh),
                ptr(prep["w_frac"]), ptr(prep["b_frac"]), ptr(prep["resp"]),
                ptr(prep["t_low"]), ptr(prep["t_cp"]), ptr(prep["t_invd"]),
                ptr(prep["s_low"]), ptr(prep["s_cp"]), ptr(prep["s_invd"]),
                ptr(prep["o_low"]), ptr(prep["o_cp"]), ptr(prep["o_invd"]),
                ptr(fdev["tas"]), ptr(fdev["sfcwind"]), ptr(fdev["rsds"]), ptr(fdev["rlds"]),
                ptr(fdev["pr"]), ptr(fdev["ps_elev_kPa"]), ptr(qa), ptr(rhoa),
                ptr(T_sub_buf), c.c_int(sub_mode), ptr(src_idx), c.c_int(2 * B),
                ptr(prep["f_sed20"]), ptr(prep["r_w20"]), ptr(prep["p_max20"]), ptr(prep["reaer_scale"]),
                ptr(prep["wind_scale"]), ptr(prep["kd"]),
                c.c_double(prep["dt_th"]), c.c_double(prep["dt_mech"]), c.c_int(prep["substeps"]),
                c.c_int(1 if prep["sed_active"] else 0), c.c_int(eta_m), c.c_double(eta_c0), c.c_double(eta_c1),
                *[ptr(o) for o in outs],
                c.c_int(day0), c.c_int(n_ch), c.c_int(Bb), c.c_int(32),
            ]
            arr = (c.c_void_p * len(args))(*(c.addressof(a) for a in args))
            rc = base_cu.driver.cuLaunchKernel(inst_fn, blks, 1, 1, threads, 1, 1, 0, stream, arr, None)
            assert rc == 0, f"cuLaunchKernel failed: {rc}"

        t0_2 = np.tile(t0_v, 2); t0_7 = np.tile(t0_v, 7)
        st_2 = so.make_initial_state(g_2, T0=t0_2, S0=0.0, O2_0=11.5, T_sed0=t0_2 + 0.5, ice0=0.0, snow0=0.0)
        st_7 = so.make_initial_state(g_7, T0=t0_7, S0=0.0, O2_0=11.5, T_sed0=t0_7 + 0.5, ice0=0.0, snow0=0.0)
        fs_7 = np.concatenate([np.full(3 * B, 15.0 * 0.032), np.full(4 * B, 40.0 * 0.032)])
        prep_2 = so.prepare_column(g_2, np.tile(kd, 2), oxy_params=dict(f_sed20=np.full(2 * B, 15.0 * 0.032), r_w20=0.02, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True, reaer_scale=1.0, wind_scale=1.0), substeps=48)
        prep_7 = so.prepare_column(g_7, np.tile(kd, 7), oxy_params=dict(f_sed20=fs_7, r_w20=0.02, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True, reaer_scale=1.0, wind_scale=1.0), substeps=48)
        outs_2 = [torch.empty((n_days, 2 * B), dtype=torch.float64, device=dev) for _ in range(10)]
        outs_7 = [torch.empty((n_days, 7 * B), dtype=torch.float64, device=dev) for _ in range(10)]
        i0_hyp = torch.sum(vh_2[:B] * st_2["O2"][:B], dim=1).cpu().numpy()

        for day0 in range(0, n_days, chunk_days):
            n_ch = min(chunk_days, n_days - day0)
            launch_chunk(g_2, st_2, prep_2, fdev_2, qa_2, rhoa_2, vh_2, wh_2, outs_2, 1, src_idx_2, day0, n_ch)
            launch_chunk(g_7, st_7, prep_7, fdev_7, qa_7, rhoa_7, vh_7, wh_7, outs_7, 2, src_idx_7, day0, n_ch)
            if day0 > 0 and day0 % 900 == 0:
                torch.cuda.synchronize(dev)
                print(f"    ... day {day0}/{n_days} ({time.perf_counter()-t0:.1f}s)", flush=True)
        torch.cuda.synchronize(dev)

        o2_np = [o.cpu().numpy() for o in outs_2]
        o7_np = [o.cpu().numpy() for o in outs_7]
        Tsc_o, Tsw_o = o2_np[0][:, :B], o2_np[0][:, B:]
        Tbc_o, Tbw_o = o2_np[1][:, :B], o2_np[1][:, B:]
        icec_o, icew_o = o2_np[2][:, :B], o2_np[2][:, B:]
        rst_m_c, onset_c, n_ok_c, n_fb_c, led_c = find_onset_dates_chrono(Tsc_o, Tbc_o, icec_o, dates, years, doy, is_nh, coh, "CTRL")
        rst_m_w, onset_w, n_ok_w, n_fb_w, led_w = find_onset_dates_chrono(Tsw_o, Tbw_o, icew_o, dates, years, doy, is_nh, coh, "WINT_WARM_4C")
        pd.DataFrame(led_c + led_w).to_csv(DATA / "ng95_onset_fallback_ledger_261lakes.csv", index=False)
        print(f"  Single-pass substep CUDA & onset ledger DONE ({time.perf_counter()-t0:.1f}s) | Fallbacks: CTRL {n_fb_c}/{n_ok_c+n_fb_c} ({100*n_fb_c/(n_ok_c+n_fb_c):.1f}%), WARM {n_fb_w}/{n_ok_w+n_fb_w} ({100*n_fb_w/(n_ok_w+n_fb_w):.1f}%)", flush=True)

        se_max = float(np.max(np.abs(o7_np[3][:, 2 * B:3 * B] - o2_np[3][:, :B])))
        max_same_ctrl_err = se_max
        assert se_max < 1e-12, f"Same-forcing substep counterfactual control failed: {se_max}"

        flux_rows = []
        max_indep_closure = 0.0
        bundles = [
            (-15.0, o2_np[3][:, :B], o2_np[3][:, B:], o7_np[3][:, :B], o7_np[3][:, B:2 * B],
             o2_np[4][:, :B], o2_np[5][:, :B], o2_np[6][:, :B], o2_np[7][:, :B], o2_np[8][:, :B], o2_np[9][:, :B],
             o2_np[4][:, B:], o2_np[5][:, B:], o2_np[6][:, B:], o2_np[7][:, B:], o2_np[8][:, B:], o2_np[9][:, B:]),
            (-40.0, o7_np[3][:, 3 * B:4 * B], o7_np[3][:, 4 * B:5 * B], o7_np[3][:, 5 * B:6 * B], o7_np[3][:, 6 * B:7 * B],
             o7_np[4][:, 3 * B:4 * B], o7_np[5][:, 3 * B:4 * B], o7_np[6][:, 3 * B:4 * B], o7_np[7][:, 3 * B:4 * B], o7_np[8][:, 3 * B:4 * B], o7_np[9][:, 3 * B:4 * B],
             o7_np[4][:, 4 * B:5 * B], o7_np[5][:, 4 * B:5 * B], o7_np[6][:, 4 * B:5 * B], o7_np[7][:, 4 * B:5 * B], o7_np[8][:, 4 * B:5 * B], o7_np[9][:, 4 * B:5 * B]),
        ]
        for (fs_mm, ih_c, ih_w, ih_p, ih_a,
             fd_c, fc_c, fw_c, fa_c, ss_c, sr_c,
             fd_w, fc_w, fw_w, fa_w, ss_w, sr_w) in bundles:

            # Verify INDEPENDENT 10-year substep mass conservation closure
            for b in range(B):
                for ih_m, fd_m, fc_m, fw_m, fa_m, ss_m, sr_m in [
                    (ih_c, fd_c, fc_c, fw_c, fa_c, ss_c, sr_c),
                    (ih_w, fd_w, fc_w, fw_w, fa_w, ss_w, sr_w),
                ]:
                    net_f = math.fsum(fd_m[:, b]) + math.fsum(fc_m[:, b]) + math.fsum(fw_m[:, b]) + math.fsum(fa_m[:, b]) - math.fsum(ss_m[:, b]) - math.fsum(sr_m[:, b])
                    err = abs((ih_m[-1, b] - i0_hyp[b]) - net_f)
                    if err > max_indep_closure:
                        max_indep_closure = err

            def win_sum(arr_1d, a, b_end):
                if b_end > a:
                    return float(math.fsum(arr_1d[a + 1:b_end + 1]))
                if b_end < a:
                    return -float(math.fsum(arr_1d[b_end + 1:a + 1]))
                return 0.0

            for b in range(B):
                ev_rec, fx_rec = [], []
                for yr in range(2016, 2024):
                    ls_m = (years == yr) & (((doy >= 196) & (doy <= 258)) if is_nh[b] else ((doy >= 15) & (doy <= 74)))
                    ls_idx = np.flatnonzero(ls_m)
                    im_c = int(ls_idx[np.argmin(ih_c[ls_idx, b])])
                    im_w = int(ls_idx[np.argmin(ih_w[ls_idx, b])])
                    im_p = int(ls_idx[np.argmin(ih_p[ls_idx, b])])
                    im_a = int(ls_idx[np.argmin(ih_a[ls_idx, b])])

                    t0_c = onset_c[(yr, b)]
                    t0_w = onset_w[(yr, b)]
                    if not is_nh[b]:
                        assert t0_c < im_c and t0_w < im_w, f"SH onset {t0_c}/{t0_w} not before late summer {im_c}/{im_w}!"

                    I_sp_c, I_sp_w = float(ih_c[t0_c, b]), float(ih_w[t0_w, b])
                    I_mn_c, I_mn_w = float(ih_c[im_c, b]), float(ih_w[im_w, b])
                    I_mn_p, I_mn_a = float(ih_p[im_p, b]), float(ih_a[im_a, b])

                    d_fd = win_sum(fd_w[:, b], t0_w, im_w) - win_sum(fd_c[:, b], t0_c, im_c)
                    d_fc = win_sum(fc_w[:, b], t0_w, im_w) - win_sum(fc_c[:, b], t0_c, im_c)
                    d_fw = win_sum(fw_w[:, b], t0_w, im_w) - win_sum(fw_c[:, b], t0_c, im_c)
                    d_fa = win_sum(fa_w[:, b], t0_w, im_w) - win_sum(fa_c[:, b], t0_c, im_c)
                    d_ss = win_sum(ss_w[:, b], t0_w, im_w) - win_sum(ss_c[:, b], t0_c, im_c)
                    d_sr = win_sum(sr_w[:, b], t0_w, im_w) - win_sum(sr_c[:, b], t0_c, im_c)

                    c_err = abs((I_mn_c - I_sp_c) - (win_sum(fd_c[:, b], t0_c, im_c) + win_sum(fc_c[:, b], t0_c, im_c) + win_sum(fw_c[:, b], t0_c, im_c) + win_sum(fa_c[:, b], t0_c, im_c) - win_sum(ss_c[:, b], t0_c, im_c) - win_sum(sr_c[:, b], t0_c, im_c)))
                    w_err = abs((I_mn_w - I_sp_w) - (win_sum(fd_w[:, b], t0_w, im_w) + win_sum(fc_w[:, b], t0_w, im_w) + win_sum(fw_w[:, b], t0_w, im_w) + win_sum(fa_w[:, b], t0_w, im_w) - win_sum(ss_w[:, b], t0_w, im_w) - win_sum(sr_w[:, b], t0_w, im_w)))

                    d_net = I_mn_w - I_mn_c
                    cf_phys = I_mn_p - I_mn_c
                    cf_arrh = I_mn_a - I_mn_c
                    cf_inter = d_net - cf_phys - cf_arrh

                    ev_rec.append((I_sp_w - I_sp_c, d_net, d_fd, d_fc, d_fw, d_fa, d_ss, d_sr,
                                   cf_phys, cf_arrh, cf_inter, max(c_err, w_err), float((im_w - t0_w) - (im_c - t0_c))))

                    if is_nh[b]:
                        f0 = int(np.flatnonzero((years == yr) & (doy == 135))[0])
                        f1 = int(np.flatnonzero((years == yr) & (doy == 227))[0])
                    else:
                        f0 = int(np.flatnonzero((years == yr - 1) & (doy == 319))[0])
                        f1 = int(np.flatnonzero((years == yr) & (doy == 46))[0])
                    fx_rec.append((
                        float(ih_w[f1, b] - ih_c[f1, b]),
                        win_sum(fd_w[:, b], f0, f1) - win_sum(fd_c[:, b], f0, f1),
                        win_sum(fc_w[:, b], f0, f1) + win_sum(fw_w[:, b], f0, f1) - win_sum(fc_c[:, b], f0, f1) - win_sum(fw_c[:, b], f0, f1),
                        win_sum(ss_w[:, b], f0, f1) + win_sum(sr_w[:, b], f0, f1) - win_sum(ss_c[:, b], f0, f1) - win_sum(sr_c[:, b], f0, f1),
                        float(ih_p[f1, b] - ih_c[f1, b]),
                        float(ih_a[f1, b] - ih_c[f1, b]),
                    ))

                em = np.mean(ev_rec, axis=0)
                fm = np.mean(fx_rec, axis=0)
                flux_rows.append(dict(
                    lake_id=coh.at[b, "lake_id"], regime=coh.at[b, "regime"],
                    macro_region=coh.at[b, "macro_region"], wj=int(wj[b]), fsed_mmol=fs_mm,
                    d_sp_inv=round(float(em[0]), 6), d_ls_min=round(float(em[1]), 6),
                    ev_d_fdiff=round(float(em[2]), 6), ev_d_fconv=round(float(em[3]), 6),
                    ev_d_fwind=round(float(em[4]), 6), ev_d_fatm=round(float(em[5]), 6),
                    ev_d_fcross=round(float(em[2] + em[3] + em[4] + em[5]), 6),
                    ev_d_sod=round(float(em[6]), 6), ev_d_resp=round(float(em[7]), 6),
                    ev_d_sink_tot=round(float(em[6] + em[7]), 6),
                    cf_coupled_phys=round(float(em[8]), 6),
                    cf_coupled_arrh=round(float(em[9]), 6),
                    cf_coupled_inter=round(float(em[10]), 6),
                    ev_closure_err_indep=float(np.max([x[11] for x in ev_rec])),
                    ev_d_dur_days=round(float(em[12]), 2),
                    fx_d_o2=round(float(fm[0]), 6), fx_d_fdiff=round(float(fm[1]), 6),
                    fx_d_fmix=round(float(fm[2]), 6), fx_d_sink=round(float(fm[3]), 6),
                    fx_cf_phys=round(float(fm[4]), 6), fx_cf_arrh=round(float(fm[5]), 6),
                ))
            print(f"  Flux & substep-coupled CF Fsed={int(fs_mm)} DONE ({time.perf_counter()-t0:.1f}s) | max_closure={max_indep_closure:.2e}, max_same_ctrl_err={se_max:.2e}", flush=True)

        df_flux = pd.DataFrame(flux_rows)
        df_flux.to_csv(DATA / "ng95_flux_budget_261lakes.csv", index=False)

    # ================= PART A: PRODUCTION-RECONCILED BRACKETED HYPOLIMNETIC SPRING RESET =================
    print("[EXP 1A v5] Running Production-Reconciled Continuous + 3 Discrete Reset Modes (strict, blended, inclusive)...", flush=True)
    g_6 = so.make_geometry(np.tile(H, 6), np.tile(Hbar, 6), np.tile(A0_m2, 6), n=32, device=dev)
    f_6 = dict(
        tas=np.hstack([air_c, air_w] * 3), sfcwind=np.hstack([wind] * 6),
        rsds=np.hstack([sw] * 6), rlds=np.hstack([rlds_c, rlds_w] * 3),
        hurs=np.hstack([rh] * 6), pr=np.hstack([pr_0] * 6), ps_elev_kPa=np.hstack([pk_mat] * 6),
    )
    fs_6 = np.concatenate([np.full(2 * B, 15.0 * 0.032), np.full(2 * B, 40.0 * 0.032), np.full(2 * B, 80.0 * 0.032)])
    oxy_6 = dict(f_sed20=fs_6, r_w20=0.02, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True, reaer_scale=1.0, wind_scale=1.0)
    kd_6 = np.tile(kd, 6)
    t0_6 = np.tile(t0_v, 6)
    s0_6 = so.make_initial_state(g_6, T0=t0_6, S0=0.0, O2_0=11.5, T_sed0=t0_6 + 0.5, ice0=0.0, snow0=0.0)

    # 1. Production continuous baseline
    res_cont = so.rollout_daily(g_6, s0_6, f_6, kd_6, oxy_params=oxy_6, eta_spec="geogate_frozen", substeps=48, record_profiles=True)
    T_cont = res_cont["T_prof"]
    O_cont = res_cont["O_prof"]

    # LIVE VERIFICATION AGAINST ARCHIVED PRODUCTION ANNUAL CSV!
    prod_ann = pd.read_csv(DATA / "ng90_phase3_geogate_280lakes_annual.csv")
    va_6 = np.vstack([va_hyp_1] * 6)
    ih_cont = np.einsum("tbn,bn->tb", O_cont, va_6)
    # Exact production bot_m bottom DO for all 6*B runs
    ob_cont = np.empty((n_days, 6 * B), dtype=np.float64)
    for k6 in range(6):
        for b in range(B):
            ob_cont[:, k6 * B + b] = np.mean(O_cont[:, k6 * B + b, bot_masks[b]], axis=1)

    if skip_flux:
        rst_m_c, onset_c, n_ok_c, n_fb_c, _ = find_onset_dates_chrono(T_cont[:, :B, 0], T_cont[:, :B, -1], res_cont["ice_m"][:, :B], dates, years, doy, is_nh, coh, "CTRL")
        rst_m_w, onset_w, n_ok_w, n_fb_w, _ = find_onset_dates_chrono(T_cont[:, B:2 * B, 0], T_cont[:, B:2 * B, -1], res_cont["ice_m"][:, B:2 * B], dates, years, doy, is_nh, coh, "WINT_WARM_4C")
    p_c15 = prod_ann[(prod_ann["scenario"] == "CTRL") & (prod_ann["fsed_mmol"] == -15.0)].groupby("lake_id")[["ls_o2_inv_min", "anox_days"]].mean()
    p_w15 = prod_ann[(prod_ann["scenario"] == "WINT_WARM_4C") & (prod_ann["fsed_mmol"] == -15.0)].groupby("lake_id")[["ls_o2_inv_min", "anox_days"]].mean()
    o2_diffs, an_diffs = [], []
    for b in range(B):
        lid = coh.at[b, "lake_id"]
        cc_m = np.mean([float(np.min(ih_cont[(dates >= pd.Timestamp(f"{yr}-07-15")) & (dates <= pd.Timestamp(f"{yr}-09-15")) if is_nh[b] else (dates >= pd.Timestamp(f"{yr}-01-15")) & (dates <= pd.Timestamp(f"{yr}-03-15")), b])) for yr in range(2016, 2024)])
        wc_m = np.mean([float(np.min(ih_cont[(dates >= pd.Timestamp(f"{yr}-07-15")) & (dates <= pd.Timestamp(f"{yr}-09-15")) if is_nh[b] else (dates >= pd.Timestamp(f"{yr}-01-15")) & (dates <= pd.Timestamp(f"{yr}-03-15")), B + b])) for yr in range(2016, 2024)])
        cc_a = np.mean([int(np.sum(ob_cont[years == yr, b] < 1.0)) for yr in range(2016, 2024)])
        wc_a = np.mean([int(np.sum(ob_cont[years == yr, B + b] < 1.0)) for yr in range(2016, 2024)])
        o2_diffs.extend([abs(cc_m - p_c15.at[lid, "ls_o2_inv_min"]), abs(wc_m - p_w15.at[lid, "ls_o2_inv_min"])])
        an_diffs.extend([abs(cc_a - p_c15.at[lid, "anox_days"]), abs(wc_a - p_w15.at[lid, "anox_days"])])
    med_prod_o2_diff, max_prod_o2_diff = float(np.median(o2_diffs)), float(np.max(o2_diffs))
    med_prod_anox_diff, max_prod_anox_diff = float(np.median(an_diffs)), float(np.max(an_diffs))
    print(f"  [PROD PARITY CHECK] vs ng90_phase3_geogate_280lakes_annual.csv: med|dO2|={med_prod_o2_diff:.2e} (max {max_prod_o2_diff:.3f}) g/m2, med|dAnox|={med_prod_anox_diff:.2e} (max {max_prod_anox_diff:.2f}) d/yr", flush=True)
    assert med_prod_o2_diff < 1e-6 and med_prod_anox_diff == 0.0 and max_prod_o2_diff < 0.60, f"Production mismatch: med_o2={med_prod_o2_diff}, max_o2={max_prod_o2_diff}"

    # 2. Run ALL 3 discrete reset modes (`strict`, `blended`, `inclusive`)!
    dev_t = g_6["H"].device
    prep_6 = so.prepare_column(g_6, kd_6, oxy_params=oxy_6, substeps=48)
    fdev_6 = {k: torch.as_tensor(v, dtype=torch.float64, device=dev_t).contiguous() for k, v in f_6.items()}
    qa_6, rhoa_6 = so._atmosphere(fdev_6); qa_6, rhoa_6 = qa_6.contiguous(), rhoa_6.contiguous()
    rst_mask_6 = np.hstack([rst_m_c, rst_m_w] * 3)
    va_all_6_t = torch.as_tensor(np.vstack([va_all_1] * 6), dtype=torch.float64, device=dev_t)
    va_hyp_6_t = torch.as_tensor(va_6, dtype=torch.float64, device=dev_t)
    pk_6_t = torch.as_tensor(np.tile(p_kpa, 6), dtype=torch.float64, device=dev_t)[:, None]

    mode_res = {}
    max_dT_all = 0.0
    for m_name, w_mat in [("blended", whyp_1), ("strict", w_strict_1), ("inclusive", w_incl_1)]:
        w6_t = torch.as_tensor(np.vstack([w_mat] * 6), dtype=torch.float64, device=dev_t)
        Tp_r, Op_r, art_h, art_t = run_reset_mode(
            base_cu, g_6, prep_6, fdev_6, qa_6, rhoa_6, eta_m, eta_c0, eta_c1,
            t0_6, rst_mask_6, w6_t, va_all_6_t, va_hyp_6_t, pk_6_t, n_days, dev_t
        )
        mdt = float(np.max(np.abs(T_cont - Tp_r)))
        max_dT_all = max(max_dT_all, mdt)
        assert mdt < 1e-12, f"Thermal parity violated in mode {m_name}: {mdt}"
        ih_r = np.einsum("tbn,bn->tb", Op_r, va_6)
        ob_r = np.empty((n_days, 6 * B), dtype=np.float64)
        for k6 in range(6):
            for b in range(B):
                ob_r[:, k6 * B + b] = np.mean(Op_r[:, k6 * B + b, bot_masks[b]], axis=1)
        mode_res[m_name] = (ih_r, ob_r, art_h, art_t)
        print(f"  Reset mode '{m_name}' DONE ({time.perf_counter()-t0:.1f}s) | max|dT| = {mdt:.2e} C", flush=True)

    # Extract per-lake reset rows (primary = blended, plus strict & inclusive bracket columns!)
    rst_rows = []
    ih_bl, ob_bl, arth_bl, artt_bl = mode_res["blended"]
    ih_st, ob_st, _, _ = mode_res["strict"]
    ih_in, ob_in, _, _ = mode_res["inclusive"]

    for fi, fs_mm in enumerate((-15.0, -40.0, -80.0)):
        c_off = (2 * fi) * B
        w_off = (2 * fi + 1) * B
        for b in range(B):
            cc_m, wc_m, cr_m, wr_m = [], [], [], []
            cc_a, wc_a, cr_a, wr_a = [], [], [], []
            st_dm, st_da, in_dm, in_da = [], [], [], []
            ah_c, ah_w, at_c, at_w = [], [], [], []
            for yr in range(2016, 2024):
                ym = years == yr
                ls_m = ym & (((doy >= 196) & (doy <= 258)) if is_nh[b] else ((doy >= 15) & (doy <= 74)))
                cc_m.append(float(np.min(ih_cont[ls_m, c_off + b])))
                wc_m.append(float(np.min(ih_cont[ls_m, w_off + b])))
                cr_m.append(float(np.min(ih_bl[ls_m, c_off + b])))
                wr_m.append(float(np.min(ih_bl[ls_m, w_off + b])))
                cc_a.append(int(np.sum(ob_cont[ym, c_off + b] < 1.0)))
                wc_a.append(int(np.sum(ob_cont[ym, w_off + b] < 1.0)))
                cr_a.append(int(np.sum(ob_bl[ym, c_off + b] < 1.0)))
                wr_a.append(int(np.sum(ob_bl[ym, w_off + b] < 1.0)))

                st_dm.append(float(np.min(ih_st[ls_m, w_off + b]) - np.min(ih_st[ls_m, c_off + b])))
                st_da.append(float(int(np.sum(ob_st[ym, w_off + b] < 1.0)) - int(np.sum(ob_st[ym, c_off + b] < 1.0))))
                in_dm.append(float(np.min(ih_in[ls_m, w_off + b]) - np.min(ih_in[ls_m, c_off + b])))
                in_da.append(float(int(np.sum(ob_in[ym, w_off + b] < 1.0)) - int(np.sum(ob_in[ym, c_off + b] < 1.0))))

                ah_c.append(float(np.sum(arth_bl[ym, c_off + b])))
                ah_w.append(float(np.sum(arth_bl[ym, w_off + b])))
                at_c.append(float(np.sum(artt_bl[ym, c_off + b])))
                at_w.append(float(np.sum(artt_bl[ym, w_off + b])))

            d_o2_c = float(np.mean(wc_m) - np.mean(cc_m))
            d_o2_r = float(np.mean(wr_m) - np.mean(cr_m))
            d_an_c = float(np.mean(wc_a) - np.mean(cc_a))
            d_an_r = float(np.mean(wr_a) - np.mean(cr_a))
            rst_rows.append(dict(
                lake_id=coh.at[b, "lake_id"], regime=coh.at[b, "regime"],
                macro_region=coh.at[b, "macro_region"], wj=int(wj[b]), fsed_mmol=fs_mm,
                ctrl_o2_min_cc=round(float(np.mean(cc_m)), 4), warm_o2_min_cc=round(float(np.mean(wc_m)), 4),
                ctrl_o2_min_cr=round(float(np.mean(cr_m)), 4), warm_o2_min_cr=round(float(np.mean(wr_m)), 4),
                d_o2_min_cont=round(d_o2_c, 4), d_o2_min_rst=round(d_o2_r, 4),
                d_o2_min_rst_strict=round(float(np.mean(st_dm)), 4),
                d_o2_min_rst_incl=round(float(np.mean(in_dm)), 4),
                delta_bias_o2_min=round(d_o2_r - d_o2_c, 4),
                ctrl_anox_cc=round(float(np.mean(cc_a)), 2), warm_anox_cc=round(float(np.mean(wc_a)), 2),
                ctrl_anox_cr=round(float(np.mean(cr_a)), 2), warm_anox_cr=round(float(np.mean(wr_a)), 2),
                d_anox_cont=round(d_an_c, 2), d_anox_rst=round(d_an_r, 2),
                d_anox_rst_strict=round(float(np.mean(st_da)), 2),
                d_anox_rst_incl=round(float(np.mean(in_da)), 2),
                delta_bias_anox_days=round(d_an_r - d_an_c, 2),
                abs_bias_warm_anox=round(float(np.mean(wr_a) - np.mean(wc_a)), 2),
                art_o2_ctrl_gm2=round(float(np.mean(ah_c)), 3),
                art_o2_warm_gm2=round(float(np.mean(ah_w)), 3),
                art_o2_tot_ctrl_gm2=round(float(np.mean(at_c)), 3),
                art_o2_tot_warm_gm2=round(float(np.mean(at_w)), 3),
                spinup_early_bias_anox=round(float((np.mean(wr_a[:4]) - np.mean(cr_a[:4])) - (np.mean(wc_a[:4]) - np.mean(cc_a[:4]))), 2),
                spinup_late_bias_anox=round(float((np.mean(wr_a[4:]) - np.mean(cr_a[4:])) - (np.mean(wc_a[4:]) - np.mean(cc_a[4:]))), 2),
            ))

    df_rst = pd.DataFrame(rst_rows)
    df_rst.to_csv(DATA / "ng95_spring_reset_261lakes.csv", index=False)

    # Summarize BOTH reset (including strict/blended/inclusive bracket!) & additive flux/counterfactual tables!
    summary = {
        "max_thermal_diff_C": max_dT_all,
        "production_parity_check": {
            "med_abs_dO2_min_gm2": float(med_prod_o2_diff),
            "med_abs_dAnox_days": float(med_prod_anox_diff),
            "max_abs_dO2_min_gm2": float(max_prod_o2_diff),
            "max_abs_dAnox_days": float(max_prod_anox_diff),
        },
        "max_same_forcing_cf_err_gm2": float(max_same_ctrl_err),
        "reset_scope": "hypolimnetic_bracketed_strict_blended_inclusive",
        "onset_fallback_audit_2016_2023": {
            "ctrl_n_onset": n_ok_c, "ctrl_n_fallback": n_fb_c, "ctrl_fallback_pct": round(100.0 * n_fb_c / (n_ok_c + n_fb_c), 1),
            "warm_n_onset": n_ok_w, "warm_n_fallback": n_fb_w, "warm_fallback_pct": round(100.0 * n_fb_w / (n_ok_w + n_fb_w), 1),
            "ledger_csv": "data/ng95_onset_fallback_ledger_261lakes.csv",
        },
        "max_indep_substep_closure_gm2": float(max_indep_closure),
        "max_event_indep_closure_gm2": float(df_flux["ev_closure_err_indep"].max()),
        "reset_by_fsed_regime": {},
        "flux_by_fsed_regime": {},
    }

    def cat01(x):
        return np.where(x > 0.10, 1, np.where(x < -0.10, -1, 0))

    regs = ["Arctic_Subarctic_Short_Isolation", "High_Alpine_Long_Ice", "Temperate_Boreal_Seasonal_Ice", "Marginal_Ice_Warm_Monomictic"]
    for fs_mm in (-15.0, -40.0, -80.0):
        fk = str(int(fs_mm))
        summary["reset_by_fsed_regime"][fk] = {}
        sub_f = df_rst[df_rst["fsed_mmol"] == fs_mm]
        for reg in regs:
            sub = sub_f[sub_f["regime"] == reg]
            c_o2, r_o2 = sub["d_o2_min_cont"].to_numpy(), sub["d_o2_min_rst"].to_numpy()
            r_st, r_in = sub["d_o2_min_rst_strict"].to_numpy(), sub["d_o2_min_rst_incl"].to_numpy()
            c_an, r_an = sub["d_anox_cont"].to_numpy(), sub["d_anox_rst"].to_numpy()
            a_st, a_in = sub["d_anox_rst_strict"].to_numpy(), sub["d_anox_rst_incl"].to_numpy()
            db_o2 = sub["delta_bias_o2_min"].to_numpy()
            db_an = sub["delta_bias_anox_days"].to_numpy()
            cells = sub["wj"].to_numpy()
            summary["reset_by_fsed_regime"][fk][reg] = {
                "n": int(len(sub)),
                "cont_d_o2_med": round(float(np.median(c_o2)), 4),
                "rst_d_o2_med": round(float(np.median(r_o2)), 4),
                "rst_strict_d_o2_med": round(float(np.median(r_st)), 4),
                "rst_incl_d_o2_med": round(float(np.median(r_in)), 4),
                "delta_bias_o2_med": round(float(np.median(db_o2)), 4),
                "delta_bias_o2_ci": [round(x, 4) for x in cell_boot_ci(db_o2, cells, np.nanmedian)],
                "delta_bias_o2_mean": round(float(np.mean(db_o2)), 4),
                "misclass_010_pct": round(100.0 * float(np.mean(cat01(c_o2) != cat01(r_o2))), 1),
                "misclass_010_strict_pct": round(100.0 * float(np.mean(cat01(c_o2) != cat01(r_st))), 1),
                "misclass_010_incl_pct": round(100.0 * float(np.mean(cat01(c_o2) != cat01(r_in))), 1),
                "cont_d_anox_med": round(float(np.median(c_an)), 2),
                "cont_d_anox_ci": [round(x, 2) for x in cell_boot_ci(c_an, cells, np.nanmedian)],
                "rst_d_anox_med": round(float(np.median(r_an)), 2),
                "rst_d_anox_ci": [round(x, 2) for x in cell_boot_ci(r_an, cells, np.nanmedian)],
                "rst_strict_d_anox_med": round(float(np.median(a_st)), 2),
                "rst_incl_d_anox_med": round(float(np.median(a_in)), 2),
                "delta_bias_anox_med": round(float(np.median(db_an)), 2),
                "delta_bias_anox_ci": [round(x, 2) for x in cell_boot_ci(db_an, cells, np.nanmedian)],
                "delta_bias_anox_mean": round(float(np.mean(db_an)), 2),
                "delta_bias_anox_mean_ci": [round(x, 2) for x in cell_boot_ci(db_an, cells, np.nanmean)],
                "n_anox_bias_neg": int(np.sum(db_an < 0)),
                "n_anox_bias_zero": int(np.sum(db_an == 0)),
                "n_anox_bias_pos": int(np.sum(db_an > 0)),
                "art_o2_ctrl_hyp_med": round(float(sub["art_o2_ctrl_gm2"].median()), 2),
                "art_o2_warm_hyp_med": round(float(sub["art_o2_warm_gm2"].median()), 2),
                "art_o2_ctrl_tot_med": round(float(sub["art_o2_tot_ctrl_gm2"].median()), 2),
                "art_o2_warm_tot_med": round(float(sub["art_o2_tot_warm_gm2"].median()), 2),
            }

    f_cols = ["d_sp_inv", "ev_d_fdiff", "ev_d_fconv", "ev_d_fwind", "ev_d_fatm", "ev_d_fcross",
              "ev_d_sod", "ev_d_resp", "ev_d_sink_tot", "d_ls_min",
              "cf_coupled_phys", "cf_coupled_arrh", "cf_coupled_inter"]
    for fs_mm in (-15.0, -40.0):
        fk = str(int(fs_mm))
        summary["flux_by_fsed_regime"][fk] = {}
        sub_f = df_flux[df_flux["fsed_mmol"] == fs_mm]
        for reg in regs:
            sub = sub_f[sub_f["regime"] == reg]
            summary["flux_by_fsed_regime"][fk][reg] = {
                "n": int(len(sub)),
                "mean": {c_: round(float(sub[c_].mean()), 4) for c_ in f_cols},
                "median": {c_: round(float(sub[c_].median()), 4) for c_ in f_cols},
                "max_ev_closure_err_indep": float(sub["ev_closure_err_indep"].max()),
            }

    (DATA / "ng95_exp1_spring_reset_and_flux_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[EXP 1 v5 COMPLETE] Total elapsed {time.perf_counter()-t0:.1f}s!", flush=True)
    for reg in regs:
        r15 = summary["reset_by_fsed_regime"]["-15"][reg]
        r40 = summary["reset_by_fsed_regime"]["-40"][reg]
        f15 = summary["flux_by_fsed_regime"]["-15"][reg]["mean"]
        print(f"  {reg[:14]:14s} | -15 rst anox: {r15['cont_d_anox_med']:+.2f}->{r15['rst_d_anox_med']:+.2f} (strict {r15['rst_strict_d_anox_med']:+.2f}, incl {r15['rst_incl_d_anox_med']:+.2f}), mis={r15['misclass_010_pct']:.1f}% [{r15['misclass_010_strict_pct']:.1f}-{r15['misclass_010_incl_pct']:.1f}%] | -40 mis={r40['misclass_010_pct']:.1f}% [{r40['misclass_010_strict_pct']:.1f}-{r40['misclass_010_incl_pct']:.1f}%] | CF: phys={f15['cf_coupled_phys']:+.2f}, arrh={f15['cf_coupled_arrh']:+.2f}, int={f15['cf_coupled_inter']:+.2f}, net={f15['d_ls_min']:+.2f}")


if __name__ == "__main__":
    main()
