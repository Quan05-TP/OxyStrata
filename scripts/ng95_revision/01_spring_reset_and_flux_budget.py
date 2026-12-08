#!/usr/bin/env python3
"""NG95 v4 Decisive Experiment 1 (True Solver-Level Substep Flux Budget, Coupled Trajectory
Counterfactuals & True Hypolimnetic-Only Spring 100% Saturation Reset across all 261 lakes):
  PART A: Paired Continuous Carryover vs. Forced Annual HYPOLIMNETIC-ONLY (z >= z_ref) 100%
          Saturation Reset across all 261 lakes x 3 Fsed (-15, -40, -80) under bit-for-bit
          identical daily thermal states (max|dT| = 0.00 C). Logs exact hypolimnetic artificial
          O2 injected, exact stratification-onset vs. calendar-fallback counts, marginal medians,
          paired means, paired medians with weather-cell 95% bootstrap CIs, and sign counts.
  PART B: TRUE SOLVER-LEVEL INDEPENDENT SUBSTEP FLUX ACCOUNTING (ZERO residual inference!):
          Instruments the 30-min FP64 CUDA substep loop to accumulate independently at every substep:
            - F_diff_zref  : exact telescoping finite-volume diffusive flux across z_ref
            - F_conv_zref  : exact convective overturning transport across z_ref
            - F_wind_zref  : exact wind-entrainment transport across z_ref
            - F_atm_hyp    : direct air-water reaeration entering z >= z_ref (if shallow)
            - S_sod_hyp    : exact substep benthic SOD below z_ref
            - S_resp_hyp   : exact substep pelagic respiration below z_ref
          Independently checks mass closure: (I_end - I_start) - (F_diff + F_conv + F_wind + F_atm - S_sod - S_resp).
  PART C: TRUE COUPLED TRAJECTORY COUNTERFACTUALS (re-running actual 30-min O2 PDE trajectories!):
            - CTRL         : baseline thermal/mixing + CTRL Arrhenius T
            - WARM         : +4 C thermal/mixing + WARM Arrhenius T
            - CF_PHYS_ONLY : +4 C thermal/mixing/duration/ice with CTRL Arrhenius T in biological sinks
            - CF_ARRH_ONLY : CTRL thermal/mixing/duration/ice with WARM Arrhenius T in biological sinks
            - Interaction  : (WARM - CTRL) - (CF_PHYS_ONLY - CTRL) - (CF_ARRH_ONLY - CTRL)
          Reports ADDITIVE REGIME MEANS (exact sum = net mean dO2,min) alongside medians!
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

# Instrumented CUDA kernel source extending symmix_oxy_core._CUDA_SRC with:
#  1) Independent substep hypolimnetic flux accumulation (F_diff, F_conv, F_wind, F_atm, S_sod, S_resp)
#  2) Optional Arrhenius temperature override (for TRUE coupled trajectory counterfactuals!)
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
    const double *ED, const double *T_arrh_ovr, int use_arrh_ovr,
    double ta, double wind, double rsds, double rlds, double pr, double p, double qa, double rhoa,
    double fsed20, double rw20, double pmax20, double reaer_s, double kdv,
    double dt, int sed_active, int n,
    double &fdiff_acc, double &fdiff_c, double &fconv_acc, double &fconv_c,
    double &fatm_acc, double &fatm_c, double &ssod_acc, double &ssod_c, double &sresp_acc, double &sresp_c
) {
    double baseT[40], Scol[40], Ocol[40], Tt[40], St[40], Ot[40];
    double B0[40], B1[40], B2[40], B3[40], B4[40];
    int end_i[40];

    thomas_solve(S, s_low, s_cp, s_invd, Scol, n);
    thomas_solve(O2, o_low, o_cp, o_invd, Ocol, n);
    // 1. EXACT independent finite-volume diffusive face-flux into hypolimnion below z_ref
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

    // 2. EXACT convective overturning transport across z_ref (across all 3 density-pool calls)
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

    // 3. Air-water reaeration entering layer 0 (and z >= z_ref fraction if shallow)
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

    // 4. EXACT substep benthic SOD and pelagic respiration below z_ref
    double ko_hs = 0.96;
    const double LN108 = 0.07696104113612832;
    const double LN107 = 0.06765864847381486;
    for (int i = 0; i < n; ++i) {
        double ti = use_arrh_ovr ? T_arrh_ovr[i] : Tt[i];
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

extern "C" __global__ void rollout_inst_flux_tso(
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
    const double *T_arrh_all, const int *use_arrh_in,
    const double *fsed20_in, const double *rw20_in, const double *pmax20_in, const double *reaer_in,
    const double *wscale_in, const double *kd_in,
    double dt_th, double dt_m, int substeps, int sed_active, int eta_mode, double eta_c0, double eta_c1,
    double *T_surf_out, double *T_bot_out, double *O_bot_out, double *ice_out, double *ihyp_out,
    double *fdiff_out, double *fconv_out, double *fwind_out, double *fatm_out, double *ssod_out, double *sresp_out,
    double *T_prof_out, int record_tprof,
    int day0, int n_days_chunk, int batch, int n
) {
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
    int use_ovr = use_arrh_in[b];

    for (int dk = 0; dk < n_days_chunk; ++dk) {
        long long day = (long long)(day0 + dk);
        long long tb = day * (long long)batch + (long long)b;
        double ta = tas_all[tb], wind = wind_all[tb] * wsc, rsds = rsds_all[tb], rlds = rlds_all[tb];
        double pr = pr_all[tb], p = p_all[tb], qa = qa_all[tb], rhoa = rhoa_all[tb];
        const double *t_ovr_ptr = use_ovr ? (T_arrh_all + tb * (long long)n) : T;

        double fd_a = 0.0, fd_c = 0.0, fc_a = 0.0, fc_c = 0.0, fw_a = 0.0, fw_c = 0.0;
        double fa_a = 0.0, fa_c = 0.0, ss_a = 0.0, ss_c = 0.0, sr_a = 0.0, sr_c = 0.0;
        double sp_a = 0.0, ww_a = 0.0, cn_m = 0.0;

        for (int ph = 0; ph < 2 * substeps; ++ph) {
            thermal_half_inst(
                T, S, O2, Tsed, ice, snow, V, C, Cs, Gs, ABV, VA0, VHYP, WHYP, W, BF, R,
                tl, tc, ti, sl, sc, si, ol, oc, oi, ED, t_ovr_ptr, use_ovr,
                ta, wind, rsds, rlds, pr, p, qa, rhoa,
                fsed20, rw20, pmax20, reaer_s, kdv, dt_th, sed_active, n,
                fd_a, fd_c, fc_a, fc_c, fa_a, fa_c, ss_a, ss_c, sr_a, sr_c
            );
            if ((ph & 1) == 0) {
                double i_before_w = hyp_inv(O2, VHYP, n);
                mech_step_dev(
                    T, S, O2, V, VA0, M, z, ED, H, Leff, A0, ice, wind, rhoa,
                    eta_mode, eta_c0, eta_c1, dt_m, n, sp_a, ww_a, cn_m
                );
                double i_after_w = hyp_inv(O2, VHYP, n);
                kahan_add(fw_a, fw_c, i_after_w - i_before_w);
            }
        }

        T_surf_out[tb] = T[0]; T_bot_out[tb] = T[n - 1];
        O_bot_out[tb] = O2[n - 1]; ice_out[tb] = ice / 917.0;
        ihyp_out[tb] = hyp_inv(O2, VHYP, n);
        fdiff_out[tb] = fd_a; fconv_out[tb] = fc_a; fwind_out[tb] = fw_a;
        fatm_out[tb] = fa_a; ssod_out[tb] = ss_a; sresp_out[tb] = sr_a;
        if (record_tprof) {
            long long p_off = tb * (long long)n;
            for (int i = 0; i < n; ++i) T_prof_out[p_off + i] = T[i];
        }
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
    assert nvrtc.nvrtcCreateProgram(c.byref(prog), src.encode(), b"inst_flux.cu", 0, None, None) == 0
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
    assert base.driver.cuModuleGetFunction(c.byref(fn), mod, b"rollout_inst_flux_tso") == 0
    return base, mod, fn


def launch_inst_rollout(base, fn, g, init_state, forcing_dict, kd, oxy_params, vhyp, whyp,
                        T_arrh_ovr=None, use_arrh_vec=None, record_tprof=False, substeps=48):
    dev = g["H"].device
    prep = so.prepare_column(g, kd, oxy_params=oxy_params, substeps=substeps)
    eta_mode, eta_c0, eta_c1 = so._parse_eta_spec("geogate_frozen")
    T_days = int(forcing_dict["tas"].shape[0])
    B, N = g["V"].shape
    fdev = {k: torch.as_tensor(v, dtype=torch.float64, device=dev).contiguous() for k, v in forcing_dict.items()}
    s = {k: v.clone().contiguous() for k, v in init_state.items()}
    qa_all, rhoa_all = so._atmosphere(fdev)
    qa_all, rhoa_all = qa_all.contiguous(), rhoa_all.contiguous()
    vhyp_t = torch.as_tensor(vhyp, dtype=torch.float64, device=dev).contiguous()
    whyp_t = torch.as_tensor(whyp, dtype=torch.float64, device=dev).contiguous()
    if T_arrh_ovr is None:
        t_ovr_t = torch.zeros((1,), dtype=torch.float64, device=dev)
        u_ovr_t = torch.zeros((B,), dtype=torch.int32, device=dev)
    else:
        t_ovr_t = torch.as_tensor(T_arrh_ovr, dtype=torch.float64, device=dev).contiguous()
        u_ovr_t = torch.as_tensor(use_arrh_vec, dtype=torch.int32, device=dev).contiguous()

    outs = [torch.empty((T_days, B), dtype=torch.float64, device=dev) for _ in range(11)]
    out_tp = torch.empty((T_days, B, N), dtype=torch.float64, device=dev) if record_tprof else torch.zeros((1,), dtype=torch.float64, device=dev)
    i0_hyp = torch.sum(vhyp_t * s["O2"], dim=1).cpu().numpy()

    def ptr(t): return c.c_void_p(int(t.data_ptr()))
    chunk_sz = 365
    threads = 128
    blocks = (B + threads - 1) // threads
    stream = c.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))

    for day0 in range(0, T_days, chunk_sz):
        n_ch = min(chunk_sz, T_days - day0)
        args = [
            ptr(s["T"]), ptr(s["S"]), ptr(s["O2"]), ptr(s["T_sed"]), ptr(s["ice"]), ptr(s["snow"]),
            ptr(g["V"]), ptr(g["M"]), ptr(g["z"]), ptr(g["edges"]),
            ptr(g["H"]), ptr(g["Leff"]), ptr(g["A0"]),
            ptr(prep["cap_w"]), ptr(prep["cap_sed"]), ptr(prep["G_sed"]),
            ptr(g["ab_over_v"]), ptr(g["v_over_a0"]), ptr(vhyp_t), ptr(whyp_t),
            ptr(prep["w_frac"]), ptr(prep["b_frac"]), ptr(prep["resp"]),
            ptr(prep["t_low"]), ptr(prep["t_cp"]), ptr(prep["t_invd"]),
            ptr(prep["s_low"]), ptr(prep["s_cp"]), ptr(prep["s_invd"]),
            ptr(prep["o_low"]), ptr(prep["o_cp"]), ptr(prep["o_invd"]),
            ptr(fdev["tas"]), ptr(fdev["sfcwind"]), ptr(fdev["rsds"]), ptr(fdev["rlds"]),
            ptr(fdev["pr"]), ptr(fdev["ps_elev_kPa"]), ptr(qa_all), ptr(rhoa_all),
            ptr(t_ovr_t), ptr(u_ovr_t),
            ptr(prep["f_sed20"]), ptr(prep["r_w20"]), ptr(prep["p_max20"]), ptr(prep["reaer_scale"]),
            ptr(prep["wind_scale"]), ptr(prep["kd"]),
            c.c_double(prep["dt_th"]), c.c_double(prep["dt_mech"]), c.c_int(prep["substeps"]),
            c.c_int(1 if prep["sed_active"] else 0), c.c_int(eta_mode), c.c_double(eta_c0), c.c_double(eta_c1),
            *[ptr(o) for o in outs], ptr(out_tp), c.c_int(1 if record_tprof else 0),
            c.c_int(day0), c.c_int(n_ch), c.c_int(B), c.c_int(N),
        ]
        arr = (c.c_void_p * len(args))(*(c.addressof(a) for a in args))
        rc = base.driver.cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, stream, arr, None)
        assert rc == 0, f"cuLaunchKernel failed: {rc}"
    torch.cuda.synchronize(dev)

    names = ["T_surf", "T_bot", "O_bot", "ice_m", "I_hyp", "F_diff", "F_conv", "F_wind", "F_atm", "S_sod", "S_resp"]
    res = {nm: o.cpu().numpy() for nm, o in zip(names, outs)}
    res["I_hyp_init"] = i0_hyp
    if record_tprof:
        res["T_prof"] = out_tp.cpu().numpy()
    return res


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
        p = max(H / Hb - 1.0, 0.0)
        z0 = np.maximum(edges_np[b, :-1], zr)
        z1 = np.maximum(edges_np[b, 1:], zr)
        r0 = np.clip(1.0 - np.clip(z0, 0.0, H) / H, 0.0, 1.0)
        r1 = np.clip(1.0 - np.clip(z1, 0.0, H) / H, 0.0, 1.0)
        va[b] = (H / (p + 1.0)) * (r0 ** (p + 1.0) - r1 ** (p + 1.0))
    return va


def compute_rlds_batch(lat_vec, tas_mat, sw_mat, rh_mat, doy_vec):
    lat = np.radians(lat_vec)[None, :]
    doy = doy_vec[:, None]
    decl = np.radians(23.45 * np.sin(2.0 * np.pi * (284.0 + doy) / 365.0))
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0))
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    I0 = 1361.0 * dr / np.pi * (ws * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(ws))
    cs = np.maximum(0.75 * I0, 10.0)
    cld = np.clip(1.12 - sw_mat / cs, 0.05, 0.95)
    tk = tas_mat + 273.15
    es = 6.112 * np.exp(17.67 * tas_mat / (tas_mat + 243.5))
    ea = np.clip((rh_mat / 100.0) * es, 0.2, 50.0)
    eps_a = np.clip(1.24 * (ea / tk) ** (1.0 / 7.0) * (1.0 + 0.17 * cld ** 2), 0.55, 0.99)
    return eps_a * 5.670374419e-8 * (tk ** 4)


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


def find_onset_dates(T_surf, T_bot, ice_m, years, doy, is_nh):
    """Exact stratification-onset day per lake-year with explicit fallback tracking!"""
    n_days, B = T_surf.shape
    reset_mask = np.zeros((n_days, B), dtype=bool)
    onset_idx = {}
    n_onset_ok, n_fallback = 0, 0
    for yr in range(2014, 2024):
        ym = years == yr
        y_indices = np.flatnonzero(ym)
        for b in range(B):
            if is_nh[b]:
                w = y_indices[(doy[y_indices] >= 60) & (doy[y_indices] <= 210)]
                fb = y_indices[np.argmin(np.abs(doy[y_indices] - 135))]
            else:
                w = y_indices[(doy[y_indices] >= 245) | (doy[y_indices] <= 45)]
                fb = y_indices[np.argmin(np.abs(doy[y_indices] - 320))]
            ice_w = ice_m[w, b]
            dt_w = T_surf[w, b] - T_bot[w, b]
            hit = None
            consec = 0
            for k in range(len(w)):
                if ice_w[k] < 0.01 and dt_w[k] >= 1.5:
                    consec += 1
                    if consec >= 3:
                        hit = w[k - 2]
                        break
                else:
                    consec = 0
            if hit is None:
                hit = fb
                if yr >= 2016:
                    n_fallback += 1
            else:
                if yr >= 2016:
                    n_onset_ok += 1
            reset_mask[hit, b] = True
            onset_idx[(yr, b)] = int(hit)
    return reset_mask, onset_idx, n_onset_ok, n_fallback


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

    air_c = wz["air"][:, wj].astype(np.float64)
    wind = wz["wind"][:, wj].astype(np.float64)
    sw = wz["sw"][:, wj].astype(np.float64)
    rh = wz["rh"][:, wj].astype(np.float64)
    pr_0 = np.zeros_like(air_c)
    pk_mat = np.repeat(p_kpa[None, :], n_days, axis=0)
    rlds_c = compute_rlds_batch(lat, air_c, sw, rh, doy.astype(float))

    air_w = air_c.copy()
    nh_w = np.isin(months, [11, 12, 1, 2, 3, 4, 5])
    sh_w = np.isin(months, [5, 6, 7, 8, 9, 10, 11])
    air_w[np.ix_(nh_w, is_nh)] += 4.0
    air_w[np.ix_(sh_w, ~is_nh)] += 4.0
    rlds_w = compute_rlds_batch(lat, air_w, sw, rh, doy.astype(float))

    dev = "cuda"
    g_1 = so.make_geometry(H, Hbar, A0_m2, n=32, device=dev)
    va_hyp_1 = compute_va_hyp_matrix(g_1["edges"].cpu().numpy(), H, Hbar, zref)
    va_all_1 = g_1["v_over_a0"].cpu().numpy()
    whyp_1 = np.clip(va_hyp_1 / np.maximum(va_all_1, 1e-30), 0.0, 1.0)
    va_hyp_t = torch.as_tensor(va_hyp_1, dtype=torch.float64, device=dev)
    whyp_t = torch.as_tensor(whyp_1, dtype=torch.float64, device=dev)
    p_kpa_t = torch.as_tensor(p_kpa, dtype=torch.float64, device=dev)[:, None]

    base_cu, inst_mod, inst_fn = compile_inst_cuda(dev)

    # ================= PART B & C: SOLVER-LEVEL INDEPENDENT SUBSTEP FLUX + COUPLED COUNTERFACTUALS =================
    print("[EXP 1B/1C] Running TRUE solver-level substep flux & coupled trajectory counterfactuals (Fsed=-15, -40)...", flush=True)
    # First run CTRL & WARM together (B2 = 522) recording full T_prof to feed true coupled counterfactuals!
    g_2 = so.make_geometry(np.tile(H, 2), np.tile(Hbar, 2), np.tile(A0_m2, 2), n=32, device=dev)
    vh2 = np.vstack([va_hyp_1, va_hyp_1]); wh2 = np.vstack([whyp_1, whyp_1])
    f_2 = dict(
        tas=np.hstack([air_c, air_w]), sfcwind=np.hstack([wind, wind]),
        rsds=np.hstack([sw, sw]), rlds=np.hstack([rlds_c, rlds_w]),
        hurs=np.hstack([rh, rh]), pr=np.hstack([pr_0, pr_0]), ps_elev_kPa=np.hstack([pk_mat, pk_mat]),
    )
    # Collect CTRL & WARM T_prof once (thermal physics is independent of Fsed!)
    s0_2 = so.make_initial_state(g_2, T0=4.0, S0=0.0, O2_0=11.0, T_sed0=4.5, ice0=0.0, snow0=0.0)
    oxy_p = dict(f_sed20=np.full(2 * B, 15.0 * 0.032), r_w20=0.02, p_max20=0.0,
                 k_hyp="hondzo_stefan", sed_active=True, reaer_scale=1.0, wind_scale=1.0)
    r_cw15 = launch_inst_rollout(base_cu, inst_fn, g_2, s0_2, f_2, np.tile(kd, 2), oxy_p, vh2, wh2, record_tprof=True)
    T_prof_c = r_cw15["T_prof"][:, :B, :]
    T_prof_w = r_cw15["T_prof"][:, B:, :]
    # Exact onset dates for CTRL and WARM
    rst_m_c, onset_c, n_ok_c, n_fb_c = find_onset_dates(r_cw15["T_surf"][:, :B], r_cw15["T_bot"][:, :B], r_cw15["ice_m"][:, :B], years, doy, is_nh)
    rst_m_w, onset_w, n_ok_w, n_fb_w = find_onset_dates(r_cw15["T_surf"][:, B:], r_cw15["T_bot"][:, B:], r_cw15["ice_m"][:, B:], years, doy, is_nh)
    print(f"  Thermal & onset dates DONE in {time.perf_counter()-t0:.1f}s | Onset fallbacks (2016-23): CTRL {n_fb_c}/{n_ok_c+n_fb_c} ({100*n_fb_c/(n_ok_c+n_fb_c):.1f}%), WARM {n_fb_w}/{n_ok_w+n_fb_w} ({100*n_fb_w/(n_ok_w+n_fb_w):.1f}%)", flush=True)

    # Now run 4 coupled trajectories in ONE mega-batch (B4 = 1,044) for Fsed=-15 and Fsed=-40:
    #   0: CTRL, 1: WARM, 2: CF_PHYS_ONLY (WARM physics + CTRL Arrhenius T), 3: CF_ARRH_ONLY (CTRL physics + WARM Arrhenius T)
    g_4 = so.make_geometry(np.tile(H, 4), np.tile(Hbar, 4), np.tile(A0_m2, 4), n=32, device=dev)
    vh4 = np.vstack([va_hyp_1] * 4); wh4 = np.vstack([whyp_1] * 4)
    f_4 = dict(
        tas=np.hstack([air_c, air_w, air_w, air_c]),
        sfcwind=np.hstack([wind] * 4),
        rsds=np.hstack([sw] * 4),
        rlds=np.hstack([rlds_c, rlds_w, rlds_w, rlds_c]),
        hurs=np.hstack([rh] * 4),
        pr=np.hstack([pr_0] * 4),
        ps_elev_kPa=np.hstack([pk_mat] * 4),
    )
    T_ovr_4 = np.concatenate([T_prof_c, T_prof_w, T_prof_c, T_prof_w], axis=1)  # [T_days, 4*B, 32]
    use_ovr_4 = np.concatenate([np.zeros(B, np.int32), np.zeros(B, np.int32), np.ones(B, np.int32), np.ones(B, np.int32)])

    flux_rows = []
    max_indep_closure = 0.0
    for fs_mm in (-15.0, -40.0):
        s0_4 = so.make_initial_state(g_4, T0=4.0, S0=0.0, O2_0=11.0, T_sed0=4.5, ice0=0.0, snow0=0.0)
        oxy_4 = dict(f_sed20=np.full(4 * B, abs(fs_mm) * 0.032), r_w20=0.02, p_max20=0.0,
                     k_hyp="hondzo_stefan", sed_active=True, reaer_scale=1.0, wind_scale=1.0)
        rr = launch_inst_rollout(base_cu, inst_fn, g_4, s0_4, f_4, np.tile(kd, 4), oxy_4, vh4, wh4,
                                 T_arrh_ovr=T_ovr_4, use_arrh_vec=use_ovr_4, record_tprof=False)
        # Extract 4 blocks [T_days, B]
        def sl(k, idx): return rr[k][:, idx * B:(idx + 1) * B]
        ih = [sl("I_hyp", i) for i in range(4)]
        fd = [sl("F_diff", i) for i in range(4)]
        fc = [sl("F_conv", i) for i in range(4)]
        fw = [sl("F_wind", i) for i in range(4)]
        fa = [sl("F_atm", i) for i in range(4)]
        ss = [sl("S_sod", i) for i in range(4)]
        sr = [sl("S_resp", i) for i in range(4)]

        # Verify INDEPENDENT 10-year substep mass conservation closure on every lake!
        for b in range(B):
            for m_i in range(2):
                net_f = math.fsum(fd[m_i][:, b]) + math.fsum(fc[m_i][:, b]) + math.fsum(fw[m_i][:, b]) + math.fsum(fa[m_i][:, b]) - math.fsum(ss[m_i][:, b]) - math.fsum(sr[m_i][:, b])
                err = abs((ih[m_i][-1, b] - rr["I_hyp_init"][m_i * B + b]) - net_f)
                if err > max_indep_closure:
                    max_indep_closure = err

        # Compute event-window (spring onset -> late-summer min) AND fixed-date (May 15 -> Aug 15 NH / Nov 15 -> Feb 15 SH) budgets
        for b in range(B):
            ev_rec = []
            fx_rec = []
            for yr in range(2016, 2024):
                ls_m = (years == yr) & (((doy >= 196) & (doy <= 258)) if is_nh[b] else ((doy >= 15) & (doy <= 74)))
                ls_idx = np.flatnonzero(ls_m)
                i_min = [int(ls_idx[np.argmin(ih[m_i][ls_idx, b])]) for m_i in range(4)]
                # Spring onset index (CTRL onset for CTRL & CF_ARRH_ONLY; WARM onset for WARM & CF_PHYS_ONLY)
                t0_c = onset_c[(yr, b)]
                t0_w = onset_w[(yr, b)]
                # Make sure t0 < t_min (if SH crosses year boundary, handle via previous yr onset!)
                if not is_nh[b] and t0_c >= i_min[0]:
                    t0_c = onset_c.get((yr - 1, b), max(i_min[0] - 90, 0))
                if not is_nh[b] and t0_w >= i_min[1]:
                    t0_w = onset_w.get((yr - 1, b), max(i_min[1] - 90, 0))

                # Exact substep-integrated window budget (signed Fundamental Theorem of Calculus if ultra-cold onset > i_min!)
                def win_sum(arr_1d, a, b_end):
                    if b_end > a:
                        return float(math.fsum(arr_1d[a + 1:b_end + 1]))
                    if b_end < a:
                        return -float(math.fsum(arr_1d[b_end + 1:a + 1]))
                    return 0.0

                I_sp_c, I_sp_w = float(ih[0][t0_c, b]), float(ih[1][t0_w, b])
                I_mn_c, I_mn_w = float(ih[0][i_min[0], b]), float(ih[1][i_min[1], b])
                I_mn_phys, I_mn_arrh = float(ih[2][i_min[2], b]), float(ih[3][i_min[3], b])

                d_fd = win_sum(fd[1][:, b], t0_w, i_min[1]) - win_sum(fd[0][:, b], t0_c, i_min[0])
                d_fc = win_sum(fc[1][:, b], t0_w, i_min[1]) - win_sum(fc[0][:, b], t0_c, i_min[0])
                d_fw = win_sum(fw[1][:, b], t0_w, i_min[1]) - win_sum(fw[0][:, b], t0_c, i_min[0])
                d_fa = win_sum(fa[1][:, b], t0_w, i_min[1]) - win_sum(fa[0][:, b], t0_c, i_min[0])
                d_ss = win_sum(ss[1][:, b], t0_w, i_min[1]) - win_sum(ss[0][:, b], t0_c, i_min[0])
                d_sr = win_sum(sr[1][:, b], t0_w, i_min[1]) - win_sum(sr[0][:, b], t0_c, i_min[0])

                # Independent window closure check on WARM and CTRL separately!
                c_err = abs((I_mn_c - I_sp_c) - (win_sum(fd[0][:, b], t0_c, i_min[0]) + win_sum(fc[0][:, b], t0_c, i_min[0]) + win_sum(fw[0][:, b], t0_c, i_min[0]) + win_sum(fa[0][:, b], t0_c, i_min[0]) - win_sum(ss[0][:, b], t0_c, i_min[0]) - win_sum(sr[0][:, b], t0_c, i_min[0])))
                w_err = abs((I_mn_w - I_sp_w) - (win_sum(fd[1][:, b], t0_w, i_min[1]) + win_sum(fc[1][:, b], t0_w, i_min[1]) + win_sum(fw[1][:, b], t0_w, i_min[1]) + win_sum(fa[1][:, b], t0_w, i_min[1]) - win_sum(ss[1][:, b], t0_w, i_min[1]) - win_sum(sr[1][:, b], t0_w, i_min[1])))

                # True coupled trajectory counterfactual deltas on net late-summer minimum O2!
                d_net = I_mn_w - I_mn_c
                cf_phys = I_mn_phys - I_mn_c           # Pure physics (Stage-1 + Duration + Mixing, CTRL Arrhenius T)
                cf_arrh = I_mn_arrh - I_mn_c           # Pure coupled Arrhenius warming (CTRL physics, WARM Arrhenius T)
                cf_inter = d_net - cf_phys - cf_arrh   # Exact coupled physics x Arrhenius nonlinear interaction!

                ev_rec.append((I_sp_w - I_sp_c, d_net, d_fd, d_fc, d_fw, d_fa, d_ss, d_sr,
                               cf_phys, cf_arrh, cf_inter, max(c_err, w_err), float((i_min[1] - t0_w) - (i_min[0] - t0_c))))

                # Fixed-date window (May 15 -> Aug 15 NH; Nov 15 prev yr -> Feb 15 SH)
                if is_nh[b]:
                    f0 = int(np.flatnonzero((years == yr) & (doy == 135))[0])
                    f1 = int(np.flatnonzero((years == yr) & (doy == 227))[0])
                else:
                    f0 = int(np.flatnonzero((years == yr - 1) & (doy == 319))[0])
                    f1 = int(np.flatnonzero((years == yr) & (doy == 46))[0])
                fx_rec.append((
                    float(ih[1][f1, b] - ih[0][f1, b]),
                    win_sum(fd[1][:, b], f0, f1) - win_sum(fd[0][:, b], f0, f1),
                    win_sum(fc[1][:, b], f0, f1) + win_sum(fw[1][:, b], f0, f1) - win_sum(fc[0][:, b], f0, f1) - win_sum(fw[0][:, b], f0, f1),
                    win_sum(ss[1][:, b], f0, f1) + win_sum(sr[1][:, b], f0, f1) - win_sum(ss[0][:, b], f0, f1) - win_sum(sr[0][:, b], f0, f1),
                    float(ih[2][f1, b] - ih[0][f1, b]),
                    float(ih[3][f1, b] - ih[0][f1, b]),
                ))

            em = np.mean(ev_rec, axis=0)
            fm = np.mean(fx_rec, axis=0)
            flux_rows.append(dict(
                lake_id=coh.at[b, "lake_id"], regime=coh.at[b, "regime"],
                macro_region=coh.at[b, "macro_region"], wj=int(wj[b]), fsed_mmol=fs_mm,
                d_sp_inv=round(float(em[0]), 5), d_ls_min=round(float(em[1]), 5),
                ev_d_fdiff=round(float(em[2]), 5), ev_d_fconv=round(float(em[3]), 5),
                ev_d_fwind=round(float(em[4]), 5), ev_d_fatm=round(float(em[5]), 5),
                ev_d_fcross=round(float(em[2] + em[3] + em[4] + em[5]), 5),
                ev_d_sod=round(float(em[6]), 5), ev_d_resp=round(float(em[7]), 5),
                ev_d_sink_tot=round(float(em[6] + em[7]), 5),
                cf_coupled_phys=round(float(em[8]), 5),
                cf_coupled_arrh=round(float(em[9]), 5),
                cf_coupled_inter=round(float(em[10]), 5),
                ev_closure_err_indep=float(np.max([x[11] for x in ev_rec])),
                ev_d_dur_days=round(float(em[12]), 2),
                fx_d_o2=round(float(fm[0]), 5), fx_d_fdiff=round(float(fm[1]), 5),
                fx_d_fmix=round(float(fm[2]), 5), fx_d_sink=round(float(fm[3]), 5),
                fx_cf_phys=round(float(fm[4]), 5), fx_cf_arrh=round(float(fm[5]), 5),
            ))
        print(f"  Flux & coupled counterfactual Fsed={int(fs_mm)} DONE in {time.perf_counter()-t0:.1f}s | max indep closure = {max_indep_closure:.2e} g m^-2", flush=True)

    df_flux = pd.DataFrame(flux_rows)
    df_flux.to_csv(DATA / "ng95_flux_budget_261lakes.csv", index=False)

    # ================= PART A: TRUE HYPOLIMNETIC-ONLY (z >= z_ref) SPRING 100% SATURATION RESET =================
    print("[EXP 1A] Running paired Continuous vs. HYPOLIMNETIC-ONLY (z >= z_ref) 100% Spring Reset (3 Fsed, B=1566)...", flush=True)
    # Build K=6 scenarios: [CTRL_-15, WARM_-15, CTRL_-40, WARM_-40, CTRL_-80, WARM_-80]
    g_6 = so.make_geometry(np.tile(H, 6), np.tile(Hbar, 6), np.tile(A0_m2, 6), n=32, device=dev)
    f_6 = dict(
        tas=np.hstack([air_c, air_w] * 3), sfcwind=np.hstack([wind] * 6),
        rsds=np.hstack([sw] * 6), rlds=np.hstack([rlds_c, rlds_w] * 3),
        hurs=np.hstack([rh] * 6), pr=np.hstack([pr_0] * 6), ps_elev_kPa=np.hstack([pk_mat] * 6),
    )
    fs_6 = np.concatenate([np.full(2 * B, 15.0 * 0.032), np.full(2 * B, 40.0 * 0.032), np.full(2 * B, 80.0 * 0.032)])
    oxy_6 = dict(f_sed20=fs_6, r_w20=0.02, p_max20=0.0, k_hyp="hondzo_stefan", sed_active=True, reaer_scale=1.0, wind_scale=1.0)
    kd_6 = np.tile(kd, 6)
    s0_6 = so.make_initial_state(g_6, T0=4.0, S0=0.0, O2_0=11.0, T_sed0=4.5, ice0=0.0, snow0=0.0)

    # 1. Continuous reference run
    res_cont = so.rollout_daily(g_6, s0_6, f_6, kd_6, oxy_params=oxy_6, eta_spec="geogate_frozen", substeps=48, record_profiles=True)

    # 2. Forced HYPOLIMNETIC-ONLY (z >= z_ref) 100% saturation reset run (identical thermal states!)
    rst_mask_6 = np.hstack([rst_m_c, rst_m_w] * 3)
    whyp_6 = torch.as_tensor(np.vstack([whyp_1] * 6), dtype=torch.float64, device=dev)
    vhyp_6 = torch.as_tensor(np.vstack([va_hyp_1] * 6), dtype=torch.float64, device=dev)
    pk_6_t = torch.as_tensor(np.tile(p_kpa, 6), dtype=torch.float64, device=dev)[:, None]

    # Step day-by-day only when resets happen -> chunk between reset days? Even simpler: fast GPU chunking!
    # Wait: different lakes reset on different days, so use 1-day CUDA chunks in the spring window, 150-day chunks outside!
    dev_t = g_6["H"].device
    prep_6 = so.prepare_column(g_6, kd_6, oxy_params=oxy_6, substeps=48)
    eta_m, eta_c0, eta_c1 = so._parse_eta_spec("geogate_frozen")
    fdev_6 = {k: torch.as_tensor(v, dtype=torch.float64, device=dev_t).contiguous() for k, v in f_6.items()}
    qa_6, rhoa_6 = so._atmosphere(fdev_6)
    qa_6, rhoa_6 = qa_6.contiguous(), rhoa_6.contiguous()
    s_r = so.make_initial_state(g_6, T0=4.0, S0=0.0, O2_0=11.0, T_sed0=4.5, ice0=0.0, snow0=0.0)
    B6, N = g_6["V"].shape
    outs_r = tuple(torch.empty((n_days, B6), dtype=torch.float64, device=dev_t) for _ in range(13))
    out_Tp_r = torch.empty((n_days, B6, N), dtype=torch.float64, device=dev_t)
    out_Op_r = torch.empty((n_days, B6, N), dtype=torch.float64, device=dev_t)
    art_o2_added = np.zeros((n_days, B6), dtype=np.float64)

    # Group contiguous days WITHOUT any reset into multi-day CUDA chunks (massive speedup!)
    any_rst = rst_mask_6.any(axis=1)
    day = 0
    while day < n_days:
        if any_rst[day]:
            # Apply STRICTLY HYPOLIMNETIC-ONLY (z >= z_ref) 100% saturation reset BEFORE stepping day!
            m_b = torch.as_tensor(rst_mask_6[day], dtype=torch.bool, device=dev_t)
            csat_col = benson_krause_csat_t(s_r["T"], pk_6_t)
            o_old = s_r["O2"]
            # Only layers below z_ref (weighted by whyp_6) are reset to 100% saturation!
            o_rst = (1.0 - whyp_6) * o_old + whyp_6 * csat_col
            added_b = torch.sum(vhyp_6 * (o_rst - o_old), dim=1)
            art_o2_added[day] = torch.where(m_b, added_b, torch.zeros_like(added_b)).cpu().numpy()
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
    T_prof_r = out_Tp_r.cpu().numpy()
    O_prof_r = out_Op_r.cpu().numpy()
    max_dT = float(np.max(np.abs(res_cont["T_prof"] - T_prof_r)))
    print(f"  Hypolimnetic-only reset DONE in {time.perf_counter()-t0:.1f}s | Thermal parity max|dT| = {max_dT:.2e} C!", flush=True)
    assert max_dT < 1e-12, f"Thermal parity violated: {max_dT}"

    # Aggregate 2016-2023 metrics cleanly
    va_6 = np.vstack([va_hyp_1] * 6)
    ih_cont = np.einsum("tbn,bn->tb", res_cont["O_prof"], va_6)
    ih_rst = np.einsum("tbn,bn->tb", O_prof_r, va_6)
    ob_cont = res_cont["O_bot"]
    ob_rst = outs_r[3].cpu().numpy()

    rst_rows = []
    for fi, fs_mm in enumerate((-15.0, -40.0, -80.0)):
        c_off = (2 * fi) * B
        w_off = (2 * fi + 1) * B
        for b in range(B):
            cc_m, wc_m, cr_m, wr_m = [], [], [], []
            cc_a, wc_a, cr_a, wr_a = [], [], [], []
            art_c_y, art_w_y = [], []
            for yr in range(2016, 2024):
                ym = years == yr
                ls_m = ym & (((doy >= 196) & (doy <= 258)) if is_nh[b] else ((doy >= 15) & (doy <= 74)))
                cc_m.append(float(np.min(ih_cont[ls_m, c_off + b])))
                wc_m.append(float(np.min(ih_cont[ls_m, w_off + b])))
                cr_m.append(float(np.min(ih_rst[ls_m, c_off + b])))
                wr_m.append(float(np.min(ih_rst[ls_m, w_off + b])))
                cc_a.append(int(np.sum(ob_cont[ym, c_off + b] < 1.0)))
                wc_a.append(int(np.sum(ob_cont[ym, w_off + b] < 1.0)))
                cr_a.append(int(np.sum(ob_rst[ym, c_off + b] < 1.0)))
                wr_a.append(int(np.sum(ob_rst[ym, w_off + b] < 1.0)))
                art_c_y.append(float(np.sum(art_o2_added[ym, c_off + b])))
                art_w_y.append(float(np.sum(art_o2_added[ym, w_off + b])))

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
                delta_bias_o2_min=round(d_o2_r - d_o2_c, 4),
                ctrl_anox_cc=round(float(np.mean(cc_a)), 2), warm_anox_cc=round(float(np.mean(wc_a)), 2),
                ctrl_anox_cr=round(float(np.mean(cr_a)), 2), warm_anox_cr=round(float(np.mean(wr_a)), 2),
                d_anox_cont=round(d_an_c, 2), d_anox_rst=round(d_an_r, 2),
                delta_bias_anox_days=round(d_an_r - d_an_c, 2),
                abs_bias_warm_anox=round(float(np.mean(wr_a) - np.mean(wc_a)), 2),
                art_o2_ctrl_gm2=round(float(np.mean(art_c_y)), 3),
                art_o2_warm_gm2=round(float(np.mean(art_w_y)), 3),
                spinup_early_bias_anox=round(float((np.mean(wr_a[:4]) - np.mean(cr_a[:4])) - (np.mean(wc_a[:4]) - np.mean(cc_a[:4]))), 2),
                spinup_late_bias_anox=round(float((np.mean(wr_a[4:]) - np.mean(cr_a[4:])) - (np.mean(wc_a[4:]) - np.mean(cc_a[4:]))), 2),
            ))

    df_rst = pd.DataFrame(rst_rows)
    df_rst.to_csv(DATA / "ng95_spring_reset_261lakes.csv", index=False)

    # Summarize BOTH reset & flux/counterfactual tables cleanly (including additive means AND medians + paired CIs!)
    summary = {
        "max_thermal_diff_C": max_dT,
        "reset_scope": "hypolimnetic_only_below_zref",
        "onset_fallback_audit_2016_2023": {
            "ctrl_n_onset": n_ok_c, "ctrl_n_fallback": n_fb_c, "ctrl_fallback_pct": round(100.0 * n_fb_c / (n_ok_c + n_fb_c), 1),
            "warm_n_onset": n_ok_w, "warm_n_fallback": n_fb_w, "warm_fallback_pct": round(100.0 * n_fb_w / (n_ok_w + n_fb_w), 1),
        },
        "max_indep_substep_closure_gm2": float(max_indep_closure),
        "reset_by_fsed_regime": {},
        "flux_by_fsed_regime": {},
    }
    for fs_mm in (-15.0, -40.0, -80.0):
        fk = str(int(fs_mm))
        summary["reset_by_fsed_regime"][fk] = {}
        sf = df_rst[df_rst["fsed_mmol"] == fs_mm]
        for reg in sorted(sf["regime"].unique()):
            sr = sf[sf["regime"] == reg]
            c_cls = np.where(sr["d_o2_min_cont"] > 0.1, 1, np.where(sr["d_o2_min_cont"] < -0.1, -1, 0))
            r_cls = np.where(sr["d_o2_min_rst"] > 0.1, 1, np.where(sr["d_o2_min_rst"] < -0.1, -1, 0))
            bo_ci = cell_boot_ci(sr["delta_bias_o2_min"], sr["wj"], np.nanmedian)
            ba_ci = cell_boot_ci(sr["delta_bias_anox_days"], sr["wj"], np.nanmedian)
            ba_mean_ci = cell_boot_ci(sr["delta_bias_anox_days"], sr["wj"], np.nanmean)
            cont_an_ci = cell_boot_ci(sr["d_anox_cont"], sr["wj"], np.nanmedian)
            rst_an_ci = cell_boot_ci(sr["d_anox_rst"], sr["wj"], np.nanmedian)
            ba_v = sr["delta_bias_anox_days"].to_numpy(float)
            summary["reset_by_fsed_regime"][fk][reg] = {
                "n": int(len(sr)),
                "art_o2_warm_med": round(float(sr["art_o2_warm_gm2"].median()), 3),
                "cont_d_o2_med": round(float(sr["d_o2_min_cont"].median()), 3),
                "rst_d_o2_med": round(float(sr["d_o2_min_rst"].median()), 3),
                "delta_bias_o2_min_med": round(float(sr["delta_bias_o2_min"].median()), 3),
                "delta_bias_o2_min_mean": round(float(sr["delta_bias_o2_min"].mean()), 3),
                "delta_bias_o2_min_ci": [round(bo_ci[0], 3), round(bo_ci[1], 3)],
                "cont_d_anox_med": round(float(sr["d_anox_cont"].median()), 2),
                "cont_d_anox_ci": [round(cont_an_ci[0], 2), round(cont_an_ci[1], 2)],
                "rst_d_anox_med": round(float(sr["d_anox_rst"].median()), 2),
                "rst_d_anox_ci": [round(rst_an_ci[0], 2), round(rst_an_ci[1], 2)],
                "cont_d_anox_mean": round(float(sr["d_anox_cont"].mean()), 2),
                "rst_d_anox_mean": round(float(sr["d_anox_rst"].mean()), 2),
                "delta_bias_anox_med": round(float(sr["delta_bias_anox_days"].median()), 2),
                "delta_bias_anox_ci": [round(ba_ci[0], 2), round(ba_ci[1], 2)],
                "delta_bias_anox_mean": round(float(sr["delta_bias_anox_days"].mean()), 2),
                "delta_bias_anox_mean_ci": [round(ba_mean_ci[0], 2), round(ba_mean_ci[1], 2)],
                "n_anox_bias_neg_zero_pos": [int(np.sum(ba_v < -1e-6)), int(np.sum(np.abs(ba_v) <= 1e-6)), int(np.sum(ba_v > 1e-6))],
                "sign_misclass_01_pct": round(float(np.mean(c_cls != r_cls) * 100.0), 1),
            }

    for fs_mm in (-15.0, -40.0):
        fk = str(int(fs_mm))
        summary["flux_by_fsed_regime"][fk] = {}
        sf = df_flux[df_flux["fsed_mmol"] == fs_mm]
        for reg in sorted(sf["regime"].unique()):
            sr = sf[sf["regime"] == reg]
            # Store BOTH exact additive means (components sum to net d_ls_min!) AND medians!
            cols = ["d_sp_inv", "d_ls_min", "ev_d_fdiff", "ev_d_fconv", "ev_d_fwind", "ev_d_fatm",
                    "ev_d_fcross", "ev_d_sod", "ev_d_resp", "ev_d_sink_tot",
                    "cf_coupled_phys", "cf_coupled_arrh", "cf_coupled_inter", "ev_d_dur_days",
                    "fx_d_o2", "fx_d_fdiff", "fx_d_fmix", "fx_d_sink", "fx_cf_phys", "fx_cf_arrh"]
            summary["flux_by_fsed_regime"][fk][reg] = {
                "mean": {col: round(float(sr[col].mean()), 4) for col in cols},
                "median": {col: round(float(sr[col].median()), 4) for col in cols},
                "max_indep_closure_gm2": float(sr["ev_closure_err_indep"].max()),
            }

    (OUT / "exp1_spring_reset_and_flux_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (DATA / "ng95_exp1_spring_reset_and_flux_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== v4 HYPOLIMNETIC-ONLY RESET & INDEPENDENT SUBSTEP FLUX SUMMARY ===")
    print(f"  Max independent substep closure error (10 yr): {max_indep_closure:.3e} g m^-2")
    print(f"  Thermal parity max|dT|: {max_dT:.2e} C | Onset fallbacks: CTRL {summary['onset_fallback_audit_2016_2023']['ctrl_fallback_pct']}%, WARM {summary['onset_fallback_audit_2016_2023']['warm_fallback_pct']}%")
    for fs in ("-15", "-40"):
        print(f"\n  [Hypolimnetic Reset Fsed={fs}]")
        for reg, d in summary["reset_by_fsed_regime"][fs].items():
            print(f"    {reg:32s}: dO2 {d['cont_d_o2_med']:+.2f}->{d['rst_d_o2_med']:+.2f} (pair med {d['delta_bias_o2_min_med']:+.2f}) | dAnox med {d['cont_d_anox_med']:+.1f}->{d['rst_d_anox_med']:+.1f} (pair med {d['delta_bias_anox_med']:+.2f} {d['delta_bias_anox_ci']}, pair mean {d['delta_bias_anox_mean']:+.1f}) | mis0.1={d['sign_misclass_01_pct']:.1f}%")
    print("\n  [Independent Substep Flux Budget + Coupled Counterfactuals (ADDITIVE MEANS, Fsed=-15)]")
    for reg, d in summary["flux_by_fsed_regime"]["-15"].items():
        m = d["mean"]
        chk = m["d_sp_inv"] + m["ev_d_fdiff"] + m["ev_d_fconv"] + m["ev_d_fwind"] + m["ev_d_fatm"] - m["ev_d_sod"] - m["ev_d_resp"]
        chk_cf = m["cf_coupled_phys"] + m["cf_coupled_arrh"] + m["cf_coupled_inter"]
        print(f"    {reg:32s}: Sp={m['d_sp_inv']:+.2f} Fdiff={m['ev_d_fdiff']:+.2f} Fconv={m['ev_d_fconv']:+.2f} Fwind={m['ev_d_fwind']:+.2f} -SOD={-m['ev_d_sod']:+.2f} -Resp={-m['ev_d_resp']:+.2f} => Sum={chk:+.2f} (Net={m['d_ls_min']:+.2f}) | CF: Phys={m['cf_coupled_phys']:+.2f} Arrh={m['cf_coupled_arrh']:+.2f} Int={m['cf_coupled_inter']:+.2f} (Sum={chk_cf:+.2f})")
    print(f"[ALL EXP 1 v4 DONE in {time.perf_counter()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
