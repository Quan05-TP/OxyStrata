"""GeoGate-Oxy (formerly SymMix-Oxy): Coupled 32-Layer Conservative Finite-Volume Thermal + Ice/Snow +
Finite-Heat-Capacity Benthic Sediment + Prognostic Dissolved Oxygen Solver (FP64, CPU & Fused CUDA).

Core Geophysical + Differentiable-Gate Design:
  1. Strict 30-minute Strang-split substeps (default substeps=48 -> dt_sub=1800 s, dt_th=900 s).
  2. Differentiable sigmoid aspect-ratio entrainment gate (`GeoGate-eta`):
     eta(h / L_eff) = sigmoid((-c0 - h / L_eff) * c1) coupled to exact potential-energy entrainment.
  3. Textbook Hondzo & Stefan (1993) area-scaled interior hypolimnetic eddy diffusivity:
     K_hyp(A0) = clip(1.0e-6 * (A0_km2 ** 0.56), 5e-7, 3e-5) m^2 s^-1 (zero per-lake calibration).
  4. Exact hypsography-weighted layer benthic contact area A_b[i] (sum(A_b) == A0) and
     exact bank/bed shortwave partitioning (sum(w_i + b_i) == 1 to machine precision).
  5. Implicit 2x2 finite-heat-capacity benthic sediment layer T_sed[B, N] coupled to every
     water cell via A_b[i], closing Water + Ice + Snow + Sediment enthalpy to ~1e-11 MJ m^-2.
  6. Conservative 32-layer prognostic dissolved oxygen O2[B, N] (g O2 m^-3 == mg L^-1) sharing
     the IDENTICAL vertical transport operator (FV diffusion, non-tunneling surface convection,
     buoyancy stack pooling, wind mechanical entrainment) with heat and salt, plus analytical
     ice-suppressed surface reaeration, exact non-negative Michaelis-Menten layer benthic SOD
     (scaled by A_b[i]/V[i]) + water respiration + optional photic production (~1e-11 g O2 m^-2 closure).
  7. Single-launch fused FP64 NVRTC CUDA kernel `step_day_fused_tso` running all `substeps`
     in registers/local memory (100x fewer kernel launches; bit-consistent with CPU reference).
"""
from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import numpy as np
import torch

G, CP, RHO0, LF = 9.81, 4186.0, 1000.0, 333550.0

FROZEN_SYMMIX_C0 = 0.0134300177
FROZEN_SYMMIX_C1 = 508.8778699687
FROZEN_SYMMIX_ETA_EXPR = f"sigmoid((-{FROZEN_SYMMIX_C0} - h_over_Leff) * {FROZEN_SYMMIX_C1})"
FROZEN_CONST_ETA0_VAL = 1.0 / (1.0 + math.exp(8.8891127777))

PARAMETERS = dict(
    gravity=G,
    cp_water=CP,
    rho_water=RHO0,
    latent_fusion=LF,
    drag=0.0013,
    sensible_exchange=0.0013,
    latent_exchange=0.0013,
    emissivity=0.97,
    sigma=5.670374419e-8,
    cp_air=1005.0,
    latent_vapor=2.5e6,
    visible_fraction=0.55,
    nir_extinction=3.0,
    diffusivity=1.43e-7,
    salt_diffusivity=1.4e-9,
    o2_diffusivity=2.0e-9,
    rho_ice=917.0,
    rho_snow=250.0,
    k_ice=2.2,
    k_snow=0.31,
    ice_extinction=1.5,
    snow_extinction=20.0,
    water_albedo=0.07,
    ice_albedo=0.45,
    snow_albedo=0.80,
    full_cover_thickness=0.01,
    surface_grid_scale=4.0,
    density_threshold=0.05,
    sed_thickness_m=0.50,
    sed_vol_heat_cap=2.6e6,
    sed_conductivity=1.20,
    k_o2_half_sat=0.96,
    theta_sod=1.08,
    theta_resp=1.07,
    theta_prod=1.06,
    k_par_half=30.0,
)

DEFAULT_OXY_PARAMS = dict(
    f_sed20=1.20,
    r_w20=0.04,
    p_max20=0.0,
    k_hyp="hondzo_stefan",
    sed_active=True,
    reaer_scale=1.0,
    wind_scale=1.0,
)

# Hondzo & Stefan (1993, J. Hydraul. Eng.) basin-area internal-wave hypolimnetic diffusivity scaling
HS93_K0_M2S = 1.0e-6
HS93_AREA_EXP = 0.56
HS93_KHYP_MIN = 5.0e-7
HS93_KHYP_MAX = 3.0e-5


def hondzo_stefan_khyp(A0_m2):
    """Area-scaled hypolimnetic eddy diffusivity K_hyp(A0) = clip(1e-6 * A0_km2^0.56, 5e-7, 3e-5) m^2 s^-1."""
    if torch.is_tensor(A0_m2):
        a_km2 = (A0_m2 / 1.0e6).clamp(0.1, 200.0)
        return (HS93_K0_M2S * a_km2.pow(HS93_AREA_EXP)).clamp(HS93_KHYP_MIN, HS93_KHYP_MAX)
    a_km2 = np.clip(np.asarray(A0_m2, dtype=np.float64) / 1.0e6, 0.1, 200.0)
    return np.clip(HS93_K0_M2S * (a_km2 ** HS93_AREA_EXP), HS93_KHYP_MIN, HS93_KHYP_MAX)


def eos_anomaly(T, S=0.0):
    if torch.is_tensor(T) or torch.is_tensor(S):
        device = T.device if torch.is_tensor(T) else S.device
        t = torch.as_tensor(T, dtype=torch.float64, device=device)
        s = torch.as_tensor(S, dtype=torch.float64, device=device)
    else:
        t, s = np.asarray(T, dtype=np.float64), np.asarray(S, dtype=np.float64)
    fresh = (
        (((6.536332e-9 * t - 1.120083e-6) * t + 1.001685e-4) * t - 9.095290e-3) * t + 6.793952e-2
    ) * t - 0.157406
    a = (((5.3875e-9 * t - 8.2467e-7) * t + 7.6438e-5) * t - 4.0899e-3) * t + 0.824493
    b = (-1.6546e-6 * t + 1.0227e-4) * t - 5.72466e-3
    return fresh + s * (a + b * s**0.5 + 4.8314e-4 * s)


def freezing_temp(S):
    return S * (-0.0575 + 1.710523e-3 * S**0.5 - 2.154996e-4 * S)


def o2_saturation_mgl(T, S, p_kpa):
    t = T.clamp(0.0, 45.0)
    tk = t + 273.15
    ln_c = (
        -139.34411
        + 1.575701e5 / tk
        - 6.642308e7 / (tk * tk)
        + 1.243800e10 / (tk * tk * tk)
        - 8.621949e11 / (tk * tk * tk * tk)
    )
    sal_fac = -S * (0.017674 - 10.754 / tk + 2140.7 / (tk * tk))
    return torch.exp(ln_c + sal_fac) * (p_kpa / 101.325)


def o2_piston_velocity_ms(wind, T_surf, reaer_scale=1.0):
    t = T_surf.clamp(0.0, 40.0)
    sc = (1800.6 - 120.1 * t + 3.7818 * t * t - 0.047608 * t * t * t).clamp_min(100.0)
    k600_cm_hr = 2.07 + 0.215 * wind.clamp_min(0.0).pow(1.7)
    return (k600_cm_hr / 360000.0) * torch.sqrt(600.0 / sc) * reaer_scale


def _vector(value, g):
    return torch.as_tensor(value, device=g["H"].device, dtype=torch.float64).expand_as(g["H"])


def _moments(edges, H, Hbar, A0):
    left = edges[:, :-1]
    tail = H[:, None] - left
    q = (H / Hbar)[:, None]
    with np.errstate(divide="ignore"):
        log_ratio = np.log(np.maximum(0.0, H[:, None] - edges[:, 1:]) / tail)
    fraction = -np.expm1(q * log_ratio)
    V = (A0 * Hbar)[:, None] * (tail / H[:, None]) ** q * fraction
    z = left + tail * (1.0 - q / (q + 1.0) * (-np.expm1((q + 1.0) * log_ratio)) / fraction)
    rect = H == Hbar
    V[rect] = A0[rect, None] * np.diff(edges[rect], axis=1)
    z[rect] = (edges[rect, :-1] + edges[rect, 1:]) / 2.0
    return V, z


def make_geometry(H, Hbar, A0, n=32, device="cpu", *, Leff=None):
    def host(x):
        return x.detach().cpu().numpy() if torch.is_tensor(x) else x

    H, Hbar, A0 = [
        np.asarray(x, dtype=np.float64).reshape(-1)
        for x in np.broadcast_arrays(*(np.atleast_1d(host(x)) for x in (H, Hbar, A0)))
    ]
    if not isinstance(n, int) or n < 2 or not np.isfinite([H, Hbar, A0]).all() or not np.all((Hbar > 0) & (H >= Hbar) & (A0 > 0)):
        raise ValueError("Geometry requires N>=2, finite positive area and 0<Hbar<=H")
    scale = PARAMETERS["surface_grid_scale"]
    edges = scale * np.expm1(np.log1p(H[:, None] / scale) * np.linspace(0.0, 1.0, n + 1))
    edges[:, -1] = H
    V, z = _moments(edges, H, Hbar, A0)
    power = (H / Hbar - 1.0)[:, None]
    areas = A0[:, None] * np.maximum(0.0, 1.0 - edges / H[:, None]) ** power
    A_b = np.empty_like(V)
    A_b[:, :-1] = np.maximum(areas[:, :-2] - areas[:, 1:-1], 0.0)
    A_b[:, -1] = np.maximum(areas[:, -2], 0.0)
    err_vol = np.abs(V.sum(1) / (A0 * Hbar) - 1.0)
    err_ab = np.abs(A_b.sum(1) / A0 - 1.0)
    if not np.all(err_vol < 1e-10) or not np.all(err_ab < 1e-12):
        raise ValueError("Cell volume or benthic area validation failed")
    leff_arr = np.sqrt(A0) if Leff is None else np.broadcast_to(np.asarray(host(Leff), dtype=np.float64), H.shape).copy()
    result = {
        k: torch.tensor(v, dtype=torch.float64, device=device).contiguous()
        for k, v in dict(
            H=H, Hbar=Hbar, A0=A0, Leff=leff_arr,
            edges=edges, V=V, z=z, M=V * z, A=areas, A_b=A_b,
            ab_over_v=A_b / V, ab_over_a0=A_b / A0[:, None], v_over_a0=V / A0[:, None],
            volume_relative_error=err_vol,
        ).items()
    }
    return result


def shortwave_water_and_bed_fractions(g, k):
    k = _vector(k, g)
    a, b = g["edges"][:, :-1], g["edges"][:, 1:]
    q = (g["H"] / g["Hbar"] - 1.0)[:, None]
    width = torch.minimum(b - a, 42.0 / k[:, None].clamp_min(1e-300))
    nodes, weights = np.polynomial.legendre.leggauss(32)
    acc = torch.zeros_like(a)
    for node, weight in zip(nodes, weights):
        z = a + ((node + 1.0) / 2.0) * width
        ratio = (1.0 - z / g["H"][:, None]).clamp_min(0.0) ** q
        acc += (0.5 * weight) * torch.exp(-k[:, None] * z) * ratio
    w_frac = acc * k[:, None] * width
    flux_edges = (g["A"] / g["A0"][:, None]) * torch.exp(-k[:, None] * g["edges"])
    total_abs = torch.empty_like(w_frac)
    total_abs[:, :-1] = flux_edges[:, :-2] - flux_edges[:, 1:-1]
    total_abs[:, -1] = flux_edges[:, -2]
    b_frac = (total_abs - w_frac).clamp_min(0.0)
    has_sed = g["A_b"] > 0.0
    w_frac = torch.where(has_sed, w_frac, total_abs)
    b_frac = torch.where(has_sed, b_frac, torch.zeros_like(b_frac))
    return w_frac, b_frac


def shortwave_water_and_bed_fractions_profile(g, k_prof):
    """Exact energy-conserving Beer-Lambert water & benthic absorption for piecewise-constant depth-varying k(z) [B, N]."""
    dev = g["H"].device
    B, N = g["V"].shape
    k = torch.as_tensor(k_prof, dtype=torch.float64, device=dev)
    if k.ndim == 1 and k.shape[0] == B:
        k = k[:, None].expand(B, N)
    elif k.ndim == 0:
        k = k.expand(B, N)
    k = k.reshape(B, N).clamp_min(1e-8)
    a, b = g["edges"][:, :-1], g["edges"][:, 1:]
    dz = (b - a).clamp_min(0.0)
    # Cumulative optical depth tau at layer edges [B, N+1]
    tau_edges = torch.zeros((B, N + 1), dtype=torch.float64, device=dev)
    tau_edges[:, 1:] = torch.cumsum(k * dz, dim=1)
    tau_top = tau_edges[:, :-1]
    q = (g["H"] / g["Hbar"] - 1.0)[:, None]
    width = torch.minimum(dz, 42.0 / k.clamp_min(1e-300))
    nodes, weights = np.polynomial.legendre.leggauss(32)
    acc = torch.zeros_like(a)
    for node, weight in zip(nodes, weights):
        dz_loc = ((node + 1.0) / 2.0) * width
        z = a + dz_loc
        tau_z = tau_top + k * dz_loc
        ratio = (1.0 - z / g["H"][:, None]).clamp_min(0.0) ** q
        acc += (0.5 * weight) * torch.exp(-tau_z) * ratio
    w_frac = acc * k * width
    flux_edges = (g["A"] / g["A0"][:, None]) * torch.exp(-tau_edges)
    total_abs = torch.empty_like(w_frac)
    total_abs[:, :-1] = flux_edges[:, :-2] - flux_edges[:, 1:-1]
    total_abs[:, -1] = flux_edges[:, -2]
    b_frac = (total_abs - w_frac).clamp_min(0.0)
    has_sed = g["A_b"] > 0.0
    w_frac = torch.where(has_sed, w_frac, total_abs)
    b_frac = torch.where(has_sed, b_frac, torch.zeros_like(b_frac))
    return w_frac, b_frac


def total_enthalpy_mjm2(g, state, sed_active=True):
    e_water = CP * RHO0 * (state["T"] * g["V"]).sum(1) / g["A0"]
    e_ice = -LF * (state["ice"] + state["snow"])
    if sed_active and "T_sed" in state:
        cap_sed = PARAMETERS["sed_vol_heat_cap"] * PARAMETERS["sed_thickness_m"] * g["ab_over_a0"]
        e_sed = (cap_sed * state["T_sed"]).sum(1)
    else:
        e_sed = 0.0
    return (e_water + e_ice + e_sed) / 1e6


def total_o2_mass_gm2(g, state):
    return (state["O2"] * g["V"]).sum(1) / g["A0"]


def ice_fraction(ice):
    return (ice / (PARAMETERS["rho_ice"] * PARAMETERS["full_cover_thickness"])).clamp(0.0, 1.0)


def _saturation(t, p):
    e = 0.61078 * torch.exp(17.2694 * t / (t + 237.3))
    denom = (p - 0.378 * e).clamp_min(1.0)
    q = 0.622 * e / denom
    dq = 0.622 * p * e * (17.2694 * 237.3) / ((t + 237.3) ** 2 * denom**2)
    return q, dq


def _atmosphere(w):
    ta, p = w["tas"], w["ps_elev_kPa"]
    if "q_a" in w:
        qa = w["q_a"]
    else:
        e = 0.61078 * torch.exp(17.2694 * ta / (ta + 237.3)) * w["hurs"] / 100.0
        qa = 0.622 * e / (p - 0.378 * e)
    rho = p * 1000.0 / (287.05 * (ta + 273.15) * (1.0 + (1.0 / 0.622 - 1.0) * qa))
    return qa, rho


def _surface_flux(ts, w, qa, rho):
    ta, wind = w["tas"], w["sfcwind"]
    qs, dqs = _saturation(ts, w["ps_elev_kPa"])
    sensible = rho * PARAMETERS["cp_air"] * PARAMETERS["sensible_exchange"] * wind
    latent = rho * PARAMETERS["latent_vapor"] * PARAMETERS["latent_exchange"] * wind
    rain_cap = CP * torch.where(ta > 0.0, w["pr"] / 86400.0, 0.0)
    tk = ts + 273.15
    linear = sensible + rain_cap
    eps = PARAMETERS["emissivity"]
    q = eps * (w["rlds"] - PARAMETERS["sigma"] * tk**4) + linear * (ta - ts) + latent * (qa - qs)
    dq = -eps * 4.0 * PARAMETERS["sigma"] * tk**3 - linear - latent * dqs
    return q, dq


def _diffusion_tridiag(g, dt, diffusivity_vec):
    v = g["V"]
    n = v.shape[1]
    diff = _vector(diffusivity_vec, g)[:, None]
    cond = dt * diff * g["A"][:, 1:-1] / g["z"].diff(dim=1)
    upper = (cond / v[:, :-1]).contiguous()
    lower = (cond / v[:, 1:]).contiguous()
    zero = torch.zeros_like(v[:, :1])
    diag = 1.0 + torch.cat((upper, zero), 1) + torch.cat((zero, lower), 1)
    invd = torch.empty_like(diag)
    cp = torch.empty_like(upper)
    invd[:, 0] = 1.0 / diag[:, 0]
    if n > 1:
        cp[:, 0] = -upper[:, 0] * invd[:, 0]
        for i in range(1, n):
            denom = diag[:, i] + lower[:, i - 1] * cp[:, i - 1]
            invd[:, i] = 1.0 / denom
            if i < n - 1:
                cp[:, i] = -upper[:, i] * invd[:, i]
    return lower.contiguous(), cp.contiguous(), invd.contiguous()


def _thomas_solve_torch(rhs, low, cp, invd):
    n = rhs.shape[1]
    out = torch.empty_like(rhs)
    out[:, 0] = rhs[:, 0] * invd[:, 0]
    for i in range(1, n):
        out[:, i] = (rhs[:, i] + low[:, i - 1] * out[:, i - 1]) * invd[:, i]
    for i in range(n - 2, -1, -1):
        out[:, i] = out[:, i] - cp[:, i] * out[:, i + 1]
    return out


def _tridiag_col0(low, cp, invd):
    n = invd.shape[1]
    y = torch.empty_like(invd)
    y[:, 0] = invd[:, 0]
    for i in range(1, n):
        y[:, i] = (low[:, i - 1] * y[:, i - 1]) * invd[:, i]
    for i in range(n - 2, -1, -1):
        y[:, i] = y[:, i] - cp[:, i] * y[:, i + 1]
    return y


# -----------------------------------------------------------------------------
# Single-Launch Fused FP64 CUDA Kernel (runs ALL 48 substeps in-register!)
# -----------------------------------------------------------------------------
_FUSED_CUDA = r"""
__device__ __forceinline__ double anomaly(double t, double s) {
    double fresh = (((((6.536332e-9*t - 1.120083e-6)*t + 1.001685e-4)*t
                      - 9.095290e-3)*t + 6.793952e-2)*t - 0.157406);
    double a = (((5.3875e-9*t-8.2467e-7)*t+7.6438e-5)*t-4.0899e-3)*t+0.824493;
    double b = (-1.6546e-6*t+1.0227e-4)*t-5.72466e-3;
    return fresh + s*(a + b*sqrt(s) + 4.8314e-4*s);
}
__device__ __forceinline__ double freezing_t(double s) {
    return s * (-0.0575 + 1.710523e-3 * sqrt(s) - 2.154996e-4 * s);
}
__device__ __forceinline__ double o2_sat(double t, double s, double p_kpa) {
    if (t < 0.0) t = 0.0; else if (t > 45.0) t = 45.0;
    double tk = t + 273.15, tk2 = tk * tk;
    double ln_c = -139.34411 + 1.575701e5/tk - 6.642308e7/tk2 + 1.243800e10/(tk2*tk) - 8.621949e11/(tk2*tk2);
    double sal = -s * (0.017674 - 10.754/tk + 2140.7/tk2);
    return exp(ln_c + sal) * (p_kpa / 101.325);
}
__device__ __forceinline__ void sfc_flux(
    double ts, double ta, double wind, double pr, double rlds, double p,
    double qa, double rhoa, double &q, double &dq
) {
    double e = 0.61078 * exp(17.2694 * ts / (ts + 237.3));
    double denom = p - 0.378 * e;
    if (denom < 1.0) denom = 1.0;
    double qs = 0.622 * e / denom;
    double d1 = ts + 237.3;
    double dqs = 0.622 * p * e * (17.2694 * 237.3) / (d1 * d1 * denom * denom);
    double sensible = rhoa * 1005.0 * 0.0013 * wind;
    double latent = rhoa * 2.5e6 * 0.0013 * wind;
    double rain_cap = (ta > 0.0) ? (4186.0 * pr / 86400.0) : 0.0;
    double tk = ts + 273.15;
    double lin = sensible + rain_cap;
    double tk3 = tk * tk * tk;
    q = 0.97 * (rlds - 5.670374419e-8 * tk3 * tk) + lin * (ta - ts) + latent * (qa - qs);
    dq = -0.97 * 4.0 * 5.670374419e-8 * tk3 - lin - latent * dqs;
}
__device__ __forceinline__ void thomas_solve(
    const double *rhs, const double *low, const double *cp, const double *invd, double *out, int n
) {
    out[0] = rhs[0] * invd[0];
    for (int i = 1; i < n; ++i) out[i] = (rhs[i] + low[i - 1] * out[i - 1]) * invd[i];
    for (int i = n - 2; i >= 0; --i) out[i] -= cp[i] * out[i + 1];
}
__device__ __forceinline__ void pool_inplace_tso(
    const double *V, double *T, double *S, double *O2,
    double *vol, double *temp, double *salt, double *oxy, double *rho, int *end_i, int n
) {
    int top = -1;
    for (int i = 0; i < n; ++i) {
        ++top;
        double vi = V[i];
        vol[top] = vi; temp[top] = vi * T[i]; salt[top] = vi * S[i]; oxy[top] = vi * O2[i];
        rho[top] = anomaly(T[i], S[i]); end_i[top] = i;
        while (top > 0 && rho[top - 1] > rho[top] + 1e-12) {
            int j = top - 1;
            double volume = vol[j] + vol[top];
            temp[j] += temp[top];
            salt[j] += salt[top];
            oxy[j]  += oxy[top];
            vol[j] = volume; end_i[j] = end_i[top];
            rho[j] = anomaly(temp[j] / volume, salt[j] / volume);
            --top;
        }
    }
    int j = 0;
    double tj = temp[0] / vol[0], sj = salt[0] / vol[0], oj = oxy[0] / vol[0];
    for (int i = 0; i < n; ++i) {
        T[i] = tj; S[i] = sj; O2[i] = oj;
        if (i == end_i[j]) {
            ++j;
            if (j <= top) { tj = temp[j] / vol[j]; sj = salt[j] / vol[j]; oj = oxy[j] / vol[j]; }
        }
    }
}
__device__ __forceinline__ void apply_surf_reg_tso(
    const double *Tin, const double *Sin, const double *Oin, const double *C, const double *VA0, const double *R,
    double tmd, int last_r, double qflux, double dt, int mix_o2,
    double *T, double *S, double *O2,
    double *Ccum, double *Ucum, double *Scum, double *Ocum, double *Hbuf, int n
) {
    for (int i = 0; i < n; ++i) { T[i] = Tin[i]; S[i] = Sin[i]; if (mix_o2) O2[i] = Oin[i]; }
    double E = qflux * dt, Erem = E;
    if (E < 0.0 && T[0] > tmd) {
        double Ecool = -E, cc = 0.0, uc = 0.0, sc = 0.0, oc = 0.0, run_min = 1e300;
        for (int i = 0; i <= last_r; ++i) {
            cc += C[i]; uc += C[i]*T[i]; sc += C[i]*S[i]; if (mix_o2) oc += VA0[i]*Oin[i];
            Ccum[i] = cc; Ucum[i] = uc; Scum[i] = sc; if (mix_o2) Ocum[i] = oc;
            double tn = (i < last_r) ? (T[i+1] > tmd ? T[i+1] : tmd) : tmd;
            double tc = tn < T[i] ? tn : T[i];
            if (tc < run_min) run_min = tc;
            double tau = run_min > tmd ? run_min : tmd;
            double h = uc - cc * tau;
            Hbuf[i] = h > 0.0 ? h : 0.0;
        }
        double E1 = Ecool < Hbuf[last_r] ? Ecool : Hbuf[last_r];
        double E2 = Ecool - E1; if (E2 < 0.0) E2 = 0.0;
        if (E1 > 0.0) {
            int kc = 0; while (kc < last_r && Hbuf[kc] < E1) ++kc;
            double tmix = (Ucum[kc] - E1) / Ccum[kc], smix = Scum[kc] / Ccum[kc];
            double va_sum = 0.0;
            if (mix_o2) { for (int i = 0; i <= kc; ++i) va_sum += VA0[i]; }
            double omix = mix_o2 ? (Ocum[kc] / va_sum) : 0.0;
            for (int i = 0; i <= kc; ++i) { T[i] = tmix; S[i] = smix; if (mix_o2) O2[i] = omix; }
        }
        Erem = -E2;
    } else if (E > 0.0 && T[0] < tmd) {
        double Ewarm = E, cc = 0.0, uc = 0.0, sc = 0.0, oc = 0.0, run_max = -1e300;
        for (int i = 0; i <= last_r; ++i) {
            cc += C[i]; uc += C[i]*T[i]; sc += C[i]*S[i]; if (mix_o2) oc += VA0[i]*Oin[i];
            Ccum[i] = cc; Ucum[i] = uc; Scum[i] = sc; if (mix_o2) Ocum[i] = oc;
            double tn = (i < last_r) ? (T[i+1] < tmd ? T[i+1] : tmd) : tmd;
            double tw = tn > T[i] ? tn : T[i];
            if (tw > run_max) run_max = tw;
            double tau = run_max < tmd ? run_max : tmd;
            double h = cc * tau - uc;
            Hbuf[i] = h > 0.0 ? h : 0.0;
        }
        double E1 = Ewarm < Hbuf[last_r] ? Ewarm : Hbuf[last_r];
        double E2 = Ewarm - E1; if (E2 < 0.0) E2 = 0.0;
        if (E1 > 0.0) {
            int kw = 0; while (kw < last_r && Hbuf[kw] < E1) ++kw;
            double tmix = (Ucum[kw] + E1) / Ccum[kw], smix = Scum[kw] / Ccum[kw];
            double va_sum = 0.0;
            if (mix_o2) { for (int i = 0; i <= kw; ++i) va_sum += VA0[i]; }
            double omix = mix_o2 ? (Ocum[kw] / va_sum) : 0.0;
            for (int i = 0; i <= kw; ++i) { T[i] = tmix; S[i] = smix; if (mix_o2) O2[i] = omix; }
        }
        Erem = E2;
    }
    double scale = Erem / dt;
    for (int i = 0; i < n; ++i) T[i] += R[i] * scale;
}

__device__ __forceinline__ void kahan_add(double &sum, double &comp, double val) {
    double y = val - comp;
    double t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

__device__ __forceinline__ void thermal_half_dev(
    double *T, double *S, double *O2, double *Tsed, double &ice, double &snow,
    const double *V, const double *C, const double *Cs, const double *Gs,
    const double *ABV, const double *VA0, const double *W, const double *BF, const double *R,
    const double *t_low, const double *t_cp, const double *t_invd,
    const double *s_low, const double *s_cp, const double *s_invd,
    const double *o_low, const double *o_cp, const double *o_invd,
    const double *ED,
    double ta, double wind, double rsds, double rlds, double pr, double p, double qa, double rhoa,
    double fsed20, double rw20, double pmax20, double reaer_s, double kdv,
    double dt, int sed_active, int n,
    double &net_heat_acc, double &net_c, double &qws_acc,
    double &jatm_acc, double &jatm_c, double &jsod_acc, double &jsod_c,
    double &jresp_acc, double &jresp_c, double &jprod_acc, double &jprod_c
) {
    double baseT[40], Scol[40], Ocol[40], Tt[40], St[40], Ot[40];
    double B0[40], B1[40], B2[40], B3[40], B4[40];
    int end_i[40];

    thomas_solve(S, s_low, s_cp, s_invd, Scol, n);
    thomas_solve(O2, o_low, o_cp, o_invd, Ocol, n);
    // Exact telescoping finite-volume face-flux projection for O2 (0-ULP diffusion mass conservation!)
    {
        double prev_f = 0.0;
        for (int i = 0; i < n; ++i) {
            double next_f = (i < n - 1) ? (o_low[i] * VA0[i + 1] * (Ocol[i + 1] - Ocol[i])) : 0.0;
            Ocol[i] = O2[i] + (next_f - prev_f) / VA0[i];
            prev_f = next_f;
        }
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

    double sw_water_sum = 0.0, sw_bed_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double sw_w_i = W[i] * sw_into, sw_b_i = BF[i] * sw_into;
        sw_water_sum += sw_w_i; sw_bed_sum += sw_b_i;
        double tw = T[i] + dt * sw_w_i / C[i];
        double tsi = Tsed[i];
        if (sed_active && Cs[i] > 0.0) {
            tsi += dt * sw_b_i / Cs[i];
            double gsi = Gs[i];
            double qws = gsi * (tw - tsi) / (1.0 + dt * gsi * (1.0 / C[i] + 1.0 / Cs[i]));
            tw -= dt * qws / C[i];
            tsi += dt * qws / Cs[i];
            qws_acc += dt * qws;
        }
        Tt[i] = tw; Tsed[i] = tsi;
    }
    thomas_solve(Tt, t_low, t_cp, t_invd, baseT, n);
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
        Ot[0] = o_new; kahan_add(jatm_acc, jatm_c, h0 * o_new - h0 * o_old);
    }

    double ko_hs = 0.96;
    const double LN108 = 0.07696104113612832;
    const double LN107 = 0.06765864847381486;
    const double LN106 = 0.058268908123975824;
    for (int i = 0; i < n; ++i) {
        double ti = Tt[i], oi = Ot[i] > 0.0 ? Ot[i] : 0.0;
        double dt20 = ti - 20.0;
        if (pmax20 > 0.0 && sw_into > 0.0) {
            double zmid = 0.5 * (ED[i] + ED[i + 1]);
            double par_i = 0.45 * sw_into * exp(-kdv * zmid);
            double dprod = dt * (pmax20 / 86400.0) * exp(LN106 * dt20) * (par_i / (30.0 + par_i));
            double oi_p = oi + dprod;
            kahan_add(jprod_acc, jprod_c, VA0[i] * (oi_p - oi));
            oi = oi_p;
        }
        double r_sod = ABV[i] * (fsed20 / 86400.0) * exp(LN108 * dt20);
        double r_w = (rw20 / 86400.0) * exp(LN107 * dt20);
        double alpha = r_sod + r_w;
        if (alpha > 0.0 && oi > 0.0) {
            double bq = ko_hs + dt * alpha - oi;
            double o_new = 0.5 * (-bq + sqrt(bq * bq + 4.0 * ko_hs * oi));
            if (o_new < 0.0) o_new = 0.0;
            double dm_cons = VA0[i] * (oi - o_new);
            double dm_sod = dm_cons * (r_sod / alpha);
            kahan_add(jsod_acc, jsod_c, dm_sod);
            kahan_add(jresp_acc, jresp_c, dm_cons - dm_sod);
            oi = o_new;
        }
        T[i] = Tt[i]; S[i] = St[i]; O2[i] = oi;
    }
    double q_air = q_open + cover * qs;
    double sw_tot = sed_active ? (sw_water_sum + sw_bed_sum) : sw_water_sum;
    kahan_add(net_heat_acc, net_c, dt * (q_air + sw_tot + cover * skin_sw) - LF * snowfall);
}

__device__ __forceinline__ void mech_step_dev(
    double *T, double *S, double *O2,
    const double *V, const double *VA0, const double *M, const double *z, const double *ED,
    double H, double Leff, double A0, double ice, double wind, double rhoa,
    int eta_mode, double eta_c0, double eta_c1, double dt, int n,
    double &spent_acc, double &ww_acc, double &conn_max
) {
    double cov = ice / (917.0 * 0.01);
    if (cov < 0.0) cov = 0.0; else if (cov > 1.0) cov = 1.0;
    if (wind <= 0.0 || cov >= 1.0) return;

    double rho[40], d[40], mt[40], ms[40], mo[40], B0[40], B1[40], B2[40], B3[40], B4[40];
    int end_i[40];
    for (int i = 0; i < n; ++i) rho[i] = anomaly(T[i], S[i]);
    double r0 = rho[0];

    double eff = eta_c0;
    if (eta_mode == 1) {
        // Frozen SymMix-eta: sigmoid((-c0 - h/Leff) * c1)
        double h = H;
        for (int j = 0; j < n; ++j) {
            double dr = rho[j] - r0;
            if (dr > 0.05) {
                int i = j > 0 ? j - 1 : 0;
                double d0 = rho[i] - r0, den = dr - d0; if (den < 1e-300) den = 1e-300;
                h = z[i] + (z[j] - z[i]) * (0.05 - d0) / den;
                break;
            }
        }
        double hL = h / Leff; if (hL < 0.0) hL = 0.0; else if (hL > 1e6) hL = 1e6;
        double score = (-eta_c0 - hL) * eta_c1;
        eff = 1.0 / (1.0 + exp(-score));
    }
    if (eff < 0.0) eff = 0.0; else if (eff > 1.0) eff = 1.0;

    double E = dt * (1.0 - cov) * eff * rhoa * 0.0013 * wind * wind * wind;
    ww_acc += E;
    if (E <= 0.0) return;

    double gA = 9.81 / A0;
    double vc = 0.0, mc = 0.0, vrc = 0.0, mrc = 0.0, dmax = 0.0;
    for (int i = 0; i < n; ++i) {
        double vi = V[i], mi = M[i], ri = rho[i] - r0;
        vc += vi; mc += mi; vrc += vi * ri; mrc += mi * ri;
        double c = (i == 0) ? 0.0 : (gA * (mrc - (mc / vc) * vrc));
        if (c < 0.0) c = 0.0;
        if (c > dmax) dmax = c;
        d[i] = dmax;
    }
    int k = 0; while (k + 1 < n && d[k + 1] <= E) ++k;
    int l = (k + 1 < n) ? (k + 1) : (n - 1);
    double low = d[k], high = d[l], frac = 0.0;
    if (high > low) {
        double den = high - low; if (den < 1e-300) den = 1e-300;
        frac = (E - low) / den; if (frac < 0.0) frac = 0.0; else if (frac > 1.0) frac = 1.0;
    }
    double vk = 0.0, tk = 0.0, sk = 0.0, ok = 0.0;
    for (int i = 0; i <= k; ++i) { double vi = VA0[i]; vk += vi; tk += vi * T[i]; sk += vi * S[i]; ok += vi * O2[i]; }
    double mtk = tk / vk, msk = sk / vk, mok = ok / vk;
    double tk_new = mtk, sk_new = msk, ok_new = mok;
    double tl_new = T[l], sl_new = S[l], ol_new = O2[l];
    if (l > k && frac > 0.0) {
        double vcell = VA0[l];
        double vl = vk + vcell;
        double coeff = frac * (vk * vcell / vl);
        double dmt = coeff * (T[l] - mtk);
        double dms = coeff * (S[l] - msk);
        double dmo = coeff * (O2[l] - mok);
        tk_new = (tk + dmt) / vk; sk_new = (sk + dms) / vk; ok_new = (ok + dmo) / vk;
        tl_new = (vcell * T[l] - dmt) / vcell; sl_new = (vcell * S[l] - dms) / vcell; ol_new = (vcell * O2[l] - dmo) / vcell;
    }
    for (int i = 0; i < n; ++i) {
        if (i <= k) { mt[i] = tk_new; ms[i] = sk_new; mo[i] = ok_new; }
        else if (i == l) { mt[i] = tl_new; ms[i] = sl_new; mo[i] = ol_new; }
        else { mt[i] = T[i]; ms[i] = S[i]; mo[i] = O2[i]; }
    }
    pool_inplace_tso(VA0, mt, ms, mo, B0, B1, B2, B3, B4, end_i, n);
    for (int i = 0; i < n; ++i) { T[i] = mt[i]; S[i] = ms[i]; O2[i] = mo[i]; }
    spent_acc += (E < d[n - 1] ? E : d[n - 1]);
    double cdep = ED[k + 1]; if (cdep > conn_max) conn_max = cdep;
}

extern "C" __global__ void step_day_fused_tso(
    double *T_io, double *S_io, double *O_io, double *Tsed_io, double *ice_io, double *snow_io,
    const double *V_in, const double *M_in, const double *z_in, const double *ED_in,
    const double *H_in, const double *Leff_in, const double *A0_in,
    const double *cap_in, const double *cap_sed_in, const double *G_sed_in,
    const double *ABV_in, const double *VA0_in, const double *W_in, const double *BF_in, const double *R_in,
    const double *t_low, const double *t_cp, const double *t_invd,
    const double *s_low, const double *s_cp, const double *s_invd,
    const double *o_low, const double *o_cp, const double *o_invd,
    const double *tas_in, const double *wind_in, const double *rsds_in, const double *rlds_in,
    const double *pr_in, const double *p_in, const double *qa_in, const double *rhoa_in,
    const double *fsed20_in, const double *rw20_in, const double *pmax20_in, const double *reaer_in,
    const double *wscale_in, const double *kd_in,
    double dt_th, double dt_m, int substeps, int sed_active, int eta_mode, double eta_c0, double eta_c1,
    double *net_heat_out, double *qws_out, double *jatm_out, double *jsod_out, double *jresp_out, double *jprod_out,
    double *spent_out, double *ww_out, double *conn_out,
    int batch, int n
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
    const double *ABV = ABV_in + off, *VA0 = VA0_in + off, *W = W_in + off, *BF = BF_in + off, *R = R_in + off;
    const double *tl = t_low + offm, *tc = t_cp + offm, *ti = t_invd + off;
    const double *sl = s_low + offm, *sc = s_cp + offm, *si = s_invd + off;
    const double *ol = o_low + offm, *oc = o_cp + offm, *oi = o_invd + off;

    double ta = tas_in[b], wind = wind_in[b] * wscale_in[b], rsds = rsds_in[b], rlds = rlds_in[b];
    double pr = pr_in[b], p = p_in[b], qa = qa_in[b], rhoa = rhoa_in[b];
    double fsed20 = fsed20_in[b], rw20 = rw20_in[b], pmax20 = pmax20_in[b], reaer_s = reaer_in[b], kdv = kd_in[b];
    double H = H_in[b], Leff = Leff_in[b], A0 = A0_in[b];

    double net_acc = 0.0, net_c = 0.0, qws_acc = 0.0;
    double jatm_acc = 0.0, jatm_c = 0.0, jsod_acc = 0.0, jsod_c = 0.0, jresp_acc = 0.0, jresp_c = 0.0, jprod_acc = 0.0, jprod_c = 0.0;
    double spent_acc = 0.0, ww_acc = 0.0, conn_max = 0.0;

    for (int sub = 0; sub < substeps; ++sub) {
        thermal_half_dev(
            T, S, O2, Tsed, ice, snow, V, C, Cs, Gs, ABV, VA0, W, BF, R,
            tl, tc, ti, sl, sc, si, ol, oc, oi, ED,
            ta, wind, rsds, rlds, pr, p, qa, rhoa,
            fsed20, rw20, pmax20, reaer_s, kdv, dt_th, sed_active, n,
            net_acc, net_c, qws_acc, jatm_acc, jatm_c, jsod_acc, jsod_c, jresp_acc, jresp_c, jprod_acc, jprod_c
        );
        mech_step_dev(
            T, S, O2, V, VA0, M, z, ED, H, Leff, A0, ice, wind, rhoa,
            eta_mode, eta_c0, eta_c1, dt_m, n, spent_acc, ww_acc, conn_max
        );
        thermal_half_dev(
            T, S, O2, Tsed, ice, snow, V, C, Cs, Gs, ABV, VA0, W, BF, R,
            tl, tc, ti, sl, sc, si, ol, oc, oi, ED,
            ta, wind, rsds, rlds, pr, p, qa, rhoa,
            fsed20, rw20, pmax20, reaer_s, kdv, dt_th, sed_active, n,
            net_acc, net_c, qws_acc, jatm_acc, jatm_c, jsod_acc, jsod_c, jresp_acc, jresp_c, jprod_acc, jprod_c
        );
    }

    for (int i = 0; i < n; ++i) {
        T_io[off + i] = T[i]; S_io[off + i] = S[i];
        O_io[off + i] = O2[i]; Tsed_io[off + i] = Tsed[i];
    }
    ice_io[b] = ice; snow_io[b] = snow;
    net_heat_out[b] = net_acc; qws_out[b] = qws_acc;
    jatm_out[b] = jatm_acc; jsod_out[b] = jsod_acc; jresp_out[b] = jresp_acc; jprod_out[b] = jprod_acc;
    spent_out[b] = spent_acc; ww_out[b] = ww_acc; conn_out[b] = conn_max;
}

extern "C" __global__ void rollout_chunk_fused_tso(
    double *T_io, double *S_io, double *O_io, double *Tsed_io, double *ice_io, double *snow_io,
    const double *V_in, const double *M_in, const double *z_in, const double *ED_in,
    const double *H_in, const double *Leff_in, const double *A0_in,
    const double *cap_in, const double *cap_sed_in, const double *G_sed_in,
    const double *ABV_in, const double *VA0_in, const double *W_in, const double *BF_in, const double *R_in,
    const double *t_low, const double *t_cp, const double *t_invd,
    const double *s_low, const double *s_cp, const double *s_invd,
    const double *o_low, const double *o_cp, const double *o_invd,
    const double *tas_all, const double *wind_all, const double *rsds_all, const double *rlds_all,
    const double *pr_all, const double *p_all, const double *qa_all, const double *rhoa_all,
    const double *fsed20_in, const double *rw20_in, const double *pmax20_in, const double *reaer_in,
    const double *wscale_in, const double *kd_in,
    double dt_th, double dt_m, int substeps, int sed_active, int eta_mode, double eta_c0, double eta_c1,
    double *T_surf_out, double *T_bot_out, double *O_surf_out, double *O_bot_out, double *ice_out,
    double *enth_out, double *o2mass_out,
    double *net_heat_out, double *jatm_out, double *jsod_out, double *jresp_out, double *jprod_out,
    double *conn_out, double *T_prof_out, double *O_prof_out,
    int record_prof, int day0, int n_days_chunk, int batch, int n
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
    const double *ABV = ABV_in + off, *VA0 = VA0_in + off, *W = W_in + off, *BF = BF_in + off, *R = R_in + off;
    const double *tl = t_low + offm, *tc = t_cp + offm, *ti = t_invd + off;
    const double *sl = s_low + offm, *sc = s_cp + offm, *si = s_invd + off;
    const double *ol = o_low + offm, *oc = o_cp + offm, *oi = o_invd + off;

    double fsed20 = fsed20_in[b], rw20 = rw20_in[b], pmax20 = pmax20_in[b], reaer_s = reaer_in[b], kdv = kd_in[b];
    double wsc = wscale_in[b], H = H_in[b], Leff = Leff_in[b], A0 = A0_in[b];

    for (int dk = 0; dk < n_days_chunk; ++dk) {
        long long day = (long long)(day0 + dk);
        long long tb = day * (long long)batch + (long long)b;
        double ta = tas_all[tb], wind = wind_all[tb] * wsc, rsds = rsds_all[tb], rlds = rlds_all[tb];
        double pr = pr_all[tb], p = p_all[tb], qa = qa_all[tb], rhoa = rhoa_all[tb];

        double net_acc = 0.0, net_c = 0.0, qws_acc = 0.0;
        double jatm_acc = 0.0, jatm_c = 0.0, jsod_acc = 0.0, jsod_c = 0.0, jresp_acc = 0.0, jresp_c = 0.0, jprod_acc = 0.0, jprod_c = 0.0;
        double spent_acc = 0.0, ww_acc = 0.0, conn_max = 0.0;

        for (int ph = 0; ph < 2 * substeps; ++ph) {
            thermal_half_dev(
                T, S, O2, Tsed, ice, snow, V, C, Cs, Gs, ABV, VA0, W, BF, R,
                tl, tc, ti, sl, sc, si, ol, oc, oi, ED,
                ta, wind, rsds, rlds, pr, p, qa, rhoa,
                fsed20, rw20, pmax20, reaer_s, kdv, dt_th, sed_active, n,
                net_acc, net_c, qws_acc, jatm_acc, jatm_c, jsod_acc, jsod_c, jresp_acc, jresp_c, jprod_acc, jprod_c
            );
            if ((ph & 1) == 0) {
                mech_step_dev(
                    T, S, O2, V, VA0, M, z, ED, H, Leff, A0, ice, wind, rhoa,
                    eta_mode, eta_c0, eta_c1, dt_m, n, spent_acc, ww_acc, conn_max
                );
            }
        }

        T_surf_out[tb] = T[0]; T_bot_out[tb] = T[n - 1];
        O_surf_out[tb] = O2[0]; O_bot_out[tb] = O2[n - 1];
        ice_out[tb] = ice / 917.0;
        double ew = 0.0, esed = 0.0, om = 0.0;
        for (int i = 0; i < n; ++i) {
            ew += C[i] * T[i];
            if (sed_active) esed += Cs[i] * Tsed[i];
            om += VA0[i] * O2[i];
        }
        enth_out[tb] = (ew - 333550.0 * (ice + snow) + esed) / 1e6;
        o2mass_out[tb] = om;
        net_heat_out[tb] = net_acc / 1e6;
        jatm_out[tb] = jatm_acc; jsod_out[tb] = jsod_acc; jresp_out[tb] = jresp_acc; jprod_out[tb] = jprod_acc;
        conn_out[tb] = conn_max;
        if (record_prof) {
            long long p_off = tb * (long long)n;
            for (int i = 0; i < n; ++i) {
                T_prof_out[p_off + i] = T[i];
                O_prof_out[p_off + i] = O2[i];
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        T_io[off + i] = T[i]; S_io[off + i] = S[i];
        O_io[off + i] = O2[i]; Tsed_io[off + i] = Tsed[i];
    }
    ice_io[b] = ice; snow_io[b] = snow;
}
"""


class _CudaFusedOxy:
    def __init__(self, device):
        import ctypes as c
        from ctypes.util import find_library
        self.c = c
        if os.name == "nt":
            libdir = Path(torch.__file__).parent / "lib"
            libs = sorted(p for p in libdir.glob("nvrtc64_*.dll") if ".alt." not in p.name)
            self.driver = c.WinDLL("nvcuda.dll")
        else:
            from sys import path as python_path
            libs = [
                p for folder in python_path
                for pattern in ("nvidia/cuda_nvrtc/lib/libnvrtc.so*", "nvidia/cu*/lib/libnvrtc.so*", "torch/lib/libnvrtc*.so*")
                for p in Path(folder).glob(pattern)
                if "builtins" not in p.name
            ]
            self.driver = c.CDLL("libcuda.so.1")
        lib = c.CDLL(str(libs[0]) if libs else find_library("nvrtc") or "libnvrtc.so")
        prog = c.c_void_p()
        self.check(lib.nvrtcCreateProgram(c.byref(prog), _FUSED_CUDA.encode(), b"symmix_oxy_fused.cu", 0, None, None), "nvrtcCreateProgram")
        major, minor = torch.cuda.get_device_capability(device)
        opts = (c.c_char_p * 2)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--fmad=false")
        try:
            status = lib.nvrtcCompileProgram(prog, len(opts), opts)
            size = c.c_size_t()
            if status:
                lib.nvrtcGetProgramLogSize(prog, c.byref(size))
                buf = c.create_string_buffer(size.value)
                lib.nvrtcGetProgramLog(prog, buf)
                raise RuntimeError(buf.value.decode(errors="replace"))
            self.check(lib.nvrtcGetPTXSize(prog, c.byref(size)), "nvrtcGetPTXSize")
            ptx = c.create_string_buffer(size.value)
            self.check(lib.nvrtcGetPTX(prog, ptx), "nvrtcGetPTX")
        finally:
            lib.nvrtcDestroyProgram(c.byref(prog))
        self.module = c.c_void_p()
        self.check(self.driver.cuModuleLoadData(c.byref(self.module), ptx), "cuModuleLoadData")
        self.fn_day = c.c_void_p()
        self.check(self.driver.cuModuleGetFunction(c.byref(self.fn_day), self.module, b"step_day_fused_tso"), "get step_day_fused_tso")
        self.fn_chunk = c.c_void_p()
        self.check(self.driver.cuModuleGetFunction(c.byref(self.fn_chunk), self.module, b"rollout_chunk_fused_tso"), "get rollout_chunk_fused_tso")

    @staticmethod
    def check(status, op):
        if status:
            raise RuntimeError(f"{op} failed with CUDA status {status}")

    def step_day_inplace(self, g, s, prep, w, qa, rhoa, eta_mode, eta_c0, eta_c1, outs):
        c = self.c
        batch, n = s["T"].shape
        ptrs = (
            s["T"], s["S"], s["O2"], s["T_sed"], s["ice"], s["snow"],
            g["V"], g["M"], g["z"], g["edges"], g["H"], g["Leff"], g["A0"],
            prep["cap_w"], prep["cap_sed"], prep["G_sed"],
            g["ab_over_v"], g["v_over_a0"], prep["w_frac"], prep["b_frac"], prep["resp"],
            prep["t_low"], prep["t_cp"], prep["t_invd"],
            prep["s_low"], prep["s_cp"], prep["s_invd"],
            prep["o_low"], prep["o_cp"], prep["o_invd"],
            w["tas"], w["sfcwind"], w["rsds"], w["rlds"], w["pr"], w["ps_elev_kPa"], qa, rhoa,
            prep["f_sed20"], prep["r_w20"], prep["p_max20"], prep["reaer_scale"], prep["wind_scale"], prep["kd"],
        )
        vals = (
            [c.c_void_p(t.data_ptr()) for t in ptrs]
            + [
                c.c_double(prep["dt_th"]), c.c_double(prep["dt_mech"]),
                c.c_int(prep["substeps"]), c.c_int(1 if prep["sed_active"] else 0),
                c.c_int(eta_mode), c.c_double(float(eta_c0)), c.c_double(float(eta_c1)),
            ]
            + [c.c_void_p(t.data_ptr()) for t in outs]
            + [c.c_int(batch), c.c_int(n)]
        )
        params = (c.c_void_p * len(vals))(*(c.addressof(v) for v in vals))
        stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
        block = 128
        self.check(
            self.driver.cuLaunchKernel(self.fn_day, (batch + block - 1) // block, 1, 1, block, 1, 1, 0, stream, params, None),
            "step_day_fused_tso",
        )

    def rollout_chunk_inplace(
        self, g, s, prep, fdev, qa_all, rhoa_all, eta_mode, eta_c0, eta_c1,
        outs_all, out_T_prof, out_O_prof, record_prof, day0, n_days_chunk
    ):
        c = self.c
        batch, n = s["T"].shape
        dummy = s["ice"]
        t_prof_ptr = out_T_prof.data_ptr() if record_prof else dummy.data_ptr()
        o_prof_ptr = out_O_prof.data_ptr() if record_prof else dummy.data_ptr()
        ptrs = (
            s["T"], s["S"], s["O2"], s["T_sed"], s["ice"], s["snow"],
            g["V"], g["M"], g["z"], g["edges"], g["H"], g["Leff"], g["A0"],
            prep["cap_w"], prep["cap_sed"], prep["G_sed"],
            g["ab_over_v"], g["v_over_a0"], prep["w_frac"], prep["b_frac"], prep["resp"],
            prep["t_low"], prep["t_cp"], prep["t_invd"],
            prep["s_low"], prep["s_cp"], prep["s_invd"],
            prep["o_low"], prep["o_cp"], prep["o_invd"],
            fdev["tas"], fdev["sfcwind"], fdev["rsds"], fdev["rlds"], fdev["pr"], fdev["ps_elev_kPa"], qa_all, rhoa_all,
            prep["f_sed20"], prep["r_w20"], prep["p_max20"], prep["reaer_scale"], prep["wind_scale"], prep["kd"],
        )
        vals = (
            [c.c_void_p(t.data_ptr()) for t in ptrs]
            + [
                c.c_double(prep["dt_th"]), c.c_double(prep["dt_mech"]),
                c.c_int(prep["substeps"]), c.c_int(1 if prep["sed_active"] else 0),
                c.c_int(eta_mode), c.c_double(float(eta_c0)), c.c_double(float(eta_c1)),
            ]
            + [c.c_void_p(t.data_ptr()) for t in outs_all]
            + [
                c.c_void_p(t_prof_ptr), c.c_void_p(o_prof_ptr),
                c.c_int(1 if record_prof else 0), c.c_int(int(day0)), c.c_int(int(n_days_chunk)),
                c.c_int(batch), c.c_int(n),
            ]
        )
        params = (c.c_void_p * len(vals))(*(c.addressof(v) for v in vals))
        stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
        block = 64
        self.check(
            self.driver.cuLaunchKernel(self.fn_chunk, (batch + block - 1) // block, 1, 1, block, 1, 1, 0, stream, params, None),
            "rollout_chunk_fused_tso",
        )


_FUSED_MODS = {}


def _get_fused_cuda(device):
    with torch.cuda.device(device):
        m = _FUSED_MODS.get(device)
        if m is None:
            m = _CudaFusedOxy(device)
            _FUSED_MODS[device] = m
        return m


# -----------------------------------------------------------------------------
# CPU Reference Path (exact parity with fused CUDA kernel)
# -----------------------------------------------------------------------------
def _convective_adjust_cpu(g, T, S, O2):
    t, s, o = T.detach().cpu().numpy().copy(), S.detach().cpu().numpy().copy(), O2.detach().cpu().numpy().copy()
    v = g["V"].detach().cpu().numpy()
    r = eos_anomaly(t, s)
    for b in np.flatnonzero(np.any(np.diff(r, axis=1) < -1e-12, axis=1)):
        stack = []
        for i in range(t.shape[1]):
            vol, temp, salt, oxy, density, lo = v[b, i], t[b, i], s[b, i], o[b, i], r[b, i], i
            while stack and stack[-1][4] > density + 1e-12:
                v0, t0, s0, o0, _, lo, _ = stack.pop()
                w = vol / (vol + v0)
                temp = t0 + w * (temp - t0)
                salt = s0 + w * (salt - s0)
                oxy = o0 + w * (oxy - o0)
                density = eos_anomaly(temp, salt)
                vol = vol + v0
            stack.append((vol, temp, salt, oxy, density, lo, i + 1))
        for _, temp, salt, oxy, _, lo, hi in stack:
            t[b, lo:hi], s[b, lo:hi], o[b, lo:hi] = temp, salt, oxy
    dev = T.device
    return torch.as_tensor(t, device=dev), torch.as_tensor(s, device=dev), torch.as_tensor(o, device=dev)


def _apply_surf_cpu(g, T, S, O2, cap, resp, dt, q_flux, mix_o2=True):
    B, N = T.shape
    E = q_flux * dt
    T_md = (3.9839 - 0.214 * S[:, 0]).clamp_min(freezing_temp(S[:, 0]))
    rho_md = eos_anomaly(T_md, S[:, 0])[:, None]
    rho_col = eos_anomaly(T, S)
    reach = torch.cumprod((rho_col <= rho_md + 1e-12).to(torch.float64), dim=1) > 0.5
    reach[:, 0] = True
    C_cum, U_cum, S_cum = cap.cumsum(1), (cap * T).cumsum(1), (cap * S).cumsum(1)
    O_cum = (cap * O2).cumsum(1) if mix_o2 else None
    idx = torch.arange(N, device=T.device)[None, :]
    last_r = (reach.sum(1, keepdim=True) - 1).clamp_min(0)
    reach_next = torch.cat((reach[:, 1:], torch.zeros((B, 1), dtype=torch.bool, device=T.device)), dim=1)
    T_next = torch.cat((T[:, 1:], T_md[:, None]), dim=1)

    cool_b = (E < 0.0) & (T[:, 0] > T_md)
    E_cool = torch.where(cool_b, -E, 0.0)
    tau_c = torch.maximum(torch.cummin(torch.minimum(torch.where(reach_next, torch.maximum(T_next, T_md[:, None]), T_md[:, None]), T), dim=1).values, T_md[:, None])
    H_c = torch.where(reach, (U_cum - C_cum * tau_c).clamp_min(0.0), torch.inf)
    E1_c = torch.minimum(E_cool, H_c.gather(1, last_r)[:, 0])
    E2_c = (E_cool - E1_c).clamp_min(0.0)
    k_c = torch.minimum((H_c < E1_c[:, None]).sum(1, keepdim=True).clamp_max(N - 1), last_r)
    mc = cool_b[:, None] & (E1_c[:, None] > 0.0) & (idx <= k_c)
    Ta = torch.where(mc, (U_cum.gather(1, k_c) - E1_c[:, None]) / C_cum.gather(1, k_c), T)
    Sa = torch.where(mc, S_cum.gather(1, k_c) / C_cum.gather(1, k_c), S)
    Oa = torch.where(mc, O_cum.gather(1, k_c) / C_cum.gather(1, k_c), O2) if mix_o2 else O2

    warm_b = (E > 0.0) & (T[:, 0] < T_md)
    E_warm = torch.where(warm_b, E, 0.0)
    tau_w = torch.minimum(torch.cummax(torch.maximum(torch.where(reach_next, torch.minimum(T_next, T_md[:, None]), T_md[:, None]), T), dim=1).values, T_md[:, None])
    H_w = torch.where(reach, (C_cum * tau_w - U_cum).clamp_min(0.0), torch.inf)
    E1_w = torch.minimum(E_warm, H_w.gather(1, last_r)[:, 0])
    E2_w = (E_warm - E1_w).clamp_min(0.0)
    k_w = torch.minimum((H_w < E1_w[:, None]).sum(1, keepdim=True).clamp_max(N - 1), last_r)
    mw = warm_b[:, None] & (E1_w[:, None] > 0.0) & (idx <= k_w)
    Ta = torch.where(mw, (U_cum.gather(1, k_w) + E1_w[:, None]) / C_cum.gather(1, k_w), Ta)
    Sa = torch.where(mw, S_cum.gather(1, k_w) / C_cum.gather(1, k_w), Sa)
    if mix_o2:
        Oa = torch.where(mw, O_cum.gather(1, k_w) / C_cum.gather(1, k_w), Oa)

    E_rem = torch.where(cool_b, -E2_c, torch.where(warm_b, E2_w, E))
    return Ta + resp * (E_rem / dt)[:, None], Sa, Oa


def _thermal_sed_oxy_cpu(g, s, prep, w, qa, rhoa, dt):
    w_eff = {**w, "sfcwind": w["sfcwind"] * prep["wind_scale"]}
    S = _thomas_solve_torch(s["S"], prep["s_low"], prep["s_cp"], prep["s_invd"])
    O2 = _thomas_solve_torch(s["O2"], prep["o_low"], prep["o_cp"], prep["o_invd"])
    tf = freezing_temp(S[:, 0])
    ice, snow = s["ice"], s["snow"]
    cover = ice_fraction(ice)
    snowfall = torch.where(w_eff["tas"] <= 0.0, w_eff["pr"] * (dt / 86400.0), 0.0)
    snow = snow + snowfall * cover
    ice = ice + snowfall * (1.0 - cover)
    hi = ice / (PARAMETERS["rho_ice"] * cover.clamp_min(1e-12))
    hs = snow / (PARAMETERS["rho_snow"] * cover.clamp_min(1e-12))
    conductance = 1.0 / (hi / PARAMETERS["k_ice"] + hs / PARAMETERS["k_snow"]).clamp_min(1e-5)
    alb = torch.where(snow > 0.0, PARAMETERS["snow_albedo"], PARAMETERS["ice_albedo"])
    beam = w_eff["rsds"] * (1.0 - alb)
    trans = torch.exp(-PARAMETERS["ice_extinction"] * hi - PARAMETERS["snow_extinction"] * hs)
    skin_sw = beam * (1.0 - trans)
    sw_into = w_eff["rsds"] * (1.0 - PARAMETERS["water_albedo"]) * (1.0 - cover) + cover * beam * trans

    qi, di = _surface_flux(tf, w_eff, qa, rhoa)
    skin_excess = qi + skin_sw
    skin = tf + (skin_excess / (conductance - di)).clamp_max(0.0)
    for _ in range(3):
        qs, ds = _surface_flux(skin, w_eff, qa, rhoa)
        skin = torch.minimum(tf, skin + (qs + skin_sw - conductance * (skin - tf)) / (conductance - ds))
    qs, _ = _surface_flux(skin, w_eff, qa, rhoa)
    q_cond = cover * (qs + skin_sw).clamp_max(0.0)
    q_skin_melt = cover * skin_excess.clamp_min(0.0)
    melt = torch.minimum(q_skin_melt * (dt / LF), snow + ice)
    melt_snow = torch.minimum(snow, melt)
    snow = snow - melt_snow
    ice = (ice - (melt - melt_snow)).clamp_min(0.0)
    surplus = q_skin_melt - melt * (LF / dt)

    cap = prep["cap_w"]
    sw_w, sw_b = prep["w_frac"] * sw_into[:, None], prep["b_frac"] * sw_into[:, None]
    tw, tsed = s["T"] + dt * sw_w / cap, s["T_sed"].clone()
    q_ws_sum = torch.zeros_like(ice)
    if prep["sed_active"]:
        cs, gs = prep["cap_sed"], prep["G_sed"]
        has_s = cs > 0.0
        tsed = torch.where(has_s, tsed + dt * sw_b / cs.clamp_min(1e-30), tsed)
        qws = torch.where(has_s, gs * (tw - tsed) / (1.0 + dt * gs * (1.0 / cap + 1.0 / cs.clamp_min(1e-30))), 0.0)
        tw = tw - dt * qws / cap
        tsed = torch.where(has_s, tsed + dt * qws / cs.clamp_min(1e-30), tsed)
        q_ws_sum = (dt * qws).sum(1)

    baseT = _thomas_solve_torch(tw, prep["t_low"], prep["t_cp"], prep["t_invd"])
    baseT, S, O2 = _convective_adjust_cpu(g, baseT, S, O2)
    resp = prep["resp"]

    max_melt_q = (snow + ice) * (LF / dt)
    ts = baseT[:, 0].clamp_min(tf)
    for _ in range(3):
        qnew, dnew = _surface_flux(ts, w_eff, qa, rhoa)
        q_raw = (1.0 - cover) * qnew + q_cond + surplus
        t_tr, _, _ = _apply_surf_cpu(g, baseT, S, O2, cap, resp, dt, q_raw, mix_o2=False)
        dT_to_tf = tf - t_tr[:, 0]
        same = torch.cumprod(((t_tr - t_tr[:, :1]).abs() <= 1e-10).to(torch.float64), dim=1)
        cap_top = (cap * same).sum(1)
        r_eff = torch.minimum(resp[:, 0], dt / cap_top)
        q_phase = torch.maximum(dT_to_tf / r_eff, -max_melt_q)
        q_phase = torch.where((dT_to_tf > 0.0) | (max_melt_q > 0.0), q_phase, 0.0)
        t_eff0 = (t_tr[:, 0] + r_eff * q_phase).clamp_min(tf)
        ts_next = ts + (t_eff0 - ts) / (1.0 - r_eff * (1.0 - cover) * dnew)
        ts = torch.where(t_eff0 <= tf + 1e-12, tf, ts_next)

    q_open = (1.0 - cover) * _surface_flux(ts, w_eff, qa, rhoa)[0]
    t_tr, s_tr, o_tr = _apply_surf_cpu(g, baseT, S, O2, cap, resp, dt, q_open + q_cond + surplus, mix_o2=True)
    t_tr, s_tr, o_tr = _convective_adjust_cpu(g, t_tr, s_tr, o_tr)

    deficit_E = (cap * (tf[:, None] - t_tr).clamp_min(0.0)).sum(1)
    t_fr = torch.maximum(t_tr, tf[:, None])
    avail_ice_E = (snow + ice) * LF
    excess_E = torch.where(avail_ice_E > 0.0, cap[:, 0] * (t_fr[:, 0] - tf).clamp_min(0.0), 0.0)
    melt_E = torch.minimum(excess_E, avail_ice_E)
    t_fin = t_fr.clone()
    t_fin[:, 0] = t_fr[:, 0] - melt_E / cap[:, 0]
    T_out, S_out, O_out = _convective_adjust_cpu(g, t_fin, s_tr, o_tr)

    formed, basal_melt = deficit_E / LF, melt_E / LF
    ice_melt = torch.minimum(ice, basal_melt)
    ice = (ice + formed - ice_melt).clamp_min(0.0)
    snow = (snow - (basal_melt - ice_melt)).clamp_min(0.0)
    orphan = torch.where(ice == 0.0, snow, 0.0)
    ice, snow = ice + orphan, snow - orphan

    O_out = O_out.clamp_min(0.0)
    j_atm = torch.zeros_like(ice)
    active_r = (prep["reaer_scale"] > 0.0) & (cover < 1.0)
    if active_r.any():
        ko2 = o2_piston_velocity_ms(w_eff["sfcwind"], T_out[:, 0], prep["reaer_scale"])
        h0 = g["v_over_a0"][:, 0]
        lam = (1.0 - cover) * ko2 / h0
        csat = o2_saturation_mgl(T_out[:, 0], S_out[:, 0], w_eff["ps_elev_kPa"])
        o_old = O_out[:, 0]
        o_new = (csat + (o_old - csat) * torch.exp(-lam * dt)).clamp_min(0.0)
        o_upd = torch.where(active_r, o_new, o_old)
        j_atm = h0 * (o_upd - o_old)
        O_out = O_out.clone()
        O_out[:, 0] = o_upd

    j_prod = torch.zeros_like(ice)
    if (prep["p_max20"] > 0.0).any():
        zmid = 0.5 * (g["edges"][:, :-1] + g["edges"][:, 1:])
        par = 0.45 * sw_into[:, None] * torch.exp(-prep["kd"][:, None] * zmid)
        dprod = dt * (prep["p_max20"][:, None] / 86400.0) * (1.06 ** (T_out - 20.0)) * (par / (30.0 + par))
        O_out = O_out + dprod
        j_prod = (g["v_over_a0"] * dprod).sum(1)

    r_sod = g["ab_over_v"] * (prep["f_sed20"][:, None] / 86400.0) * (1.08 ** (T_out - 20.0))
    r_w = (prep["r_w20"][:, None] / 86400.0) * (1.07 ** (T_out - 20.0))
    alpha = r_sod + r_w
    ko = PARAMETERS["k_o2_half_sat"]
    bq = ko + dt * alpha - O_out
    o_after = (0.5 * (-bq + torch.sqrt((bq * bq + 4.0 * ko * O_out).clamp_min(0.0)))).clamp_min(0.0)
    has_sink = (alpha > 0.0) & (O_out > 0.0)
    o_fin = torch.where(has_sink, o_after, O_out)
    dcons = O_out - o_fin
    alpha_safe = alpha.clamp_min(1e-300)
    j_sod = (g["v_over_a0"] * dcons * torch.where(has_sink, r_sod / alpha_safe, 0.0)).sum(1)
    j_resp = (g["v_over_a0"] * dcons * torch.where(has_sink, r_w / alpha_safe, 0.0)).sum(1)

    q_air = q_open + cover * qs
    sw_tot = (sw_w + sw_b).sum(1) if prep["sed_active"] else sw_w.sum(1)
    net_heat = dt * (q_air + sw_tot + cover * skin_sw) - LF * snowfall
    return (
        dict(T=T_out, S=S_out, O2=o_fin, T_sed=tsed, ice=ice, snow=snow),
        dict(net_heat=net_heat, q_ws=q_ws_sum, j_atm=j_atm, j_sod=j_sod, j_resp=j_resp, j_prod=j_prod),
    )


def _mech_mix_cpu(g, s, wind, rhoa, eta_mode, eta_c0, eta_c1, dt):
    T, S, O2 = s["T"], s["S"], s["O2"]
    cov = ice_fraction(s["ice"])
    act = (wind > 0.0) & (cov < 1.0)
    rho = eos_anomaly(T, S)
    if eta_mode == 1:
        dr = rho - rho[:, :1]
        cross = dr > PARAMETERS["density_threshold"]
        j = cross.long().argmax(1, keepdim=True)
        i = (j - 1).clamp_min(0)
        z0, z1 = g["z"].gather(1, i), g["z"].gather(1, j)
        d0, d1 = dr.gather(1, i), dr.gather(1, j)
        h = z0 + (z1 - z0) * (PARAMETERS["density_threshold"] - d0) / (d1 - d0).clamp_min(1e-300)
        h = torch.where(cross.any(1), h[:, 0], g["H"])
        hL = (h / g["Leff"]).clamp(0.0, 1e6)
        eff = torch.sigmoid((-eta_c0 - hL) * eta_c1).clamp(0.0, 1.0)
    else:
        eff = torch.full_like(g["H"], float(eta_c0)).clamp(0.0, 1.0)

    E = torch.where(act, dt * (1.0 - cov) * eff * rhoa * PARAMETERS["drag"] * wind**3, 0.0)
    v, m = g["V"], g["M"]
    r = rho - rho[:, :1]
    zbar = m.cumsum(1) / v.cumsum(1)
    d = (G / g["A0"][:, None] * ((m * r).cumsum(1) - zbar * (v * r).cumsum(1))).clamp_min(0.0)
    d = torch.cat((torch.zeros_like(d[:, :1]), d[:, 1:]), dim=1).cummax(1).values
    k = ((d <= E[:, None]).sum(1, keepdim=True) - 1).clamp_min(0)
    l = (k + 1).clamp_max(T.shape[1] - 1)
    low, high = d.gather(1, k), d.gather(1, l)
    frac = torch.where(high > low, (E[:, None] - low) / (high - low).clamp_min(1e-300), 0.0).clamp(0.0, 1.0)

    def mix_p(x):
        mean = (x * v).cumsum(1) / v.cumsum(1)
        idx = torch.arange(x.shape[1], device=x.device)
        mk = torch.where(idx <= k, mean.gather(1, k), x)
        ml = torch.where(idx <= l, mean.gather(1, l), x)
        return mk + frac * (ml - mk)

    mt, ms, mo = mix_p(T), mix_p(S), mix_p(O2)
    tm, sm, om = _convective_adjust_cpu(g, mt, ms, mo)
    on = (E > 0.0)[:, None]
    tm, sm, om = torch.where(on, tm, T), torch.where(on, sm, S), torch.where(on, om, O2)
    spent = torch.minimum(E, d[:, -1])
    conn = g["edges"].gather(1, k + 1)[:, 0] * (E > 0.0)
    return {**s, "T": tm, "S": sm, "O2": om}, dict(spent=spent, connected_depth=conn, wind_work=E)


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------
def prepare_column(g, kd, oxy_params=None, *, dt_day=86400.0, substeps=48, kd_profile=None):
    p = {**DEFAULT_OXY_PARAMS, **(oxy_params or {})}
    dt_th = dt_day / substeps / 2.0
    kd_v = _vector(kd, g).contiguous()
    vis, nk = PARAMETERS["visible_fraction"], PARAMETERS["nir_extinction"]
    if kd_profile is not None:
        wv, bv = shortwave_water_and_bed_fractions_profile(g, kd_profile)
    else:
        wv, bv = shortwave_water_and_bed_fractions(g, kd_v)
    wn, bn = shortwave_water_and_bed_fractions(g, nk)
    w_frac = (vis * wv + (1.0 - vis) * wn).contiguous()
    b_frac = (vis * bv + (1.0 - vis) * bn).contiguous()

    if p["k_hyp"] is None or (isinstance(p["k_hyp"], str) and p["k_hyp"].lower() in ("hondzo_stefan", "hs93", "auto")):
        k_hyp = hondzo_stefan_khyp(g["A0"]).to(dtype=torch.float64, device=g["H"].device).contiguous()
    else:
        k_hyp = _vector(p["k_hyp"], g)
    t_low, t_cp, t_invd = _diffusion_tridiag(g, dt_th, PARAMETERS["diffusivity"] + k_hyp)
    s_low, s_cp, s_invd = _diffusion_tridiag(g, dt_th, PARAMETERS["salt_diffusivity"] + k_hyp)
    o_low, o_cp, o_invd = _diffusion_tridiag(g, dt_th, PARAMETERS["o2_diffusivity"] + k_hyp)
    cap_w = (RHO0 * CP * g["v_over_a0"]).contiguous()
    col0 = _tridiag_col0(t_low, t_cp, t_invd)
    resp = (col0 * (dt_th / cap_w[:, 0:1])).contiguous()
    cap_sed = (PARAMETERS["sed_vol_heat_cap"] * PARAMETERS["sed_thickness_m"] * g["ab_over_a0"]).contiguous()
    G_sed = ((PARAMETERS["sed_conductivity"] / (0.5 * PARAMETERS["sed_thickness_m"])) * g["ab_over_a0"]).contiguous()
    return dict(
        dt_day=float(dt_day), substeps=int(substeps), dt_th=float(dt_th), dt_mech=float(dt_day / substeps),
        kd=kd_v, w_frac=w_frac, b_frac=b_frac,
        cap_w=cap_w, cap_sed=cap_sed, G_sed=G_sed, resp=resp,
        t_low=t_low, t_cp=t_cp, t_invd=t_invd,
        s_low=s_low, s_cp=s_cp, s_invd=s_invd,
        o_low=o_low, o_cp=o_cp, o_invd=o_invd,
        f_sed20=_vector(p["f_sed20"], g).contiguous(),
        r_w20=_vector(p["r_w20"], g).contiguous(),
        p_max20=_vector(p["p_max20"], g).contiguous(),
        reaer_scale=_vector(p["reaer_scale"], g).contiguous(),
        wind_scale=_vector(p["wind_scale"], g).contiguous(),
        sed_active=bool(p["sed_active"]),
    )


def make_initial_state(g, T0=4.0, S0=0.0, O2_0=11.0, T_sed0=4.0, ice0=0.0, snow0=0.0):
    dev = g["H"].device
    B, N = g["V"].shape
    def _col(x):
        t = torch.as_tensor(x, dtype=torch.float64, device=dev)
        if t.ndim == 0:
            return t.expand(B, N).clone().contiguous()
        if t.ndim == 1 and t.shape[0] == B:
            return t[:, None].expand(B, N).clone().contiguous()
        return t.reshape(B, N).clone().contiguous()
    def _vec(x):
        return torch.as_tensor(x, dtype=torch.float64, device=dev).expand(B).clone().contiguous()
    return dict(T=_col(T0), S=_col(S0), O2=_col(O2_0), T_sed=_col(T_sed0), ice=_vec(ice0), snow=_vec(snow0))


def _parse_eta_spec(eta_spec):
    if eta_spec in ("symmix_frozen", "geogate_frozen") or eta_spec == FROZEN_SYMMIX_ETA_EXPR:
        return 1, FROZEN_SYMMIX_C0, FROZEN_SYMMIX_C1
    if eta_spec == "const_eta0":
        return 0, FROZEN_CONST_ETA0_VAL, 0.0
    if isinstance(eta_spec, (int, float)):
        return 0, float(eta_spec), 0.0
    if isinstance(eta_spec, tuple) and len(eta_spec) == 3:
        return int(eta_spec[0]), float(eta_spec[1]), float(eta_spec[2])
    raise ValueError(f"Unsupported eta_spec: {eta_spec!r}")


@torch.no_grad()
def rollout_daily(
    g, init_state, forcing_dict, kd, oxy_params=None, eta_spec="symmix_frozen",
    *, substeps=48, record_profiles=False, kd_profile=None, kd_monthly=None, dates_month=None
):
    """Roll out T_days of daily forcing [T_days, B] using single-launch fused CUDA kernel (or CPU reference).

    Optional optical extensions (100% backward-compatible when omitted):
      - `kd_profile`: [B, N] vertical layer attenuation profile k_d(z) via exact cumulative optical depth.
      - `kd_monthly` + `dates_month`: [12, B] seasonal k_d(t) climatology and length-T_days month indices (1..12);
        updates BOTH water (`w_frac`) and benthic (`b_frac`) shortwave deposition dynamically at every month boundary
        while preserving FP64 energy & O2 conservation.
    """
    dev = g["H"].device
    eta_mode, eta_c0, eta_c1 = _parse_eta_spec(eta_spec)
    prep = prepare_column(g, kd, oxy_params=oxy_params, substeps=substeps, kd_profile=kd_profile)
    T_days = int(forcing_dict["tas"].shape[0])
    B, N = g["V"].shape

    monthly_preps = None
    month_spans = None
    if kd_monthly is not None:
        if dates_month is None:
            raise ValueError("dates_month (1..12 array of length T_days) is required when kd_monthly is supplied")
        dm_arr = np.asarray(dates_month, dtype=np.int32).reshape(-1)
        if len(dm_arr) != T_days:
            raise ValueError(f"dates_month length {len(dm_arr)} != T_days {T_days}")
        kdm = np.asarray(kd_monthly.detach().cpu().numpy() if torch.is_tensor(kd_monthly) else kd_monthly, dtype=np.float64)
        if kdm.shape != (12, B):
            raise ValueError(f"kd_monthly must have shape (12, {B}), got {kdm.shape}")
        vis, nk = PARAMETERS["visible_fraction"], PARAMETERS["nir_extinction"]
        wn, bn = shortwave_water_and_bed_fractions(g, nk)
        monthly_preps = {}
        for m_idx in range(1, 13):
            kd_m = _vector(kdm[m_idx - 1], g).contiguous()
            wv_m, bv_m = shortwave_water_and_bed_fractions(g, kd_m)
            monthly_preps[m_idx] = (
                kd_m,
                (vis * wv_m + (1.0 - vis) * wn).contiguous(),
                (vis * bv_m + (1.0 - vis) * bn).contiguous(),
            )
        month_spans = []
        s0_i = 0
        while s0_i < T_days:
            cur_m = int(dm_arr[s0_i])
            s1_i = s0_i + 1
            while s1_i < T_days and int(dm_arr[s1_i]) == cur_m:
                s1_i += 1
            month_spans.append((s0_i, s1_i - s0_i, cur_m))
            s0_i = s1_i

    fdev = {k: torch.as_tensor(v, dtype=torch.float64, device=dev).contiguous() for k, v in forcing_dict.items()}
    s = {k: v.clone().contiguous() for k, v in init_state.items()}
    use_cuda = g["H"].is_cuda and N <= 40
    mod = _get_fused_cuda(dev) if use_cuda else None

    out_T_surf = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_T_bot = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_O_surf = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_O_bot = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_ice = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_enth = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_o2mass = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_net_heat = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_jatm = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_jsod = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_jresp = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_jprod = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_conn = torch.empty((T_days, B), dtype=torch.float64, device=dev)
    out_T_prof = torch.empty((T_days, B, N), dtype=torch.float64, device=dev) if record_profiles else None
    out_O_prof = torch.empty((T_days, B, N), dtype=torch.float64, device=dev) if record_profiles else None

    e0 = total_enthalpy_mjm2(g, s, sed_active=prep["sed_active"])
    m0 = total_o2_mass_gm2(g, s)

    # Precompute atmospheric qa and rhoa for ALL days in one vectorized shot!
    qa_all, rhoa_all = _atmosphere(fdev)
    qa_all, rhoa_all = qa_all.contiguous(), rhoa_all.contiguous()

    if use_cuda:
        outs_all = (
            out_T_surf, out_T_bot, out_O_surf, out_O_bot, out_ice,
            out_enth, out_o2mass, out_net_heat, out_jatm, out_jsod, out_jresp, out_jprod, out_conn,
        )
        if monthly_preps is not None:
            for day0, n_ch, cur_m in month_spans:
                prep["kd"], prep["w_frac"], prep["b_frac"] = monthly_preps[cur_m]
                mod.rollout_chunk_inplace(
                    g, s, prep, fdev, qa_all, rhoa_all, eta_mode, eta_c0, eta_c1,
                    outs_all, out_T_prof, out_O_prof, record_profiles, day0, n_ch
                )
        else:
            chunk_sz = 365
            for day0 in range(0, T_days, chunk_sz):
                n_ch = min(chunk_sz, T_days - day0)
                mod.rollout_chunk_inplace(
                    g, s, prep, fdev, qa_all, rhoa_all, eta_mode, eta_c0, eta_c1,
                    outs_all, out_T_prof, out_O_prof, record_profiles, day0, n_ch
                )
    else:
        for day in range(T_days):
            if monthly_preps is not None:
                prep["kd"], prep["w_frac"], prep["b_frac"] = monthly_preps[int(dates_month[day])]
            wd = {k: v[day] for k, v in fdev.items()}
            net_h = torch.zeros(B, dtype=torch.float64, device=dev)
            jatm = torch.zeros_like(net_h)
            jsod = torch.zeros_like(net_h)
            jresp = torch.zeros_like(net_h)
            jprod = torch.zeros_like(net_h)
            conn = torch.zeros_like(net_h)
            for _ in range(prep["substeps"]):
                s, d1 = _thermal_sed_oxy_cpu(g, s, prep, wd, qa_all[day], rhoa_all[day], prep["dt_th"])
                net_h += d1["net_heat"]; jatm += d1["j_atm"]; jsod += d1["j_sod"]; jresp += d1["j_resp"]; jprod += d1["j_prod"]
                s, dm = _mech_mix_cpu(g, s, wd["sfcwind"] * prep["wind_scale"], rhoa_all[day], eta_mode, eta_c0, eta_c1, prep["dt_mech"])
                conn = torch.maximum(conn, dm["connected_depth"])
                s, d2 = _thermal_sed_oxy_cpu(g, s, prep, wd, qa_all[day], rhoa_all[day], prep["dt_th"])
                net_h += d2["net_heat"]; jatm += d2["j_atm"]; jsod += d2["j_sod"]; jresp += d2["j_resp"]; jprod += d2["j_prod"]

            out_T_surf[day] = s["T"][:, 0]
            out_T_bot[day] = s["T"][:, -1]
            out_O_surf[day] = s["O2"][:, 0]
            out_O_bot[day] = s["O2"][:, -1]
            out_ice[day] = s["ice"] / PARAMETERS["rho_ice"]
            out_enth[day] = total_enthalpy_mjm2(g, s, sed_active=prep["sed_active"])
            out_o2mass[day] = total_o2_mass_gm2(g, s)
            out_net_heat[day] = net_h / 1e6
            out_jatm[day] = jatm
            out_jsod[day] = jsod
            out_jresp[day] = jresp
            out_jprod[day] = jprod
            out_conn[day] = conn
            if record_profiles:
                out_T_prof[day] = s["T"]
                out_O_prof[day] = s["O2"]

    e0_np = e0.cpu().numpy()
    m0_np = m0.cpu().numpy()
    enth_np = out_enth.cpu().numpy()
    o2m_np = out_o2mass.cpu().numpy()
    nh_np = out_net_heat.cpu().numpy()
    jatm_np = out_jatm.cpu().numpy()
    jsod_np = out_jsod.cpu().numpy()
    jresp_np = out_jresp.cpu().numpy()
    jprod_np = out_jprod.cpu().numpy()
    # Exact Shewchuk fsum across days so multi-year budget closure avoids summation drift!
    net_o_daily = jatm_np + jprod_np - jsod_np - jresp_np
    e_resid_np = np.array([(enth_np[-1, b] - e0_np[b]) - math.fsum(nh_np[:, b]) for b in range(B)], dtype=np.float64)
    o_resid_np = np.array([(o2m_np[-1, b] - m0_np[b]) - math.fsum(net_o_daily[:, b]) for b in range(B)], dtype=np.float64)
    res = dict(
        final_state=s,
        T_surf=out_T_surf.cpu().numpy(), T_bot=out_T_bot.cpu().numpy(),
        O_surf=out_O_surf.cpu().numpy(), O_bot=out_O_bot.cpu().numpy(),
        ice_m=out_ice.cpu().numpy(), conn_m=out_conn.cpu().numpy(),
        enthalpy_mjm2=enth_np, o2_mass_gm2=o2m_np,
        net_heat_mjm2=nh_np,
        j_atm=jatm_np, j_sod=jsod_np, j_resp=jresp_np, j_prod=jprod_np,
        enthalpy_closure_resid_mjm2=e_resid_np,
        o2_closure_resid_gm2=o_resid_np,
    )
    if record_profiles:
        res["T_prof"] = out_T_prof.cpu().numpy()
        res["O_prof"] = out_O_prof.cpu().numpy()
    return res
