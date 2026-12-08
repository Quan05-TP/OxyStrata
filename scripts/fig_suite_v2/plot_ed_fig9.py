#!/usr/bin/env python3
"""Extended Data Figure 9 (v4: Decisive Process & Forcing Mechanisms — Strict Colorblind-Safe Palette):
  a) 261-Lake Continuous Carryover vs. Forced Annual Hypolimnetic-Only (z >= z_ref) 100% Spring O2 Reset
     (with 95% weather-cell bootstrap CIs, paired mean/median disclosure, and 0.0000 C placebo-controlled
     Simstrat+AED2 40-lake cross-check).
  b) TRUE Solver-Level Independent Substep Flux Budget (F_diff, F_conv+F_wind, -S_sod, -S_resp; zero residual
     inference, independent closure < 6e-11 g m^-2) paired with TRUE Coupled Trajectory Counterfactuals
     (CF_Phys, CF_Arrh, Interaction) — plotted as ADDITIVE REGIME MEANS summing identically to net mean dO2,min!
  c) 2x2 Physical Forcing Sensitivity (Raw vs. Elevation Lapse Rate x Snow-Free vs. MERRA-2 PRECTOTCORR
     reanalysis precipitation) cleanly distinguishing Snow-only (113->191 d) vs. Lapse+Snow (113->176 d)
     and QTP Stage-1 gain (+0.68->+1.56) vs. net late-summer shift (-0.01->-0.29 g m^-2).
  d) 5x5 Continuous Optical Browning (kd x Fsed) Substantive-Gain Surface (>+0.10 g m^-2) across 106
     Cold-Boreal & Arctic basins with hypothesized coupled DOC parameter-space path.
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, REGIME_ORDER, REGIME_TINY,
    apply_nature_rc, panel_tag, save_pub_fig,
)


def stacked_signed_bar(ax, x_pos, width, vals, colors, hatches=None, labels=None, show_lbl=False):
    """Draw a cleanly stacked signed bar (positive terms stack upward, negative terms downward)."""
    pos_b, neg_b = 0.0, 0.0
    for idx, (v, col) in enumerate(zip(vals, colors)):
        hat = hatches[idx] if hatches else ""
        lbl = labels[idx] if (show_lbl and labels) else None
        if v >= 0:
            ax.bar(x_pos, v, bottom=pos_b, width=width, color=col, edgecolor="#111111", lw=0.4, hatch=hat, alpha=0.92, label=lbl, zorder=3)
            pos_b += v
        else:
            ax.bar(x_pos, v, bottom=neg_b, width=width, color=col, edgecolor="#111111", lw=0.4, hatch=hat, alpha=0.92, label=lbl, zorder=3)
            neg_b += v


def main():
    apply_nature_rc()
    exp1 = json.load(open(os.path.join(DATA_DIR, "ng95_exp1_spring_reset_and_flux_summary.json")))
    exp2 = json.load(open(os.path.join(DATA_DIR, "ng95_exp2_forcing_2x2_summary.json")))
    exp3 = pd.read_csv(os.path.join(DATA_DIR, "ng95_exp3_browning_5x5_regime_grid.csv"))
    ss_rst = pd.read_csv(os.path.join(DATA_DIR, "ng95_simstrat_spring_reset_40lakes.csv"))

    fig = plt.figure(figsize=(13.0, 9.5))
    gs = gridspec.GridSpec(2, 2, wspace=0.28, hspace=0.36, left=0.065, right=0.965, top=0.925, bottom=0.07)

    # ---- Panel a: Continuous vs. Hypolimnetic-Only (z>=z_ref) 100% Spring Reset WITH 95% Bootstrap CIs ----
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.15, y=1.06, fontsize=10.5)
    x_a = np.arange(len(REGIME_ORDER))
    bw = 0.30
    r40 = exp1["reset_by_fsed_regime"]["-40"]
    r15 = exp1["reset_by_fsed_regime"]["-15"]
    cont_40 = [r40[r]["cont_d_anox_med"] for r in REGIME_ORDER]
    rst_40  = [r40[r]["rst_d_anox_med"] for r in REGIME_ORDER]
    c_err_lo = [max(0.0, r40[r]["cont_d_anox_med"] - r40[r]["cont_d_anox_ci"][0]) for r in REGIME_ORDER]
    c_err_hi = [max(0.0, r40[r]["cont_d_anox_ci"][1] - r40[r]["cont_d_anox_med"]) for r in REGIME_ORDER]
    r_err_lo = [max(0.0, r40[r]["rst_d_anox_med"] - r40[r]["rst_d_anox_ci"][0]) for r in REGIME_ORDER]
    r_err_hi = [max(0.0, r40[r]["rst_d_anox_ci"][1] - r40[r]["rst_d_anox_med"]) for r in REGIME_ORDER]
    mis_40  = [r40[r]["misclass_010_pct"] for r in REGIME_ORDER]
    mis_40_st = [r40[r]["misclass_010_strict_pct"] for r in REGIME_ORDER]
    mis_40_in = [r40[r]["misclass_010_incl_pct"] for r in REGIME_ORDER]

    ax_a.axhline(0.0, color="#111111", lw=0.8, ls="--")
    ax_a.bar(x_a - bw / 2, cont_40, width=bw, color="#0072B2", ec="#111111", lw=0.5, label="Continuous carryover (prognostic)", zorder=3)
    ax_a.bar(x_a + bw / 2, rst_40,  width=bw, color="#E69F00", ec="#111111", lw=0.5, hatch="///", label="Forced hypolimnetic (z≥z$_{ref}$) 100% reset", zorder=3)
    ax_a.errorbar(x_a - bw / 2, cont_40, yerr=[c_err_lo, c_err_hi], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=2.5, zorder=5)
    ax_a.errorbar(x_a + bw / 2, rst_40,  yerr=[r_err_lo, r_err_hi], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=2.5, zorder=5)

    for i, r in enumerate(REGIME_ORDER):
        y_top = max(r40[r]["cont_d_anox_ci"][1], r40[r]["rst_d_anox_ci"][1], 0.0) + 1.8
        lo_m, hi_m = min(mis_40_st[i], mis_40_in[i]), max(mis_40_st[i], mis_40_in[i])
        ax_a.text(i, y_top, f"Misclass:\n{mis_40[i]:.0f}% ({lo_m:.0f}–{hi_m:.0f}%)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#222222")

    wm15 = r15["Marginal_Ice_Warm_Monomictic"]
    ss40_arc = ss_rst[(ss_rst["fsed_mmol"] == -40) & (ss_rst["regime"] == "Arctic_Subarctic_Short_Isolation")]
    ss40_tb  = ss_rst[(ss_rst["fsed_mmol"] == -40) & (ss_rst["regime"] == "Temperate_Boreal_Seasonal_Ice")]
    def _cat01(x): return np.where(x > 0.10, 1, np.where(x < -0.10, -1, 0))
    ss_mis_arc = 100.0 * float(np.mean(_cat01(ss40_arc["d_o2_min_cont"]) != _cat01(ss40_arc["d_o2_min_rst"])))
    ss_mis_tb  = 100.0 * float(np.mean(_cat01(ss40_tb["d_o2_min_cont"]) != _cat01(ss40_tb["d_o2_min_rst"])))
    fb_au = exp1["onset_fallback_audit_2016_2023"]
    ax_a.text(0.025, 0.97,
              f"Low-demand ($F_{{sed}}=-15$) Warm-Mono ($n=61$):\n"
              f"  Marg. med: {wm15['cont_d_anox_med']:+.1f}→{wm15['rst_d_anox_med']:+.1f} (bracket {wm15['rst_strict_d_anox_med']:+.1f}–{wm15['rst_incl_d_anox_med']:+.1f}); pair mean {wm15['delta_bias_anox_mean']:+.1f} d\n"
              f"  Pair med: {wm15['delta_bias_anox_med']:+.2f} [{wm15['delta_bias_anox_ci'][0]:.2f}, {wm15['delta_bias_anox_ci'][1]:.2f}] d\n"
              f"Chained Simstrat+AED2 ($F_{{sed}}=-40$, 0.000 °C rst vs plc):\n"
              f"  Arc {ss40_arc['d_o2_min_cont'].median():+.2f}→{ss40_arc['d_o2_min_rst'].median():+.2f} ({ss_mis_arc:.0f}%); TB {ss40_tb['d_o2_min_cont'].median():+.2f}→{ss40_tb['d_o2_min_rst'].median():+.2f} ({ss_mis_tb:.0f}%)\n"
              f"GeoGate parity: 0.000 °C (med |ΔO$_2$| vs prod 10$^{{-11}}$) | Fallbacks: {fb_au['warm_fallback_pct']:.1f}–{fb_au['ctrl_fallback_pct']:.1f}%",
              transform=ax_a.transAxes, ha="left", va="top", fontsize=6.2,
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", lw=0.45, alpha=0.93))
    ax_a.set_xticks(x_a); ax_a.set_xticklabels([REGIME_TINY[r] for r in REGIME_ORDER], fontsize=7.2, fontweight="bold")
    ax_a.set_ylim(-21.0, 56.0)
    ax_a.set_ylabel("Median $\\Delta$Anoxic days (+4 °C, $F_{sed}=-40$, 95% CI, d yr$^{-1}$)", fontsize=7.3)
    ax_a.set_title("Hypolimnetic-only spring 100% O$_2$ reset bias (261 lakes)", fontsize=7.8, fontweight="bold", loc="left", pad=4)
    ax_a.legend(loc="lower left", fontsize=6.4)

    # ---- Panel b: ADDITIVE REGIME MEANS — True Independent Substep Fluxes vs. Coupled Counterfactuals (Fsed=-15) ----
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.15, y=1.06, fontsize=10.5)
    fb15 = exp1["flux_by_fsed_regime"]["-15"]
    xb = np.arange(len(REGIME_ORDER))
    wb = 0.30
    ax_b.axhline(0.0, color="#111111", lw=0.85, ls="-")

    # Strict zero-red-green palette (blues, cyan, vermilion, magenta, indigo, amber, grey — ZERO green!)
    flux_cols = ["#0072B2", "#56B4E9", "#A6CEE3", "#D55E00", "#CC79A7"]
    flux_lbls = ["Stage-1 $\\Delta$O$_{2,spr}$", "Substep $F_{diff}$", "Substep $F_{conv+wind}$", "Substep $-S_{SOD}$", "Substep $-S_{resp}$"]
    cf_cols = ["#332288", "#E69F00", "#888888"]
    cf_hatches = ["", "//", "xx"]
    cf_lbls = ["CF: Warm physics only", "CF: Warm Arrhenius only", "CF: Coupled interaction"]

    for i, r in enumerate(REGIME_ORDER):
        m = fb15[r]["mean"]
        f_vals = [
            m["d_sp_inv"],
            m["ev_d_fdiff"],
            m["ev_d_fconv"] + m["ev_d_fwind"] + m["ev_d_fatm"],
            -m["ev_d_sod"],
            -m["ev_d_resp"],
        ]
        c_vals = [m["cf_coupled_phys"], m["cf_coupled_arrh"], m["cf_coupled_inter"]]
        stacked_signed_bar(ax_b, i - wb / 2 - 0.02, wb, f_vals, flux_cols, labels=flux_lbls, show_lbl=(i == 0))
        stacked_signed_bar(ax_b, i + wb / 2 + 0.02, wb, c_vals, cf_cols, hatches=cf_hatches, labels=cf_lbls, show_lbl=(i == 0))

    net_means = [fb15[r]["mean"]["d_ls_min"] for r in REGIME_ORDER]
    ax_b.scatter(xb, net_means, marker="D", s=44, edgecolor="#111111", facecolor="white", linewidths=1.35, zorder=7, label="Exact net mean $\\Delta$O$_{2,min}$")
    for i, nm in enumerate(net_means):
        ax_b.text(i, nm + (0.35 if nm >= 0 else -0.55), f"{nm:+.2f}", ha="center", va="bottom" if nm >= 0 else "top",
                  fontsize=6.6, fontweight="bold", color="#111111", zorder=8)

    ax_b.set_xticks(xb); ax_b.set_xticklabels([REGIME_TINY[r] for r in REGIME_ORDER], fontsize=7.2, fontweight="bold")
    ax_b.set_ylim(-9.8, 3.8)
    ax_b.set_ylabel("Additive regime-mean O$_2$ budget (g m$^{-2}$, $F_{sed}=-15$)", fontsize=7.3)
    ax_b.set_title("Independent substep fluxes (L) & substep-coupled counterfactuals (R)", fontsize=7.7, fontweight="bold", loc="left", pad=4)
    ax_b.text(0.025, 0.96, "Substep closure ≤ 10$^{-10}$ g m$^{-2}$; same-forcing CF control err = 0.00e+00",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=6.1, fontweight="bold", color="#154360",
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#888888", lw=0.4, alpha=0.92))
    ax_b.legend(loc="lower left", ncol=2, fontsize=6.0, columnspacing=0.6, handletextpad=0.35, frameon=True, facecolor="white", framealpha=0.92)

    # ---- Panel c: 2x2 Physical Forcing Sensitivity (Elevation Lapse Rate x MERRA-2 PRECTOTCORR) ----
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.15, y=1.06, fontsize=10.5)
    cfgs = [
        ("Raw_NoSnow",     "Raw T, No Snow\n(baseline)",    "#0072B2"),
        ("Lapse_NoSnow",   "Lapse T, No Snow",              "#56B4E9"),
        ("Raw_WithSnow",   "Raw T + MERRA-2 Snow",          "#E69F00"),
        ("Lapse_WithSnow", "Lapse T + MERRA-2 Snow",        "#7E57C2"),
    ]
    e2_15 = exp2["-15"]
    groups_c = [
        ("QTP_Himalaya", "QTP / Him.\n(4,298 m)"),
        ("High_Alpine_Long_Ice", "All Alpine\n(n=25)"),
        ("Arctic_Subarctic_Short_Isolation", "Boreal–Arc\n(n=106)"),
        ("Temperate_Boreal_Seasonal_Ice", "Temp–Bor\n(n=69)"),
        ("Marginal_Ice_Warm_Monomictic", "Warm-Mono\n(n=61)"),
    ]
    xc = np.arange(len(groups_c))
    w_c = 0.19
    ax_c.axhline(0.0, color="#111111", lw=0.75, ls="--")
    for ci, (ck, clbl, col) in enumerate(cfgs):
        vals = [e2_15[ck][g]["d_spring_o2_med"] for g, _ in groups_c]
        pos = xc + (ci - 1.5) * w_c
        ax_c.bar(pos, vals, width=w_c * 0.90, color=col, ec="#111111", lw=0.38, alpha=0.90, label=clbl)
    q_rn = e2_15["Raw_NoSnow"]["QTP_Himalaya"]
    q_rs = e2_15["Raw_WithSnow"]["QTP_Himalaya"]
    q_ls = e2_15["Lapse_WithSnow"]["QTP_Himalaya"]
    ax_c.text(0.025, 0.05,
              f"QTP CTRL ice (GeoGate-only, reanalysis PRECTOTCORR):\n"
              f"  Raw {q_rn['ctrl_ice_days_med']:.0f} d → Snow-only {q_rs['ctrl_ice_days_med']:.0f} d → Lapse+Snow {q_ls['ctrl_ice_days_med']:.0f} d\n"
              f"  QTP Stage-1: {q_rn['d_spring_o2_med']:+.2f}→{q_ls['d_spring_o2_med']:+.2f} | Net ΔO$_{{2,min}}$: {q_rn['d_o2_min_med']:+.2f}→{q_ls['d_o2_min_med']:+.2f} g m$^{{-2}}$",
              transform=ax_c.transAxes, ha="left", va="bottom", fontsize=5.4,
              bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#888888", lw=0.45, alpha=0.93))
    ax_c.set_xticks(xc); ax_c.set_xticklabels([g[1] for g in groups_c], fontsize=6.1, fontweight="bold")
    ax_c.set_ylabel("Median Stage-1 $\\Delta$O$_{2,spring}$ (g m$^{-2}$, $F_{sed}=-15$)", fontsize=6.9)
    ax_c.set_title("2×2 forcing sensitivity: elevation lapse × MERRA-2 snow (GeoGate)", fontsize=7.3, fontweight="bold", loc="left", pad=4)
    ax_c.legend(loc="upper right", ncol=2, fontsize=5.3, columnspacing=0.6)

    # ---- Panel d: 5x5 Continuous Optical Browning (kd x Fsed) Surface (Cold-Boreal & Arctic) ----
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.15, y=1.06, fontsize=10.5)
    sub_arc = exp3[exp3["regime"] == "Arctic_Subarctic_Short_Isolation"]
    kds = sorted(sub_arc["kd_m1"].unique())
    fss = sorted(sub_arc["fsed_mmol"].unique(), reverse=True)
    mat_g = np.zeros((len(fss), len(kds)))
    mat_m = np.zeros((len(fss), len(kds)))
    for ri, fv in enumerate(fss):
        for ci, kv in enumerate(kds):
            r0 = sub_arc[(sub_arc["fsed_mmol"] == fv) & (sub_arc["kd_m1"] == kv)].iloc[0]
            mat_g[ri, ci] = r0["gain_gt01_pct"]
            mat_m[ri, ci] = r0["med_d_o2_min"]
    im_d = ax_d.imshow(mat_g, cmap="cividis", vmin=18, vmax=55, aspect="auto")
    for ri in range(len(fss)):
        for ci in range(len(kds)):
            gv, mv = mat_g[ri, ci], mat_m[ri, ci]
            tc = "#111111" if gv > 38 else "white"
            ax_d.text(ci, ri, f"{gv:.0f}%\n({mv:+.2f})", ha="center", va="center", fontsize=6.0, fontweight="bold", color=tc, zorder=6)
    ax_d.annotate("", xy=(3.70, 3.55), xytext=(0.45, 1.45),
                  arrowprops=dict(arrowstyle="->", color="#D55E00", lw=2.1, ls="-"), zorder=4)
    ax_d.text(2.50, 2.50, "Hypothesized coupled DOC\nparameter-space path", color="#FFFFFF",
              fontsize=5.5, fontweight="bold", ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.15", fc="#D55E00", ec="white", lw=0.6, alpha=0.95), zorder=7)
    ax_d.set_xticks(range(len(kds))); ax_d.set_xticklabels([f"{k:.2f}" for k in kds], fontsize=6.6)
    ax_d.set_yticks(range(len(fss))); ax_d.set_yticklabels([f"{int(f)}" for f in fss], fontsize=6.6)
    ax_d.set_xlabel("Light attenuation $k_d$ (m$^{-1}$; Landsat OLI IQR 0.37–1.22)", fontsize=7.0)
    ax_d.set_ylabel("Benthic demand $F_{sed}$ (mmol O$_2$ m$^{-2}$ d$^{-1}$)", fontsize=7.0)
    ax_d.set_title("5×5 browning × demand surface (Cold-Boreal & Arctic, >+0.1 g m$^{-2}$)", fontsize=7.2, fontweight="bold", loc="left", pad=4)
    cb_d = fig.colorbar(im_d, ax=ax_d, orientation="vertical", fraction=0.048, pad=0.03)
    cb_d.set_label("Substantive gain share (%)\n(median $\\Delta$O$_{2,min}$ in parentheses)", fontsize=6.1)

    fig.suptitle("Extended Data Fig. 9 | Hypolimnetic Spring-Reset Bias, Independent Substep Fluxes, 2×2 Snow/Lapse & 5×5 Browning",
                 fontsize=9.0, fontweight="bold", y=0.982)
    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig9_Reset_Flux_SnowLapse_Browning"))


if __name__ == "__main__":
    main()
