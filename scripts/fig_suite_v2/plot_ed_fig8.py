#!/usr/bin/env python3
"""Extended Data Figure 8: Winter freeze-threshold transition, two-stage seasonal oxygen phase plane,
basin-depth scaling, and double-precision conservation and thermal-parity verification (n = 397).
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, REGIME_ORDER, REGIME_TINY, REGIME_COLORS,
    apply_nature_rc, panel_tag, save_pub_fig
)

def main():
    FIG_W = 13.0
    apply_nature_rc(fig_w=FIG_W)

    coh = pd.read_csv(os.path.join(DATA_DIR, "v6_cohort_final_weather.csv"))
    gg = pd.read_csv(os.path.join(DATA_DIR, "v6_geogate_400basins_annual.csv"))
    gm = json.loads(open(os.path.join(DATA_DIR, "v6_geogate_master_summary.json"), encoding="utf-8").read())

    sc = gg[(gg["scenario"] == "CTRL") & (gg["fsed_mmol"] == -15.0)].groupby("lake_id")[["ls_o2_inv_min", "spr_o2_inv_max", "anox1_days"]].mean()
    sw = gg[(gg["scenario"] == "WINT_WARM_4C") & (gg["fsed_mmol"] == -15.0)].groupby("lake_id")[["ls_o2_inv_min", "spr_o2_inv_max", "anox1_days"]].mean()
    df = (sw - sc).reset_index().merge(coh, on="lake_id")
    df["d_drawdown"] = df["spr_o2_inv_max"] - df["ls_o2_inv_min"]

    fig = plt.figure(figsize=(FIG_W, 9.4))
    gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.30, left=0.07, right=0.98, top=0.93, bottom=0.08)

    # Panel a: Winter Air T vs ΔLate-Summer Hypolimnetic O2 (bipolar transition across 0 C freeze-gate!)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.14, y=1.06)
    ax_a.set_title("Bipolar transition across winter freeze threshold (N = 397)", loc="left", pad=8)

    for reg in REGIME_ORDER:
        sub = df[df["regime"] == reg]
        ax_a.scatter(sub["t_wint_C"], sub["ls_o2_inv_min"], s=24, c=REGIME_COLORS[reg], alpha=0.80,
                     edgecolors="#1A1A1A", lw=0.35, label=REGIME_TINY[reg])
    ax_a.axhline(0, color="#333333", lw=0.9, ls="--"); ax_a.axvline(0, color="#555555", lw=0.9, ls=":")
    ax_a.set_xlabel("Baseline winter air temperature $T_{win}$ (°C)")
    ax_a.set_ylabel("ΔLate-summer hypolimnetic O$_2$ (g m$^{-2}$)")
    ax_a.set_ylim(-20, 18)
    ax_a.grid(ls=":", color="#CCCCCC", alpha=0.8)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#BBBBBB", ncol=2, columnspacing=0.6)

    # Panel b: Two-Stage Phase Plane — Stage 1 ΔSpring O2 vs Stage 2 ΔSummer Drawdown!
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.14, y=1.06)
    ax_b.set_title("Two-stage phase plane: ΔSpring O$_2$ vs. ΔSummer drawdown", loc="left", pad=8)

    for reg in REGIME_ORDER:
        sub = df[df["regime"] == reg]
        ax_b.scatter(sub["spr_o2_inv_max"], sub["d_drawdown"], s=24, c=REGIME_COLORS[reg], alpha=0.80,
                     edgecolors="#1A1A1A", lw=0.35, label=REGIME_TINY[reg])
    lim = 18.0
    ax_b.plot([-lim, lim], [-lim, lim], color="#111111", lw=1.2, ls="--", label="Net ΔO$_2$ = 0 line")
    ax_b.axhline(0, color="#666666", lw=0.7, ls=":"); ax_b.axvline(0, color="#666666", lw=0.7, ls=":")
    ax_b.set_xlim(-lim, lim); ax_b.set_ylim(-lim, lim)
    ax_b.set_xlabel("Stage 1: ΔSpring max O$_2$ inventory (g m$^{-2}$)")
    ax_b.set_ylabel("Stage 2: ΔSummer O$_2$ drawdown (g m$^{-2}$)")
    ax_b.text(0.96, 0.06, "Below 1:1 line:\nNet O$_2$ GAIN", transform=ax_b.transAxes, ha="right", va="bottom", fontweight="bold", color="#0072B2")
    ax_b.text(0.04, 0.94, "Above 1:1 line:\nNet O$_2$ LOSS", transform=ax_b.transAxes, ha="left", va="top", fontweight="bold", color="#D55E00")
    ax_b.grid(ls=":", color="#CCCCCC", alpha=0.8)

    # Panel c: Basin Depth (H) Scaling of ΔO2 Across Regimes
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.14, y=1.06)
    ax_c.set_title("Morphometric depth scaling of bipolar O$_2$ response", loc="left", pad=8)

    for reg in REGIME_ORDER:
        sub = df[df["regime"] == reg]
        ax_c.scatter(sub["H"], sub["ls_o2_inv_min"], s=24, c=REGIME_COLORS[reg], alpha=0.80,
                     edgecolors="#1A1A1A", lw=0.35, label=REGIME_TINY[reg])
    ax_c.set_xscale("log")
    ax_c.axhline(0, color="#333333", lw=0.9, ls="--")
    ax_c.set_xlabel("Maximum basin depth $H$ (m, log scale)")
    ax_c.set_ylabel("ΔLate-summer hypolimnetic O$_2$ (g m$^{-2}$)")
    ax_c.set_ylim(-20, 18)
    ax_c.grid(ls=":", color="#CCCCCC", alpha=0.8)

    # Panel d: FP64 Machine-Precision Conservation & Zero-Parity Audit Card
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.14, y=1.06)
    ax_d.set_title("Numerical conservation & thermal-parity verification", loc="left", pad=8)

    checks = [
        ("Enthalpy closure\n(MJ m$^{-2}$)", gm["max_enthalpy_closure_resid_mjm2"], 1e-6),
        ("O$_2$ mass closure\n(g m$^{-2}$)", gm["max_o2_closure_resid_gm2"], 1e-7),
        ("Control parity ΔT\n(°C)", gm["same_forcing_control_max_dT_C"], 1e-12),
        ("Control parity ΔO$_2$\n(mg L$^{-1}$)", gm["same_forcing_control_max_dO2_mgL"], 1e-12),
        ("Reset parity ΔT\n(°C)", gm["reset_max_thermal_diff_C"], 1e-12),
    ]
    yc = np.arange(len(checks))
    vals_log = [-np.log10(max(c[1], 1e-16)) for c in checks]
    thrs_log = [-np.log10(c[2]) for c in checks]
    ax_d.barh(yc, vals_log, height=0.52, color="#0072B2", edgecolor="#111111", lw=0.7, label="Achieved (−log$_{10}$ residual)")
    ax_d.scatter(thrs_log, yc, s=64, marker="D", c="#D55E00", edgecolors="#111111", lw=0.7, zorder=6, label="Strict pass threshold")
    def _fmt_sci(v):
        if v == 0.0:
            return "0 (exact; shown at 16)"
        s = f"{v:.1e}"
        m_s, e_s = s.split("e")
        return f"${m_s} \\times 10^{{{int(e_s)}}}$"

    for i, (lbl, rv, _) in enumerate(checks):
        ax_d.text(vals_log[i] + 0.3, i, _fmt_sci(rv), va="center", ha="left", fontweight="bold")
    ax_d.set_yticks(yc); ax_d.set_yticklabels([c[0] for c in checks])
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 23.8)
    ax_d.set_xlabel("−log$_{10}$ |max residual| (zero residuals plotted at 16)")
    ax_d.grid(axis="x", ls=":", color="#CCCCCC", alpha=0.8)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig8_PhasePlane_Convergence_Closure_Audit"), dpi=350, min_print_pt=5.8)

if __name__ == "__main__":
    main()
