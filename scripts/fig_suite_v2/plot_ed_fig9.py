#!/usr/bin/env python3
"""v6 Nature Water Extended Data Figure 9: Complete Structural Audit —
Exp 1 (3-Mode Spring Reset Artificial O2 Injection across strict/blended/inclusive),
Simstrat 40-Basin 9-Column Chained Placebo-Controlled Cross-Check,
Exp 2 (2x2 Snow x Elevation Lapse), and Exp 3 (5x5 Optical Browning x Benthic Demand Surface across 397 Basins)!

Colorblind-safe Okabe-Ito palette + guaranteed >= 5.8 pt embedded print typography!
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, REGIME_ORDER, REGIME_TINY, REGIME_COLORS, CMAP_DIV_O2,
    apply_nature_rc, panel_tag, save_pub_fig
)

def main():
    FIG_W = 13.4
    apply_nature_rc(fig_w=FIG_W)

    rst = pd.read_csv(os.path.join(DATA_DIR, "v6_exp1_spring_reset_3modes_400basins.csv"))
    ss_rst = pd.read_csv(os.path.join(DATA_DIR, "v6_simstrat_spring_reset_40basins.csv"))
    f2x2 = pd.read_csv(os.path.join(DATA_DIR, "v6_exp2_forcing_2x2_400basins.csv"))
    br5 = pd.read_csv(os.path.join(DATA_DIR, "v6_exp3_browning_5x5_400basins.csv"))

    fig = plt.figure(figsize=(FIG_W, 10.2))
    gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.35, left=0.07, right=0.97, top=0.93, bottom=0.08)

    # Panel a: Artificial O2 Injection (g m-2 yr-1) Across ALL 3 Reset Modes (Warm minus CTRL)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.14, y=1.06)
    ax_a.set_title("Artificial spring O$_2$ injected (ΔWarm − CTRL, $F_{sed}=-40$)", loc="left", pad=8)

    r40 = rst[rst["fsed_mmol"] == -40.0]
    x_r = np.arange(len(REGIME_ORDER)); w = 0.25
    for mi, (mn, col, lbl) in enumerate([("strict", "#56B4E9", "Strict (top ≥ $z_{ref}$)"), ("blended", "#0072B2", "Blended (exact frac.)"), ("inclusive", "#D55E00", "Inclusive (bot > $z_{ref}$)") ]):
        vals = [float((r40.loc[r40["regime"] == r, f"art_o2_hyp_warm_{mn}"] - r40.loc[r40["regime"] == r, f"art_o2_hyp_ctrl_{mn}"]).median()) for r in REGIME_ORDER]
        ax_a.bar(x_r + (mi - 1) * w, vals, width=w, color=col, edgecolor="#111111", lw=0.6, label=lbl)
    ax_a.axhline(0, color="#333333", lw=0.9)
    ax_a.set_xticks(x_r); ax_a.set_xticklabels([REGIME_TINY[r] for r in REGIME_ORDER])
    ax_a.set_ylabel("ΔArtificial hypolimnetic O$_2$ (g m$^{-2}$ yr$^{-1}$)")
    ax_a.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    # Panel b: Simstrat 40-Basin 9-Col Chained Placebo-Controlled Cross-Check
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.14, y=1.06)
    ax_b.set_title("Simstrat+AED2 40-basin placebo-controlled reset (0.000 °C ΔT)", loc="left", pad=8)

    s40 = ss_rst[ss_rst["fsed_mmol"] == -40.0]
    w2 = 0.34
    pl_m = [float(s40.loc[s40["regime"] == r, "d_anox_placebo"].median()) for r in REGIME_ORDER]
    rs_m = [float(s40.loc[s40["regime"] == r, "d_anox_reset"].median()) for r in REGIME_ORDER]
    ax_b.bar(x_r - w2 / 2, pl_m, width=w2, color="#0072B2", edgecolor="#111111", lw=0.7, label="Chained placebo (continuous O$_2$)")
    ax_b.bar(x_r + w2 / 2, rs_m, width=w2, color="#D55E00", edgecolor="#111111", lw=0.7, label="Chained 100% spring O$_2$ reset")
    ax_b.axhline(0, color="#333333", lw=0.9)
    ax_b.set_xticks(x_r); ax_b.set_xticklabels([REGIME_TINY[r] for r in REGIME_ORDER])
    ax_b.set_ylim(-6, 52)
    ax_b.set_ylabel("Simstrat median ΔAnoxia (d yr$^{-1}$)")
    ax_b.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_b.text(0.03, 0.72, f"max |ΔT(reset−placebo)| = {ss_rst['max_abs_dT_rst_vs_placebo_C'].max():.2e} °C\n(Exact 9-col thermal parity)",
              transform=ax_b.transAxes, ha="left", va="top", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#0072B2", lw=0.8))
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    # Panel c: Exp 2 (2x2 Snow x Elevation Lapse Sensitivity across all 397 basins)
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.14, y=1.06)
    ax_c.set_title("Exp 2: 2×2 Snow-on-ice × Elevation lapse ($F_{sed}=-40$, N=397)", loc="left", pad=8)

    f40 = f2x2[f2x2["fsed_mmol"] == -40.0]
    w4 = 0.19
    for ci, (sn, lp, col, lbl) in enumerate([
        (0, 0, "#0072B2", "Base (no snow, no lapse)"),
        (1, 0, "#56B4E9", "+Snow-on-ice"),
        (0, 1, "#E69F00", "+Elevation lapse"),
        (1, 1, "#D55E00", "+Snow + Lapse"),
    ]):
        sub = f40[(f40["use_snow"] == sn) & (f40["use_lapse"] == lp)]
        vals = [float(sub.loc[sub["regime"] == r, "d_anox"].median()) for r in REGIME_ORDER]
        ax_c.bar(x_r + (ci - 1.5) * w4, vals, width=w4, color=col, edgecolor="#111111", lw=0.5, label=lbl)
    ax_c.axhline(0, color="#333333", lw=0.9)
    ax_c.set_xticks(x_r); ax_c.set_xticklabels([REGIME_TINY[r] for r in REGIME_ORDER])
    ax_c.set_ylim(-15, 22)
    ax_c.set_ylabel("Median ΔAnoxia (d yr$^{-1}$)")
    ax_c.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB", ncol=2, columnspacing=0.6)

    # Panel d: Exp 3 — 5x5 Optical Browning (kd) x Benthic Demand (Fsed) % Substantive O2 Gain (Boreal-Arctic!)
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.14, y=1.06)
    ax_d.set_title("Exp 3: 5×5 $k_d$ × $F_{sed}$ browning (Boreal–Arctic % O$_2$ gain > +0.1)", loc="left", pad=8)

    bt = br5[br5["regime"] == "Arctic_Subarctic_Short_Isolation"].copy()
    bt["is_gain"] = (bt["d_o2_min"] > 0.10).astype(float) * 100.0
    piv_b = bt.pivot_table(index="kd_m1", columns="fsed_mmol", values="is_gain", aggfunc="mean")
    piv_b = piv_b.sort_index(ascending=True)
    cols_ord = sorted(piv_b.columns, reverse=True)  # -15 -> -80 left to right
    mat = piv_b[cols_ord].to_numpy(float)
    im = ax_d.imshow(mat, cmap="cividis", vmin=10.0, vmax=45.0, aspect="auto")
    for ii in range(mat.shape[0]):
        for jj in range(mat.shape[1]):
            v = mat[ii, jj]
            tcol = "#111111" if v >= 28.0 else "white"
            ax_d.text(jj, ii, f"{v:.1f}%", ha="center", va="center", fontweight="bold", color=tcol)
    ax_d.set_xticks(range(len(cols_ord))); ax_d.set_xticklabels([f"{int(c)}" for c in cols_ord])
    ax_d.set_yticks(range(len(piv_b.index))); ax_d.set_yticklabels([f"{k:.2f}" for k in piv_b.index])
    ax_d.set_xlabel("Benthic demand $F_{sed}$ (mmol O$_2$ m$^{-2}$ d$^{-1}$)")
    ax_d.set_ylabel("Light attenuation $k_d$ (m$^{-1}$)")
    cb = fig.colorbar(im, ax=ax_d, pad=0.03, fraction=0.05)
    cb.set_label("Substantive O$_2$ gain > +0.10 g m$^{-2}$ (%)")

    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig9_Reset_Flux_SnowLapse_Browning"), dpi=350, min_print_pt=5.8)

if __name__ == "__main__":
    main()
