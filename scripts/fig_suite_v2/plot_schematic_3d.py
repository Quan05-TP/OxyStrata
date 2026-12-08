#!/usr/bin/env python3
"""Composite a Nature Reviews Earth & Environment / Nature Geoscience style 3D isometric
conceptual schematic figure from the 3 clean generated cutaway illustrations (a, b, c)
with razor-sharp vector Arial typography, physical equations, and bottom legend strip.
"""
import os, sys, shutil
import numpy as np
from PIL import Image
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import ROOT, WORK_DATA, OUT_MAIN, apply_nature_rc, save_pub_fig

ART_DIR = r"C:\Users\35051\.gemini\antigravity\brain\16d5a6f0-e674-42cb-b3c5-5df15f2eb8e3"
ART_A = os.path.join(ART_DIR, "schematic_panel_a_art_1796734483279.jpg")
ART_B = os.path.join(ART_DIR, "schematic_panel_b_art_1796734473240.jpg")
ART_C = os.path.join(ART_DIR, "schematic_panel_c_art_clean_1796734513482.jpg")


def trim_white_margins(img_arr, thresh=248, pad=4):
    """Trim outer near-white margins tightly around the isometric block."""
    mask = np.any(img_arr < thresh, axis=2)
    ys = np.where(mask.any(axis=1))[0]
    xs = np.where(mask.any(axis=0))[0]
    y0 = max(0, ys[0] - pad); y1 = min(img_arr.shape[0], ys[-1] + pad)
    x0 = max(0, xs[0] - pad); x1 = min(img_arr.shape[1], xs[-1] + pad)
    return img_arr[y0:y1, x0:x1]


def pill(ax, x, y, txt, fc="white", ec="#333333", tc="#111111", fs=6.8, bold=True, ha="center", va="center", alpha=0.92, lw=0.55):
    ax.text(
        x, y, txt, transform=ax.transAxes, ha=ha, va=va,
        fontsize=fs, fontweight="bold" if bold else "normal", color=tc,
        bbox=dict(boxstyle="round,pad=0.22", fc=fc, ec=ec, lw=lw, alpha=alpha),
        zorder=10,
    )


def main():
    apply_nature_rc()
    # Archive clean PNG copies of raw artwork into workspace scratch
    for src, name in [(ART_A, "schematic_panel_a_art.png"), (ART_B, "schematic_panel_b_art.png"), (ART_C, "schematic_panel_c_art.png")]:
        Image.open(src).save(os.path.join(WORK_DATA, name))

    im_a_raw = np.asarray(Image.open(ART_A).convert("RGB"))
    im_a = trim_white_margins(im_a_raw, thresh=247, pad=8)
    im_b = np.asarray(Image.open(ART_B).convert("RGB"))
    im_c = np.asarray(Image.open(ART_C).convert("RGB"))

    fig = plt.figure(figsize=(13.2, 6.9))
    # Layout directly mirrors Nature Reviews Earth & Environment reference Fig. 2 top:
    # Left = large Panel a (64% width), Right = stacked Panel b (top) + Panel c (bottom), Bottom = legend strip!
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.82, 1.0], height_ratios=[1.0, 1.0],
                           wspace=0.075, hspace=0.24, left=0.025, right=0.985, top=0.935, bottom=0.105)

    # ================= PANEL A: UNIFIED 3D ISOMETRIC THREE-REGIME CUTAWAY =================
    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.imshow(im_a, aspect="auto")
    ax_a.set_xticks([]); ax_a.set_yticks([])
    for sp in ax_a.spines.values():
        sp.set_visible(False)

    ax_a.text(0.0, 1.025, "a", transform=ax_a.transAxes, fontsize=11.5, fontweight="bold", va="bottom", ha="left", color="#111111")
    ax_a.text(0.028, 1.025, "Global two-stage seasonal gate across lake climate regimes (+4 °C winter–spring warming)",
              transform=ax_a.transAxes, fontsize=8.8, fontweight="bold", va="bottom", ha="left", color="#111111")

    # Top sky regime headers (positioned cleanly in the upper pale sky of each third!)
    pill(ax_a, 0.19, 0.945, "1. Arctic & High-Alpine (Long ice)", fc="#EBF6FC", ec="#1B7898", tc="#0F4C63", fs=7.1)
    pill(ax_a, 0.495, 0.945, "2. Temperate–Boreal (Two-stage tension)", fc="#FDF5EA", ec="#C96B1B", tc="#7D3E08", fs=7.1)
    pill(ax_a, 0.805, 0.945, "3. Marginal-Ice / Warm-Monomictic", fc="#FCECEB", ec="#B8332A", tc="#7A1812", fs=7.1)

    # Align vertical dashed regime dividers to exact sky seams in Panel a artwork
    ax_a.plot([0.352, 0.352], [0.64, 0.985], transform=ax_a.transAxes, color="#777777", lw=0.6, ls="--", alpha=0.50)
    ax_a.plot([0.638, 0.638], [0.64, 0.985], transform=ax_a.transAxes, color="#777777", lw=0.6, ls="--", alpha=0.50)

    # Clean floating scientific annotations in open sky/water regions of Panel a
    # -- Left third (Arctic/Alpine) --
    ax_a.text(0.195, 0.668, "Earlier ice-off\n(−18 to −33 d)", transform=ax_a.transAxes, ha="center", va="bottom",
              fontsize=6.4, fontweight="bold", color="#0C4A6E",
              bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#64A8D1", lw=0.5, alpha=0.90))
    ax_a.text(0.228, 0.330, "Stage 1: Deep\nspring O$_2$\nventilation\n($\\Delta$O$_{2,spr} > 0$)",
              transform=ax_a.transAxes, ha="center", va="center", fontsize=5.9, fontweight="bold", color="#072F4F",
              bbox=dict(boxstyle="round,pad=0.16", fc="#EFF8FD", ec="#2B7BBA", lw=0.5, alpha=0.90))
    pill(ax_a, 0.28, 0.068, "NET O$_2$ GAIN (68–80% clear)", fc="#1B7898", ec="none", tc="white", fs=6.2, alpha=0.96)

    # -- Middle third (Temperate-Boreal) --
    ax_a.text(0.495, 0.815, "Earlier stratification\n& deep heat injection ($\\Delta Q_h > 0$)",
              transform=ax_a.transAxes, ha="center", va="center", fontsize=6.3, color="#5C2D0C",
              bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#D99B66", lw=0.45, alpha=0.88))
    ax_a.text(0.545, 0.450, "Stage 1 vs. Stage 2\n($\\Delta$O$_{2,spring} - \\Delta$Drawdown)",
              transform=ax_a.transAxes, ha="center", va="center", fontsize=6.0, fontweight="bold", color="#222222",
              bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#888888", lw=0.45, alpha=0.90))
    ax_a.text(0.495, 0.190, "Benthic demand ($F_{sed}$)", transform=ax_a.transAxes, ha="center", va="top",
              fontsize=6.1, fontweight="bold", color="#8B1A1A",
              bbox=dict(boxstyle="round,pad=0.12", fc="#FFF7F5", ec="none", alpha=0.88))
    pill(ax_a, 0.50, 0.068, "SIGN FLIP BY $F_{sed}$ & $k_d$", fc="#C96B1B", ec="none", tc="white", fs=6.2, alpha=0.96)

    # -- Right third (Warm-Monomictic) --
    ax_a.text(0.80, 0.775, "No ice gate · Warm winter air",
              transform=ax_a.transAxes, ha="center", va="center", fontsize=6.4, fontweight="bold", color="#8B1A1A",
              bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#D97B72", lw=0.45, alpha=0.90))
    ax_a.text(0.825, 0.515, "Incomplete winter\nconvective overturn\n($\\Delta$O$_{2,spring} < 0$)",
              transform=ax_a.transAxes, ha="center", va="center", fontsize=6.0, fontweight="bold", color="#7A1410",
              bbox=dict(boxstyle="round,pad=0.15", fc="#FFF4F2", ec="#C94A3D", lw=0.5, alpha=0.92))
    ax_a.text(0.735, 0.245, "Compounding\ndeep hypoxia", transform=ax_a.transAxes, ha="center", va="center",
              fontsize=6.1, fontweight="bold", color="white")
    pill(ax_a, 0.72, 0.068, "NET O$_2$ LOSS (79–87%)", fc="#B8332A", ec="none", tc="white", fs=6.2, alpha=0.96)

    # Latitudinal gradient bar directly underneath Panel a (in figure coords via ax_a transAxes y=-0.045!)
    ax_a.annotate("", xy=(0.96, -0.042), xytext=(0.04, -0.042), xycoords="axes fraction",
                  arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.05), annotation_clip=False)
    ax_a.text(0.50, -0.042, "  High Latitude / High Elevation  ←  Decreasing Ice Duration & Rising $T_{win}$  →  Mid-Latitude / Ice-Free  ",
              transform=ax_a.transAxes, ha="center", va="center", fontsize=6.5, fontweight="bold", color="#222222",
              bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="none"), clip_on=False)

    # ================= PANEL B (TOP-RIGHT): ACUTE 5-D SUMMER HEATWAVE THERMOCLINE DIODE =================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.imshow(im_b, aspect="auto")
    ax_b.set_xticks([]); ax_b.set_yticks([])
    for sp in ax_b.spines.values():
        sp.set_edgecolor("#CCCCCC"); sp.set_linewidth(0.6)

    ax_b.text(0.0, 1.035, "b", transform=ax_b.transAxes, fontsize=11.5, fontweight="bold", va="bottom", ha="left", color="#111111")
    ax_b.text(0.055, 1.035, "Acute 5-d summer heatwave diode",
              transform=ax_b.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left", color="#111111")

    ax_b.text(0.04, 0.94, "+6 °C 5-d atmospheric\nheatwave pulse", transform=ax_b.transAxes,
              ha="left", va="top", fontsize=6.4, fontweight="bold", color="#9E1B1B")
    ax_b.text(0.96, 0.94, "Epilimnion warms\n$\\Delta T_{surf} \\approx +2\\text{ to }+5\\,^\\circ$C",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=6.3, fontweight="bold", color="#9E1B1B")
    pill(ax_b, 0.50, 0.415, "Thermocline Diode (high $N^2$ blocks mixing)", fc="#FFF4F2", ec="#B8332A", tc="#7A0C0C", fs=6.2, lw=0.65)
    ax_b.text(0.50, 0.145, "Shielded hypolimnion: $\\Delta T_{bot} \\approx 0.0\\,^\\circ$C · $\\Delta$DO$_{bot} \\approx 0.00$ mg L$^{-1}$",
              transform=ax_b.transAxes, ha="center", va="center", fontsize=6.0, fontweight="bold", color="white",
              bbox=dict(boxstyle="round,pad=0.16", fc="#143D66", ec="none", alpha=0.86))

    # ================= PANEL C (BOTTOM-RIGHT): OPTICAL BROWNING & BENTHIC DEMAND SIGN FLIP =================
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.imshow(im_c, aspect="auto")
    ax_c.set_xticks([]); ax_c.set_yticks([])
    for sp in ax_c.spines.values():
        sp.set_edgecolor("#CCCCCC"); sp.set_linewidth(0.6)

    ax_c.text(0.0, 1.035, "c", transform=ax_c.transAxes, fontsize=11.5, fontweight="bold", va="bottom", ha="left", color="#111111")
    ax_c.text(0.055, 1.035, "Optical browning ($k_d$) & benthic demand ($F_{sed}$)",
              transform=ax_c.transAxes, fontsize=8.4, fontweight="bold", va="bottom", ha="left", color="#111111")

    pill(ax_c, 0.24, 0.92, "Clear ($k_d=0.25$ m$^{-1}$)", fc="#EBF6FC", ec="#1B7898", tc="#0F4C63", fs=6.2)
    pill(ax_c, 0.76, 0.92, "Brown ($k_d=1.50$ m$^{-1}$)", fc="#FDF3E3", ec="#9C6114", tc="#663C08", fs=6.2)

    ax_c.text(0.04, 0.54, "Deep light\npenetration\n& deep $z_{th}$", transform=ax_c.transAxes,
              ha="left", va="center", fontsize=5.9, fontweight="bold", color="#0D4F8B",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.80))
    ax_c.text(0.96, 0.52, "Shallow light trap\n→ shoaled $z_{th}$", transform=ax_c.transAxes,
              ha="right", va="center", fontsize=5.9, fontweight="bold", color="#663C08",
              bbox=dict(boxstyle="round,pad=0.14", fc="#FFF9EF", ec="none", alpha=0.84))
    ax_c.text(0.25, 0.14, "Ventilation wins\n(Arctic: 68–80% gain)", transform=ax_c.transAxes,
              ha="center", va="center", fontsize=5.8, fontweight="bold", color="#08306B",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#2B7BBA", lw=0.45, alpha=0.88))
    ax_c.text(0.75, 0.14, "High $|F_{sed}|$ & browning\nflip sign (→ 41–59%)", transform=ax_c.transAxes,
              ha="center", va="center", fontsize=5.8, fontweight="bold", color="white",
              bbox=dict(boxstyle="round,pad=0.14", fc="#7A1812", ec="none", alpha=0.86))

    # ================= BOTTOM LEGEND BAR (Nature Reviews Earth & Environment Reference Style!) =================
    leg_ax = fig.add_axes([0.06, 0.012, 0.88, 0.042])
    leg_ax.axis("off")
    leg_handles = [
        Patch(facecolor="#DDF2FD", edgecolor="#2B7BBA", lw=0.7, label="Retreating lake ice"),
        Patch(facecolor="#2B7BBA", edgecolor="#0D4F8B", lw=0.7, label="Stage-1 spring O$_2$ ventilation"),
        Patch(facecolor="#F6B382", edgecolor="#C96B1B", lw=0.7, label="Warmed / browned epilimnion"),
        Patch(facecolor="#D94E3E", edgecolor="#8B1A1A", lw=0.7, label="Thermocline diode / heatwave"),
        Patch(facecolor="#8F2D3A", edgecolor="#5A141E", lw=0.7, label="Hypoxic deep water & benthic $F_{sed}$"),
    ]
    leg_ax.legend(handles=leg_handles, loc="center", ncol=5, frameon=True,
                  facecolor="#FAFAFA", edgecolor="#CCCCCC", framealpha=1.0,
                  fontsize=6.8, columnspacing=1.2, handlelength=1.25, handletextpad=0.45)

    out_base = os.path.join(OUT_MAIN, "Schematic_3D_NatureReviews_Preview")
    save_pub_fig(fig, out_base, dpi=350)
    # Also copy into artifact preview dir so user can view inline immediately!
    dst_prev = os.path.join(ART_DIR, "suite_v2_preview", "Schematic_3D_NatureReviews_Preview.png")
    shutil.copy2(out_base + ".png", dst_prev)
    print(f"  [STAGED] {dst_prev}", flush=True)


if __name__ == "__main__":
    main()
