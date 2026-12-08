#!/usr/bin/env python3
"""Upgraded Main Figure 1:
  - Top (a-c): Nature Reviews Earth & Environment style 3D isometric cutaway schematic
    with crisp BORDERLESS black sans-serif labels (zero boxes, minimal essential text only).
  - Bottom (d-f): Global 261-Lake Audited Benchmark Robinson Map, Latitudinal Profile,
    Macro-Regional Regime Allocation & Climate-Morphometry Coverage.
Also exports standalone borderless 3D schematic (Schematic_3D_NatureReviews_Clean.{png,pdf}).
"""
import os, sys
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, WORK_DATA, OUT_MAIN, REGIME_ORDER, REGIME_TINY, REGIME_COLORS,
    apply_nature_rc, panel_tag, style_robinson_ax, save_pub_fig,
)

ART_A = os.path.join(WORK_DATA, "schematic_panel_a_art.png")
ART_B = os.path.join(WORK_DATA, "schematic_panel_b_art.png")
ART_C = os.path.join(WORK_DATA, "schematic_panel_c_art.png")


def trim_white_margins(img_arr, thresh=247, pad=6):
    mask = np.any(img_arr < thresh, axis=2)
    ys = np.where(mask.any(axis=1))[0]
    xs = np.where(mask.any(axis=0))[0]
    y0 = max(0, ys[0] - pad); y1 = min(img_arr.shape[0], ys[-1] + pad)
    x0 = max(0, xs[0] - pad); x1 = min(img_arr.shape[1], xs[-1] + pad)
    return img_arr[y0:y1, x0:x1]


def txt_clean(ax, x, y, s, fs=7.2, bold=False, color="#111111", ha="center", va="center"):
    """Pure borderless Nature Reviews style typography — NO boxes, NO borders."""
    ax.text(
        x, y, s, transform=ax.transAxes, ha=ha, va=va,
        fontsize=fs, fontweight="bold" if bold else "normal",
        color=color, zorder=10, linespacing=1.18,
    )


def draw_3d_schematic_panels(fig, gs_parent, im_a, im_b, im_c, fs_scale=1.0):
    """Draw borderless Nature Reviews style 3D cutaway panels (a, b, c) into gs_parent."""
    gs = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_parent,
        width_ratios=[1.82, 1.0], height_ratios=[1.0, 1.0],
        wspace=0.075, hspace=0.22,
    )

    # ---- Panel a: Global three-regime isometric cutaway ----
    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.imshow(im_a, aspect="auto")
    ax_a.set_xticks([]); ax_a.set_yticks([])
    for sp in ax_a.spines.values():
        sp.set_visible(False)

    ax_a.text(0.0, 1.022, "a", transform=ax_a.transAxes, fontsize=11.5 * fs_scale, fontweight="bold", va="bottom", ha="left", color="#111111")
    ax_a.text(0.032, 1.022, "Two-stage seasonal gate across lake climate regimes (+4 °C winter–spring warming)",
              transform=ax_a.transAxes, fontsize=8.8 * fs_scale, fontweight="bold", va="bottom", ha="left", color="#111111")

    # Faint vertical regime boundary seams in upper sky only
    ax_a.plot([0.352, 0.352], [0.64, 0.985], transform=ax_a.transAxes, color="#666666", lw=0.6, ls="--", alpha=0.50)
    ax_a.plot([0.638, 0.638], [0.64, 0.985], transform=ax_a.transAxes, color="#666666", lw=0.6, ls="--", alpha=0.50)

    # Borderless crisp black regime titles in pale upper sky
    txt_clean(ax_a, 0.19, 0.942, "Cold-Boreal, Arctic\n& High-Alpine", fs=7.3 * fs_scale, bold=True)
    txt_clean(ax_a, 0.495, 0.942, "Temperate–Boreal", fs=7.6 * fs_scale, bold=True)
    txt_clean(ax_a, 0.80, 0.942, "Warm-Monomictic", fs=7.6 * fs_scale, bold=True)

    # Minimal essential physical labels — pure black, ZERO boxes!
    # Left third
    txt_clean(ax_a, 0.19, 0.675, "Earlier ice-off", fs=6.9 * fs_scale, bold=False)
    txt_clean(ax_a, 0.228, 0.345, "Stage 1\nSpring O$_2$\nventilation", fs=6.6 * fs_scale, bold=True)
    txt_clean(ax_a, 0.275, 0.068, "Spring gain (84–89%)\nConditional net gain", fs=6.2 * fs_scale, bold=True, color="#FFFFFF")

    # Middle third
    txt_clean(ax_a, 0.495, 0.840, "Earlier stratification\n& deep heat ($\\Delta Q_h > 0$)", fs=6.7 * fs_scale, bold=False)
    txt_clean(ax_a, 0.545, 0.455, "Stage 1 vs. Stage 2\n($\\Delta$O$_{2,spr} - \\Delta$Drawdown)", fs=6.5 * fs_scale, bold=False)
    txt_clean(ax_a, 0.495, 0.175, "Benthic demand ($F_{sed}$)", fs=6.5 * fs_scale, bold=False)
    txt_clean(ax_a, 0.50, 0.068, "Crossover by $F_{sed}$ & $k_d$", fs=6.5 * fs_scale, bold=True, color="#FFFFFF")

    # Right third
    txt_clean(ax_a, 0.80, 0.835, "Ice-free · Warm winter", fs=6.8 * fs_scale, bold=False)
    txt_clean(ax_a, 0.825, 0.515, "Incomplete\nwinter overturn\n($\\Delta$O$_{2,spr} < 0$)", fs=6.5 * fs_scale, bold=False)
    txt_clean(ax_a, 0.735, 0.245, "Deep hypoxia", fs=6.6 * fs_scale, bold=True, color="#FFFFFF")
    txt_clean(ax_a, 0.725, 0.068, "Spring loss (95–98%)\nNet loss (77–89% @ −15)", fs=6.1 * fs_scale, bold=True, color="#FFFFFF")

    # Clean latitudinal axis underneath Panel a
    ax_a.annotate("", xy=(0.96, -0.042), xytext=(0.04, -0.042), xycoords="axes fraction",
                  arrowprops=dict(arrowstyle="<->", color="#222222", lw=0.95), annotation_clip=False)
    ax_a.text(0.50, -0.042, "  High latitude / elevation  ←  Decreasing ice duration & rising $T_{win}$  →  Mid-latitude / ice-free  ",
              transform=ax_a.transAxes, ha="center", va="center", fontsize=6.6 * fs_scale, color="#111111",
              bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="none"), clip_on=False)

    # ---- Panel b: Acute 5-d summer heatwave thermocline diode ----
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.imshow(im_b, aspect="auto")
    ax_b.set_xticks([]); ax_b.set_yticks([])
    for sp in ax_b.spines.values():
        sp.set_visible(False)

    ax_b.text(0.0, 1.032, "b", transform=ax_b.transAxes, fontsize=11.5 * fs_scale, fontweight="bold", va="bottom", ha="left", color="#111111")
    ax_b.text(0.058, 1.032, "Acute 5-d summer heatwave diode",
              transform=ax_b.transAxes, fontsize=8.6 * fs_scale, fontweight="bold", va="bottom", ha="left", color="#111111")

    txt_clean(ax_b, 0.03, 0.94, "+6 °C 5-d heatwave", fs=6.8 * fs_scale, bold=True, ha="left", va="top")
    txt_clean(ax_b, 0.97, 0.94, "Epilimnion warms\n($\\Delta T_{surf} \\approx +2\\text{–}5\\,^\\circ$C)", fs=6.5 * fs_scale, bold=False, ha="right", va="top")
    txt_clean(ax_b, 0.50, 0.425, "Thermocline diode (high $N^2$)", fs=6.7 * fs_scale, bold=True, color="#111111")
    txt_clean(ax_b, 0.50, 0.145, "Shielded hypolimnion ($\\Delta$DO$_{bot} \\approx 0.00$ mg L$^{-1}$)", fs=6.4 * fs_scale, bold=True, color="#FFFFFF")

    # ---- Panel c: Optical browning & benthic demand sign flip ----
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.imshow(im_c, aspect="auto")
    ax_c.set_xticks([]); ax_c.set_yticks([])
    for sp in ax_c.spines.values():
        sp.set_visible(False)

    ax_c.text(0.0, 1.032, "c", transform=ax_c.transAxes, fontsize=11.5 * fs_scale, fontweight="bold", va="bottom", ha="left", color="#111111")
    ax_c.text(0.058, 1.032, "Optical browning ($k_d$) & benthic demand ($F_{sed}$)",
              transform=ax_c.transAxes, fontsize=8.5 * fs_scale, fontweight="bold", va="bottom", ha="left", color="#111111")

    txt_clean(ax_c, 0.24, 0.92, "Clear ($k_d=0.25$ m$^{-1}$)", fs=6.8 * fs_scale, bold=True)
    txt_clean(ax_c, 0.76, 0.92, "Brown ($k_d=1.50$ m$^{-1}$)", fs=6.8 * fs_scale, bold=True)
    txt_clean(ax_c, 0.14, 0.75, "Deep light\n& deep $z_{th}$", fs=6.3 * fs_scale, bold=False, ha="center")
    txt_clean(ax_c, 0.85, 0.75, "Shallow light\n& shoaled $z_{th}$", fs=6.3 * fs_scale, bold=False, ha="center")
    txt_clean(ax_c, 0.25, 0.14, "Clear gain (>0.1 g m$^{-2}$)\n51–70% (Arctic 65–87%)", fs=5.8 * fs_scale, bold=True)
    txt_clean(ax_c, 0.75, 0.14, "Browning halves gain\n(→ 26–43%; Arctic 44–52%)", fs=5.7 * fs_scale, bold=True, color="#FFFFFF")


def build_standalone(im_a, im_b, im_c):
    fig = plt.figure(figsize=(13.2, 6.9))
    gs_outer = gridspec.GridSpec(1, 1, left=0.025, right=0.985, top=0.935, bottom=0.105)
    draw_3d_schematic_panels(fig, gs_outer[0], im_a, im_b, im_c, fs_scale=1.0)

    leg_ax = fig.add_axes([0.08, 0.012, 0.84, 0.042])
    leg_ax.axis("off")
    leg_handles = [
        Patch(facecolor="#DDF2FD", edgecolor="#2B7BBA", lw=0.7, label="Retreating lake ice"),
        Patch(facecolor="#2B7BBA", edgecolor="#0D4F8B", lw=0.7, label="Spring O$_2$ ventilation"),
        Patch(facecolor="#F6B382", edgecolor="#C96B1B", lw=0.7, label="Warmed / browned epilimnion"),
        Patch(facecolor="#D94E3E", edgecolor="#8B1A1A", lw=0.7, label="Thermocline diode / heatwave"),
        Patch(facecolor="#8F2D3A", edgecolor="#5A141E", lw=0.7, label="Hypoxic deep water & $F_{sed}$"),
    ]
    leg_ax.legend(handles=leg_handles, loc="center", ncol=5, frameon=True,
                  facecolor="white", edgecolor="#BBBBBB", framealpha=1.0,
                  fontsize=7.0, columnspacing=1.2, handlelength=1.25, handletextpad=0.45)

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Schematic_3D_NatureReviews_Clean"), dpi=350)


def build_combined_main_fig1(im_a, im_b, im_c):
    coh = pd.read_csv(os.path.join(DATA_DIR, "ng90_cohort_280lakes_global.csv"))
    probe = pd.read_csv(os.path.join(DATA_DIR, "ng90_repaired_probe_139lakes_gis.csv"))
    buoys = pd.read_csv(os.path.join(DATA_DIR, "ng85_phase2a_5buoys_gis.csv"))

    fig = plt.figure(figsize=(13.2, 11.7))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[1.34, 1.0], hspace=0.22,
                                 left=0.03, right=0.985, top=0.965, bottom=0.05)

    # Top half (a, b, c): borderless 3D schematic
    draw_3d_schematic_panels(fig, gs_outer[0], im_a, im_b, im_c, fs_scale=0.98)

    # Bottom half (d, e, f): Global 261-lake benchmark Robinson map + Lat profile + Macro-regions + Coverage
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[1], width_ratios=[1.92, 0.25, 0.24, 1.05], wspace=0.08)

    ax_d = fig.add_subplot(gs_bot[0], projection=ccrs.Robinson())
    style_robinson_ax(ax_d, show_labels=True, label_size=5.8)
    panel_tag(ax_d, "d", x=-0.035, y=1.04, fontsize=11.2)
    ax_d.set_title("Global audited benchmark (261 basins; 45.6% outside US & Europe) & empirical networks",
                   fontsize=8.4, fontweight="bold", pad=6, loc="left")

    ax_d.scatter(probe["lon"], probe["lat"], s=11, marker="^", facecolors="none", edgecolors="#555555",
                 linewidths=0.45, alpha=0.65, transform=ccrs.PlateCarree(), zorder=3)
    for reg in REGIME_ORDER:
        sub = coh[coh["regime"] == reg]
        sz = 14 + 26 * np.clip((np.log10(sub["H"].clip(5, 300)) - np.log10(8)) / 1.5, 0.0, 1.2)
        ax_d.scatter(sub["lon"], sub["lat"], s=sz, c=REGIME_COLORS[reg], edgecolors="#1A1A1A",
                     linewidths=0.35, alpha=0.88, transform=ccrs.PlateCarree(), zorder=5)
    ax_d.scatter(buoys["lon"], buoys["lat"], s=44, marker="*", c="#F4C430", edgecolors="#111111",
                 linewidths=0.45, transform=ccrs.PlateCarree(), zorder=7)

    focal_ann = [
        ("OLDPHY:PILLA_153:109", "Pielinen (FI)", (18, 16)),
        ("NTL:ME", "Mendota & Trout (US)", (-56, -24)),
        ("US_EXTRA:Dillon_CO", "Dillon (US)", (-46, 12)),
        ("L13K_3064", "Ngoring (QTP)", (-44, -24)),
        ("OLDPHY:PILLA_153:14", "Biwa (JP)", (12, -22)),
        ("CH_1336", "Murten & Thun (CH)", (-64, 12)),
    ]
    coh_idx = coh.set_index("lake_id")
    for lid, lbl, (dx, dy) in focal_ann:
        if lid in coh_idx.index:
            r = coh_idx.loc[lid]
            ax_d.scatter([r["lon"]], [r["lat"]], s=58, facecolors="none", edgecolors="#111111",
                         linewidths=1.1, transform=ccrs.PlateCarree(), zorder=8)
            ax_d.annotate(
                lbl, xy=(r["lon"], r["lat"]), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax_d),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=5.8, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#666666", lw=0.4, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color="#333333", lw=0.55), zorder=9
            )

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=REGIME_COLORS[r], markeredgecolor="#1A1A1A",
               markeredgewidth=0.4, markersize=5.2, label=f"{REGIME_TINY[r]} ({(coh['regime']==r).sum()})")
        for r in REGIME_ORDER
    ] + [
        Line2D([0], [0], marker="^", color="w", markerfacecolor="none", markeredgecolor="#555555",
               markeredgewidth=0.6, markersize=4.8, label="Probe (139)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#F4C430", markeredgecolor="#111111",
               markeredgewidth=0.4, markersize=6.8, label="Buoys (5)"),
    ]
    ax_d.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, -0.17), ncol=3,
                columnspacing=0.9, handletextpad=0.35, fontsize=6.6)

    # Latitudinal histogram
    ax_lat = fig.add_subplot(gs_bot[1])
    lat_bins = np.arange(-60, 81, 10)
    lat_mids = 0.5 * (lat_bins[:-1] + lat_bins[1:])
    bottom_c = np.zeros(len(lat_mids))
    for reg in REGIME_ORDER:
        cnts, _ = np.histogram(coh.loc[coh["regime"] == reg, "lat"], bins=lat_bins)
        ax_lat.barh(lat_mids, cnts, height=8.4, left=bottom_c, color=REGIME_COLORS[reg],
                    edgecolor="white", linewidth=0.35, alpha=0.92)
        bottom_c += cnts
    ax_lat.set_ylim(-65, 82); ax_lat.set_xlim(0, max(bottom_c) * 1.15)
    ax_lat.set_yticks([-60, -30, 0, 30, 60])
    ax_lat.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"], fontsize=6.4)
    ax_lat.set_xlabel("Lakes", fontsize=7.0)
    ax_lat.set_title("Lat. profile", fontsize=7.4, fontweight="bold", pad=6)
    ax_lat.axhline(0, color="#888888", lw=0.45, ls=":")

    # Panels e & f
    gs_ef = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[3], height_ratios=[1.08, 1.0], hspace=0.44)

    ax_e = fig.add_subplot(gs_ef[0])
    panel_tag(ax_e, "e", x=-0.28, y=1.08, fontsize=11.2)
    mr_map = {
        "Europe": "Europe",
        "United_States_Contiguous": "US (Contig.)",
        "United_States_Alaska": "US (Alaska)",
        "Russia_Siberia": "Russia / Siberia",
        "Siberia_Russia": "Russia / Siberia",
        "Southern_Hemisphere": "Southern Hem.",
        "SH_Temperate": "Southern Hem.",
        "Canada": "Canada",
        "East_Asia": "East Asia",
        "Himalaya_QTP_CentralAsia": "Himalaya / QTP",
        "Himalaya_QTP": "Himalaya / QTP",
    }
    coh["mr_clean"] = coh["macro_region"].map(lambda x: mr_map.get(x, x.replace("_", " ")))
    mr_order = coh["mr_clean"].value_counts().index.tolist()[::-1]
    y_pos = np.arange(len(mr_order))
    left_v = np.zeros(len(mr_order))
    for reg in REGIME_ORDER:
        vals = np.array([((coh["mr_clean"] == m) & (coh["regime"] == reg)).sum() for m in mr_order])
        ax_e.barh(y_pos, vals, height=0.68, left=left_v, color=REGIME_COLORS[reg], edgecolor="white", linewidth=0.35)
        left_v += vals
    for i, tot in enumerate(left_v):
        ax_e.text(tot + 1.4, i, f"{int(tot)}", va="center", ha="left", fontsize=6.6, fontweight="bold", color="#222222")
    ax_e.set_yticks(y_pos); ax_e.set_yticklabels(mr_order, fontsize=6.7)
    ax_e.set_xlim(0, max(left_v) * 1.18)
    ax_e.set_xlabel("Audited exorheic basins (n = 261)", fontsize=7.2)
    ax_e.set_title("Macro-regional regime allocation", fontsize=8.0, fontweight="bold", loc="left", pad=4)

    ax_f = fig.add_subplot(gs_ef[1])
    panel_tag(ax_f, "f", x=-0.28, y=1.08, fontsize=11.2)
    for reg in REGIME_ORDER:
        sub = coh[coh["regime"] == reg]
        ax_f.scatter(sub["t_wint_C"], sub["H"], s=18, c=REGIME_COLORS[reg], alpha=0.82,
                     edgecolors="#222222", linewidths=0.28)
    ax_f.set_yscale("log")
    ax_f.axvline(0.0, color="#555555", lw=0.75, ls="--")
    ax_f.text(0.5, 255, "Ice-free\nwinter", fontsize=6.1, color="#8B1A1A", va="top", ha="left")
    ax_f.text(-0.7, 255, "Seasonal\nice cover", fontsize=6.1, color="#155A73", va="top", ha="right")
    ax_f.set_xlabel("Cold-season air temperature $T_{win}$ (°C)", fontsize=7.2)
    ax_f.set_ylabel("Max depth $H$ (m)", fontsize=7.2)
    ax_f.set_title("Global climate–morphometry coverage", fontsize=8.0, fontweight="bold", loc="left", pad=4)
    ax_f.set_ylim(7, 380)

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig1_Global_Mechanism_Cohort"), dpi=350)


def main():
    apply_nature_rc()
    im_a = trim_white_margins(np.asarray(Image.open(ART_A).convert("RGB")), thresh=247, pad=6)
    im_b = np.asarray(Image.open(ART_B).convert("RGB"))
    im_c = np.asarray(Image.open(ART_C).convert("RGB"))
    build_standalone(im_a, im_b, im_c)
    build_combined_main_fig1(im_a, im_b, im_c)


if __name__ == "__main__":
    main()
