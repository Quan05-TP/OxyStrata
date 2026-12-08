#!/usr/bin/env python3
"""Main Figure 1: Global Mechanistic Synthesis Schematic, Audited 261-Lake Benchmark Map,
and Multi-Region Thermal-Regime & Covariate Architecture.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.lines import Line2D
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    ROOT, DATA_DIR, OUT_MAIN, REGIME_ORDER, REGIME_SHORT, REGIME_TINY, REGIME_COLORS,
    apply_nature_rc, panel_tag, style_robinson_ax, save_pub_fig,
)


def draw_lake_cross_section(ax, x0, y0, w, h, mode):
    """Draw a clean vector lake basin cross-section illustrating one of the 4 physical mechanisms."""
    xs = np.linspace(0, 1, 60)
    bowl = 1.0 - (2 * xs - 1.0) ** 4
    poly_x = x0 + xs * w
    poly_y = y0 + h * (1.0 - 0.88 * bowl)
    top_y = y0 + h

    if mode == "arctic":
        epi_col, hypo_col = "#CBE6F3", "#64A8D1"
        th_frac = 0.34
    elif mode == "temperate":
        epi_col, hypo_col = "#FBD2A5", "#A7CBE4"
        th_frac = 0.38
    elif mode == "warm":
        epi_col, hypo_col = "#F6B3A4", "#DDA0A0"
        th_frac = 0.32
    else:
        epi_col, hypo_col = "#E05241", "#9DC6E0"
        th_frac = 0.31

    verts = np.column_stack([np.concatenate([[x0], poly_x, [x0 + w]]),
                             np.concatenate([[top_y], poly_y, [top_y]])])
    clip_poly = Polygon(verts, closed=True, facecolor=hypo_col, edgecolor="#2F3E4E", linewidth=0.9, zorder=3)
    ax.add_patch(clip_poly)

    z_th_y = top_y - th_frac * (0.88 * h)
    epi_rect = patches.Rectangle((x0, z_th_y), w, top_y - z_th_y, facecolor=epi_col, edgecolor="none", alpha=0.92, zorder=4)
    epi_rect.set_clip_path(clip_poly)
    ax.add_patch(epi_rect)

    meta_h = 0.08 * h
    meta_rect = patches.Rectangle((x0, z_th_y - meta_h), w, meta_h, facecolor="#FFFFFF", edgecolor="none", alpha=0.35, zorder=4.5)
    meta_rect.set_clip_path(clip_poly)
    ax.add_patch(meta_rect)

    if mode == "heatwave":
        ax.plot([x0 + 0.04 * w, x0 + 0.96 * w], [z_th_y, z_th_y], color="#7A0C0C", lw=1.7, ls="-", zorder=6)
        ax.text(x0 + 0.50 * w, z_th_y - 0.03 * h, "Thermocline Diode (high $N^2$)",
                ha="center", va="top", fontsize=5.6, fontweight="bold", color="#7A0C0C",
                bbox=dict(boxstyle="round,pad=0.14", fc="#FFF4F2", ec="#C94A3D", lw=0.5), zorder=8)
    else:
        ax.plot([x0 + 0.06 * w, x0 + 0.94 * w], [z_th_y, z_th_y], color="#2C3E50", lw=0.9, ls="--", zorder=6)

    if mode in ("arctic", "temperate"):
        ice_w = 0.42 * w if mode == "arctic" else 0.30 * w
        ice_rect = patches.Rectangle((x0 + 0.03 * w, top_y - 0.015 * h), ice_w, 0.08 * h,
                                     facecolor="#EBF6FC", edgecolor="#5B9BD5", lw=0.7, hatch="///", zorder=7)
        ax.add_patch(ice_rect)
        ax.annotate("", xy=(x0 + 0.03 * w + ice_w + 0.16 * w, top_y + 0.025 * h),
                    xytext=(x0 + 0.03 * w + ice_w + 0.01 * w, top_y + 0.025 * h),
                    arrowprops=dict(arrowstyle="<-", color="#1B7898", lw=1.1), zorder=8)
        ax.text(x0 + 0.03 * w + ice_w + 0.19 * w, top_y + 0.03 * h, "Earlier\nice-off",
                fontsize=5.5, va="center", ha="left", color="#155A73", fontweight="bold", zorder=8)
    elif mode == "warm":
        ax.text(x0 + 0.50 * w, top_y + 0.04 * h, "No ice gate · Warm winter air",
                fontsize=5.6, va="bottom", ha="center", color="#9E2A22", fontweight="bold", zorder=8)
    else:
        for fx in [0.22, 0.41, 0.60, 0.78]:
            ax.annotate("", xy=(x0 + fx * w, top_y + 0.005 * h),
                        xytext=(x0 + fx * w, top_y + 0.13 * h),
                        arrowprops=dict(arrowstyle="-|>", color="#C02920", lw=1.15), zorder=8)
        ax.text(x0 + 0.50 * w, top_y + 0.145 * h, "+6 °C 5-d Summer Heatwave",
                fontsize=5.6, va="bottom", ha="center", color="#A81E17", fontweight="bold", zorder=8)

    if mode == "arctic":
        ax.annotate("", xy=(x0 + 0.30 * w, y0 + 0.24 * h), xytext=(x0 + 0.30 * w, top_y - 0.08 * h),
                    arrowprops=dict(arrowstyle="-|>", color="#0D4F8B", lw=1.45), zorder=7)
        ax.annotate("", xy=(x0 + 0.70 * w, top_y - 0.08 * h), xytext=(x0 + 0.70 * w, y0 + 0.24 * h),
                    arrowprops=dict(arrowstyle="-|>", color="#0D4F8B", lw=1.45), zorder=7)
        ax.text(x0 + 0.50 * w, y0 + 0.40 * h, "Stage 1\nSpring O$_2$\nVentilation",
                ha="center", va="center", fontsize=5.7, fontweight="bold", color="#08306B", zorder=8)
        ax.annotate("", xy=(x0 + 0.50 * w, y0 + 0.12 * h), xytext=(x0 + 0.50 * w, y0 + 0.22 * h),
                    arrowprops=dict(arrowstyle="-|>", color="#7C3A14", lw=0.85), zorder=7)
        ax.text(x0 + 0.50 * w, y0 + 0.045 * h, "Short isolation · low $F_{sed}$",
                ha="center", va="top", fontsize=5.4, color="#4A2511", zorder=8)
    elif mode == "temperate":
        # Stage 1 blue down arrow on left edge, Stage 2 red arrow on right edge, clean text between/beside
        ax.annotate("", xy=(x0 + 0.20 * w, y0 + 0.28 * h), xytext=(x0 + 0.20 * w, top_y - 0.10 * h),
                    arrowprops=dict(arrowstyle="-|>", color="#1B6CA8", lw=1.25), zorder=7)
        ax.text(x0 + 0.25 * w, y0 + 0.43 * h, "+O$_2$\nStage 1", ha="left", va="center",
                fontsize=5.4, fontweight="bold", color="#104E8B", zorder=8)
        ax.annotate("", xy=(x0 + 0.80 * w, y0 + 0.19 * h), xytext=(x0 + 0.80 * w, z_th_y - 0.04 * h),
                    arrowprops=dict(arrowstyle="-|>", color="#B8332A", lw=1.35), zorder=7)
        ax.text(x0 + 0.75 * w, y0 + 0.39 * h, "Drawdown\nStage 2\n($Q_h, k_d$)", ha="right", va="center",
                fontsize=5.3, fontweight="bold", color="#9E221A", zorder=8)
        ax.text(x0 + 0.50 * w, y0 + 0.045 * h, "High $|F_{sed}|$ or browning $k_d$ flips sign",
                ha="center", va="top", fontsize=5.3, color="#5C2D0C", zorder=8)
    elif mode == "warm":
        ax.annotate("", xy=(x0 + 0.59 * w, z_th_y + 0.04 * h), xytext=(x0 + 0.41 * w, top_y - 0.06 * h),
                    arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=0.75", color="#9E2A22", lw=1.35), zorder=7)
        ax.text(x0 + 0.50 * w, y0 + 0.42 * h, "Incomplete winter\noverturn\n($\\Delta$O$_{2,spring}<0$)",
                ha="center", va="center", fontsize=5.5, fontweight="bold", color="#7F1410", zorder=8)
        for fx in [0.36, 0.50, 0.64]:
            ax.annotate("", xy=(x0 + fx * w, y0 + 0.13 * h), xytext=(x0 + fx * w, y0 + 0.24 * h),
                        arrowprops=dict(arrowstyle="-|>", color="#7F1410", lw=1.1), zorder=7)
        ax.text(x0 + 0.50 * w, y0 + 0.045 * h, "Compounding deep hypoxia",
                ha="center", va="top", fontsize=5.4, color="#7F1410", zorder=8)
    else:
        ax.text(x0 + 0.50 * w, top_y - 0.13 * h, "$\\Delta T_{surf} \\approx +3\\text{ to }+5\\,^\\circ$C",
                ha="center", va="center", fontsize=5.6, fontweight="bold", color="#FFFFFF", zorder=8)
        ax.text(x0 + 0.50 * w, y0 + 0.34 * h, "Shielded Hypolimnion\n$\\Delta T_{bot} \\approx 0.0\\,^\\circ$C\n$\\Delta$DO$_{bot} \\approx 0.00$ mg L$^{-1}$",
                ha="center", va="center", fontsize=5.5, fontweight="bold", color="#103E63", zorder=8)
        ax.text(x0 + 0.50 * w, y0 + 0.045 * h, "Zero-floor-free (CTRL DO $\\geq$ 0.5 mg L$^{-1}$)",
                ha="center", va="top", fontsize=5.2, color="#1F4E73", zorder=8)


def main():
    apply_nature_rc()
    coh = pd.read_csv(os.path.join(DATA_DIR, "ng90_cohort_280lakes_global.csv"))
    probe = pd.read_csv(os.path.join(DATA_DIR, "ng90_repaired_probe_139lakes_gis.csv"))
    buoys = pd.read_csv(os.path.join(DATA_DIR, "ng85_phase2a_5buoys_gis.csv"))

    fig = plt.figure(figsize=(11.6, 7.9))
    gs_top = gridspec.GridSpec(2, 1, height_ratios=[1.02, 1.38], hspace=0.20, left=0.04, right=0.98, top=0.95, bottom=0.06)

    # ================= PANEL A: GLOBAL MECHANISTIC SYNTHESIS SCHEMATIC =================
    ax_a = fig.add_subplot(gs_top[0])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(-1.8, 31.8)
    ax_a.axis("off")
    panel_tag(ax_a, "a", x=-0.025, y=1.00, fontsize=11)
    ax_a.text(1.5, 30.8, "Global Two-Stage Seasonal Gate vs. Acute Summer Heatwave Thermocline Diode",
              fontsize=9.3, fontweight="bold", color="#111111", va="bottom", ha="left")

    cards = [
        dict(x=0.4, mode="arctic", border="#1B7898", bg="#F3FAFC", title="1. Arctic & High-Alpine (Long Ice)",
             badge="NET O$_2$ GAIN (68–80%)", badge_bg="#1B7898",
             eq="$\\Delta$O$_{2,spring} > \\Delta$Drawdown"),
        dict(x=25.4, mode="temperate", border="#D97724", bg="#FDF8F2", title="2. Temperate–Boreal (Two-Stage Tension)",
             badge="SIGN FLIP BY $F_{sed}$ & $k_d$", badge_bg="#C96B1B",
             eq="$\\Delta$O$_{2,min} = \\Delta$O$_{2,spring} - \\Delta$Drawdown"),
        dict(x=50.4, mode="warm", border="#B8332A", bg="#FDF4F3", title="3. Marginal-Ice / Warm-Monomictic",
             badge="NET O$_2$ LOSS (79–87%)", badge_bg="#B8332A",
             eq="$\\Delta$O$_{2,spring} < 0$ (Mixing failure)"),
        dict(x=75.4, mode="heatwave", border="#7A1C1C", bg="#FAF6F8", title="4. Acute 5-d Summer Heatwaves",
             badge="DIODE SHIELDED (~0.00 mg L$^{-1}$)", badge_bg="#425870",
             eq="$\\Delta T_{surf} \\gg 0,\\; \\Delta$DO$_{bot} \\approx 0$"),
    ]
    cw = 24.1
    for c in cards:
        box = FancyBboxPatch((c["x"], 1.0), cw, 28.6, boxstyle="round,pad=0.35,rounding_size=1.0",
                             facecolor=c["bg"], edgecolor=c["border"], linewidth=0.95, zorder=1)
        ax_a.add_patch(box)
        ax_a.text(c["x"] + cw / 2, 28.4, c["title"], ha="center", va="top",
                  fontsize=7.0, fontweight="bold", color="#111111", zorder=5)
        draw_lake_cross_section(ax_a, c["x"] + 1.4, 7.0, cw - 2.8, 15.2, c["mode"])
        ax_a.text(c["x"] + cw / 2, 4.7, c["eq"], ha="center", va="center",
                  fontsize=6.1, color="#222222", zorder=5)
        ax_a.text(c["x"] + cw / 2, 2.35, c["badge"], ha="center", va="center",
                  fontsize=6.0, fontweight="bold", color="#FFFFFF",
                  bbox=dict(boxstyle="round,pad=0.26", fc=c["badge_bg"], ec="none"), zorder=6)

    # Bottom climate-gradient ribbon across Cards 1-3 + comparison note under Card 4
    ax_a.annotate("", xy=(74.2, -0.8), xytext=(0.8, -0.8),
                  arrowprops=dict(arrowstyle="<->", color="#444444", lw=1.0))
    ax_a.text(37.5, -0.8, "  Poleward / High-Alpine  ←  Decreasing Ice Duration & Rising Winter Air Temperature  →  Mid-Latitude / Warm-Monomictic  ",
              ha="center", va="center", fontsize=6.4, fontweight="bold", color="#333333",
              bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax_a.text(87.4, -0.8, "Acute vs. Chronic Forcing Contrast",
              ha="center", va="center", fontsize=6.4, fontweight="bold", color="#7A1C1C")

    # ================= BOTTOM ROW: PANEL B (GLOBAL MAP + LAT HIST) & PANEL C/D =================
    # Explicit spacer column between lat profile and Panel c/d y-labels!
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_top[1], width_ratios=[1.92, 0.26, 0.24, 1.05], wspace=0.08)

    ax_b = fig.add_subplot(gs_bot[0], projection=ccrs.Robinson())
    style_robinson_ax(ax_b, show_labels=True, label_size=6.0)
    panel_tag(ax_b, "b", x=-0.035, y=1.04, fontsize=11)
    ax_b.set_title("Global Audited Benchmark (261 Basins; 45.6% Outside US & Europe) & Empirical Networks",
                   fontsize=8.2, fontweight="bold", pad=6, loc="left")

    ax_b.scatter(probe["lon"], probe["lat"], s=11, marker="^", facecolors="none", edgecolors="#555555",
                 linewidths=0.45, alpha=0.65, transform=ccrs.PlateCarree(), zorder=3)

    for reg in REGIME_ORDER:
        sub = coh[coh["regime"] == reg]
        sz = 14 + 26 * np.clip((np.log10(sub["H"].clip(5, 300)) - np.log10(8)) / 1.5, 0.0, 1.2)
        ax_b.scatter(sub["lon"], sub["lat"], s=sz, c=REGIME_COLORS[reg], edgecolors="#1A1A1A",
                     linewidths=0.35, alpha=0.88, transform=ccrs.PlateCarree(), zorder=5)

    ax_b.scatter(buoys["lon"], buoys["lat"], s=44, marker="*", c="#F4C430", edgecolors="#111111",
                 linewidths=0.45, transform=ccrs.PlateCarree(), zorder=7)

    focal_ann = [
        ("OLDPHY:PILLA_153:109", "Pielinen (FI)", (18, 16)),
        ("NTL:TR", "Trout & Mendota (US)", (-56, -24)),
        ("L13K_3064", "Ngoring (QTP)", (-44, -24)),
        ("OLDPHY:PILLA_153:14", "Biwa (JP)", (12, -22)),
        ("CH_1336", "Thun CTD (CH)", (-56, 12)),
    ]
    coh_idx = coh.set_index("lake_id")
    for lid, lbl, (dx, dy) in focal_ann:
        if lid in coh_idx.index:
            r = coh_idx.loc[lid]
            ax_b.scatter([r["lon"]], [r["lat"]], s=62, facecolors="none", edgecolors="#111111",
                         linewidths=1.15, transform=ccrs.PlateCarree(), zorder=8)
            ax_b.annotate(
                lbl, xy=(r["lon"], r["lat"]), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax_b),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=5.8, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#444444", lw=0.45, alpha=0.93),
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
    ax_b.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, -0.17), ncol=3,
                columnspacing=0.9, handletextpad=0.35, fontsize=6.4)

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
    ax_lat.set_ylim(-65, 82)
    ax_lat.set_xlim(0, max(bottom_c) * 1.15)
    ax_lat.set_yticks([-60, -30, 0, 30, 60])
    ax_lat.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"], fontsize=6.2)
    ax_lat.set_xlabel("Lakes", fontsize=7.0)
    ax_lat.set_title("Lat. profile", fontsize=7.2, fontweight="bold", pad=6)
    ax_lat.axhline(0, color="#888888", lw=0.45, ls=":")

    # Empty spacer column gs_bot[2] keeps Panel c y-labels 100% separated!
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[3], height_ratios=[1.08, 1.0], hspace=0.44)

    ax_c1 = fig.add_subplot(gs_c[0])
    panel_tag(ax_c1, "c", x=-0.28, y=1.08, fontsize=11)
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
        ax_c1.barh(y_pos, vals, height=0.68, left=left_v, color=REGIME_COLORS[reg], edgecolor="white", linewidth=0.35)
        left_v += vals
    for i, tot in enumerate(left_v):
        ax_c1.text(tot + 1.4, i, f"{int(tot)}", va="center", ha="left", fontsize=6.5, fontweight="bold", color="#222222")
    ax_c1.set_yticks(y_pos)
    ax_c1.set_yticklabels(mr_order, fontsize=6.6)
    ax_c1.set_xlim(0, max(left_v) * 1.18)
    ax_c1.set_xlabel("Audited exorheic basins (n = 261)", fontsize=7.2)
    ax_c1.set_title("Macro-regional regime allocation", fontsize=7.8, fontweight="bold", loc="left", pad=4)

    ax_c2 = fig.add_subplot(gs_c[1])
    panel_tag(ax_c2, "d", x=-0.28, y=1.08, fontsize=11)
    for reg in REGIME_ORDER:
        sub = coh[coh["regime"] == reg]
        ax_c2.scatter(sub["t_wint_C"], sub["H"], s=18, c=REGIME_COLORS[reg], alpha=0.82,
                      edgecolors="#222222", linewidths=0.28)
    ax_c2.set_yscale("log")
    ax_c2.axvline(0.0, color="#555555", lw=0.75, ls="--")
    ax_c2.text(0.5, 255, "Ice-free\nwinter", fontsize=6.0, color="#8B1A1A", va="top", ha="left")
    ax_c2.text(-0.7, 255, "Seasonal\nice cover", fontsize=6.0, color="#155A73", va="top", ha="right")
    ax_c2.set_xlabel("Cold-season air temperature $T_{win}$ (°C)", fontsize=7.2)
    ax_c2.set_ylabel("Max depth $H$ (m)", fontsize=7.2)
    ax_c2.set_title("Global climate–morphometry coverage", fontsize=7.8, fontweight="bold", loc="left", pad=4)
    ax_c2.set_ylim(7, 380)

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig1_Global_Mechanism_Cohort"))


if __name__ == "__main__":
    main()
