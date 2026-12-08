#!/usr/bin/env python3
"""Extended Data Figure 4: Regional Zooms (North America & Europe with size = depth/elevation),
Stacked Macro-Regional Sign-Flip Proportions, Significance-Bracketed Depth/Elevation Boxplots,
and US+Europe (n=142) vs. Non-US/Europe (n=119) Replication Parity (Woolway Reference Fig. 5 Style).
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, REGIME_COLORS, MODEL_COLORS, CMAP_DIV_O2, CMAP_DIV_T,
    apply_nature_rc, panel_tag, style_regional_ax, save_pub_fig,
)


def main():
    apply_nature_rc()
    coh = pd.read_csv(os.path.join(DATA_DIR, "ng90_cohort_280lakes_global.csv"))
    p3 = pd.read_csv(os.path.join(DATA_DIR, "ng90_phase3_3model_paired_deltas_280lakes.csv"))

    w4_40 = p3[(p3["scenario"] == "WINT_WARM_4C") & (p3["fsed_mmol"] == -40) & (p3["model"].isin(["GeoGate_Oxy", "Simstrat_AED2"]))]
    ens = w4_40.groupby("lake_id", as_index=False).agg(
        d_o2=("d_ls_o2_inv_min", "mean"),
        d_qh=("d_ls_qh_mjm2", "mean"),
        d_sp=("d_spring_o2_inv_gm2", "mean"),
        ctrl_ice=("ctrl_ice_days", "mean"),
    ).merge(coh[["lake_id", "lat", "lon", "H", "elev_m", "macro_region", "is_us_or_europe", "regime"]], on="lake_id")

    fig = plt.figure(figsize=(12.4, 9.0))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.0], hspace=0.28,
                           left=0.05, right=0.97, top=0.90, bottom=0.07)

    # ================= TOP ROW: NORTH AMERICA & EUROPE REGIONAL MAPS (Image 5a style!) =================
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], wspace=0.14)

    norm_o2 = TwoSlopeNorm(vmin=-5, vcenter=0.0, vmax=5)
    sz_all = 18 + 52 * np.clip((np.log10(ens["H"].clip(8, 250)) - 0.9) / 1.5, 0.0, 1.2)
    ens["sz"] = sz_all

    # Panel a: North America
    ax_a = fig.add_subplot(gs_top[0], projection=ccrs.PlateCarree())
    style_regional_ax(ax_a, [-140, -62, 32, 68], show_labels=True, label_size=5.8)
    panel_tag(ax_a, "a", x=-0.06, y=1.05, fontsize=10.5)
    ax_a.set_title("North America: Net $\\Delta$O$_{2,min}$ inv. (color) & max depth $H$ (size)", fontsize=7.6, fontweight="bold", loc="left", pad=5)
    na = ens[(ens["lon"] >= -142) & (ens["lon"] <= -60) & (ens["lat"] >= 30)]
    sc_a = ax_a.scatter(na["lon"], na["lat"], s=na["sz"], c=na["d_o2"].clip(-5, 5),
                        cmap=CMAP_DIV_O2, norm=norm_o2, ec="#1A1A1A", lw=0.4, alpha=0.90,
                        transform=ccrs.PlateCarree(), zorder=5)
    # Dashed callout boxes like Image 5a!
    ax_a.add_patch(plt.Rectangle((-115, 37), 12, 13, fill=False, ec="#735399", lw=0.85, ls="--", transform=ccrs.PlateCarree(), zorder=6))
    ax_a.text(-115, 35.8, "Rocky Mountains", fontsize=5.8, fontweight="bold", color="#5B3D80", transform=ccrs.PlateCarree())
    ax_a.add_patch(plt.Rectangle((-96, 42), 14, 7, fill=False, ec="#D97724", lw=0.85, ls="--", transform=ccrs.PlateCarree(), zorder=6))
    ax_a.text(-81.5, 42.3, "Upper Midwest", fontsize=5.8, fontweight="bold", color="#A65310", transform=ccrs.PlateCarree())

    # Panel b: Europe
    ax_b = fig.add_subplot(gs_top[1], projection=ccrs.PlateCarree())
    style_regional_ax(ax_b, [-12, 38, 39, 71], show_labels=True, label_size=5.8)
    panel_tag(ax_b, "b", x=-0.06, y=1.05, fontsize=10.5)
    ax_b.set_title("Europe: Net $\\Delta$O$_{2,min}$ inv. (color) & max depth $H$ (size)", fontsize=7.6, fontweight="bold", loc="left", pad=5)
    eu = ens[(ens["lon"] >= -13) & (ens["lon"] <= 39) & (ens["lat"] >= 38)]
    sc_b = ax_b.scatter(eu["lon"], eu["lat"], s=eu["sz"], c=eu["d_o2"].clip(-5, 5),
                        cmap=CMAP_DIV_O2, norm=norm_o2, ec="#1A1A1A", lw=0.4, alpha=0.90,
                        transform=ccrs.PlateCarree(), zorder=5)
    ax_b.add_patch(plt.Rectangle((5, 45), 11, 4.2, fill=False, ec="#B8332A", lw=0.85, ls="--", transform=ccrs.PlateCarree(), zorder=6))
    ax_b.text(16.6, 46.2, "Alpine region", fontsize=5.8, fontweight="bold", color="#9E221A", transform=ccrs.PlateCarree())
    ax_b.add_patch(plt.Rectangle((19, 60), 12, 10, fill=False, ec="#1B7898", lw=0.85, ls="--", transform=ccrs.PlateCarree(), zorder=6))
    ax_b.text(18.5, 68.2, "Fennoscandia", fontsize=5.8, fontweight="bold", color="#155A73", ha="right", transform=ccrs.PlateCarree())

    cb_ab = fig.colorbar(sc_b, ax=[ax_a, ax_b], orientation="horizontal", fraction=0.046, pad=0.10, aspect=42, extend="both")
    cb_ab.set_label("Net late-summer $\\Delta$O$_{2,min}$ inventory (g m$^{-2}$; +4 °C Wint–Spr, $F_{sed}=-40$; 2-engine mean)", fontsize=6.6)
    cb_ab.set_ticks([-5, -2.5, 0, 2.5, 5]); cb_ab.ax.tick_params(labelsize=6.1)

    # ================= BOTTOM ROW: STACKED BARS (c) + ELEVATION BOXPLOTS (d) + REGIONAL REPLICATION (e) =================
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], width_ratios=[1.15, 1.05, 1.05], wspace=0.28)

    # Panel c: Stacked percentage sign-flip bars across 7 macro-regions (Image 5b style!)
    ax_c = fig.add_subplot(gs_bot[0])
    panel_tag(ax_c, "c", x=-0.16, y=1.06, fontsize=10.5)
    mr_map = {
        "Europe": "Europe",
        "United_States_Contiguous": "US\n(Cont.)",
        "United_States_Alaska": "Alaska",
        "Russia_Siberia": "Russia/\nSiberia",
        "Southern_Hemisphere": "South.\nHem.",
        "Canada": "Canada",
        "East_Asia": "East\nAsia",
        "Himalaya_QTP_CentralAsia": "QTP/\nAsia",
    }
    ens["mr_s"] = ens["macro_region"].map(lambda x: mr_map.get(x, x[:8]))
    # Explicit ±0.10 g m^-2 negligible-change band (matching Fig. 6f & Table S3 — ZERO floor-noise inflation!)
    cats = [
        "Strong loss (< −2.0)",
        "Mod. loss (−2.0 to −0.10)",
        "Negligible (|Δ| ≤ 0.10)",
        "Mod. gain (+0.10 to +2.0)",
        "Strong gain (> +2.0)",
    ]
    cat_cols = ["#9E2A22", "#E69582", "#D5D8DC", "#9DC6E0", "#1B649B"]
    ens["cat"] = pd.cut(ens["d_o2"], bins=[-999, -2.0, -0.10, 0.10, 2.0, 999], labels=cats)
    mr_ord = ens.groupby("mr_s")["d_o2"].apply(lambda s: (s > 0.10).mean()).sort_values(ascending=False).index.tolist()
    xc = np.arange(len(mr_ord))
    bot_v = np.zeros(len(mr_ord))
    for cat, col in zip(cats, cat_cols):
        pcts = np.array([100.0 * ((ens["mr_s"] == m) & (ens["cat"] == cat)).sum() / max((ens["mr_s"] == m).sum(), 1) for m in mr_ord])
        ax_c.bar(xc, pcts, bottom=bot_v, width=0.68, color=col, edgecolor="white", lw=0.45, label=cat)
        for xi, pv, bv in zip(xc, pcts, bot_v):
            if pv >= 13:
                tc = "white" if col in ("#9E2A22", "#1B649B") else "#111111"
                ax_c.text(xi, bv + pv / 2, f"{pv:.0f}%", ha="center", va="center", fontsize=5.8, fontweight="bold", color=tc)
        bot_v += pcts
    ax_c.set_xticks(xc); ax_c.set_xticklabels(mr_ord, fontsize=6.1)
    ax_c.set_ylim(0, 108); ax_c.set_ylabel("Basins (%)", fontsize=7.2)
    ax_c.set_title("Regional distribution (±0.10 g m$^{-2}$ band)", fontsize=7.6, fontweight="bold", loc="left", pad=4)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=5.6, columnspacing=0.6, handletextpad=0.3)

    # Panel d: Significance-bracketed boxplots across ice-duration bins (Image 5c style!)
    ax_d = fig.add_subplot(gs_bot[1])
    panel_tag(ax_d, "d", x=-0.18, y=1.06, fontsize=10.5)
    ens["ice_bin"] = pd.cut(ens["ctrl_ice"], bins=[-1, 1, 120, 180, 366],
                            labels=["0 d\n(Ice-free)", "1–120 d\n(Short)", "121–180 d\n(Moderate)", ">180 d\n(Long)"])
    bin_lbls = ["0 d\n(Ice-free)", "1–120 d\n(Short)", "121–180 d\n(Moderate)", ">180 d\n(Long)"]
    box_cols = ["#C94A3D", "#E39B5A", "#6BAED6", "#1B7898"]
    groups = [ens.loc[ens["ice_bin"] == b, "d_o2"].dropna().to_numpy() for b in bin_lbls]
    bp = ax_d.boxplot(groups, positions=range(4), widths=0.52, patch_artist=True, showfliers=False,
                      medianprops=dict(color="#111111", lw=1.4), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    for patch, col in zip(bp["boxes"], box_cols):
        patch.set_facecolor(col); patch.set_alpha(0.82); patch.set_edgecolor("#222222"); patch.set_linewidth(0.6)
    ax_d.axhline(0.0, color="#333333", lw=0.75, ls="--")
    for i, g in enumerate(groups):
        ax_d.text(i, -13.2, f"n={len(g)}", ha="center", va="top", fontsize=5.7, color="#333333")
    # Significance brackets (exact Mann-Whitney U!)
    for (i1, i2, y_b) in [(0, 2, 7.5), (0, 3, 10.0)]:
        _, pv = mannwhitneyu(groups[i1], groups[i2])
        st = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "n.s."))
        ax_d.plot([i1, i1, i2, i2], [y_b - 0.6, y_b, y_b, y_b - 0.6], color="#111111", lw=0.75)
        ax_d.text(0.5 * (i1 + i2), y_b + 0.2, st, ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax_d.set_xticks(range(4)); ax_d.set_xticklabels(bin_lbls, fontsize=5.8)
    ax_d.set_ylim(-15.5, 12.2)
    ax_d.set_ylabel("Net $\\Delta$O$_{2,min}$ inv. (g m$^{-2}$)", fontsize=7.0)
    ax_d.set_title("Ice-duration threshold (Mann–Whitney)", fontsize=7.5, fontweight="bold", loc="left", pad=4)

    # Panel e: US & Europe (n=142) vs Strictly Outside US & Europe (n=119) Replication Parity!
    ax_e = fig.add_subplot(gs_bot[2])
    panel_tag(ax_e, "e", x=-0.18, y=1.06, fontsize=10.5)
    # Compare median Delta O2,min & Stage-1 Delta O2,spring in Seasonal-Ice vs Warm-Mono for US+EU vs Non-US/EU!
    cats_e = ["Seasonal-Ice\nStage-1 $\\Delta$O$_2$", "Warm-Mono.\nStage-1 $\\Delta$O$_2$",
              "Seasonal-Ice\nNet $\\Delta$O$_{2,min}$", "Warm-Mono.\nNet $\\Delta$O$_{2,min}$"]
    xe = np.arange(4); bw = 0.34
    us_eu = ens[ens["is_us_or_europe"] == True]
    non_ue = ens[ens["is_us_or_europe"] == False]
    vals_ue, vals_non = [], []
    for is_warm, col_k in [(False, "d_sp"), (True, "d_sp"), (False, "d_o2"), (True, "d_o2")]:
        m_u = (us_eu["regime"] == "Marginal_Ice_Warm_Monomictic") if is_warm else (us_eu["regime"] != "Marginal_Ice_Warm_Monomictic")
        m_n = (non_ue["regime"] == "Marginal_Ice_Warm_Monomictic") if is_warm else (non_ue["regime"] != "Marginal_Ice_Warm_Monomictic")
        vals_ue.append(float(us_eu.loc[m_u, col_k].median()))
        vals_non.append(float(non_ue.loc[m_n, col_k].median()))
    ax_e.axhline(0.0, color="#222222", lw=0.75, ls="--")
    ax_e.bar(xe - bw / 2, vals_ue, width=bw, color="#2B6EA6", edgecolor="#1A1A1A", lw=0.45, label=f"US & Europe (n={len(us_eu)})")
    ax_e.bar(xe + bw / 2, vals_non, width=bw, color="#D97724", edgecolor="#1A1A1A", lw=0.45, label=f"Outside US & EU (n={len(non_ue)})")
    for xi, v1, v2 in zip(xe, vals_ue, vals_non):
        ax_e.text(xi - bw / 2, v1 + (0.35 if v1 >= 0 else -0.45), f"{v1:+.1f}", ha="center",
                  va="bottom" if v1 >= 0 else "top", fontsize=5.3, fontweight="bold", color="#1A4971")
        ax_e.text(xi + bw / 2, v2 + (0.35 if v2 >= 0 else -0.45), f"{v2:+.1f}", ha="center",
                  va="bottom" if v2 >= 0 else "top", fontsize=5.3, fontweight="bold", color="#9C5110")
    ax_e.set_xticks(xe); ax_e.set_xticklabels(cats_e, fontsize=5.7)
    ax_e.set_ylim(-10.5, 6.2)
    ax_e.set_ylabel("Cohort median shift (g m$^{-2}$)", fontsize=7.0)
    ax_e.set_title("Global out-of-region replication", fontsize=7.5, fontweight="bold", loc="left", pad=4)
    ax_e.legend(loc="lower left", fontsize=5.8)

    fig.suptitle("Extended Data Fig. 4 | Regional Spatial Zooms, Ice-Duration Sign-Flip Threshold & Non-US/Europe Replication",
                 fontsize=9.1, fontweight="bold", y=0.985)
    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig4_Regional_Zooms_Replication"))


if __name__ == "__main__":
    main()
