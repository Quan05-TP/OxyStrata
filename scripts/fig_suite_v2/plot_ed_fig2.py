#!/usr/bin/env python3
"""Extended Data Figure 2: Global 397-basin multi-engine intercomparison
(three thermal-ice engines: GeoGate-Oxy, Simstrat v3.05, GLM v3.05;
two coupled physical-oxygen engines: GeoGate-Oxy and Simstrat v3.05 + AED2).
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, REGIME_ORDER, REGIME_TINY, REGIME_COLORS, CMAP_DIV_O2, CMAP_DIV_T,
    apply_nature_rc, panel_tag, style_robinson_ax, save_pub_fig
)

def lake_delta(df, scen_w, scen_c="CTRL", fs=-15.0, col="ls_o2_inv_min", has_fs=True):
    sc = df[(df["scenario"] == scen_c) & (df["fsed_mmol"] == fs)] if has_fs else df[df["scenario"] == scen_c]
    sw = df[(df["scenario"] == scen_w) & (df["fsed_mmol"] == fs)] if has_fs else df[df["scenario"] == scen_w]
    mc = sc.groupby("lake_id")[col].mean(); mw = sw.groupby("lake_id")[col].mean()
    idx = mc.index.intersection(mw.index)
    return (mw.loc[idx] - mc.loc[idx]).rename("delta").reset_index()

def main():
    FIG_W = 13.4
    apply_nature_rc(fig_w=FIG_W)

    coh = pd.read_csv(os.path.join(DATA_DIR, "v6_cohort_final_weather.csv"))
    gg = pd.read_csv(os.path.join(DATA_DIR, "v6_geogate_400basins_annual.csv"))
    ss = pd.read_csv(os.path.join(DATA_DIR, "v6_simstrat_aed2_400basins_annual.csv"))
    glm = pd.read_csv(os.path.join(DATA_DIR, "v6_glm_thermal_ice_400basins_annual.csv"))

    fig = plt.figure(figsize=(FIG_W, 9.8))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.08, 1.0], hspace=0.38, wspace=0.28,
                           left=0.05, right=0.98, top=0.93, bottom=0.07)

    # Row 0: Side-by-side global maps of ΔIce (GLM v3.05) + ΔO2 (Simstrat+AED2) + ΔAnoxia (Simstrat+AED2)
    def map_panel(ax, df_d, cmap, norm, title, cbl, tag):
        m = df_d.merge(coh, on="lake_id")
        style_robinson_ax(ax, show_labels=False)
        panel_tag(ax, tag, x=-0.10, y=1.08)
        ax.set_title(title, loc="left", pad=8)
        m_nat = m[m["is_reservoir"] == 0]
        m_res = m[m["is_reservoir"] == 1]
        sc = ax.scatter(m_nat["lon"], m_nat["lat"], c=m_nat["delta"], cmap=cmap, norm=norm, s=22, marker="o",
                        edgecolors="#222222", lw=0.35, alpha=0.88, transform=ccrs.PlateCarree(), zorder=4)
        ax.scatter(m_res["lon"], m_res["lat"], c=m_res["delta"], cmap=cmap, norm=norm, s=30, marker="^",
                   edgecolors="#111111", lw=0.55, alpha=0.94, transform=ccrs.PlateCarree(), zorder=5)
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", pad=0.05, fraction=0.055, aspect=25, extend="both")
        cb.set_label(cbl)

    d_glm_ice = lake_delta(glm, "WINT_WARM_4C", "CTRL", -15.0, "ice_days", False)
    d_ss_o2 = lake_delta(ss, "WINT_WARM_4C", "CTRL", -15.0, "ls_o2_inv_min", True)
    d_ss_an = lake_delta(ss, "WINT_WARM_4C", "CTRL", -40.0, "anox1_days", True)
    map_panel(fig.add_subplot(gs[0, 0], projection=ccrs.Robinson()), d_glm_ice,
              CMAP_DIV_T.reversed(), TwoSlopeNorm(vmin=-90, vcenter=0, vmax=15), f"GLM v3.05: ΔIce (n = {len(d_glm_ice)})", "ΔIce duration (d yr$^{-1}$)", "a")
    map_panel(fig.add_subplot(gs[0, 1], projection=ccrs.Robinson()), d_ss_o2,
              CMAP_DIV_O2, TwoSlopeNorm(vmin=-12, vcenter=0, vmax=12), f"Simstrat: ΔO$_2$ min (−15, n={len(d_ss_o2)})", "ΔHypolimnetic O$_2$ (g m$^{-2}$)", "b")
    map_panel(fig.add_subplot(gs[0, 2], projection=ccrs.Robinson()), d_ss_an,
              CMAP_DIV_T, TwoSlopeNorm(vmin=-45, vcenter=0, vmax=45), f"Simstrat: ΔAnoxia (−40, n={len(d_ss_an)})", "ΔAnoxia duration (d yr$^{-1}$)", "c")

    # Row 1: Pairwise scatter correlations (GeoGate vs GLM ice, GeoGate vs Simstrat T_bot, GeoGate vs Simstrat ΔAnoxia @ -40)
    pairs = [
        ("d", "GeoGate vs. GLM: ΔIce duration", lake_delta(gg, "WINT_WARM_4C", "CTRL", -15.0, "ice_days", True),
         lake_delta(glm, "WINT_WARM_4C", "CTRL", -15.0, "ice_days", False), "GeoGate ΔIce (d yr$^{-1}$)", "GLM v3.05 ΔIce (d yr$^{-1}$)"),
        ("e", "GeoGate vs. Simstrat: ΔBottom T", lake_delta(gg, "WINT_WARM_4C", "CTRL", -15.0, "t_bot_sum", True),
         lake_delta(ss, "WINT_WARM_4C", "CTRL", -15.0, "t_bot_sum", True), "GeoGate ΔT$_{bot}$ (°C)", "Simstrat ΔT$_{bot}$ (°C)"),
        ("f", "GeoGate vs. Simstrat: ΔAnoxia (-40)", lake_delta(gg, "WINT_WARM_4C", "CTRL", -40.0, "anox1_days", True),
         lake_delta(ss, "WINT_WARM_4C", "CTRL", -40.0, "anox1_days", True), "GeoGate ΔAnoxia (d yr$^{-1}$)", "Simstrat ΔAnoxia (d yr$^{-1}$)"),
    ]
    for ci, (tag, tit, d1, d2, xl, yl) in enumerate(pairs):
        ax = fig.add_subplot(gs[1, ci])
        panel_tag(ax, tag, x=-0.16, y=1.06)
        ax.set_title(tit, loc="left", pad=8)
        m = d1.merge(d2, on="lake_id", suffixes=("_x", "_y")).merge(coh[["lake_id", "regime"]], on="lake_id")
        r_s, _ = stats.spearmanr(m["delta_x"], m["delta_y"])
        for reg in REGIME_ORDER:
            sub = m[m["regime"] == reg]
            ax.scatter(sub["delta_x"], sub["delta_y"], s=22, c=REGIME_COLORS[reg], alpha=0.80, edgecolors="#222222", lw=0.35, label=REGIME_TINY[reg])
        lo = min(float(m["delta_x"].quantile(0.01)), float(m["delta_y"].quantile(0.01))) * 1.1
        hi = max(float(m["delta_x"].quantile(0.99)), float(m["delta_y"].quantile(0.99))) * 1.1
        ax.plot([lo, hi], [lo, hi], color="#222222", lw=1.0, ls="--")
        ax.axhline(0, color="#666666", lw=0.7, ls=":"); ax.axvline(0, color="#666666", lw=0.7, ls=":")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.text(0.04, 0.95, f"N = {len(m)}\nSpearman r = {r_s:.3f}", transform=ax.transAxes, ha="left", va="top", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#0072B2", lw=0.8))
        if ci == 0:
            ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#BBBBBB", ncol=2, columnspacing=0.5)

    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig2_3Model_Global_Intercomparison"), dpi=350, min_print_pt=5.8)

if __name__ == "__main__":
    main()
