#!/usr/bin/env python3
"""Extended Data Figure 3: Global Spatial Allocation Across Benthic Demand (Fsed = -15, -40, -80)
and Optical Browning (kd = 0.25 vs 1.50) Gradients, plus Annual Anoxic Days Shift (261 Basins x 2 Engines).
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, CMAP_DIV_O2, CMAP_DIV_T,
    apply_nature_rc, panel_tag, style_robinson_ax, save_pub_fig,
)


def main():
    apply_nature_rc()
    p3 = pd.read_csv(os.path.join(DATA_DIR, "ng90_phase3_3model_paired_deltas_280lakes.csv"))

    fig = plt.figure(figsize=(12.6, 9.6))
    gs = gridspec.GridSpec(3, 3, wspace=0.10, hspace=0.32, left=0.04, right=0.97, top=0.94, bottom=0.05)

    norm_inv = TwoSlopeNorm(vmin=-6, vcenter=0.0, vmax=6)
    fseds = [(-15, "Low demand ($F_{sed}=-15$)"), (-40, "Moderate ($F_{sed}=-40$)"), (-80, "High demand ($F_{sed}=-80$)")]

    # Row 0 (a, b, c): GeoGate-Oxy Net Delta O2,min inventory across Fsed=-15, -40, -80
    for ci, (fs, lbl) in enumerate(fseds):
        ax = fig.add_subplot(gs[0, ci], projection=ccrs.Robinson())
        style_robinson_ax(ax, show_labels=True, label_size=5.0)
        panel_tag(ax, ["a", "b", "c"][ci], x=-0.04, y=1.05, fontsize=10.5)
        ax.set_title(f"GeoGate-Oxy: {lbl}", fontsize=7.4, fontweight="bold", loc="left", pad=4)
        sub = p3[(p3["model"] == "GeoGate_Oxy") & (p3["scenario"] == "WINT_WARM_4C") & (p3["fsed_mmol"] == fs)]
        sc = ax.scatter(sub["lon"], sub["lat"], s=18, c=sub["d_ls_o2_inv_min"].clip(-6, 6),
                        cmap=CMAP_DIV_O2, norm=norm_inv, ec="#1A1A1A", lw=0.25, alpha=0.92,
                        transform=ccrs.PlateCarree(), zorder=5)
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.048, pad=0.10, aspect=26, extend="both")
        cb.set_label("Net $\\Delta$O$_{2,min}$ inv. (g m$^{-2}$)", fontsize=5.8)
        cb.set_ticks([-6, -3, 0, 3, 6]); cb.ax.tick_params(labelsize=5.5)

    # Row 1 (d, e, f): Simstrat+AED2 Net Delta O2,min inventory across Fsed=-15, -40, -80
    for ci, (fs, lbl) in enumerate(fseds):
        ax = fig.add_subplot(gs[1, ci], projection=ccrs.Robinson())
        style_robinson_ax(ax, show_labels=True, label_size=5.0)
        panel_tag(ax, ["d", "e", "f"][ci], x=-0.04, y=1.05, fontsize=10.5)
        ax.set_title(f"Simstrat+AED2: {lbl}", fontsize=7.4, fontweight="bold", loc="left", pad=4)
        sub = p3[(p3["model"] == "Simstrat_AED2") & (p3["scenario"] == "WINT_WARM_4C") & (p3["fsed_mmol"] == fs)]
        sc = ax.scatter(sub["lon"], sub["lat"], s=18, c=sub["d_ls_o2_inv_min"].clip(-6, 6),
                        cmap=CMAP_DIV_O2, norm=norm_inv, ec="#1A1A1A", lw=0.25, alpha=0.92,
                        transform=ccrs.PlateCarree(), zorder=5)
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.048, pad=0.10, aspect=26, extend="both")
        cb.set_label("Net $\\Delta$O$_{2,min}$ inv. (g m$^{-2}$)", fontsize=5.8)
        cb.set_ticks([-6, -3, 0, 3, 6]); cb.ax.tick_params(labelsize=5.5)

    # Row 2 (g, h, i): Annual Anoxic Days Shift (2-engine mean) + Optical Browning Amplification (GeoGate & Simstrat)
    # g: Delta AnoxDays (+4C, Fsed=-40, 2-engine mean)
    ax_g = fig.add_subplot(gs[2, 0], projection=ccrs.Robinson())
    style_robinson_ax(ax_g, show_labels=True, label_size=5.0)
    panel_tag(ax_g, "g", x=-0.04, y=1.05, fontsize=10.5)
    ax_g.set_title("Annual anoxic days shift $\\Delta$AnoxDays ($F_{sed}=-40$)", fontsize=7.3, fontweight="bold", loc="left", pad=4)
    w4_40 = p3[(p3["scenario"] == "WINT_WARM_4C") & (p3["fsed_mmol"] == -40) & (p3["model"].isin(["GeoGate_Oxy", "Simstrat_AED2"]))]
    anox = w4_40.groupby("lake_id", as_index=False).agg(d_anox=("d_anox_days", "mean"), lat=("lat", "first"), lon=("lon", "first"))
    norm_ax = TwoSlopeNorm(vmin=-35, vcenter=0.0, vmax=55)
    sc_g = ax_g.scatter(anox["lon"], anox["lat"], s=18, c=anox["d_anox"].clip(-35, 55),
                        cmap=CMAP_DIV_T, norm=norm_ax, ec="#1A1A1A", lw=0.25, alpha=0.92,
                        transform=ccrs.PlateCarree(), zorder=5)
    cb_g = fig.colorbar(sc_g, ax=ax_g, orientation="horizontal", fraction=0.048, pad=0.10, aspect=26, extend="both")
    cb_g.set_label("$\\Delta$AnoxDays (d yr$^{-1}$; red = more anoxia)", fontsize=5.8)
    cb_g.set_ticks([-30, 0, 25, 50]); cb_g.ax.tick_params(labelsize=5.5)

    # h & i: Optical browning amplification (WINT4C_KD150 minus WINT4C_KD025) for GeoGate & Simstrat
    norm_br = TwoSlopeNorm(vmin=-10, vcenter=0.0, vmax=6)
    for ci, (mdl, lt, mlbl) in enumerate([("GeoGate_Oxy", "h", "GeoGate-Oxy"), ("Simstrat_AED2", "i", "Simstrat+AED2")], start=1):
        ax = fig.add_subplot(gs[2, ci], projection=ccrs.Robinson())
        style_robinson_ax(ax, show_labels=True, label_size=5.0)
        panel_tag(ax, lt, x=-0.04, y=1.05, fontsize=10.5)
        ax.set_title(f"Browning penalty ({mlbl}: $k_d$ 1.50 − 0.25)", fontsize=7.3, fontweight="bold", loc="left", pad=4)
        clr = p3[(p3["model"] == mdl) & (p3["scenario"] == "WINT4C_KD025") & (p3["fsed_mmol"] == -40)].set_index("lake_id")
        brn = p3[(p3["model"] == mdl) & (p3["scenario"] == "WINT4C_KD150") & (p3["fsed_mmol"] == -40)].set_index("lake_id")
        idx = clr.index.intersection(brn.index)
        diff_br = brn.loc[idx, "d_ls_o2_inv_min"] - clr.loc[idx, "d_ls_o2_inv_min"]
        sc = ax.scatter(clr.loc[idx, "lon"], clr.loc[idx, "lat"], s=18, c=diff_br.clip(-10, 6),
                        cmap=CMAP_DIV_O2, norm=norm_br, ec="#1A1A1A", lw=0.25, alpha=0.92,
                        transform=ccrs.PlateCarree(), zorder=5)
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.048, pad=0.10, aspect=26, extend="both")
        cb.set_label("Browning shift in $\\Delta$O$_{2,min}$ (g m$^{-2}$; red = worse)", fontsize=5.7)
        cb.set_ticks([-10, -5, 0, 5]); cb.ax.tick_params(labelsize=5.5)

    fig.suptitle("Extended Data Fig. 3 | Global Spatial Allocation Across Benthic Demand ($F_{sed}$), Anoxic Days & Optical Browning ($k_d$)",
                 fontsize=9.2, fontweight="bold", y=0.985)
    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig3_Global_Fsed_Browning_Allocation"))


if __name__ == "__main__":
    main()
