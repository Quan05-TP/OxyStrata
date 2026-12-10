#!/usr/bin/env python3
"""v6 Nature Water Extended Data Figure 4: Four Regional Zooms Across North America, Europe,
High-Asia / QTP, and Southern Hemisphere (Andes / New Zealand / Australia) — Showing All 397 Traceable-Optics
Lakes (circles) & 97 GRanD Reservoirs (triangles)!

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
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, CMAP_DIV_O2, apply_nature_rc, panel_tag, style_regional_ax, save_pub_fig
)

def main():
    FIG_W = 13.0
    apply_nature_rc(fig_w=FIG_W)

    coh = pd.read_csv(os.path.join(DATA_DIR, "v6_cohort_final_weather.csv"))
    gg = pd.read_csv(os.path.join(DATA_DIR, "v6_geogate_400basins_annual.csv"))
    sc = gg[(gg["scenario"] == "CTRL") & (gg["fsed_mmol"] == -40.0)].groupby("lake_id")["anox1_days"].mean()
    sw = gg[(gg["scenario"] == "WINT_WARM_4C") & (gg["fsed_mmol"] == -40.0)].groupby("lake_id")["anox1_days"].mean()
    m = (sw - sc).rename("delta").reset_index().merge(coh, on="lake_id")

    fig = plt.figure(figsize=(FIG_W, 9.6))
    gs = gridspec.GridSpec(2, 2, hspace=0.32, wspace=0.18, left=0.05, right=0.95, top=0.93, bottom=0.11)
    norm = TwoSlopeNorm(vmin=-45, vcenter=0.0, vmax=45)

    zooms = [
        (0, 0, "a", "North America (Rockies, NTL & US reservoirs)", [-130, -65, 25, 62]),
        (0, 1, "b", "Europe (Fennoscandia, Alps & Mediterranean)", [-10, 35, 36, 70]),
        (1, 0, "c", "High-Asia / QTP & East Asia", [72, 146, 24, 54]),
        (1, 1, "d", "Southern Hemisphere (Andes, NZ & Oceania; n=64)", [-82, 180, -56, -15]),
    ]
    sc_last = None
    for ri, ci, tag, tit, ext in zooms:
        ax = fig.add_subplot(gs[ri, ci], projection=ccrs.PlateCarree())
        style_regional_ax(ax, ext, show_labels=True)
        panel_tag(ax, tag, x=-0.06, y=1.05)
        ax.set_title(tit, loc="left", pad=8)
        nat = m[m["is_reservoir"] == 0]
        res = m[m["is_reservoir"] == 1]
        sc_last = ax.scatter(nat["lon"], nat["lat"], c=nat["delta"], cmap=CMAP_DIV_O2.reversed(), norm=norm, s=46, marker="o",
                             edgecolors="#222222", lw=0.45, alpha=0.92, transform=ccrs.PlateCarree(), zorder=4)
        ax.scatter(res["lon"], res["lat"], c=res["delta"], cmap=CMAP_DIV_O2.reversed(), norm=norm, s=68, marker="^",
                   edgecolors="#111111", lw=0.75, alpha=0.96, transform=ccrs.PlateCarree(), zorder=6)

    cax = fig.add_axes([0.22, 0.04, 0.56, 0.025])
    cb = fig.colorbar(sc_last, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("ΔAnnual anoxia duration (DO < 1 mg L$^{-1}$, d yr$^{-1}$, +4 °C Wint–Spr, $F_{sed}=-40$; circles = lakes, triangles = reservoirs)")

    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig4_Regional_Zooms_Replication"), dpi=350, min_print_pt=5.8)

if __name__ == "__main__":
    main()
