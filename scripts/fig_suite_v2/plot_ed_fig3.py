#!/usr/bin/env python3
"""v6 Nature Water Extended Data Figure 3: Global Fsed (-15/-40/-80) & Optical Browning (kd=0.25 vs 1.50)
Spatial Allocation Across All 397 Traceable-Optics Basins (GeoGate-Oxy & Simstrat+AED2).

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
    DATA_DIR, OUT_ED, REGIME_ORDER, REGIME_TINY, REGIME_COLORS, CMAP_DIV_O2,
    apply_nature_rc, panel_tag, style_robinson_ax, save_pub_fig
)

def lake_delta(df, scen_w, scen_c, fs, col="ls_o2_inv_min"):
    sc = df[(df["scenario"] == scen_c) & (df["fsed_mmol"] == fs)].groupby("lake_id")[col].mean()
    sw = df[(df["scenario"] == scen_w) & (df["fsed_mmol"] == fs)].groupby("lake_id")[col].mean()
    idx = sc.index.intersection(sw.index)
    return (sw.loc[idx] - sc.loc[idx]).rename("delta").reset_index()

def main():
    FIG_W = 13.4
    apply_nature_rc(fig_w=FIG_W)

    coh = pd.read_csv(os.path.join(DATA_DIR, "v6_cohort_final_weather.csv"))
    gg = pd.read_csv(os.path.join(DATA_DIR, "v6_geogate_400basins_annual.csv"))
    ss = pd.read_csv(os.path.join(DATA_DIR, "v6_simstrat_aed2_400basins_annual.csv"))

    fig = plt.figure(figsize=(FIG_W, 10.2))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.05, 1.05], hspace=0.38, wspace=0.26,
                           left=0.04, right=0.98, top=0.93, bottom=0.07)

    norm = TwoSlopeNorm(vmin=-12, vcenter=0.0, vmax=12)
    specs = [
        (0, 0, "a", "Low demand ($F_{sed}=-15$)", lake_delta(gg, "WINT_WARM_4C", "CTRL", -15.0)),
        (0, 1, "b", "Moderate demand ($F_{sed}=-40$)", lake_delta(gg, "WINT_WARM_4C", "CTRL", -40.0)),
        (0, 2, "c", "High demand ($F_{sed}=-80$)", lake_delta(gg, "WINT_WARM_4C", "CTRL", -80.0)),
        (1, 0, "d", "Clear ($k_d=0.25$ m$^{-1}$; $F_{sed}=-40$)", lake_delta(gg, "WINT_WARM_4C_KD0.25", "CTRL_KD0.25", -40.0)),
        (1, 1, "e", "Browned ($k_d=1.50$ m$^{-1}$; $F_{sed}=-40$)", lake_delta(gg, "WINT_WARM_4C_KD1.50", "CTRL_KD1.50", -40.0)),
    ]
    for r_i, c_i, tag, tit, df_d in specs:
        ax = fig.add_subplot(gs[r_i, c_i], projection=ccrs.Robinson())
        style_robinson_ax(ax, show_labels=False)
        panel_tag(ax, tag, x=-0.10, y=1.08)
        ax.set_title(tit, loc="left", pad=8)
        m = df_d.merge(coh, on="lake_id")
        sc = ax.scatter(m["lon"], m["lat"], c=m["delta"], cmap=CMAP_DIV_O2, norm=norm, s=24, edgecolors="#222222", lw=0.35, alpha=0.90, transform=ccrs.PlateCarree(), zorder=4)
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", pad=0.05, fraction=0.055, aspect=25, extend="both")
        cb.set_label("ΔHypolimnetic O$_2$ min (g m$^{-2}$)")

    # Panel f: Share of basins with net O2 gain (> +0.1 g m-2) across Clear vs Browned in GeoGate & Simstrat!
    ax_f = fig.add_subplot(gs[1, 2])
    panel_tag(ax_f, "f", x=-0.16, y=1.06)
    ax_f.set_title("Browning erosion of O$_2$ gain (>+0.1 g m$^{-2}$)", loc="left", pad=8)

    x_r = np.arange(len(REGIME_ORDER)); w = 0.20
    bars_spec = [
        (gg, "WINT_WARM_4C_KD0.25", "CTRL_KD0.25", "#0072B2", "GeoGate Clear (0.25)"),
        (gg, "WINT_WARM_4C_KD1.50", "CTRL_KD1.50", "#D55E00", "GeoGate Brown (1.50)"),
        (ss, "WINT_WARM_4C_KD0.25", "CTRL_KD0.25", "#56B4E9", "Simstrat Clear (0.25)"),
        (ss, "WINT_WARM_4C_KD1.50", "CTRL_KD1.50", "#E69F00", "Simstrat Brown (1.50)"),
    ]
    for bi, (dfe, sw, sc, col, lbl) in enumerate(bars_spec):
        d = lake_delta(dfe, sw, sc, -40.0).merge(coh[["lake_id", "regime"]], on="lake_id")
        pcts = [100.0 * float((d.loc[d["regime"] == r, "delta"] > 0.1).mean()) for r in REGIME_ORDER]
        ax_f.bar(x_r + (bi - 1.5) * w, pcts, width=w, color=col, edgecolor="#111111", lw=0.5, label=lbl)
    ax_f.set_xticks(x_r); ax_f.set_xticklabels(["Boreal–\nArctic", "Alpine", "Temp–\nBoreal", "Warm–\nMono"])
    ax_f.set_ylabel("Basins with net O$_2$ gain (%)")
    ax_f.set_ylim(0, 108)
    ax_f.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_f.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig3_Global_Fsed_Browning_Allocation"), dpi=350, min_print_pt=5.8)

if __name__ == "__main__":
    main()
