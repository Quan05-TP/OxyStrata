#!/usr/bin/env python3
"""Main Figure 5: Global Spatial Allocation of Thermal & Stratification Responses Across
261 Audited Basins x 3 Independent PDE Engines (Woolway Robinson & North Polar Stereographic Style).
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
    DATA_DIR, OUT_MAIN, MODEL_COLORS,
    CMAP_TEMP, CMAP_ICE, CMAP_DIV_T,
    apply_nature_rc, panel_tag, style_robinson_ax, style_polar_ax, save_pub_fig,
)


def main():
    apply_nature_rc()
    coh = pd.read_csv(os.path.join(DATA_DIR, "ng90_cohort_280lakes_global.csv"))
    p3 = pd.read_csv(os.path.join(DATA_DIR, "ng90_phase3_3model_paired_deltas_280lakes.csv"))
    diode = pd.read_csv(os.path.join(DATA_DIR, "ng90_phase3_stratification_diode_280lakes.csv"))

    w4 = p3[(p3["scenario"] == "WINT_WARM_4C") & ((p3["fsed_mmol"] == -40) | (p3["model"] == "GLM_v305"))]
    ens_w4 = w4.groupby("lake_id", as_index=False).agg(
        ctrl_iceoff_doy=("ctrl_iceoff_doy", "mean"),
        d_iceoff_doy=("d_iceoff_doy", "mean"),
        ctrl_ice_days=("ctrl_ice_days", "mean"),
        d_ls_qh_mjm2=("d_ls_qh_mjm2", "mean"),
        d_ls_t_bot=("d_ls_t_bot", "mean"),
        d_ls_t_surf=("d_ls_t_surf", "mean"),
    ).merge(coh[["lake_id", "lat", "lon", "H", "elev_m", "t_wint_C", "t_sum_C", "regime"]], on="lake_id")

    hw6 = p3[(p3["scenario"] == "SUMMER_HW5_6C") & ((p3["fsed_mmol"] == -15) | (p3["model"] == "GLM_v305"))]
    ens_hw6 = hw6.groupby("lake_id", as_index=False).agg(
        d_hw10_t_surf=("d_hw10_t_surf", "mean"),
        d_hw10_t_bot=("d_hw10_t_bot", "mean"),
    ).merge(coh[["lake_id", "lat", "lon", "H", "regime"]], on="lake_id")

    fig = plt.figure(figsize=(12.4, 9.8))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[1.55, 1.0], hspace=0.22,
                                 left=0.04, right=0.97, top=0.95, bottom=0.05)

    # ================= TOP 2x2: GLOBAL ROBINSON MAPS =================
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_outer[0], wspace=0.10, hspace=0.30)

    # Panel a: Ice-off advance
    ax_a = fig.add_subplot(gs_top[0, 0], projection=ccrs.Robinson())
    style_robinson_ax(ax_a, show_labels=True, label_size=5.6)
    panel_tag(ax_a, "a", x=-0.04, y=1.04, fontsize=10.5)
    ax_a.set_title("Ice-off advance under +4 °C winter–spring warming (3-model mean)", fontsize=7.8, fontweight="bold", loc="left", pad=5)
    no_ice = ens_w4[ens_w4["d_iceoff_doy"].isna()]
    has_ice = ens_w4[ens_w4["d_iceoff_doy"].notna()]
    ax_a.scatter(no_ice["lon"], no_ice["lat"], s=14, facecolors="#E0E0E0", edgecolors="#777777",
                 linewidths=0.35, alpha=0.65, transform=ccrs.PlateCarree(), zorder=3)
    sc_a = ax_a.scatter(has_ice["lon"], has_ice["lat"], s=25, c=has_ice["d_iceoff_doy"].clip(-45, 0),
                        cmap=CMAP_ICE, vmin=-45, vmax=0, edgecolors="#1A1A1A", linewidths=0.32,
                        alpha=0.92, transform=ccrs.PlateCarree(), zorder=5)
    cb_a = fig.colorbar(sc_a, ax=ax_a, orientation="horizontal", fraction=0.042, pad=0.095, aspect=34, extend="min")
    cb_a.set_label("$\\Delta$Ice-off date (days; negative = earlier; grey = ice-free)", fontsize=6.5)
    cb_a.set_ticks([-45, -30, -15, 0]); cb_a.ax.tick_params(labelsize=6.1)

    # Panel b: Late-summer deep heat injection Delta Q_h (tighter vmax=60 for rich global contrast!)
    ax_b = fig.add_subplot(gs_top[0, 1], projection=ccrs.Robinson())
    style_robinson_ax(ax_b, show_labels=True, label_size=5.6)
    panel_tag(ax_b, "b", x=-0.04, y=1.04, fontsize=10.5)
    ax_b.set_title("Late-summer deep heat injection $\\Delta Q_h$ (+4 °C winter–spring)", fontsize=7.8, fontweight="bold", loc="left", pad=5)
    norm_qh = TwoSlopeNorm(vmin=-10, vcenter=0.0, vmax=65)
    sc_b = ax_b.scatter(ens_w4["lon"], ens_w4["lat"], s=25, c=ens_w4["d_ls_qh_mjm2"].clip(-10, 65),
                        cmap=CMAP_DIV_T, norm=norm_qh, edgecolors="#1A1A1A", linewidths=0.32,
                        alpha=0.92, transform=ccrs.PlateCarree(), zorder=5)
    cb_b = fig.colorbar(sc_b, ax=ax_b, orientation="horizontal", fraction=0.042, pad=0.095, aspect=34, extend="both")
    cb_b.set_label("Hypolimnetic heat anomaly $\\Delta Q_h$ (MJ m$^{-2}$)", fontsize=6.5)
    cb_b.set_ticks([-10, 0, 20, 40, 60]); cb_b.ax.tick_params(labelsize=6.1)

    # Panel c: Late-summer bottom warming Delta T_bot
    ax_c = fig.add_subplot(gs_top[1, 0], projection=ccrs.Robinson())
    style_robinson_ax(ax_c, show_labels=True, label_size=5.6)
    panel_tag(ax_c, "c", x=-0.04, y=1.04, fontsize=10.5)
    ax_c.set_title("Late-summer bottom warming $\\Delta T_{bot}$ (+4 °C winter–spring)", fontsize=7.8, fontweight="bold", loc="left", pad=5)
    norm_tb = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=3.0)
    sc_c = ax_c.scatter(ens_w4["lon"], ens_w4["lat"], s=25, c=ens_w4["d_ls_t_bot"].clip(-0.5, 3.0),
                        cmap=CMAP_DIV_T, norm=norm_tb, edgecolors="#1A1A1A", linewidths=0.32,
                        alpha=0.92, transform=ccrs.PlateCarree(), zorder=5)
    cb_c = fig.colorbar(sc_c, ax=ax_c, orientation="horizontal", fraction=0.042, pad=0.095, aspect=34, extend="both")
    cb_c.set_label("Bottom water temperature shift $\\Delta T_{bot}$ (°C)", fontsize=6.5)
    cb_c.set_ticks([-0.5, 0, 1.0, 2.0, 3.0]); cb_c.ax.tick_params(labelsize=6.1)

    # Panel d: Acute 5-d +6C HW surface heating
    ax_d = fig.add_subplot(gs_top[1, 1], projection=ccrs.Robinson())
    style_robinson_ax(ax_d, show_labels=True, label_size=5.6)
    panel_tag(ax_d, "d", x=-0.04, y=1.04, fontsize=10.5)
    ax_d.set_title("Acute 5-d +6 °C summer heatwave: surface warming $\\Delta T_{surf}$ (vs. shielded depth)", fontsize=7.8, fontweight="bold", loc="left", pad=5)
    sc_d = ax_d.scatter(ens_hw6["lon"], ens_hw6["lat"], s=25, c=ens_hw6["d_hw10_t_surf"].clip(0, 3.2),
                        cmap=CMAP_TEMP, vmin=0, vmax=3.2, edgecolors="#1A1A1A", linewidths=0.32,
                        alpha=0.92, transform=ccrs.PlateCarree(), zorder=5)
    cb_d = fig.colorbar(sc_d, ax=ax_d, orientation="horizontal", fraction=0.042, pad=0.095, aspect=34, extend="max")
    cb_d.set_label("10-d epilimnetic warming $\\Delta T_{surf}$ (°C); stratified deep $\\Delta T_{bot}$ median = +0.00 °C", fontsize=6.4)
    cb_d.set_ticks([0, 0.8, 1.6, 2.4, 3.2]); cb_d.ax.tick_params(labelsize=6.1)

    # ================= BOTTOM ROW: POLAR MAPS + DRIVER SCATTER + ZERO-FLOOR-FREE DIODE =================
    # Explicit spacer column between Panel g (with its vertical cbar) and Panel h!
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs_outer[1], width_ratios=[1.0, 1.0, 1.15, 0.16, 1.08], wspace=0.26)

    nh = ens_w4[ens_w4["lat"] >= 30.0].copy()
    nh_ice = nh[nh["ctrl_iceoff_doy"].notna()]

    # Panel e: North Polar Stereographic — Baseline ice-off DOY
    ax_e = fig.add_subplot(gs_bot[0], projection=ccrs.NorthPolarStereo())
    style_polar_ax(ax_e, min_lat=30.0)
    panel_tag(ax_e, "e", x=-0.08, y=1.05, fontsize=10.5)
    ax_e.set_title("Baseline ice-off onset\n(NH $\\geq$ 30°N)", fontsize=7.6, fontweight="bold", pad=4)
    sc_e = ax_e.scatter(nh_ice["lon"], nh_ice["lat"], s=24, c=nh_ice["ctrl_iceoff_doy"].clip(60, 200),
                        cmap="viridis_r", vmin=60, vmax=200, edgecolors="#1A1A1A", linewidths=0.3,
                        transform=ccrs.PlateCarree(), zorder=5)
    cb_e = fig.colorbar(sc_e, ax=ax_e, orientation="horizontal", fraction=0.056, pad=0.04, aspect=20, extend="both")
    cb_e.set_label("Ice-off date (DOY)", fontsize=6.5)
    cb_e.set_ticks([60, 100, 140, 180]); cb_e.ax.tick_params(labelsize=6.0)

    # Panel f: North Polar Stereographic — Cold-season air temp
    ax_f = fig.add_subplot(gs_bot[1], projection=ccrs.NorthPolarStereo())
    style_polar_ax(ax_f, min_lat=30.0)
    panel_tag(ax_f, "f", x=-0.08, y=1.05, fontsize=10.5)
    ax_f.set_title("Cold-season air temp.\n($T_{win}$, NH $\\geq$ 30°N)", fontsize=7.6, fontweight="bold", pad=4)
    norm_tw = TwoSlopeNorm(vmin=-35, vcenter=0.0, vmax=12)
    sc_f = ax_f.scatter(nh["lon"], nh["lat"], s=24, c=nh["t_wint_C"].clip(-35, 12),
                        cmap=CMAP_DIV_T, norm=norm_tw, edgecolors="#1A1A1A", linewidths=0.3,
                        transform=ccrs.PlateCarree(), zorder=5)
    cb_f = fig.colorbar(sc_f, ax=ax_f, orientation="horizontal", fraction=0.056, pad=0.04, aspect=20, extend="both")
    cb_f.set_label("Cold-season $T_{win}$ (°C)", fontsize=6.5)
    cb_f.set_ticks([-30, -15, 0, 10]); cb_f.ax.tick_params(labelsize=6.0)

    # Panel g: Nonlinear physical driver scatter (with clean right vertical cbar + spacer col!)
    ax_g = fig.add_subplot(gs_bot[2])
    panel_tag(ax_g, "g", x=-0.18, y=1.05, fontsize=10.5)
    sc_g = ax_g.scatter(nh_ice["t_wint_C"], nh_ice["ctrl_iceoff_doy"], s=22,
                        c=np.log10(nh_ice["H"].clip(8, 250)), cmap="viridis",
                        edgecolors="#222222", linewidths=0.28, alpha=0.88)
    x_s = np.linspace(nh_ice["t_wint_C"].min(), nh_ice["t_wint_C"].max(), 100)
    coef = np.polyfit(nh_ice["t_wint_C"], nh_ice["ctrl_iceoff_doy"], 2)
    ax_g.plot(x_s, np.polyval(coef, x_s), color="#222222", lw=1.1, ls="--", alpha=0.8)
    cb_g = fig.colorbar(sc_g, ax=ax_g, orientation="vertical", fraction=0.065, pad=0.04)
    cb_g.set_label("Max depth $H$ (m)", fontsize=6.4, labelpad=2)
    cb_g.set_ticks([1.0, 1.5, 2.0]); cb_g.set_ticklabels(["10", "32", "100"])
    cb_g.ax.tick_params(labelsize=6.0)
    ax_g.set_xlabel("Cold-season air temp. $T_{win}$ (°C)", fontsize=7.0)
    ax_g.set_ylabel("Baseline ice-off onset (DOY)", fontsize=7.0)
    ax_g.set_title("Thermal control of ice-off gate", fontsize=7.5, fontweight="bold", loc="left", pad=4)
    ax_g.set_ylim(45, 215)

    # Panel h: Zero-floor-free +6C 5-day heatwave shielding on headline late-summer min DO!
    ax_h = fig.add_subplot(gs_bot[4])
    panel_tag(ax_h, "h", x=-0.20, y=1.05, fontsize=10.5)
    d15 = diode[(diode["fsed_mmol"] == -15) & (diode["ctrl_oxy_ge_05"] == True) & (diode["ctrl_dt_strat_C"] >= 5.0)]
    for mdl, col, mk, lbl_s in [
        ("GeoGate_Oxy", MODEL_COLORS["GeoGate_Oxy"], "o", "GeoGate-Oxy"),
        ("Simstrat_AED2", MODEL_COLORS["Simstrat_AED2"], "^", "Simstrat+AED2"),
    ]:
        dm = d15[d15["model"] == mdl]
        med = float(dm["d_ls_do_bot_min"].median())
        ax_h.scatter(dm["d_hw10_t_surf"], dm["d_ls_do_bot_min"].clip(-0.45, 0.25), s=18, marker=mk, c=col, alpha=0.72,
                     edgecolors="white", linewidths=0.25, label=f"{lbl_s} (n={len(dm)}, med {med:+.4f})")
    ax_h.axhline(0.0, color="#222222", lw=0.75, ls="--")
    ax_h.axhspan(-0.15, 0.15, color="#B0C4DE", alpha=0.22, zorder=0)
    ax_h.set_ylim(-0.47, 0.30)
    ax_h.set_xlim(0.3, 3.6)
    ax_h.set_xlabel("Heatwave surface $\\Delta T_{surf}$ (°C)", fontsize=7.0)
    ax_h.set_ylabel("Late-summer min $\\Delta$DO$_{bot}$ (mg L$^{-1}$)", fontsize=7.0)
    ax_h.set_title("Zero-floor-free HW diode ($F_{sed}=-15$)", fontsize=7.4, fontweight="bold", loc="left", pad=4)
    ax_h.legend(loc="upper left", fontsize=5.8, handletextpad=0.3)
    ax_h.text(0.97, 0.69, "$\\pm 0.15$ mg L$^{-1}$ band", transform=ax_h.transAxes,
              ha="right", va="bottom", fontsize=5.6, color="#3A5470", fontweight="bold")

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig5_Global_Thermal_Allocation"))


if __name__ == "__main__":
    main()
