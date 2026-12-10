#!/usr/bin/env python3
"""Main Figure 2: Four-Regime Depth-Time Thermal & Dissolved-Oxygen Thermodynamics
(CTRL T(z,t), CTRL DO(z,t), +4C Winter-Spring Delta-DO(z,t) with Delta-T contours,
and +6C 5-day Summer Heatwave Thermocline Diode Delta-T(z,t)).
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_MAIN, CMAP_TEMP, CMAP_DO, CMAP_DIV_O2, CMAP_DIV_T,
    apply_nature_rc, panel_tag, save_pub_fig,
)


def compute_zth(T_prof, z_vec):
    """Compute daily thermocline depth (max |dT/dz| when T_surf - T_bot >= 2.0 C)."""
    n_t = T_prof.shape[0]
    zth = np.full(n_t, np.nan)
    dz = np.diff(z_vec)
    z_mid = 0.5 * (z_vec[:-1] + z_vec[1:])
    for t in range(n_t):
        if T_prof[t, 0] - T_prof[t, -1] >= 2.0:
            dtdz = np.abs(np.diff(T_prof[t]) / np.maximum(dz, 1e-6))
            zth[t] = z_mid[int(np.argmax(dtdz))]
    return zth


def main():
    apply_nature_rc(fig_w=13.2)
    dat = np.load(os.path.join(DATA_DIR, "v6_focal_8basin_profiles.npz"), allow_pickle=True)
    lake_ids = list(dat["lake_ids"])
    combos = list(dat["combos"])
    doy = dat["doy_2019"]
    z_grid = dat["z_grid"]

    # 4 strongly stratified global sentinel lakes spanning all 4 thermal regimes
    chosen = [
        ("OLDPHY:PILLA_153:109", "Cold-Boreal Long-Ice\nLake Pielinen (Finland, 63.3°N)", "#0072B2"),
        ("US_EXTRA:Dillon_CO",   "High-Alpine (2,751 m)\nDillon Basin (Rockies, USA)", "#7E57C2"),
        ("NTL:ME",               "Temperate–Boreal\nLake Mendota (USA, 43.1°N)", "#E69F00"),
        ("OLDPHY:PILLA_153:14",  "Warm-Monomictic\nLake Biwa (Japan, 35.2°N)", "#D55E00"),
    ]

    i_ctrl = combos.index("CTRL_F15")
    i_wint = combos.index("WINT_WARM_4C_F15")
    i_hw6  = combos.index("SUMMER_HW5_6C_F15")

    T_clim = dat["T_clim"]
    O_clim = dat["O_clim"]
    I_clim = dat["I_clim"]
    T_19   = dat["T_2019"]
    O_19   = dat["O_2019"]

    fig = plt.figure(figsize=(13.2, 9.6))
    gs = gridspec.GridSpec(4, 5, width_ratios=[1, 1, 1, 1, 0.055], height_ratios=[1, 1, 1, 1],
                           wspace=0.24, hspace=0.34, left=0.06, right=0.91, top=0.885, bottom=0.06)

    month_doys = [1, 60, 121, 182, 244, 305]
    month_lbls = ["Jan", "Mar", "May", "Jul", "Sep", "Nov"]
    hw_doys = [182, 197, 213, 228, 244, 259, 274]
    hw_lbls = ["Jul 1", "Jul 16", "Aug 1", "Aug 16", "Sep 1", "Sep 16", "Oct 1"]

    row_letters = [["a", "b", "c", "d"], ["e", "f", "g", "h"], ["i", "j", "k", "l"], ["m", "n", "o", "p"]]
    mappables = [None] * 4

    for col, (lid, title, reg_col) in enumerate(chosen):
        j = lake_ids.index(lid)
        z = z_grid[j]
        z_top, z_bot = float(z[0]), float(z[-1])
        T_c = T_clim[i_ctrl, j]
        O_c = O_clim[i_ctrl, j]
        I_c = I_clim[i_ctrl, j]
        T_w = T_clim[i_wint, j]
        O_w = O_clim[i_wint, j]
        I_w = I_clim[i_wint, j]

        dO_w = O_w - O_c
        dT_w = T_w - T_c
        zth_c = compute_zth(T_c, z)

        # 2019 acute 5-day heatwave anomaly
        T_19c = T_19[i_ctrl, j]
        dT_h = T_19[i_hw6, j] - T_19c
        dO_h = O_19[i_hw6, j] - O_19[i_ctrl, j]
        zth_19 = compute_zth(T_19c, z)

        iced_c = doy[(doy <= 245) & (I_c >= 0.01)]
        iced_w = doy[(doy <= 245) & (I_w >= 0.01)]
        io_c = int(iced_c[-1] + 1) if len(iced_c) else None
        io_w = int(iced_w[-1] + 1) if len(iced_w) else None

        D_full, Z_full = np.meshgrid(doy, z, indexing="ij")

        # ---- ROW 0: CTRL T(z,t) (8-yr clim) ----
        ax0 = fig.add_subplot(gs[0, col])
        im0 = ax0.pcolormesh(D_full, Z_full, T_c, cmap=CMAP_TEMP, vmin=0, vmax=27, shading="gouraud", rasterized=True)
        mappables[0] = im0
        ax0.plot(doy, zth_c, color="white", lw=1.0, ls="--", alpha=0.92)
        ice_mask = I_c >= 0.01
        if np.any(ice_mask):
            ax0.fill_between(doy, z_top, np.where(ice_mask, z_top + 0.075 * (z_bot - z_top), np.nan),
                             color="#DDF2FD", edgecolor="#2B7BBA", lw=0.45, zorder=5)
        ax0.set_ylim(z_bot, z_top)
        ax0.set_xlim(1, 365)
        ax0.set_xticks(month_doys); ax0.set_xticklabels([])
        ax0.set_title(title, fontsize=7.6, fontweight="bold", color=reg_col, pad=7)
        panel_tag(ax0, row_letters[0][col], x=-0.10, y=1.04, fontsize=9.5)
        if col == 0:
            ax0.set_ylabel("CTRL Temp.\nDepth (m)", fontsize=7.3, fontweight="bold")
        n_ice = int(np.sum(ice_mask))
        ax0.text(0.97, 0.07, f"Ice: {n_ice} d" if n_ice > 0 else "Ice-free",
                 transform=ax0.transAxes, ha="right", va="bottom", fontsize=6.0, fontweight="bold",
                 color="#111111", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#888888", lw=0.4, alpha=0.88))

        # ---- ROW 1: CTRL DO(z,t) (8-yr clim) ----
        ax1 = fig.add_subplot(gs[1, col])
        im1 = ax1.pcolormesh(D_full, Z_full, O_c, cmap=CMAP_DO, vmin=0, vmax=13.5, shading="gouraud", rasterized=True)
        mappables[1] = im1
        ax1.plot(doy, zth_c, color="white", lw=0.95, ls="--", alpha=0.88)
        if np.any(ice_mask):
            ax1.fill_between(doy, z_top, np.where(ice_mask, z_top + 0.065 * (z_bot - z_top), np.nan),
                             color="#E6F5FC", edgecolor="#2B7BBA", lw=0.4, zorder=5)
        ax1.set_ylim(z_bot, z_top)
        ax1.set_xlim(1, 365)
        ax1.set_xticks(month_doys); ax1.set_xticklabels([])
        panel_tag(ax1, row_letters[1][col], x=-0.10, y=1.04, fontsize=9.5)
        if col == 0:
            ax1.set_ylabel("CTRL DO\nDepth (m)", fontsize=7.3, fontweight="bold")
        bot_m = z >= max(z[-1] - 2.0, 0.78 * z[-1])
        ls_m = (doy >= 196) & (doy <= 258)
        ctrl_min = float(np.min(O_c[ls_m][:, bot_m].mean(axis=1)))
        ax1.text(0.97, 0.07, f"LS min DO: {ctrl_min:.1f} mg L$^{{-1}}$",
                 transform=ax1.transAxes, ha="right", va="bottom", fontsize=5.9, fontweight="bold",
                 color="#111111", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#888888", lw=0.4, alpha=0.88))

        # ---- ROW 2: +4C WINTER-SPRING DELTA DO(z,t) + DELTA T CONTOURS (8-yr clim) ----
        ax2 = fig.add_subplot(gs[2, col])
        norm_o2 = TwoSlopeNorm(vmin=-2.6, vcenter=0.0, vmax=2.6)
        im2 = ax2.pcolormesh(D_full, Z_full, dO_w, cmap=CMAP_DIV_O2, norm=norm_o2, shading="gouraud", rasterized=True)
        mappables[2] = im2
        cs = ax2.contour(D_full, Z_full, dT_w, levels=[1.0, 2.0, 3.0], colors=["#2A2A2A"], linewidths=0.55, alpha=0.75)
        ax2.clabel(cs, fmt="+%.0f°", fontsize=5.2, inline=True, inline_spacing=2)
        if io_c is not None and io_w is not None:
            ax2.axvline(io_c, color="#333333", lw=0.75, ls=":", alpha=0.85)
            ax2.axvline(io_w, color="#0B5394", lw=0.9, ls="-", alpha=0.85)
            ax2.annotate("", xy=(io_w, z_top + 0.14 * (z_bot - z_top)),
                         xytext=(io_c, z_top + 0.14 * (z_bot - z_top)),
                         arrowprops=dict(arrowstyle="-|>", color="#0B5394", lw=1.05))
        ax2.set_ylim(z_bot, z_top)
        ax2.set_xlim(1, 365)
        ax2.set_xticks(month_doys); ax2.set_xticklabels(month_lbls, fontsize=6.6)
        panel_tag(ax2, row_letters[2][col], x=-0.10, y=1.04, fontsize=9.5)
        if col == 0:
            ax2.set_ylabel("+4 °C Wint–Spr\nDepth (m)", fontsize=7.3, fontweight="bold")
        d_min = float(np.min(O_w[ls_m][:, bot_m].mean(axis=1)) - ctrl_min)
        sign_col = "#0D4F8B" if d_min >= 0.05 else ("#666666" if abs(d_min) < 0.08 else "#9E1B1B")
        ax2.text(0.97, 0.07, f"$\\Delta$DO$_{{bot}}$: {d_min:+.2f} mg L$^{{-1}}$",
                 transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.0, fontweight="bold",
                 color=sign_col, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=sign_col, lw=0.55, alpha=0.93))

        # ---- ROW 3: +6C 5-D SUMMER HEATWAVE (DOY 206-210 = JUL 25-29, ZOOMED JUL 1 - OCT 1) ----
        ax3 = fig.add_subplot(gs[3, col])
        m_hw = (doy >= 182) & (doy <= 274)
        D_hw, Z_hw = np.meshgrid(doy[m_hw], z, indexing="ij")
        norm_t = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=3.0)
        im3 = ax3.pcolormesh(D_hw, Z_hw, dT_h[m_hw], cmap=CMAP_DIV_T, norm=norm_t, shading="gouraud", rasterized=True)
        mappables[3] = im3
        ax3.plot(doy[m_hw], zth_19[m_hw], color="#111111", lw=1.15, ls="--")
        ax3.axvspan(206, 210, color="#D55E00", alpha=0.16, zorder=4)
        ax3.axvline(206, color="#8B2500", lw=0.65, ls=":")
        ax3.axvline(210, color="#8B2500", lw=0.65, ls=":")
        ax3.set_ylim(z_bot, z_top)
        ax3.set_xlim(182, 274)
        ax3.set_xticks([182, 213, 244])
        ax3.set_xticklabels(["Jul 1", "Aug 1", "Sep 1"])
        panel_tag(ax3, row_letters[3][col], x=-0.10, y=1.04, fontsize=9.5)
        if col == 0:
            ax3.set_ylabel("+6 °C 5-d HW\nDepth (m)", fontsize=7.3, fontweight="bold")
            ax3.text(213, z_top + 0.36 * (z_bot - z_top), "Jul 25–29\n+6 °C",
                     ha="left", va="top", fontsize=5.5, fontweight="bold", color="#8B2500",
                     bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))
        hw10 = (doy >= 206) & (doy <= 220)
        dts = float(np.max(dT_h[(doy >= 206) & (doy <= 210), 0]))
        dtb = float(np.mean(dT_h[hw10][:, bot_m]))
        dob = float(np.mean(dO_h[hw10][:, bot_m]))
        ax3.text(0.97, 0.07, f"Peak $\\Delta T_{{surf}}$: +{dts:.1f}°C\n$\\Delta T_{{bot}}$: {dtb:+.2f}°C · $\\Delta$DO: {dob:+.3f}",
                 transform=ax3.transAxes, ha="right", va="bottom", fontsize=5.6, fontweight="bold",
                 color="#111111", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#444444", lw=0.45, alpha=0.93))

    cb_specs = [
        (0, "Water temp.\n$T$ (°C)", [0, 9, 18, 27]),
        (1, "Dissolved O$_2$\nDO (mg L$^{-1}$)", [0, 3, 6, 9, 12]),
        (2, "+4 °C Wint–Spr\n$\\Delta$DO (mg L$^{-1}$)", [-2.5, -1.25, 0, 1.25, 2.5]),
        (3, "+6 °C 5-d HW\n$\\Delta T$ (°C)", [-0.5, 0, 1.0, 2.0, 3.0]),
    ]
    for r_i, lbl, ticks in cb_specs:
        cax = fig.add_subplot(gs[r_i, 4])
        cb = fig.colorbar(mappables[r_i], cax=cax, orientation="vertical", extend="both" if r_i >= 2 else "max")
        cb.set_label(lbl, fontsize=7.0, fontweight="bold", labelpad=4)
        cb.set_ticks(ticks)
        cb.ax.tick_params(labelsize=6.5)

    fig.suptitle("Depth–Time Thermal & Dissolved-Oxygen Fingerprints Across Global Climate Regimes (8-yr Clim. & 2019 HW, $F_{sed}=-15$ mmol m$^{-2}$ d$^{-1}$)",
                 fontsize=9.1, fontweight="bold", y=0.985)

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig2_DepthTime_Thermodynamics"))


if __name__ == "__main__":
    main()
