#!/usr/bin/env python3
"""Extended Data Figure 1: Complementary 4-Basin Depth-Time Thermal, Optical Browning (kd=0.25 -> 1.50),
Weak-Stratification Boundary Case (Tibetan Plateau Ngoring), and 365-Day Bottom O2 Trajectories.
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, CMAP_TEMP, CMAP_DIV_O2, CMAP_DIV_T,
    apply_nature_rc, panel_tag, save_pub_fig,
)
from plot_main_fig2 import compute_zth


def main():
    apply_nature_rc(fig_w=13.0)
    dat = np.load(os.path.join(DATA_DIR, "v6_focal_8basin_profiles.npz"), allow_pickle=True)
    lake_ids = list(dat["lake_ids"])
    combos = list(dat["combos"])
    doy = dat["doy_2019"]
    z_grid = dat["z_grid"]

    i_c15  = combos.index("CTRL_F15")
    i_w15  = combos.index("WINT_WARM_4C_F15")
    i_hw15 = combos.index("SUMMER_HW5_6C_F15")
    i_kd025 = combos.index("CTRL_KD025_F40")
    i_kd150 = combos.index("CTRL_KD150_F40")
    i_wkd150 = combos.index("WINT4C_KD150_F40")

    T_clim, O_clim, I_clim = dat["T_clim"], dat["O_clim"], dat["I_clim"]
    T_19, O_19 = dat["T_2019"], dat["O_2019"]
    sib_ice_d = int(np.sum(I_clim[i_c15, lake_ids.index("HL_137999")] >= 0.01))

    chosen = [
        ("HL_137999",  f"High-Arctic ({sib_ice_d}-d Ice)\nSiberia HL_137999 (68.4°N)", "#1B7898"),
        ("L13K_3064",  "Polymictic Alpine (4,267 m)\nLake Ngoring (QTP, China)", "#735399"),
        ("NTL:TR",     "Temperate–Boreal Deep\nTrout Lake (USA, 46.0°N)", "#D97724"),
        ("CH_1336",    "Ultra-Deep Sub-Alpine (208 m)\nLake Thun (CH, 46.7°N)", "#B8332A"),
    ]

    fig = plt.figure(figsize=(13.0, 9.6))
    gs = gridspec.GridSpec(4, 5, width_ratios=[1, 1, 1, 1, 0.055], height_ratios=[1, 1, 1, 0.96],
                           wspace=0.22, hspace=0.35, left=0.06, right=0.91, top=0.89, bottom=0.06)

    m_doys = [1, 60, 121, 182, 244, 305]
    m_lbls = ["Jan", "Mar", "May", "Jul", "Sep", "Nov"]
    letters = [["a", "b", "c", "d"], ["e", "f", "g", "h"], ["i", "j", "k", "l"], ["m", "n", "o", "p"]]
    maps = [None, None, None]

    for col, (lid, title, reg_col) in enumerate(chosen):
        j = lake_ids.index(lid)
        z = z_grid[j]
        z_top, z_bot = float(z[0]), float(z[-1])
        bot_m = z >= max(z[-1] - 2.0, 0.78 * z[-1])
        D_f, Z_f = np.meshgrid(doy, z, indexing="ij")

        Tc = T_clim[i_c15, j]; Ic = I_clim[i_c15, j]
        zth_c = compute_zth(Tc, z)
        zth_clr = compute_zth(T_clim[i_kd025, j], z)
        zth_brn = compute_zth(T_clim[i_kd150, j], z)

        # Row 0: CTRL T(z,t)
        ax0 = fig.add_subplot(gs[0, col])
        im0 = ax0.pcolormesh(D_f, Z_f, Tc, cmap=CMAP_TEMP, vmin=0, vmax=26, shading="gouraud", rasterized=True)
        maps[0] = im0
        ax0.plot(doy, zth_c, color="white", lw=0.95, ls="--", alpha=0.9)
        ice_m = Ic >= 0.01
        if np.any(ice_m):
            ax0.fill_between(doy, z_top, np.where(ice_m, z_top + 0.075 * (z_bot - z_top), np.nan),
                             color="#DDF2FD", edgecolor="#2B7BBA", lw=0.4, zorder=5)
        ax0.set_ylim(z_bot, z_top); ax0.set_xlim(1, 365)
        ax0.set_xticks(m_doys); ax0.set_xticklabels([])
        ax0.set_title(title, fontsize=7.4, fontweight="bold", color=reg_col, pad=7)
        panel_tag(ax0, letters[0][col], x=-0.12, y=1.10, fontsize=9.5)
        if col == 0:
            ax0.set_ylabel("CTRL Temp.\nDepth (m)", fontsize=7.2, fontweight="bold")

        # Row 1: Optical browning thermal restructuring (CTRL kd=1.50 minus kd=0.25)
        ax1 = fig.add_subplot(gs[1, col])
        dT_brn = T_clim[i_kd150, j] - T_clim[i_kd025, j]
        norm_bt = TwoSlopeNorm(vmin=-4.5, vcenter=0.0, vmax=4.5)
        im1 = ax1.pcolormesh(D_f, Z_f, dT_brn, cmap=CMAP_DIV_T, norm=norm_bt, shading="gouraud", rasterized=True)
        maps[1] = im1
        ax1.plot(doy, zth_clr, color="#0D4F8B", lw=0.85, ls=":", label="$z_{th}$ ($k_d$=0.25)")
        ax1.plot(doy, zth_brn, color="#8B0000", lw=0.95, ls="-", label="$z_{th}$ ($k_d$=1.50)")
        ax1.set_ylim(z_bot, z_top); ax1.set_xlim(1, 365)
        ax1.set_xticks(m_doys); ax1.set_xticklabels([])
        panel_tag(ax1, letters[1][col], x=-0.10, y=1.04, fontsize=9.5)
        if col == 0:
            ax1.set_ylabel("Browning $\\Delta T$\n(1.50 − 0.25)", fontsize=7.1, fontweight="bold")
            ax1.legend(loc="lower right", fontsize=5.3, framealpha=0.9, frameon=True)

        # Row 2: Brown-lake +4C winter-spring Delta DO(z,t) (WINT4C_KD150 minus CTRL_KD150)
        ax2 = fig.add_subplot(gs[2, col])
        dO_bw = O_clim[i_wkd150, j] - O_clim[i_kd150, j]
        norm_bo = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=2.5)
        im2 = ax2.pcolormesh(D_f, Z_f, dO_bw, cmap=CMAP_DIV_O2, norm=norm_bo, shading="gouraud", rasterized=True)
        maps[2] = im2
        ax2.plot(doy, zth_brn, color="#111111", lw=0.85, ls="--", alpha=0.8)
        ax2.set_ylim(z_bot, z_top); ax2.set_xlim(1, 365)
        ax2.set_xticks(m_doys); ax2.set_xticklabels([])
        panel_tag(ax2, letters[2][col], x=-0.10, y=1.04, fontsize=9.5)
        if col == 0:
            ax2.set_ylabel("Brown +4 °C\n$\\Delta$DO (m)", fontsize=7.1, fontweight="bold")

        # Row 3: 365-day 2019 bottom DO time series (CTRL vs +4C Wint-Spr vs +6C 5-d HW, Fsed=-15)
        ax3 = fig.add_subplot(gs[3, col])
        do_c = O_19[i_c15, j][:, bot_m].mean(axis=1)
        do_w = O_19[i_w15, j][:, bot_m].mean(axis=1)
        do_h = O_19[i_hw15, j][:, bot_m].mean(axis=1)
        ax3.plot(doy, do_c, color="#222222", lw=1.25, label="CTRL")
        ax3.plot(doy, do_w, color="#C02920", lw=1.25, label="+4 °C Wint–Spr")
        ax3.plot(doy, do_h, color="#1B7898", lw=1.1, ls="--", label="+6 °C 5-d HW")
        ax3.axvspan(206, 210, color="#D55E00", alpha=0.18)
        ax3.set_xlim(1, 365); ax3.set_ylim(0, 14.2)
        ax3.set_xticks(m_doys); ax3.set_xticklabels(m_lbls, fontsize=6.5)
        panel_tag(ax3, letters[3][col], x=-0.10, y=1.06, fontsize=9.5)
        if col == 0:
            ax3.set_ylabel("Bottom DO\n(mg L$^{-1}$)", fontsize=7.1, fontweight="bold")
            ax3.legend(loc="upper left", fontsize=5.3, handlelength=1.2, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
        else:
            ax3.set_yticklabels([])
        if lid == "L13K_3064":
            dt_st = float(np.mean(Tc[181:243, 0] - Tc[181:243, -1]))
            ax3.text(0.50, 0.12, f"Polymictic ($\\Delta T_{{strat}}={dt_st:.1f}$ °C):\nHW reaches bottom",
                     transform=ax3.transAxes, ha="center", va="bottom", fontsize=5.3, fontweight="bold",
                     color="#735399", bbox=dict(boxstyle="round,pad=0.14", fc="#F7F3FB", ec="#735399", lw=0.4))
        elif lid == "CH_1336":
            ax3.text(0.50, 0.48, f"Uniform $r_{{w20}}=0.02$:\nDO $\\approx$ {float(np.max(do_c)):.3f} mg L$^{{-1}}$\n(near-zero; see $r_{{w20}}=0$)",
                     transform=ax3.transAxes, ha="center", va="center", fontsize=5.3, fontweight="bold",
                     color="#B8332A", bbox=dict(boxstyle="round,pad=0.18", fc="#FDF2F2", ec="#B8332A", lw=0.5))

    cb_info = [
        (0, "CTRL Temp.\n$T$ (°C)", [0, 8, 16, 24]),
        (1, "Browning $\\Delta T$\n(°C)", [-4, -2, 0, 2, 4]),
        (2, "Brown +4 °C\n$\\Delta$DO (mg L$^{-1}$)", [-2.5, -1.25, 0, 1.25, 2.5]),
    ]
    for r_i, lbl, tks in cb_info:
        cax = fig.add_subplot(gs[r_i, 4])
        cb = fig.colorbar(maps[r_i], cax=cax, orientation="vertical", extend="both" if r_i > 0 else "max")
        cb.set_label(lbl, fontsize=6.8, fontweight="bold")
        cb.set_ticks(tks); cb.ax.tick_params(labelsize=6.2)

    fig.suptitle("Extended Data Fig. 1 | Complementary Depth–Time Basins, Optical Browning Shoaling & Weak-Stratification Boundary",
                 fontsize=9.1, fontweight="bold", y=0.985)
    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig1_DepthTime_Atlas_Browning"))


if __name__ == "__main__":
    main()
