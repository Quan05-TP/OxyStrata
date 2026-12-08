#!/usr/bin/env python3
"""Main Figure 4: Coupled Vertical Thermal-Oxygen Validation & Generalization Benchmarks
  - Panels a-b (Left 2-col x 5-row): Real Lake Murten (Switzerland, 2021-2023, 36 monthly CTD casts,
    0-44 m) In-situ vs Simstrat+AED2 vs GeoGate-Oxy depth-time T(z,t) & DO(z,t) and |Error| carpets
    with zero per-lake calibration (Directly mirroring User Reference Figures 1 & 2!).
  - Panel c (Top-right): Depth-resolved vertical RMSE profiles T(z) & DO(z) across 0-44 m.
  - Panel d (Middle-right): Phase 2A Shared 219-Storm Buoy Mixing Benchmark (GeoGate vs Const-eta0, GLM, Simstrat).
  - Panel e (Bottom-right): Phase 2B Grouped Outer CV Transfer Benchmark (LNO/LOLO, n=262 ly).
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, WORK_DATA, OUT_MAIN, MODEL_COLORS,
    CMAP_TEMP, CMAP_DO, CMAP_ABSERR_T, CMAP_ABSERR_DO,
    apply_nature_rc, panel_tag, save_pub_fig,
)


def main():
    apply_nature_rc()
    val = np.load(os.path.join(WORK_DATA, "validation_ctd_vs_models.npz"), allow_pickle=True)
    s2a = json.load(open(os.path.join(DATA_DIR, "ng85_phase2a_3model_storms_summary.json")))
    s2b = json.load(open(os.path.join(DATA_DIR, "ng85_phase2b_requal_report.json")))

    # Real Lake Murten (36 monthly full-depth CTD casts, 2021-2023, 0-44 m)
    dts = pd.to_datetime(val["murten_dates"])
    z = val["murten_z"]
    T_obs, O_obs = val["murten_T_obs"], val["murten_O_obs"]
    T_ss,  O_ss  = val["murten_T_ss"],  val["murten_O_ss"]
    T_gg,  O_gg  = val["murten_T_gg"],  val["murten_O_gg"]
    T_c0,  O_c0  = val["murten_T_c0"],  val["murten_O_c0"]

    eT_ss = np.abs(T_ss - T_obs); eT_gg = np.abs(T_gg - T_obs); eT_c0 = np.abs(T_c0 - T_obs)
    eO_ss = np.abs(O_ss - O_obs); eO_gg = np.abs(O_gg - O_obs); eO_c0 = np.abs(O_c0 - O_obs)

    rmse = lambda a: float(np.sqrt(np.nanmean(a ** 2)))
    rT_ss, rT_gg = rmse(eT_ss), rmse(eT_gg)
    rO_ss, rO_gg = rmse(eO_ss), rmse(eO_gg)

    fig = plt.figure(figsize=(13.2, 9.6))
    gs_outer = gridspec.GridSpec(1, 2, width_ratios=[1.82, 1.0], wspace=0.22,
                                 left=0.05, right=0.98, top=0.94, bottom=0.06)

    # ================= LEFT SIDE: 5-ROW x 2-COL DEPTH-TIME VALIDATION CARPETS (Image 1 style!) =================
    gs_left = gridspec.GridSpecFromSubplotSpec(5, 5, subplot_spec=gs_outer[0],
                                               width_ratios=[1.0, 0.052, 0.24, 1.0, 0.052],
                                               height_ratios=[1, 1, 1, 1, 1],
                                               wspace=0.10, hspace=0.28)

    t_num = mdates.date2num(dts)
    TT, ZZ = np.meshgrid(t_num, z, indexing="ij")

    row_specs_T = [
        (T_obs, CMAP_TEMP, 3, 26, "In-situ CTD measurement (Lake Murten, 2021–2023)", None),
        (T_ss,  CMAP_TEMP, 3, 26, "Simstrat+AED2 (zero per-lake calibration)", None),
        (T_gg,  CMAP_TEMP, 3, 26, "GeoGate-Oxy (zero per-lake calibration)", None),
        (eT_ss, CMAP_ABSERR_T, 0, 5.0, "Simstrat+AED2 absolute error", f"RMSE = {rT_ss:.2f} °C"),
        (eT_gg, CMAP_ABSERR_T, 0, 5.0, "GeoGate-Oxy absolute error", f"RMSE = {rT_gg:.2f} °C"),
    ]
    row_specs_O = [
        (O_obs, CMAP_DO, 0, 14.5, "In-situ CTD measurement (Lake Murten, 2021–2023)", None),
        (O_ss,  CMAP_DO, 0, 14.5, "Simstrat+AED2 (shared $F_{sed}=-40$)", None),
        (O_gg,  CMAP_DO, 0, 14.5, "GeoGate-Oxy (shared $F_{sed}=-40$)", None),
        (eO_ss, CMAP_ABSERR_DO, 0, 5.5, "Simstrat+AED2 absolute error", f"RMSE = {rO_ss:.2f} mg L$^{{-1}}$"),
        (eO_gg, CMAP_ABSERR_DO, 0, 5.5, "GeoGate-Oxy absolute error", f"RMSE = {rO_gg:.2f} mg L$^{{-1}}$"),
    ]

    imT_val, imT_err, imO_val, imO_err = None, None, None, None
    for r_i in range(5):
        # Temperature panel (col 0)
        axT = fig.add_subplot(gs_left[r_i, 0])
        arr, cm, vmin, vmax, ttl, box = row_specs_T[r_i]
        im = axT.pcolormesh(TT, ZZ, arr, cmap=cm, vmin=vmin, vmax=vmax, shading="gouraud", rasterized=True)
        if r_i == 0:
            imT_val = im
            panel_tag(axT, "a", x=-0.16, y=1.10, fontsize=10.5)
        if r_i == 3:
            imT_err = im
        axT.set_ylim(z[-1], z[0])
        axT.set_title(ttl, fontsize=6.7, fontweight="bold", pad=2.5)
        axT.set_ylabel("Depth (m)", fontsize=6.6)
        axT.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        if r_i < 4:
            axT.set_xticklabels([])
        else:
            axT.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
            axT.tick_params(axis="x", labelsize=6.0)
        if box:
            axT.text(0.03, 0.10, box, transform=axT.transAxes, ha="left", va="bottom",
                     fontsize=6.1, fontweight="bold", color="#111111",
                     bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="#222222", lw=0.55, alpha=0.94))

        # DO panel (col 3, after explicit spacer col 2!)
        axO = fig.add_subplot(gs_left[r_i, 3])
        arrO, cmO, vminO, vmaxO, ttlO, boxO = row_specs_O[r_i]
        imO = axO.pcolormesh(TT, ZZ, arrO, cmap=cmO, vmin=vminO, vmax=vmaxO, shading="gouraud", rasterized=True)
        if r_i == 0:
            imO_val = imO
            panel_tag(axO, "b", x=-0.14, y=1.10, fontsize=10.5)
        if r_i == 3:
            imO_err = imO
        axO.set_ylim(z[-1], z[0])
        axO.set_title(ttlO, fontsize=6.7, fontweight="bold", pad=2.5)
        axO.set_yticklabels([])
        axO.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        if r_i < 4:
            axO.set_xticklabels([])
        else:
            axO.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
            axO.tick_params(axis="x", labelsize=6.0)
        if boxO:
            axO.text(0.03, 0.10, boxO, transform=axO.transAxes, ha="left", va="bottom",
                     fontsize=6.1, fontweight="bold", color="#111111",
                     bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="#222222", lw=0.55, alpha=0.94))

    # Shared vertical colorbars spanning rows 0-2 (values) and rows 3-4 (abs error), EXACTLY like Image 1!
    cax_Tv = fig.add_subplot(gs_left[0:3, 1])
    cb = fig.colorbar(imT_val, cax=cax_Tv, orientation="vertical", extend="max")
    cb.set_label("Water temperature (°C)", fontsize=6.8, fontweight="bold")
    cb.ax.tick_params(labelsize=6.0)

    cax_Te = fig.add_subplot(gs_left[3:5, 1])
    cb = fig.colorbar(imT_err, cax=cax_Te, orientation="vertical", extend="max")
    cb.set_label("Abs. error (°C)", fontsize=6.8, fontweight="bold")
    cb.ax.tick_params(labelsize=6.0)

    cax_Ov = fig.add_subplot(gs_left[0:3, 4])
    cb = fig.colorbar(imO_val, cax=cax_Ov, orientation="vertical", extend="max")
    cb.set_label("Dissolved O$_2$ (mg L$^{-1}$)", fontsize=6.8, fontweight="bold")
    cb.ax.tick_params(labelsize=6.0)

    cax_Oe = fig.add_subplot(gs_left[3:5, 4])
    cb = fig.colorbar(imO_err, cax=cax_Oe, orientation="vertical", extend="max")
    cb.set_label("Abs. error (mg L$^{-1}$)", fontsize=6.8, fontweight="bold")
    cb.ax.tick_params(labelsize=6.0)

    # ================= RIGHT SIDE: DEPTH RMSE PROFILES (c) + PHASE 2A STORMS (d) + PHASE 2B CV (e) =================
    gs_right = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs_outer[1], height_ratios=[1.05, 1.0, 1.08], hspace=0.36)

    # Panel c: Depth-resolved vertical RMSE profiles for T(z) & DO(z) (Image 2 style!)
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_right[0], wspace=0.22)
    ax_c1 = fig.add_subplot(gs_c[0])
    panel_tag(ax_c1, "c", x=-0.26, y=1.08, fontsize=10.5)
    rmse_Tz_gg = np.sqrt(np.nanmean(eT_gg ** 2, axis=0))
    rmse_Tz_ss = np.sqrt(np.nanmean(eT_ss ** 2, axis=0))
    rmse_Tz_c0 = np.sqrt(np.nanmean(eT_c0 ** 2, axis=0))
    ax_c1.plot(rmse_Tz_gg, z, color=MODEL_COLORS["GeoGate_Oxy"], lw=1.6, label="GeoGate-Oxy")
    ax_c1.plot(rmse_Tz_ss, z, color=MODEL_COLORS["Simstrat_AED2"], lw=1.6, label="Simstrat+AED2")
    ax_c1.plot(rmse_Tz_c0, z, color=MODEL_COLORS["Const_eta0"], lw=1.1, ls="--", label="Const-$\\eta_0$")
    ax_c1.set_ylim(z[-1], z[0])
    ax_c1.set_xlim(0, 3.8)
    ax_c1.set_xlabel("$T(z)$ RMSE (°C)", fontsize=7.0)
    ax_c1.set_ylabel("Depth (m)", fontsize=7.0)
    ax_c1.set_title("Vertical $T$ error profile", fontsize=7.4, fontweight="bold", loc="left", pad=4)
    ax_c1.legend(loc="lower right", fontsize=5.8, handlelength=1.4)

    ax_c2 = fig.add_subplot(gs_c[1])
    rmse_Oz_gg = np.sqrt(np.nanmean(eO_gg ** 2, axis=0))
    rmse_Oz_ss = np.sqrt(np.nanmean(eO_ss ** 2, axis=0))
    rmse_Oz_c0 = np.sqrt(np.nanmean(eO_c0 ** 2, axis=0))
    ax_c2.plot(rmse_Oz_gg, z, color=MODEL_COLORS["GeoGate_Oxy"], lw=1.6)
    ax_c2.plot(rmse_Oz_ss, z, color=MODEL_COLORS["Simstrat_AED2"], lw=1.6)
    ax_c2.plot(rmse_Oz_c0, z, color=MODEL_COLORS["Const_eta0"], lw=1.1, ls="--")
    ax_c2.set_ylim(z[-1], z[0])
    ax_c2.set_xlim(0, 4.6)
    ax_c2.set_yticklabels([])
    ax_c2.set_xlabel("DO$(z)$ RMSE (mg L$^{-1}$)", fontsize=7.0)
    ax_c2.set_title("Vertical DO error profile", fontsize=7.4, fontweight="bold", loc="left", pad=4)

    # Panel d: Phase 2A Shared 219-Storm High-Frequency Buoy Benchmark
    ax_d = fig.add_subplot(gs_right[1])
    panel_tag(ax_d, "d", x=-0.16, y=1.08, fontsize=10.5)
    m2a = s2a["models"]
    metrics_d = [
        ("3-d $\\Delta h_{ML}$\nMAE (m)", "mae_dh3_m"),
        ("Profile $T$\nRMSE (°C)", "rmse_T3_C"),
        ("Common $z_{th}$\nMAE (m, n=186)", "mae_zth3_common_m"),
    ]
    mdl_order = [
        ("SymMix_eta_sub48", "GeoGate-$\\eta$", MODEL_COLORS["GeoGate_Oxy"]),
        ("Const_eta0_sub48", "Const-$\\eta_0$", MODEL_COLORS["Const_eta0"]),
        ("GLM", "GLM v3.05", MODEL_COLORS["GLM_v305"]),
        ("Simstrat_kEps", "Simstrat $k$-$\\varepsilon$", MODEL_COLORS["Simstrat_AED2"]),
    ]
    xd = np.arange(len(metrics_d))
    bw = 0.19
    for mi, (mk, mlbl, col) in enumerate(mdl_order):
        vals = [float(m2a[mk][met[1]]) for met in metrics_d]
        pos = xd + (mi - 1.5) * bw
        bars = ax_d.bar(pos, vals, width=bw * 0.92, color=col, edgecolor="#222222", lw=0.4, alpha=0.90, label=mlbl)
        for p_x, v_y in zip(pos, vals):
            ax_d.text(p_x, v_y + 0.05, f"{v_y:.2f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=col)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([m[0] for m in metrics_d], fontsize=6.4)
    ax_d.set_ylim(0, 3.35)
    ax_d.set_ylabel("Forecast error (lower = better)", fontsize=6.9)
    ax_d.set_title("Phase 2A: Shared 219-storm buoy mixing benchmark", fontsize=7.5, fontweight="bold", loc="left", pad=4)
    ax_d.legend(loc="upper right", ncol=2, fontsize=5.7, columnspacing=0.8, handletextpad=0.35)

    # Panel e: Phase 2B Grouped Outer CV Transfer Benchmark (n=262 lake-years)
    ax_e = fig.add_subplot(gs_right[2])
    panel_tag(ax_e, "e", x=-0.16, y=1.08, fontsize=10.5)
    cv = s2b["grouped_cv_visit_matched_vs_baselines"]
    # Plot relative MAE reduction (%) vs AHOD baseline with exact 95% lake-clustered bootstrap CIs!
    cv_items = [
        ("SymMix_kd_LNO_anch_inv_vs_AHOD", "GeoGate ($k_d$, LNO anch.)", MODEL_COLORS["GeoGate_Oxy"]),
        ("SymMix_g0_LOLO_anch_inv_vs_AHOD", "GeoGate (LOLO anch.)", "#2B6CA3"),
        ("SymMix_kd_LNO_free_inv_vs_AHOD", "GeoGate ($k_d$, LNO free)", "#5E8FC2"),
        ("SymMix_g0_LNO_free_do_vs_AHOD", "GeoGate (LNO free DO)", "#0D8A7E"),
        ("SymMix_g0_LNO_free_do_vs_TrainMed", "GeoGate free DO vs. Med.", "#888888"),
    ]
    # Also add Simstrat LNO anchored if present in cv keys!
    for k_cand, lbl_c in [("Simstrat_LNO_anch_inv_vs_AHOD", "Simstrat (LNO anch.)"),
                          ("Simstrat_LNO_free_inv_vs_AHOD", "Simstrat (LNO free)")]:
        if k_cand in cv:
            cv_items.insert(2, (k_cand, lbl_c, MODEL_COLORS["Simstrat_AED2"]))

    ye = np.arange(len(cv_items))[::-1]
    ax_e.axvline(0.0, color="#222222", lw=0.8, ls="--")
    ax_e.axvspan(-65, 0, color="#FBECEB", alpha=0.35, zorder=0)
    ax_e.axvspan(0, 88, color="#EAF5F0", alpha=0.35, zorder=0)
    for yi, (k, lbl, col) in zip(ye, cv_items):
        d = cv[k]
        rr = 100.0 * float(d["rel_reduction"])
        lo, hi = 100.0 * float(d["ci95_lake_boot"][0]), 100.0 * float(d["ci95_lake_boot"][1])
        ax_e.errorbar(rr, yi, xerr=[[max(0, rr - lo)], [max(0, hi - rr)]], fmt="o", color=col, ecolor=col,
                      elinewidth=1.3, capsize=2.4, markersize=4.6, zorder=4)
        txt = f"{rr:+.0f}% (MAE {d['mae_model']:.1f})"
        ax_e.text(min(hi + 2.5, 86), yi, txt, va="center", ha="left", fontsize=5.3, fontweight="bold", color=col)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([x[1] for x in cv_items], fontsize=5.9)
    ax_e.set_xlim(-65, 118)
    ax_e.set_xlabel("MAE reduction vs. baseline (%, 95% lake-boot CI)", fontsize=6.9)
    ax_e.set_title("Phase 2B: Grouped outer CV O$_2$ transfer (n = 262 ly)", fontsize=7.5, fontweight="bold", loc="left", pad=4)
    ax_e.set_ylim(-0.85, len(cv_items) - 0.35)
    ax_e.text(-62, -0.68, "Transfer boundary", fontsize=5.4, color="#9E221A", style="italic")
    ax_e.text(4, -0.68, "Beats baseline", fontsize=5.4, color="#1B6B46", style="italic")

    fig.suptitle("Vertical Thermal–Oxygen Validation (Zero Per-Lake Calibration) & Multi-Scale Physics Generalization",
                 fontsize=9.4, fontweight="bold", y=0.985)

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig4_Vertical_Validation_Benchmarks"))


if __name__ == "__main__":
    main()
