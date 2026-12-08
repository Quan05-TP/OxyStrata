#!/usr/bin/env python3
"""Main Figure 4 (Upgraded Twin Ice-Free & Seasonally Ice-Covered CTD Validation + 7-Lake Audit):
  - Panel a (Left 5-row): Ice-free Lake Murten (CH, 36 monthly CTD casts, 2021-2023, 0-44 m)
    DO(z,t) In-situ vs Simstrat+AED2 vs GeoGate-Oxy (r_w20=0.00 parity) & |Error| carpets.
  - Panel b (Center 5-row): Seasonally ice-covered True-Arctic Lake Pallasjarvi (FI, 68.03 N,
    33 casts incl. under-ice, 2019-2023, 211 d ice) DO(z,t) In-situ vs Simstrat+AED2 vs GeoGate-Oxy
    & |Error| carpets with ice-cover bars directly validating under-ice depletion & spring turnover!
  - Panel c (Top-right): Complete transparent 7-lake zero-per-lake-calibration DO RMSE audit
    (Murten, Biel, Thun, Aegeri + Pallasjarvi, Paajarvi, Lappajarvi) comparing GeoGate r_w20=0.02,
    GeoGate r_w20=0.00, Const-eta0, and Simstrat+AED2.
  - Panel d (Middle-right): Phase 2A Shared 219-Storm Buoy Mixing Benchmark (0/5 training overlap).
  - Panel e (Bottom-right): Phase 2B Grouped Outer CV Transfer Benchmark (neutral colorblind-safe shading).
Reads 100% from tracked data/ng95_ctd_validation_7lakes_* (zero .v11_work dependency!).
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_MAIN, MODEL_COLORS,
    CMAP_TEMP, CMAP_DO, CMAP_ABSERR_T, CMAP_ABSERR_DO,
    apply_nature_rc, panel_tag, save_pub_fig,
)


def draw_ice_bar(ax, ice_dates, ice_m, yr0, yr1, z_top, z_bot):
    """Draw pale-blue ice-cover duration bar at top of depth-time carpet."""
    m = (ice_dates.year >= yr0) & (ice_dates.year <= yr1) & (ice_m >= 0.01)
    if not m.any():
        return
    t_ice = mdates.date2num(ice_dates[m])
    # Group contiguous days
    breaks = np.where(np.diff(t_ice) > 2.5)[0] + 1
    segs = np.split(t_ice, breaks)
    bar_h = 0.055 * (z_bot - z_top)
    for seg in segs:
        if len(seg) >= 3:
            ax.fill_between([seg[0], seg[-1]], z_top, z_top + bar_h,
                            color="#DDF2FD", edgecolor="#0072B2", lw=0.45, zorder=5)


def main():
    apply_nature_rc()
    val = np.load(os.path.join(DATA_DIR, "ng95_ctd_validation_7lakes_arrays.npz"), allow_pickle=True)
    ctd_df = pd.read_csv(os.path.join(DATA_DIR, "ng95_ctd_validation_7lakes_summary.csv")).set_index("lake_key")
    s2a = json.load(open(os.path.join(DATA_DIR, "ng85_phase2a_3model_storms_summary.json")))
    s2b = json.load(open(os.path.join(DATA_DIR, "ng85_phase2b_requal_report.json")))

    # Lake 1: Ice-free Lake Murten (CH, 36 casts, 2021-2023)
    dts_m = pd.to_datetime(val["murten_dates"])
    z_m = val["murten_z"]
    O_m_obs = val["murten_O_obs"]
    O_m_ss  = val["murten_O_ss"]
    O_m_gg  = val["murten_O_gg_rw00"]
    eO_m_ss = np.abs(O_m_ss - O_m_obs)
    eO_m_gg = np.abs(O_m_gg - O_m_obs)

    # Lake 2: Seasonally ice-covered True-Arctic Lake Pallasjarvi (FI, 68.03 N, 33 casts, 2019-2023)
    # Use SAME snow-enabled GeoGate configuration for BOTH O2 field and ice-cover bar (100% configuration-consistent!)
    dts_p = pd.to_datetime(val["pallasjarvi_dates"])
    z_p = val["pallasjarvi_z"]
    O_p_obs = val["pallasjarvi_O_obs"]
    O_p_ss  = val["pallasjarvi_O_ss"]
    O_p_gg  = val["pallasjarvi_O_gg_snow"]
    eO_p_ss = np.abs(O_p_ss - O_p_obs)
    eO_p_gg = np.abs(O_p_gg - O_p_obs)
    ice_dts_p = pd.to_datetime(val["pallasjarvi_ice_dates"])
    ice_m_gg = val["pallasjarvi_ice_gg_snow"]
    ice_dts_ss = pd.to_datetime(val["pallasjarvi_ice_ss_dates"]) if "pallasjarvi_ice_ss_dates" in val else ice_dts_p
    ice_m_ss = val["pallasjarvi_ice_ss"] if "pallasjarvi_ice_ss" in val else np.zeros_like(ice_m_gg)

    cm_row = ctd_df.loc["murten"]
    cp_row = ctd_df.loc["pallasjarvi"]
    ice_gg_d = float(cp_row["ice_days_snow"])
    ice_ss_d = float(cp_row["ice_days_ss"]) if "ice_days_ss" in cp_row else float("nan")

    fig = plt.figure(figsize=(13.4, 9.7))
    gs_outer = gridspec.GridSpec(1, 2, width_ratios=[1.75, 1.05], wspace=0.22,
                                 left=0.05, right=0.985, top=0.935, bottom=0.06)

    # ================= LEFT SIDE: TWIN 5-ROW DO(z,t) CARPETS (ICE-FREE MURTEN vs TRUE-ARCTIC PALLASJARVI) =================
    gs_left = gridspec.GridSpecFromSubplotSpec(5, 4, subplot_spec=gs_outer[0],
                                               width_ratios=[1.0, 0.14, 1.0, 0.055],
                                               height_ratios=[1, 1, 1, 1, 1],
                                               wspace=0.08, hspace=0.30)

    t_m = mdates.date2num(dts_m); TT_m, ZZ_m = np.meshgrid(t_m, z_m, indexing="ij")
    t_p = mdates.date2num(dts_p); TT_p, ZZ_p = np.meshgrid(t_p, z_p, indexing="ij")

    specs_m = [
        (O_m_obs, CMAP_DO, 0, 14.5, "In-situ CTD: Ice-free Lake Murten (CH, 36 casts)", None),
        (O_m_ss,  CMAP_DO, 0, 14.5, "Simstrat+AED2 (zero per-lake cal., $F_{sed}=-40$)", None),
        (O_m_gg,  CMAP_DO, 0, 14.5, "GeoGate-Oxy ($r_{w20}=0.00$ parity, $F_{sed}=-40$)", None),
        (eO_m_ss, CMAP_ABSERR_DO, 0, 5.5, "Simstrat+AED2 |DO error|", f"DO RMSE = {cm_row['O2_rmse_ss']:.2f} mg L$^{{-1}}$ (T {cm_row['T_rmse_ss']:.2f} °C)"),
        (eO_m_gg, CMAP_ABSERR_DO, 0, 5.5, "GeoGate-Oxy |DO error|", f"DO RMSE = {cm_row['O2_rmse_gg_rw00']:.2f} (rw02: {cm_row['O2_rmse_gg_rw02']:.2f}); T {cm_row['T_rmse_gg']:.2f} °C"),
    ]
    ss_ice_lbl = f"Simstrat ice {ice_ss_d:.0f} d" if np.isfinite(ice_ss_d) else "zero cal."
    specs_p = [
        (O_p_obs, CMAP_DO, 0, 14.5, "In-situ CTD: Arctic Lake Pallasjärvi (68.0° N, 33 casts)", None),
        (O_p_ss,  CMAP_DO, 0, 14.5, f"Simstrat+AED2 ({ss_ice_lbl}, $F_{{sed}}=-15$)", None),
        (O_p_gg,  CMAP_DO, 0, 14.5, f"GeoGate-Oxy snow ($r_{{w20}}=0.00$; ice {ice_gg_d:.0f} d, $F_{{sed}}=-15$)", None),
        (eO_p_ss, CMAP_ABSERR_DO, 0, 5.5, "Simstrat+AED2 |DO error|", f"DO RMSE = {cp_row['O2_rmse_ss']:.2f} mg L$^{{-1}}$ (T {cp_row['T_rmse_ss']:.2f} °C)"),
        (eO_p_gg, CMAP_ABSERR_DO, 0, 5.5, "GeoGate-Oxy snow |DO error|", f"DO RMSE = {cp_row['O2_rmse_gg_snow']:.2f} (no-snow: {cp_row['O2_rmse_gg_rw00']:.2f}); T {cp_row['T_rmse_gg_snow']:.2f} °C"),
    ]

    im_val, im_err = None, None
    for r_i in range(5):
        # Col 0: Lake Murten
        axM = fig.add_subplot(gs_left[r_i, 0])
        arr, cm, vmin, vmax, ttl, box = specs_m[r_i]
        im = axM.pcolormesh(TT_m, ZZ_m, arr, cmap=cm, vmin=vmin, vmax=vmax, shading="gouraud", rasterized=True)
        if r_i == 0:
            im_val = im
            panel_tag(axM, "a", x=-0.16, y=1.11, fontsize=10.5)
        if r_i == 3:
            im_err = im
        axM.set_ylim(z_m[-1], z_m[0])
        axM.set_title(ttl, fontsize=6.5, fontweight="bold", pad=2.5)
        axM.set_ylabel("Depth (m)", fontsize=6.5)
        axM.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        if r_i < 4:
            axM.set_xticklabels([])
        else:
            axM.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
            axM.tick_params(axis="x", labelsize=5.9)
        if box:
            axM.text(0.025, 0.09, box, transform=axM.transAxes, ha="left", va="bottom",
                     fontsize=5.4, fontweight="bold", color="#111111",
                     bbox=dict(boxstyle="square,pad=0.20", fc="white", ec="#222222", lw=0.5, alpha=0.94))

        # Col 2: True-Arctic Lake Pallasjarvi (draw each engine's OWN modeled ice bar ONLY on its own row — ZERO model bar on Obs!)
        axP = fig.add_subplot(gs_left[r_i, 2])
        arrP, cmP, vminP, vmaxP, ttlP, boxP = specs_p[r_i]
        axP.pcolormesh(TT_p, ZZ_p, np.ma.masked_invalid(arrP), cmap=cmP, vmin=vminP, vmax=vmaxP, shading="auto", rasterized=True)
        if r_i == 0:
            panel_tag(axP, "b", x=-0.15, y=1.11, fontsize=10.5)
            axP.text(0.98, 0.88, "33 casts (1 May cast; no obs. ice dates)", transform=axP.transAxes, ha="right", va="top",
                     fontsize=5.3, fontweight="bold", color="#222222",
                     bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#666666", lw=0.45, alpha=0.92), zorder=7)
        elif r_i == 1:
            draw_ice_bar(axP, ice_dts_ss, ice_m_ss, 2019, 2023, z_p[0], z_p[-1])
            axP.text(0.98, 0.82, "Top bar = Simstrat modeled ice", transform=axP.transAxes, ha="right", va="top",
                     fontsize=5.2, fontweight="bold", color="#00528A",
                     bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#0072B2", lw=0.45, alpha=0.92), zorder=7)
        elif r_i == 2:
            draw_ice_bar(axP, ice_dts_p, ice_m_gg, 2019, 2023, z_p[0], z_p[-1])
            axP.text(0.98, 0.82, "Top bar = GeoGate snow-model ice", transform=axP.transAxes, ha="right", va="top",
                     fontsize=5.2, fontweight="bold", color="#00528A",
                     bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#0072B2", lw=0.45, alpha=0.92), zorder=7)
        axP.set_ylim(z_p[-1], z_p[0])
        axP.set_title(ttlP, fontsize=6.5, fontweight="bold", pad=2.5)
        axP.set_ylabel("Depth (m)", fontsize=6.5)
        axP.xaxis.set_major_locator(mdates.YearLocator())
        if r_i < 4:
            axP.set_xticklabels([])
        else:
            axP.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            axP.tick_params(axis="x", labelsize=6.0)
        if boxP:
            axP.text(0.025, 0.09, boxP, transform=axP.transAxes, ha="left", va="bottom",
                     fontsize=5.4, fontweight="bold", color="#111111",
                     bbox=dict(boxstyle="square,pad=0.20", fc="white", ec="#222222", lw=0.5, alpha=0.94))

    # Shared vertical colorbars for DO value (rows 0-2) and |DO error| (rows 3-4)
    cax_v = fig.add_subplot(gs_left[0:3, 3])
    cbv = fig.colorbar(im_val, cax=cax_v, orientation="vertical", extend="max")
    cbv.set_label("Dissolved O$_2$ (mg L$^{-1}$)", fontsize=6.8, fontweight="bold")
    cbv.ax.tick_params(labelsize=6.0)

    cax_e = fig.add_subplot(gs_left[3:5, 3])
    cbe = fig.colorbar(im_err, cax=cax_e, orientation="vertical", extend="max")
    cbe.set_label("Abs. DO error (mg L$^{-1}$)", fontsize=6.8, fontweight="bold")
    cbe.ax.tick_params(labelsize=6.0)

    # ================= RIGHT SIDE: 7-LAKE TRANSPARENT CTD AUDIT (c) + PHASE 2A STORMS (d) + PHASE 2B CV (e) =================
    gs_right = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs_outer[1], height_ratios=[1.12, 0.98, 1.06], hspace=0.38)

    # Panel c: Transparent ALL 7-Lake Zero-Cal CTD DO RMSE comparison (4 Swiss + 3 Finnish ice lakes)
    ax_c = fig.add_subplot(gs_right[0])
    panel_tag(ax_c, "c", x=-0.16, y=1.08, fontsize=10.5)
    lk_order = [
        ("murten", "Murten\n(CH)"),
        ("biel", "Biel\n(CH)"),
        ("thun", "Thun\n(208 m)"),
        ("aegeri", "Aegeri\n(CH)"),
        ("pallasjarvi", "Pallasj.\n(68° N)"),
        ("paajarvi", "Pääjärvi\n(61° N)"),
        ("lappajarvi", "Lappaj.\n(63° N)"),
    ]
    xc = np.arange(len(lk_order))
    bw_c = 0.20
    series_c = [
        ("O2_rmse_gg_rw02", "GeoGate ($r_{w20}=0.02$)", "#A6CEE3", "//"),
        ("O2_rmse_gg_rw00", "GeoGate ($r_{w20}=0.00$)", MODEL_COLORS["GeoGate_Oxy"], ""),
        ("O2_rmse_c0_rw00", "Const-$\\eta_0$ ($r_{w20}=0.00$)", MODEL_COLORS["Const_eta0"], ""),
        ("O2_rmse_ss",      "Simstrat+AED2",             "#E69F00", ""),
    ]
    for si, (col_k, lbl_k, col_c, hat) in enumerate(series_c):
        vals = [float(ctd_df.loc[k, col_k]) for k, _ in lk_order]
        pos = xc + (si - 1.5) * bw_c
        ax_c.bar(pos, vals, width=bw_c * 0.92, color=col_c, edgecolor="#222222", lw=0.4,
                 hatch=hat, alpha=0.92, label=lbl_k)
    ax_c.axvline(3.5, color="#444444", lw=0.9, ls=":")
    ax_c.text(1.5, 6.75, "Swiss perialpine (4 lakes)", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#333333")
    ax_c.text(5.0, 6.75, "Finnish ice-covered (3 lakes)", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#00528A")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([x[1] for x in lk_order], fontsize=5.9)
    ax_c.set_ylim(0, 7.65)
    ax_c.set_ylabel("Whole-column DO RMSE (mg L$^{-1}$)", fontsize=6.8)
    ax_c.set_title("Transparent 7-lake zero-cal CTD audit (all Swiss & Finnish)", fontsize=7.3, fontweight="bold", loc="left", pad=4)
    ax_c.legend(loc="upper right", ncol=2, fontsize=5.1, columnspacing=0.6, handletextpad=0.3, bbox_to_anchor=(1.0, 0.85), frameon=True, facecolor="white", framealpha=0.92)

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
        ax_d.bar(pos, vals, width=bw * 0.92, color=col, edgecolor="#222222", lw=0.4, alpha=0.90, label=mlbl)
        for p_x, v_y in zip(pos, vals):
            ax_d.text(p_x, v_y + 0.05, f"{v_y:.2f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#111111")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([m[0] for m in metrics_d], fontsize=6.4)
    ax_d.set_ylim(0, 3.35)
    ax_d.set_ylabel("Forecast error (lower = better)", fontsize=6.8)
    ax_d.set_title("Phase 2A: Shared 219-storm buoy mixing (0/5 train overlap)", fontsize=7.2, fontweight="bold", loc="left", pad=4)
    ax_d.legend(loc="upper right", ncol=2, fontsize=5.6, columnspacing=0.7, handletextpad=0.35)

    # Panel e: Phase 2B Grouped Outer CV Transfer Benchmark (neutral colorblind-safe shading!)
    ax_e = fig.add_subplot(gs_right[2])
    panel_tag(ax_e, "e", x=-0.16, y=1.08, fontsize=10.5)
    cv = s2b["grouped_cv_visit_matched_vs_baselines"]
    cv_items = [
        ("SymMix_kd_LNO_anch_inv_vs_AHOD", "GeoGate ($k_d$, LNO anch.)", MODEL_COLORS["GeoGate_Oxy"], "o"),
        ("SymMix_g0_LOLO_anch_inv_vs_AHOD", "GeoGate (LOLO anch.)", "#332288", "s"),
        ("SymMix_kd_LNO_free_inv_vs_AHOD", "GeoGate ($k_d$, LNO free)", "#56B4E9", "^"),
        ("SymMix_g0_LNO_free_do_vs_AHOD", "GeoGate (LNO free DO)", "#7E57C2", "D"),
        ("SymMix_g0_LNO_free_do_vs_TrainMed", "GeoGate free DO vs. Med.", "#666666", "v"),
    ]
    for k_cand, lbl_c, mk_c in [("Simstrat_LNO_anch_inv_vs_AHOD", "Simstrat (LNO anch.)", "P"),
                                ("Simstrat_LNO_free_inv_vs_AHOD", "Simstrat (LNO free)", "X")]:
        if k_cand in cv:
            cv_items.insert(2, (k_cand, lbl_c, "#E69F00" if "anch" in k_cand else "#D55E00", mk_c))

    ye = np.arange(len(cv_items))[::-1]
    ax_e.axvline(0.0, color="#111111", lw=0.9, ls="--")
    ax_e.axvspan(-65, 0, color="#EFEFEF", alpha=0.72, zorder=0)
    for yi, (k, lbl, col, mk) in zip(ye, cv_items):
        d = cv[k]
        rr = 100.0 * float(d["rel_reduction"])
        lo, hi = 100.0 * float(d["ci95_lake_boot"][0]), 100.0 * float(d["ci95_lake_boot"][1])
        ax_e.errorbar(rr, yi, xerr=[[max(0, rr - lo)], [max(0, hi - rr)]], fmt=mk, color=col, ecolor=col,
                      elinewidth=1.3, capsize=2.4, markersize=4.8, markeredgecolor="#111111", markeredgewidth=0.35, zorder=4)
        txt = f"{rr:+.0f}% (MAE {d['mae_model']:.1f})"
        ax_e.text(min(hi + 2.5, 86), yi, txt, va="center", ha="left", fontsize=5.2, fontweight="bold", color="#111111")
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([x[1] for x in cv_items], fontsize=5.8)
    ax_e.set_xlim(-65, 118)
    ax_e.set_xlabel("MAE reduction vs. baseline (%, 95% lake-boot CI)", fontsize=6.8)
    ax_e.set_title("Phase 2B: Grouped outer CV O$_2$ transfer (n = 262 ly)", fontsize=7.2, fontweight="bold", loc="left", pad=4)
    ax_e.set_ylim(-0.85, len(cv_items) - 0.35)
    ax_e.text(-62, -0.68, "Transfer boundary (<0%)", fontsize=5.3, color="#222222", style="italic")
    ax_e.text(4, -0.68, "Improves over baseline (>0%)", fontsize=5.3, color="#222222", style="italic")

    fig.suptitle("Twin Ice-Free & Arctic Ice-Covered Vertical CTD Validation (Zero Per-Lake Calibration) & Physical Generalization",
                 fontsize=9.1, fontweight="bold", y=0.982)

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig4_Vertical_Validation_Benchmarks"))


if __name__ == "__main__":
    main()
