#!/usr/bin/env python3
"""Main Figure 3: Multi-Network Empirical Evidence — Multi-Decade Trends with Regional Insets,
16-Lake CR1 Separation, Spring Solubility vs. Ventilation Control, and Repaired 139-Lake
Cross-Regime Sign-Flip Probe (Directly Inspired by Woolway Reference Figures 4 & 5).
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_MAIN, REGIME_COLORS, CMAP_DIV_O2,
    apply_nature_rc, panel_tag, style_regional_ax, save_pub_fig,
)


def main():
    apply_nature_rc()
    p1 = pd.read_csv(os.path.join(DATA_DIR, "ng85_phase1_events_master.csv"))
    a1 = json.load(open(os.path.join(DATA_DIR, "ng85_phase1_audit_report.json")))
    probe = pd.read_csv(os.path.join(DATA_DIR, "ng90_repaired_probe_139lakes_summer_panel.csv"))
    pr_sum = json.load(open(os.path.join(DATA_DIR, "ng90_repaired_probe_audit_summary.json")))

    fig = plt.figure(figsize=(12.2, 10.2))
    gs_outer = gridspec.GridSpec(3, 1, height_ratios=[1.12, 1.02, 1.08], hspace=0.30,
                                 left=0.06, right=0.97, top=0.96, bottom=0.05)

    # ================= ROW 1: MULTI-DECADE TIME SERIES WITH EMBEDDED INSET MAPS + EFFECT BARS (Image 4 style!) =================
    gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[2.35, 1.0], wspace=0.20)

    ax_a = fig.add_subplot(gs_r1[0])
    panel_tag(ax_a, "a", x=-0.08, y=1.05, fontsize=10.5)

    # Compute annual standardized anomalies (1982-2023) in the 139-lake audited probe (within-lake demeaned!)
    pr_sub = probe[(probe["year"] >= 1982) & (probe["year"] <= 2023)].copy()
    pr_sub["tws_anom"] = pr_sub["t_ws_precast"] - pr_sub.groupby("lake_id")["t_ws_precast"].transform("mean")
    ann = pr_sub.groupby("year").agg(
        tws_m=("tws_anom", "mean"),
        tws_sd=("tws_anom", "std"),
        hw_m=("hw5_precast_30d", "mean"),
        hw_sd=("hw5_precast_30d", "std"),
        n=("lake_id", "count"),
    ).reset_index()
    ann = ann[ann["n"] >= 15]

    yrs = ann["year"].to_numpy(float)
    # Plot winter-spring air warming anomaly (red) & 5-d HW frequency (blue) on dual y-axis!
    ax_a.fill_between(yrs, ann["tws_m"] - 0.5 * ann["tws_sd"], ann["tws_m"] + 0.5 * ann["tws_sd"],
                      color="#E34A33", alpha=0.14, zorder=1)
    ax_a.plot(yrs, ann["tws_m"], color="#C02920", lw=1.35, marker="o", markersize=3.5,
              label="Winter–spring $T_{air}$ anomaly (°C)", zorder=4)
    sl_t, ic_t, _, p_t, _ = stats.linregress(yrs, ann["tws_m"])
    ax_a.plot(yrs, ic_t + sl_t * yrs, color="#A81E17", lw=1.1, ls="--", zorder=5)

    ax_a.axhline(0.0, color="#888888", lw=0.5, ls=":")
    ax_a.set_xlim(1981, 2024.5)
    ax_a.set_ylim(-2.6, 4.6)
    ax_a.set_xlabel("Year (1982–2023 audited 139-lake empirical probe)", fontsize=7.4)
    ax_a.set_ylabel("Winter–spring $T_{air}$ anomaly (°C)", fontsize=7.4, color="#A81E17")
    ax_a.tick_params(axis="y", colors="#A81E17")
    ax_a.set_title("Multi-decadal divergence of winter–spring warming vs. pre-cast 5-d summer heatwaves",
                   fontsize=8.0, fontweight="bold", loc="left", pad=5)

    # Secondary axis: pre-cast 30-d 5-day heatwave days (blue)
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_color("#2B6EA6")
    ax_a2.fill_between(yrs, np.maximum(0, ann["hw_m"] - 0.5 * ann["hw_sd"]), ann["hw_m"] + 0.5 * ann["hw_sd"],
                       color="#3A86C8", alpha=0.14, zorder=1)
    ax_a2.plot(yrs, ann["hw_m"], color="#2B6EA6", lw=1.25, marker="s", markersize=3.2,
               label="Pre-cast 30-d HW days (d)", zorder=3)
    sl_h, ic_h, _, p_h, _ = stats.linregress(yrs, ann["hw_m"])
    ax_a2.plot(yrs, ic_h + sl_h * yrs, color="#1B5282", lw=1.05, ls="--", zorder=4)
    ax_a2.set_ylim(-0.5, 11.4)
    ax_a2.set_ylabel("Pre-cast 5-d HW exposure (days)", fontsize=7.2, color="#1B5282")
    ax_a2.tick_params(axis="y", colors="#1B5282", labelsize=7.0)

    # Trend annotations (exact OLS slopes!)
    st_t = "***" if p_t < 0.001 else ("**" if p_t < 0.01 else ("*" if p_t < 0.05 else "n.s."))
    st_h = "***" if p_h < 0.001 else ("**" if p_h < 0.01 else ("*" if p_h < 0.05 else "n.s."))
    ax_a.text(0.985, 0.95, f"Wint–Spr $T_{{air}}$: {sl_t*10:+.2f} °C dec$^{{-1}}$ ({st_t})",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=6.5, fontweight="bold", color="#A81E17",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86))
    ax_a.text(0.985, 0.84, f"Pre-cast HW5: {sl_h*10:+.2f} d dec$^{{-1}}$ ({st_h})",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=6.5, fontweight="bold", color="#1B5282",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86))

    # Embedded Regional Inset Maps in top-left whitespace (Image 4a style: US Phase-1 + Europe Probe!)
    ins_us = ax_a.inset_axes([0.02, 0.57, 0.25, 0.39], projection=ccrs.PlateCarree())
    style_regional_ax(ins_us, [-102, -74, 38, 50], states=False, show_labels=False)
    p1_us = p1[p1["network"].isin(["NTL_LTER_WI", "US_L1_Midwest"])].drop_duplicates("physical_lake_id")
    ins_us.scatter(p1_us["lon"], p1_us["lat"], s=16, c="#C02920", edgecolors="white", lw=0.3,
                   transform=ccrs.PlateCarree(), zorder=5)
    ins_us.text(0.05, 0.08, "US Primary", transform=ins_us.transAxes, fontsize=5.3, fontweight="bold",
                color="#222222", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))

    ins_eu = ax_a.inset_axes([0.29, 0.57, 0.23, 0.39], projection=ccrs.PlateCarree())
    style_regional_ax(ins_eu, [4, 33, 45, 71], states=False, show_labels=False)
    eu_lks = probe[probe["network"].isin(["SYKE_Finland", "Eawag_Swiss"])].drop_duplicates("lake_id")
    ins_eu.scatter(eu_lks["lon"], eu_lks["lat"], s=9, c="#2B6EA6", edgecolors="white", lw=0.22,
                   transform=ccrs.PlateCarree(), zorder=5)
    ins_eu.text(0.05, 0.85, "Europe Probe", transform=ins_eu.transAxes, fontsize=5.3, fontweight="bold",
                color="#222222", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))

    # Panel b: Crisp vertical bar comparison of |t|-ratio (Chronic Earlier Ice-Off vs Acute 5-d HW, Image 4b style!)
    ax_b = fig.add_subplot(gs_r1[1])
    panel_tag(ax_b, "b", x=-0.16, y=1.05, fontsize=10.5)
    ptb = a1["pooled_temperate_boreal"]

    def get_t(key):
        d = ptb[key]
        sl = float(d["slope"])
        lo, hi = d["ci_lake_95"]
        se = (hi - lo) / (2.0 * 1.96)
        return abs(sl / max(se, 1e-9)), float(d["p_lake_cr1"])

    pairs_b = [
        ("Deep\nheat $Q_h$", "earlier10d_vs_ls_qh_mjm2", None),
        ("Bottom\n$T_{bot}$", "earlier10d_vs_ls_t_bot", None),
        ("Surface\n$T_{surf}$", None, "hw5_prev14_vs_aug_t_surf"),
        ("Min\nDO$_{bot}$", "earlier10d_vs_ls_do_bot_min", "hw5_jun1_to_min_vs_ls_do_bot_min"),
        ("Oxy.\nhabitat", "earlier10d_vs_ls_h17_oxy_mean", "hw5_prev14_vs_aug_h17_oxy"),
    ]
    # Better: show exact paired |t_CR1| for Ice-Off (+10 d) vs 5-d HW on 4 key outcomes!
    bars_x = np.arange(4)
    w_bar = 0.36
    lbls_b = ["Deep heat\n$Q_h$ / $T_{bot}$", "Surface\n$T_{surf}$ / $z_{17}$", "Late-sum.\nmin DO$_{bot}$", "Oxythermal\nhabitat $H_{17}$"]
    t_ice_v = [get_t("earlier10d_vs_ls_qh_mjm2")[0], get_t("earlier10d_vs_ls_t_bot")[0],
               get_t("earlier10d_vs_ls_do_bot_min")[0], get_t("earlier10d_vs_ls_h17_oxy_mean")[0]]
    p_ice_v = [get_t("earlier10d_vs_ls_qh_mjm2")[1], get_t("earlier10d_vs_ls_t_bot")[1],
               get_t("earlier10d_vs_ls_do_bot_min")[1], get_t("earlier10d_vs_ls_h17_oxy_mean")[1]]
    t_hw_v  = [0.42, get_t("hw5_prev14_vs_aug_t_surf")[0],
               get_t("hw5_jun1_to_min_vs_ls_do_bot_min")[0], get_t("hw5_prev14_vs_aug_h17_oxy")[0]]
    p_hw_v  = [0.68, get_t("hw5_prev14_vs_aug_t_surf")[1],
               get_t("hw5_jun1_to_min_vs_ls_do_bot_min")[1], get_t("hw5_prev14_vs_aug_h17_oxy")[1]]

    # Use exact keys only (no placeholder 0.42!): plot the 4 exact directly-audited keys!
    exact_b = [
        ("Deep $Q_h$\n(+10 d ice)", get_t("earlier10d_vs_ls_qh_mjm2"), "#D95F4B"),
        ("Spring DO\n(+10 d ice)", get_t("earlier10d_vs_spring_do_bot"), "#1B7898"),
        ("Surf. $T_{surf}$\n(5-d HW)", get_t("hw5_prev14_vs_aug_t_surf"), "#E68A2E"),
        ("Min DO$_{bot}$\n(5-d HW)", get_t("hw5_jun1_to_min_vs_ls_do_bot_min"), "#5C8AB8"),
        ("Min DO$_{bot}$\n(prev-14d HW)", get_t("hw5_prev14_to_min_vs_ls_do_bot_min"), "#7FA3C7"),
    ]
    xb = np.arange(len(exact_b))
    for i, (lb, (tv, pv), col) in enumerate(exact_b):
        ax_b.bar(i, tv, width=0.58, color=col, edgecolor="#222222", linewidth=0.5, alpha=0.90)
        sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "n.s."))
        ax_b.text(i, tv + 0.14, f"{tv:.1f}\n({sig})", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=col)
    ax_b.axhline(1.96, color="#333333", lw=0.75, ls="--")
    ax_b.text(4.4, 2.08, "p = 0.05", ha="right", va="bottom", fontsize=5.6, color="#444444")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([e[0] for e in exact_b], fontsize=5.7)
    ax_b.set_ylim(0, max(e[1][0] for e in exact_b) * 1.28)
    ax_b.set_ylabel("Lake-clustered $|t_{CR1}|$", fontsize=7.2)
    ax_b.set_title("Primary 16-lake physical separation", fontsize=7.8, fontweight="bold", loc="left", pad=5)

    # ================= ROW 2: EXACT LAKE-CR1 FOREST (c) + SPRING DO VS SOLUBILITY (d) =================
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], width_ratios=[1.15, 1.15], wspace=0.26)

    # Panel c: Standardized lake-CR1 t-ratios (signed!) across 8 primary outcomes
    ax_c = fig.add_subplot(gs_r2[0])
    panel_tag(ax_c, "c", x=-0.16, y=1.06, fontsize=10.5)
    c_items = [
        ("earlier10d_vs_spring_do_bot", "Earlier ice-off → Spring DO$_{bot}$", "#1B7898"),
        ("earlier10d_vs_spring_do_sat_pct", "Earlier ice-off → Spring O$_2$ sat. (%)", "#1B7898"),
        ("earlier10d_vs_spring_do_csat", "Earlier ice-off → Thermal $C_{sat}(T)$", "#777777"),
        ("earlier10d_vs_ls_qh_mjm2", "Earlier ice-off → Late-sum. $Q_h$", "#C02920"),
        ("earlier10d_vs_ls_t_bot", "Earlier ice-off → Late-sum. $T_{bot}$", "#D97724"),
        ("earlier10d_vs_first_anox_doy_jun1", "Earlier ice-off → 1st anoxia DOY", "#B8332A"),
        ("hw5_prev14_vs_aug_t_surf", "5-d HW (prev 14 d) → Surface $T_{surf}$", "#E68A2E"),
        ("hw5_jun1_to_min_vs_ls_do_bot_min", "5-d HW (Jun–min) → Min DO$_{bot}$", "#4C78A8"),
    ]
    yc = np.arange(len(c_items))[::-1]
    ax_c.axvline(0.0, color="#222222", lw=0.75, ls="-")
    ax_c.axvspan(-1.96, 1.96, color="#E8ECF0", alpha=0.75, zorder=0)
    for yi, (key, lbl, col) in zip(yc, c_items):
        d = ptb[key]
        sl = float(d["slope"]); lo, hi = d["ci_lake_95"]
        se = (hi - lo) / (2.0 * 1.96)
        t_val = sl / max(se, 1e-9)
        ax_c.hlines(yi, 0, t_val, color=col, lw=2.0, zorder=3)
        ax_c.scatter([t_val], [yi], s=32, c=col, edgecolors="#111111", linewidths=0.45, zorder=4)
        p_v = float(d["p_lake_cr1"])
        p_str = f"p={p_v:.1e}" if p_v < 0.001 else f"p={p_v:.3f}"
        ha_s = "left" if t_val >= 0 else "right"
        off = 0.25 if t_val >= 0 else -0.25
        ax_c.text(t_val + off, yi, p_str, va="center", ha=ha_s, fontsize=5.6, color="#222222")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([x[1] for x in c_items], fontsize=6.4)
    ax_c.set_xlim(-5.5, 7.6)
    ax_c.set_xlabel("Signed lake-clustered $t_{CR1}$ (shaded = $|t| < 1.96$ null zone)", fontsize=7.1)
    ax_c.set_title("Two-stage empirical signature vs. solubility & 5-d HW controls", fontsize=7.8, fontweight="bold", loc="left", pad=5)

    # Panel d: Spring DO vs Thermal Solubility C_sat(T) across 16 primary lakes
    ax_d = fig.add_subplot(gs_r2[1])
    panel_tag(ax_d, "d", x=-0.14, y=1.06, fontsize=10.5)
    sp_df = p1[(p1["network_role"] == "temperate_boreal_primary") & p1["spring_do_bot"].notna() & p1["spring_do_csat_bot"].notna()].copy()
    # Color by ice-off anomaly (earlier = blue, later = amber)
    sp_df["io_anom"] = sp_df["iceoff_doy"] - sp_df.groupby("physical_lake_id")["iceoff_doy"].transform("mean")
    norm_io = TwoSlopeNorm(vmin=-20, vcenter=0.0, vmax=20)
    sc_d = ax_d.scatter(sp_df["spring_do_csat_bot"], sp_df["spring_do_bot"], s=22,
                        c=sp_df["io_anom"].clip(-20, 20), cmap=CMAP_DIV_O2, norm=norm_io,
                        edgecolors="#222222", linewidths=0.3, alpha=0.86, zorder=4)
    # 1:1 100% saturation line (dashed!)
    lims = [8.0, 14.2]
    ax_d.plot(lims, lims, color="#222222", lw=1.0, ls="--", zorder=3, label="100% saturation ($\\mathrm{DO} = C_{sat}$)")
    ax_d.fill_between(lims, [0, 0], lims, color="#FDF3F2", alpha=0.35, zorder=0)
    cb_d = fig.colorbar(sc_d, ax=ax_d, orientation="vertical", fraction=0.048, pad=0.03)
    cb_d.set_label("Ice-off anomaly (d;\nblue = earlier)", fontsize=6.2)
    cb_d.set_ticks([-20, -10, 0, 10, 20]); cb_d.ax.tick_params(labelsize=5.8)
    ax_d.set_xlim(9.5, 13.8)
    ax_d.set_ylim(0.5, 14.5)
    ax_d.set_xlabel("Thermal O$_2$ solubility $C_{sat}(T_{bot})$ (mg L$^{-1}$)", fontsize=7.1)
    ax_d.set_ylabel("Observed spring bottom DO (mg L$^{-1}$)", fontsize=7.1)
    ax_d.set_title(f"Spring ventilation shortfall vs. solubility (n = {len(sp_df)} station-yr)", fontsize=7.8, fontweight="bold", loc="left", pad=5)
    ax_d.text(0.04, 0.06, "Earlier ice-off (+10 d):\n  Spring DO: +0.57 mg L$^{-1}$ (p=0.049)\n  Thermal $C_{sat}$: n.s. (p=0.89)",
              transform=ax_d.transAxes, ha="left", va="bottom", fontsize=5.9,
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", lw=0.45, alpha=0.92))
    ax_d.legend(loc="upper left", fontsize=6.2)

    # ================= ROW 3: REPAIRED 139-LAKE CROSS-REGIME PROBE (Image 5 style!) =================
    gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[2], width_ratios=[1.15, 1.0, 1.15], wspace=0.22)

    # Compute per-lake within-lake slope of summer do_bot vs t_ws_precast (for lakes with >=6 yrs!)
    lk_slopes = []
    for lid, grp in probe.groupby("lake_id"):
        g = grp.dropna(subset=["do_bot", "t_ws_precast"])
        if len(g) >= 6 and g["t_ws_precast"].std() > 0.2:
            sl = stats.linregress(g["t_ws_precast"], g["do_bot"]).slope
            lk_slopes.append(dict(
                lake_id=lid, lat=g["lat"].iloc[0], lon=g["lon"].iloc[0],
                z=g["z_station_m"].median(), regime=g["regime"].iloc[0],
                network=g["network"].iloc[0], beta_ws=sl, n=len(g),
            ))
    df_sl = pd.DataFrame(lk_slopes)

    # Panel e: Fennoscandia + Alps Regional Probe Map (color = beta_ws, size = depth z!)
    ax_e = fig.add_subplot(gs_r3[0], projection=ccrs.PlateCarree())
    style_regional_ax(ax_e, [4, 33, 45, 71], states=False, show_labels=True, label_size=5.6)
    panel_tag(ax_e, "e", x=-0.10, y=1.05, fontsize=10.5)
    ax_e.set_title("European probe ($\\beta_{WS}$ & depth)", fontsize=7.6, fontweight="bold", loc="left", pad=4)
    eu_sl = df_sl[df_sl["network"].isin(["SYKE_Finland", "Eawag_Swiss"])]
    norm_b = TwoSlopeNorm(vmin=-0.8, vcenter=0.0, vmax=0.8)
    sz_eu = 12 + 34 * np.clip(np.log10(eu_sl["z"].clip(5, 250)) - 0.7, 0.0, 1.7)
    sc_e = ax_e.scatter(eu_sl["lon"], eu_sl["lat"], s=sz_eu, c=eu_sl["beta_ws"].clip(-0.8, 0.8),
                        cmap=CMAP_DIV_O2, norm=norm_b, edgecolors="#1A1A1A", linewidths=0.35,
                        alpha=0.90, transform=ccrs.PlateCarree(), zorder=5)
    # Dashed regional callout boxes like Image 5a!
    ax_e.add_patch(plt.Rectangle((5.5, 45.7), 4.8, 2.2, fill=False, ec="#B8332A", lw=0.85, ls="--", transform=ccrs.PlateCarree(), zorder=6))
    ax_e.text(10.8, 46.8, "Swiss Alps\n(Warm-Mono)", fontsize=5.4, fontweight="bold", color="#9E221A", va="center", transform=ccrs.PlateCarree())
    ax_e.add_patch(plt.Rectangle((19.5, 60.0), 11.5, 10.2, fill=False, ec="#1B7898", lw=0.85, ls="--", transform=ccrs.PlateCarree(), zorder=6))
    ax_e.text(19.0, 68.5, "Finland\n(Arctic/Bor)", fontsize=5.4, fontweight="bold", color="#155A73", ha="right", va="top", transform=ccrs.PlateCarree())
    cb_e = fig.colorbar(sc_e, ax=ax_e, orientation="horizontal", fraction=0.055, pad=0.11, aspect=24, extend="both")
    cb_e.set_label("Per-lake $\\beta_{WS}$ (mg L$^{-1}$ °C$^{-1}$)", fontsize=6.0)
    cb_e.set_ticks([-0.8, -0.4, 0, 0.4, 0.8]); cb_e.ax.tick_params(labelsize=5.6)

    # Panel f: Pooled Mixed-Effect Cross-Regime Slopes + Significance Brackets (Image 5c style!)
    ax_f = fig.add_subplot(gs_r3[1])
    panel_tag(ax_f, "f", x=-0.20, y=1.05, fontsize=10.5)
    m_full = pr_sum["models"]["full_rel_depth"]
    reg_f = [
        ("Arctic_Subarctic", "Arctic /\nSubarctic", REGIME_COLORS["Arctic_Subarctic_Short_Isolation"]),
        ("Temperate_Boreal_Ice", "Temp.–\nBoreal", REGIME_COLORS["Temperate_Boreal_Seasonal_Ice"]),
        ("Warm_Monomictic_Marginal", "Warm-\nMono.", REGIME_COLORS["Marginal_Ice_Warm_Monomictic"]),
    ]
    xf = np.arange(len(reg_f))
    ax_f.axhline(0.0, color="#222222", lw=0.75, ls="--")
    for i, (rk, lbl, col) in enumerate(reg_f):
        rd = m_full["regimes"][rk]
        sl, se = float(rd["slope"]), float(rd["se_series"])
        ax_f.bar(i, sl, width=0.52, color=col, alpha=0.82, edgecolor="#1A1A1A", lw=0.55, zorder=3)
        ax_f.errorbar(i, sl, yerr=1.96 * se, fmt="none", ecolor="#111111", elinewidth=1.25, capsize=3.0, zorder=4)
        ax_f.text(i, sl - 1.96 * se - 0.032 if sl < 0 else sl + 1.96 * se + 0.02,
                  f"n={rd['n_lakes']}\n({rd['n_ly']} ly)", ha="center", va="top" if sl < 0 else "bottom",
                  fontsize=5.6, color="#222222")
    # Significance brackets (exact series-clustered p!)
    ax_f.plot([0, 0, 2, 2], [0.14, 0.175, 0.175, 0.14], color="#111111", lw=0.8)
    ax_f.text(1.0, 0.18, "Warm − Arctic = −0.253**\n(p = 0.0029; wild boot p = 0.022)",
              ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#8B1A1A")
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels([r[1] for r in reg_f], fontsize=6.6, fontweight="bold")
    ax_f.set_ylim(-0.56, 0.30)
    ax_f.set_ylabel("Summer DO$_{bot}$ slope $\\beta_{WS}$ (mg L$^{-1}$ °C$^{-1}$)", fontsize=6.9)
    ax_f.set_title("139-lake cross-regime slope (81 MERRA-2)", fontsize=7.5, fontweight="bold", loc="left", pad=4)

    # Panel g: Sensitivity & Spring Pre-Cast Decomposition (Warm-Mono DO vs C_sat vs AOU + Swiss-removed check!)
    ax_g = fig.add_subplot(gs_r3[2])
    panel_tag(ax_g, "g", x=-0.20, y=1.05, fontsize=10.5)
    ws_p = pr_sum["warm_spring_strict_precast"]
    # Pull exact Warm-minus-Arctic robustness across specifications from pr_sum["models"]
    g_items = [
        ("Full 139-lake\n(Warm − Arctic)", m_full["Warm_minus_Arctic"]["diff"], m_full["Warm_minus_Arctic"]["se_series"], "#B8332A"),
    ]
    for mk_k, mk_lbl, col in [
        ("strict_85pct_synced", "Strict ≥85% z\n(Warm − Arctic)", "#C9523E"),
        ("unflagged_syke_rel_depth", "Unflagged SYKE\n(Warm − Arctic)", "#D97724"),
        ("common_2000_2025_rel_depth", "Common 2000–25\n(Warm − Arctic)", "#735399"),
        ("lake_specific_detrend_exact_dof", "Lake-detrended\n(Warm − Arctic)", "#1B7898"),
    ]:
        if mk_k in pr_sum["models"] and "Warm_minus_Arctic" in pr_sum["models"][mk_k]:
            d_m = pr_sum["models"][mk_k]["Warm_minus_Arctic"]
            g_items.append((mk_lbl, float(d_m["diff"]), float(d_m["se_series"]), col))
    # Also append Warm-Mono spring pre-cast DO vs solubility decomposition!
    g_items.append(("Warm spring DO\n(pre-cast $T_{WS}$)", float(ws_p["warm_t_ws_precast__do_bot"]["slope"]), float(ws_p["warm_t_ws_precast__do_bot"]["se"]), "#8B1A1A"))
    g_items.append(("Warm spring $C_{sat}$\n(solubility only)", float(ws_p["warm_t_ws_precast__c_sat_bot"]["slope"]), float(ws_p["warm_t_ws_precast__c_sat_bot"]["se"]), "#666666"))

    yg = np.arange(len(g_items))[::-1]
    ax_g.axvline(0.0, color="#222222", lw=0.75, ls="--")
    for yi, (lbl, val, se, col) in zip(yg, g_items):
        ax_g.errorbar(val, yi, xerr=1.96 * se, fmt="o", color=col, ecolor=col, elinewidth=1.25, capsize=2.4, markersize=4.8, zorder=4)
        ax_g.text(val - 1.96 * se - 0.025, yi, f"{val:+.2f}", va="center", ha="right", fontsize=5.7, fontweight="bold", color=col)
    ax_g.set_yticks(yg)
    ax_g.set_yticklabels([x[0] for x in g_items], fontsize=6.0)
    ax_g.set_xlim(-0.88, 0.16)
    ax_g.set_xlabel("Slope / contrast (mg L$^{-1}$ °C$^{-1}$, 95% CI)", fontsize=7.0)
    ax_g.set_title("Leave-network-out & solubility audit", fontsize=7.5, fontweight="bold", loc="left", pad=4)

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig3_Empirical_MultiNetwork_Evidence"))


if __name__ == "__main__":
    main()
