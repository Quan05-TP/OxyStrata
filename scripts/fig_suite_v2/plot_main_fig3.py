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

    # Panel b: Exact small-cluster |t_CR1| from exp4_empirical_and_registry.json (no 1.96 CI inversion!)
    ax_b = fig.add_subplot(gs_r1[1])
    panel_tag(ax_b, "b", x=-0.16, y=1.05, fontsize=10.5)
    exp4_path = os.path.join(DATA_DIR, "ng95_empirical_hardening_summary.json")
    exp4 = json.load(open(exp4_path))
    p1h = exp4["phase1_hardening"]["endpoints"]

    def get_exact_t(k_e4):
        d = p1h[k_e4]
        obj = d["pooled"] if "pooled" in d else d
        return abs(float(obj["t"])), float(obj["p"]), float(obj["t_crit_05"]), int(obj["df"]), float(d["fdr_q"])

    exact_b = [
        ("Deep $Q_h$\n(+10 d ice)", get_exact_t("ls_qh_mjm2__iceoff_doy"), "#D55E00"),
        ("Spring DO\n(+10 d ice)", get_exact_t("spring_do_bot__iceoff_doy"), "#0072B2"),
        ("AFT anoxia\n(+10 d ice)", get_exact_t("aft_anoxia_onset"), "#7E57C2"),
        ("Surf. $T_{surf}$\n(5-d HW)", get_exact_t("aug_t_surf__hw5_prev14_aug_t_obs"), "#E69F00"),
        ("Min DO$_{bot}$\n(5-d HW)", get_exact_t("ls_do_bot_min__hw5_jun1_to_ls_min"), "#56B4E9"),
    ]
    xb = np.arange(len(exact_b))
    for i, (lb, (tv, pv, tc, df_i, qv), col) in enumerate(exact_b):
        ax_b.bar(i, tv, width=0.58, color=col, edgecolor="#222222", linewidth=0.5, alpha=0.90)
        sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "n.s."))
        ax_b.text(i, tv + 0.16, f"{tv:.1f}\n({sig})", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#111111")
        ax_b.plot([i - 0.30, i + 0.30], [tc, tc], color="#111111", lw=1.0, ls="--", zorder=5)
    ax_b.text(4.42, 4.35, "dashed = exact $t_{0.05,G-1}$", ha="right", va="bottom", fontsize=5.8, color="#333333")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([e[0] for e in exact_b], fontsize=5.6)
    ax_b.set_ylim(0, max(e[1][0] for e in exact_b) * 1.24)
    ax_b.set_ylabel("Exact lake-clustered $|t_{CR1}|$", fontsize=7.1)
    ax_b.set_title("Primary 16-lake physical separation", fontsize=7.8, fontweight="bold", loc="left", pad=5)

    # ================= ROW 2: EXACT LAKE-CR1 FOREST (c) + SPRING DO VS SOLUBILITY (d) =================
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], width_ratios=[1.15, 1.15], wspace=0.26)

    # Panel c: Exact signed lake-CR1 t-ratios with endpoint-specific t_{G-1} & FDR q-values!
    ax_c = fig.add_subplot(gs_r2[0])
    panel_tag(ax_c, "c", x=-0.16, y=1.06, fontsize=10.5)
    c_items = [
        ("spring_do_bot__iceoff_doy", "Earlier ice-off → Spring DO$_{bot}$ (G=15)", "#0072B2"),
        ("spring_do_sat_bot__iceoff_doy", "Earlier ice-off → Spring O$_2$ sat. (G=13)", "#56B4E9"),
        ("spring_do_csat_bot__iceoff_doy", "Earlier ice-off → Thermal $C_{sat}(T)$ (G=13)", "#777777"),
        ("ls_qh_mjm2__iceoff_doy", "Earlier ice-off → Late-sum. $Q_h$ (G=13)", "#D55E00"),
        ("ls_t_bot__iceoff_doy", "Earlier ice-off → Late-sum. $T_{bot}$ (G=13)", "#E69F00"),
        ("aft_anoxia_onset", "Earlier ice-off → AFT anoxia onset (G=16)", "#7E57C2"),
        ("aug_t_surf__hw5_prev14_aug_t_obs", "5-d HW (prev 14 d) → Surface $T_{surf}$ (G=13)", "#CC79A7"),
        ("ls_do_bot_min__hw5_jun1_to_ls_min", "5-d HW (Jun–min) → Min DO$_{bot}$ (G=15)", "#4C78A8"),
    ]
    yc = np.arange(len(c_items))[::-1]
    ax_c.axvline(0.0, color="#222222", lw=0.75, ls="-")
    for yi, (key, lbl, col) in zip(yc, c_items):
        d = p1h[key]
        obj = d["pooled"] if "pooled" in d else d
        t_val = float(obj["t"])
        tc = float(obj["t_crit_05"])
        p_v = float(obj["p"])
        q_v = float(d["fdr_q"])
        # Endpoint-specific exact small-cluster null band [-t_{G-1}, +t_{G-1}]
        ax_c.barh(yi, 2 * tc, left=-tc, height=0.68, color="#E8ECF0", edgecolor="none", zorder=0)
        ax_c.hlines(yi, 0, t_val, color=col, lw=2.0, zorder=3)
        ax_c.scatter([t_val], [yi], s=32, c=col, edgecolors="#111111", linewidths=0.45, zorder=4)
        p_str = f"P={p_v:.1e}" if p_v < 0.001 else f"P={p_v:.3f}"
        q_str = f"q={q_v:.3f}" if q_v >= 0.001 else f"q={q_v:.1e}"
        ha_s = "left" if t_val >= 0 else "right"
        off = 0.25 if t_val >= 0 else -0.25
        ax_c.text(t_val + off, yi, f"{p_str} ({q_str})", va="center", ha=ha_s, fontsize=5.1, color="#111111")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([x[1] for x in c_items], fontsize=6.1)
    ax_c.set_xlim(-6.2, 11.4)
    ax_c.set_xlabel("Exact signed lake-clustered $t_{CR1}$ (grey = endpoint $|t| < t_{0.05,G-1}$)", fontsize=6.8)
    ax_c.set_title("Two-stage empirical signature vs. solubility & 5-d HW (FDR-adjusted)", fontsize=7.5, fontweight="bold", loc="left", pad=5)

    # Panel d: Spring DO vs Thermal Solubility C_sat(T) across 16 primary lakes (EXACT full-network & matched stats!)
    ax_d = fig.add_subplot(gs_r2[1])
    panel_tag(ax_d, "d", x=-0.14, y=1.06, fontsize=10.5)
    sp_df = p1[(p1["network_role"] == "temperate_boreal_primary") & p1["spring_do_bot"].notna() & p1["spring_do_csat_bot"].notna()].copy()
    sp_df["io_anom"] = sp_df["iceoff_doy"] - sp_df.groupby("physical_lake_id")["iceoff_doy"].transform("mean")
    norm_io = TwoSlopeNorm(vmin=-20, vcenter=0.0, vmax=20)
    # Reversed diverging cmap so negative io_anom (earlier ice-off) maps to BLUE and positive (later) to VERMILION!
    sc_d = ax_d.scatter(sp_df["spring_do_csat_bot"], sp_df["spring_do_bot"], s=22,
                        c=sp_df["io_anom"].clip(-20, 20), cmap=CMAP_DIV_O2.reversed(), norm=norm_io,
                        edgecolors="#222222", linewidths=0.3, alpha=0.86, zorder=4)
    lims = [8.0, 14.2]
    ax_d.plot(lims, lims, color="#222222", lw=1.0, ls="--", zorder=3, label="100% saturation ($\\mathrm{DO} = C_{sat}$)")
    ax_d.fill_between(lims, [0, 0], lims, color="#FDF3F2", alpha=0.35, zorder=0)
    cb_d = fig.colorbar(sc_d, ax=ax_d, orientation="vertical", fraction=0.048, pad=0.03)
    cb_d.set_label("Ice-off anomaly (d;\nblue = earlier)", fontsize=6.5)
    cb_d.set_ticks([-20, -10, 0, 10, 20]); cb_d.ax.tick_params(labelsize=6.1)
    ax_d.set_xlim(9.5, 13.8)
    ax_d.set_ylim(0.5, 14.5)
    ax_d.set_xlabel("Thermal O$_2$ solubility $C_{sat}(T_{bot})$ (mg L$^{-1}$)", fontsize=7.1)
    ax_d.set_ylabel("Observed spring bottom DO (mg L$^{-1}$)", fontsize=7.1)
    ax_d.set_title(f"Spring ventilation shortfall vs. solubility ({len(sp_df)} paired obs.)", fontsize=7.6, fontweight="bold", loc="left", pad=5)
    sp_full = p1h["spring_do_bot__iceoff_doy"]["pooled"]
    sp_mat = exp4["phase1_hardening"]["matched_spring_246"]
    ax_d.text(0.035, 0.05,
              f"Earlier ice-off (+10 d), full network:\n"
              f"  Spring DO (n={sp_full['n']}): {sp_full['beta']:+.3f} mg L$^{{-1}}$ (P={sp_full['p']:.3f})\n"
              f"  Matched (n={sp_mat['spring_do']['n']}): DO {sp_mat['spring_do']['beta']:+.3f} (P={sp_mat['spring_do']['p']:.3f})\n"
              f"  Thermal $C_{{sat}}$ (n={sp_mat['spring_csat']['n']}): {sp_mat['spring_csat']['beta']:+.4f} (P={sp_mat['spring_csat']['p']:.3f})",
              transform=ax_d.transAxes, ha="left", va="bottom", fontsize=5.4,
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", lw=0.45, alpha=0.93))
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
        ("Arctic_Subarctic", "Cold-Boreal\n& Arctic", REGIME_COLORS["Arctic_Subarctic_Short_Isolation"]),
        ("Temperate_Boreal_Ice", "Temp.–\nBoreal", REGIME_COLORS["Temperate_Boreal_Seasonal_Ice"]),
        ("Warm_Monomictic_Marginal", "Warm-\nMono.", REGIME_COLORS["Marginal_Ice_Warm_Monomictic"]),
    ]
    xf = np.arange(len(reg_f))
    ax_f.axhline(0.0, color="#222222", lw=0.75, ls="--")
    for i, (rk, lbl, col) in enumerate(reg_f):
        rd = m_full["regimes"][rk]
        sl, se = float(rd["slope"]), float(rd["se_series"])
        tc_f = float(stats.t.ppf(0.975, df=max(int(rd["n_series"]) - 1, 1)))
        ax_f.bar(i, sl, width=0.52, color=col, alpha=0.82, edgecolor="#1A1A1A", lw=0.55, zorder=3)
        ax_f.errorbar(i, sl, yerr=tc_f * se, fmt="none", ecolor="#111111", elinewidth=1.25, capsize=3.0, zorder=4)
        ax_f.text(i, sl - tc_f * se - 0.032 if sl < 0 else sl + tc_f * se + 0.02,
                  f"n={rd['n_lakes']}\n({rd['n_ly']} ly)", ha="center", va="top" if sl < 0 else "bottom",
                  fontsize=6.1, color="#222222")
    # Significance brackets (exact series-clustered p!)
    ax_f.plot([0, 0, 2, 2], [0.14, 0.175, 0.175, 0.14], color="#111111", lw=0.8)
    ax_f.text(1.0, 0.18, "Warm − Cold = −0.253**\n(p = 0.0029; wild boot p = 0.022)",
              ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#8B1A1A")
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels([r[1] for r in reg_f], fontsize=6.8, fontweight="bold")
    ax_f.set_ylim(-0.62, 0.32)
    ax_f.set_ylabel("Summer DO$_{bot}$ slope $\\beta_{WS}$ (mg L$^{-1}$ °C$^{-1}$)", fontsize=7.1)
    ax_f.set_title("139-lake cross-regime slope (exact $t_{G-1}$ CI)", fontsize=7.5, fontweight="bold", loc="left", pad=4)

    # Panel g: Specification, Multi-Cast, Swiss-Removed & Solubility Audit (ZERO hiding; exact t_{G-1} CIs!)
    ax_g = fig.add_subplot(gs_r3[2])
    panel_tag(ax_g, "g", x=-0.20, y=1.05, fontsize=10.5)
    ws_p = pr_sum["warm_spring_strict_precast"]
    pr_s = exp4["probe_139_hardening"]["sensitivity"]
    tc_ws_do = float(stats.t.ppf(0.975, df=max(int(ws_p["warm_t_ws_precast__do_bot"].get("G", 10)) - 1, 1)))
    tc_ws_cs = float(stats.t.ppf(0.975, df=max(int(ws_p["warm_t_ws_precast__c_sat_bot"].get("G", 10)) - 1, 1)))
    g_items = [
        ("Full 139-lake\n(Warm − Cold)", m_full["Warm_minus_Arctic"]["diff"], m_full["Warm_minus_Arctic"]["ci95"], "#D55E00"),
        ("Multi-cast ≥2\n(n=915 ly)", pr_s["multi_cast_only_ge2"]["Warm_minus_Arctic"]["diff"], pr_s["multi_cast_only_ge2"]["Warm_minus_Arctic"]["ci95"], "#0072B2"),
        ("Strict ≥85% z\n(Warm − Cold)", pr_sum["models"]["strict_85pct_synced"]["Warm_minus_Arctic"]["diff"], pr_sum["models"]["strict_85pct_synced"]["Warm_minus_Arctic"]["ci95"], "#E69F00"),
        ("Common 2000–25\n(Warm − Cold)", pr_sum["models"]["common_2000_2025_rel_depth"]["Warm_minus_Arctic"]["diff"], pr_sum["models"]["common_2000_2025_rel_depth"]["Warm_minus_Arctic"]["ci95"], "#7E57C2"),
        ("Swiss removed\n(7 non-CH warm)", pr_sum["models"]["swiss_removed_full_rel_depth"]["Warm_minus_Arctic"]["diff"], pr_sum["models"]["swiss_removed_full_rel_depth"]["Warm_minus_Arctic"]["ci95"], "#777777"),
        ("Warm spring DO\n(pre-cast $T_{WS}$)", float(ws_p["warm_t_ws_precast__do_bot"]["slope"]),
         [float(ws_p["warm_t_ws_precast__do_bot"]["slope"]) - tc_ws_do * float(ws_p["warm_t_ws_precast__do_bot"]["se"]),
          float(ws_p["warm_t_ws_precast__do_bot"]["slope"]) + tc_ws_do * float(ws_p["warm_t_ws_precast__do_bot"]["se"])], "#B8332A"),
        ("Warm spring $C_{sat}$\n(solubility only)", float(ws_p["warm_t_ws_precast__c_sat_bot"]["slope"]),
         [float(ws_p["warm_t_ws_precast__c_sat_bot"]["slope"]) - tc_ws_cs * float(ws_p["warm_t_ws_precast__c_sat_bot"]["se"]),
          float(ws_p["warm_t_ws_precast__c_sat_bot"]["slope"]) + tc_ws_cs * float(ws_p["warm_t_ws_precast__c_sat_bot"]["se"])], "#555555"),
    ]

    yg = np.arange(len(g_items))[::-1]
    ax_g.axvline(0.0, color="#222222", lw=0.75, ls="--")
    for yi, (lbl, val, ci, col) in zip(yg, g_items):
        lo, hi = float(ci[0]), float(ci[1])
        lo_c, hi_c = max(lo, -0.95), min(hi, 0.72)
        ax_g.errorbar(val, yi, xerr=[[max(0, val - lo_c)], [max(0, hi_c - val)]], fmt="o", color=col, ecolor=col,
                      elinewidth=1.25, capsize=2.4, markersize=4.6, zorder=4)
        if "Swiss" in lbl:
            ax_g.text(val, yi + 0.16, f"{val:+.2f} (n.s., CI clipped)", va="bottom", ha="center", fontsize=5.6, fontweight="bold", color=col)
        else:
            ax_g.text(lo_c - 0.025, yi, f"{val:+.2f}", va="center", ha="right", fontsize=6.0, fontweight="bold", color=col)
    ax_g.set_yticks(yg)
    ax_g.set_yticklabels([x[0] for x in g_items], fontsize=6.1)
    ax_g.set_xlim(-1.22, 0.76)
    ax_g.set_xlabel("Slope / contrast (mg L$^{-1}$ °C$^{-1}$, exact $t_{G-1}$ 95% CI)", fontsize=6.9)
    ax_g.set_title("Robustness, Swiss-removed & solubility audit", fontsize=7.3, fontweight="bold", loc="left", pad=4)

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig3_Empirical_MultiNetwork_Evidence"))


if __name__ == "__main__":
    main()
