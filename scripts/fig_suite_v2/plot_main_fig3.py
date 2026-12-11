#!/usr/bin/env python3
"""Main Figure 3: Deduplicated multi-network empirical evidence
(588 unique summer lakes, 11,104 lake-years; 299 non-Swiss spring lakes, 10,132 spring profiles;
hemispheric ecological-year chronology; leave-Switzerland-out and leave-Wisconsin-out sensitivity
with 1-deg spatial-tile CR1 and wild-cluster bootstrap inference; spring-to-summer carryover panel).
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_MAIN, apply_nature_rc, panel_tag, style_robinson_ax, save_pub_fig
)


def main():
    FIG_W = 12.6
    apply_nature_rc(fig_w=FIG_W)

    emp = json.loads(open(os.path.join(DATA_DIR, "v6_global_dedup_empirical_summary.json"), encoding="utf-8").read())
    df_sum = pd.read_csv(os.path.join(DATA_DIR, "v6_global_dedup_empirical_summer_panel.csv"))
    df_co = pd.read_csv(os.path.join(DATA_DIR, "v6_global_spring_to_summer_carryover_panel.csv"))
    reg_map = {r["test_name"]: r for r in emp["regressions"]}
    int_map = {r["test_name"]: r for r in emp["regime_interactions"]}

    # Unique lake locations for global Robinson map
    lakes_u = df_sum.groupby("canonical_id", as_index=False).agg(
        lat=("lat", "first"), lon=("lon", "first"), regime=("regime", "first"),
        n_yrs=("year", "nunique"),
    )

    fig = plt.figure(figsize=(FIG_W, 10.0))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.06, 1.08], width_ratios=[1.16, 1.0],
                           hspace=0.40, wspace=0.44, left=0.05, right=0.98, top=0.93, bottom=0.07)

    # ------------------------------------------------------------------
    # Panel a: Global Robinson Map of Strictly Deduplicated Multi-Decadal Lakes
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    style_robinson_ax(ax_a, show_labels=False)
    panel_tag(ax_a, "a", x=-0.03, y=1.05)
    ax_a.set_title(
        f"Deduplicated empirical panel (N = {emp['n_total_dedup_summer_lakes_5yr']} lakes; {emp['n_total_dedup_summer_lakeyears']:,} lake-yr)",
        loc="left", pad=8,
    )
    reg_cfg = [
        ("Arctic_Subarctic", "Arctic / Subarctic", "#0072B2", "o"),
        ("Temperate_Boreal_Ice", "Temperate–Boreal (ice)", "#E69F00", "o"),
        ("High_Alpine_Ice", "High-Alpine (ice)", "#7E57C2", "D"),
        ("Warm_Monomictic_Marginal", "Warm-Monomictic (8 nations)", "#D55E00", "^"),
    ]
    for rk, lab, col, mk in reg_cfg:
        sub = lakes_u[lakes_u["regime"] == rk]
        if len(sub) == 0:
            continue
        sz = np.clip(18 + 0.9 * sub["n_yrs"], 20, 56) if rk != "Warm_Monomictic_Marginal" else np.clip(36 + 1.4 * sub["n_yrs"], 42, 85)
        ax_a.scatter(
            sub["lon"], sub["lat"], s=sz, c=col, marker=mk, alpha=0.86,
            edgecolors="#1A1A1A", linewidths=0.45, transform=ccrs.PlateCarree(),
            zorder=5 if rk == "Warm_Monomictic_Marginal" else 4,
            label=f"{lab} (n={len(sub)})",
        )
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.50, -0.17), ncol=2, frameon=True,
                facecolor="white", edgecolor="#BBBBBB", framealpha=0.96, handletextpad=0.35, columnspacing=0.9)

    # ------------------------------------------------------------------
    # Panel b: Phase 1 Spring Ventilation Gate (True cast count — ZERO Swiss lakes!)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.24, y=1.05)
    n_spr_casts = int(emp["n_spring_panel_casts_sum"])
    n_spr_lakes = int(emp["n_spring_panel_lakes_5yr"])
    ax_b.set_title(f"Spring bottom DO vs. winter–spring air T\n({n_spr_casts:,} casts; {n_spr_lakes} non-Swiss lakes)", loc="left", pad=8)

    b_keys = [
        ("SPRING_DO_Seasonal_Ice_ALL", "Seasonal-Ice\n(all)", "#0072B2"),
        ("SPRING_DO_Seasonal_Ice_LEAVE_WISCONSIN_OUT", "Seasonal-Ice\n(Leave-WI-Out)", "#56B4E9"),
        ("SPRING_DO_Warm_Monomictic_NO_SWISS", "Warm-Monomictic\n(no Swiss)", "#D55E00"),
        ("SPRING_DO_Warm_Monomictic_DEEP15m_NO_CH", "Warm-Mono. deep\n(≥15 m, no CH)", "#8B2500"),
    ]
    y_pos = np.arange(len(b_keys))
    b_labels = []
    ax_b.axvline(0.0, color="#444444", lw=1.0, ls="--", zorder=1)
    for yi, (tk, lab, col) in enumerate(b_keys):
        r = reg_map[tk]
        b_labels.append(f"{lab}\n(n={r['n_lakes']}, {r['n_clusters']} tiles)")
        b, se = r["beta"], r["se_cr1"]
        ci95 = 1.96 * se
        ax_b.errorbar(b, yi, xerr=ci95, fmt="o", color=col, ecolor=col, elinewidth=2.2,
                      capsize=4.5, capthick=1.6, markersize=8.5, markeredgecolor="#111111", markeredgewidth=0.7, zorder=4)
        ax_b.text(b, yi - 0.30, f"{b:+.3f} ($P_{{\\mathrm{{WCB}}}}$={r['p_wcb']:.3f})", ha="center", va="bottom", color=col, fontweight="bold")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(b_labels)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.68, 0.28)
    ax_b.set_ylim(len(b_keys) + 0.72, -0.78)
    ax_b.set_xlabel(r"Within-lake FE slope $\partial\mathrm{DO}_{\mathrm{spring}}/\partial T_{\mathrm{win-spr}}$ (mg L$^{-1}$ °C$^{-1}$)")
    ax_b.grid(axis="x", ls=":", color="#CCCCCC", alpha=0.8)
    i1 = int_map["INTERACT_SPRING_WarmNoCH_vs_SeasonalIce"]
    i2 = int_map["INTERACT_SPRING_WarmNoCH_vs_SeasonalIceNoWI"]
    ax_b.text(
        0.02, 0.03,
        f"Joint clustered interaction (Warm vs. Ice):\n"
        f"All ice: $\\Delta\\beta$={i1['diff_beta']:+.3f} ($P_{{\\mathrm{{WCB}}}}$={i1['p_wcb']:.4f})\n"
        f"Leave-WI-Out: $\\Delta\\beta$={i2['diff_beta']:+.3f} ($P_{{\\mathrm{{WCB}}}}$={i2['p_wcb']:.4f})",
        transform=ax_b.transAxes, ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8F0", ec="#D55E00", lw=0.9),
    )

    # ------------------------------------------------------------------
    # Panel c: Late-Summer Bottom DO Sensitivity (CR1 & WCB P both reported)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.28, y=1.05)
    ax_c.set_title("Late-summer bottom DO & Leave-Switzerland-Out", loc="left", pad=8)

    c_keys = [
        ("ALL_Arctic_Subarctic", "Arctic / Subarctic", "#0072B2"),
        ("ALL_Temperate_Boreal_Ice", "Temperate–Boreal Ice", "#E69F00"),
        ("ALL_Warm_Monomictic", "Warm-Monomictic ALL", "#D55E00"),
        ("Warm_Monomictic_LEAVE_SWITZERLAND_OUT", "Warm-Mono. No-CH", "#CC79A7"),
        ("Warm_Monomictic_DEEP_15m_NO_CH", "Warm-Mono. ≥15 m No-CH", "#8B2500"),
    ]
    yc = np.arange(len(c_keys))
    c_labels = []
    ax_c.axvline(0.0, color="#444444", lw=1.0, ls="--", zorder=1)
    for yi, (tk, lab, col) in enumerate(c_keys):
        r = reg_map[tk]
        c_labels.append(f"{lab}\n(n={r['n_lakes']}, {r['n_clusters']} tiles)")
        b, se = r["beta"], r["se_cr1"]
        ci95 = 1.96 * se
        ax_c.errorbar(b, yi, xerr=ci95, fmt="s", color=col, ecolor=col, elinewidth=2.2,
                      capsize=4.5, capthick=1.6, markersize=8.0, markeredgecolor="#111111", markeredgewidth=0.7, zorder=4)
        ax_c.text(b, yi - 0.30, f"{b:+.3f} ($P_{{\\mathrm{{CR1}}}}$={r['p_cr1']:.3f}; $P_{{\\mathrm{{WCB}}}}$={r['p_wcb']:.3f})", ha="center", va="bottom", color=col, fontweight="bold")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(c_labels)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.42, 0.14)
    ax_c.set_ylim(len(c_keys) + 0.72, -0.78)
    ax_c.set_xlabel(r"Within-lake FE slope $\partial\mathrm{DO}_{\mathrm{summer}}/\partial T_{\mathrm{win-spr}}$ (mg L$^{-1}$ °C$^{-1}$)")
    ax_c.grid(axis="x", ls=":", color="#CCCCCC", alpha=0.8)
    isum = int_map["INTERACT_SUMMER_Warm_vs_Arctic"]
    ax_c.text(
        0.02, 0.03,
        f"Joint Warm vs. Arctic: $\\Delta\\beta$={isum['diff_beta']:+.3f}, $P_{{\\mathrm{{CR1}}}}$={isum['p_cr1']:.4f}, $P_{{\\mathrm{{WCB}}}}$={isum['p_wcb']:.4f}",
        transform=ax_c.transAxes, ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F4F8FC", ec="#0072B2", lw=0.9),
    )

    # ------------------------------------------------------------------
    # Panel d: Spring-to-Summer Carryover (explicitly distinguish plotted 2-regime subset vs full archive!)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.18, y=1.05)
    n_co_all_lakes = int(df_co["canonical_id"].nunique())
    n_co_all_ly = int(len(df_co))
    sub_2reg = df_co[df_co["regime"].isin(["Temperate_Boreal_Ice", "Warm_Monomictic_Marginal"])]
    n_co_2_lakes = int(sub_2reg["canonical_id"].nunique())
    n_co_2_ly = int(len(sub_2reg))
    ax_d.set_title(
        f"Spring-to-summer DO carryover\n(plotted {n_co_2_lakes} lakes, {n_co_2_ly:,} ly; full archive {n_co_all_lakes})",
        loc="left", pad=8,
    )

    df_co["d_spr"] = df_co["do_bot_spr"] - df_co.groupby("canonical_id")["do_bot_spr"].transform("mean")
    df_co["d_sum"] = df_co["DO_mgL_BOT"] - df_co.groupby("canonical_id")["DO_mgL_BOT"].transform("mean")

    x_grid = np.linspace(-3.5, 3.5, 100)
    for rk, reg_key, col, lab_base in [
        ("Temperate_Boreal_Ice", "CARRYOVER_dDOsum_dDOspr_Temperate_Boreal_Ice", "#0072B2", "Temperate–Boreal Ice"),
        ("Warm_Monomictic_Marginal", "CARRYOVER_dDOsum_dDOspr_Warm_Monomictic_Marginal", "#D55E00", "Warm-Monomictic"),
    ]:
        sub = df_co[df_co["regime"] == rk]
        r = reg_map[reg_key]
        assert int(sub["canonical_id"].nunique()) == int(r["n_lakes"]), (
            f"Carryover plotted/fitted mismatch for {rk}: {sub['canonical_id'].nunique()} vs {r['n_lakes']}"
        )
        ax_d.scatter(sub["d_spr"], sub["d_sum"], s=9, c=col, alpha=0.14, edgecolors="none", zorder=2)
        bins = np.linspace(-3.0, 3.0, 9)
        bx, by, bse = [], [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            g = sub[(sub["d_spr"] >= b0) & (sub["d_spr"] < b1)]
            if len(g) >= 8:
                bx.append(g["d_spr"].mean())
                by.append(g["d_sum"].mean())
                bse.append(g["d_sum"].std() / np.sqrt(len(g)))
        ax_d.errorbar(bx, by, yerr=np.array(bse) * 1.96, fmt="o", color=col, ecolor=col,
                      markersize=6.2, markeredgecolor="#111111", markeredgewidth=0.6, elinewidth=1.4, capsize=3.0, zorder=5)
        sl, se = r["beta"], r["se_cr1"]
        ax_d.plot(x_grid, sl * x_grid, color=col, lw=2.4, zorder=4,
                  label=f"{lab_base} (n={r['n_lakes']}): {sl:+.3f} ± {se:.3f}")
        ax_d.fill_between(x_grid, (sl - 1.96 * se) * x_grid, (sl + 1.96 * se) * x_grid, color=col, alpha=0.14, zorder=3)

    ax_d.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax_d.axvline(0.0, color="#666666", lw=0.8, ls=":")
    ax_d.set_xlim(-3.5, 3.5)
    ax_d.set_ylim(-2.5, 2.5)
    ax_d.set_xlabel(r"Within-lake spring bottom DO anomaly $\Delta\mathrm{DO}_{\mathrm{spring}}$ (mg L$^{-1}$)")
    ax_d.set_ylabel(r"Late-summer bottom DO anomaly $\Delta\mathrm{DO}_{\mathrm{summer}}$ (mg L$^{-1}$)")
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB", framealpha=0.94)
    co_rat = float(emp["carryover_ratio_warm_to_ice"])
    co_ci = emp["carryover_ratio_95ci"]
    ico = int_map["INTERACT_CARRYOVER_Warm_vs_TempBor"]
    ax_d.text(
        0.97, 0.04,
        f"Ratio = {co_rat:.2f}× (95% CI: {co_ci[0]:.2f}–{co_ci[1]:.2f})\n"
        f"Joint diff $P_{{\\mathrm{{WCB}}}}$ = {ico['p_wcb']:.3f}\n"
        f"(both within-regime $P_{{\\mathrm{{WCB}}}}$ ≤ 0.001)",
        transform=ax_d.transAxes, ha="right", va="bottom", fontweight="bold", color="#D55E00",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8F0", ec="#D55E00", lw=0.9),
    )

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig3_Empirical_MultiNetwork_Evidence"), dpi=350, min_print_pt=5.8)


if __name__ == "__main__":
    main()
