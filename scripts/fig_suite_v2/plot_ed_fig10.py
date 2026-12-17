#!/usr/bin/env python3
"""Extended Data Figure 10: Controlled-access UNEP GEMStat (2017) non-Euro-American
hypolimnetic (>= 5.0 m) Mn/Fe screening, separate unfiltered total-metal drinking-water
reservoir corroboration (South America & North Africa), East Asian oxic baseline
(Lake Mashu), and contextual all-year hypolimnetic hydrochemistry (pH, alkalinity, SO4).

Strictly reads ONLY aggregate tracked CSV/JSON files under `data/` with small-cell
suppression (`n < 3` suppressed to NaN/null) — zero raw observation-level GEMStat Limited
rows or singleton concentrations are plotted or required.
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import DATA_DIR, OUT_ED, apply_nature_rc, panel_tag, save_pub_fig, style_robinson_ax


def _fmt_p_tex(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    if p < 1e-3:
        s = f"{p:.1e}"
        m, e = s.split("e")
        return f"{m}×10$^{{{int(e)}}}$"
    return f"{p:.3f}"


def main() -> None:
    FIG_W = 13.6
    apply_nature_rc(fig_w=FIG_W)

    wb_open = pd.read_csv(os.path.join(DATA_DIR, "v6_multiregion_redox_waterbodies.csv"))
    g_sum = pd.read_csv(os.path.join(DATA_DIR, "v6_gemstat_limited_non_euro_summary.csv"))
    g_hc = pd.read_csv(os.path.join(DATA_DIR, "v6_gemstat_limited_hydrochem_summary.csv"))
    with open(os.path.join(DATA_DIR, "v6_gemstat_limited_non_euro_summary.json"), "r", encoding="utf-8") as f:
        g_js = json.load(f)

    # Enforce small-cell filtering prior to plotting
    g_sum_ok = g_sum[g_sum["suppressed_small_cell"] == False].copy()

    fig = plt.figure(figsize=(FIG_W, 10.6))
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[1.08, 1.0], width_ratios=[1.04, 1.04],
        hspace=0.46, wspace=0.30, left=0.07, right=0.98, top=0.94, bottom=0.11,
    )

    # ------------------------------------------------------------------
    # Panel a: Five-continent hypolimnetic Mn/Fe network & screening map
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    panel_tag(ax_a, "a", x=-0.04, y=1.06)
    ax_a.set_title("Five-continent Mn/Fe coverage & GEMStat screening", loc="left", pad=8)
    style_robinson_ax(ax_a, show_labels=False)

    sil = wb_open[wb_open["geology_guild"] == "Soft-Water Siliciclastic / Crystalline"]
    crb = wb_open[wb_open["geology_guild"] == "Carbonate / Alpine & Calcareous"]
    ax_a.scatter(
        sil["lon"], sil["lat"], s=34, marker="o", color="#D55E00", edgecolor="#111111", lw=0.45,
        transform=ccrs.PlateCarree(), zorder=4, label=f"Open diss.: soft-water US ({len(sil)})",
    )
    ax_a.scatter(
        crb["lon"], crb["lat"], s=32, marker="^", color="#0072B2", edgecolor="#111111", lw=0.40,
        transform=ccrs.PlateCarree(), zorder=4, label=f"Open diss.: carb./Alp./calc. ({len(crb)})",
    )
    ax_a.scatter(
        [-64.44], [-31.37], s=95, marker="s", color="#E69F00", edgecolor="#111111", lw=0.9,
        transform=ccrs.PlateCarree(), zorder=7, label="GEMStat tot.: San Roque, AR (1)",
    )
    ax_a.scatter(
        [-6.75, -7.63], [33.93, 32.47], s=95, marker="D", color="#56B4E9", edgecolor="#111111", lw=0.9,
        transform=ccrs.PlateCarree(), zorder=7, label="GEMStat tot.: Morocco dams (2)",
    )
    ax_a.scatter(
        [144.53], [43.59], s=145, marker="*", color="#7E57C2", edgecolor="#111111", lw=0.65,
        transform=ccrs.PlateCarree(), zorder=7, label="GEMStat diss.+tot.: Mashu, JP (oxic)",
    )
    rej_lon = [138.68, 107.38, -69.16, -72.52, -72.25, 35.81]
    rej_lat = [-35.12, -6.53, -18.24, -41.42, -41.13, 32.19]
    ax_a.scatter(
        rej_lon, rej_lat, s=46, marker="X", color="#555555", edgecolor="white", lw=0.35,
        transform=ccrs.PlateCarree(), zorder=6, label="Excluded Mn basins (6; 7 stns)",
    )

    lbl_kw = dict(transform=ccrs.PlateCarree(), fontweight="bold", color="#111111", zorder=8)
    ax_a.text(-55.0, -34.0, "AR", ha="left", va="top", **lbl_kw)
    ax_a.text(-16.5, 29.0, "MA (2)", ha="right", va="top", **lbl_kw)
    ax_a.text(146.5, 35.5, "JP", ha="left", va="top", **lbl_kw)

    sc = g_js["archive_screening"]
    rt = g_js["retained_total_tier"]
    ax_a.text(
        0.50, 0.02,
        f"Screened: {sc['n_stations_total']} stns ({sc['n_countries']} countries) → 0 anoxic Mn-Dis\n"
        f"{rt['n_reservoirs_multi_anoxic']} multi-anox. res. (n={rt['n_reservoirs_2multianox_paired_qa_clean']}, "
        f"{rt['n_reservoirs_2multianox_anox_lt1']} anox.) + 1 ox./hyp.",
        transform=ax_a.transAxes, ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#666666", lw=0.7, alpha=0.95),
    )
    ax_a.legend(
        loc="upper center", bbox_to_anchor=(0.50, -0.02), ncol=2, frameon=True,
        facecolor="white", edgecolor="#BBBBBB", borderpad=0.28, labelspacing=0.22,
        columnspacing=0.85, handletextpad=0.4,
    )

    # ------------------------------------------------------------------
    # Panel b: Total Mn vs DO (separate unfiltered tier; △ = 0.45 µm ref)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.15, y=1.06)
    ax_b.set_title("Total Mn vs. DO (separate unfiltered tier)", loc="left", pad=8)

    bin_order = ["DO < 1.0 (Anoxia)", "1.0 <= DO < 2.0", "2.0 <= DO < 4.0", "DO >= 4.0"]
    bin_lbls = ["< 1\n(Anoxia)", "1–2\n(Hypoxia)", "2–4", "≥ 4\n(Oxic)"]
    x_pos = np.arange(len(bin_order), dtype=float)

    ax_b.axvspan(-0.45, 0.45, color="#FDE8E4", alpha=0.80, zorder=0)
    ax_b.axvspan(0.45, 1.45, color="#FEF4E4", alpha=0.65, zorder=0)
    ax_b.axhline(0.08, color="#CC79A7", lw=1.0, ls=":", zorder=2)
    ax_b.axhline(0.05, color="#444444", lw=0.95, ls="--", zorder=2)
    ax_b.text(3.48, 0.105, "WHO Mn 0.08", ha="right", va="bottom", color="#882255")
    ax_b.text(1.55, 0.044, "EPA Mn 0.05", ha="center", va="top", color="#333333",
              bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.82))

    ar = rt["ARG00008_San_Roque_Dam"]
    ma2 = rt["MAR00002_Sidi_Mohamed_Ben_Abdellah_Dam"]
    ma3 = rt["MAR00003_Al_Massira_Dam"]
    series_cfg = [
        ("ARG00008_San_Roque_Dam", f"San Roque, AR (n={ar['n_total']}; {ar['n_anox']} anox.)", "#D55E00", "s", "-", -0.14, 7.0),
        ("MAR00002_Sidi_Mohamed_Ben_Abdellah_Dam", f"Sidi M.B.A., MA (n={ma2['n_total']}; {ma2['n_anox']} anox.)", "#0072B2", "o", "-", 0.0, 7.0),
        ("MAR00003_Al_Massira_Dam", f"Al Massira, MA (n={ma3['n_total']}; n<3 supp.)", "#56B4E9", "D", "--", 0.14, 6.2),
    ]
    for scope, label, col, mk, ls, dx, ms in series_cfg:
        sub = g_sum_ok[(g_sum_ok["scope"] == scope) & (g_sum_ok["chemical_phase"] == "Total_Unfiltered")].set_index("do_bin")
        xs, ys, ylo, yhi = [], [], [], []
        for xi, bk in zip(x_pos, bin_order):
            if bk not in sub.index or pd.isna(sub.loc[bk, "median_Mn_mgL"]):
                continue
            r = sub.loc[bk]
            med = float(r["median_Mn_mgL"])
            xs.append(xi + dx)
            ys.append(med)
            ylo.append(max(med - float(r["iqr_Mn_p25"]), 0.0))
            yhi.append(max(float(r["iqr_Mn_p75"]) - med, 0.0))
        mfc = "white" if ls == "--" else col
        ax_b.errorbar(
            xs, ys, yerr=[ylo, yhi], fmt=ls + mk, color=col, mfc=mfc, mec="#111111", mew=0.8,
            ms=ms, lw=2.0, capsize=3.5, elinewidth=1.2, zorder=5, label=label,
        )

    jp_tot = g_sum_ok[(g_sum_ok["scope"] == "JPN00016_Lake_Mashu") & (g_sum_ok["chemical_phase"] == "Total_Unfiltered")].iloc[0]
    jp_dis = g_sum_ok[(g_sum_ok["scope"] == "JPN00016_Lake_Mashu") & (g_sum_ok["chemical_phase"] == "Dissolved_0.45um")].iloc[0]
    ax_b.scatter([2.96], [float(jp_tot["median_Mn_mgL"])], s=110, marker="*", color="#7E57C2", edgecolor="#111111", lw=0.6,
                 zorder=6, label=f"Mashu, JP oxic tot. (n={int(jp_tot['n_samples'])})")
    ax_b.scatter([3.20], [float(jp_dis["median_Mn_mgL"])], s=65, marker="^", color="white", edgecolor="#7E57C2", lw=1.4,
                 zorder=6, label=f"Mashu, JP oxic 0.45 µm (n={int(jp_dis['n_samples'])})")

    ax_b.set_yscale("log")
    ax_b.set_xlim(-0.48, 3.54)
    ax_b.set_ylim(0.00012, 9.5)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(bin_lbls)
    ax_b.set_xlabel("Hypolimnetic dissolved oxygen (mg L$^{-1}$)")
    ax_b.set_ylabel("Total Mn (mg L$^{-1}$; median & IQR; open $\\triangle$ = 0.45 µm)")
    ax_b.grid(True, which="major", axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_b.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#BBBBBB", borderpad=0.25, labelspacing=0.18)

    ax_b.text(
        0.98, 0.96,
        f"2-res. DO<1 (n={rt['n_reservoirs_2multianox_anox_lt1']}): {rt['n_reservoirs_2multianox_anox_mn_gt005_pct']:.1f}% > EPA "
        f"(eq.-wt {rt['equal_weight_2res_anox_mn_gt005_pct']:.1f}%)\n"
        f"Exploratory date-mean ρ (two-sided):\n"
        f"AR ({ar['n_waterbody_days']} d): {ar['day_spearman_DO_Mn_rho']:.2f}, P = {_fmt_p_tex(ar['day_spearman_DO_Mn_p'])} ({ar['anox_Mn_fold']:.1f}×)\n"
        f"MA ({ma2['n_waterbody_days']} d): {ma2['day_spearman_DO_Mn_rho']:.2f}, P = {_fmt_p_tex(ma2['day_spearman_DO_Mn_p'])} ({ma2['anox_Mn_fold']:.1f}×)",
        transform=ax_b.transAxes, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#666666", lw=0.7, alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel c: Total Fe vs DO (non-causal descriptive title)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.15, y=1.06)
    ax_c.set_title("Total Fe vs. DO across contrasting basins", loc="left", pad=8)

    ax_c.axvspan(-0.45, 0.45, color="#FDE8E4", alpha=0.80, zorder=0)
    ax_c.axvspan(0.45, 1.45, color="#FEF4E4", alpha=0.65, zorder=0)
    ax_c.axhline(0.30, color="#333333", lw=1.0, ls="--", zorder=2)
    ax_c.text(2.35, 0.35, "EPA Fe 0.30", ha="center", va="bottom", color="#222222",
              bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.80))

    for scope, label, col, mk, ls, dx, ms in series_cfg:
        sub = g_sum_ok[(g_sum_ok["scope"] == scope) & (g_sum_ok["chemical_phase"] == "Total_Unfiltered")].set_index("do_bin")
        xs, ys, ylo, yhi = [], [], [], []
        for xi, bk in zip(x_pos, bin_order):
            if bk not in sub.index or pd.isna(sub.loc[bk, "median_Fe_mgL"]):
                continue
            r = sub.loc[bk]
            med = float(r["median_Fe_mgL"])
            xs.append(xi + dx)
            ys.append(med)
            ylo.append(max(med - float(r["iqr_Fe_p25"]), 0.0))
            yhi.append(max(float(r["iqr_Fe_p75"]) - med, 0.0))
        mfc = "white" if ls == "--" else col
        ax_c.errorbar(
            xs, ys, yerr=[ylo, yhi], fmt=ls + mk, color=col, mfc=mfc, mec="#111111", mew=0.8,
            ms=ms, lw=2.0, capsize=3.5, elinewidth=1.2, zorder=5, label=label,
        )
    ax_c.scatter([2.96], [float(jp_tot["median_Fe_mgL"])], s=110, marker="*", color="#7E57C2", edgecolor="#111111", lw=0.6, zorder=6)
    ax_c.scatter([3.20], [float(jp_dis["median_Fe_mgL"])], s=65, marker="^", color="white", edgecolor="#7E57C2", lw=1.4, zorder=6)

    hc_map = g_hc.set_index("station_or_scope")
    fe_ind = g_js["sensitivities"]["fe_independent_pairing"]
    ax_c.set_yscale("log")
    ax_c.set_xlim(-0.48, 3.54)
    ax_c.set_ylim(0.0007, 19.0)
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(bin_lbls)
    ax_c.set_xlabel("Hypolimnetic dissolved oxygen (mg L$^{-1}$)")
    ax_c.set_ylabel("Total Fe (mg L$^{-1}$; median & IQR; open $\\triangle$ = 0.45 µm)")
    ax_c.grid(True, which="major", axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_c.text(
        0.98, 0.96,
        f"San Roque (AR, pH {hc_map.loc['ARG00008','pH_med']:.1f}, Alk {hc_map.loc['ARG00008','alk_CaCO3_med_mgL']:.0f}): "
        f"{ar['oxic_Fe_med']:.3f} → {ar['anox_Fe_med']:.3f} mg L$^{{-1}}$\n"
        f"  ({ar['anox_Fe_fold']:.1f}×; {ar['anox_Fe_gt030_pct']:.1f}% > 0.30; row MWU P = {_fmt_p_tex(ar['row_mwu_two_sided_Fe_p'])})\n"
        f"Sidi M.B.A. (MA, pH {hc_map.loc['MAR00002','pH_med']:.1f}, Alk {hc_map.loc['MAR00002','alk_CaCO3_med_mgL']:.0f}): "
        f"{ma2['oxic_Fe_med']:.3f} → {ma2['anox_Fe_med']:.3f} mg L$^{{-1}}$\n"
        f"  ({ma2['anox_Fe_gt030_pct']:.1f}% > 0.30; all Fe-DO n={fe_ind['MAR00002_n_anox']}: {fe_ind['MAR00002_anox_Fe_gt030_pct']:.1f}%)",
        transform=ax_c.transAxes, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#666666", lw=0.7, alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel d: Contextual all-year pH/alkalinity vs anoxic exceedance (n >= 3 only!)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.15, y=1.06)
    ax_d.set_title("Anoxic exceedance vs. all-year basin pH & alkalinity", loc="left", pad=8)

    order_ids = ["LTREB_FCR_BVR", "ARG00008", "MAR00002", "GFQA_v3_27stns"]
    short_lbl = {
        "LTREB_FCR_BVR": f"VA LTREB\n2 res., 0.45 µm\npH {hc_map.loc['LTREB_FCR_BVR','pH_med']:.2f}\n(anox n={int(hc_map.loc['LTREB_FCR_BVR','anox_n_mn'])})",
        "ARG00008": f"San Roque, AR\ntot. (anox n={int(hc_map.loc['ARG00008','anox_n_mn'])})\npH {hc_map.loc['ARG00008','pH_med']:.2f}\nAlk {hc_map.loc['ARG00008','alk_CaCO3_med_mgL']:.0f}",
        "MAR00002": f"Sidi M.B.A., MA\ntot. (anox n={int(hc_map.loc['MAR00002','anox_n_mn'])})\npH {hc_map.loc['MAR00002','pH_med']:.2f}\nAlk {hc_map.loc['MAR00002','alk_CaCO3_med_mgL']:.0f}",
        "GFQA_v3_27stns": f"EU GFQA\n27 bas., 0.45 µm\npH {hc_map.loc['GFQA_v3_27stns','pH_med']:.2f}\nAlk {hc_map.loc['GFQA_v3_27stns','alk_CaCO3_med_mgL']:.0f}",
    }
    xd = np.arange(len(order_ids))
    mn_ex = [float(hc_map.loc[k, "anox_mn_gt005_pct"]) for k in order_ids]
    fe_ex = [float(hc_map.loc[k, "anox_fe_gt030_pct"]) for k in order_ids]
    w = 0.35
    ax_d.bar(xd - w / 2, mn_ex, width=w, color="#0072B2", edgecolor="#111111", lw=0.7, label="Mn > 0.05 mg L$^{-1}$ (EPA)")
    ax_d.bar(xd + w / 2, fe_ex, width=w, color="#E69F00", edgecolor="#111111", lw=0.7, hatch="//", label="Fe > 0.30 mg L$^{-1}$ (EPA)")
    for xi, (mv, fv) in enumerate(zip(mn_ex, fe_ex)):
        ax_d.text(xi - w / 2, mv + 2.2, f"{int(np.floor(mv + 0.5))}%", ha="center", va="bottom", fontweight="bold", color="#004C77")
        ax_d.text(xi + w / 2, fv + 2.2, f"{int(np.floor(fv + 0.5))}%", ha="center", va="bottom", fontweight="bold", color="#7A5200")
    ax_d.axvline(1.5, color="#555555", lw=0.9, ls=":", alpha=0.8)
    ax_d.text(0.5, 113, "Soft / lower-alk.", ha="center", va="bottom", color="#8C3B00", fontweight="bold")
    ax_d.text(2.5, 113, "Alkaline / calcareous (mg CaCO$_3$ L$^{-1}$)", ha="center", va="bottom", color="#004C77", fontweight="bold")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([short_lbl[k] for k in order_ids])
    ax_d.set_ylim(0, 146)
    ax_d.set_ylabel("Anoxic (DO < 1 mg L$^{-1}$) exceedance (%)")
    ax_d.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2, frameon=True, facecolor="white", edgecolor="#BBBBBB", borderpad=0.25)

    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig10_NonEuroAmerican_GEMStat_Redox"), dpi=350, min_print_pt=5.8)


if __name__ == "__main__":
    main()
