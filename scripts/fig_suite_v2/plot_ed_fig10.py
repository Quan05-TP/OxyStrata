#!/usr/bin/env python3
"""Extended Data Figure 10 (6-panel, 3 x 2): Controlled-access UNEP GEMStat (2017)
non-Euro-American screening, separate unfiltered total-metal corroboration,
continuous 24-basin measured-pH/Ca redox control, Virginia LTREB same-bottle
dissolved-to-total phase bridge, and independent South American warm-monomictic
spring-to-summer DO carryover replication.

DISCLOSURE-SAFE CONTRACT:
  - Strictly reads ONLY aggregate tracked CSV/JSON files under `data/` with small-cell
    suppression (`n < 3` suppressed to NaN/null) for all GEMStat Limited outputs.
  - Zero raw observation-level GEMStat Limited rows, dates, or scatter points are plotted.
  - Strictly colorblind-safe Okabe-Ito / Paul Tol palette (zero red-green combinations).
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
from matplotlib.lines import Line2D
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
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def main() -> None:
    FIG_W = 13.4
    FIG_H = 14.5
    apply_nature_rc(fig_w=FIG_W)

    wb_open = pd.read_csv(os.path.join(DATA_DIR, "v6_multiregion_redox_waterbodies.csv"))
    hc_open = pd.read_csv(os.path.join(DATA_DIR, "v6_multiregion_redox_hydrochem.csv"))
    pb_va = pd.read_csv(os.path.join(DATA_DIR, "v6_redox_phase_bridge_va.csv"))
    with open(os.path.join(DATA_DIR, "v6_multiregion_redox_hydrochem_summary.json"), "r", encoding="utf-8") as f:
        hc_js = json.load(f)

    g_sum = pd.read_csv(os.path.join(DATA_DIR, "v6_gemstat_limited_non_euro_summary.csv"))
    g_hc = pd.read_csv(os.path.join(DATA_DIR, "v6_gemstat_limited_hydrochem_summary.csv"))
    g_co = pd.read_csv(os.path.join(DATA_DIR, "v6_gemstat_limited_carryover_summary.csv"))
    g_cb = pd.read_csv(os.path.join(DATA_DIR, "v6_gemstat_limited_carryover_basins.csv"))
    with open(os.path.join(DATA_DIR, "v6_gemstat_limited_non_euro_summary.json"), "r", encoding="utf-8") as f:
        g_js = json.load(f)

    g_sum_ok = g_sum[g_sum["suppressed_small_cell"] == False].copy()
    hc_map = g_hc.set_index("station_or_scope")

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    gs_outer = gridspec.GridSpec(
        3, 1, height_ratios=[1.08, 0.98, 1.00],
        hspace=0.44, left=0.075, right=0.98, top=0.955, bottom=0.055,
    )
    gs_r0 = gs_outer[0].subgridspec(1, 2, width_ratios=[1.03, 1.03], wspace=0.28)
    gs_r1 = gs_outer[1].subgridspec(1, 2, width_ratios=[1.03, 1.03], wspace=0.28)
    gs_r2 = gs_outer[2].subgridspec(1, 2, width_ratios=[0.96, 1.10], wspace=0.44)

    bin_order = ["DO < 1.0 (Anoxia)", "1.0 <= DO < 2.0", "2.0 <= DO < 4.0", "DO >= 4.0"]
    bin_lbls = ["< 1\n(Anoxia)", "1–2\n(Hypoxia)", "2–4", "≥ 4\n(Oxic)"]
    x_pos = np.arange(len(bin_order), dtype=float)

    # ------------------------------------------------------------------
    # Panel a: Global screening & non-Euro-American coverage map
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_r0[0, 0], projection=ccrs.Robinson())
    panel_tag(ax_a, "a", x=-0.04, y=1.06)
    ax_a.set_title("Global screening & non-Euro-American coverage", loc="left", pad=8)
    style_robinson_ax(ax_a, show_labels=False)

    sil = wb_open[wb_open["geology_guild"] == "Soft-Water Siliciclastic / Crystalline"]
    crb = wb_open[wb_open["geology_guild"] == "Carbonate / Alpine & Calcareous"]
    chl_b = g_cb[g_cb["role"] == "Primary_Chile_14lake_carryover"]

    ax_a.scatter(
        sil["lon"], sil["lat"], s=32, marker="o", color="#D55E00", edgecolor="#111111", lw=0.45,
        transform=ccrs.PlateCarree(), zorder=4, label=f"Open diss.: US soft/alluv. ({len(sil)})",
    )
    ax_a.scatter(
        crb["lon"], crb["lat"], s=30, marker="^", color="#0072B2", edgecolor="#111111", lw=0.40,
        transform=ccrs.PlateCarree(), zorder=4, label=f"Open diss.: carb./Alp./calc. ({len(crb)})",
    )
    ax_a.scatter(
        chl_b["lon"], chl_b["lat"], s=34, marker="p", color="#CC79A7", edgecolor="#111111", lw=0.45,
        transform=ccrs.PlateCarree(), zorder=6, label=f"GEMStat carryover: CL ({len(chl_b)})",
    )
    ax_a.scatter(
        [-64.44], [-31.37], s=88, marker="s", color="#E69F00", edgecolor="#111111", lw=0.85,
        transform=ccrs.PlateCarree(), zorder=7, label="GEMStat tot.: San Roque, AR (1)",
    )
    ax_a.scatter(
        [-6.75, -7.63], [33.93, 32.47], s=88, marker="D", color="#56B4E9", edgecolor="#111111", lw=0.85,
        transform=ccrs.PlateCarree(), zorder=7, label="GEMStat tot.: Morocco dams (2)",
    )
    ax_a.scatter(
        [144.53], [43.59], s=135, marker="*", color="#7E57C2", edgecolor="#111111", lw=0.6,
        transform=ccrs.PlateCarree(), zorder=7, label="GEMStat diss.+tot.: Mashu, JP",
    )
    rej_lon = [138.68, 107.38, -69.16, -72.52, -72.25, 35.81]
    rej_lat = [-35.12, -6.53, -18.24, -41.42, -41.13, 32.19]
    ax_a.scatter(
        rej_lon, rej_lat, s=42, marker="X", color="#555555", edgecolor="white", lw=0.35,
        transform=ccrs.PlateCarree(), zorder=5, label="Excluded Mn basins (6; 7 stns)",
    )

    lbl_kw = dict(transform=ccrs.PlateCarree(), fontweight="bold", color="#111111", zorder=8)
    ax_a.text(-52.5, -31.5, "AR", ha="left", va="center", **lbl_kw)
    ax_a.text(-80.0, -40.5, f"CL ({len(chl_b)})", ha="right", va="center", **lbl_kw)
    ax_a.text(-16.5, 29.0, "MA (2)", ha="right", va="top", **lbl_kw)
    ax_a.text(147.0, 35.5, "JP", ha="left", va="top", **lbl_kw)

    sc = g_js["archive_screening"]
    rt = g_js["retained_total_tier"]
    ax_a.text(
        0.50, 0.02,
        f"Screened: {sc['n_stations_total']} stns ({sc['n_countries']} countries) → 0 anoxic Mn-Dis\n"
        f"{rt['n_reservoirs_multi_anoxic']} multi-anox. res. (n={rt['n_reservoirs_2multianox_paired_qa_clean']}, "
        f"{rt['n_reservoirs_2multianox_anox_lt1']} anox.) + 1 ox./hyp. + {len(chl_b)} CL basins",
        transform=ax_a.transAxes, ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#666666", lw=0.7, alpha=0.95),
    )
    ax_a.legend(
        loc="upper center", bbox_to_anchor=(0.50, -0.02), ncol=2, frameon=True,
        facecolor="white", edgecolor="#BBBBBB", borderpad=0.24, labelspacing=0.18,
        columnspacing=0.75, handletextpad=0.35,
    )

    # ------------------------------------------------------------------
    # Panel b: Total Mn vs DO (separate unfiltered tier; △ = 0.45 µm ref)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_r0[0, 1])
    panel_tag(ax_b, "b", x=-0.15, y=1.06)
    ax_b.set_title("Total Mn vs. DO (separate unfiltered tier)", loc="left", pad=8)

    ax_b.axvspan(-0.45, 0.45, color="#FDE8E4", alpha=0.80, zorder=0)
    ax_b.axvspan(0.45, 1.45, color="#FEF4E4", alpha=0.65, zorder=0)
    ax_b.axhline(0.08, color="#CC79A7", lw=1.0, ls=":", zorder=2)
    ax_b.axhline(0.05, color="#444444", lw=0.95, ls="--", zorder=2)
    ax_b.text(3.48, 0.145, "WHO 0.08", ha="right", va="bottom", color="#882255",
              bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
    ax_b.text(-0.42, 0.043, "EPA Mn 0.05", ha="left", va="top", color="#333333",
              bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))

    ar = rt["ARG00008_San_Roque_Dam"]
    ma2 = rt["MAR00002_Sidi_Mohamed_Ben_Abdellah_Dam"]
    ma3 = rt["MAR00003_Al_Massira_Dam"]
    series_cfg = [
        ("ARG00008_San_Roque_Dam", f"San Roque, AR (n={ar['n_total']}; {ar['n_anox']} anox.)", "#D55E00", "s", "-", -0.14, 6.8),
        ("MAR00002_Sidi_Mohamed_Ben_Abdellah_Dam", f"Sidi M.B.A., MA (n={ma2['n_total']}; {ma2['n_anox']} anox.)", "#0072B2", "o", "-", 0.0, 6.8),
        ("MAR00003_Al_Massira_Dam", f"Al Massira, MA (n={ma3['n_total']}; n<3 supp.)", "#56B4E9", "D", "--", 0.14, 6.0),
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
            ylo.append(max(med - float(r["iqr_Mn_p25"]), 0.0) if pd.notna(r["iqr_Mn_p25"]) else 0.0)
            yhi.append(max(float(r["iqr_Mn_p75"]) - med, 0.0) if pd.notna(r["iqr_Mn_p75"]) else 0.0)
        mfc = "white" if ls == "--" else col
        ax_b.errorbar(
            xs, ys, yerr=[ylo, yhi], fmt=ls + mk, color=col, mfc=mfc, mec="#111111", mew=0.8,
            ms=ms, lw=2.0, capsize=3.2, elinewidth=1.15, zorder=5, label=label,
        )

    jp_tot = g_sum_ok[(g_sum_ok["scope"] == "JPN00016_Lake_Mashu") & (g_sum_ok["chemical_phase"] == "Total_Unfiltered")].iloc[0]
    jp_dis = g_sum_ok[(g_sum_ok["scope"] == "JPN00016_Lake_Mashu") & (g_sum_ok["chemical_phase"] == "Dissolved_0.45um")].iloc[0]
    ax_b.scatter([2.96], [float(jp_tot["median_Mn_mgL"])], s=105, marker="*", color="#7E57C2", edgecolor="#111111", lw=0.6,
                 zorder=6, label=f"Mashu, JP oxic tot. (n={int(jp_tot['n_samples'])})")
    ax_b.scatter([3.22], [float(jp_dis["median_Mn_mgL"])], s=60, marker="^", color="white", edgecolor="#7E57C2", lw=1.35,
                 zorder=6, label=f"Mashu, JP oxic 0.45 µm (n={int(jp_dis['n_samples'])})")

    ax_b.set_yscale("log")
    ax_b.set_xlim(-0.48, 3.54)
    ax_b.set_ylim(0.00012, 11.0)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(bin_lbls)
    ax_b.set_xlabel("Hypolimnetic dissolved oxygen (mg L$^{-1}$)")
    ax_b.set_ylabel("Total Mn (mg L$^{-1}$; median & IQR)")
    ax_b.grid(True, which="major", axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_b.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#BBBBBB", borderpad=0.22, labelspacing=0.16)
    ax_b.text(
        0.98, 0.96,
        f"2-res. DO<1 (n={rt['n_reservoirs_2multianox_anox_lt1']}): {rt['n_reservoirs_2multianox_anox_mn_gt005_pct']:.1f}% > EPA "
        f"(eq.-wt {rt['equal_weight_2res_anox_mn_gt005_pct']:.1f}%)\n"
        f"Date-mean ρ: AR ({ar['n_waterbody_days']} d) {ar['day_spearman_DO_Mn_rho']:.2f}, P = {_fmt_p_tex(ar['day_spearman_DO_Mn_p'])}\n"
        f"MA ({ma2['n_waterbody_days']} d) {ma2['day_spearman_DO_Mn_rho']:.2f}, P = {_fmt_p_tex(ma2['day_spearman_DO_Mn_p'])}",
        transform=ax_b.transAxes, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#666666", lw=0.7, alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel c: Total Fe vs DO across contrasting basins
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs_r1[0, 0])
    panel_tag(ax_c, "c", x=-0.15, y=1.06)
    ax_c.set_title("Total Fe vs. DO (separate unfiltered tier)", loc="left", pad=8)

    ax_c.axvspan(-0.45, 0.45, color="#FDE8E4", alpha=0.80, zorder=0)
    ax_c.axvspan(0.45, 1.45, color="#FEF4E4", alpha=0.65, zorder=0)
    ax_c.axhline(0.30, color="#333333", lw=1.0, ls="--", zorder=2)
    ax_c.text(2.00, 0.34, "EPA Fe 0.30", ha="center", va="bottom", color="#222222",
              bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))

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
            ylo.append(max(med - float(r["iqr_Fe_p25"]), 0.0) if pd.notna(r["iqr_Fe_p25"]) else 0.0)
            yhi.append(max(float(r["iqr_Fe_p75"]) - med, 0.0) if pd.notna(r["iqr_Fe_p75"]) else 0.0)
        mfc = "white" if ls == "--" else col
        ax_c.errorbar(
            xs, ys, yerr=[ylo, yhi], fmt=ls + mk, color=col, mfc=mfc, mec="#111111", mew=0.8,
            ms=ms, lw=2.0, capsize=3.2, elinewidth=1.15, zorder=5,
        )
    ax_c.scatter([2.96], [float(jp_tot["median_Fe_mgL"])], s=105, marker="*", color="#7E57C2", edgecolor="#111111", lw=0.6, zorder=6)
    ax_c.scatter([3.22], [float(jp_dis["median_Fe_mgL"])], s=60, marker="^", color="white", edgecolor="#7E57C2", lw=1.35, zorder=6)

    fe_ind = g_js["sensitivities"]["fe_independent_pairing"]
    ax_c.set_yscale("log")
    ax_c.set_xlim(-0.48, 3.54)
    ax_c.set_ylim(0.0007, 22.0)
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(bin_lbls)
    ax_c.set_xlabel("Hypolimnetic dissolved oxygen (mg L$^{-1}$)")
    ax_c.set_ylabel("Total Fe (mg L$^{-1}$; median & IQR)")
    ax_c.grid(True, which="major", axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_c.text(
        0.98, 0.96,
        f"AR (pH {hc_map.loc['ARG00008','pH_med']:.2f}, Ca {hc_map.loc['ARG00008','ca_med_mgL']:.1f}): "
        f"{ar['oxic_Fe_med']:.3f} → {ar['anox_Fe_med']:.3f} ({ar['anox_Fe_fold']:.1f}×; {ar['anox_Fe_gt030_pct']:.1f}% > 0.30)\n"
        f"MA (pH {hc_map.loc['MAR00002','pH_med']:.2f}, Ca {hc_map.loc['MAR00002','ca_med_mgL']:.1f}): "
        f"{ma2['oxic_Fe_med']:.3f} → {ma2['anox_Fe_med']:.3f} ({ma2['anox_Fe_gt030_pct']:.1f}% > 0.30;\n"
        f"  all Fe-DO n={fe_ind['MAR00002_n_anox']}: {fe_ind['MAR00002_anox_Fe_gt030_pct']:.1f}% > 0.30)",
        transform=ax_c.transAxes, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#666666", lw=0.7, alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel d: Continuous 24-basin measured pH vs anoxic Mn & Fe exceedance
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_r1[0, 1])
    panel_tag(ax_d, "d", x=-0.15, y=1.06)
    ax_d.set_title("Anoxic exceedance vs. measured basin pH (24 open + 2 tot.)", loc="left", pad=8)

    eq = hc_open[(hc_open["n_anox_lt1"] >= 3) & (hc_open["n_oxic_ge4"] >= 3)].copy()
    ax_d.axvline(7.0, color="#555555", lw=1.0, ls="--", zorder=1)
    ax_d.axvspan(5.55, 7.0, color="#FFF3E6", alpha=0.65, zorder=0)

    # Open-tier dissolved 24 basins
    ax_d.scatter(
        eq["pH_med"] - 0.025, eq["exceed_EPA_Mn005_anox_pct"],
        s=50, marker="o", color="#0072B2", edgecolor="#111111", lw=0.55, alpha=0.90, zorder=4,
    )
    ax_d.scatter(
        eq["pH_med"] + 0.025, eq["exceed_EPA_Fe030_anox_pct"],
        s=54, marker="^", color="#D55E00", edgecolor="#111111", lw=0.55, alpha=0.90, zorder=4,
    )

    # Overlay 2 controlled-access total-metal aggregate basin summaries (open markers!)
    ar_ph = float(hc_map.loc["ARG00008", "pH_med"])
    ma_ph = float(hc_map.loc["MAR00002", "pH_med"])
    ax_d.scatter([ar_ph - 0.025], [float(hc_map.loc["ARG00008", "anox_mn_gt005_pct"])],
                 s=115, marker="s", color="white", edgecolor="#0072B2", lw=2.0, zorder=7)
    ax_d.scatter([ar_ph + 0.025], [float(hc_map.loc["ARG00008", "anox_fe_gt030_pct"])],
                 s=115, marker="s", color="white", edgecolor="#D55E00", lw=2.0, zorder=7)
    ax_d.scatter([ma_ph - 0.025], [float(hc_map.loc["MAR00002", "anox_mn_gt005_pct"])],
                 s=115, marker="D", color="white", edgecolor="#0072B2", lw=2.0, zorder=7)
    ax_d.scatter([ma_ph + 0.025], [float(hc_map.loc["MAR00002", "anox_fe_gt030_pct"])],
                 s=115, marker="D", color="white", edgecolor="#D55E00", lw=2.0, zorder=7)

    # Highlight notable transition & out-of-sample basins (zero overlap with callout or dots)
    ax_d.annotate("AR (Ca 18.6)", xy=(ar_ph + 0.025, 62.5), xytext=(6.88, 66),
                  ha="right", va="center", color="#222222",
                  arrowprops=dict(arrowstyle="-", color="#666666", lw=0.7))
    ing = hc_js["open_hydrochem"]["notable_transition_basins"]["ingagna_it"]
    ax_d.annotate(f"Ingagna, IT\n(Ca {ing['Ca_med_mgL']:.1f})",
                  xy=(ing["pH_med"] + 0.025, ing["exceed_EPA_Fe030_anox_pct"]),
                  xytext=(8.35, 53), ha="right", va="center", color="#8C3B00",
                  arrowprops=dict(arrowstyle="-", color="#8C3B00", lw=0.7))
    ax_d.annotate("MA\n(Ca 48.1)", xy=(ma_ph + 0.025, 18.4), xytext=(8.35, 31),
                  ha="right", va="center", color="#222222",
                  arrowprops=dict(arrowstyle="-", color="#666666", lw=0.7))

    sp_js = hc_js["open_hydrochem"]["spearman_24eq"]
    ts_js = hc_js["open_hydrochem"]["threshold_splits_24eq"]
    ax_d.text(
        0.02, 0.035,
        f"24 open diss. basins:\n"
        f"Fe vs pH: ρ={sp_js['pH_med']['exceed_EPA_Fe030_anox_pct']['rho']:.3f} "
        f"(P={_fmt_p_tex(sp_js['pH_med']['exceed_EPA_Fe030_anox_pct']['p_two_sided'])})\n"
        f"Fe vs Ca (n=20): ρ={sp_js['Ca_med_mgL']['exceed_EPA_Fe030_anox_pct']['rho']:.3f}\n"
        f"  Ca<20: {ts_js['Ca_lt_20']['n_fe_med_gt030']}/{ts_js['Ca_lt_20']['n_basins']} vs ≥20: "
        f"{ts_js['Ca_ge_20']['n_fe_med_gt030']}/{ts_js['Ca_ge_20']['n_basins']}\n"
        f"Mn vs pH: ρ={sp_js['pH_med']['exceed_EPA_Mn005_anox_pct']['rho']:.2f} "
        f"(P={sp_js['pH_med']['exceed_EPA_Mn005_anox_pct']['p_two_sided']:.2f})",
        transform=ax_d.transAxes, ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#666666", lw=0.7, alpha=0.95),
    )

    leg_d = [
        Line2D([0], [0], marker="o", color="w", mfc="#0072B2", mec="#111111", ms=6.5, label="Open Mn > 0.05 (0.45 µm)"),
        Line2D([0], [0], marker="^", color="w", mfc="#D55E00", mec="#111111", ms=6.8, label="Open Fe > 0.30 (0.45 µm)"),
        Line2D([0], [0], marker="s", color="w", mfc="white", mec="#333333", mew=1.7, ms=6.8, label="AR tot. (unfilt.)"),
        Line2D([0], [0], marker="D", color="w", mfc="white", mec="#333333", mew=1.7, label="MA tot. (unfilt.)", ms=6.8),
    ]
    ax_d.legend(handles=leg_d, loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2,
                frameon=True, facecolor="white", edgecolor="#BBBBBB", borderpad=0.18, labelspacing=0.14, columnspacing=0.65)
    ax_d.text(6.94, 104, "med>0.30: 4/4", ha="right", va="bottom", color="#8C3B00")
    ax_d.text(7.06, 104, "med>0.30: 1/20", ha="left", va="bottom", color="#004C77")
    ax_d.set_xlim(5.60, 8.40)
    ax_d.set_ylim(-6, 146)
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Contextual all-year hypolimnetic median pH")
    ax_d.set_ylabel("Anoxic (DO < 1 mg L$^{-1}$) exceedance (%)")
    ax_d.grid(True, ls=":", color="#CCCCCC", alpha=0.8)

    # ------------------------------------------------------------------
    # Panel e: Same-bottle dissolved/total phase bridge (Virginia LTREB)
    # ------------------------------------------------------------------
    ax_e = fig.add_subplot(gs_r2[0, 0])
    panel_tag(ax_e, "e", x=-0.15, y=1.06)
    ax_e.set_title("Paired dissolved/total phase bridge (VA LTREB)", loc="left", pad=8)

    ax_e.axvspan(-0.45, 0.45, color="#FDE8E4", alpha=0.80, zorder=0)
    ax_e.axvspan(0.45, 1.45, color="#FEF4E4", alpha=0.65, zorder=0)
    ax_e.axhline(1.0, color="#444444", lw=0.95, ls="--", zorder=2)

    pba = pb_va[pb_va["scope"] == "ALL_VA_LTREB"].set_index("do_bin")
    mn_m = [float(pba.loc[b, "mn_ratio_med"]) for b in bin_order]
    mn_lo = [max(m - float(pba.loc[b, "mn_ratio_p25"]), 0.0) for m, b in zip(mn_m, bin_order)]
    mn_hi = [max(float(pba.loc[b, "mn_ratio_p75"]) - m, 0.0) for m, b in zip(mn_m, bin_order)]
    fe_m = [float(pba.loc[b, "fe_ratio_med"]) for b in bin_order]
    fe_lo = [max(m - float(pba.loc[b, "fe_ratio_p25"]), 0.0) for m, b in zip(fe_m, bin_order)]
    fe_hi = [max(float(pba.loc[b, "fe_ratio_p75"]) - m, 0.0) for m, b in zip(fe_m, bin_order)]
    ns_b = [int(pba.loc[b, "n_mn"]) for b in bin_order]

    ax_e.errorbar(x_pos - 0.10, mn_m, yerr=[mn_lo, mn_hi], fmt="-o", color="#0072B2", mfc="#0072B2",
                  mec="#111111", mew=0.8, ms=7.2, lw=2.1, capsize=3.5, elinewidth=1.2, zorder=5,
                  label="SMn/TMn (med. & IQR)")
    ax_e.errorbar(x_pos + 0.10, fe_m, yerr=[fe_lo, fe_hi], fmt="-s", color="#E69F00", mfc="#E69F00",
                  mec="#111111", mew=0.8, ms=6.8, lw=2.1, capsize=3.5, elinewidth=1.2, zorder=5,
                  label="SFe/TFe (med. & IQR)")

    pbs = hc_js["va_phase_bridge"]
    ax_e.scatter([0.22], [pbs["anox_bvr_fe_ratio_med"]], s=46, marker="^", color="white", edgecolor="#D55E00", lw=1.4, zorder=6)
    ax_e.scatter([0.22], [pbs["anox_fcr_fe_ratio_med"]], s=46, marker="v", color="white", edgecolor="#7E57C2", lw=1.4, zorder=6)
    ax_e.annotate(f"BVR {pbs['anox_bvr_fe_ratio_med']:.2f}", xy=(0.22, pbs["anox_bvr_fe_ratio_med"]),
                  xytext=(0.30, 0.85), ha="left", va="center", color="#8C3B00",
                  arrowprops=dict(arrowstyle="-", color="#8C3B00", lw=0.6))
    ax_e.text(0.29, pbs["anox_fcr_fe_ratio_med"] + 0.03, f"FCR\n{pbs['anox_fcr_fe_ratio_med']:.2f}",
              ha="left", va="center", color="#512DA8")

    for xi, mv, fv in zip(x_pos, mn_m, fe_m):
        ax_e.text(xi - 0.10, float(pba.loc[bin_order[int(xi)], "mn_ratio_p75"]) + 0.03, f"{mv:.2f}",
                  ha="center", va="bottom", color="#004C77", fontweight="bold")
        if xi >= 1:
            ax_e.text(xi + 0.10, float(pba.loc[bin_order[int(xi)], "fe_ratio_p75"]) + 0.03,
                      f"{int(fv * 100.0 + 0.5) / 100.0:.2f}",
                      ha="center", va="bottom", color="#7A5200", fontweight="bold")

    ax_e.text(
        0.50, 0.855,
        f"DO < 1 (n={pbs['anox_n_mn']}): SMn/TMn = {pbs['anox_mn_ratio_med']:.3f} "
        f"(IQR {pbs['anox_mn_ratio_iqr'][0]:.3f}–{pbs['anox_mn_ratio_iqr'][1]:.3f})\n"
        f"TMn>0.05: {pbs['anox_tmn_gt005_pct']:.1f}% vs SMn: {pbs['anox_smn_gt005_pct']:.1f}% | "
        f"DO ≥ 4 SFe/TFe = {pbs['oxic_fe_ratio_med']:.3f}",
        transform=ax_e.transAxes, ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#666666", lw=0.7, alpha=0.95),
    )
    ax_e.set_xlim(-0.48, 3.48)
    ax_e.set_ylim(-0.04, 1.56)
    ax_e.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_e.set_xticks(x_pos)
    ax_e.set_xticklabels([f"{bl}\n(n={n})" for bl, n in zip(bin_lbls, ns_b)])
    ax_e.set_xlabel("Hypolimnetic dissolved oxygen (mg L$^{-1}$)")
    ax_e.set_ylabel("Dissolved / total ratio (0.45 µm / unfilt.)")
    ax_e.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_e.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, frameon=True,
                facecolor="white", edgecolor="#BBBBBB", borderpad=0.18, columnspacing=0.8)

    # ------------------------------------------------------------------
    # Panel f: Independent South American carryover replication (aggregate forest plot)
    # ------------------------------------------------------------------
    ax_f = fig.add_subplot(gs_r2[0, 1])
    panel_tag(ax_f, "f", x=-0.30, y=1.06)
    ax_f.set_title("South American spring→summer carryover", loc="left", pad=8)

    co_map = g_co.set_index("spec_key")
    plot_specs = [
        ("OPEN_WARM_MONOMICTIC", "Open Warm-mono. (29)", "#D55E00", "D", 7.0, True),
        ("OPEN_TEMP_BOREAL", "Open Temp.–bor. (146)", "#666666", "o", 6.2, False),
        ("CHL_F5_JFM_1CAN_LAKE", "CL 14: 1-canon, ≤5 pp", "#0072B2", "s", 7.2, True),
        ("CHL_F5_JFM_1CAN_TILE", "CL 14: 1°×1° tile", "#0072B2", "o", 6.2, True),
        ("CHL_F5_JFM_PUREDEEP_LAKE", "CL 14: deepest ≥3 yr", "#0072B2", "v", 6.2, False),
        ("CHL_F10_JFM_1CAN_LAKE", "CL 14: ≤10 pp JFM", "#56B4E9", "o", 6.2, True),
        ("CHL_F5_DJF_1CAN_LAKE", "CL 14: ≤5 pp DJF", "#56B4E9", "o", 6.2, True),
        ("CHL_F5_JFM_1CAN_TCTRL", r"CL 14: 1-canon | T", "#7E57C2", "s", 6.2, False),
        ("CHL_F5_JFM_1CAN_SAT", "CL 14: O$_2$ sat.% (≤5 pp)", "#7E57C2", "^", 6.5, True),
        ("CHL_F5_JFM_ALLSZ_TCTRL", r"CL 14: all fixed | T", "#7E57C2", "s", 6.2, True),
        ("SAAF_17_ALLSZ_LAKE", "CL 14 fix+AR/MA 3*", "#CC79A7", "D", 6.2, True),
    ]
    open_wm_b = float(co_map.loc["OPEN_WARM_MONOMICTIC", "beta"])
    ax_f.axvline(0.0, color="#444444", lw=0.95, ls=":", zorder=1)
    ax_f.axvline(open_wm_b, color="#D55E00", lw=1.05, ls="--", alpha=0.80, zorder=1)
    lolo_lo, lolo_hi = g_js["carryover_replication"]["primary_lolo_beta_range"]
    ax_f.axvspan(lolo_lo, lolo_hi, color="#E3F2FD", alpha=0.60, zorder=0, label=f"LOLO [{lolo_lo:.2f}, {lolo_hi:.2f}]")

    ys = np.arange(len(plot_specs))[::-1]
    for yi, (sk, lbl, col, mk, ms, filled) in zip(ys, plot_specs):
        r = co_map.loc[sk]
        b = float(r["beta"])
        lo = max(b - float(r["ci95_lo"]), 0.0)
        hi = max(float(r["ci95_hi"]) - b, 0.0)
        mfc = col if filled else "white"
        ax_f.errorbar(b, yi, xerr=[[lo], [hi]], fmt=mk, color=col, mfc=mfc, mec="#111111", mew=0.8,
                      ms=ms, lw=1.8, capsize=3.0, elinewidth=1.4, zorder=5)
        pw = float(r["p_wcb"])
        pw_s = f"{pw:.4f}" if pw < 0.001 else f"{pw:.3f}"
        ax_f.text(0.73, yi, f"{b:+.2f} ({pw_s})", ha="left", va="center", color="#222222")

    ax_f.axhline(len(plot_specs) - 2.5, color="#AAAAAA", lw=0.75, ls="-", alpha=0.8)
    ax_f.set_yticks(ys)
    ax_f.set_yticklabels([p[1] for p in plot_specs])
    ax_f.set_xlim(-0.10, 1.12)
    ax_f.set_xticks([0.0, 0.2, 0.4, 0.6, 0.7])
    ax_f.set_ylim(-1.65, len(plot_specs) + 0.05)
    ax_f.set_xlabel("Within-basin FE carryover slope β (±95% CR1 CI)")
    ax_f.grid(axis="x", ls=":", color="#CCCCCC", alpha=0.8)
    ax_f.text(0.73, len(plot_specs) - 0.30, r"β (P$_{\rm WCB}$)", ha="left", va="center", fontweight="bold", color="#222222")
    ax_f.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), frameon=True, facecolor="white", edgecolor="#BBBBBB", borderpad=0.16)

    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig10_NonEuroAmerican_GEMStat_Redox"), dpi=350, min_print_pt=5.8)


if __name__ == "__main__":
    main()
