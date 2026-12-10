#!/usr/bin/env python3
"""v6 Nature Water Main Figure 5: Global 397-Basin Multi-Engine Thermal-Ice & Coupled Oxygen Allocation
(3 Independent Thermal-Ice Engines: GeoGate, Simstrat v3.05, GLM v3.05 +
 2 Independent Coupled Physical-Oxygen Engines: GeoGate-Oxy, Simstrat v3.05 + AED2).

Panels:
  a: Global ΔIce duration (d yr-1, +4 C winter-spring warming) across 397 traceable-optics basins (300 lakes + 97 reservoirs)
  b: Global ΔLate-summer minimum hypolimnetic O2 inventory (g m-2, Fsed=-15) — clear bipolar sign contrast!
  c: Global ΔAnnual hypoxia/anoxia exposure (DO < 1 mg L-1 days yr-1, Fsed=-40) + drinking-water reservoir hotspots
  d: Inter-engine coupled O2 convergence (GeoGate-Oxy vs. Simstrat+AED2 across all 397 basins, Spearman r & sign agreement)
  e: 3-Engine thermal-ice convergence (GeoGate vs. Simstrat vs. GLM ΔIce duration across 4 regimes)
  f: Regime-resolved water-security risk shifts (ΔHypoxia DO<2, ΔAnoxia DO<1, & ΔHODE stock g O2 m-2)

Colorblind-safe Okabe-Ito palette + guaranteed >= 5.8 pt embedded print typography!
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_MAIN, REGIME_ORDER, REGIME_TINY, REGIME_COLORS, MODEL_COLORS,
    CMAP_DIV_O2, CMAP_DIV_T, apply_nature_rc, panel_tag, style_robinson_ax, save_pub_fig
)

def lake_delta(df, scen_w, scen_c="CTRL", fs=-15.0, col="ls_o2_inv_min", has_fs=True):
    sc = df[(df["scenario"] == scen_c) & (df["fsed_mmol"] == fs)] if has_fs else df[df["scenario"] == scen_c]
    sw = df[(df["scenario"] == scen_w) & (df["fsed_mmol"] == fs)] if has_fs else df[df["scenario"] == scen_w]
    mc = sc.groupby("lake_id")[col].mean()
    mw = sw.groupby("lake_id")[col].mean()
    idx = mc.index.intersection(mw.index)
    return (mw.loc[idx] - mc.loc[idx]).rename("delta").reset_index()

def main():
    FIG_W = 13.4
    apply_nature_rc(fig_w=FIG_W)

    coh = pd.read_csv(os.path.join(DATA_DIR, "v6_cohort_final_weather.csv"))
    gg = pd.read_csv(os.path.join(DATA_DIR, "v6_geogate_400basins_annual.csv"))
    ss = pd.read_csv(os.path.join(DATA_DIR, "v6_simstrat_aed2_400basins_annual.csv"))
    glm = pd.read_csv(os.path.join(DATA_DIR, "v6_glm_thermal_ice_400basins_annual.csv"))

    d_ice_gg = lake_delta(gg, "WINT_WARM_4C", "CTRL", -15.0, "ice_days", True).merge(coh, on="lake_id")
    d_o2_gg15 = lake_delta(gg, "WINT_WARM_4C", "CTRL", -15.0, "ls_o2_inv_min", True).merge(coh, on="lake_id")
    d_an_gg40 = lake_delta(gg, "WINT_WARM_4C", "CTRL", -40.0, "anox1_days", True).merge(coh, on="lake_id")
    d_hy_gg40 = lake_delta(gg, "WINT_WARM_4C", "CTRL", -40.0, "hypox2_days", True).merge(coh, on="lake_id")
    d_ho_gg40 = lake_delta(gg, "WINT_WARM_4C", "CTRL", -40.0, "hode_stock_gm2", True).merge(coh, on="lake_id")

    d_o2_ss15 = lake_delta(ss, "WINT_WARM_4C", "CTRL", -15.0, "ls_o2_inv_min", True)
    d_ice_ss = lake_delta(ss, "WINT_WARM_4C", "CTRL", -15.0, "ice_days", True).merge(coh[["lake_id", "regime"]], on="lake_id")
    d_ice_glm = lake_delta(glm, "WINT_WARM_4C", "CTRL", -15.0, "ice_days", False).merge(coh[["lake_id", "regime"]], on="lake_id")

    fig = plt.figure(figsize=(FIG_W, 10.6))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.12, 1.0], hspace=0.38, wspace=0.28,
                           left=0.04, right=0.98, top=0.94, bottom=0.07)

    # Helper to plot lakes (circles) and GRanD reservoirs (triangles) on Robinson projection
    def scatter_map(ax, df_m, cmap, norm, title, cb_label, tag):
        style_robinson_ax(ax, show_labels=False)
        panel_tag(ax, tag, x=-0.10, y=1.08)
        ax.set_title(title, loc="left", pad=8)
        nat = df_m[df_m["is_reservoir"] == 0]
        res = df_m[df_m["is_reservoir"] == 1]
        sc = ax.scatter(nat["lon"], nat["lat"], c=nat["delta"], cmap=cmap, norm=norm, s=24, marker="o",
                        edgecolors="#222222", linewidths=0.35, alpha=0.90, transform=ccrs.PlateCarree(), zorder=4)
        ax.scatter(res["lon"], res["lat"], c=res["delta"], cmap=cmap, norm=norm, s=38, marker="^",
                   edgecolors="#111111", linewidths=0.60, alpha=0.96, transform=ccrs.PlateCarree(), zorder=6)
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", pad=0.05, fraction=0.055, aspect=26, extend="both")
        cb.set_label(cb_label)

    # Panel a: ΔIce duration
    scatter_map(
        fig.add_subplot(gs[0, 0], projection=ccrs.Robinson()),
        d_ice_gg, CMAP_DIV_T.reversed(), TwoSlopeNorm(vmin=-90, vcenter=0, vmax=15),
        f"ΔIce duration (+4 °C; N = {len(d_ice_gg)})", "ΔIce duration (d yr$^{-1}$)", "a"
    )

    # Panel b: ΔHypolimnetic O2 inventory (Fsed=-15)
    scatter_map(
        fig.add_subplot(gs[0, 1], projection=ccrs.Robinson()),
        d_o2_gg15, CMAP_DIV_O2, TwoSlopeNorm(vmin=-12, vcenter=0, vmax=12),
        "ΔLate-summer O$_2$ ($F_{sed}=-15$)", "ΔHypolimnetic O$_2$ (g m$^{-2}$)", "b"
    )

    # Panel c: ΔAnnual anoxia days (DO < 1 mg/L, Fsed=-40)
    scatter_map(
        fig.add_subplot(gs[0, 2], projection=ccrs.Robinson()),
        d_an_gg40, CMAP_DIV_T, TwoSlopeNorm(vmin=-45, vcenter=0, vmax=45),
        "ΔAnoxia days (DO<1; $F_{sed}=-40$)", "ΔAnoxia duration (d yr$^{-1}$)", "c"
    )

    # ------------------------------------------------------------------
    # Panel d: Inter-Engine Coupled O2 Convergence (GeoGate-Oxy vs. Simstrat+AED2)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])
    panel_tag(ax_d, "d", x=-0.16, y=1.06)
    ax_d.set_title("2-engine O$_2$ convergence\n(GeoGate vs. Simstrat+AED2)", loc="left", pad=8)

    m_gs = d_o2_gg15[["lake_id", "regime", "is_reservoir", "delta"]].merge(d_o2_ss15, on="lake_id", suffixes=("_gg", "_ss"))
    r_sp, _ = stats.spearmanr(m_gs["delta_gg"], m_gs["delta_ss"])
    nonneg = (m_gs["delta_gg"].abs() >= 0.1) & (m_gs["delta_ss"].abs() >= 0.1)
    sgn_ag = 100.0 * float(np.mean(np.sign(m_gs.loc[nonneg, "delta_gg"]) == np.sign(m_gs.loc[nonneg, "delta_ss"]))) if nonneg.any() else np.nan
    for reg in REGIME_ORDER:
        sub = m_gs[m_gs["regime"] == reg]
        ax_d.scatter(sub["delta_gg"], sub["delta_ss"], s=24, c=REGIME_COLORS[reg], alpha=0.80,
                     edgecolors="#222222", linewidths=0.35, label=REGIME_TINY[reg], zorder=4)
    lim = 18.0
    ax_d.axhline(0, color="#666666", lw=0.8, ls=":"); ax_d.axvline(0, color="#666666", lw=0.8, ls=":")
    ax_d.plot([-lim, lim], [-lim, lim], color="#333333", lw=1.0, ls="--", zorder=2)
    ax_d.set_xlim(-lim, lim); ax_d.set_ylim(-lim, lim)
    ax_d.set_xlabel("GeoGate-Oxy ΔO$_2$ min (g m$^{-2}$)")
    ax_d.set_ylabel("Simstrat+AED2 ΔO$_2$ min (g m$^{-2}$)")
    ax_d.text(0.03, 0.96, f"N = {len(m_gs)} basins\nSpearman r = {r_sp:.3f}\nSign agree (|Δ|≥0.1): {sgn_ag:.1f}%",
              transform=ax_d.transAxes, ha="left", va="top", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#0072B2", lw=0.9))
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#BBBBBB", ncol=2, columnspacing=0.6, handletextpad=0.3)

    # ------------------------------------------------------------------
    # Panel e: 3-Engine Thermal-Ice Convergence (GeoGate vs. Simstrat vs. GLM v3.05)
    # ------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    panel_tag(ax_e, "e", x=-0.16, y=1.06)
    ax_e.set_title("3-engine thermal–ice convergence\n(GeoGate, Simstrat & GLM v3.05)", loc="left", pad=8)

    x_r = np.arange(len(REGIME_ORDER))
    x_lbl2 = ["Boreal–\nArctic", "Alpine", "Temp–\nBoreal", "Warm–\nMono"]
    w = 0.25
    for ei, (df_e, nm, col) in enumerate([
        (d_ice_gg, "GeoGate-Oxy", MODEL_COLORS["GeoGate-Oxy"]),
        (d_ice_ss, "Simstrat v3.05", MODEL_COLORS["Simstrat+AED2"]),
        (d_ice_glm, "GLM v3.05 (thermal-ice)", MODEL_COLORS["GLM v3.05"]),
    ]):
        meds = [float(df_e.loc[df_e["regime"] == r, "delta"].median()) for r in REGIME_ORDER]
        q25 = [float(df_e.loc[df_e["regime"] == r, "delta"].quantile(0.25)) for r in REGIME_ORDER]
        q75 = [float(df_e.loc[df_e["regime"] == r, "delta"].quantile(0.75)) for r in REGIME_ORDER]
        yerr = [np.abs(np.array(meds) - np.array(q25)), np.abs(np.array(q75) - np.array(meds))]
        ax_e.bar(x_r + (ei - 1) * w, meds, width=w, color=col, edgecolor="#111111", lw=0.6, label=nm, zorder=3)
        ax_e.errorbar(x_r + (ei - 1) * w, meds, yerr=yerr, fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5, zorder=4)
    ax_e.axhline(0, color="#333333", lw=0.9)
    ax_e.set_xticks(x_r)
    ax_e.set_xticklabels(x_lbl2)
    ax_e.set_ylabel("Median ΔIce duration (d yr$^{-1}$, ±IQR)")
    ax_e.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_e.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    # ------------------------------------------------------------------
    # Panel f: Regime-Resolved Water-Security Risk Shifts (DO<2, DO<1, HODE @ Fsed=-40)
    # ------------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    panel_tag(ax_f, "f", x=-0.16, y=1.06)
    ax_f.set_title("Water-security risk shifts\n($F_{sed}=-40$; GeoGate-Oxy)", loc="left", pad=8)

    w2 = 0.34
    an_med = [float(d_an_gg40.loc[d_an_gg40["regime"] == r, "delta"].median()) for r in REGIME_ORDER]
    hy_med = [float(d_hy_gg40.loc[d_hy_gg40["regime"] == r, "delta"].median()) for r in REGIME_ORDER]
    ho_med = [float(d_ho_gg40.loc[d_ho_gg40["regime"] == r, "delta"].median()) for r in REGIME_ORDER]
    ax_f.bar(x_r - w2 / 2, hy_med, width=w2, color="#E69F00", edgecolor="#111111", lw=0.6, label="ΔHypoxia days (DO < 2 mg L$^{-1}$)")
    ax_f.bar(x_r + w2 / 2, an_med, width=w2, color="#D55E00", edgecolor="#111111", lw=0.6, label="ΔAnoxia days (DO < 1 mg L$^{-1}$)")
    for xi, (hm, am, hom) in enumerate(zip(hy_med, an_med, ho_med)):
        top_y = max(hm, am, 0) + 1.0 if max(hm, am) >= 0 else min(hm, am) - 1.0
        va_t = "bottom" if max(hm, am) >= 0 else "top"
        ax_f.text(xi, top_y, f"ΔHODE\n{hom:+.2f}", ha="center", va=va_t, fontweight="bold", color="#004477")
    ax_f.axhline(0, color="#333333", lw=0.9)
    ax_f.set_xticks(x_r)
    ax_f.set_xticklabels(x_lbl2)
    ax_f.set_ylabel("Median ΔDuration (d yr$^{-1}$)")
    ax_f.set_ylim(-15.5, 43.0)
    ax_f.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_f.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB", title="Labels: ΔHODE stock (g m$^{-2}$)")

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig5_Global_Thermal_Allocation"), dpi=350, min_print_pt=5.8)

if __name__ == "__main__":
    main()
