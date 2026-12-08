#!/usr/bin/env python3
"""Extended Data Figure 2: Three-Engine Global Spatial Intercomparison & Inter-Model Difference Maps
(GeoGate-Oxy vs Simstrat+AED2 vs GLM v3.05 across all 261 Audited Basins — Woolway Reference Fig. 3 Style).
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, CMAP_ICE, CMAP_DIV_T, CMAP_DIV_O2,
    apply_nature_rc, panel_tag, style_robinson_ax, save_pub_fig,
)


def main():
    apply_nature_rc()
    coh = pd.read_csv(os.path.join(DATA_DIR, "ng90_cohort_280lakes_global.csv"))
    p3 = pd.read_csv(os.path.join(DATA_DIR, "ng90_phase3_3model_paired_deltas_280lakes.csv"))

    # Extract per-model WINT_WARM_4C (Fsed=-40 for GeoGate/Simstrat, NaN/any for GLM)
    def get_m(mname):
        sub = p3[(p3["model"] == mname) & (p3["scenario"] == "WINT_WARM_4C")]
        if mname != "GLM_v305":
            sub = sub[sub["fsed_mmol"] == -40]
        return sub.drop_duplicates("lake_id").set_index("lake_id")

    gg = get_m("GeoGate_Oxy")
    ss = get_m("Simstrat_AED2")
    gl = get_m("GLM_v305")

    fig = plt.figure(figsize=(12.6, 11.4))
    gs = gridspec.GridSpec(4, 3, height_ratios=[1.0, 1.0, 1.0, 0.96], wspace=0.14, hspace=0.34,
                           left=0.04, right=0.97, top=0.95, bottom=0.05)

    models_row = [("GeoGate-Oxy", gg), ("Simstrat+AED2", ss), ("GLM v3.05", gl)]
    norm_qh = TwoSlopeNorm(vmin=-12, vcenter=0.0, vmax=65)

    # Row 0 (a, b, c): Ice-off advance across all 3 engines
    sc0 = None
    for ci, (mlbl, dfm) in enumerate(models_row):
        ax = fig.add_subplot(gs[0, ci], projection=ccrs.Robinson())
        style_robinson_ax(ax, show_labels=True, label_size=5.0)
        panel_tag(ax, ["a", "b", "c"][ci], x=-0.04, y=1.05, fontsize=10.5)
        ax.set_title(f"{mlbl}: $\\Delta$Ice-off (+4 °C)", fontsize=7.5, fontweight="bold", loc="left", pad=4)
        no_i = dfm[dfm["d_iceoff_doy"].isna()]
        has_i = dfm[dfm["d_iceoff_doy"].notna()]
        ax.scatter(no_i["lon"], no_i["lat"], s=11, fc="#E2E2E2", ec="#888888", lw=0.3, alpha=0.6, transform=ccrs.PlateCarree(), zorder=3)
        sc0 = ax.scatter(has_i["lon"], has_i["lat"], s=18, c=has_i["d_iceoff_doy"].clip(-45, 0),
                         cmap=CMAP_ICE, vmin=-45, vmax=0, ec="#1A1A1A", lw=0.25, alpha=0.92, transform=ccrs.PlateCarree(), zorder=5)
        cb = fig.colorbar(sc0, ax=ax, orientation="horizontal", fraction=0.048, pad=0.10, aspect=26, extend="min")
        cb.set_label("$\\Delta$Ice-off (days)", fontsize=5.9)
        cb.set_ticks([-45, -30, -15, 0]); cb.ax.tick_params(labelsize=5.5)

    # Row 1 (d, e, f): Late-summer deep heat Delta Q_h across all 3 engines
    for ci, (mlbl, dfm) in enumerate(models_row):
        ax = fig.add_subplot(gs[1, ci], projection=ccrs.Robinson())
        style_robinson_ax(ax, show_labels=True, label_size=5.0)
        panel_tag(ax, ["d", "e", "f"][ci], x=-0.04, y=1.05, fontsize=10.5)
        ax.set_title(f"{mlbl}: $\\Delta Q_h$ (+4 °C)", fontsize=7.5, fontweight="bold", loc="left", pad=4)
        sc1 = ax.scatter(dfm["lon"], dfm["lat"], s=18, c=dfm["d_ls_qh_mjm2"].clip(-12, 65),
                         cmap=CMAP_DIV_T, norm=norm_qh, ec="#1A1A1A", lw=0.25, alpha=0.92, transform=ccrs.PlateCarree(), zorder=5)
        cb = fig.colorbar(sc1, ax=ax, orientation="horizontal", fraction=0.048, pad=0.10, aspect=26, extend="both")
        cb.set_label("$\\Delta Q_h$ (MJ m$^{-2}$)", fontsize=5.9)
        cb.set_ticks([-10, 0, 20, 40, 60]); cb.ax.tick_params(labelsize=5.5)

    # Row 2 (g, h, i): Global Inter-Model Difference Maps (EXACT Image 3g-i style!)
    common_gs = gg.index.intersection(ss.index)
    common_ggl = gg.index.intersection(gl.index)
    diff_specs = [
        ("g", "Diff: GeoGate − Simstrat ($\\Delta Q_h$)", common_gs,
         gg.loc[common_gs, "d_ls_qh_mjm2"] - ss.loc[common_gs, "d_ls_qh_mjm2"],
         TwoSlopeNorm(vmin=-45, vcenter=0, vmax=45), CMAP_DIV_T, "Diff $\\Delta Q_h$ (MJ m$^{-2}$)", [-40, -20, 0, 20, 40]),
        ("h", "Diff: GeoGate − GLM ($\\Delta Q_h$)", common_ggl,
         gg.loc[common_ggl, "d_ls_qh_mjm2"] - gl.loc[common_ggl, "d_ls_qh_mjm2"],
         TwoSlopeNorm(vmin=-45, vcenter=0, vmax=45), CMAP_DIV_T, "Diff $\\Delta Q_h$ (MJ m$^{-2}$)", [-40, -20, 0, 20, 40]),
        ("i", "Diff: GeoGate − Simstrat (Stage-1 $\\Delta$O$_{2,spr}$)", common_gs,
         gg.loc[common_gs, "d_spring_o2_inv_gm2"] - ss.loc[common_gs, "d_spring_o2_inv_gm2"],
         TwoSlopeNorm(vmin=-12, vcenter=0, vmax=12), CMAP_DIV_O2, "Diff $\\Delta$O$_{2,spring}$ (g m$^{-2}$)", [-12, -6, 0, 6, 12]),
    ]
    for ci, (lt, ttl, idx_c, dval, norm_c, cmap_c, clbl, ctks) in enumerate(diff_specs):
        ax = fig.add_subplot(gs[2, ci], projection=ccrs.Robinson())
        style_robinson_ax(ax, show_labels=True, label_size=5.0)
        panel_tag(ax, lt, x=-0.04, y=1.05, fontsize=10.5)
        ax.set_title(ttl, fontsize=7.4, fontweight="bold", loc="left", pad=4)
        df_c = gg.loc[idx_c]
        sc2 = ax.scatter(df_c["lon"], df_c["lat"], s=18, c=dval.clip(norm_c.vmin, norm_c.vmax),
                         cmap=cmap_c, norm=norm_c, ec="#1A1A1A", lw=0.25, alpha=0.92, transform=ccrs.PlateCarree(), zorder=5)
        cb = fig.colorbar(sc2, ax=ax, orientation="horizontal", fraction=0.048, pad=0.10, aspect=26, extend="both")
        cb.set_label(clbl, fontsize=5.9)
        cb.set_ticks(ctks); cb.ax.tick_params(labelsize=5.5)

    # Row 3 (j, k, l): Paired inter-model scatterplots colored by baseline ice duration (Image 3b,d,f style!)
    scat_specs = [
        ("j", common_gs, gg.loc[common_gs, "d_ls_qh_mjm2"], ss.loc[common_gs, "d_ls_qh_mjm2"],
         gg.loc[common_gs, "ctrl_ice_days"], "GeoGate $\\Delta Q_h$ (MJ m$^{-2}$)", "Simstrat $\\Delta Q_h$ (MJ m$^{-2}$)",
         (-15, 195), "GeoGate vs. Simstrat: $\\Delta Q_h$"),
        ("k", common_ggl, gg.loc[common_ggl, "d_ls_qh_mjm2"], gl.loc[common_ggl, "d_ls_qh_mjm2"],
         gg.loc[common_ggl, "ctrl_ice_days"], "GeoGate $\\Delta Q_h$ (MJ m$^{-2}$)", "GLM v3.05 $\\Delta Q_h$ (MJ m$^{-2}$)",
         (-15, 195), "GeoGate vs. GLM: $\\Delta Q_h$"),
        ("l", common_gs, gg.loc[common_gs, "d_spring_o2_inv_gm2"], ss.loc[common_gs, "d_spring_o2_inv_gm2"],
         gg.loc[common_gs, "ctrl_ice_days"], "GeoGate $\\Delta$O$_{2,spring}$ (g m$^{-2}$)", "Simstrat $\\Delta$O$_{2,spring}$ (g m$^{-2}$)",
         (-32, 24), "GeoGate vs. Simstrat: Stage-1 O$_2$"),
    ]
    for ci, (lt, idx_c, xv, yv, cv, xl, yl, lims, ttl) in enumerate(scat_specs):
        ax = fig.add_subplot(gs[3, ci])
        panel_tag(ax, lt, x=-0.16, y=1.06, fontsize=10.5)
        m_ok = np.isfinite(xv) & np.isfinite(yv)
        x_ok, y_ok, c_ok = xv[m_ok].to_numpy(), yv[m_ok].to_numpy(), cv[m_ok].to_numpy()
        rho, _ = spearmanr(x_ok, y_ok)
        agree = int(np.sum(np.sign(x_ok) == np.sign(y_ok)))
        ax.plot(lims, lims, color="#333333", lw=0.85, ls="--", zorder=1)
        ax.axhline(0, color="#CCCCCC", lw=0.5, zorder=0)
        ax.axvline(0, color="#CCCCCC", lw=0.5, zorder=0)
        sc = ax.scatter(np.clip(x_ok, lims[0], lims[1]), np.clip(y_ok, lims[0], lims[1]),
                        s=18, c=np.clip(c_ok, 0, 260), cmap="PuBuGn", vmin=0, vmax=260,
                        ec="#222222", lw=0.25, alpha=0.88, zorder=4)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel(xl, fontsize=6.9); ax.set_ylabel(yl, fontsize=6.9)
        ax.set_title(ttl, fontsize=7.4, fontweight="bold", loc="left", pad=4)
        ax.text(0.04, 0.94, f"Spearman $\\rho$ = {rho:.3f}\nSign agree: {agree}/{len(x_ok)} ({100*agree/len(x_ok):.1f}%)",
                transform=ax.transAxes, ha="left", va="top", fontsize=5.9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#888888", lw=0.4, alpha=0.92))
        if ci == 2:
            cb = fig.colorbar(sc, ax=ax, orientation="vertical", fraction=0.055, pad=0.03)
            cb.set_label("Baseline ice (d yr$^{-1}$)", fontsize=6.0)
            cb.ax.tick_params(labelsize=5.6)

    fig.suptitle("Extended Data Fig. 2 | Three-Engine Global Spatial Convergence & Inter-Model Differences (261 Basins, +4 °C Wint–Spr)",
                 fontsize=9.2, fontweight="bold", y=0.985)
    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig2_3Model_Global_Intercomparison"))


if __name__ == "__main__":
    main()
