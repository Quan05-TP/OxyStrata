#!/usr/bin/env python3
"""v6 Nature Water Extended Data Figure 6: GeoGate-eta Exact 1,014-Entity 5-Fold CV Provenance,
Landsat-8/9 C2-L2 30 m Optical Retrieval OOF Validation, and Optical (kd_p10/p90) & Bathymetry (1.8x/2.8x) Uncertainty!

Colorblind-safe Okabe-Ito palette + guaranteed >= 5.8 pt embedded print typography!
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, REGIME_ORDER, REGIME_TINY, REGIME_COLORS,
    apply_nature_rc, panel_tag, save_pub_fig
)

def main():
    FIG_W = 13.0
    apply_nature_rc(fig_w=FIG_W)

    prov5 = json.loads(open(os.path.join(DATA_DIR, "v6_geogate_eta_5fold_provenance.json"), encoding="utf-8").read())
    opt_oof = pd.read_csv(os.path.join(DATA_DIR, "v6_landsat89_optical_oof_validation.csv"))
    opt_sum = json.loads(open(os.path.join(DATA_DIR, "v6_landsat89_optical_validation_summary.json"), encoding="utf-8").read())
    unc = pd.read_csv(os.path.join(DATA_DIR, "v6_uncertainty_optics_and_bathy_400basins.csv"))
    coh = pd.read_csv(os.path.join(DATA_DIR, "v6_cohort_final_weather.csv"))

    fig = plt.figure(figsize=(FIG_W, 9.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.30, left=0.07, right=0.98, top=0.93, bottom=0.08)

    # Panel a: GeoGate-eta 5-fold CV provenance (paired Constant eta0 vs Selected GeoGate-eta across Folds 0-4)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.14, y=1.06)
    ax_a.set_title("GeoGate-η 5-fold CV skeleton selection (1,014 exact entities)", loc="left", pad=8)

    from scipy.stats import spearmanr
    cv_s = {item["rank"]: item for item in prov5["cv_summary"]}
    f_eta0 = cv_s[0]["fold_scores"]
    f_geo = cv_s[4]["fold_scores"]
    fb_folds = set(cv_s[4].get("fallback_folds", []))
    x_f = np.arange(5); w_f = 0.34
    ax_a.bar(x_f - w_f / 2, f_eta0, width=w_f, color="#B0BEC5", edgecolor="#111111", lw=0.7, label=f"Constant $\\eta_0$ (mean {cv_s[0]['score']:.2f})")
    ax_a.bar(x_f + w_f / 2, f_geo, width=w_f, color="#0072B2", edgecolor="#111111", lw=0.7, label=f"Frozen GeoGate-$\\eta$ (mean {cv_s[4]['score']:.2f})")
    for xi in range(5):
        tag = " (fb)" if f"fold{xi}" in fb_folds else ""
        ax_a.text(xi + w_f / 2, f_geo[xi] + 0.6, f"{f_geo[xi]:.1f}{tag}", ha="center", va="bottom", fontweight="bold", color="#004477")
    ax_a.set_xticks(x_f); ax_a.set_xticklabels([f"Fold {i}" for i in range(5)])
    ax_a.set_ylim(0, 64)
    ax_a.set_ylabel("5-fold outer CV objective loss (lower = better)")
    ax_a.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_a.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#BBBBBB", ncol=2, columnspacing=0.8)
    ax_a.text(0.50, 0.80, "Exact N=1,014 manifest | 4/5 folds (fold4=fb) | 0/397 & 0/15 overlap",
              transform=ax_a.transAxes, ha="center", va="top",
              bbox=dict(boxstyle="round,pad=0.25", fc="#F4F8FC", ec="#0072B2", lw=0.8))

    # Panel b: Landsat-8/9 C2-L2 30 m Optical Transfer OOF Validation (colored by optical water type!)
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.14, y=1.06)
    oof_s = opt_sum["oof_validation"]
    ax_b.set_title(f"Landsat-8/9 30 m $k_d$ 5-fold OOF validation (N = {len(opt_oof)})", loc="left", pad=8)

    obs_k = opt_oof["kd_true"].to_numpy(float)
    prd_k = opt_oof["kd_oof_pred"].to_numpy(float)
    rho_opt = float(spearmanr(obs_k, prd_k).statistic)
    wt_colors = {
        "Algal_Eutrophic": ("#0072B2", "Algal / eutrophic"),
        "Moderate_Mixed": ("#56B4E9", "Moderate / mixed"),
        "CDOM_Humic_Dark": ("#E69F00", "CDOM / humic"),
        "Mineral_Turbid": ("#D55E00", "Mineral turbid"),
    }
    for wt, (wcol, wlbl) in wt_colors.items():
        m = (opt_oof["water_type"] == wt).to_numpy()
        if m.any():
            ax_b.scatter(obs_k[m], prd_k[m], s=30, c=wcol, alpha=0.82, edgecolors="#1A1A1A", linewidths=0.4, zorder=4, label=f"{wlbl} ({m.sum()})")
    m_oth = ~opt_oof["water_type"].isin(wt_colors.keys()).to_numpy()
    if m_oth.any():
        ax_b.scatter(obs_k[m_oth], prd_k[m_oth], s=28, c="#7E57C2", alpha=0.82, edgecolors="#1A1A1A", linewidths=0.4, zorder=4, label=f"Clear / other ({m_oth.sum()})")
    ax_b.plot([0.08, 6.0], [0.08, 6.0], color="#111111", lw=1.2, ls="--")
    ax_b.plot([0.08, 6.0], [0.08 * 1.5, 6.0 * 1.5], color="#888888", lw=0.8, ls=":")
    ax_b.plot([0.08, 6.0], [0.08 / 1.5, 6.0 / 1.5], color="#888888", lw=0.8, ls=":")
    ax_b.set_xscale("log"); ax_b.set_yscale("log")
    ax_b.set_xlim(0.08, 6.0); ax_b.set_ylim(0.08, 6.0)
    ax_b.set_xlabel("In-situ measured $k_d$ (m$^{-1}$)")
    ax_b.set_ylabel("5-fold OOF Landsat-8/9 predicted $k_d$ (m$^{-1}$)")
    r2_p = oof_s.get("r2_pred_log", oof_s.get("r2_log"))
    cov_p = oof_s.get("asym_80pi_oof_coverage_pct", 80.0)
    ax_b.text(0.04, 0.96, f"Pred. $R^2$ (log) = {r2_p:.3f}\nRMSE (log) = {oof_s['rmse_log']:.3f}\nSpearman r = {rho_opt:.3f}\nOOF cal. cov.: {cov_p:.1f}%",
              transform=ax_b.transAxes, ha="left", va="top", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#0072B2", lw=0.8))
    ax_b.grid(ls=":", color="#CCCCCC", alpha=0.7)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    # Panel c: Optical Prediction-Interval Uncertainty Propagation (kd_p10 vs kd_p90)
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.14, y=1.06)
    ax_c.set_title("Optical retrieval uncertainty ($k_{d,p10}$ clear vs. $k_{d,p90}$ turbid)", loc="left", pad=8)

    x_r = np.arange(len(REGIME_ORDER)); w = 0.34
    p10 = [float(unc[(unc["uncertainty_member"] == "kd_p10_clear") & (unc["regime"] == r)]["d_anox_fs40"].median()) for r in REGIME_ORDER]
    p90 = [float(unc[(unc["uncertainty_member"] == "kd_p90_turbid") & (unc["regime"] == r)]["d_anox_fs40"].median()) for r in REGIME_ORDER]
    ax_c.bar(x_r - w / 2, p10, width=w, color="#56B4E9", edgecolor="#111111", lw=0.7, label="Clear bound ($k_{d,p10}$)")
    ax_c.bar(x_r + w / 2, p90, width=w, color="#D55E00", edgecolor="#111111", lw=0.7, label="Turbid bound ($k_{d,p90}$)")
    ax_c.axhline(0, color="#333333", lw=0.9)
    ax_c.set_xticks(x_r); ax_c.set_xticklabels([REGIME_TINY[r] for r in REGIME_ORDER])
    ax_c.set_ylabel("Median ΔAnoxia ($F_{sed}=-40$, d yr$^{-1}$)")
    ax_c.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    # Panel d: Estimated-Bathymetry Sensitivity (Hmax = 1.8x vs. 2.8x Hbar)
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.14, y=1.06)
    ax_d.set_title("HydroLAKES bathymetry sensitivity ($H_{max}=1.8\\bar{H}$ vs. $2.8\\bar{H}$)", loc="left", pad=8)

    b18 = [float(unc[(unc["uncertainty_member"] == "bathy_Hratio_1p8") & (unc["regime"] == r)]["d_anox_fs40"].median()) for r in REGIME_ORDER]
    b28 = [float(unc[(unc["uncertainty_member"] == "bathy_Hratio_2p8") & (unc["regime"] == r)]["d_anox_fs40"].median()) for r in REGIME_ORDER]
    ax_d.bar(x_r - w / 2, b18, width=w, color="#E69F00", edgecolor="#111111", lw=0.7, label="Flatter basin ($H_{max}=1.8\\bar{H}$)")
    ax_d.bar(x_r + w / 2, b28, width=w, color="#7E57C2", edgecolor="#111111", lw=0.7, label="Steeper basin ($H_{max}=2.8\\bar{H}$)")
    ax_d.axhline(0, color="#333333", lw=0.9)
    ax_d.set_xticks(x_r); ax_d.set_xticklabels([REGIME_TINY[r] for r in REGIME_ORDER])
    ax_d.set_ylabel("Median ΔAnoxia ($F_{sed}=-40$, d yr$^{-1}$)")
    ax_d.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig6_Phase2B_ThermalIce_CV_Twin3D"), dpi=350, min_print_pt=5.8)

if __name__ == "__main__":
    main()
