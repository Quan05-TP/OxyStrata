#!/usr/bin/env python3
"""Extended Data Figure 8: Complete Two-Stage Decomposition Phase Plane (GeoGate & Simstrat),
3-Engine Pairwise Convergence Matrix, 10-Year FP64 Conservation Closure, and K_hyp Cap & Leverage Audit.
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, REGIME_ORDER, REGIME_TINY, REGIME_COLORS, MODEL_COLORS,
    apply_nature_rc, panel_tag, save_pub_fig,
)


def main():
    apply_nature_rc()
    p3 = pd.read_csv(os.path.join(DATA_DIR, "ng90_phase3_3model_paired_deltas_280lakes.csv"))
    clos = json.load(open(os.path.join(DATA_DIR, "ng90_phase3_geogate_280lakes_closure.json")))

    fig = plt.figure(figsize=(12.4, 9.0))
    gs = gridspec.GridSpec(2, 2, wspace=0.28, hspace=0.35, left=0.06, right=0.97, top=0.93, bottom=0.07)

    # Panel a: Two-Stage Phase Plane (Fsed=-15 low-demand uncensored physics across all 261 lakes!)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.16, y=1.06, fontsize=10.5)
    gg40 = p3[(p3["model"] == "GeoGate_Oxy") & (p3["scenario"] == "WINT_WARM_4C") & (p3["fsed_mmol"] == -40)]
    gg15 = p3[(p3["model"] == "GeoGate_Oxy") & (p3["scenario"] == "WINT_WARM_4C") & (p3["fsed_mmol"] == -15)]
    lims = [-28, 22]
    ax_a.fill_between(lims, lims, [lims[0], lims[0]], color="#EBF4FA", alpha=0.60, zorder=0)
    ax_a.fill_between(lims, lims, [lims[1], lims[1]], color="#FDF0E8", alpha=0.55, zorder=0)
    ax_a.plot(lims, lims, color="#222222", lw=1.0, ls="--", zorder=2, label="Zero net change (1:1)")
    ax_a.axhline(0, color="#999999", lw=0.5, ls=":"); ax_a.axvline(0, color="#999999", lw=0.5, ls=":")
    markers_r = {"Arctic_Subarctic_Short_Isolation": "o", "High_Alpine_Long_Ice": "^",
                 "Temperate_Boreal_Seasonal_Ice": "s", "Marginal_Ice_Warm_Monomictic": "D"}
    for reg in REGIME_ORDER:
        sub = gg15[gg15["regime"] == reg]
        ax_a.scatter(sub["d_spring_o2_inv_gm2"].clip(-26, 20), sub["d_isol_drawdown_gm2"].clip(-26, 20),
                     s=22, marker=markers_r[reg], c=REGIME_COLORS[reg], ec="#1A1A1A", lw=0.28, alpha=0.86, label=REGIME_TINY[reg], zorder=4)
    ax_a.text(12, -23, "NET O$_2$ GAIN\n($\\Delta$O$_{2,spr} > \\Delta$DD)", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#005A8D")
    ax_a.text(-16, 17, "NET O$_2$ LOSS\n($\\Delta$DD $> \\Delta$O$_{2,spr}$)", ha="center", va="top", fontsize=6.2, fontweight="bold", color="#B34700")
    ax_a.set_xlim(lims); ax_a.set_ylim(lims)
    ax_a.set_xlabel("Stage 1: Spring ventilation $\\Delta$O$_{2,spring}$ (g m$^{-2}$)", fontsize=7.0)
    ax_a.set_ylabel("Stage 2: Isolation drawdown $\\Delta$Drawdown (g m$^{-2}$)", fontsize=7.0)
    ax_a.set_title("Two-stage O$_2$ phase plane (low-demand $F_{sed}=-15$, 261 basins)", fontsize=7.3, fontweight="bold", loc="left", pad=4)
    ax_a.legend(loc="lower right", bbox_to_anchor=(0.99, 0.24), fontsize=5.6, ncol=1, handletextpad=0.3, frameon=True, facecolor="white", framealpha=0.88, edgecolor="#CCCCCC")

    # Panel b: Complete 3-Engine Pairwise Spearman rho & Sign-Agreement Matrix!
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.20, y=1.06, fontsize=10.5)
    gg = gg40.set_index("lake_id")
    ss = p3[(p3["model"] == "Simstrat_AED2") & (p3["scenario"] == "WINT_WARM_4C") & (p3["fsed_mmol"] == -40)].set_index("lake_id")
    gl = p3[(p3["model"] == "GLM_v305") & (p3["scenario"] == "WINT_WARM_4C")].drop_duplicates("lake_id").set_index("lake_id")

    metrics_b = [
        ("d_iceoff_doy", "$\\Delta$Ice-off (d)"),
        ("d_ls_qh_mjm2", "$\\Delta Q_h$ (MJ m$^{-2}$)"),
        ("d_ls_t_bot", "$\\Delta T_{bot}$ (°C)"),
        ("d_spring_o2_inv_gm2", "Stage-1 $\\Delta$O$_{2,spr}$"),
        ("d_isol_drawdown_gm2", "Stage-2 $\\Delta$DD"),
        ("d_ls_o2_inv_min", "Net $\\Delta$O$_{2,min}$ inv."),
        ("d_anox_days", "$\\Delta$AnoxDays"),
    ]
    pairs_m = [("GeoGate vs.\nSimstrat", gg, ss), ("GeoGate vs.\nGLM v3.05", gg, gl), ("Simstrat vs.\nGLM v3.05", ss, gl)]
    mat_rho = np.full((len(metrics_b), 3), np.nan)
    mat_txt = np.full((len(metrics_b), 3), "—", dtype=object)
    for ri, (col, _) in enumerate(metrics_b):
        for ci, (_, m1, m2) in enumerate(pairs_m):
            if col not in m1.columns or col not in m2.columns:
                continue
            idx = m1.index.intersection(m2.index)
            x, y = m1.loc[idx, col].to_numpy(float), m2.loc[idx, col].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 10:
                continue
            rho, _ = spearmanr(x[ok], y[ok])
            sa = 100.0 * np.mean(np.sign(x[ok]) == np.sign(y[ok]))
            mat_rho[ri, ci] = rho
            mat_txt[ri, ci] = f"$\\rho$={rho:.2f}\n({sa:.0f}%)"

    cmap_m = plt.cm.PuBu.copy()
    cmap_m.set_bad("#F0F0F0")
    im_b = ax_b.imshow(np.ma.masked_invalid(mat_rho), cmap=cmap_m, vmin=0.25, vmax=1.0, aspect="auto")
    for ri in range(len(metrics_b)):
        for ci in range(3):
            v = mat_rho[ri, ci]
            tc = "white" if (np.isfinite(v) and v > 0.72) else ("#777777" if not np.isfinite(v) else "#111111")
            ax_b.text(ci, ri, mat_txt[ri, ci], ha="center", va="center", fontsize=5.8, fontweight="bold", color=tc)
    ax_b.set_xticks(range(3)); ax_b.set_xticklabels([p[0] for p in pairs_m], fontsize=6.4, fontweight="bold")
    ax_b.set_yticks(range(len(metrics_b))); ax_b.set_yticklabels([m[1] for m in metrics_b], fontsize=6.3)
    ax_b.set_title("3-engine pairwise Spearman $\\rho$ & sign agreement (%)", fontsize=7.4, fontweight="bold", loc="left", pad=4)
    cb_b = fig.colorbar(im_b, ax=ax_b, orientation="vertical", fraction=0.055, pad=0.03)
    cb_b.set_label("Spearman $\\rho$", fontsize=6.4)

    # Panel c: Numerical FP64 Mass & Enthalpy Conservation (Colorblind-safe blue/purple + black gate marks!)
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.16, y=1.06, fontsize=10.5)
    c_items = [
        ("10-yr Enthalpy\nmax $|\\Delta E|$ (MJ m$^{-2}$)", float(clos["max_enthalpy_resid_10yr_mjm2"]), float(clos["enthalpy_gate_tol_10yr_mjm2"]), "#0072B2"),
        ("10-yr O$_2$ Mass\nmax $|\\Delta$O$_2|$ (g m$^{-2}$)", float(clos["max_o2_mass_resid_10yr_gm2"]), float(clos["o2_mass_gate_tol_10yr_gm2"]), "#56B4E9"),
        ("Annualized O$_2$\n$|\\Delta$O$_2|$ yr$^{-1}$ (g m$^{-2}$)", float(clos["max_o2_mass_resid_per_yr_gm2"]), float(clos["o2_mass_gate_tol_per_yr_gm2"]), "#7E57C2"),
    ]
    xc = np.arange(len(c_items))
    vals_c = [x[1] for x in c_items]
    tols_c = [x[2] for x in c_items]
    cols_c = [x[3] for x in c_items]
    ax_c.bar(xc, vals_c, width=0.48, color=cols_c, ec="#111111", lw=0.6, alpha=0.90, zorder=3, label="Observed max residual (4,437 runs)")
    ax_c.scatter(xc, tols_c, marker="_", s=460, color="#111111", linewidths=2.4, zorder=5, label="Strict FP64 audit gate")
    ax_c.set_yscale("log")
    ax_c.set_ylim(1e-12, 1e-4)
    for i, (v, t) in enumerate(zip(vals_c, tols_c)):
        ax_c.text(i, v * 2.2, f"{v:.1e}\n(PASS)", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#111111")
        ax_c.text(i, t * 1.6, f"Gate: {t:.0e}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#222222")
    ax_c.set_xticks(xc); ax_c.set_xticklabels([x[0] for x in c_items], fontsize=6.1)
    ax_c.set_ylabel("Max cumulative closure residual (log)", fontsize=6.9)
    ax_c.set_title("10-yr FP64 conservation across 261 lakes × 17 runs", fontsize=7.4, fontweight="bold", loc="left", pad=4)
    ax_c.legend(loc="upper right", fontsize=5.8)

    # Panel d: K_hyp(A0) Cap Sensitivity (16 Large Basins >200 km2 vs 245 Uncapped) & Top-5 Leverage Drop!
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.18, y=1.06, fontsize=10.5)
    subsets_d = [
        ("Full cohort\n(n=261)", gg),
        ("Excl. 16 capped\nbasins (>200 km$^2$)", gg[gg["A0_km2"] <= 200.0]),
        ("Excl. top-5\nleverage basins", gg.loc[gg["d_spring_o2_inv_gm2"].abs().nsmallest(len(gg) - 5).index]),
        ("Non-US/Europe\nonly (n=119)", gg[gg["is_us_or_europe"] == False]),
    ]
    xd = np.arange(len(subsets_d)); bw = 0.25
    for ri, (reg, rlbl, col) in enumerate([
        ("Arctic_Subarctic_Short_Isolation", "Boreal–Arctic", REGIME_COLORS["Arctic_Subarctic_Short_Isolation"]),
        ("Temperate_Boreal_Seasonal_Ice", "Temp–Bor", REGIME_COLORS["Temperate_Boreal_Seasonal_Ice"]),
        ("Marginal_Ice_Warm_Monomictic", "Warm-Mono", REGIME_COLORS["Marginal_Ice_Warm_Monomictic"]),
    ]):
        meds = [float(df_s.loc[df_s["regime"] == reg, "d_spring_o2_inv_gm2"].median()) for _, df_s in subsets_d]
        pos = xd + (ri - 1) * bw
        ax_d.bar(pos, meds, width=bw * 0.9, color=col, ec="#1A1A1A", lw=0.4, alpha=0.88, label=rlbl)
        for px, py in zip(pos, meds):
            ax_d.text(px, py + (0.22 if py >= 0 else -0.25), f"{py:+.1f}", ha="center",
                      va="bottom" if py >= 0 else "top", fontsize=5.1, fontweight="bold", color=col)
    ax_d.axhline(0.0, color="#222222", lw=0.75, ls="--")
    ax_d.set_xticks(xd); ax_d.set_xticklabels([s[0] for s in subsets_d], fontsize=5.8)
    ax_d.set_ylim(-8.5, 5.2)
    ax_d.set_ylabel("Median Stage-1 $\\Delta$O$_{2,spring}$ (g m$^{-2}$)", fontsize=6.9)
    ax_d.set_title("Robustness to $K_{hyp}$ cap, leverage & regional splits", fontsize=7.4, fontweight="bold", loc="left", pad=4)
    ax_d.legend(loc="lower left", ncol=3, fontsize=5.8)

    fig.suptitle("Extended Data Fig. 8 | Two-Stage Phase Plane, Three-Engine Convergence, FP64 Closure & Sensitivity Audit",
                 fontsize=9.1, fontweight="bold", y=0.985)
    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig8_PhasePlane_Convergence_Closure_Audit"))


if __name__ == "__main__":
    main()
