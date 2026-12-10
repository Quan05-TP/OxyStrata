#!/usr/bin/env python3
"""v6 Nature Water Extended Data Figure 7: Module B — Matched-Mean Seasonal Kd(t) vs. Constant Annual Kd
vs. 6-Month Phase-Flipped Control Ablation (270 Basins with Observed Multi-Season Landsat-8/9 Phenology +
Simstrat Absorption.dat Independent Second-Engine Cross-Check).

Colorblind-safe Okabe-Ito palette + guaranteed >= 5.8 pt embedded print typography!
"""
from __future__ import annotations
import os, sys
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

    seas = pd.read_csv(os.path.join(DATA_DIR, "v6_seasonal_kdt_ablation_400basins.csv"))
    ss = pd.read_csv(os.path.join(DATA_DIR, "v6_simstrat_aed2_400basins_annual.csv"))
    s_obs = seas[(seas["has_obs_seasonality"] == 1) & (seas["fsed_mmol"] == -40.0)].copy()
    piv = s_obs.pivot_table(index=["lake_id", "regime", "is_reservoir", "kd_summer_to_spring_ratio"],
                            columns="optical_mode", values=["d_anox", "d_o2_min", "ctrl_anox"]).reset_index()

    fig = plt.figure(figsize=(FIG_W, 9.6))
    gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.30, left=0.07, right=0.98, top=0.93, bottom=0.08)

    # Panel a: Observed Landsat-8/9 Summer-to-Spring Kd Ratio Distribution Across Regimes (N=270)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.14, y=1.06)
    ax_a.set_title(f"Observed Landsat-8/9 seasonal optics ($k_{{d,sum}}/k_{{d,spr}}$; n = {len(piv)})", loc="left", pad=8)

    x_r = np.arange(len(REGIME_ORDER))
    data_r = [piv.loc[piv["regime"] == r, "kd_summer_to_spring_ratio"].dropna().to_numpy(float) for r in REGIME_ORDER]
    bp = ax_a.boxplot(data_r, positions=x_r, widths=0.50, patch_artist=True, showfliers=False,
                      medianprops=dict(color="#111111", lw=2.0), whiskerprops=dict(lw=1.2), capprops=dict(lw=1.2))
    for patch, reg in zip(bp["boxes"], REGIME_ORDER):
        patch.set_facecolor(REGIME_COLORS[reg]); patch.set_alpha(0.75); patch.set_edgecolor("#111111")
    ax_a.axhline(1.0, color="#444444", lw=1.0, ls="--", label="No seasonality (1.0)")
    ax_a.set_xticks(x_r); ax_a.set_xticklabels([f"{REGIME_TINY[r]}\n(n={len(d)})" for r, d in zip(REGIME_ORDER, data_r)])
    ax_a.set_ylabel("Summer / spring $k_d$ ratio (matched annual mean)")
    ax_a.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)

    # Panel b: Distribution of ΔAnoxia Shift (Seasonal Kd(t) − Const Kd vs. Phase-Flipped − Const Kd)
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.14, y=1.06)
    ax_b.set_title("Basin-level ΔAnoxia shift: Seasonal vs. phase-flipped ($F_{sed}=-40$)", loc="left", pad=8)

    w = 0.34
    d_seas_list = [(piv.loc[piv["regime"] == r, ("d_anox", "matched_mean_seasonal_kdt")] - piv.loc[piv["regime"] == r, ("d_anox", "const_annual_kd")]).dropna().to_numpy(float) for r in REGIME_ORDER]
    d_flip_list = [(piv.loc[piv["regime"] == r, ("d_anox", "phase_flipped_kdt")] - piv.loc[piv["regime"] == r, ("d_anox", "const_annual_kd")]).dropna().to_numpy(float) for r in REGIME_ORDER]
    bp_s = ax_b.boxplot(d_seas_list, positions=x_r - w/2, widths=w*0.82, whis=(10, 90), patch_artist=True, showfliers=False,
                        medianprops=dict(color="#111111", lw=1.8), whiskerprops=dict(lw=1.1, color="#0072B2"), capprops=dict(lw=1.1, color="#0072B2"))
    bp_f = ax_b.boxplot(d_flip_list, positions=x_r + w/2, widths=w*0.82, whis=(10, 90), patch_artist=True, showfliers=False,
                        medianprops=dict(color="#111111", lw=1.8), whiskerprops=dict(lw=1.1, color="#E69F00"), capprops=dict(lw=1.1, color="#E69F00"))
    for p in bp_s["boxes"]:
        p.set_facecolor("#0072B2"); p.set_alpha(0.75); p.set_edgecolor("#111111")
    for p in bp_f["boxes"]:
        p.set_facecolor("#E69F00"); p.set_alpha(0.75); p.set_edgecolor("#111111")
    # Invisible legend handles
    ax_b.bar([-10], [0], color="#0072B2", edgecolor="#111111", alpha=0.75, label="Matched-mean seasonal $k_d(t)$ − Const")
    ax_b.bar([-10], [0], color="#E69F00", edgecolor="#111111", alpha=0.75, label="6-mo phase-flipped $k_d(t)$ − Const")
    ax_b.axhline(0, color="#333333", lw=0.9, ls="--")
    ax_b.set_xlim(-0.55, len(REGIME_ORDER) - 0.45)
    ax_b.set_ylim(-6.5, 9.5)
    ax_b.set_xticks(x_r); ax_b.set_xticklabels([REGIME_TINY[r] for r in REGIME_ORDER])
    ax_b.set_ylabel("Shift in ΔAnoxia (d yr$^{-1}$; box IQR, whis 10–90%)")
    ax_b.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    # Panel c: Scatter of ΔO2 under Constant Kd vs. Matched-Mean Seasonal Kd(t) (Sign Preservation!)
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.14, y=1.06)
    ax_c.set_title("Global sign preservation: Constant $k_d$ vs. Seasonal $k_d(t)$", loc="left", pad=8)

    xc = piv[("d_o2_min", "const_annual_kd")].to_numpy(float)
    ys = piv[("d_o2_min", "matched_mean_seasonal_kdt")].to_numpy(float)
    sgn_p = 100.0 * float(np.mean(np.sign(xc) == np.sign(ys)))
    for reg in REGIME_ORDER:
        m = (piv["regime"] == reg).to_numpy()
        ax_c.scatter(xc[m], ys[m], s=26, c=REGIME_COLORS[reg], alpha=0.80, edgecolors="#1A1A1A", lw=0.35, label=REGIME_TINY[reg])
    lim = max(12.0, float(np.nanpercentile(np.abs(np.concatenate([xc, ys])), 98)) * 1.15)
    ax_c.plot([-lim, lim], [-lim, lim], color="#222222", lw=1.1, ls="--")
    ax_c.axhline(0, color="#666666", lw=0.7, ls=":"); ax_c.axvline(0, color="#666666", lw=0.7, ls=":")
    ax_c.set_xlim(-lim, lim); ax_c.set_ylim(-lim, lim)
    ax_c.set_xlabel("Constant annual $k_d$: ΔO$_2$ min (g m$^{-2}$)")
    ax_c.set_ylabel("Matched-mean seasonal $k_d(t)$: ΔO$_2$ min (g m$^{-2}$)")
    ax_c.text(0.04, 0.95, f"N = {len(piv)} seasonal basins\nSign preservation = {sgn_p:.1f}%\n(Matched mean \u2192 pure timing test)",
              transform=ax_c.transAxes, ha="left", va="top", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#0072B2", lw=0.9))
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#BBBBBB", ncol=2, columnspacing=0.6)

    # Panel d: Independent Second-Engine Cross-Check (Simstrat v3.05 native Absorption.dat!)
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.14, y=1.06)
    ax_d.set_title("Independent Simstrat+AED2 Absorption.dat seasonal $k_d(t)$ test", loc="left", pad=8)

    sc_c = ss[(ss["scenario"] == "CTRL") & (ss["fsed_mmol"] == -40.0)].groupby(["lake_id", "regime"])["ls_o2_inv_min"].mean()
    sc_w = ss[(ss["scenario"] == "WINT_WARM_4C") & (ss["fsed_mmol"] == -40.0)].groupby(["lake_id", "regime"])["ls_o2_inv_min"].mean()
    ss_c = ss[(ss["scenario"] == "CTRL_SEAS_KDT") & (ss["fsed_mmol"] == -40.0)].groupby(["lake_id", "regime"])["ls_o2_inv_min"].mean()
    ss_w = ss[(ss["scenario"] == "WINT_WARM_4C_SEAS_KDT") & (ss["fsed_mmol"] == -40.0)].groupby(["lake_id", "regime"])["ls_o2_inv_min"].mean()
    idx_s = sc_c.index.intersection(sc_w.index).intersection(ss_c.index).intersection(ss_w.index)
    if len(idx_s):
        dx = (sc_w.loc[idx_s] - sc_c.loc[idx_s]).to_numpy(float)
        dy = (ss_w.loc[idx_s] - ss_c.loc[idx_s]).to_numpy(float)
        regs = [k[1] for k in idx_s]
        for reg in REGIME_ORDER:
            m = np.array([r == reg for r in regs])
            if m.any():
                ax_d.scatter(dx[m], dy[m], s=32, c=REGIME_COLORS[reg], alpha=0.85, edgecolors="#1A1A1A", lw=0.4, label=REGIME_TINY[reg])
        lim2 = max(10.0, float(np.nanpercentile(np.abs(np.concatenate([dx, dy])), 98)) * 1.15)
        ax_d.plot([-lim2, lim2], [-lim2, lim2], color="#222222", lw=1.1, ls="--")
        ax_d.axhline(0, color="#666666", lw=0.7, ls=":"); ax_d.axvline(0, color="#666666", lw=0.7, ls=":")
        ax_d.set_xlim(-lim2, lim2); ax_d.set_ylim(-lim2, lim2)
        sp_ss = 100.0 * float(np.mean(np.sign(dx) == np.sign(dy)))
        ax_d.text(0.04, 0.95, f"Simstrat native Absorption.dat\nN = {len(idx_s)} stratified basins\nSign preservation = {sp_ss:.1f}%",
                  transform=ax_d.transAxes, ha="left", va="top", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#56B4E9", lw=0.9))
        ax_d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#BBBBBB", ncol=2, columnspacing=0.6)
    ax_d.set_xlabel("Simstrat constant $k_d$: ΔO$_2$ min (g m$^{-2}$)")
    ax_d.set_ylabel("Simstrat seasonal $k_d(t)$: ΔO$_2$ min (g m$^{-2}$)")

    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig7_Repaired_Probe_139Lakes_Audit"), dpi=350, min_print_pt=5.8)

if __name__ == "__main__":
    main()
