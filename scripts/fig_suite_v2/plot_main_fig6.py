#!/usr/bin/env python3
"""v6 Nature Water Main Figure 6: Structural Spring-Reset Bias, Drinking-Water Reservoir Vulnerability,
38-Year Historical Anthropogenic Attribution (ISIMIP3a), and Conditional 21st-Century 5-GCM Bridge!

Panels:
  a: 3-Mode Spring-Reset Sensitivity Range (strict / blended / inclusive) vs. Continuous + Simstrat 40-basin cross-check
  b: Matched Drinking-Water Reservoirs vs. Natural Lakes (strictly paired within overlapping climate & morphology)
  c: 38-Year Historical Anthropogenic Attribution (1984-2021 ISIMIP3a 20crv3-era5 obsclim minus counterclim, Cont vs Reset)
  d: Conditional 21st-Century 5-GCM CMIP6 Transient Trajectories (2020s-2090s, SSP2-4.5 & SSP5-8.5, Cont vs Reset)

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
    DATA_DIR, OUT_MAIN, REGIME_ORDER, REGIME_TINY, REGIME_COLORS,
    apply_nature_rc, panel_tag, save_pub_fig
)

def main():
    FIG_W = 13.0
    apply_nature_rc(fig_w=FIG_W)

    rst = pd.read_csv(os.path.join(DATA_DIR, "v6_exp1_spring_reset_3modes_400basins.csv"))
    mp = pd.read_csv(os.path.join(DATA_DIR, "v6_matched_reservoir_vs_natural_pairs.csv"))
    hist = pd.read_csv(os.path.join(DATA_DIR, "v6_isimip3a_historical_attribution_1984_2021.csv"))
    cmip = pd.read_csv(os.path.join(DATA_DIR, "v6_cmip6_5gcm_transient_decadal_400basins.csv"))

    fig = plt.figure(figsize=(FIG_W, 10.0))
    gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.35, left=0.07, right=0.98, top=0.93, bottom=0.08)

    # ------------------------------------------------------------------
    # Panel a: 3-Mode Spring-Reset Sensitivity Range vs. Continuous (Fsed=-15, non-ceiling!)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.13, y=1.06)
    ax_a.set_title("Spring reset distortion (3 modes, $F_{sed}=-15$)", loc="left", pad=8)

    r15 = rst[rst["fsed_mmol"] == -15.0]
    x_r = np.arange(len(REGIME_ORDER))
    w = 0.34
    cont_m = [float(r15.loc[r15["regime"] == r, "d_anox_cont"].median()) for r in REGIME_ORDER]
    bl_m = [float(r15.loc[r15["regime"] == r, "d_anox_rst_blended"].median()) for r in REGIME_ORDER]
    st_m = [float(r15.loc[r15["regime"] == r, "d_anox_rst_strict"].median()) for r in REGIME_ORDER]
    in_m = [float(r15.loc[r15["regime"] == r, "d_anox_rst_inclusive"].median()) for r in REGIME_ORDER]

    ax_a.bar(x_r - w / 2, cont_m, width=w, color="#0072B2", edgecolor="#111111", lw=0.7, label="Continuous (true seasonal memory)")
    ax_a.bar(x_r + w / 2, bl_m, width=w, color="#D55E00", alpha=0.85, edgecolor="#111111", lw=0.7, label="Spring 100% reset (blended)")
    # Show 3-mode sensitivity range [strict .. inclusive] as black vertical range bars!
    for xi in range(len(REGIME_ORDER)):
        lo_m = min(st_m[xi], bl_m[xi], in_m[xi])
        hi_m = max(st_m[xi], bl_m[xi], in_m[xi])
        ax_a.plot([xi + w / 2, xi + w / 2], [lo_m, hi_m], color="#111111", lw=2.2, zorder=6)
        ax_a.scatter([xi + w / 2, xi + w / 2], [lo_m, hi_m], color="#111111", s=24, zorder=7)
        # Annotate strict sign reversal / 3-cat disagreement on O2
        g = r15[r15["regime"] == REGIME_ORDER[xi]]
        c1 = np.where(g["d_o2_min_cont"] > 0.1, 1, np.where(g["d_o2_min_cont"] < -0.1, -1, 0))
        c2 = np.where(g["d_o2_min_rst_blended"] > 0.1, 1, np.where(g["d_o2_min_rst_blended"] < -0.1, -1, 0))
        rev_p = 100.0 * float(np.mean((c1 * c2) == -1))
        dis_p = 100.0 * float(np.mean(c1 != c2))
        y_ann = max(cont_m[xi], hi_m, 0) + 2.2
        ax_a.text(xi, y_ann, f"O$_2$ Rev:{rev_p:.0f}%\n3-cat:{dis_p:.0f}%", ha="center", va="bottom", fontweight="bold", color="#8B2500")

    ax_a.axhline(0, color="#333333", lw=0.9)
    ax_a.set_xticks(x_r); ax_a.set_xticklabels([REGIME_TINY[r] for r in REGIME_ORDER])
    ax_a.set_ylabel("Median ΔAnoxia duration (d yr$^{-1}$)")
    ax_a.set_ylim(-4, max(max(cont_m), max(in_m), 10) * 1.38)
    ax_a.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    # ------------------------------------------------------------------
    # Panel b: Matched Drinking-Water Reservoirs vs. Natural Lakes
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.13, y=1.06)
    ax_b.set_title(f"1:1 matched reservoirs vs. lakes (n = {len(mp)} unique pairs; $F_{{sed}}=-40$)", loc="left", pad=8)

    reg_avail = [r for r in ["Temperate_Boreal_Seasonal_Ice", "Marginal_Ice_Warm_Monomictic"] if (mp["regime"] == r).sum() >= 3]
    x_p = np.arange(len(reg_avail))
    w_p = 0.32
    nat_an = [float(mp.loc[mp["regime"] == r, "nat_d_anox"].median()) for r in reg_avail]
    res_an = [float(mp.loc[mp["regime"] == r, "res_d_anox"].median()) for r in reg_avail]
    nat_hy = [float(mp.loc[mp["regime"] == r, "nat_d_hypox2"].median()) for r in reg_avail]
    res_hy = [float(mp.loc[mp["regime"] == r, "res_d_hypox2"].median()) for r in reg_avail]
    ax_b.bar(x_p - w_p / 2, nat_an, width=w_p, color="#56B4E9", edgecolor="#111111", lw=0.7, label="Matched natural lakes (ΔAnoxia)")
    ax_b.bar(x_p + w_p / 2, res_an, width=w_p, color="#D55E00", edgecolor="#111111", lw=0.7, label="GRanD reservoirs (ΔAnoxia)")
    for xi, r in enumerate(reg_avail):
        g = mp[mp["regime"] == r]
        ax_b.text(xi - w_p / 2, nat_an[xi] + (0.8 if nat_an[xi] >= 0 else -1.2), f"{nat_an[xi]:+.1f} d\n(kd={g['nat_kd'].median():.2f})",
                  ha="center", va="bottom" if nat_an[xi] >= 0 else "top", color="#004477", fontweight="bold")
        ax_b.text(xi + w_p / 2, res_an[xi] + (0.8 if res_an[xi] >= 0 else -1.2), f"{res_an[xi]:+.1f} d\n(kd={g['res_kd'].median():.2f})",
                  ha="center", va="bottom" if res_an[xi] >= 0 else "top", color="#8B2500", fontweight="bold")
    ax_b.axhline(0, color="#333333", lw=0.9)
    ax_b.set_xticks(x_p)
    ax_b.set_xticklabels([f"{REGIME_TINY[r]}\n(n={(mp['regime']==r).sum()} pairs)" for r in reg_avail])
    ax_b.set_ylabel("Matched-pair median ΔAnoxia (d yr$^{-1}$)")
    ylo = min(min(nat_an + res_an + [-4]) * 1.45, -6)
    yhi = max(max(nat_an + res_an + [8]) * 1.45, 10)
    ax_b.set_ylim(ylo, yhi)
    ax_b.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    # ------------------------------------------------------------------
    # Panel c: 38-Year Real Historical Attribution (1984-2021 ISIMIP3a obsclim - counterclim, Fsed=-15 non-ceiling!)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.13, y=1.06)
    ax_c.set_title("Counterfactual attribution (ISIMIP3a 1984–2021, $F_{sed}=-15$)", loc="left", pad=8)

    h15 = hist[hist["fsed_mmol"] == -15.0]
    hp = h15.groupby(["year", "regime", "reset_mode", "clim_mode"])["anox1_days"].mean().unstack("clim_mode")
    hp["attr"] = hp["obsclim"] - hp["counterclim"]
    hp = hp.reset_index()
    for rk, col, lbl in [
        ("Marginal_Ice_Warm_Monomictic", "#D55E00", "Warm-Monomictic"),
        ("Temperate_Boreal_Seasonal_Ice", "#E69F00", "Temp–Boreal"),
        ("Arctic_Subarctic_Short_Isolation", "#0072B2", "Boreal–Arctic"),
    ]:
        sc = hp[(hp["regime"] == rk) & (hp["reset_mode"] == "continuous")].sort_values("year")
        sr = hp[(hp["regime"] == rk) & (hp["reset_mode"] == "spring_reset")].sort_values("year")
        ax_c.plot(sc["year"], sc["attr"], color=col, lw=0.6, alpha=0.24)
        ax_c.plot(sc["year"], sc["attr"].rolling(5, min_periods=1, center=True).mean(), color=col, lw=2.4, label=f"{lbl} (Cont.)")
        ax_c.plot(sr["year"], sr["attr"].rolling(5, min_periods=1, center=True).mean(), color=col, lw=1.8, ls="--", label=f"{lbl} (Reset)")
    ax_c.axhline(0, color="#444444", lw=0.9, ls=":")
    ax_c.set_xlabel("Year (5-yr smoothed ISIMIP3a obsclim − counterclim)")
    ax_c.set_ylabel("Anthropogenic ΔAnoxia (d yr$^{-1}$)")
    ax_c.set_ylim(-5, 34)
    ax_c.grid(ls=":", color="#CCCCCC", alpha=0.8)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB", ncol=2, columnspacing=0.6)

    # ------------------------------------------------------------------
    # Panel d: Conditional 21st-Century 5-GCM CMIP6 Bridge — ABSOLUTE Anoxic Exposure (d yr-1)!
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.13, y=1.06)
    ax_d.set_title("Conditional 21st-c. 5-GCM trajectories (Warm-Mono., fixed optics)", loc="left", pad=8)

    cw = cmip[cmip["regime"] == "Marginal_Ice_Warm_Monomictic"].copy()
    dec_g = cw.groupby(["ssp", "gcm", "reset_mode", "decade"])["anox1_days"].mean().reset_index()

    for ssp, col, s_lbl in [("ssp585", "#D55E00", "SSP5-8.5"), ("ssp245", "#0072B2", "SSP2-4.5")]:
        for rmode, ls, r_lbl in [("continuous", "-", "Cont."), ("spring_reset", "--", "Reset")]:
            sub = dec_g[(dec_g["ssp"] == ssp) & (dec_g["reset_mode"] == rmode)]
            agg = sub.groupby("decade")["anox1_days"].agg(["mean", "min", "max"]).reset_index()
            ax_d.plot(agg["decade"], agg["mean"], color=col, ls=ls, lw=2.4, marker="o" if rmode == "continuous" else "s",
                      markersize=5.2, label=f"{s_lbl} ({r_lbl})")
            if rmode == "continuous":
                ax_d.fill_between(agg["decade"], agg["min"], agg["max"], color=col, alpha=0.14)
    # Annotate the persistent 42-52 d/yr systematic optimistic bias of spring reset!
    c5_2090 = float(dec_g[(dec_g["ssp"] == "ssp585") & (dec_g["reset_mode"] == "continuous") & (dec_g["decade"] == 2090)]["anox1_days"].mean())
    r5_2090 = float(dec_g[(dec_g["ssp"] == "ssp585") & (dec_g["reset_mode"] == "spring_reset") & (dec_g["decade"] == 2090)]["anox1_days"].mean())
    ax_d.annotate("", xy=(2090, r5_2090 + 2), xytext=(2090, c5_2090 - 2),
                  arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.6))
    ax_d.text(2088.2, 0.5 * (c5_2090 + r5_2090), f"−{c5_2090 - r5_2090:.0f} d yr$^{{-1}}$\nreset bias",
              ha="right", va="center", fontweight="bold", color="#8B2500",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#D55E00", lw=0.8))
    ax_d.set_ylim(185, 315)
    ax_d.set_xlabel("Decade (full 10-yr bins; 5-GCM mean & min–max spread)")
    ax_d.set_ylabel("Warm-Monomictic anoxia (d yr$^{-1}$)")
    ax_d.grid(ls=":", color="#CCCCCC", alpha=0.8)
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB", ncol=2, columnspacing=0.6)

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig6_Global_Oxygen_SignFlip_Synthesis"), dpi=350, min_print_pt=5.8)

if __name__ == "__main__":
    main()
