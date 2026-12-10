#!/usr/bin/env python3
"""v6 Nature Water Extended Data Figure 5: Acute Summer Heatwave Thermocline Diode (HW_5D_6C & HW_15D_6C)
vs. Chronic Seasonal Warming (WINT_WARM_4C, SUM_WARM_4C, ANNUAL_WARM_4C) &
Strict Individual Lake-Year Zero-Floor-Free Event-Window (19-d event+post-HW) Audit (N=397).

Colorblind-safe Okabe-Ito palette + guaranteed >= 5.8 pt true tight-crop print typography!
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
    DATA_DIR, OUT_ED, REGIME_ORDER, REGIME_TINY,
    apply_nature_rc, panel_tag, save_pub_fig
)


def lake_delta(df, scen_w, scen_c="CTRL", fs=-15.0, col="ls_o2_inv_min"):
    sc = df[(df["scenario"] == scen_c) & (df["fsed_mmol"] == fs)].groupby(["lake_id", "regime"])[col].mean()
    sw = df[(df["scenario"] == scen_w) & (df["fsed_mmol"] == fs)].groupby(["lake_id", "regime"])[col].mean()
    idx = sc.index.intersection(sw.index)
    return pd.DataFrame({"ctrl": sc.loc[idx], "warm": sw.loc[idx], "delta": sw.loc[idx] - sc.loc[idx]}).reset_index()


def main():
    FIG_W = 13.0
    apply_nature_rc(fig_w=FIG_W)

    gg = pd.read_csv(os.path.join(DATA_DIR, "v6_geogate_400basins_annual.csv"))
    ss = pd.read_csv(os.path.join(DATA_DIR, "v6_simstrat_aed2_400basins_annual.csv"))
    hw_ev = pd.read_csv(os.path.join(DATA_DIR, "v6_hw5d_event_window_lakeyears.csv"))

    fig = plt.figure(figsize=(FIG_W, 9.6))
    gs = gridspec.GridSpec(2, 2, hspace=0.42, wspace=0.30, left=0.07, right=0.98, top=0.93, bottom=0.08)

    # Panel a: Acute Heatwaves (HW_5D_6C, HW_15D_6C) vs Chronic Seasonal Warming (WINT, SUM, ANNUAL +4C) on ΔDO_bot
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.14, y=1.06)
    ax_a.set_title("Acute summer heatwave diode vs. chronic warming (N = 397)", loc="left", pad=8)

    scens = [
        ("HW_5D_6C", "5-d +6 °C\nHeatwave", "#56B4E9"),
        ("HW_15D_6C", "15-d +6 °C\nHeatwave", "#0072B2"),
        ("SUM_WARM_4C", "+4 °C\nSummer", "#E69F00"),
        ("WINT_WARM_4C", "+4 °C\nWint–Spr", "#D55E00"),
        ("ANNUAL_WARM_4C", "+4 °C\nAnnual", "#8B2500"),
    ]
    xs = np.arange(len(scens))
    data_s = [lake_delta(gg, s[0], "CTRL", -15.0, "ls_o2_bot_min")["delta"].to_numpy(float) for s in scens]
    bp = ax_a.boxplot(data_s, positions=xs, widths=0.52, patch_artist=True, showfliers=False,
                      medianprops=dict(color="#111111", lw=2.0))
    for p, (_, _, col) in zip(bp["boxes"], scens):
        p.set_facecolor(col); p.set_alpha(0.78); p.set_edgecolor("#111111")
    ax_a.axhline(0, color="#333333", lw=0.9, ls="--")
    ax_a.set_xticks(xs); ax_a.set_xticklabels([s[1] for s in scens])
    ax_a.set_ylabel("ΔLate-summer bottom DO (mg L$^{-1}$, $F_{sed}=-15$)")
    ax_a.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)

    # Panel b: STRICT INDIVIDUAL LAKE-YEAR ZERO-FLOOR-FREE & STRATIFIED EVENT-WINDOW AUDIT!
    # Every included lake-year satisfies: ctrl_do_p14_min >= 0.5, ctrl_do_ls_min >= 0.5, and ctrl_dT_ev5 >= 5.0 C!
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.14, y=1.06)
    ax_b.set_title("Lake-year zero-floor-free event-window audit (DO ≥ 0.5, ΔT ≥ 5 °C)", loc="left", pad=8)

    ev15 = hw_ev[hw_ev["fsed_mmol"] == -15.0] if "fsed_mmol" in hw_ev.columns else hw_ev
    ev_ok = ev15[(ev15["ctrl_do_p14_min"] >= 0.5) & (ev15["ctrl_do_ls_min"] >= 0.5) & (ev15["ctrl_dT_ev5_C"] >= 5.0)]

    ss_do_c = "ls_o2_bot_min" if "ls_o2_bot_min" in ss.columns else "ls_do_bot_min"
    ss_c = ss[(ss["scenario"] == "CTRL") & (ss["fsed_mmol"] == -15.0)][["lake_id", "year", "regime", ss_do_c, "t_surf_sum", "t_bot_sum"]]
    ss_h = ss[(ss["scenario"] == "HW_5D_6C") & (ss["fsed_mmol"] == -15.0)][["lake_id", "year", ss_do_c]]
    ss_m = ss_c.merge(ss_h, on=["lake_id", "year"], suffixes=("_c", "_h"))
    ss_m["d_do"] = ss_m[f"{ss_do_c}_h"] - ss_m[f"{ss_do_c}_c"]
    ss_ok = ss_m[(ss_m[f"{ss_do_c}_c"] >= 0.5) & ((ss_m["t_surf_sum"] - ss_m["t_bot_sum"]) >= 5.0)]

    xr = np.arange(len(REGIME_ORDER)); w3 = 0.26
    g_p14 = [float(ev_ok.loc[ev_ok["regime"] == r, "d_do_p14_min_mgL"].median()) for r in REGIME_ORDER]
    g_ls = [float(ev_ok.loc[ev_ok["regime"] == r, "d_do_ls_min_mgL"].median()) for r in REGIME_ORDER]
    s_ls = [float(ss_ok.loc[ss_ok["regime"] == r, "d_do"].median()) for r in REGIME_ORDER]
    ax_b.bar(xr - w3, g_p14, width=w3, color="#0072B2", edgecolor="#111111", lw=0.65,
             label=f"GeoGate 19-d event+post-HW ({len(ev_ok):,} ly)")
    ax_b.bar(xr, g_ls, width=w3, color="#56B4E9", edgecolor="#111111", lw=0.65,
             label=f"GeoGate late-summer ({len(ev_ok):,} ly)")
    ax_b.bar(xr + w3, s_ls, width=w3, color="#E69F00", edgecolor="#111111", lw=0.65,
             label=f"Simstrat late-summer ({len(ss_ok):,} ly)")
    ax_b.axhline(0, color="#333333", lw=0.9)
    ax_b.set_ylim(-0.32, 0.32)
    ax_b.set_xticks(xr); ax_b.set_xticklabels([REGIME_TINY[r] for r in REGIME_ORDER])
    ax_b.set_ylabel("5-d +6 °C HW median ΔDO$_{bot}$ (mg L$^{-1}$)")
    ax_b.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    # Panel c: Surface vs Bottom Warming Contrast Under 5-d +6C Heatwave vs +4C Winter-Spring
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.14, y=1.06)
    ax_c.set_title("Deep thermal transmission: ΔT$_{bot}$ under HW vs. Wint–Spr", loc="left", pad=8)

    tb_hw = lake_delta(gg, "HW_5D_6C", "CTRL", -15.0, "t_bot_sum")
    tb_wi = lake_delta(gg, "WINT_WARM_4C", "CTRL", -15.0, "t_bot_sum")
    w = 0.34
    m_hw = [float(tb_hw.loc[tb_hw["regime"] == r, "delta"].median()) for r in REGIME_ORDER]
    m_wi = [float(tb_wi.loc[tb_wi["regime"] == r, "delta"].median()) for r in REGIME_ORDER]
    ax_c.bar(xr - w / 2, m_hw, width=w, color="#56B4E9", edgecolor="#111111", lw=0.7, label="5-d +6 °C summer heatwave")
    ax_c.bar(xr + w / 2, m_wi, width=w, color="#D55E00", edgecolor="#111111", lw=0.7, label="+4 °C winter–spring warming")
    ax_c.axhline(0, color="#333333", lw=0.9)
    ax_c.set_xticks(xr); ax_c.set_xticklabels([REGIME_TINY[r] for r in REGIME_ORDER])
    ax_c.set_ylabel("Median summer ΔT$_{bot}$ (°C)")
    ax_c.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    # Panel d: Individual Lake-Year Zero-Floor-Free Check for +4 C Winter-Spring Warming (Fsed=-15 vs -40)
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.14, y=1.06)
    ax_d.set_title("Bipolar +4 °C signal in lake-year floor-free subset (DO ≥ 0.5)", loc="left", pad=8)

    def ly_floorfree_wint(fs_v):
        sc = gg[(gg["scenario"] == "CTRL") & (gg["fsed_mmol"] == fs_v)][["lake_id", "year", "regime", "ls_o2_bot_min", "ls_o2_inv_min"]]
        sw = gg[(gg["scenario"] == "WINT_WARM_4C") & (gg["fsed_mmol"] == fs_v)][["lake_id", "year", "ls_o2_inv_min"]]
        m = sc.merge(sw, on=["lake_id", "year"], suffixes=("_c", "_w"))
        m["d_inv"] = m["ls_o2_inv_min_w"] - m["ls_o2_inv_min_c"]
        return m[m["ls_o2_bot_min"] >= 0.5]

    zf15 = ly_floorfree_wint(-15.0)
    zf40 = ly_floorfree_wint(-40.0)
    v15 = [float(zf15.loc[zf15["regime"] == r, "d_inv"].median()) for r in REGIME_ORDER]
    v40 = [float(zf40.loc[zf40["regime"] == r, "d_inv"].median()) for r in REGIME_ORDER]
    ax_d.bar(xr - w / 2, v15, width=w, color="#0072B2", edgecolor="#111111", lw=0.7, label=f"$F_{{sed}}=-15$ ({len(zf15):,} ly)")
    ax_d.bar(xr + w / 2, v40, width=w, color="#E69F00", edgecolor="#111111", lw=0.7, label=f"$F_{{sed}}=-40$ ({len(zf40):,} ly)")
    ax_d.axhline(0, color="#333333", lw=0.9)
    ax_d.set_xticks(xr); ax_d.set_xticklabels([REGIME_TINY[r] for r in REGIME_ORDER])
    ax_d.set_ylabel("Median ΔHypolimnetic O$_2$ min (g m$^{-2}$)")
    ax_d.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_d.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig5_ZeroFloor_Heatwave_Pulse_Audit"), dpi=350, min_print_pt=5.8)


if __name__ == "__main__":
    main()
