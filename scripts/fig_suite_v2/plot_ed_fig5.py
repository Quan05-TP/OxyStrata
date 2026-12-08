#!/usr/bin/env python3
"""Extended Data Figure 5: Zero-Floor-Free Acute Heatwave Verification, Stratification Diode
Threshold Diagnostics, and Equal-Duration 14-Day Spring vs. Summer Pulse Intercomparison.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, MODEL_COLORS, REGIME_COLORS,
    apply_nature_rc, panel_tag, save_pub_fig,
)


def main():
    apply_nature_rc()
    p3 = pd.read_csv(os.path.join(DATA_DIR, "ng90_phase3_3model_paired_deltas_280lakes.csv"))
    diode = pd.read_csv(os.path.join(DATA_DIR, "ng90_phase3_stratification_diode_280lakes.csv"))

    fig = plt.figure(figsize=(12.4, 8.6))
    gs = gridspec.GridSpec(2, 3, wspace=0.28, hspace=0.36, left=0.06, right=0.97, top=0.93, bottom=0.08)

    # Panel a: CTRL zero-floor censoring rate across Fsed = -15, -40, -80
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.18, y=1.06, fontsize=10.5)
    fseds = [-15, -40, -80]
    xa = np.arange(3); bw = 0.34
    for mi, (mdl, mlbl, col) in enumerate([("GeoGate_Oxy", "GeoGate-Oxy", MODEL_COLORS["GeoGate_Oxy"]),
                                           ("Simstrat_AED2", "Simstrat+AED2", MODEL_COLORS["Simstrat_AED2"])]):
        pct_fl = []
        for fs in fseds:
            sub = p3[(p3["model"] == mdl) & (p3["scenario"] == "SUMMER_HW5_6C") & (p3["fsed_mmol"] == fs)]
            pct_fl.append(100.0 * (sub["ctrl_ls_do_bot_min"] < 0.5).mean())
        pos = xa + (mi - 0.5) * bw
        ax_a.bar(pos, pct_fl, width=bw * 0.92, color=col, edgecolor="#1A1A1A", lw=0.45, alpha=0.88, label=mlbl)
        for px, py in zip(pos, pct_fl):
            ax_a.text(px, py + 1.5, f"{py:.0f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=col)
    ax_a.set_xticks(xa); ax_a.set_xticklabels(["Low ($-15$)\n(Primary test)", "Moderate\n($-40$)", "High\n($-80$)"], fontsize=6.4)
    ax_a.set_ylim(0, 95)
    ax_a.set_ylabel("CTRL floor-censored basins (% < 0.5 mg L$^{-1}$)", fontsize=6.9)
    ax_a.set_title("Baseline zero-floor censoring across $F_{sed}$", fontsize=7.5, fontweight="bold", loc="left", pad=4)
    ax_a.legend(loc="upper left", fontsize=6.0)

    # Panel b: Zero-floor-free +6C HW late-summer min DO (CTRL DO >= 0.5 & dT >= 5C, Fsed=-15)
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.18, y=1.06, fontsize=10.5)
    d15 = diode[(diode["fsed_mmol"] == -15) & (diode["ctrl_oxy_ge_05"] == True) & (diode["ctrl_dt_strat_C"] >= 5.0)]
    bins_b = np.linspace(-0.25, 0.10, 32)
    for mdl, mlbl, col in [("GeoGate_Oxy", "GeoGate-Oxy", MODEL_COLORS["GeoGate_Oxy"]),
                           ("Simstrat_AED2", "Simstrat+AED2", MODEL_COLORS["Simstrat_AED2"])]:
        vals = d15.loc[d15["model"] == mdl, "d_ls_do_bot_min"].dropna().to_numpy()
        med = float(np.median(vals))
        iqr = np.percentile(vals, [25, 75])
        ax_b.hist(np.clip(vals, -0.25, 0.10), bins=bins_b, color=col, alpha=0.48, edgecolor=col, lw=0.7,
                  label=f"{mlbl} (n={len(vals)})\nmed={med:+.4f}, IQR=[{iqr[0]:.3f},{iqr[1]:.3f}]")
    ax_b.axvline(0.0, color="#111111", lw=0.85, ls="--")
    ax_b.set_xlabel("Late-summer min $\\Delta$DO$_{bot}$ (mg L$^{-1}$)", fontsize=7.0)
    ax_b.set_ylabel("Stratified oxygenated basins", fontsize=7.0)
    ax_b.set_title("Zero-floor-free +6 °C HW (CTRL DO $\\geq$ 0.5)", fontsize=7.4, fontweight="bold", loc="left", pad=4)
    ax_b.legend(loc="upper left", fontsize=5.5)

    # Panel c: Separate non-nested O2-inventory criterion (CTRL inv >= 10 g m^-2 & dT >= 5C, Fsed=-15)
    ax_c = fig.add_subplot(gs[0, 2])
    panel_tag(ax_c, "c", x=-0.18, y=1.06, fontsize=10.5)
    # Merge ctrl_ls_o2_inv_min from p3 with ctrl_dt_strat_C from diode
    p3_hw15 = p3[(p3["scenario"] == "SUMMER_HW5_6C") & (p3["fsed_mmol"] == -15) & (p3["model"].isin(["GeoGate_Oxy", "Simstrat_AED2"]))]
    m_inv = p3_hw15.merge(diode[diode["fsed_mmol"] == -15][["model", "lake_id", "ctrl_dt_strat_C"]], on=["model", "lake_id"])
    m_inv_ok = m_inv[(m_inv["ctrl_ls_o2_inv_mean"] >= 10.0) & (m_inv["ctrl_dt_strat_C"] >= 5.0)]
    bins_c = np.linspace(-0.5, 0.3, 30)
    for mdl, mlbl, col in [("GeoGate_Oxy", "GeoGate-Oxy", MODEL_COLORS["GeoGate_Oxy"]),
                           ("Simstrat_AED2", "Simstrat+AED2", MODEL_COLORS["Simstrat_AED2"])]:
        vals = m_inv_ok.loc[m_inv_ok["model"] == mdl, "d_ls_o2_inv_mean"].dropna().to_numpy()
        med = float(np.median(vals))
        ax_c.hist(np.clip(vals, -0.5, 0.3), bins=bins_c, color=col, alpha=0.48, edgecolor=col, lw=0.7,
                  label=f"{mlbl} (n={len(vals)}, med={med:+.3f} g m$^{{-2}}$)")
    ax_c.axvline(0.0, color="#111111", lw=0.85, ls="--")
    ax_c.set_xlabel("Late-summer mean $\\Delta$O$_{2,inv}$ (g m$^{-2}$)", fontsize=7.0)
    ax_c.set_ylabel("Basins (CTRL inv $\\geq$ 10 g m$^{-2}$)", fontsize=7.0)
    ax_c.set_title("Separate O$_2$-inventory zero-floor check", fontsize=7.4, fontweight="bold", loc="left", pad=4)
    ax_c.legend(loc="upper left", fontsize=5.6)

    # Panel d: Stratification diode threshold (Delta DO_bot vs baseline Delta T_strat)
    ax_d = fig.add_subplot(gs[1, 0])
    panel_tag(ax_d, "d", x=-0.18, y=1.06, fontsize=10.5)
    d15_all = diode[(diode["fsed_mmol"] == -15) & (diode["ctrl_oxy_ge_05"] == True)]
    ax_d.axvspan(0, 5.0, color="#FDECE8", alpha=0.55, zorder=0)
    ax_d.axvline(5.0, color="#9E221A", lw=0.9, ls="--", zorder=2)
    ax_d.axhline(0.0, color="#222222", lw=0.7, ls=":")
    for mdl, mlbl, col, mk in [("GeoGate_Oxy", "GeoGate-Oxy", MODEL_COLORS["GeoGate_Oxy"], "o"),
                               ("Simstrat_AED2", "Simstrat+AED2", MODEL_COLORS["Simstrat_AED2"], "^")]:
        dm = d15_all[d15_all["model"] == mdl]
        ax_d.scatter(dm["ctrl_dt_strat_C"], dm["d_hw10_do_bot"].clip(-0.85, 0.35), s=16, marker=mk,
                     c=col, alpha=0.68, ec="white", lw=0.22, label=mlbl, zorder=4)
    ax_d.text(2.5, -0.78, "Weak strat.\n($\\Delta T < 5$°C)", ha="center", va="bottom", fontsize=5.6, color="#8B1A1A", fontweight="bold")
    ax_d.text(14.5, 0.24, "Strong stratification diode\n(near-zero penetration)", ha="center", va="top", fontsize=5.6, color="#1B4F8A", fontweight="bold")
    ax_d.set_xlim(0, 24); ax_d.set_ylim(-0.88, 0.32)
    ax_d.set_xlabel("Baseline stratification $\\Delta T_{strat} = T_{surf} - T_{bot}$ (°C)", fontsize=6.9)
    ax_d.set_ylabel("10-d HW $\\Delta$DO$_{bot}$ (mg L$^{-1}$)", fontsize=6.9)
    ax_d.set_title("Stratification threshold of diode shielding", fontsize=7.4, fontweight="bold", loc="left", pad=4)
    ax_d.legend(loc="lower right", fontsize=5.8)

    # Panel e: Equal-duration 14-day +4C Spring Pulse vs Summer Pulse on Deep Heat Delta Q_h (All 3 engines!)
    ax_e = fig.add_subplot(gs[1, 1])
    panel_tag(ax_e, "e", x=-0.18, y=1.06, fontsize=10.5)
    mdls_3 = [("GeoGate_Oxy", "GeoGate", MODEL_COLORS["GeoGate_Oxy"]),
              ("Simstrat_AED2", "Simstrat", MODEL_COLORS["Simstrat_AED2"]),
              ("GLM_v305", "GLM", MODEL_COLORS["GLM_v305"])]
    xe = np.arange(3); bw3 = 0.34
    sp_meds, su_meds = [], []
    sp_iqr, su_iqr = [], []
    for mdl, mlbl, _ in mdls_3:
        m_sp = p3[(p3["model"] == mdl) & (p3["scenario"] == "SPRING_PULSE_14D") & ((p3["fsed_mmol"] == -40) | (mdl == "GLM_v305"))]["d_ls_qh_mjm2"].dropna()
        m_su = p3[(p3["model"] == mdl) & (p3["scenario"] == "SUMMER_PULSE_14D") & ((p3["fsed_mmol"] == -40) | (mdl == "GLM_v305"))]["d_ls_qh_mjm2"].dropna()
        sp_meds.append(float(m_sp.median())); su_meds.append(float(m_su.median()))
        sp_iqr.append(np.percentile(m_sp, [25, 75])); su_iqr.append(np.percentile(m_su, [25, 75]))
    ax_e.axhline(0.0, color="#222222", lw=0.75, ls="--")
    ax_e.bar(xe - bw3 / 2, sp_meds, width=bw3, color="#C94A3D", ec="#1A1A1A", lw=0.45, alpha=0.88, label="14-d Spring pulse (+4 °C)")
    ax_e.bar(xe + bw3 / 2, su_meds, width=bw3, color="#4C78A8", ec="#1A1A1A", lw=0.45, alpha=0.88, label="14-d Summer pulse (+4 °C)")
    for i in range(3):
        ax_e.plot([xe[i] - bw3 / 2] * 2, sp_iqr[i], color="#111111", lw=1.1)
        ax_e.plot([xe[i] + bw3 / 2] * 2, su_iqr[i], color="#111111", lw=1.1)
    ax_e.set_xticks(xe); ax_e.set_xticklabels([m[1] for m in mdls_3], fontsize=6.8, fontweight="bold")
    ax_e.set_ylabel("Cohort median $\\Delta Q_h$ (MJ m$^{-2}$, IQR)", fontsize=6.9)
    ax_e.set_title("Equal-duration 14-d pulse: $\\Delta Q_h$ (261 basins)", fontsize=7.4, fontweight="bold", loc="left", pad=4)
    ax_e.legend(loc="upper right", fontsize=5.8)

    # Panel f: Equal-duration 14-day +4C Spring Pulse vs Summer Pulse on Stage-1 O2 & Late-Summer O2 (GeoGate & Simstrat)
    ax_f = fig.add_subplot(gs[1, 2])
    panel_tag(ax_f, "f", x=-0.18, y=1.06, fontsize=10.5)
    # Compare seasonal-ice vs warm-mono median |Delta O2_inv_min| under 14-d Spring vs 14-d Summer pulse!
    cats_f = ["Seasonal-Ice\n(GeoGate)", "Warm-Mono.\n(GeoGate)", "Seasonal-Ice\n(Simstrat)", "Warm-Mono.\n(Simstrat)"]
    xf = np.arange(4); bw4 = 0.34
    v_sp, v_su = [], []
    for mdl, is_w in [("GeoGate_Oxy", False), ("GeoGate_Oxy", True), ("Simstrat_AED2", False), ("Simstrat_AED2", True)]:
        sub_sp = p3[(p3["model"] == mdl) & (p3["scenario"] == "SPRING_PULSE_14D") & (p3["fsed_mmol"] == -40)]
        sub_su = p3[(p3["model"] == mdl) & (p3["scenario"] == "SUMMER_PULSE_14D") & (p3["fsed_mmol"] == -40)]
        f_m = (lambda d: d["regime"] == "Marginal_Ice_Warm_Monomictic") if is_w else (lambda d: d["regime"] != "Marginal_Ice_Warm_Monomictic")
        v_sp.append(float(sub_sp[f_m(sub_sp)]["d_ls_o2_inv_min"].abs().median()))
        v_su.append(float(sub_su[f_m(sub_su)]["d_ls_o2_inv_min"].abs().median()))
    ax_f.bar(xf - bw4 / 2, v_sp, width=bw4, color="#C94A3D", ec="#1A1A1A", lw=0.45, alpha=0.88, label="14-d Spring pulse")
    ax_f.bar(xf + bw4 / 2, v_su, width=bw4, color="#4C78A8", ec="#1A1A1A", lw=0.45, alpha=0.88, label="14-d Summer pulse")
    for xi, a_v, b_v in zip(xf, v_sp, v_su):
        ax_f.text(xi - bw4 / 2, a_v + 0.003, f"{a_v:.2f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#9E221A")
        ax_f.text(xi + bw4 / 2, b_v + 0.003, f"{b_v:.2f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#2B5B84")
    ax_f.set_xticks(xf); ax_f.set_xticklabels(cats_f, fontsize=5.9)
    ax_f.set_ylim(0, max(v_sp + v_su) * 1.25)
    ax_f.set_ylabel("Median $|\\Delta$O$_{2,min}|$ inv. (g m$^{-2}$)", fontsize=6.9)
    ax_f.set_title("Equal-duration 14-d pulse: O$_2$ sensitivity", fontsize=7.4, fontweight="bold", loc="left", pad=4)
    ax_f.legend(loc="upper left", fontsize=5.8)

    fig.suptitle("Extended Data Fig. 5 | Zero-Floor-Free Acute Heatwave Audit, Diode Stratification Threshold & 14-Day Pulse Timing",
                 fontsize=9.1, fontweight="bold", y=0.985)
    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig5_ZeroFloor_Heatwave_Pulse_Audit"))


if __name__ == "__main__":
    main()
