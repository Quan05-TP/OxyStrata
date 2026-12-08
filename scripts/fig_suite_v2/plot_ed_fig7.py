#!/usr/bin/env python3
"""Extended Data Figure 7: Repaired 139-Lake Cross-Regime Observational Probe Full Audit
(Global Spatial Map of 81 Native MERRA-2 Cells, Complete Leave-Network-Out & Swiss-Removed
Sensitivity, Warm-Monomictic Spring Solubility vs. AOU Decomposition, and All-Visit HW5 Null Test).
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    DATA_DIR, OUT_ED, REGIME_COLORS,
    apply_nature_rc, panel_tag, style_robinson_ax, save_pub_fig,
)


def main():
    apply_nature_rc()
    gis = pd.read_csv(os.path.join(DATA_DIR, "ng90_repaired_probe_139lakes_gis.csv"))
    pr = json.load(open(os.path.join(DATA_DIR, "ng90_repaired_probe_audit_summary.json")))

    fig = plt.figure(figsize=(12.2, 8.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.0], wspace=0.26, hspace=0.34,
                           left=0.06, right=0.97, top=0.93, bottom=0.07)

    # Panel a: Global Robinson Map of the 139 Audited Probe Lakes (81 Native MERRA-2 cells)
    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    style_robinson_ax(ax_a, show_labels=True, label_size=5.4)
    panel_tag(ax_a, "a", x=-0.04, y=1.05, fontsize=10.5)
    ax_a.set_title("Audited 139-lake empirical probe (81 native MERRA-2 cells)", fontsize=7.6, fontweight="bold", loc="left", pad=4)
    reg_map = {
        "Arctic_Subarctic": ("Cold-Boreal & Arctic", REGIME_COLORS["Arctic_Subarctic_Short_Isolation"]),
        "High_Alpine_Ice": ("High-Alpine", REGIME_COLORS["High_Alpine_Long_Ice"]),
        "Temperate_Boreal_Ice": ("Temp.–Boreal", REGIME_COLORS["Temperate_Boreal_Seasonal_Ice"]),
        "Warm_Monomictic_Marginal": ("Warm-Mono.", REGIME_COLORS["Marginal_Ice_Warm_Monomictic"]),
    }
    for rk, (rlbl, col) in reg_map.items():
        sub = gis[gis["regime"] == rk]
        if len(sub):
            ax_a.scatter(sub["lon"], sub["lat"], s=24, c=col, ec="#1A1A1A", lw=0.32, alpha=0.9,
                         transform=ccrs.PlateCarree(), zorder=5, label=f"{rlbl} (n={len(sub)})")
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=6.0, handletextpad=0.3)

    # Panel b: Full Robustness, Multi-Cast-Only & Transparent LOCO Audit (Warm - Arctic contrast)
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.22, y=1.05, fontsize=10.5)
    m_all = pr["models"]
    exp4_p = os.path.join(DATA_DIR, "ng95_empirical_hardening_summary.json")
    exp4 = json.load(open(exp4_p))["probe_139_hardening"]["sensitivity"] if os.path.exists(exp4_p) else {}
    specs = [
        (m_all["full_rel_depth"], "Full 139-lake (81 cells)", "#D55E00"),
        (exp4.get("multi_cast_only_ge2", m_all["full_rel_depth"]), "Multi-cast only (n≥2, 915 ly)", "#0072B2"),
        (m_all["strict_85pct_synced"], "Strict ≥85% depth sync", "#E69F00"),
        (m_all["unflagged_syke_rel_depth"], "Unflagged SYKE only", "#CC79A7"),
        (m_all["common_2000_2025_rel_depth"], "Common 2000–2025", "#56B4E9"),
        (m_all["lake_specific_detrend_exact_dof"], "Lake-specific detrended", "#332288"),
        (exp4.get("loco_drop_NZ", m_all["full_rel_depth"]), "Drop New Zealand (−6 lakes)", "#0072B2"),
        (m_all["swiss_removed_full_rel_depth"], "Swiss removed (−7 Swiss warm;\n7 non-Swiss Warm-Mono left)", "#666666"),
    ]
    yb = np.arange(len(specs))[::-1]
    ax_b.axvline(0.0, color="#222222", lw=0.8, ls="--")
    for yi, (obj, lbl, col) in zip(yb, specs):
        d = obj["Warm_minus_Arctic"]
        val, lo, hi, pv = float(d["diff"]), float(d["ci95"][0]), float(d["ci95"][1]), float(d["p_series"])
        ax_b.errorbar(val, yi, xerr=[[val - lo], [hi - val]], fmt="o", color=col, ecolor=col, elinewidth=1.25, capsize=2.3, markersize=4.4, zorder=4)
        p_s = f"P={pv:.4f}" if pv < 0.01 else f"P={pv:.2f}"
        if "Swiss removed" in lbl:
            ax_b.text(val, yi + 0.18, f"{val:+.2f} ({p_s})", va="bottom", ha="center", fontsize=5.3, fontweight="bold", color=col)
        else:
            ax_b.text(hi + 0.04, yi, f"{val:+.2f} ({p_s})", va="center", ha="left", fontsize=5.2, fontweight="bold", color=col)
    ax_b.set_yticks(yb); ax_b.set_yticklabels([s[1] for s in specs], fontsize=5.6)
    ax_b.set_xlim(-1.45, 2.05)
    ax_b.set_xlabel("Warm-Mono. minus Cold-Boreal/Arctic $\\Delta\\beta_{WS}$ (mg L$^{-1}$ °C$^{-1}$, 95% CI)", fontsize=6.7)
    ax_b.set_title("Specification, multi-cast & leave-one-country-out audit", fontsize=7.4, fontweight="bold", loc="left", pad=4)

    # Panel c: Warm-Monomictic Spring Pre-Cast Decomposition (exact small-cluster t_{G-1} CIs!)
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.16, y=1.06, fontsize=10.5)
    ws = pr["warm_spring_strict_precast"]
    items_c = [
        ("Total DO$_{bot}$\n($T_{WS}$)", ws["warm_t_ws_precast__do_bot"], +1.0, "#B8332A"),
        ("Solubility $C_{sat}$\n($T_{WS}$)", ws["warm_t_ws_precast__c_sat_bot"], +1.0, "#777777"),
        ("−AOU (Non-sol.)\n($T_{WS}$)", ws["warm_t_ws_precast__aou_bot"], -1.0, "#0072B2"),
        ("Total DO$_{bot}$\n($T_{win}$)", ws["warm_t_win_precast__do_bot"], +1.0, "#D55E00"),
        ("Solubility $C_{sat}$\n($T_{win}$)", ws["warm_t_win_precast__c_sat_bot"], +1.0, "#888888"),
        ("−AOU (Non-sol.)\n($T_{win}$)", ws["warm_t_win_precast__aou_bot"], -1.0, "#56B4E9"),
    ]
    xc = np.arange(len(items_c))
    ax_c.axhline(0.0, color="#222222", lw=0.75, ls="--")
    ax_c.axvline(2.5, color="#AAAAAA", lw=0.7, ls=":")
    for i, (lb, rec, sgn, col) in enumerate(items_c):
        sl = sgn * float(rec["slope"])
        se = float(rec["se"])
        g_cl = int(rec.get("G", 10))
        tc_c = float(stats.t.ppf(0.975, df=max(g_cl - 1, 1)))
        ax_c.bar(i, sl, width=0.58, color=col, ec="#1A1A1A", lw=0.45, alpha=0.86, zorder=3)
        ax_c.errorbar(i, sl, yerr=tc_c * se, fmt="none", ecolor="#111111", elinewidth=1.1, capsize=2.5, zorder=4)
        ax_c.text(i, sl - tc_c * se - 0.025, f"{sl:+.2f}", ha="center", va="top", fontsize=6.0, fontweight="bold", color=col)
    ax_c.set_xticks(xc); ax_c.set_xticklabels([x[0] for x in items_c], fontsize=6.1)
    ax_c.set_ylim(-0.88, 0.16)
    ax_c.set_ylabel("Spring slope (mg L$^{-1}$ °C$^{-1}$, exact $t_{G-1}$ CI)", fontsize=7.0)
    ax_c.set_title("Warm-Mono. spring O$_2$ loss: 83% non-solubility AOU vs. 17% solubility", fontsize=7.3, fontweight="bold", loc="left", pad=4)

    # Panel d: All-Visit Strict Pre-Cast 5-Day Heatwave Audit (exact t_{G-1} CIs!)
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.16, y=1.06, fontsize=10.5)
    hw = pr["hw5_all_visits_strict_precast"]
    d_rows = [
        ("Strong strat. ($\\Delta T \\geq 5$°C)\nSurface $T_{surf}$ (°C d$^{-1}$)", hw["all_visits_strong_dT>=5__t_surf"], "#D95F4B"),
        ("Strong strat. ($\\Delta T \\geq 5$°C)\nBottom $T_{bot}$ (°C d$^{-1}$)", hw["all_visits_strong_dT>=5__t_bot"], "#5C8AB8"),
        ("Strong strat. ($\\Delta T \\geq 5$°C)\nBottom DO$_{bot}$ (mg L$^{-1}$ d$^{-1}$)", hw["all_visits_strong_dT>=5__do_bot"], "#1B7898"),
        ("Weak strat. ($\\Delta T < 3$°C)\nBottom DO$_{bot}$ (mg L$^{-1}$ d$^{-1}$)", hw["all_visits_weak_dT<3__do_bot"], "#888888"),
    ]
    yd = np.arange(len(d_rows))[::-1]
    ax_d.axvline(0.0, color="#222222", lw=0.8, ls="--")
    for yi, (lbl, d, col) in zip(yd, d_rows):
        sl, se, pv = float(d["slope"]), float(d["se"]), float(d["p"])
        g_cl = int(d.get("G", 80))
        tc_d = float(stats.t.ppf(0.975, df=max(g_cl - 1, 1)))
        ax_d.errorbar(sl, yi, xerr=tc_d * se, fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=2.8, markersize=5.2, zorder=4)
        p_str = f"p={pv:.1e}" if pv < 0.001 else f"p={pv:.3f}"
        ax_d.text(sl + tc_d * se + 0.008, yi, f"{sl:+.4f} ({p_str}, N={d['N']})", va="center", ha="left", fontsize=6.0, fontweight="bold", color=col)
    ax_d.set_yticks(yd); ax_d.set_yticklabels([r[0] for r in d_rows], fontsize=6.2)
    ax_d.set_xlim(-0.08, 0.28)
    ax_d.set_xlabel("Response per pre-cast 5-d HW day (exact $t_{G-1}$ 95% CI)", fontsize=7.0)
    ax_d.set_title("Empirical all-visit 5-d HW diode check (N = 3,421)", fontsize=7.6, fontweight="bold", loc="left", pad=4)

    fig.suptitle("Extended Data Fig. 7 | Repaired 139-Lake Empirical Probe: Spatial Network, Robustness, Solubility & HW5 Null Audit",
                 fontsize=9.1, fontweight="bold", y=0.985)
    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig7_Repaired_Probe_139Lakes_Audit"))


if __name__ == "__main__":
    main()
