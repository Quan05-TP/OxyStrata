#!/usr/bin/env python3
"""Main Figure 4: 15-site four-continent zero-calibrated profile validation (r_w,20 = 0.02),
four-model causal late-summer DO benchmark, cross-regional hypolimnetic (>= 5 m)
dissolved Mn/Fe response curves (39 waterbodies across 10 provinces, N = 2,467, 1971-2023),
and in-situ PAR vertical k_d(z) and seasonal k_d(t) diagnostics.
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
from plot_style import DATA_DIR, OUT_MAIN, apply_nature_rc, panel_tag, save_pub_fig


def main():
    FIG_W = 13.0
    apply_nature_rc(fig_w=FIG_W)

    ctd15 = pd.read_csv(os.path.join(DATA_DIR, "v6_ctd_validation_15sites_summary.csv"))
    bench4 = pd.read_csv(os.path.join(DATA_DIR, "v6_heldout_4model_predictive_benchmark.csv"))
    curves = pd.read_csv(os.path.join(DATA_DIR, "v6_multiregion_redox_binned_curves.csv"))
    rsum = pd.read_csv(os.path.join(DATA_DIR, "v6_multiregion_redox_paired_summary.csv"))
    import json
    with open(os.path.join(DATA_DIR, "v6_multiregion_redox_summary.json"), "r", encoding="utf-8") as _f:
        rsyn = json.load(_f)
    par_kdz = pd.read_csv(os.path.join(DATA_DIR, "v6_par_vertical_kdz_and_seasonal_kdt_diagnostic.csv"))

    fig = plt.figure(figsize=(FIG_W, 10.2))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.14, 1.0], width_ratios=[1.16, 1.0],
                           hspace=0.42, wspace=0.35, left=0.14, right=0.98, top=0.93, bottom=0.08)

    # ------------------------------------------------------------------
    # Panel a: 15-Site Zero-Calibrated Profile Validation (all >=25.1 km, baseline r_w,20 = 0.02)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    panel_tag(ax_a, "a", x=-0.26, y=1.05)
    min_d_km = float(ctd15["min_dist_1014_fit_km"].min())
    ax_a.set_title(f"15-site blind CTD validation (≥{min_d_km:.1f} km from fit; $r_{{\\mathrm{{w}},20}}=0.02$)", loc="left", pad=8)

    cont_col = {
        "Europe": "#0072B2",
        "North America": "#D55E00",
        "Oceania (SH)": "#56B4E9",
        "Asia": "#7E57C2",
    }
    order_map = {"North America": 0, "Oceania (SH)": 1, "Asia": 2, "Europe": 3}
    c_df = ctd15.copy()
    c_df["c_ord"] = c_df["continent"].map(lambda x: order_map.get(x, 9))
    c_df = c_df.sort_values(["c_ord", "O2_rmse_gg_cont"], ascending=[True, True]).reset_index(drop=True)

    short_nm = {
        "bvr_va": "Beaverdam Res. (US*)", "fcr_va": "Falling Creek Res. (US†)", "ccr_va": "Carvins Cove Res. (US*)",
        "rotoiti_nz": "Rotoiti (NZ, SH)", "taupo_nz": "Taupo (NZ, SH)", "okareka_nz": "Okareka (NZ, SH)", "rotoma_nz": "Rotoma (NZ, SH)",
        "biwa_jp": "Biwa 1 & 72–92 m (JP)",
        "murten": "Murten (CH)", "biel": "Biel (CH)", "thun": "Thun (CH)", "aegeri": "Ägeri (CH)",
        "pallasjarvi": "Pallasjärvi (FI)", "paajarvi": "Pääjärvi (FI)", "lappajarvi": "Lappajärvi (FI)",
    }
    y = np.arange(len(c_df))
    for i, r in c_df.iterrows():
        col = cont_col.get(r["continent"], "#555555")
        ax_a.barh(i - 0.16, r["O2_rmse_gg_cont"], height=0.32, color=col, alpha=0.92, edgecolor="#1A1A1A", lw=0.4)
        ax_a.barh(i + 0.18, r["T_rmse_gg"], height=0.28, color="#BDBDBD", alpha=0.90, edgecolor="#333333", lw=0.35)
        if pd.notna(r.get("O2_rmse_gg_fsed_lo")) and pd.notna(r.get("O2_rmse_gg_fsed_hi")):
            lo = min(r["O2_rmse_gg_fsed_lo"], r["O2_rmse_gg_fsed_hi"], r["O2_rmse_gg_cont"])
            hi = max(r["O2_rmse_gg_fsed_lo"], r["O2_rmse_gg_fsed_hi"], r["O2_rmse_gg_cont"])
            ax_a.plot([lo, hi], [i - 0.16, i - 0.16], color="#111111", lw=1.4, zorder=6)
        if pd.notna(r.get("O2_rmse_gg_rw00_snow")):
            ax_a.plot(r["O2_rmse_gg_rw00_snow"], i - 0.16, marker="D", ms=5.0, mfc="white", mec="#003366", mew=1.1, zorder=7)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([short_nm.get(k, k) for k in c_df["site_key"]])
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 7.6)
    ax_a.set_xlabel("Profile RMSE: DO (mg L$^{-1}$, color) & T (°C, gray)")
    ax_a.grid(axis="x", ls=":", color="#CCCCCC", alpha=0.8)
    med_o2 = float(c_df["O2_rmse_gg_cont"].median())
    med_t = float(c_df["T_rmse_gg"].median())
    ax_a.axvline(med_o2, color="#D55E00", lw=1.0, ls="--", alpha=0.8)
    ax_a.text(0.98, 0.56, f"15-site median ($r_{{\\mathrm{{w}},20}}=0.02$):\nDO = {med_o2:.2f} mg L$^{{-1}}$ | T = {med_t:.2f} °C\n$\\diamond$ EU $r_{{\\mathrm{{w}},20}}=0$ + snow\n*Unman. res.  †HOx res.",
              transform=ax_a.transAxes, ha="right", va="center",
              bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#666666", lw=0.8, alpha=0.95))

    # ------------------------------------------------------------------
    # Panel b: STRICT COMMON-SUPPORT 4-Model Held-Out Benchmark + Full Unmanaged M1 vs M2
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(ax_b, "b", x=-0.16, y=1.05)
    ax_b.set_title("Depth-matched late-summer DO benchmark (causal SH)", loc="left", pad=8)

    b_unm = bench4[bench4["is_hox_managed"] == 0] if "is_hox_managed" in bench4.columns else bench4
    models = [
        ("cont_err_mgL", "M1:\nContinuous", "#0072B2"),
        ("reset_err_mgL", "M2:\n100% Reset", "#D55E00"),
        ("obsspr_err_mgL", "M3:\nObs-Spring", "#56B4E9"),
        ("empmem_err_mgL", "M4: LOYO\n(within-site)", "#CC79A7"),
    ]
    c4_unm = b_unm.dropna(subset=[m[0] for m in models])
    c2_unm = b_unm.dropna(subset=["cont_err_mgL", "reset_err_mgL"])
    n_c4_ly, n_c4_sites = len(c4_unm), int(c4_unm["site_key"].nunique())
    n_c2_ly, n_c2_sites = len(c2_unm), int(c2_unm["site_key"].nunique())

    x_m = np.arange(len(models))
    rmses_c4, biases_c4, rmses_c2 = [], [], []
    for col, _, _ in models:
        vc4 = c4_unm[col].dropna()
        rmses_c4.append(float(np.sqrt(np.mean(vc4 ** 2))) if len(vc4) else np.nan)
        biases_c4.append(float(np.mean(vc4)) if len(vc4) else np.nan)
        if col in ("cont_err_mgL", "reset_err_mgL"):
            vc2 = c2_unm[col].dropna()
            rmses_c2.append(float(np.sqrt(np.mean(vc2 ** 2))) if len(vc2) else np.nan)
        else:
            rmses_c2.append(np.nan)

    ax_b.bar(x_m - 0.20, rmses_c4, width=0.36, color=[m[2] for m in models], edgecolor="#111111", lw=0.7,
             label=f"Common 4-model support ({n_c4_ly} ly, {n_c4_sites} sites)")
    # Plot full unmanaged M1 vs M2 bars only where defined
    for xi in range(2):
        ax_b.bar(xi + 0.20, rmses_c2[xi], width=0.36, color=models[xi][2], alpha=0.45, edgecolor="#111111", lw=0.7, hatch="//",
                 label=f"Full unmanaged M1 vs M2 ({n_c2_ly} ly, {n_c2_sites} sites)" if xi == 0 else None)
    for xi, (r4, b4, r2) in enumerate(zip(rmses_c4, biases_c4, rmses_c2)):
        if np.isfinite(r4) and np.isfinite(r2):
            b2 = float(c2_unm[models[xi][0]].mean())
            ax_b.text(xi - 0.04, r4 + 0.08, f"{r4:.2f}\n({b4:+.2f})", ha="right", va="bottom", fontweight="bold")
            ax_b.text(xi + 0.04, r2 + 0.08, f"{r2:.2f}\n({b2:+.2f})", ha="left", va="bottom", color="#333333")
        elif np.isfinite(r4):
            ax_b.text(xi - 0.20, r4 + 0.08, f"{r4:.2f}\n({b4:+.2f})", ha="center", va="bottom", fontweight="bold")
    ax_b.set_xticks(x_m)
    ax_b.set_xticklabels([m[1] for m in models])
    ax_b.set_ylabel("Late-summer bottom DO RMSE (mg L$^{-1}$)")
    ymax_b = max([x for x in rmses_c4 + rmses_c2 if np.isfinite(x)])
    ax_b.set_ylim(0, ymax_b * 1.65)
    ax_b.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#BBBBBB")

    # ------------------------------------------------------------------
    # Panel c: Cross-Regional Multi-Geology Hypolimnetic (>=5 m) Dissolved Mn/Fe Response Curves
    # (39 waterbodies = 20 reservoirs + 19 deep lakes across 10 provinces, N = 2,473, 1971-2023)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    panel_tag(ax_c, "c", x=-0.16, y=1.05)
    ax_c.set_title(
        f"Cross-regional hypolimnetic Mn & Fe ({rsyn['n_waterbodies']} basins, N={rsyn['n_total_samples']:,})",
        loc="left", pad=8,
    )

    c_sil = curves[curves["group"] == "SILICICLASTIC_CRYSTALLINE"].sort_values("do_mid")
    c_crb = curves[curves["group"] == "CARBONATE_ALPINE"].sort_values("do_mid")

    # Shaded hypoxia (<2 mg/L) and anoxia (<1 mg/L) zones
    ax_c.axvspan(0.0, 1.0, color="#FDE8E4", alpha=0.80, zorder=0)
    ax_c.axvspan(1.0, 2.0, color="#FEF4E4", alpha=0.65, zorder=0)
    ax_c.axvline(1.0, color="#B22222", lw=0.8, ls=":", alpha=0.75, zorder=1)
    ax_c.axvline(2.0, color="#CC8800", lw=0.7, ls=":", alpha=0.65, zorder=1)

    # Benchmark reference lines (US EPA Fe 0.30, WHO Mn 0.08, US EPA Mn 0.05 mg/L)
    ax_c.axhline(0.30, color="#333333", lw=0.9, ls=(0, (4, 2)), alpha=0.80, zorder=2)
    ax_c.axhline(0.08, color="#CC79A7", lw=0.95, ls=":", alpha=0.90, zorder=2)
    ax_c.axhline(0.05, color="#555555", lw=0.9, ls="--", alpha=0.85, zorder=2)
    ax_c.text(12.20, 0.34, "EPA Fe 0.30", ha="right", va="bottom", color="#222222")
    ax_c.text(12.20, 0.095, "WHO Mn 0.08", ha="right", va="bottom", color="#882255")
    ax_c.text(12.20, 0.041, "EPA Mn 0.05", ha="right", va="top", color="#444444")

    # Plot IQR ribbons (Mn only for visual clarity) + median response curves for Mn and Fe across both guilds
    ax_c.fill_between(c_sil["do_mid"], c_sil["mn_p25"], c_sil["mn_p75"], color="#D55E00", alpha=0.16, zorder=3)
    ax_c.fill_between(c_crb["do_mid"], c_crb["mn_p25"], c_crb["mn_p75"], color="#0072B2", alpha=0.15, zorder=3)

    ax_c.plot(c_sil["do_mid"], c_sil["mn_med"], "-o", color="#D55E00", lw=2.1, ms=5.5, mec="#111111", mew=0.5, zorder=6,
              label=f"Mn — Soft-water silic./cryst. ({rsyn['n_silic_basins']} res.)")
    ax_c.plot(c_sil["do_mid"], c_sil["fe_med"], "--s", color="#E69F00", lw=1.6, ms=4.8, mfc="white", mec="#9A5B00", mew=1.1, zorder=5,
              label="Fe — Soft-water silic./cryst.")
    ax_c.plot(c_crb["do_mid"], c_crb["mn_med"], "-^", color="#0072B2", lw=2.1, ms=5.8, mec="#111111", mew=0.5, zorder=6,
              label=f"Mn — Carb./Alp./calc. ({rsyn['n_carb_basins']}; {rsyn['n_carb_anox_basins']} anox.)")
    ax_c.plot(c_crb["do_mid"], c_crb["fe_med"], "--d", color="#56B4E9", lw=1.6, ms=4.8, mfc="white", mec="#005580", mew=1.1, zorder=5,
              label="Fe — Carb./Alp./calc.")

    ax_c.set_yscale("log")
    ax_c.set_xlim(0.0, 12.4)
    ax_c.set_ylim(0.00011, 28.0)
    ax_c.set_xticks([0, 1, 2, 4, 6, 8, 10])
    ax_c.set_xlabel("Hypolimnetic dissolved oxygen (mg L$^{-1}$)")
    ax_c.set_ylabel("Dissolved Mn or Fe (mg L$^{-1}$, median & IQR)")
    ax_c.grid(True, which="major", ls=":", color="#CCCCCC", alpha=0.75)
    ax_c.text(0.50, 14.0, "Anox.", ha="center", va="center", color="#8B0000", fontweight="bold")
    ax_c.text(1.50, 4.8, "Hyp.", ha="center", va="center", color="#8C510A", fontweight="bold")
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#BBBBBB",
                borderpad=0.30, labelspacing=0.20, handlelength=2.0)
    res_an = rsum[(rsum["scope"] == "ALL_RESERVOIRS_ONLY") & (rsum["do_bin"] == "DO < 1.0 (Anoxia)")].iloc[0]
    ax_c.text(
        0.985, 0.035,
        f"Eq.-wt {rsyn['equal_weighted_n_wb']} basins ({rsyn['equal_weighted_silic_n']} vs {rsyn['equal_weighted_carb_n']}): "
        f"{rsyn['equal_weighted_fold_med_of_ratios']:.0f}× Mn ({rsyn['equal_weighted_wb_gt_who008']}/{rsyn['equal_weighted_n_wb']} > WHO)\n"
        f"DO<1 ({rsyn['n_reservoirs_with_anoxia']}/{rsyn['n_reservoirs']} res., n={int(res_an['n_samples'])}): "
        f"{res_an['exceed_EPA_SMn_005_pct']:.0f}% Mn>EPA, {res_an['exceed_EPA_SFe_030_pct']:.0f}% Fe>EPA",
        transform=ax_c.transAxes, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#777777", lw=0.75, alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel d: Conditional Hindcast Measured-PAR Vertical Kd(z) & Seasonal Kd(t) (NO fake 0 bars!)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    panel_tag(ax_d, "d", x=-0.16, y=1.05)
    ax_d.set_title("Conditional hindcast PAR optics: $k_d(z)$ & $k_d(t)$", loc="left", pad=8)

    p_ok = par_kdz.dropna(subset=["O2_rmse_const"]).reset_index(drop=True)
    xp = np.arange(len(p_ok))
    wd = 0.25
    ax_d.bar(xp - wd, p_ok["O2_rmse_const"], width=wd, color="#888888", edgecolor="#111111", lw=0.6, label="Constant annual $k_d$")
    for i, row in p_ok.iterrows():
        if pd.notna(row["O2_rmse_seasonal_kdt"]):
            ax_d.bar(i, row["O2_rmse_seasonal_kdt"], width=wd, color="#56B4E9", edgecolor="#111111", lw=0.6,
                     label="Seasonal $k_d(t)$ (matched mean)" if i == 0 else None)
        else:
            ax_d.text(i, 0.18, "N/A", ha="center", va="bottom", color="#555555", fontweight="bold", rotation=90)
        if pd.notna(row["O2_rmse_vertical_kdz"]):
            ax_d.bar(i + wd, row["O2_rmse_vertical_kdz"], width=wd, color="#E69F00", edgecolor="#111111", lw=0.6,
                     label="Depth-adaptive $k_d(z)$ (2-layer PAR)" if i == 0 else None)
        else:
            ax_d.text(i + wd, 0.18, "N/A", ha="center", va="bottom", color="#7A5200", fontweight="bold", rotation=90)
    p_short = {"bvr_va": "BVR", "fcr_va": "FCR†", "ccr_va": "CCR", "rotoiti_nz": "Rotoiti", "taupo_nz": "Taupo", "okareka_nz": "Okareka", "rotoma_nz": "Rotoma"}
    ax_d.set_xticks(xp)
    ax_d.set_xticklabels([p_short.get(k, k) for k in p_ok["site_key"]], rotation=22, ha="right")
    ax_d.set_ylabel("DO profile RMSE (mg L$^{-1}$)")
    ax_d.set_ylim(0, max(8.2, float(p_ok[["O2_rmse_const", "O2_rmse_seasonal_kdt", "O2_rmse_vertical_kdz"]].max().max()) * 1.56))
    ax_d.grid(axis="y", ls=":", color="#CCCCCC", alpha=0.8)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#BBBBBB", borderpad=0.35, labelspacing=0.28)

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig4_Vertical_Validation_Benchmarks"), dpi=350, min_print_pt=5.8)


if __name__ == "__main__":
    main()
