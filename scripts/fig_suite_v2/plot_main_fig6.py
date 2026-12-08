#!/usr/bin/env python3
"""Main Figure 6: Global Spatial Allocation of the Two-Stage Oxygen Sign Flip,
Multi-Regime T_bot & DO_bot Ridgeline Distributions, Optical Browning Matrix,
3D Phase Surface, and Ecological / Fishery Stakes (Woolway Images 3 & 6 Style).
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from PIL import Image
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    ROOT, DATA_DIR, OUT_MAIN, REGIME_ORDER, REGIME_TINY,
    CMAP_DIV_O2, CMAP_DIV_T,
    apply_nature_rc, panel_tag, style_robinson_ax, save_pub_fig,
)


def plot_ridgelines(ax, df_annual, col, xlim, xlabel, title, scenarios, reg_order):
    xs = np.linspace(xlim[0], xlim[1], 260)
    spacing = 1.15
    stack = reg_order[::-1]
    for idx, reg in enumerate(stack):
        y0 = idx * spacing
        ax.axhline(y0, color="#CCCCCC", lw=0.45, zorder=1)
        sub_r = df_annual[df_annual["regime"] == reg]
        for sc_key, sc_lbl, fc, ec, ls, lw, alpha in scenarios:
            vals = sub_r.loc[sub_r["scenario"] == sc_key, col].dropna().to_numpy(float)
            vals = vals[(vals >= xlim[0] - 1) & (vals <= xlim[1] + 1)]
            if len(vals) < 6 or np.std(vals) < 1e-4:
                continue
            kde = gaussian_kde(vals, bw_method=0.35)
            dens = kde(xs)
            dens = dens / (dens.max() + 1e-12) * 0.88
            if fc is not None:
                ax.fill_between(xs, y0, y0 + dens, facecolor=fc, edgecolor="none", alpha=alpha, zorder=2 + idx * 0.01)
            ax.plot(xs, y0 + dens, color=ec, lw=lw, ls=ls, zorder=3 + idx * 0.01)
    ax.set_yticks([i * spacing + 0.22 for i in range(len(stack))])
    ax.set_yticklabels([REGIME_TINY[r] for r in stack], fontsize=7.0, fontweight="bold")
    ax.set_xlim(xlim)
    ax.set_ylim(-0.08, len(stack) * spacing + 0.08)
    ax.set_xlabel(xlabel, fontsize=7.2)
    ax.set_title(title, fontsize=7.8, fontweight="bold", loc="left", pad=5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main():
    apply_nature_rc()
    coh = pd.read_csv(os.path.join(DATA_DIR, "ng90_cohort_280lakes_global.csv"))
    p3 = pd.read_csv(os.path.join(DATA_DIR, "ng90_phase3_3model_paired_deltas_280lakes.csv"))
    gg_ann = pd.read_csv(os.path.join(DATA_DIR, "ng90_phase3_geogate_280lakes_annual.csv"))
    us_k = pd.read_csv(os.path.join(DATA_DIR, "v11_us_kills.csv"))
    l1_s = pd.read_csv(os.path.join(DATA_DIR, "v11_l1_strata.csv"))
    sw_f = pd.read_csv(os.path.join(DATA_DIR, "v11_sweden_fe.csv"))

    # 2-engine ensemble (GeoGate + Simstrat) for global spatial O2 inventory maps under +4C (Fsed=-40)
    w4_40 = p3[(p3["scenario"] == "WINT_WARM_4C") & (p3["fsed_mmol"] == -40) & (p3["model"].isin(["GeoGate_Oxy", "Simstrat_AED2"]))]
    ens_40 = w4_40.groupby("lake_id", as_index=False).agg(
        d_spring_o2_inv_gm2=("d_spring_o2_inv_gm2", "mean"),
        d_isol_drawdown_gm2=("d_isol_drawdown_gm2", "mean"),
        d_ls_o2_inv_min=("d_ls_o2_inv_min", "mean"),
    ).merge(coh[["lake_id", "lat", "lon", "regime"]], on="lake_id")

    fig = plt.figure(figsize=(12.8, 10.7))
    gs_outer = gridspec.GridSpec(3, 1, height_ratios=[1.05, 0.90, 1.18], hspace=0.28,
                                 left=0.04, right=0.97, top=0.96, bottom=0.05)

    # ================= ROW 1: THREE GLOBAL ROBINSON MAPS (a, b, c) =================
    gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], wspace=0.08)

    ax_a = fig.add_subplot(gs_r1[0], projection=ccrs.Robinson())
    style_robinson_ax(ax_a, show_labels=True, label_size=5.2)
    panel_tag(ax_a, "a", x=-0.04, y=1.05, fontsize=10.5)
    ax_a.set_title("Stage 1: Spring ventilation $\\Delta$O$_{2,spring}$", fontsize=7.6, fontweight="bold", loc="left", pad=4)
    norm_sp = TwoSlopeNorm(vmin=-18, vcenter=0.0, vmax=18)
    sc_a = ax_a.scatter(ens_40["lon"], ens_40["lat"], s=19, c=ens_40["d_spring_o2_inv_gm2"].clip(-18, 18),
                        cmap=CMAP_DIV_O2, norm=norm_sp, edgecolors="#1A1A1A", linewidths=0.28,
                        alpha=0.92, transform=ccrs.PlateCarree(), zorder=5)
    cb_a = fig.colorbar(sc_a, ax=ax_a, orientation="horizontal", fraction=0.050, pad=0.105, aspect=26, extend="both")
    cb_a.set_label("$\\Delta$O$_{2,spring}$ (g m$^{-2}$; blue = gain)", fontsize=6.2)
    cb_a.set_ticks([-15, -7.5, 0, 7.5, 15]); cb_a.ax.tick_params(labelsize=5.8)

    ax_b = fig.add_subplot(gs_r1[1], projection=ccrs.Robinson())
    style_robinson_ax(ax_b, show_labels=True, label_size=5.2)
    panel_tag(ax_b, "b", x=-0.04, y=1.05, fontsize=10.5)
    ax_b.set_title("Stage 2: Isolation drawdown $\\Delta$Drawdown", fontsize=7.6, fontweight="bold", loc="left", pad=4)
    norm_dd = TwoSlopeNorm(vmin=-12, vcenter=0.0, vmax=18)
    sc_b = ax_b.scatter(ens_40["lon"], ens_40["lat"], s=19, c=ens_40["d_isol_drawdown_gm2"].clip(-12, 18),
                        cmap=CMAP_DIV_T, norm=norm_dd, edgecolors="#1A1A1A", linewidths=0.28,
                        alpha=0.92, transform=ccrs.PlateCarree(), zorder=5)
    cb_b = fig.colorbar(sc_b, ax=ax_b, orientation="horizontal", fraction=0.050, pad=0.105, aspect=26, extend="both")
    cb_b.set_label("$\\Delta$Drawdown (g m$^{-2}$; red = stronger loss)", fontsize=6.2)
    cb_b.set_ticks([-10, 0, 8, 16]); cb_b.ax.tick_params(labelsize=5.8)

    ax_c = fig.add_subplot(gs_r1[2], projection=ccrs.Robinson())
    style_robinson_ax(ax_c, show_labels=True, label_size=5.2)
    panel_tag(ax_c, "c", x=-0.04, y=1.05, fontsize=10.5)
    ax_c.set_title("Net late-summer $\\Delta$O$_{2,min}$ inventory ($F_{sed}=-40$)", fontsize=7.5, fontweight="bold", loc="left", pad=4)
    norm_net = TwoSlopeNorm(vmin=-12, vcenter=0.0, vmax=12)
    sc_c = ax_c.scatter(ens_40["lon"], ens_40["lat"], s=19, c=ens_40["d_ls_o2_inv_min"].clip(-12, 12),
                        cmap=CMAP_DIV_O2, norm=norm_net, edgecolors="#1A1A1A", linewidths=0.28,
                        alpha=0.92, transform=ccrs.PlateCarree(), zorder=5)
    cb_c = fig.colorbar(sc_c, ax=ax_c, orientation="horizontal", fraction=0.050, pad=0.105, aspect=26, extend="both")
    cb_c.set_label("Net $\\Delta$O$_{2,min}$ (g m$^{-2}$; 2-engine mean)", fontsize=6.2)
    cb_c.set_ticks([-12, -6, 0, 6, 12]); cb_c.ax.tick_params(labelsize=5.8)

    # ================= ROW 2: OVERLAPPING MULTI-REGIME RIDGELINE DENSITIES (d, e) =================
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], wspace=0.20)

    gg15 = gg_ann[(gg_ann["fsed_mmol"] == -15) & (gg_ann["scenario"].isin(["CTRL", "SUMMER_HW5_6C", "WINT_WARM_4C"]))]
    gg15_m = gg15.groupby(["lake_id", "regime", "scenario"], as_index=False).agg(
        ls_t_bot=("ls_t_bot", "mean"),
        ls_do_bot_min=("ls_do_bot_min", "mean"),
    )
    gg2 = gg_ann[(gg_ann["fsed_mmol"] == -40) & (gg_ann["scenario"] == "WINT_WARM_2C")].groupby(["lake_id", "regime", "scenario"], as_index=False).agg(
        ls_t_bot=("ls_t_bot", "mean"), ls_do_bot_min=("ls_do_bot_min", "mean")
    )
    gg_t = pd.concat([gg15_m, gg2], ignore_index=True)

    ax_d = fig.add_subplot(gs_r2[0])
    panel_tag(ax_d, "d", x=-0.10, y=1.06, fontsize=10.5)
    t_scens = [
        ("CTRL", "CTRL", "#B8D4E8", "#3B6E94", "-", 1.0, 0.72),
        ("SUMMER_HW5_6C", "+6 °C 5-d HW", None, "#222222", "--", 1.15, 1.0),
        ("WINT_WARM_2C", "+2 °C Wint–Spr", "#F4B183", "#C55A11", "-", 0.9, 0.45),
        ("WINT_WARM_4C", "+4 °C Wint–Spr", "#D95F4B", "#8B1A1A", "-", 1.1, 0.50),
    ]
    plot_ridgelines(ax_d, gg_t, "ls_t_bot", (2.5, 22.5), "Late-summer bottom water temperature $T_{bot}$ (°C)",
                    "Regime-stratified deep thermal shift (261 basins)", t_scens, REGIME_ORDER)
    leg_d = [
        Patch(facecolor="#B8D4E8", edgecolor="#3B6E94", label="CTRL"),
        plt.Line2D([0], [0], color="#222222", ls="--", lw=1.2, label="+6 °C 5-d HW (overlaps CTRL)"),
        Patch(facecolor="#F4B183", edgecolor="#C55A11", alpha=0.65, label="+2 °C Wint–Spr"),
        Patch(facecolor="#D95F4B", edgecolor="#8B1A1A", alpha=0.65, label="+4 °C Wint–Spr"),
    ]
    ax_d.legend(handles=leg_d, loc="upper right", fontsize=6.1, ncol=1, handlelength=1.4)

    ax_e = fig.add_subplot(gs_r2[1])
    panel_tag(ax_e, "e", x=-0.10, y=1.06, fontsize=10.5)
    o_scens = [
        ("CTRL", "CTRL", "#DCE2EC", "#4A5568", "-", 1.0, 0.78),
        ("SUMMER_HW5_6C", "+6 °C 5-d HW", None, "#111111", "--", 1.15, 1.0),
        ("WINT_WARM_4C", "+4 °C Wint–Spr", "#0072B2", "#004B75", "-", 1.15, 0.42),
    ]
    plot_ridgelines(ax_e, gg15_m, "ls_do_bot_min", (-0.4, 11.5),
                    "Late-summer minimum bottom DO (mg L$^{-1}$, $F_{sed}=-15$)",
                    "Regime-stratified deep O$_2$ shift (low-demand $F_{sed}=-15$)", o_scens, REGIME_ORDER)
    leg_e = [
        Patch(facecolor="#DCE2EC", edgecolor="#4A5568", label="CTRL"),
        plt.Line2D([0], [0], color="#111111", ls="--", lw=1.2, label="+6 °C 5-d HW (overlaps CTRL)"),
        Patch(facecolor="#0072B2", edgecolor="#004B75", alpha=0.58, label="+4 °C Wint–Spr"),
    ]
    ax_e.legend(handles=leg_e, loc="upper right", fontsize=6.1, ncol=1, handlelength=1.4)

    # ================= ROW 3: BROWNING/FSED MATRIX (f) + 3D SURFACE (g) + SPACER + ECOLOGY (h) =================
    gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[2], width_ratios=[1.20, 1.08, 0.25, 1.05], wspace=0.14)

    # Panel f: Physically meaningful gain share (Delta O2,min > +0.10 g m^-2; eliminates -80 floor artifact!)
    ax_f = fig.add_subplot(gs_r3[0])
    panel_tag(ax_f, "f", x=-0.16, y=1.06, fontsize=10.5)
    col_specs = [
        ("WINT_WARM_4C", -15, "Low $F_{sed}$\n(-15)"),
        ("WINT_WARM_4C", -40, "Med $F_{sed}$\n(-40)"),
        ("WINT_WARM_4C", -80, "High $F_{sed}$\n(-80)"),
        ("WINT4C_KD025", -40, "Clear\n($k_d$=0.25)"),
        ("WINT4C_KD150", -40, "Brown\n($k_d$=1.50)"),
    ]
    TAU = 0.10  # Physical meaningful-change threshold (g O2 m^-2)
    mat_pct = np.zeros((4, 5))
    ann_txt = np.empty((4, 5), dtype=object)
    for ri, reg in enumerate(REGIME_ORDER):
        for ci, (sc, fs, _) in enumerate(col_specs):
            g_sub = p3[(p3["model"] == "GeoGate_Oxy") & (p3["regime"] == reg) & (p3["scenario"] == sc) & (p3["fsed_mmol"] == fs)]["d_ls_o2_inv_min"].dropna()
            s_sub = p3[(p3["model"] == "Simstrat_AED2") & (p3["regime"] == reg) & (p3["scenario"] == sc) & (p3["fsed_mmol"] == fs)]["d_ls_o2_inv_min"].dropna()
            gp = 100.0 * (g_sub > TAU).mean() if len(g_sub) else np.nan
            sp = 100.0 * (s_sub > TAU).mean() if len(s_sub) else np.nan
            mat_pct[ri, ci] = 0.5 * (gp + sp)
            ann_txt[ri, ci] = f"{gp:.0f}%\n({sp:.0f}%)"

    im_f = ax_f.imshow(mat_pct, cmap=CMAP_DIV_O2, vmin=0, vmax=100, aspect="auto")
    for ri in range(4):
        for ci in range(5):
            val = mat_pct[ri, ci]
            txt_c = "white" if (val < 26 or val > 74) else "#111111"
            ax_f.text(ci, ri, ann_txt[ri, ci], ha="center", va="center", fontsize=6.0, fontweight="bold", color=txt_c)
    ax_f.set_xticks(range(5))
    ax_f.set_xticklabels([c[2] for c in col_specs], fontsize=6.1)
    ax_f.set_yticks(range(4))
    ax_f.set_yticklabels([REGIME_TINY[r] for r in REGIME_ORDER], fontsize=6.5, fontweight="bold")
    ax_f.set_title("Substantive gain ($\\Delta$O$_{2,min}$ > +0.1 g m$^{-2}$): Geo (Sim)", fontsize=6.7, fontweight="bold", loc="left", pad=5)
    ax_f.axvline(2.5, color="#111111", lw=1.4, ls="--")
    cb_f = fig.colorbar(im_f, ax=ax_f, orientation="horizontal", fraction=0.062, pad=0.20, aspect=24)
    cb_f.set_label("Basins with substantive gain (>+0.1 g m$^{-2}$; full denom.)", fontsize=5.7)
    cb_f.set_ticks([0, 25, 50, 75, 100]); cb_f.ax.tick_params(labelsize=5.8)

    # Panel g: Embedded 600-DPI 3D Ventilation-Demand Crossover Surface (cropped cleanly below internal header!)
    ax_g = fig.add_subplot(gs_r3[1])
    panel_tag(ax_g, "g", x=-0.04, y=1.06, fontsize=10.5)
    img3d_path = os.path.join(ROOT, "figures", "panels_3d", "ng85_3d_signflip_simstrat.png")
    if os.path.exists(img3d_path):
        im3d = np.asarray(Image.open(img3d_path))
        h_i, w_i = im3d.shape[:2]
        ax_g.imshow(im3d[int(0.165 * h_i):int(0.95 * h_i), int(0.03 * w_i):int(0.98 * w_i)])
    ax_g.axis("off")
    ax_g.set_title("3D sign-flip surface (783 pairs, Simstrat+AED2)", fontsize=7.3, fontweight="bold", loc="left", pad=4)

    # Panel h (after explicit spacer gs_r3[2]!): Ecological & Fishery Stakes (BOTH Peak-stratified & All-event shown transparently!)
    ax_h = fig.add_subplot(gs_r3[3])
    panel_tag(ax_h, "h", x=-0.26, y=1.06, fontsize=10.5)

    k_all = us_k[us_k["subset"] == "ALL_5States_Hygienic_JunSep"]
    k_pk = us_k[us_k["subset"].str.contains("Peak|JulSep", case=False, na=False)]
    k_path = us_k[us_k["subset"].str.contains("Pathogen", case=False, na=False)]
    rows_ec = []
    # Show BOTH Peak-stratified (Jul-Sep, n=201) and All-event (Jun-Sep, n=446) transparently!
    if len(k_pk):
        for feat, lbl, col in [
            ("Early Spring Advance (+1 SD)", "US kills (Peak Jul–Sep): Early spr.", "#D55E00"),
            ("Hobday 5d HW (+1 SD)", "US kills (Peak Jul–Sep): 5-d HW", "#56B4E9"),
        ]:
            sub_r = k_pk[k_pk["feature"] == feat]
            if len(sub_r):
                r = sub_r.iloc[0]
                ns_tag = " (n.s.)" if float(r["p"]) >= 0.05 else "*"
                rows_ec.append((lbl, float(r["or_val"]), float(r["or_lo"]), float(r["or_hi"]), col, f"OR={r['or_val']:.2f}{ns_tag}", "right"))
    for feat, lbl, col in [
        ("Early Spring Advance (+1 SD)", "US kills (All Jun–Sep): Early spr.", "#B8332A"),
        ("Cum Summer HW (+1 SD)", "US kills (All Jun–Sep): Cum. HW", "#E69F00"),
        ("Hobday 5d HW (+1 SD)", "US kills (All Jun–Sep): 5-d HW", "#0072B2"),
    ]:
        r = k_all[k_all["feature"] == feat].iloc[0]
        rows_ec.append((lbl, float(r["or_val"]), float(r["or_lo"]), float(r["or_hi"]), col, f"OR={r['or_val']:.2f}*", "right"))
    if len(k_path):
        r_p = k_path[k_path["feature"].str.contains("Early Spring", case=False, na=False)]
        if len(r_p):
            r = r_p.iloc[0]
            rows_ec.append(("Pathogen ctrl: Early spring", float(r["or_val"]), float(r["or_lo"]), float(r["or_hi"]), "#777777", f"OR={r['or_val']:.2f} (n.s.)", "right"))
    l1_bin = l1_s[l1_s["spec"] == "WithinLakeMonth_BinaryHW"]
    for feat, lbl, col in [
        ("water_hw_surf", "L1 H17 collapse: Water warm.", "#7E57C2"),
        ("hw5", "L1 H17 collapse: 5-d air HW", "#777777"),
    ]:
        r = l1_bin[l1_bin["feature"] == feat].iloc[0]
        rows_ec.append((lbl, float(r["or_val"]), float(r["or_lo"]), float(r["or_hi"]), col, f"OR={r['or_val']:.2f}", "right"))
    sw_s = sw_f[sw_f["feature"] == "jja_silent_anom_p3"].iloc[0]
    sw_h = sw_f[sw_f["feature"] == "jja_hw_excess_p3"].iloc[0]
    rows_ec.append(("Sweden CPUE: Chronic warm.", float(np.exp(sw_s["beta"])), float(np.exp(sw_s["lo"])), float(np.exp(sw_s["hi"])), "#D55E00", f"{100*(np.exp(sw_s['beta'])-1):+.0f}%**", "right"))
    rows_ec.append(("Sweden CPUE: Acute HW exc.", float(np.exp(sw_h["beta"])), float(np.exp(sw_h["lo"])), float(np.exp(sw_h["hi"])), "#0072B2", f"{100*(np.exp(sw_h['beta'])-1):+.0f}% (n.s.)", "right"))

    y_e = np.arange(len(rows_ec))[::-1]
    ax_h.axvline(1.0, color="#333333", lw=0.85, ls="--", zorder=1)
    for yi, (lbl, val, lo, hi, col, txt, _) in zip(y_e, rows_ec):
        ax_h.errorbar(val, yi, xerr=[[val - lo], [hi - val]], fmt="o", color=col, ecolor=col,
                      elinewidth=1.2, capsize=2.0, markersize=4.3, zorder=4)
        tx = max(hi + 0.035, 1.04) if val < 1.0 and hi < 1.02 else hi + 0.035
        ax_h.text(tx, yi, txt, va="center", ha="left", fontsize=5.1, fontweight="bold", color="#111111")
    ax_h.set_yticks(y_e)
    ax_h.set_yticklabels([r[0] for r in rows_ec], fontsize=5.4)
    ax_h.set_xlim(0.70, 2.28)
    ax_h.set_xlabel("Odds ratio / CPUE ratio (95% CI)", fontsize=6.9)
    ax_h.set_title("Ecological & fishery stakes (peak & all-event)", fontsize=7.1, fontweight="bold", loc="left", pad=5)

    save_pub_fig(fig, os.path.join(OUT_MAIN, "Main_Fig6_Global_Oxygen_SignFlip_Synthesis"))


if __name__ == "__main__":
    main()
