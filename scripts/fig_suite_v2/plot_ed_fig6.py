#!/usr/bin/env python3
"""Extended Data Figure 6: Phase 2B Zero-Per-Lake-Calibration Thermal-Ice Parity (K_hyp(A0)),
Per-Network Grouped LNO CV Diagnostics, and Full-Resolution Twin 3D Sign-Flip Surfaces.
"""
import os, sys, json
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (
    ROOT, DATA_DIR, OUT_ED, MODEL_COLORS,
    apply_nature_rc, panel_tag, save_pub_fig,
)


def main():
    apply_nature_rc()
    ti = pd.read_csv(os.path.join(DATA_DIR, "ng85_phase2b_zero_cal_thermal_ice.csv"))
    s2b = json.load(open(os.path.join(DATA_DIR, "ng85_phase2b_requal_report.json")))

    fig = plt.figure(figsize=(12.4, 9.2))
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.95, 1.15], hspace=0.28,
                           left=0.05, right=0.97, top=0.93, bottom=0.05)

    # ================= TOP ROW: 4 PHASE 2B PARITY & NETWORK CV PANELS (a, b, c, d) =================
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[0], wspace=0.30)

    gg_ti = ti[ti["model"] == "GeoGate_Oxy"]
    ss_ti = ti[ti["model"] == "Simstrat_AED2"]

    def parity_ax(ax, lt, obs_c, pred_c, lims, xlabel, ylabel, title):
        panel_tag(ax, lt, x=-0.20, y=1.06, fontsize=10.5)
        ax.plot(lims, lims, color="#222222", lw=0.85, ls="--", zorder=1)
        for dfm, mlbl, col, mk in [(gg_ti, "GeoGate-Oxy", MODEL_COLORS["GeoGate_Oxy"], "o"),
                                   (ss_ti, "Simstrat+AED2", MODEL_COLORS["Simstrat_AED2"], "^")]:
            sub = dfm.dropna(subset=[obs_c, pred_c])
            x, y = sub[obs_c].to_numpy(float), sub[pred_c].to_numpy(float)
            rmse = float(np.sqrt(np.mean((y - x) ** 2)))
            mae = float(np.mean(np.abs(y - x)))
            r = float(np.corrcoef(x, y)[0, 1])
            lbl_t = f"{mlbl}\n(RMSE={rmse:.2f}, r={r:.2f})" if "ice" not in obs_c else f"{mlbl}\n(MAE={mae:.1f}d, r={r:.2f})"
            ax.scatter(x, y, s=14, marker=mk, c=col, alpha=0.58, ec="white", lw=0.2, label=lbl_t, zorder=3)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel(xlabel, fontsize=6.7); ax.set_ylabel(ylabel, fontsize=6.7)
        ax.set_title(title, fontsize=7.2, fontweight="bold", loc="left", pad=4)
        ax.legend(loc="upper left", fontsize=5.1, handletextpad=0.25)

    # Find exact column names in ti cleanly
    c_obs_tb = "obs_t_bot" if "obs_t_bot" in ti.columns else [c for c in ti.columns if "obs" in c and "t_bot" in c][0]
    c_prd_tb = "pred_t_bot" if "pred_t_bot" in ti.columns else [c for c in ti.columns if "pred" in c and "t_bot" in c][0]
    c_obs_qh = "obs_qh" if "obs_qh" in ti.columns else [c for c in ti.columns if "obs" in c and "qh" in c][0]
    c_prd_qh = "pred_qh" if "pred_qh" in ti.columns else [c for c in ti.columns if "pred" in c and "qh" in c][0]
    c_obs_io = "obs_iceoff_doy" if "obs_iceoff_doy" in ti.columns else [c for c in ti.columns if "obs" in c and "ice" in c][0]
    c_prd_io = "pred_iceoff_doy" if "pred_iceoff_doy" in ti.columns else [c for c in ti.columns if "pred" in c and "ice" in c][0]

    parity_ax(fig.add_subplot(gs_top[0]), "a", c_obs_tb, c_prd_tb, (3, 18),
              "Observed $T_{bot}$ (°C)", "Simulated $T_{bot}$ (°C)", "Bottom temperature (n=247)")
    parity_ax(fig.add_subplot(gs_top[1]), "b", c_obs_qh, c_prd_qh, (0, 620),
              "Observed $Q_h$ (MJ m$^{-2}$)", "Simulated $Q_h$ (MJ m$^{-2}$)", "Deep heat $Q_h$ (n=247)")
    parity_ax(fig.add_subplot(gs_top[2]), "c", c_obs_io, c_prd_io, (65, 165),
              "Observed ice-off (DOY)", "Simulated ice-off (DOY)", "Ice-off phenology (n=262)")

    # Panel d: Per-network LNO CV O2-inventory MAE (GeoGate kd anchored vs Simstrat anchored vs AHOD baseline!)
    ax_d = fig.add_subplot(gs_top[3])
    panel_tag(ax_d, "d", x=-0.22, y=1.06, fontsize=10.5)
    pn = s2b["per_network_lno_breakdown"]
    nets = ["NTL_LTER_WI", "US_L1_Midwest", "Boreal_Europe_Finland"]
    net_lbls = ["NTL-LTER\n(WI, USA)", "US L1\nMidwest", "Finland\nSYKE"]
    xd = np.arange(3); bw = 0.25
    g_maes = [float(pn["SymMix_Oxy_kd"][n]["mae_anch_inv_vis"]) for n in nets]
    s_maes = [float(pn["Simstrat_AED2"][n]["mae_anch_inv_vis"]) for n in nets]
    a_maes = [float(pn["SymMix_Oxy_kd"][n]["mae_ahod_inv"]) for n in nets]
    ax_d.bar(xd - bw, g_maes, width=bw * 0.9, color=MODEL_COLORS["GeoGate_Oxy"], ec="#1A1A1A", lw=0.4, label="GeoGate anch.")
    ax_d.bar(xd,      s_maes, width=bw * 0.9, color=MODEL_COLORS["Simstrat_AED2"], ec="#1A1A1A", lw=0.4, label="Simstrat anch.")
    ax_d.bar(xd + bw, a_maes, width=bw * 0.9, color="#B0B0B0", ec="#1A1A1A", lw=0.4, label="AHOD baseline")
    for i in range(3):
        ax_d.text(xd[i] - bw, g_maes[i] + 0.6, f"{g_maes[i]:.1f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=MODEL_COLORS["GeoGate_Oxy"])
        ax_d.text(xd[i],      s_maes[i] + 0.6, f"{s_maes[i]:.1f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=MODEL_COLORS["Simstrat_AED2"])
        ax_d.text(xd[i] + bw, a_maes[i] + 0.6, f"{a_maes[i]:.1f}", ha="center", va="bottom", fontsize=5.1, color="#555555")
    ax_d.set_xticks(xd); ax_d.set_xticklabels(net_lbls, fontsize=6.0)
    ax_d.set_ylim(0, max(a_maes) * 1.25)
    ax_d.set_ylabel("LNO O$_2$-inv. MAE (g m$^{-2}$)", fontsize=6.7)
    ax_d.set_title("Per-network LNO O$_2$ skill", fontsize=7.2, fontweight="bold", loc="left", pad=4)
    ax_d.legend(loc="upper left", fontsize=5.2)

    # ================= BOTTOM ROW: FULL-SIZE TWIN 600-DPI 3D SIGN-FLIP SURFACES (e, f) =================
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.10)
    for ci, (lt, fn, ttl) in enumerate([
        ("e", "ng85_3d_signflip_geogate.png", "GeoGate-Oxy (783 lake × $F_{sed}$ pairs, 32-layer PDE)"),
        ("f", "ng85_3d_signflip_simstrat.png", "Simstrat+AED2 (783 lake × $F_{sed}$ pairs, $k$-$\\varepsilon$ PDE)"),
    ]):
        ax = fig.add_subplot(gs_bot[ci])
        panel_tag(ax, lt, x=0.01, y=1.02, fontsize=10.5)
        p_img = os.path.join(ROOT, "figures", "panels_3d", fn)
        if os.path.exists(p_img):
            im = np.asarray(Image.open(p_img))
            hi, wi = im.shape[:2]
            ax.imshow(im[int(0.16 * hi):int(0.995 * hi), int(0.02 * wi):int(0.99 * wi)])
        ax.axis("off")
        ax.set_title(ttl, fontsize=7.8, fontweight="bold", loc="center", pad=4)

    fig.suptitle("Extended Data Fig. 6 | Phase 2B Thermal–Ice Closure Parity, Per-Network LNO Skill & Twin 3D Sign-Flip Surfaces",
                 fontsize=9.1, fontweight="bold", y=0.985)
    save_pub_fig(fig, os.path.join(OUT_ED, "ED_Fig6_Phase2B_ThermalIce_CV_Twin3D"))


if __name__ == "__main__":
    main()
