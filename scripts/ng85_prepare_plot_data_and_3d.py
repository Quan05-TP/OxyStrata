#!/usr/bin/env python3
"""Prepare clean NG85 publication datasets (Phase 1 + Phase 2A/2B + Phase 3 150-lake 3-model matrix),
recover exact matched CTRL (Fsed=-40) 2019 daily trajectories for all 5 focal lakes on GPU,
and render 600-DPI 3D surface heatmaps + Origin-ready CSV matrices in the exact 6-color palette."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import Rbf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(r"d:\Gemini project\nature_sod_manuscript")
DATA = ROOT / "data"
P1 = ROOT / ".v11_work/phase1_gate1_v2"
P2 = ROOT / ".v11_work/phase2_gate2"
P3 = ROOT / ".v11_work/phase3_gate3"
PANEL_DIR = ROOT / "figures/panels_3d"
ORIGIN_DIR = ROOT / "figures/origin_matrices"
PANEL_DIR.mkdir(parents=True, exist_ok=True)
ORIGIN_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P2))
import symmix_oxy_core as so

DIV_CMAP = LinearSegmentedColormap.from_list(
    "oxystrata_div",
    [
        (0.00, "#195D94"),
        (0.26, "#83B9D9"),
        (0.50, "#F7F5F2"),
        (0.74, "#F6B596"),
        (1.00, "#B22233"),
    ],
)
# Reversed diverging map so O2 LOSS = crimson (#B22233) and O2 GAIN = deep blue (#195D94)!
O2_DIV_CMAP = LinearSegmentedColormap.from_list(
    "oxystrata_o2_div",
    [
        (0.00, "#B22233"),
        (0.26, "#F6B596"),
        (0.50, "#F7F5F2"),
        (0.74, "#83B9D9"),
        (1.00, "#195D94"),
    ],
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#1C2B33",
    "axes.linewidth": 0.7,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})


def stage_clean_data():
    copies = [
        (P1 / "events_master_ng85_v2.csv", DATA / "ng85_phase1_events_master.csv"),
        (P1 / "phase1_audit_report_v2.json", DATA / "ng85_phase1_audit_report.json"),
        (P1 / "phase1_perlake_signflip_spectrum_v2.csv", DATA / "ng85_phase1_perlake_signflip.csv"),
        (P2 / "phase2a_3model_shared_storms.csv", DATA / "ng85_phase2a_3model_storms.csv"),
        (P2 / "phase2a_3model_shared_storms_summary.json", DATA / "ng85_phase2a_3model_storms_summary.json"),
        (P2 / "phase2a_wind_storm_summary.json", DATA / "ng85_phase2a_wind_storm_summary.json"),
        (P2 / "phase2b_v3_requalification_report.json", DATA / "ng85_phase2b_requal_report.json"),
        (P2 / "phase2b_v3_symmix_gamma0_lno.csv", DATA / "ng85_phase2b_symmix_gamma0_lno.csv"),
        (P2 / "phase2b_v3_symmix_kd_lno.csv", DATA / "ng85_phase2b_symmix_kd_lno.csv"),
        (P2 / "phase2b_v3_symmix_kd_lolo.csv", DATA / "ng85_phase2b_symmix_kd_lolo.csv"),
        (P2 / "phase2b_v3_symmix_kd_loyo.csv", DATA / "ng85_phase2b_symmix_kd_loyo.csv"),
        (P2 / "phase2b_v3_simstrat_lno.csv", DATA / "ng85_phase2b_simstrat_lno.csv"),
        (P2 / "phase2b_v3_simstrat_lolo.csv", DATA / "ng85_phase2b_simstrat_lolo.csv"),
        (P2 / "phase2b_v3_simstrat_loyo.csv", DATA / "ng85_phase2b_simstrat_loyo.csv"),
        (P2 / "test_symmix_oxy_unit_rtx4060.json", DATA / "ng85_unit_test_rtx4060.json"),
        (P2 / "test_symmix_oxy_unit_rtx5090.json", DATA / "ng85_unit_test_rtx5090.json"),
        (P2 / "pilot_5lakes_3model_summary.json", DATA / "ng85_pilot_5lakes_3model_summary.json"),
        (P3 / "cohort_150lakes_ng85.csv", DATA / "ng85_phase3_cohort_150lakes.csv"),
        (P3 / "phase3_3model_paired_deltas_150lakes.csv", DATA / "ng85_phase3_3model_paired_deltas.csv"),
        (P3 / "phase3_3model_synthesis_report.json", DATA / "ng85_phase3_3model_synthesis_report.json"),
        (P3 / "phase3_symmix_oxy_closure.json", DATA / "ng85_phase3_symmix_closure.json"),
        (P3 / "phase3_symmix_oxy_150lakes_annual.csv", DATA / "ng85_phase3_symmix_annual.csv"),
        (P3 / "phase3_simstrat_aed2_150lakes_annual.csv", DATA / "ng85_phase3_simstrat_annual.csv"),
        (P3 / "phase3_glm_150lakes_annual.csv", DATA / "ng85_phase3_glm_annual.csv"),
    ]
    for src, dst in copies:
        assert src.exists(), f"Missing source: {src}"
        shutil.copy2(src, dst)
    print(f"[STAGE OK] Copied {len(copies)} verified NG85 datasets into data/")

    # Build Phase-1 16 physical lakes GIS table + 5 HF buoy lakes GIS table for ArcPy WGS84 shapefiles
    ev = pd.read_csv(P1 / "events_master_ng85_v2.csv")
    tb = ev[(ev["network_role"] == "temperate_boreal_primary") & ev["tier_spring_summer_o2_inv"]]
    p1_gis = tb.groupby(["physical_lake_id", "network"], as_index=False).agg(
        lat=("lat", "mean"), lon=("lon", "mean"), n_years=("year", "nunique"), zmax_m=("z_station_m", "max")
    )
    p1_gis.to_csv(DATA / "ng85_phase1_16lakes_gis.csv", index=False)

    # 5 HF buoy lakes from Phase 2A bundle
    b2a = json.loads((P2 / "audit_provenance/phase2a_219storms_bundle.json").read_text(encoding="utf-8"))
    b_rows = {}
    for it in b2a:
        b_rows[it["lake_code"]] = {"lake_code": it["lake_code"], "lat": it["lat"], "lon": it["lon"], "H": it["H"]}
    pd.DataFrame(list(b_rows.values())).to_csv(DATA / "ng85_phase2a_5buoys_gis.csv", index=False)


def recover_focal_ctrl_minus40():
    """Recover exact matched CTRL (Fsed=-40) 2019 daily trajectories for all 5 focal lakes (+ exact parity check!)."""
    coh = pd.read_csv(P3 / "cohort_150lakes_ng85.csv")
    wz = np.load(P3 / "phase3_weather_150lakes_2014_2023.npz", allow_pickle=True)
    dates = pd.to_datetime(wz["dates"])
    doy_f = dates.day_of_year.to_numpy(float)
    yrs = dates.year.to_numpy()
    y2019_idx = np.flatnonzero(yrs == 2019)

    existing = pd.read_csv(P3 / "phase3_symmix_oxy_focal_daily.csv")
    focal_ids = sorted(existing["lake_id"].unique().tolist())
    pidx = [int(coh.index[coh["lake_id"] == lid][0]) for lid in focal_ids]

    def compute_rlds(lat, t, sw, rh, d):
        lr = np.radians(lat); dec = np.radians(23.45 * np.sin(2.0 * np.pi * (284.0 + d) / 365.0))
        ws = np.arccos(np.clip(-np.tan(lr) * np.tan(dec), -1.0, 1.0))
        I0 = 1361.0 * (1.0 + 0.033 * np.cos(2.0 * np.pi * d / 365.0)) / np.pi * (ws * np.sin(lr) * np.sin(dec) + np.cos(lr) * np.cos(dec) * np.sin(ws))
        cld = np.clip(1.12 - sw / np.maximum(0.75 * I0, 10.0), 0.10, 0.90)
        ea = (rh / 100.0) * 6.112 * np.exp(17.67 * t / (t + 243.5)); tk = t + 273.15
        return np.clip(1.24 * (ea / tk) ** (1.0 / 7.0) * (1.0 - cld) + cld, 0.5, 1.0) * 5.670374e-8 * tk ** 4

    def vol_d(z0, z1, H, Hb):
        p = max(H / Hb - 1.0, 0.0)
        r0 = np.clip(1.0 - np.clip(z0, 0.0, H) / H, 0.0, 1.0)
        r1 = np.clip(1.0 - np.clip(z1, 0.0, H) / H, 0.0, 1.0)
        return (H / (p + 1.0)) * (r0 ** (p + 1.0) - r1 ** (p + 1.0))

    sub = coh.iloc[pidx].reset_index(drop=True)
    B = len(sub)
    tas = wz["tas"][:, pidx].astype(float); wnd = wz["wind"][:, pidx].astype(float)
    sw = wz["sw"][:, pidx].astype(float); rh = wz["rh"][:, pidx].astype(float)
    lw = np.column_stack([compute_rlds(sub["lat"].iloc[j], tas[:, j], sw[:, j], rh[:, j], doy_f) for j in range(B)])
    pk = 101.325 * (1.0 - 2.25577e-5 * np.maximum(sub["elev_m"].to_numpy(float), 0.0)) ** 5.25588
    t0_v = np.where(sub["t_wint_C"].to_numpy(float) > 1.0, np.clip(sub["t_ann_C"].to_numpy(float), 4.0, 24.0), 3.5)

    g = so.make_geometry(sub["H"].to_numpy(float), sub["Hbar"].to_numpy(float), sub["A0_km2"].to_numpy(float) * 1e6, n=32, device="cuda")
    s0 = so.make_initial_state(g, T0=t0_v, S0=0.0, O2_0=11.5, T_sed0=t0_v + 0.5, ice0=0.0, snow0=0.0)
    oxy = dict(f_sed20=1.28, r_w20=0.02, p_max20=0.0, k_hyp=5e-7, sed_active=True, reaer_scale=1.0, wind_scale=1.0)
    f = dict(tas=tas, sfcwind=wnd, rsds=sw, rlds=lw, hurs=rh, pr=np.zeros_like(tas), ps_elev_kPa=np.repeat(pk[None, :], len(dates), axis=0))
    res = so.rollout_daily(g, s0, f, sub["kd_m1"].to_numpy(float), oxy_params=oxy, eta_spec="symmix_frozen", substeps=48, record_profiles=True)

    z_all = g["z"].cpu().numpy(); edges_all = g["edges"].cpu().numpy()
    add_rows = []
    for j in range(B):
        H, Hb, zr = float(sub["H"].iloc[j]), float(sub["Hbar"].iloc[j]), float(sub["zref_common_m"].iloc[j])
        zr_eff = zr if zr < H - 1e-6 else 0.5 * H
        va_hyp = vol_d(np.maximum(edges_all[j][:-1], zr_eff), np.maximum(edges_all[j][1:], zr_eff), H, Hb)
        bot_m = z_all[j] >= max(z_all[j][-1] - 2.0, 0.78 * z_all[j][-1])
        for k in y2019_idx:
            add_rows.append({
                "lake_id": str(sub["lake_id"].iloc[j]), "lake_name": str(sub["lake_name"].iloc[j]),
                "regime": str(sub["regime"].iloc[j]), "scenario": "CTRL", "fsed_mmol": -40.0,
                "date": str(dates[k].date()), "doy": int(doy_f[k]),
                "ice_m": round(float(res["ice_m"][k, j]), 4),
                "t_surf": round(float(res["T_prof"][k, j, 0]), 3),
                "t_bot": round(float(np.mean(res["T_prof"][k, j, bot_m])), 3),
                "do_surf": round(float(res["O_prof"][k, j, 0]), 3),
                "do_bot": round(float(np.mean(res["O_prof"][k, j, bot_m])), 3),
                "o2_inv_gm2": round(float(np.sum(res["O_prof"][k, j, :] * va_hyp)), 3),
            })
    full = pd.concat([existing, pd.DataFrame(add_rows)], ignore_index=True)
    # Parity verify against production phase3_symmix_oxy_150lakes_annual.csv (2019 CTRL -40)!
    ann = pd.read_csv(P3 / "phase3_symmix_oxy_150lakes_annual.csv")
    for lid in focal_ids:
        a19 = ann[(ann["lake_id"] == lid) & (ann["scenario"] == "CTRL") & (ann["fsed_mmol"] == -40.0) & (ann["year"] == 2019)].iloc[0]
        f19 = full[(full["lake_id"] == lid) & (full["scenario"] == "CTRL") & (full["fsed_mmol"] == -40.0)]
        ls_m = (f19["date"] >= "2019-07-15") & (f19["date"] <= "2019-09-15")
        diff_inv = abs(float(f19.loc[ls_m, "o2_inv_gm2"].min()) - float(a19["ls_o2_inv_min"]))
        assert diff_inv < 0.01, f"Focal CTRL -40 parity mismatch on {lid}: {diff_inv}"
    full.to_csv(DATA / "ng85_phase3_focal_daily_complete.csv", index=False)
    print(f"[FOCAL DAILY OK] Recovered CTRL (-40) for {B} focal lakes (parity < 0.01 g/m2); saved {len(full)} rows!")


def build_stratification_diode_table():
    """Build exact 150-lake stratification deltaT vs SUMMER_HW5_6C bottom-DO response table (proves diode!)."""
    da = pd.read_csv(P3 / "phase3_3model_paired_deltas_150lakes.csv")
    rows = []
    for mod in ("SymMix_Oxy", "Simstrat_AED2"):
        sub = da[(da["model"] == mod) & (da["scenario"] == "SUMMER_HW5_6C") & (da["fsed_mmol"] == -40.0)].copy()
        sub["ctrl_dt_strat_C"] = sub["ctrl_ls_t_surf"] - sub["ctrl_ls_t_bot"]
        sub["exceeds_015_hw10"] = sub["d_hw10_do_bot"].abs() > 0.15
        sub["exceeds_015_lsmin"] = sub["d_ls_do_bot_min"].abs() > 0.15
        rows.append(sub[[
            "model", "lake_id", "regime", "lat", "H", "A0_km2", "ctrl_ice_days",
            "ctrl_ls_t_surf", "ctrl_ls_t_bot", "ctrl_dt_strat_C",
            "d_hw10_t_surf", "d_hw10_t_bot", "d_hw10_do_bot", "d_ls_do_bot_min",
            "d_hw10_z_t17", "d_hw10_h17_oxy", "exceeds_015_hw10", "exceeds_015_lsmin"
        ]])
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(DATA / "ng85_phase3_stratification_diode.csv", index=False)
    sim = out[out["model"] == "Simstrat_AED2"]
    print(f"[DIODE TABLE OK] Simstrat |d_hw10_do|>0.15 (n={int(sim['exceeds_015_hw10'].sum())}): med dT_strat={sim.loc[sim['exceeds_015_hw10'],'ctrl_dt_strat_C'].median():.2f} C vs rest={sim.loc[~sim['exceeds_015_hw10'],'ctrl_dt_strat_C'].median():.2f} C")


def render_3d_signflip_surfaces():
    """Render 600-DPI 3D surface heatmaps of Two-Stage Ventilation-Demand Sign Flip (Real 150-lake x 3-Fsed data!)
    and export clean Origin-ready 3D CSV matrices."""
    da = pd.read_csv(P3 / "phase3_3model_paired_deltas_150lakes.csv")

    ice_grid = np.linspace(0.0, 250.0, 51)     # Baseline ice-cover duration (days/yr)
    fsed_grid = np.linspace(15.0, 80.0, 41)    # Imposed benthic O2 demand |Fsed| (mmol m^-2 d^-1)
    XI, YF = np.meshgrid(ice_grid, fsed_grid)

    for mod, tag, title_txt in [
        ("Simstrat_AED2", "simstrat", "Simstrat+AED2 (k-ε, 150 lakes × 3 Fsed)"),
        ("SymMix_Oxy", "symmix", "SymMix-Oxy (32-layer FV, 150 lakes × 3 Fsed)"),
    ]:
        sub = da[(da["model"] == mod) & (da["scenario"] == "WINT_WARM_4C")].copy()
        sub["fsed_abs"] = sub["fsed_mmol"].abs()
        sub = sub[["ctrl_ice_days", "fsed_abs", "d_ls_o2_inv_min", "d_spring_o2_inv_gm2"]].dropna()

        # Non-parametric Gaussian-weighted local median/Nadaraya-Watson smoother strictly over the 450 real points!
        x_pt = sub["ctrl_ice_days"].to_numpy(float)
        y_pt = sub["fsed_abs"].to_numpy(float)
        z_net = sub["d_ls_o2_inv_min"].to_numpy(float)
        z_sp = sub["d_spring_o2_inv_gm2"].to_numpy(float)

        def smooth_surface(z_vals, bw_x=28.0, bw_y=16.0):
            Z = np.empty_like(XI)
            for i in range(XI.shape[0]):
                for j in range(XI.shape[1]):
                    dx = (x_pt - XI[i, j]) / bw_x
                    dy = (y_pt - YF[i, j]) / bw_y
                    w = np.exp(-0.5 * (dx * dx + dy * dy))
                    # Weighted trimmed/Huberized mean (robust to deep-lake outliers like Taupo 160m!)
                    ord_i = np.argsort(z_vals)
                    zs, ws = z_vals[ord_i], w[ord_i]
                    cw = np.cumsum(ws) / max(np.sum(ws), 1e-12)
                    # Weighted median at 0.50!
                    k50 = int(np.searchsorted(cw, 0.50))
                    Z[i, j] = float(zs[min(k50, len(zs) - 1)])
            return Z

        Z_net = smooth_surface(z_net, bw_x=26.0, bw_y=16.0)
        Z_sp = smooth_surface(z_sp, bw_x=26.0, bw_y=16.0)

        # Export clean Origin-ready 3D matrices!
        pd.DataFrame(Z_net, index=np.round(fsed_grid, 2), columns=np.round(ice_grid, 1)).to_csv(
            ORIGIN_DIR / f"ng85_matrix_3d_net_o2_signflip_{tag}.csv"
        )
        pd.DataFrame(Z_sp, index=np.round(fsed_grid, 2), columns=np.round(ice_grid, 1)).to_csv(
            ORIGIN_DIR / f"ng85_matrix_3d_spring_o2_gain_{tag}.csv"
        )

        # Render 600-DPI publication 3D surface for Net Late-Summer O2 Sign Flip
        cmax = 6.0 if tag == "simstrat" else 6.0
        cmin = -cmax
        z_floor = float(min(np.min(Z_net), -6.5)) - 1.2
        z_ceil = float(max(np.max(Z_net), 2.5)) + 0.8

        fig = plt.figure(figsize=(6.2, 4.7), dpi=600, facecolor="white")
        ax = fig.add_axes([0.04, 0.08, 0.72, 0.82], projection="3d", facecolor="white")
        ax.set_box_aspect((1.25, 1.0, 0.72))

        ax.contourf(
            XI, YF, np.clip(Z_net, cmin, cmax),
            zdir="z", offset=z_floor, levels=np.linspace(cmin, cmax, 25),
            cmap=O2_DIV_CMAP, alpha=0.90, antialiased=True,
        )
        # Zero-crossing sign-flip contour highlighted on floor!
        ax.contour(
            XI, YF, Z_net, zdir="z", offset=z_floor + 0.02, levels=[0.0],
            colors=["#1C2B33"], linewidths=1.35, linestyles=["--"],
        )
        surf = ax.plot_surface(
            XI, YF, Z_net,
            cmap=O2_DIV_CMAP, vmin=cmin, vmax=cmax,
            rstride=1, cstride=1, linewidth=0.14, edgecolor=(0.12, 0.18, 0.22, 0.22),
            antialiased=True, shade=True, alpha=0.95,
        )
        # Zero plane wireframe
        ax.plot_wireframe(
            np.array([[0, 250], [0, 250]]),
            np.array([[15, 15], [80, 80]]),
            np.zeros((2, 2)),
            color="#1C2B33", linewidth=0.65, linestyle=":", alpha=0.55,
        )
        ax.set_xlim(0, 250)
        ax.set_ylim(15, 80)
        ax.set_zlim(z_floor, z_ceil)
        ax.set_xticks([0, 50, 100, 150, 200, 250])
        ax.set_yticks([15, 30, 45, 60, 80])
        ax.set_xlabel("Baseline ice duration (d yr⁻¹)", labelpad=7, fontsize=9, fontweight="bold", color="#1C2B33")
        ax.set_ylabel("|Fsed| (mmol O₂ m⁻² d⁻¹)", labelpad=7, fontsize=9, fontweight="bold", color="#1C2B33")
        ax.set_zlabel("Net ΔO₂,min (g O₂ m⁻²)", labelpad=6, fontsize=8.5, fontweight="bold", color="#1C2B33")
        ax.view_init(elev=24, azim=-128)
        ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
        ax.grid(True, linestyle=":", linewidth=0.45, color="#B8C4CC")

        cax = fig.add_axes([0.81, 0.20, 0.032, 0.56])
        cb = fig.colorbar(surf, cax=cax, extend="both")
        cb.set_label("Net ΔO₂,min (g O₂ m⁻²)\n(blue = O₂ gain; red = loss)", fontsize=8.2, fontweight="bold", color="#1C2B33")
        cb.ax.tick_params(labelsize=8)
        fig.text(0.42, 0.945, title_txt, ha="center", va="top", fontsize=9.8, fontweight="bold", color="#1C2B33")
        fig.text(0.42, 0.905, "Weighted-median surface over 450 lake×Fsed pairs (+4 °C winter–spring); dashed = ΔO₂=0 flip",
                 ha="center", va="top", fontsize=7.6, color="#4B5D67")
        out_png = PANEL_DIR / f"ng85_3d_signflip_{tag}.png"
        fig.savefig(out_png, dpi=600, facecolor="white")
        plt.close(fig)
        print(f"[3D OK] {out_png.name} (Z_net range [{np.min(Z_net):.2f}, {np.max(Z_net):.2f}] g/m2)")


if __name__ == "__main__":
    stage_clean_data()
    recover_focal_ctrl_minus40()
    build_stratification_diode_table()
    render_3d_signflip_surfaces()
