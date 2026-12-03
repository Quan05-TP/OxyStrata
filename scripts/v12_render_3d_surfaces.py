"""Render publication-grade 600-DPI 3D surface heatmaps (zero-watermark) matching the
OxyStrata diverging palette (#195D94 -> #83B9D9 -> #F7F5F2 -> #F6B596 -> #B22233)
and export clean Origin-ready 3D matrix CSVs."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PANEL_DIR = ROOT / "figures" / "panels_3d"
ORIGIN_DIR = ROOT / "figures" / "origin_matrices"
PANEL_DIR.mkdir(parents=True, exist_ok=True)
ORIGIN_DIR.mkdir(parents=True, exist_ok=True)

# Exact user-uploaded Nature palette (Image 1)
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
SEQ_WARM = LinearSegmentedColormap.from_list(
    "oxystrata_seq",
    [
        (0.00, "#195D94"),
        (0.22, "#83B9D9"),
        (0.42, "#E8E1D8"),
        (0.66, "#F0BB5B"),
        (0.84, "#F6B596"),
        (1.00, "#B22233"),
    ],
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.edgecolor": "#2B3A42",
    "axes.linewidth": 0.7,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})


def render_thermal_diode_3d():
    df = pd.read_csv(DATA / "v12_simstrat_3d_depth_time_carpet.csv")
    # Use 6 open-water deep lakes (icefree6) where Overturn vs Onset is unobscured by winter ice,
    # AND export all22 matrices for Origin as well!
    for cohort in ("all22", "icefree6"):
        for w in ("Overturn", "OpenMix", "Onset", "August"):
            sub = df[(df.cohort == cohort) & (df.window == w)]
            piv = sub.pivot(index="depth_frac", columns="lag_day", values="dt_mean_C")
            piv.to_csv(ORIGIN_DIR / f"matrix_3d_dt_{cohort}_{w}.csv")

    sub_ov = df[(df.cohort == "icefree6") & (df.window == "Overturn")].pivot(index="depth_frac", columns="lag_day", values="dt_mean_C")
    sub_on = df[(df.cohort == "icefree6") & (df.window == "Onset")].pivot(index="depth_frac", columns="lag_day", values="dt_mean_C")

    # True unclipped z-heights for honest surface geometry; disclose colour saturation at ±0.55 °C
    z_all = np.concatenate([sub_ov.to_numpy().ravel(), sub_on.to_numpy().ravel()])
    z_min_true, z_max_true = float(np.nanmin(z_all)), float(np.nanmax(z_all))
    cmax = 0.55
    cmin = -cmax

    for label, piv, fname in [
        ("Winter Overturn (6 open/thin-ice lakes, 2019)", sub_ov, "v12_3d_overturn_surface.png"),
        ("Spring Onset (6 open/thin-ice lakes, 2019)", sub_on, "v12_3d_onset_surface.png"),
    ]:
        z_vals = piv.index.to_numpy(dtype=float)     # 0 (surface) -> 1 (bottom)
        t_vals = piv.columns.to_numpy(dtype=float)   # 0 -> 180 days
        Zmat = piv.to_numpy(dtype=float)             # (25, 181)

        t_sub = t_vals[::2]
        Z_sub = Zmat[:, ::2]
        T, D = np.meshgrid(t_sub, z_vals)

        fig = plt.figure(figsize=(5.9, 4.5), dpi=600, facecolor="white")
        ax = fig.add_axes([0.04, 0.09, 0.72, 0.80], projection="3d", facecolor="white")
        ax.set_box_aspect((1.22, 1.0, 0.72))

        z_floor = min(z_min_true, -0.60) - 0.15
        z_ceil = max(z_max_true, 2.65) + 0.10

        ax.contourf(
            T, D, np.clip(Z_sub, cmin, cmax),
            zdir="z", offset=z_floor, levels=np.linspace(cmin, cmax, 21),
            cmap=DIV_CMAP, alpha=0.88, antialiased=True,
        )
        # Unclipped true surface height; colour scale saturates symmetrically at ±0.55 °C (disclosed on colorbar)
        surf = ax.plot_surface(
            T, D, Z_sub,
            cmap=DIV_CMAP, vmin=cmin, vmax=cmax,
            rstride=1, cstride=2, linewidth=0.18, edgecolor=(0.15, 0.20, 0.25, 0.28),
            antialiased=True, shade=True, alpha=0.96,
        )
        ax.plot_wireframe(
            np.array([[0, 180], [0, 180]]),
            np.array([[0, 0], [1, 1]]),
            np.zeros((2, 2)),
            color="#3A4750", linewidth=0.55, linestyle="--", alpha=0.45,
        )

        ax.set_xlim(0, 180)
        ax.set_ylim(1.0, 0.0)
        ax.set_zlim(z_floor, z_ceil)
        ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax.set_xlabel("Days after pulse end", labelpad=7, fontsize=9, fontweight="bold", color="#1A2B34")
        ax.set_ylabel("Normalized depth (z / zmax)", labelpad=7, fontsize=9, fontweight="bold", color="#1A2B34")
        ax.set_zlabel("Mean ΔT (°C, unclipped)", labelpad=6, fontsize=8.5, fontweight="bold", color="#1A2B34")
        ax.view_init(elev=25, azim=-52)

        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor((0.97, 0.965, 0.955, 0.55))
            pane.set_edgecolor((0.80, 0.82, 0.84, 0.75))
        ax.grid(True, linestyle=":", linewidth=0.45, color="#B8C2C8")

        fig.suptitle(label, x=0.44, y=0.965, fontsize=9.8, fontweight="bold", color="#18333A")
        cax = fig.add_axes([0.855, 0.22, 0.030, 0.56])
        cbar = fig.colorbar(surf, cax=cax, orientation="vertical", extend="both")
        cbar.set_label("ΔT (°C, color ±0.55)", fontsize=8.0, fontweight="bold", color="#1A2B34")
        cbar.ax.tick_params(labelsize=7.8)

        fig.savefig(PANEL_DIR / fname, dpi=600, facecolor="white")
        plt.close(fig)
        print(f"[3D OK] {fname} (unclipped z=[{z_min_true:.2f}, {z_max_true:.2f}], color=±{cmax:.2f})")


def render_gamma_anoxia_3d():
    """3D response surface: Optical Darkening (+Kd%) x Sediment Elasticity (gamma) x Median dAVD1."""
    df = pd.read_csv(DATA / "v11_gamma_star_22lakes_multidose.csv")
    # Median across all 22 lakes at each (kd_fraction, gamma) cell + add kd_fraction=0 baseline (0 change)
    med = df.groupby(["kd_fraction", "gamma"], as_index=False)[["d_avd1", "d_h17"]].median()
    zero_rows = pd.DataFrame([{"kd_fraction": 0.0, "gamma": g, "d_avd1": 0.0, "d_h17": 0.0} for g in sorted(med.gamma.unique())])
    med = pd.concat([zero_rows, med], ignore_index=True)

    piv_avd = med.pivot(index="kd_fraction", columns="gamma", values="d_avd1")
    piv_h17 = med.pivot(index="kd_fraction", columns="gamma", values="d_h17")
    piv_avd.to_csv(ORIGIN_DIR / "matrix_3d_kd_gamma_dAVD1.csv")
    piv_h17.to_csv(ORIGIN_DIR / "matrix_3d_kd_gamma_dH17.csv")

    kd_raw = piv_avd.index.to_numpy(dtype=float) * 100.0  # 0, 25, 50, 100 %
    gm_raw = piv_avd.columns.to_numpy(dtype=float)        # 0, 0.25, 0.50, 0.85, 1.38
    Z_avd = piv_avd.to_numpy(dtype=float)
    Z_h17 = piv_h17.to_numpy(dtype=float)

    # Smooth bilinear grid purely for surface display while overlaying the exact simulated nodes!
    f_avd = RegularGridInterpolator((kd_raw, gm_raw), Z_avd, method="linear")
    f_h17 = RegularGridInterpolator((kd_raw, gm_raw), Z_h17, method="linear")
    kd_f = np.linspace(0, 100, 41)
    gm_f = np.linspace(0, 1.38, 41)
    GM, KD = np.meshgrid(gm_f, kd_f)
    pts = np.stack([KD.ravel(), GM.ravel()], axis=-1)
    S_avd = f_avd(pts).reshape(KD.shape)
    S_h17 = f_h17(pts).reshape(KD.shape)

    # Plot 3D dH17 trade-off surface (positive blue cooling gain vs negative crimson hypoxia collapse!)
    fig = plt.figure(figsize=(6.1, 4.6), dpi=600, facecolor="white")
    ax = fig.add_axes([0.11, 0.11, 0.68, 0.77], projection="3d", facecolor="white")
    ax.set_box_aspect((1.18, 1.05, 0.72))

    lim_h = max(abs(float(S_h17.min())), abs(float(S_h17.max())))
    z_floor = -lim_h * 1.18
    # Flip palette: positive dH17 (refuge gain) = deep ocean blue (#195D94), negative dH17 (collapse) = crimson (#B22233)
    cmap_h17 = DIV_CMAP.reversed()

    ax.contourf(
        GM, KD, S_h17, zdir="z", offset=z_floor,
        levels=np.linspace(-lim_h, lim_h, 21), cmap=cmap_h17, alpha=0.86,
    )
    # Zero contour on the floor marking the exact critical elasticity boundary gamma*!
    ax.contour(GM, KD, S_h17, zdir="z", offset=z_floor, levels=[0.0], colors=["#18333A"], linewidths=1.4, linestyles="--")

    surf = ax.plot_surface(
        GM, KD, S_h17, cmap=cmap_h17, vmin=-lim_h, vmax=lim_h,
        rstride=1, cstride=1, linewidth=0.16, edgecolor=(0.2, 0.25, 0.3, 0.25),
        antialiased=True, shade=True, alpha=0.95,
    )
    # Overlay exact 20 simulated Simstrat median grid points!
    GM_r, KD_r = np.meshgrid(gm_raw, kd_raw)
    ax.scatter(GM_r.ravel(), KD_r.ravel(), Z_h17.ravel(), color="#18333A", s=16, depthshade=False, zorder=10)

    ax.set_xlim(0, 1.38)
    ax.set_ylim(0, 100)
    ax.set_zlim(z_floor, lim_h * 1.10)
    ax.set_xticks([0.0, 0.25, 0.50, 0.85, 1.38])
    ax.set_yticks([0, 25, 50, 100])
    ax.set_xlabel("Sediment-demand elasticity (γ)", labelpad=7, fontsize=8.8, fontweight="bold", color="#1A2B34")
    ax.set_ylabel("Optical darkening (+ΔKd %)", labelpad=7, fontsize=8.8, fontweight="bold", color="#1A2B34")
    ax.set_zlabel("Median ΔH17 (m)", labelpad=6, fontsize=8.8, fontweight="bold", color="#1A2B34")
    ax.view_init(elev=26, azim=-132)

    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((0.97, 0.965, 0.955, 0.55))
        pane.set_edgecolor((0.80, 0.82, 0.84, 0.75))
    ax.grid(True, linestyle=":", linewidth=0.45, color="#B8C2C8")

    fig.suptitle("3D Optical–Oxygen Trade-off (22-lake median, 15 doses + 0)", x=0.46, y=0.965, fontsize=9.6, fontweight="bold", color="#18333A")
    cax = fig.add_axes([0.855, 0.22, 0.030, 0.56])
    cbar = fig.colorbar(surf, cax=cax)
    cbar.set_label("ΔH17 (m)", fontsize=8.5, fontweight="bold", color="#1A2B34")
    cbar.ax.tick_params(labelsize=8)

    fig.savefig(PANEL_DIR / "v12_3d_gamma_h17_surface.png", dpi=600, facecolor="white")
    plt.close(fig)
    print(f"[3D OK] v12_3d_gamma_h17_surface.png (lim_h={lim_h:.2f} m)")


if __name__ == "__main__":
    render_thermal_diode_3d()
    render_gamma_anoxia_3d()
