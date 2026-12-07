"""Portable regeneration of 600-DPI 3D oxygen sign-flip surfaces & Origin CSV matrices from staged CSVs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG_3D = ROOT / "figures" / "panels_3d"
FIG_ORG = ROOT / "figures" / "origin_matrices"

PAL_BLUE = "#195D94"
PAL_SKY = "#83B9D9"
PAL_PEACH = "#F6B596"
PAL_RED = "#B22233"
PAL_INK = "#1C2B33"
PAL_MUTED = "#4B5D67"


def gaussian_kernel_surface(x_pts, y_pts, z_pts, xg, yg, sx=45.0, sy=20.0):
    X, Y = np.meshgrid(xg, yg)
    Z = np.zeros_like(X, dtype=float)
    for j in range(Y.shape[0]):
        for i in range(X.shape[1]):
            dx = (x_pts - X[j, i]) / sx
            dy = (y_pts - Y[j, i]) / sy
            w = np.exp(-0.5 * (dx * dx + dy * dy))
            w_sum = w.sum()
            if w_sum > 1e-12:
                idx = np.argsort(z_pts)
                zs = z_pts[idx]
                ws = w[idx] / w_sum
                cdf = np.cumsum(ws)
                Z[j, i] = float(np.interp(0.5, cdf, zs))
            else:
                Z[j, i] = np.nan
    return X, Y, Z


def main() -> None:
    FIG_3D.mkdir(parents=True, exist_ok=True)
    FIG_ORG.mkdir(parents=True, exist_ok=True)

    pd3 = pd.read_csv(DATA / "ng90_phase3_3model_paired_deltas_280lakes.csv")
    coh = pd.read_csv(DATA / "ng90_cohort_280lakes_global.csv")
    geo_ann = pd.read_csv(DATA / "ng90_phase3_geogate_280lakes_annual.csv")
    sim_ann = pd.read_csv(DATA / "ng90_phase3_simstrat_280lakes_annual.csv")

    ice_map = {}
    for mod, ann in [("GeoGate_Oxy", geo_ann), ("Simstrat_AED2", sim_ann)]:
        c40 = ann[(ann["scenario"] == "CTRL") & (ann["fsed_mmol"] == -40)]
        ice_map[mod] = c40.groupby("lake_id")["ice_days"].mean().to_dict()

    cmap_div = LinearSegmentedColormap.from_list("ng_div", [PAL_RED, PAL_PEACH, "#F7F5F2", PAL_SKY, PAL_BLUE], N=256)
    ice_grid = np.linspace(0, 260, 45)
    fsed_grid = np.linspace(15, 80, 35)

    n_lk = int(len(coh))
    n_pairs = n_lk * 3
    for mod, short_nm, title_nm in [
        ("Simstrat_AED2", "simstrat", f"Simstrat+AED2 (k-epsilon, {n_lk} lakes x 3 Fsed)"),
        ("GeoGate_Oxy", "geogate", f"GeoGate-Oxy (32-layer FV, {n_lk} lakes x 3 Fsed)"),
    ]:
        sub = pd3[(pd3["model"] == mod) & (pd3["scenario"] == "WINT_WARM_4C")].copy()
        sub["ice_ctrl"] = sub["lake_id"].map(ice_map[mod]).fillna(0.0)
        sub["fsed_abs"] = sub["fsed_mmol"].abs()
        sub = sub.dropna(subset=["d_ls_o2_inv_min", "d_spring_o2_inv_gm2"])

        X, Y, Z_net = gaussian_kernel_surface(sub["ice_ctrl"].values, sub["fsed_abs"].values, sub["d_ls_o2_inv_min"].values, ice_grid, fsed_grid)
        _, _, Z_sp = gaussian_kernel_surface(sub["ice_ctrl"].values, sub["fsed_abs"].values, sub["d_spring_o2_inv_gm2"].values, ice_grid, fsed_grid)

        pd.DataFrame(Z_net, index=np.round(fsed_grid, 2), columns=np.round(ice_grid, 2)).to_csv(
            FIG_ORG / f"ng85_matrix_3d_net_o2_signflip_{short_nm}.csv", index_label="Fsed_abs_mmol_m2_d"
        )
        pd.DataFrame(Z_sp, index=np.round(fsed_grid, 2), columns=np.round(ice_grid, 2)).to_csv(
            FIG_ORG / f"ng85_matrix_3d_spring_o2_gain_{short_nm}.csv", index_label="Fsed_abs_mmol_m2_d"
        )

        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans"]
        fig = plt.figure(figsize=(6.8, 4.9), dpi=600)
        ax = fig.add_subplot(111, projection="3d")
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        vmax = 2.5
        surf = ax.plot_surface(
            X, Y, Z_net, cmap=cmap_div, vmin=-vmax, vmax=vmax,
            rstride=1, cstride=1, linewidth=0.14, edgecolor=(0.2, 0.2, 0.2, 0.16), antialiased=True, alpha=0.95
        )
        z_floor = min(float(np.nanmin(Z_net)) - 1.0, -5.5)
        ax.contourf(X, Y, np.clip(Z_net, -vmax, vmax), zdir="z", offset=z_floor, levels=np.linspace(-vmax, vmax, 25), cmap=cmap_div, alpha=0.65)
        try:
            ax.contour(X, Y, Z_net, zdir="z", offset=z_floor, levels=[0.0], colors=[PAL_INK], linewidths=1.35, linestyles="--")
        except Exception:
            pass
        ax.plot_wireframe(X, Y, np.zeros_like(Z_net), rstride=6, cstride=6, color="#6C7A82", linewidth=0.35, linestyle=":", alpha=0.55)
        ax.set_zlim(z_floor, max(float(np.nanmax(Z_net)) + 1.2, 2.5))
        ax.set_xlabel("Baseline ice duration (d yr$^{-1}$)", fontsize=8.5, fontweight="bold", labelpad=6)
        ax.set_ylabel("|Fsed| (mmol O$_2$ m$^{-2}$ d$^{-1}$)", fontsize=8.5, fontweight="bold", labelpad=6)
        ax.set_zlabel("Net $\\Delta$O$_2$,min (g O$_2$ m$^{-2}$)", fontsize=8.5, fontweight="bold", labelpad=5)
        ax.tick_params(labelsize=7.5)
        ax.view_init(elev=25, azim=-128)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.grid(True, linestyle=":", linewidth=0.35, color="#CBD3D8")
        cbar = fig.colorbar(surf, ax=ax, shrink=0.58, aspect=16, pad=0.08, extend="both")
        cbar.set_label("Net $\\Delta$O$_2$,min (g O$_2$ m$^{-2}$)\n(blue = O$_2$ gain; red = loss)", fontsize=7.8, fontweight="bold")
        cbar.ax.tick_params(labelsize=7.3)
        fig.suptitle(title_nm, fontsize=10.0, fontweight="bold", color=PAL_INK, y=0.96)
        ax.set_title(f"Weighted-median surface over {n_pairs} lake x Fsed pairs (+4 C winter-spring); dashed = zero flip", fontsize=7.7, color=PAL_MUTED, pad=4)
        plt.subplots_adjust(left=0.02, right=0.94, top=0.88, bottom=0.05)
        fig.savefig(FIG_3D / f"ng85_3d_signflip_{short_nm}.png", dpi=600, facecolor="white")
        plt.close(fig)
    print("[OK] Regenerated twin 600-DPI 3D surfaces & Origin CSV matrices from staged CSVs.")


if __name__ == "__main__":
    main()
