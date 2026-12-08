#!/usr/bin/env python3
"""Shared Nature Geoscience / R. Iestyn Woolway visual theme, Cartopy map projections,
colormaps, and publication-grade figure helpers for the expanded 14-figure suite.
"""
import os
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA_DIR = os.path.join(ROOT, "data")
WORK_DATA = os.path.join(DATA_DIR, "fig_suite_assets") if os.path.isdir(os.path.join(DATA_DIR, "fig_suite_assets")) else os.path.join(ROOT, ".v11_work", "fig_suite_data")
OUT_MAIN = os.path.join(ROOT, "figures", "suite_v2", "main")
OUT_ED = os.path.join(ROOT, "figures", "suite_v2", "extended_data")
os.makedirs(OUT_MAIN, exist_ok=True)
os.makedirs(OUT_ED, exist_ok=True)

# Consistent palette across all 14 figures
REGIME_ORDER = [
    "Arctic_Subarctic_Short_Isolation",
    "High_Alpine_Long_Ice",
    "Temperate_Boreal_Seasonal_Ice",
    "Marginal_Ice_Warm_Monomictic",
]
REGIME_SHORT = {
    "Arctic_Subarctic_Short_Isolation": "Cold-Boreal & Arctic",
    "High_Alpine_Long_Ice": "High-Alpine",
    "Temperate_Boreal_Seasonal_Ice": "Temperate–Boreal",
    "Marginal_Ice_Warm_Monomictic": "Marginal-Ice / Warm-Mono.",
}
REGIME_TINY = {
    "Arctic_Subarctic_Short_Isolation": "Boreal–Arctic",
    "High_Alpine_Long_Ice": "Alpine",
    "Temperate_Boreal_Seasonal_Ice": "Temp–Bor",
    "Marginal_Ice_Warm_Monomictic": "Warm-Mono",
}
# Strict Okabe–Ito / Paul Tol colorblind-safe palette (ZERO red-green combinations!)
REGIME_COLORS = {
    "Arctic_Subarctic_Short_Isolation": "#0072B2",   # Okabe-Ito Blue
    "High_Alpine_Long_Ice": "#7E57C2",               # Colorblind-safe Purple
    "Temperate_Boreal_Seasonal_Ice": "#E69F00",      # Okabe-Ito Amber-Orange
    "Marginal_Ice_Warm_Monomictic": "#D55E00",       # Okabe-Ito Vermilion
}
MODEL_COLORS = {
    "GeoGate_Oxy": "#0072B2",        # Deep Blue
    "GeoGate-Oxy": "#0072B2",
    "Simstrat_AED2": "#56B4E9",      # Sky Blue (zero green!)
    "Simstrat+AED2": "#56B4E9",
    "GLM_v305": "#E69F00",           # Amber-Orange
    "GLM v3.05": "#E69F00",
    "Const_eta0": "#CC79A7",         # Reddish Purple
}

# Custom colormaps matching user reference figures 1-7
CMAP_TEMP = LinearSegmentedColormap.from_list(
    "ng_temp",
    ["#FFF5E4", "#FDD49E", "#FDBB84", "#FC8D59", "#E34A33", "#B30000", "#67000D"],
    N=256,
)
CMAP_DO = LinearSegmentedColormap.from_list(
    "ng_do",
    ["#081D58", "#18367A", "#225EA8", "#1D91C0", "#41B6C4", "#7FCDBB", "#C7E9B4", "#F4FAD2"],
    N=256,
)
CMAP_ABSERR_T = LinearSegmentedColormap.from_list(
    "ng_abserr_t",
    ["#2B4598", "#4D72C2", "#9EB9E6", "#EDF2FA", "#F5BFA5", "#DC664A", "#9E1B24"],
    N=256,
)
CMAP_ABSERR_DO = LinearSegmentedColormap.from_list(
    "ng_abserr_do",
    ["#2B4598", "#4D72C2", "#9EB9E6", "#F0EEF8", "#E6A0C4", "#C94382", "#880E4F"],
    N=256,
)
CMAP_DIV_O2 = LinearSegmentedColormap.from_list(
    "ng_div_o2",
    ["#8B1A1A", "#C93B32", "#EB8A75", "#F8DCD5", "#F7F7F7", "#D1E5F0", "#67A9CF", "#2166AC", "#08306B"],
    N=256,
)
CMAP_DIV_T = LinearSegmentedColormap.from_list(
    "ng_div_t",
    ["#08306B", "#2166AC", "#67A9CF", "#D1E5F0", "#F7F7F7", "#FDDBC7", "#EF8A62", "#B2182B", "#67001F"],
    N=256,
)
CMAP_ICE = LinearSegmentedColormap.from_list(
    "ng_ice",
    ["#08306B", "#16529A", "#2B7BBA", "#6BAED6", "#BDD7E7", "#EFF3FF"],
    N=256,
)


def apply_nature_rc():
    mpl.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "axes.labelweight": "normal",
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#222222",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 7.2,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 350,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "mathtext.default": "regular",
    })


def panel_tag(ax, letter, x=-0.09, y=1.06, fontsize=10.5):
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=fontsize, fontweight="bold", va="bottom", ha="left",
        color="#111111", clip_on=False,
    )


def style_robinson_ax(ax, show_labels=True, label_size=6.2):
    ax.set_global()
    ax.set_facecolor("#FFFFFF")
    ax.add_feature(cfeature.LAND, facecolor="#EDEDED", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.38, edgecolor="#222222", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.22, edgecolor="#AAAAAA", zorder=1)
    ax.spines["geo"].set_linewidth(0.55)
    ax.spines["geo"].set_edgecolor("#333333")
    if show_labels:
        gl = ax.gridlines(
            draw_labels=True, linewidth=0.28, color="#CCCCCC", alpha=0.65, linestyle="--",
            xlocs=[-120, -60, 0, 60, 120], ylocs=[-60, -30, 0, 30, 60],
        )
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": label_size, "color": "#444444"}
        gl.ylabel_style = {"size": label_size, "color": "#444444"}
    else:
        ax.gridlines(draw_labels=False, linewidth=0.22, color="#DCDCDC", alpha=0.55, linestyle="--")


def style_polar_ax(ax, min_lat=30.0):
    ax.set_extent([-180, 180, min_lat, 90], crs=ccrs.PlateCarree())
    theta = np.linspace(0, 2 * np.pi, 120)
    center, radius = [0.5, 0.5], 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)
    ax.set_facecolor("#F6F8FA")
    ax.add_feature(cfeature.LAND, facecolor="#DFDFDF", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.42, edgecolor="#1F1F1F", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.22, edgecolor="#9E9E9E", zorder=1)
    ax.gridlines(linewidth=0.25, color="#BDBDBD", alpha=0.6, linestyle="--",
                 xlocs=[-180, -120, -60, 0, 60, 120], ylocs=[40, 60, 80])
    ax.spines["geo"].set_linewidth(0.6)
    ax.spines["geo"].set_edgecolor("#333333")


def style_regional_ax(ax, extent, states=False, show_labels=True, label_size=6.2):
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.set_facecolor("#FFFFFF")
    land_110 = cfeature.NaturalEarthFeature("physical", "land", "110m", facecolor="#EFEFEF", edgecolor="none")
    coast_110 = cfeature.NaturalEarthFeature("physical", "coastline", "110m", facecolor="none", edgecolor="#222222")
    bord_110 = cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "110m", facecolor="none", edgecolor="#888888")
    ax.add_feature(land_110, zorder=0)
    ax.add_feature(bord_110, linewidth=0.32, zorder=1)
    ax.add_feature(coast_110, linewidth=0.45, zorder=2)
    ax.spines["geo"].set_linewidth(0.55)
    ax.spines["geo"].set_edgecolor("#333333")
    if show_labels:
        gl = ax.gridlines(draw_labels=True, linewidth=0.25, color="#CCCCCC", alpha=0.6, linestyle="--")
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": label_size, "color": "#444444"}
        gl.ylabel_style = {"size": label_size, "color": "#444444"}


def save_pub_fig(fig, path_base, dpi=350):
    pdf_path = path_base + ".pdf"
    png_path = path_base + ".png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    # Verify PNG integrity
    from PIL import Image
    im = Image.open(png_path)
    im.load()
    w, h = im.size
    print(f"  [SAVED] {os.path.basename(png_path)} ({w}x{h}px) & .pdf", flush=True)
