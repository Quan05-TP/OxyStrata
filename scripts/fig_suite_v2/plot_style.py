#!/usr/bin/env python3
"""Shared Nature Water visual theme, Cartopy map projections, colorblind-safe
colormaps, and publication-grade figure helpers for the 15-figure suite.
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


def apply_nature_rc(fig_w=11.0):
    """Apply Nature Water publication rcParams scaled to canvas width so embedded text at 6.55 in DOCX width is >= 6.0 pt."""
    mpl.rcdefaults()
    # Scale base font size linearly with figure width (at fig_w=11 in, scale=0.595 -> 10.5 pt becomes 6.25 pt in print!)
    sf = max(1.0, float(fig_w) / 6.55)
    base_pt = max(9.5, round(6.5 * sf, 1))
    tick_pt = max(9.0, round(6.1 * sf, 1))
    title_pt = max(10.5, round(7.3 * sf, 1))
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": base_pt,
        "axes.titlesize": title_pt,
        "axes.titleweight": "bold",
        "axes.labelsize": base_pt,
        "axes.labelweight": "normal",
        "axes.linewidth": 0.80,
        "axes.edgecolor": "#222222",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": tick_pt,
        "ytick.labelsize": tick_pt,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.4,
        "ytick.major.size": 3.4,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": tick_pt,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 350,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "mathtext.default": "regular",
    })


def panel_tag(ax, letter, x=-0.08, y=1.05, fontsize=None):
    fig_w = ax.figure.get_figwidth() if ax.figure is not None else 11.0
    fs = fontsize if fontsize is not None else max(12.0, round(8.5 * (fig_w / 6.55), 1))
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=fs, fontweight="bold", va="bottom", ha="left",
        color="#111111", clip_on=False,
    )


def enforce_print_font_floor(fig, docx_width_in=6.55, min_print_pt=5.8, ref_width_in=None):
    """Guarantee EVERY visible Text artist in `fig` renders >= `min_print_pt` when scaled to `docx_width_in` in Word."""
    fig_w = float(ref_width_in) if ref_width_in is not None else float(fig.get_figwidth())
    scale = docx_width_in / max(fig_w, 1e-6)
    min_mpl_pt = min_print_pt / scale
    # Trigger canvas draw first so Cartopy gridliners & dynamic ticks instantiate their Text objects!
    try:
        fig.canvas.draw()
    except Exception:
        pass
    raised = 0
    min_found = 999.0
    for txt in fig.findobj(mpl.text.Text):
        s = txt.get_text()
        if not s or not s.strip() or not txt.get_visible():
            continue
        cur = float(txt.get_fontsize())
        if cur < min_mpl_pt:
            txt.set_fontsize(min_mpl_pt)
            cur = min_mpl_pt
            raised += 1
        if cur < min_found:
            min_found = cur
    min_scaled = min_found * scale if min_found < 900.0 else min_print_pt
    return fig_w, scale, min_found, min_scaled, raised


def style_robinson_ax(ax, show_labels=True, label_size=None):
    fig_w = ax.figure.get_figwidth() if ax.figure is not None else 11.0
    lsz = label_size if label_size is not None else max(8.5, round(6.0 * (fig_w / 6.55), 1))
    ax.set_global()
    ax.set_facecolor("#FFFFFF")
    ax.add_feature(cfeature.LAND, facecolor="#EDEDED", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.45, edgecolor="#222222", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.25, edgecolor="#AAAAAA", zorder=1)
    ax.spines["geo"].set_linewidth(0.65)
    ax.spines["geo"].set_edgecolor("#333333")
    if show_labels:
        gl = ax.gridlines(
            draw_labels=True, linewidth=0.30, color="#CCCCCC", alpha=0.65, linestyle="--",
            xlocs=[-120, -60, 0, 60, 120], ylocs=[-60, -30, 0, 30, 60],
        )
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": lsz, "color": "#333333"}
        gl.ylabel_style = {"size": lsz, "color": "#333333"}
    else:
        ax.gridlines(draw_labels=False, linewidth=0.25, color="#DCDCDC", alpha=0.55, linestyle="--")


def style_polar_ax(ax, min_lat=30.0):
    ax.set_extent([-180, 180, min_lat, 90], crs=ccrs.PlateCarree())
    theta = np.linspace(0, 2 * np.pi, 120)
    center, radius = [0.5, 0.5], 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)
    ax.set_facecolor("#F6F8FA")
    ax.add_feature(cfeature.LAND, facecolor="#DFDFDF", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.45, edgecolor="#1F1F1F", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.25, edgecolor="#9E9E9E", zorder=1)
    ax.gridlines(linewidth=0.28, color="#BDBDBD", alpha=0.6, linestyle="--",
                 xlocs=[-180, -120, -60, 0, 60, 120], ylocs=[40, 60, 80])
    ax.spines["geo"].set_linewidth(0.65)
    ax.spines["geo"].set_edgecolor("#333333")


def style_regional_ax(ax, extent, states=False, show_labels=True, label_size=None):
    fig_w = ax.figure.get_figwidth() if ax.figure is not None else 11.0
    lsz = label_size if label_size is not None else max(8.5, round(6.0 * (fig_w / 6.55), 1))
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.set_facecolor("#FFFFFF")
    land_110 = cfeature.NaturalEarthFeature("physical", "land", "110m", facecolor="#EFEFEF", edgecolor="none")
    coast_110 = cfeature.NaturalEarthFeature("physical", "coastline", "110m", facecolor="none", edgecolor="#222222")
    bord_110 = cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "110m", facecolor="none", edgecolor="#888888")
    ax.add_feature(land_110, zorder=0)
    ax.add_feature(bord_110, linewidth=0.35, zorder=1)
    ax.add_feature(coast_110, linewidth=0.48, zorder=2)
    ax.spines["geo"].set_linewidth(0.65)
    ax.spines["geo"].set_edgecolor("#333333")
    if show_labels:
        gl = ax.gridlines(draw_labels=True, linewidth=0.28, color="#CCCCCC", alpha=0.6, linestyle="--")
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": lsz, "color": "#333333"}
        gl.ylabel_style = {"size": lsz, "color": "#333333"}


def save_pub_fig(fig, path_base, dpi=350, min_print_pt=5.8, docx_width_in=6.55):
    """Save PDF + PNG and iteratively guarantee TRUE tight-crop printed font size >= `min_print_pt` at `docx_width_in`."""
    import json
    from PIL import Image

    pdf_path = path_base + ".pdf"
    png_path = path_base + ".png"
    nom_w = float(fig.get_figwidth())
    ref_w = nom_w
    total_raised = 0
    target_pt = min_print_pt + 0.08  # Safety margin above 5.80 pt so rounding never dips below floor

    for _it in range(5):
        _, _, min_mpl, _, r_cnt = enforce_print_font_floor(
            fig, docx_width_in=docx_width_in, min_print_pt=target_pt, ref_width_in=ref_w
        )
        total_raised += r_cnt
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
        with Image.open(png_path) as im:
            w, h = im.size
        actual_w_in = float(w) / float(dpi)
        actual_scale = docx_width_in / max(actual_w_in, 1e-6)
        actual_min_printed = min_mpl * actual_scale
        if actual_min_printed >= min_print_pt:
            break
        # Expand reference width slightly beyond actual tight-crop width and re-enforce
        ref_w = actual_w_in * 1.015

    assert actual_min_printed >= min_print_pt - 1e-6, (
        f"Typography floor FAILED for {os.path.basename(png_path)}: "
        f"actual_min_printed={actual_min_printed:.3f} pt < {min_print_pt} pt (actual_w={actual_w_in:.2f} in)"
    )
    # Re-embed exact Nature Water 180 mm double-column physical width DPI metadata (preserving full px resolution)
    target_w_in = 180.0 / 25.4
    dpi_180mm = float(w) / target_w_in
    h_180mm = float(h) / dpi_180mm * 25.4
    with Image.open(png_path) as im:
        im.save(png_path, dpi=(dpi_180mm, dpi_180mm))
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    # Maintain deduplicated typography audit JSONL in BOTH data/ (tracked & hashed) and .v11_work/
    rec = {
        "file": os.path.basename(png_path),
        "nominal_fig_w_in": round(nom_w, 3),
        "actual_export_w_in": round(actual_w_in, 3),
        "docx_width_in": round(docx_width_in, 3),
        "actual_docx_scale": round(actual_scale, 4),
        "min_mpl_pt": round(min_mpl, 3),
        "actual_min_printed_pt": round(actual_min_printed, 3),
        "actual_min_printed_pt_180mm": round(min_mpl * (target_w_in / max(actual_w_in, 1e-6)), 3),
        "native_phys_mm": [180.0, round(h_180mm, 2)],
        "n_raised": int(total_raised),
        "px": [int(w), int(h)],
        "dpi": round(dpi_180mm, 2),
    }
    for audit_path in [
        os.path.join(DATA_DIR, "v6_fig_typography_audit.jsonl"),
        os.path.join(ROOT, ".v11_work", "v6_fig_typography_audit.jsonl"),
    ]:
        os.makedirs(os.path.dirname(audit_path), exist_ok=True)
        existing = {}
        if os.path.exists(audit_path):
            with open(audit_path, "r", encoding="utf-8") as rf:
                for line in rf:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                        if "file" in d:
                            existing[d["file"]] = d
                    except Exception:
                        pass
        existing[rec["file"]] = rec
        with open(audit_path, "w", encoding="utf-8") as af:
            for fn in sorted(existing.keys()):
                af.write(json.dumps(existing[fn]) + "\n")
    print(
        f"  [SAVED] {rec['file']} ({w}x{h}px, actual_w={actual_w_in:.2f}in -> actual_min_print={actual_min_printed:.2f}pt, raised={total_raised})",
        flush=True,
    )
