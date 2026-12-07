"""Assemble the clean, path-neutral anonymous peer-review bundle matching the 4-figure double-blind submission."""
from pathlib import Path
import ast
import hashlib
import re
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".v11_work"
DEST = WORK / "anonymous_reviewer_bundle"

TOP_SCRIPTS = (
    "ng85_arcpy_wgs84_maps.py",
    "ng85_export_tex_values.py",
    "ng85_verify_from_csv.py",
    "ng85_render_3d_from_csv.py",
    "build_manuscripts.py",
    "v12_plot_common.R",
    *(f"plot_ng85_fig{i}.R" for i in range(1, 5)),
)

CORE_SCRIPTS = (
    "symmix_oxy_core.py",
    "test_symmix_oxy_unit.py",
    "02_build_phase1_events_master_v2.py",
    "03_phase2a_wind_storm_falsification.py",
    "03b_phase2a_glm_shared_storms.py",
    "04_phase2b_coupled_do_falsification.py",
    "05a_sample_280lakes_hydrolakes.py",
    "05b_fetch_280lakes_native_weather.py",
    "05c_audit_freshwater_and_countries.py",
    "05d_audit_geometry_and_freshwater_v2.py",
    "05e_audit_final_whole_basin_261.py",
    "06a_phase3_geogate_280lakes.py",
    "06b_phase3_simstrat_280lakes.py",
    "06c_phase3_glm_280lakes.py",
    "07_phase3_3model_synthesis_280.py",
)

ECO_DATA = ("v11_l1_strata.csv", "v11_us_kills.csv", "v11_sweden_fe.csv")


def neutralize_text(s: str) -> str:
    # Scrub ALL author/repo/project identifiers and host-specific absolute paths while keeping valid Python/R syntax
    s = re.sub(r"Quan05[^\s\"']*", "anonymous", s, flags=re.I)
    s = re.sub(r"OxyStrata", "LakeStudy", s, flags=re.I)
    s = re.sub(r"Global Lake Climate Refugia[^\n\"']*", "Anonymous contributors", s)
    s = re.sub(r"[dD]:[/\\]+Gemini project[/\\]+nature_sod_manuscript", "./", s)
    s = re.sub(r"[dD]:[/\\]+Gemini project", "./external_inputs", s)
    s = re.sub(r"/root/autodl-tmp/[^\s\"']*", "./external_inputs", s)
    s = re.sub(r"/root/autodl-tmp", "./external_inputs", s)
    s = re.sub(r"[cC]:[/\\]+Users[/\\]+35051[^\s\"']*", "./local_env", s)
    return s


def stage(folder: Path) -> dict:
    for sub in (
        "tex",
        "scripts",
        "scripts/ng85_core",
        "data",
        "figures",
        "figures/panels_3d",
        "figures/origin_matrices",
        "v12_gis_wgs84",
    ):
        (folder / sub).mkdir(parents=True, exist_ok=True)

    def copy(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    rep_txt = neutralize_text((ROOT / "reproduce.py").read_text(encoding="utf-8"))
    ast.parse(rep_txt, filename="reproduce.py")
    (folder / "reproduce.py").write_text(rep_txt, encoding="utf-8")

    for name in TOP_SCRIPTS:
        src = ROOT / "scripts" / name
        out_txt = neutralize_text(src.read_text(encoding="utf-8"))
        if name.endswith(".py"):
            ast.parse(out_txt, filename=name)
        (folder / "scripts" / name).write_text(out_txt, encoding="utf-8")

    for name in CORE_SCRIPTS:
        src = ROOT / "scripts" / "ng85_core" / name
        out_txt = neutralize_text(src.read_text(encoding="utf-8"))
        ast.parse(out_txt, filename=name)
        (folder / "scripts" / "ng85_core" / name).write_text(out_txt, encoding="utf-8")

    probe_dir = ROOT / "scripts" / "probe_repair"
    if probe_dir.is_dir():
        (folder / "scripts" / "probe_repair").mkdir(parents=True, exist_ok=True)
        for src in sorted(probe_dir.glob("*.py")):
            out_txt = neutralize_text(src.read_text(encoding="utf-8"))
            ast.parse(out_txt, filename=src.name)
            (folder / "scripts" / "probe_repair" / src.name).write_text(out_txt, encoding="utf-8")

    data = ROOT / "data"
    for pat in ("ng85_*.csv", "ng85_*.json", "ng90_*.csv", "ng90_*.json"):
        for src in sorted(data.glob(pat)):
            # Exclude obsolete 150-lake Phase 3 files from anonymous 280-lake submission bundle
            if "150lakes" in src.name or src.name in ("ng85_phase3_symmix_annual.csv", "ng85_phase3_simstrat_annual.csv", "ng85_phase3_glm_annual.csv", "ng85_phase3_3model_paired_deltas.csv", "ng85_phase3_3model_synthesis_report.json", "ng85_phase3_stratification_diode.csv", "ng85_phase3_focal_daily_complete.csv", "ng85_phase3_symmix_closure.json"):
                continue
            copy(src, folder / "data" / src.name)
    for name in ECO_DATA:
        copy(data / name, folder / "data" / name)

    for i in range(1, 5):
        for fn in (f"fig{i}_ms.pdf", f"fig{i}_v12.pdf", f"fig{i}_v12.png"):
            copy(ROOT / "figures" / fn, folder / "figures" / fn)
    for src in sorted((ROOT / "figures" / "panels_3d").glob("ng85_3d_signflip_*.png")):
        if src.name in ("ng85_3d_signflip_simstrat.png", "ng85_3d_signflip_geogate.png"):
            copy(src, folder / "figures" / "panels_3d" / src.name)
    for src in sorted((ROOT / "figures" / "origin_matrices").glob("ng85_matrix_3d_*.csv")):
        if "symmix" not in src.name:
            copy(src, folder / "figures" / "origin_matrices" / src.name)
    for pat in ("ng85_*", "ng90_*"):
        for src in sorted((ROOT / "v12_gis_wgs84").glob(pat)):
            if src.is_file() and src.suffix.lower() != ".xml" and "150lakes" not in src.name:
                copy(src, folder / "v12_gis_wgs84" / src.name)

    cites: set[str] = set()
    for lang in ("EN", "ZH"):
        stem = f"Manuscript_{lang}_DoubleBlind_NG"
        tex_src = ROOT / "tex" / f"{stem}.tex"
        copy(tex_src, folder / "tex" / f"{stem}.tex")
        copy(ROOT / f"{stem}.pdf", folder / f"{stem}.pdf")
        copy(ROOT / "tex" / f"{stem}.pdf", folder / "tex" / f"{stem}.pdf")
        for grp in re.findall(r"\\citep\{([^}]+)\}", tex_src.read_text(encoding="utf-8")):
            cites.update(c.strip() for c in grp.split(",") if c.strip())

    bib = (ROOT / "tex" / "references.bib").read_text(encoding="utf-8")
    entries = re.split(r"(?m)(?=^@)", bib)
    selected = [e.strip() for e in entries if (m := re.match(r"@\w+\{([^,]+),", e)) and m[1] in cites]
    assert len(selected) == len(cites), f"Bib selection mismatch: {len(selected)} vs {len(cites)}"
    (folder / "tex" / "references.bib").write_text("\n\n".join(selected) + "\n", encoding="utf-8")
    copy(ROOT / "tex" / "ng85_values.tex", folder / "tex" / "ng85_values.tex")
    copy(ROOT / "requirements.txt", folder / "requirements.txt")

    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    lic = re.sub(r"(?m)^Copyright \(c\) 2026 .+$", "Copyright (c) 2026 Anonymous contributors", lic)
    (folder / "LICENSE").write_text(neutralize_text(lic), encoding="utf-8")
    (folder / "README_REVIEWER.md").write_text(README_TEXT, encoding="utf-8")

    # Verify zero residual host paths or project names across all staged text scripts
    for p in [*folder.glob("*.py"), *(folder / "scripts").rglob("*.py"), *(folder / "scripts").rglob("*.R")]:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        leaks = re.findall(r"(oxystrata|quan05|gemini project|autodl-tmp|35051)", txt, re.I)
        assert not leaks, f"Residual provenance leak in {p.name}: {leaks}"

    manifest_lines = []
    for rel in sorted(
        [p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"]
    ):
        digest = hashlib.sha256((folder / rel).read_bytes()).hexdigest()
        manifest_lines.append(f"{digest}  {rel}")
    (folder / "SHA256SUMS.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    return {"files": len(manifest_lines) + 1}


README_TEXT = """# Anonymous Peer-Review Reproducibility Archive

## Demonstrated One-Command Verification

    python -m pip install -r requirements.txt
    python reproduce.py

Running `python reproduce.py` in a freshly extracted copy of this archive:
1. Verifies every file against `SHA256SUMS.txt` before processing.
2. Runs `scripts/ng85_verify_from_csv.py` to independently recompute observational FE slopes, repaired 139-lake cross-regime probe counts, 219-storm and 186-storm common-support benchmarks, row-level thermal/ice and grouped-CV MAE reductions, and audited 261-lake three-model regime medians directly from the staged CSV tables.
3. Regenerates the twin 600-DPI 3D oxygen sign-flip surfaces (`figures/panels_3d/`) and Origin-compatible CSV matrices (`figures/origin_matrices/`) via `scripts/ng85_render_3d_from_csv.py`.
4. Exports all machine-verified manuscript macros (`tex/ng85_values.tex`) via `scripts/ng85_export_tex_values.py`.
5. Renders all four publication figures (`figures/fig1_v12.{pdf,png}` -- `fig4_v12.{pdf,png}`) via R (`ggplot2`, `dplyr`, `tidyr`, `patchwork`, `cowplot`, `ggrepel`, `scales`, `terra`, `jsonlite`, `maps`).

## Optional Live Solver Conservation Tests & Full Hydrodynamic Replays

To also execute the live 6/6 machine-precision `GeoGate-Oxy` conservation, timestep-convergence and parity unit tests (requires PyTorch; CPU or CUDA):

    python reproduce.py --unit-tests

Full from-scratch hydrodynamic replays (`scripts/ng85_core/06a..06c_*.py`) and observational probe rebuilds (`scripts/probe_repair/01..03_*.py`) additionally require external gridded meteorological arrays (NASA POWER MERRA-2 / NCEP-NCAR NPZ), public network APIs (SYKE OData, LERNZdb), and external `Simstrat v3.05 + AED2` and `GLM v3.05` executables. All generated annual, daily and repaired observational outputs are archived in `data/ng85_*.csv` and `data/ng90_*.csv` for direct verification.

Double-blind compiled manuscripts are included at the archive root (`Manuscript_EN_DoubleBlind_NG.pdf` and `Manuscript_ZH_DoubleBlind_NG.pdf`).
"""


def main() -> None:
    WORK.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        fresh = Path(tmp) / "export"
        counts = stage(fresh)
        old = Path(tmp) / "previous"
        if DEST.exists():
            DEST.rename(old)
        try:
            fresh.rename(DEST)
        except OSError:
            if old.exists():
                old.rename(DEST)
            raise
    print(f"[OK] Staged {counts['files']} zero-leak anonymous reviewer files at {DEST}")


if __name__ == "__main__":
    main()
