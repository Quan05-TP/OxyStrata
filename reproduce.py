#!/usr/bin/env python3
"""OxyStrata / GeoGate-Oxy: Self-verifying table/figure reproducibility runner (v6 Nature Water).

Scope note:
    `reproduce.py` verifies SHA-256 cryptographic checksums (data + Python code), runs all
    strict read-only scientific & anti-leakage audits (`09_verify_v6_complete.py`, etc.),
    and regenerates the 16-figure publication suite directly from tracked tables in `data/`.
    Full raw-data curation and multi-GPU / Simstrat / GLM simulation reruns live in
    `scripts/v6_nw/01_*.py` through `scripts/v6_nw/08_*.py`.

Usage
-----
Full verification & 16-figure publication suite reproduction (Python only; no R needed):
    python reproduce.py

Strict SHA-256 manifest verification + live GeoGate-Oxy 6/6 conservation & parity unit tests:
    python reproduce.py --strict --unit-tests

Verification only (skip figure regeneration):
    python reproduce.py --skip-figures

Also regenerate legacy 4-figure R summary (requires Rscript):
    python reproduce.py --legacy-r
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SCRIPTS = ROOT / "scripts"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(strict: bool = False) -> None:
    manifest = ROOT / "SHA256SUMS.txt"
    if not manifest.is_file():
        if strict:
            raise SystemExit("[FAILED] --strict requested but SHA256SUMS.txt is missing.")
        return
    print("==> Verifying SHA256SUMS.txt manifest")
    checked = 0
    for ln in manifest.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        expected, rel = ln.split(None, 1)
        target = ROOT / rel
        if not target.is_file():
            raise SystemExit(f"[MANIFEST MISSING] {rel}")
        actual = sha256(target)
        if actual != expected:
            raise SystemExit(f"[MANIFEST MISMATCH] {rel}\n  expected={expected}\n  actual={actual}")
        checked += 1
    print(f"[OK] Verified all {checked} files against SHA256SUMS.txt.")


def find_rscript() -> str | None:
    override = os.environ.get("LAKE_STUDY_RSCRIPT") or os.environ.get("OXYSTRATA_RSCRIPT")
    if override and Path(override).is_file():
        return override
    hit = shutil.which("Rscript")
    if hit:
        return hit
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        for rel in ("Scripts/Rscript.exe", "bin/Rscript", "lib/R/bin/Rscript.exe"):
            cand = Path(conda_prefix) / rel
            if cand.is_file():
                return str(cand)
    return None


def run_step(cmd: list[str], label: str, env: dict[str, str] | None = None) -> None:
    print(f"\n==> {label}")
    print("    $", " ".join(cmd))
    res = subprocess.run(cmd, cwd=ROOT, env=env)
    if res.returncode != 0:
        raise SystemExit(f"[FAILED] {label} exited with code {res.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce OxyStrata audited statistics and 16-figure publication suite.")
    parser.add_argument("--strict", action="store_true", help="Require SHA256SUMS.txt manifest verification.")
    parser.add_argument("--unit-tests", action="store_true", help="Run live GeoGate-Oxy 6/6 conservation & parity unit tests.")
    parser.add_argument("--skip-figures", action="store_true", help="Skip 16-figure Python publication suite rendering (pure read-only verification).")
    parser.add_argument("--export-tex", action="store_true", help="Export manuscript LaTeX value macros (tex/ng85_values.tex) when tex/ exists.")
    parser.add_argument("--legacy-r", action="store_true", help="Also regenerate legacy 4-figure R summary (fig1_v12..fig4_v12).")
    args = parser.parse_args()

    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    py = sys.executable

    print("=== OxyStrata / GeoGate-Oxy Reproducibility & Independent Verification Pipeline ===")
    verify_manifest(strict=args.strict)

    u = json.loads((DATA / "ng85_unit_test_rtx5090.json").read_text(encoding="utf-8"))
    assert u.get("ALL_UNIT_TESTS_PASSED") is True, "Archived unit test flag is not true."
    p3 = json.loads((DATA / "ng90_phase3_geogate_280lakes_closure.json").read_text(encoding="utf-8"))
    assert (
        p3.get("enthalpy_gate_pass") is True
        and p3.get("o2_mass_gate_pass") is True
        and p3.get("max_enthalpy_resid_10yr_mjm2", 1.0) < 1e-6
        and p3.get("max_o2_mass_resid_10yr_gm2", 1.0) < 1e-7
        and p3.get("max_o2_mass_resid_per_yr_gm2", 1.0) < 1e-8
    ), "Archived 10-yr closure gate failed."

    run_step([py, str(SCRIPTS / "ng85_verify_from_csv.py")], "Core CSV-to-Statistics Audit (Phase 1, 139-Lake Probe, 219/186 Storms, Grouped CV, 261-Lake Matrix)")
    run_step([py, str(SCRIPTS / "ng95_revision" / "05_verify_ng95_complete.py")], "Extended NG95 Audit (Warm Spring 248, All-Visit HW5 3421, Spring Reset, Flux Closure, 2x2 Snow/Lapse, 5x5 Browning, 7-Lake Twin CTD)")
    run_step([py, str(SCRIPTS / "v6_nw" / "09_verify_v6_complete.py")], "v6 Nature Water Strict Audit (397 Basins, 0 Default Kd, 0/N Fit Overlap, 588-Lake Dedup & SH Chronology, 15 Blind CTDs, Exp2==Prod, r_w20 Factorial, Bit-Exact Focals, >=5.8pt Typography)")

    if args.unit_tests:
        run_step([py, str(SCRIPTS / "ng85_core" / "test_symmix_oxy_unit.py")], "Live GeoGate-Oxy 6/6 Conservation & Parity Unit Tests")

    if args.export_tex and (ROOT / "tex").is_dir():
        run_step([py, str(SCRIPTS / "ng85_export_tex_values.py")], "Export Machine-Verified Manuscript Macros (tex/ng85_values.tex)")

    if not args.skip_figures:
        run_step([py, str(SCRIPTS / "ng85_render_3d_from_csv.py")], "Regenerate 600-DPI 3D Sign-Flip Surfaces & Origin CSV Matrices")
        fig_dir = SCRIPTS / "fig_suite_v2"
        fig_scripts = [
            "plot_main_fig1_3d.py", "plot_main_fig2.py", "plot_main_fig3.py",
            "plot_main_fig4.py", "plot_main_fig5.py", "plot_main_fig6.py",
            "plot_ed_fig1.py", "plot_ed_fig2.py", "plot_ed_fig3.py",
            "plot_ed_fig4.py", "plot_ed_fig5.py", "plot_ed_fig6.py",
            "plot_ed_fig7.py", "plot_ed_fig8.py", "plot_ed_fig9.py",
            "plot_ed_fig10.py",
        ]
        for sc in fig_scripts:
            run_step([py, str(fig_dir / sc)], f"Render {sc}")

    if args.legacy_r:
        rscript = find_rscript()
        if not rscript:
            raise SystemExit("Rscript not found for --legacy-r.")
        for i in range(1, 5):
            run_step([rscript, str(SCRIPTS / f"plot_ng85_fig{i}.R")], f"Render Legacy Figure {i}")

    print("\n[SUCCESS] Self-verifying reproduction completed cleanly.")


if __name__ == "__main__":
    main()
