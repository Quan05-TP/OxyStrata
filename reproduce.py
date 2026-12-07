#!/usr/bin/env python3
"""OxyStrata / GeoGate-Oxy: Self-verifying reproducibility runner.

Usage
-----
Full staged verification (SHA-256 manifest check if present, independent CSV-to-results
recalculation, 600-DPI 3D surface & Origin matrix regeneration, macro export, and 4 figures):
    python reproduce.py

Also execute live machine-precision GeoGate-Oxy 6/6 conservation & parity unit tests:
    python reproduce.py --unit-tests

Skip R figure rendering (Python verification, 3D surfaces, Origin CSVs & macros only):
    python reproduce.py --skip-figures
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


def verify_manifest_if_present() -> None:
    manifest = ROOT / "SHA256SUMS.txt"
    if not manifest.is_file():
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
    print(f"[OK] Verified all {checked} files against SHA256SUMS.txt before processing.")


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
    if os.name == "nt":
        for candidate in Path(sys.prefix).glob("envs/*/Scripts/Rscript.exe"):
            return str(candidate)
        r_root = Path(r"C:\Program Files\R")
        if r_root.is_dir():
            candidates = sorted(r_root.glob("R-*/bin/Rscript.exe"), reverse=True)
            if candidates:
                return str(candidates[0])
    return None


def r_subprocess_env(rscript_path: str) -> dict[str, str]:
    env = os.environ.copy()
    env["LAKE_PYTHON"] = sys.executable
    if os.name == "nt":
        env.update(LC_ALL="English_United States.utf8", LANG="en_US.UTF-8")
    rp = Path(rscript_path).resolve()
    extra_dirs: list[str] = [str(rp.parent)]
    for anc in rp.parents:
        lib_bin = anc / "Library" / "bin"
        r_x64 = anc / "lib" / "R" / "bin" / "x64"
        if lib_bin.is_dir():
            extra_dirs.append(str(lib_bin))
        if r_x64.is_dir():
            extra_dirs.append(str(r_x64))
        if lib_bin.is_dir() or r_x64.is_dir():
            break
    env["PATH"] = os.pathsep.join(extra_dirs + [env.get("PATH", "")])
    return env


def run_step(cmd: list[str], label: str, env: dict[str, str] | None = None) -> None:
    print(f"\n==> {label}")
    print("    $", " ".join(cmd))
    res = subprocess.run(cmd, cwd=ROOT, env=env)
    if res.returncode != 0:
        raise SystemExit(f"[FAILED] {label} exited with code {res.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce verified analyses, 3D matrices, macros, and figures.")
    parser.add_argument("--unit-tests", action="store_true", help="Run live GeoGate-Oxy 6/6 conservation & parity unit tests.")
    parser.add_argument("--skip-figures", action="store_true", help="Skip R publication figure rendering.")
    args = parser.parse_args()

    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    py = sys.executable

    print("=== Reproducibility & Independent Verification Pipeline ===")
    verify_manifest_if_present()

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

    run_step([py, str(SCRIPTS / "ng85_verify_from_csv.py")], "Independent CSV-to-Statistics Audit (Phase 1, 139-Lake Probe, 219/186 Storms, Grouped CV, Audited Freshwater Matrix)")
    run_step([py, str(SCRIPTS / "ng85_render_3d_from_csv.py")], "Regenerate 600-DPI 3D Sign-Flip Surfaces & Origin CSV Matrices")

    if args.unit_tests:
        run_step([py, str(SCRIPTS / "ng85_core" / "test_symmix_oxy_unit.py")], "Live GeoGate-Oxy 6/6 Conservation & Parity Unit Tests")

    if (ROOT / "tex").is_dir():
        run_step([py, str(SCRIPTS / "ng85_export_tex_values.py")], "Export Machine-Verified Manuscript Macros (tex/ng85_values.tex)")

    if not args.skip_figures:
        rscript = find_rscript()
        if not rscript:
            raise SystemExit("Rscript not found. Set LAKE_STUDY_RSCRIPT or run with --skip-figures.")
        (ROOT / "figures").mkdir(exist_ok=True)
        r_env = r_subprocess_env(rscript)
        for i in range(1, 5):
            run_step([rscript, str(SCRIPTS / f"plot_ng85_fig{i}.R")], f"Render Figure {i} (PDF + 350-DPI PNG)", env=r_env)

    print("\n[SUCCESS] Self-verifying reproduction completed cleanly.")


if __name__ == "__main__":
    main()
