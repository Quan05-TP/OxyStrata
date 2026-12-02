#!/usr/bin/env python3
"""OxyStrata: One-command reproducibility runner.

Usage
-----
Fast full audit + figure reproduction (uses archived Simstrat PDE outputs, ~30 s):
    python reproduce.py

Complete from-scratch PDE re-integration + field audits + figures:
    python reproduce.py --full-pde

Skip R figure rendering (Python tables & audits only):
    python reproduce.py --skip-figures
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SCRIPTS = ROOT / "scripts"
ASSETS = ROOT / "v11_assets"

FROZEN_PRED_CSV = DATA / "v11_gamma_star_unseen16_predictions_frozen.csv"
FROZEN_SHA256 = "ce54b9c7152438cc59f35e47c3c94afca87cdf2d23ad4fdb8f573d8ff4f43b90"
SIMSTRAT_WIN_SHA256 = "03682a78bf1a6bfb31140b33f91b54e527a2ae01e1616ac2b4437f0c19d4f363"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_rscript() -> str | None:
    override = os.environ.get("OXYSTRATA_RSCRIPT")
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
        r_root = Path(r"C:\Program Files\R")
        if r_root.is_dir():
            candidates = sorted(r_root.glob("R-*/bin/Rscript.exe"), reverse=True)
            if candidates:
                return str(candidates[0])
    return None


def run_step(cmd: list[str], label: str, env: dict[str, str] | None = None) -> None:
    print(f"\n==> {label}")
    print("    $", " ".join(cmd))
    res = subprocess.run(cmd, cwd=ROOT, env=env)
    if res.returncode != 0:
        raise SystemExit(f"[FAILED] {label} exited with code {res.returncode}")


def r_subprocess_env(rscript_path: str) -> dict[str, str]:
    env = os.environ.copy()
    rp = Path(rscript_path).resolve()
    extra_dirs: list[str] = [str(rp.parent)]
    # Support unactivated Conda R environments on Windows (DLL paths)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce OxyStrata analyses and figures.")
    parser.add_argument(
        "--full-pde",
        action="store_true",
        help="Re-run all Simstrat+AED2 PDE seasonal diode and gamma* suites from scratch.",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Run Python data/statistical pipelines only (skip R figure rendering).",
    )
    args = parser.parse_args()

    print("=== OxyStrata Reproducibility Verification ===")
    if not FROZEN_PRED_CSV.is_file():
        raise SystemExit(f"Missing frozen blind predictions: {FROZEN_PRED_CSV}")
    got_freeze = sha256(FROZEN_PRED_CSV)
    assert got_freeze == FROZEN_SHA256, (
        f"Frozen prediction SHA-256 mismatch!\nExpected: {FROZEN_SHA256}\nActual:   {got_freeze}"
    )
    print(f"[OK] Frozen 16-lake blind predictions SHA-256 verified: {got_freeze}")

    exe = Path(os.environ.get("OXYSTRATA_SIMSTRAT_EXE", str(ASSETS / "simstrat_win_305.exe")))
    if exe.is_file() and exe.name == "simstrat_win_305.exe":
        got_exe = sha256(exe)
        assert got_exe == SIMSTRAT_WIN_SHA256, (
            f"Simstrat binary SHA-256 mismatch!\nExpected: {SIMSTRAT_WIN_SHA256}\nActual:   {got_exe}"
        )
        print(f"[OK] Simstrat v3.05 (banner 3.04 + AED2) binary SHA-256 verified: {got_exe}")

    py = sys.executable

    if args.full_pde:
        if not exe.is_file():
            raise SystemExit(
                f"Simstrat binary not found at {exe}. Set OXYSTRATA_SIMSTRAT_EXE for Linux/macOS."
            )
        run_step([py, str(SCRIPTS / "v11_run_seasonal_diode.py")], "1/4 Simstrat Seasonal Thermal Diode PDE Suite")
        run_step([py, str(SCRIPTS / "v11_run_gamma_star_and_unseen16.py")], "2/4 Simstrat Multi-Dose gamma* & 16-Lake Blind Validation")

    run_step([py, str(SCRIPTS / "v11_clean_field_archives.py")], "Field Archives & Empirical Audit Pipeline")
    run_step([py, str(SCRIPTS / "v11_report.py")], "Diagnostic Tables, Round-Trip Replay & Execution Summary")

    if not args.skip_figures:
        rscript = find_rscript()
        if not rscript:
            raise SystemExit(
                "Rscript not found on PATH or C:\\Program Files\\R. "
                "Install R (ggplot2, dplyr, tidyr, patchwork, maps) or run with --skip-figures."
            )
        (ROOT / "figures").mkdir(exist_ok=True)
        r_env = r_subprocess_env(rscript)
        for i in range(1, 6):
            run_step([rscript, str(SCRIPTS / f"plot_v11_fig{i}.R")], f"Render Figure {i} (PDF + 300-DPI PNG)", env=r_env)

    print("\n[SUCCESS] OxyStrata reproduction completed cleanly.")


if __name__ == "__main__":
    main()
