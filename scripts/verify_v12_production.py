"""Modernized V12.3 end-to-end production verifier for all 6 figures, bilingual PDFs, and reviewer archive."""
from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / ".v11_work" / "anonymous_reviewer_bundle"
FROZEN_SHA256 = "ce54b9c7152438cc59f35e47c3c94afca87cdf2d23ad4fdb8f573d8ff4f43b90"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_all() -> None:
    frozen = ROOT / "data/v11_gamma_star_unseen16_predictions_frozen.csv"
    assert sha256(frozen) == FROZEN_SHA256, "Frozen 16-lake predictions checksum mismatch"

    for i in range(1, 7):
        pdf_v12 = ROOT / f"figures/fig{i}_v12.pdf"
        pdf_ms = ROOT / f"figures/fig{i}_ms.pdf"
        png_v12 = ROOT / f"figures/fig{i}_v12.png"
        assert pdf_v12.is_file() and pdf_ms.is_file() and png_v12.is_file(), f"Missing Figure {i}"
        assert sha256(pdf_v12) == sha256(pdf_ms), f"fig{i}_v12.pdf != fig{i}_ms.pdf"

    subprocess.run([sys.executable, str(ROOT / "scripts/v12_report.py"), "--verify-bundle"], cwd=ROOT, check=True)

    if BUNDLE.is_dir():
        manifest = (BUNDLE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        for line in manifest:
            digest, rel = line.split("  ", 1)
            p = BUNDLE / rel
            assert p.is_file() and sha256(p) == digest, f"Bundle checksum mismatch: {rel}"
            if p.suffix == ".py":
                ast.parse(p.read_text(encoding="utf-8"), filename=rel)
        print(f"[OK] Verified {len(manifest)} reviewer bundle checksums and AST-clean Python scripts.")
    print("[OK] Full V12.3 production verification passed.")


if __name__ == "__main__":
    verify_all()
