"""Assemble the clean anonymous peer-review bundle matching the exact current 6-figure double-blind submission."""
from pathlib import Path
import ast
import hashlib
import re
import shutil
import sys
import tempfile
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".v11_work"
DEST = WORK / "anonymous_reviewer_bundle"
SCRIPTS = (
    "v11_simstrat.py", "v11_clean_field_archives.py", "v11_run_seasonal_diode.py",
    "v11_run_gamma_star_and_unseen16.py", "v11_report.py",
    "v12_run_simstrat_closure.py", "v12_run_glm_diode.py", "v12_run_nla_longitudinal.py",
    "v12_export_dense_trajectories.py", "v12_render_3d_surfaces.py", "v12_arcpy_wgs84_maps.py",
    "v12_report.py", "v12_plot_common.R",
    *(f"plot_v12_fig{i}.R" for i in range(1, 7)),
)
UPSTREAM = (
    "r_fig4_nla_dark_lakes", "r_fig4_nla_obs_partial_ols", "v5_cmip6_ensemble_clean722_summary",
    "v5_mechanistic_benchmarks", "v5_nla_external_zeroshot", "v6_cmip6_5gcm_anoxia_heat_summary",
    "v6_l1_obs_water_hw_case_crossover", "v6_pde_22lakes_earth_system",
    "v7_hygienic_5state_case_crossover", "v7_hygienic_5state_fishkills",
    "v7_sweden_extirpation_chem_span8", "v7_sweden_s1_vs_hw_fe_panel",
    "v8_asia_china_354lakes_do_trends", "v8_asia_mashu_212m_thermal_diode",
    "v9_sh_nz_casts_enriched", "v10_biwa_ku1_clean",
    "v10_frozen_722_lake_manifest", "v10_pde_22lakes_gamma_star_law",
)


def neutralize_text(s: str) -> str:
    # Keep scripts fully runnable while scrubbing identifying metadata and denylists
    s = re.sub(r"Quan05[^\s\"']*", "anonymous", s, flags=re.I)
    s = s.replace("OxyStrata", "LakeStudy")
    s = re.sub(r"Global Lake Climate Refugia[^\n\"']*", "Anonymous contributors", s)
    return s


def stage(folder: Path) -> dict:
    for sub in ("tex", "scripts", "data", "figures", "figures/panels_3d", "figures/origin_matrices", "v11_assets", "v12_gis_wgs84"):
        (folder / sub).mkdir(parents=True, exist_ok=True)

    def copy(src: Path, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    (folder / "reproduce.py").write_text(neutralize_text((ROOT / "reproduce.py").read_text(encoding="utf-8")), encoding="utf-8")
    ast.parse((folder / "reproduce.py").read_text(encoding="utf-8"), filename="reproduce.py")
    for name in SCRIPTS:
        src = ROOT / "scripts" / name
        code = src.read_text(encoding="utf-8")
        if name == "v12_report.py":
            # Keep reviewer copy free of author-specific denylist strings via explicit block markers
            block_pat = r"# BEGIN_FORBIDDEN[\s\S]*?# END_FORBIDDEN"
            assert re.search(block_pat, code), "Missing BEGIN_FORBIDDEN/END_FORBIDDEN markers in v12_report.py"
            code = re.sub(
                block_pat,
                '# BEGIN_FORBIDDEN\n    forbidden = [r"file:/{3}", r"[A-Za-z]:[\\\\/]Users[\\\\/]", r"v1[012]", r"Vtwelve|Veleven"]\n    # END_FORBIDDEN',
                code,
            )
        out_text = neutralize_text(code)
        if name.endswith(".py"):
            ast.parse(out_text, filename=name)
        (folder / "scripts" / name).write_text(out_text, encoding="utf-8")

    data = ROOT / "data"
    for src in [*data.glob("v11_*.csv"), *data.glob("v12_*.csv"), *(data / (x + ".csv") for x in UPSTREAM)]:
        copy(src, folder / "data" / src.name)

    assets = ROOT / "v11_assets"
    for sub in ("glm_305", "nasa_met_22lakes", "nla_s2_raw", "unseen16_validation", "nz_raw/dup_meta"):
        shutil.copytree(assets / sub, folder / "v11_assets" / sub, dirs_exist_ok=True)
    for name in (
        "GPL-3.0.txt", "simstrat_win_305.exe", "pde_22lakes_calibrated_manifest.csv",
        "nz_raw/lernzdb_catalog.json", "nz_raw/lernzdb_nz_cast_summaries.csv", "nz_raw/lernzdb_nz_profiles_1m.csv",
    ):
        copy(assets / name, folder / "v11_assets" / name)

    # Strip Excel author metadata from staged Biwa workbook
    workbook = "biwa_raw/LakeBiwa_CTD.xlsx"
    target = folder / "v11_assets" / workbook
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(assets / workbook) as source, ZipFile(target, "w", ZIP_DEFLATED) as dest:
        for name in source.namelist():
            content = source.read(name)
            if name.startswith("docProps/") and name.endswith(".xml"):
                xml = ET.fromstring(content)
                for el in xml.iter():
                    if el.tag.rsplit("}", 1)[-1] in ("creator", "lastModifiedBy", "Manager", "Company"):
                        el.text = None
                content = ET.tostring(xml, encoding="utf-8", xml_declaration=True)
            dest.writestr(name, content)

    # Copy all 6 current figures, 3D surfaces, Origin matrices, and WGS84 GIS assets
    for i in range(1, 7):
        for fn in (f"fig{i}_ms.pdf", f"fig{i}_v12.pdf", f"fig{i}_v12.png"):
            copy(ROOT / "figures" / fn, folder / "figures" / fn)
    for src in (ROOT / "figures/panels_3d").glob("*.png"):
        copy(src, folder / "figures/panels_3d" / src.name)
    for src in (ROOT / "figures/origin_matrices").glob("*.csv"):
        copy(src, folder / "figures/origin_matrices" / src.name)
    for src in (ROOT / "v12_gis_wgs84").iterdir():
        if src.is_file() and src.suffix.lower() != ".xml":
            copy(src, folder / "v12_gis_wgs84" / src.name)

    # Copy current double-blind EN & ZH TeX sources, neutral macros, cited references, and root PDFs
    cites = set()
    for lang in ("EN", "ZH"):
        stem = f"Manuscript_{lang}_DoubleBlind_NG"
        tex_src = ROOT / "tex" / f"{stem}.tex"
        copy(tex_src, folder / "tex" / f"{stem}.tex")
        copy(ROOT / f"{stem}.pdf", folder / f"{stem}.pdf")
        copy(ROOT / "tex" / f"{stem}.pdf", folder / "tex" / f"{stem}.pdf")
        for grp in re.findall(r"\\citep\{([^}]+)\}", tex_src.read_text(encoding="utf-8")):
            cites.update(grp.split(","))

    bib = (ROOT / "tex/references.bib").read_text(encoding="utf-8")
    entries = re.split(r"(?m)(?=^@)", bib)
    selected = [e.strip() for e in entries if (m := re.match(r"@\w+\{([^,]+),", e)) and m[1] in cites]
    assert len(selected) == len(cites), f"Bib selection mismatch: {len(selected)} vs {len(cites)}"
    (folder / "tex/references.bib").write_text("\n\n".join(selected) + "\n", encoding="utf-8")
    copy(ROOT / "tex/manuscript_values.tex", folder / "tex/manuscript_values.tex")
    copy(ROOT / "requirements.txt", folder / "requirements.txt")

    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    lic = re.sub(r"(?m)^Copyright \(c\) 2026 .+$", "Copyright (c) 2026 Anonymous contributors", lic)
    (folder / "LICENSE").write_text(neutralize_text(lic), encoding="utf-8")
    (folder / "README_REVIEWER.md").write_text(README_TEXT, encoding="utf-8")

    # Write deterministic SHA-256 manifest for all core deliverables
    manifest_lines = []
    for rel in sorted(
        [p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"]
    ):
        digest = hashlib.sha256((folder / rel).read_bytes()).hexdigest()
        manifest_lines.append(f"{digest}  {rel}")
    (folder / "SHA256SUMS.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    return {"files": len(manifest_lines) + 1}


README_TEXT = """# Anonymous Peer-Review Reproducibility Archive

## Quickstart

    python -m pip install -r requirements.txt
    python reproduce.py

The default command replays all field archives, the exploratory three-cycle NLA longitudinal panel (2012, 2017, 2022), 600-DPI unclipped 3D surfaces, Origin matrix CSVs, all six publication figures (PDF + 350-DPI PNG), and verifies both double-blind XeLaTeX manuscripts at the package root (`Manuscript_EN_DoubleBlind_NG.pdf` and `Manuscript_ZH_DoubleBlind_NG.pdf`).

For the full physical model rerun (Simstrat v3.05 + AED2 independent enthalpy diagnostic, achieved low-ice (<=1 cm) pre-onset audit, and unconfounded baseline-held-precipitation GLM v3.05 with physical wet-volume integration), run:

    python reproduce.py --full-pde

Exact SHA-256 checksums for every file in this archive are listed in `SHA256SUMS.txt`.
"""


def main():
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
    print(f"[OK] Staged {counts['files']} files (including 6 figures, GIS, 3D matrices, both double-blind PDFs, and SHA256SUMS.txt) at {DEST}")


if __name__ == "__main__":
    main()
