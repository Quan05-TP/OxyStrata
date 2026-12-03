"""Assemble the offline review copy from publication inputs, independent of the working tree's history."""
from pathlib import Path
import re
import shutil
import sys
import tempfile
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

sys.dont_write_bytecode=True
from verify_v12_production import scan_bundle

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/".v11_work"
DEST=WORK/"anonymous_reviewer_bundle"
SCRIPTS=("v11_simstrat.py","v11_clean_field_archives.py","v11_run_seasonal_diode.py",
         "v11_run_gamma_star_and_unseen16.py","v11_report.py","v12_run_simstrat_closure.py",
         "v12_run_glm_diode.py","v12_run_nla_longitudinal.py","v12_report.py",
         "v12_plot_common.R","verify_v12_production.py","build_manuscripts.py",
         *(f"plot_v12_fig{i}.R" for i in range(1,6)))
UPSTREAM=("r_fig4_nla_dark_lakes","r_fig4_nla_obs_partial_ols","v5_cmip6_ensemble_clean722_summary",
          "v5_mechanistic_benchmarks","v5_nla_external_zeroshot","v6_cmip6_5gcm_anoxia_heat_summary",
          "v6_l1_obs_water_hw_case_crossover","v6_pde_22lakes_earth_system",
          "v7_hygienic_5state_case_crossover","v7_hygienic_5state_fishkills","v7_sweden_extirpation_chem_span8",
          "v7_sweden_s1_vs_hw_fe_panel","v8_asia_china_354lakes_do_trends","v8_asia_mashu_212m_thermal_diode",
          "v9_sh_nz_casts_enriched","v10_biwa_ku1_clean","v10_frozen_722_lake_manifest","v10_pde_22lakes_gamma_star_law")


def neutral(s):
    for a,b in [(".v11_work",".work"),("v11_assets","inputs"),("_v12","_ng"),
                ("V11_","STUDY_"),("V12_","STUDY_"),("v11_","primary_"),("v12_","analysis_"),
                ("v5_","base_"),("v6_","climate_"),("v7_","eco_"),("v8_","asia_"),("v9_","sh_"),("v10_","global_"),
                ("r_fig4_","nla_panel_"),("_v5","_group"),
                ("OXYSTRATA_","LAKE_"),("OxyStrata","Lake study")]:
        s=s.replace(a,b)
    return re.sub(r"\bV(?:5|6|7|8|9|10|11|12)(?:\.\d+)?\b","study",s, flags=re.I)


def script_text(path):
    code=path.read_text(encoding="utf8")
    if path.name=="v11_report.py":
        # Export the active numerical path only. The old publication verifier and narrative refer to private drafts.
        code=code[:code.index("def verify_bundle(")]+code[code.index("def run(verify="):]
        code=code[:code.index('    field=read("nz_archive_totals")')]
    if path.name=="v12_report.py":
        code=code.replace('    (ROOT/"V12_Execution_Summary.md").write_text("\\n\\n".join(lines)+"\\n",encoding="utf-8")','')
    if path.name=="verify_v12_production.py":
        # The production workspace owns the manuscript-specific denylist. Export only generic checks.
        code=re.sub(r"(?m)^IDENTITY = .*?$", "IDENTITY = re.compile(CONTACT, re.I)", code)
    return neutral(code)


def stage(folder):
    for name in ("tex","scripts","data","figures","inputs"):
        (folder/name).mkdir(parents=True)
    def copy(src,dst):
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
    (folder/"reproduce.py").write_text(script_text(ROOT/"reproduce.py"),encoding="utf8")
    for name in SCRIPTS:
        (folder/"scripts"/neutral(name)).write_text(script_text(ROOT/"scripts"/name),encoding="utf8")
    data=ROOT/"data"
    for src in [*data.glob("v11_*.csv"),*data.glob("v12_*.csv"),*(data/(x+".csv") for x in UPSTREAM)]:
        dst = folder/"data"/neutral(src.name)
        if src.name == "v11_gamma_star_unseen16_predictions_frozen.csv":
            copy(src,dst)
        else:
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_text(neutral(src.read_text(encoding="utf8")),encoding="utf8")
    assets=ROOT/"v11_assets"
    for sub in ("glm_305","nasa_met_22lakes","nla_s2_raw","unseen16_validation","nz_raw/dup_meta"):
        for src in (assets/sub).rglob("*"):
            if src.is_file():
                rel = Path(*(neutral(part) for part in src.relative_to(assets).parts))
                copy(src, folder/"inputs"/rel)
    for name in ("GPL-3.0.txt","simstrat_win_305.exe","pde_22lakes_calibrated_manifest.csv",
                 "nz_raw/lernzdb_catalog.json","nz_raw/lernzdb_nz_cast_summaries.csv","nz_raw/lernzdb_nz_profiles_1m.csv"):
        copy(assets/name,folder/"inputs"/name)
    workbook="biwa_raw/LakeBiwa_CTD.xlsx"
    target=folder/"inputs"/workbook
    target.parent.mkdir()
    with ZipFile(assets/workbook) as source,ZipFile(target,"w",ZIP_DEFLATED) as dest:
        for name in source.namelist():
            content=source.read(name)
            if name.startswith("docProps/") and name.endswith(".xml"):
                xml=ET.fromstring(content)
                for el in xml.iter():
                    if el.tag.rsplit("}",1)[-1] in ("creator","lastModifiedBy","Manager","Company"):
                        el.text=None
                content=ET.tostring(xml,encoding="utf-8",xml_declaration=True)
            dest.writestr(name,content)
    for src in (ROOT/"figures").glob("fig[1-5]_ng.*"):
        copy(src,folder/"figures"/src.name)
    cites=set()
    for lang in ("EN","ZH"):
        name=f"Manuscript_{lang}_DoubleBlind_NG"
        source=ROOT/"tex"/(name+".tex")
        copy(source,folder/"tex"/source.name)
        for dirname in (ROOT,ROOT/"tex"):
            copy(dirname/(name+".pdf"),folder/dirname.relative_to(ROOT)/(name+".pdf"))
        for group in re.findall(r"\\citep\{([^}]+)\}",source.read_text(encoding="utf8")):
            cites.update(group.split(","))
    bib=(ROOT/"tex/references.bib").read_text(encoding="utf8")
    entries=re.split(r"(?m)(?=^@)",bib)
    selected=[e.strip() for e in entries if (m:=re.match(r"@\w+\{([^,]+),",e)) and m[1] in cites]
    if len(selected)!=len(cites):
        raise ValueError("Cited references incomplete")
    (folder/"tex/references.bib").write_text("\n\n".join(selected)+"\n",encoding="utf8")
    for source in ("values_primary.tex","values_extended.tex"):
        copy(ROOT/"tex"/source,folder/"tex"/source)
    shutil.copytree(ROOT/"tex/fonts",folder/"tex/fonts")
    copy(ROOT/"requirements.txt",folder/"requirements.txt")
    license_text=(ROOT/"LICENSE").read_text(encoding="utf8")
    license_text=re.sub(r"(?m)^Copyright \(c\) 2026 .+$","Copyright (c) 2026 Anonymous contributors",license_text)
    (folder/"LICENSE").write_text(neutral(license_text).replace("README.md","README_REVIEWER.md"),encoding="utf8")
    (folder/"README_REVIEWER.md").write_text(README,encoding="utf8")
    return scan_bundle(folder)


README="""# Seasonal heat storage and light attenuation in lakes

From this directory, run the following commands with Python 3.10 or later.

    python -m pip install -r requirements.txt
    python reproduce.py

Install R with ggplot2, dplyr, tidyr, cowplot, ggrepel, maps and scales. Set LAKE_RSCRIPT to the Rscript executable if it is outside the search path. The default run regenerates field analyses, three-cycle NLA estimates, numeric inputs for both languages and five figures using archived model results. The final check rebuilds the manuscripts for comparison. It requires XeLaTeX, BibTeX, naturemag.bst, Libertinus Serif and Math, Noto Sans, Latin Modern Mono and LXGW Neo ZhiSong. The caption fonts and their OFL notice are in tex/fonts.

The two manuscript PDFs are at the package root. Editable sources are in tex, processed tables in data, physical and field inputs in inputs, and figures in figures. The baseline and pulse tables contain lake-level values. Separate annual climate-model trajectories for every lake and the native daily solver files are outside this archive. Protocols, dates, estimands and provenance are described in the manuscripts. The staged Lake Biwa CTD workbook contains the KU1_CTD worksheet from Jiang (2026), Figshare DOI 10.6084/m9.figshare.35024812.v2 (CC BY 4.0, file ID 71508703).

For the optional model rerun use python reproduce.py --full-pde. Windows executables for Simstrat/AED2 release 3.05 (startup banner 3.04) and GLM 3.0.5 are included. On other platforms set LAKE_SIMSTRAT_EXE and LAKE_GLM_EXE to compatible binaries. The frozen 16-lake prediction table is protected by a SHA-256 check. To rebuild the two publication copies directly use python scripts/build_manuscripts.py.

The original analysis code is provided under MIT. See LICENSE and inputs/GPL-3.0.txt for the separate Eawag and UWA model notices. Data providers include NASA POWER, US EPA NLA, Waikato ERI/LERNZdb, the Biwa KU1 archive, NIES Japan, SLU NORS/MVM, and the Iowa, Delaware, Georgia, Minnesota and Wisconsin agencies. The bibliography and New Zealand accession ledger identify the field sources.
"""


def main():
    WORK.mkdir(exist_ok=True)
    # Build and scan before replacing an earlier generated export.
    if DEST.resolve().parent!=WORK.resolve() or DEST.is_symlink():
        raise ValueError("Unexpected export location")
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        fresh=Path(tmp)/"export"
        counts=stage(fresh)
        old=Path(tmp)/"previous"
        if DEST.exists():
            DEST.rename(old)
        try:
            fresh.rename(DEST)
        except OSError:
            if old.exists():
                old.rename(DEST)
            raise
    print(f"Staged {counts['files']} files at {DEST}")


if __name__=="__main__":
    main()

