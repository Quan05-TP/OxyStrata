"""Build either bilingual edition using the stated XeLaTeX/BibTeX sequence."""
from pathlib import Path
import argparse
import tempfile

import pymupdf
import os
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def compile_edition(language, output, wrapper=None):
    stem = f"Manuscript_{language}_DoubleBlind_NG"
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    tex = ROOT / "tex"
    env = os.environ.copy()
    env["BIBINPUTS"] = str(tex) + os.pathsep + env.get("BIBINPUTS", "")
    latex = ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
             "-jobname=" + stem, "-output-directory=" + str(output), wrapper or (stem + ".tex")]
    for command, cwd in ((latex, tex), (["bibtex", stem], output), (latex, tex), (latex, tex)):
        proc = subprocess.run(command, cwd=cwd, env=env, capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stdout.decode("utf-8", "replace")[-3500:] + proc.stderr.decode("utf-8", "replace"))
    return output / (stem+".pdf")


def clear_figure_metadata(path):
    """Remove Cairo document information while preserving vector objects and fonts."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        clean = Path(tmp)/path.name
        with pymupdf.open(path) as doc:
            doc.set_metadata({})
            if doc.get_xml_metadata():
                doc.del_xml_metadata()
            doc.save(clean, garbage=1, no_new_id=True)
        clean.replace(path)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure",type=Path,help="Clear the document information of a generated vector figure.")
    args=parser.parse_args()
    if args.figure:
        clear_figure_metadata(args.figure)
        raise SystemExit(0)
    for language in ("EN", "ZH"):
        built = compile_edition(language, ROOT/"tex")
        shutil.copyfile(built, ROOT/built.name)
        print(built.name)

