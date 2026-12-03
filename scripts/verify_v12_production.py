"""Regenerate report values, replay both typeset editions, and inspect the reviewer export."""
from collections import Counter
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
sys.dont_write_bytecode = True
import tempfile
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pymupdf
from PIL import Image
from build_manuscripts import compile_edition

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT/"tex"
BUNDLE = ROOT/".v11_work"/"anonymous_reviewer_bundle"
FROZEN = "ce54b9c7152438cc59f35e47c3c94afca87cdf2d23ad4fdb8f573d8ff4f43b90"
ORIGINAL_EXTENDED_KEYS = frozenset("""
Advance AlgalN AlgalYes AltTarget AnoxLimit AnoxOR BiwaBand BiwaDepth BiwaP BiwaR CVHi CVLo Cells
ChinaDualN ChinaDualYes ChinaOtherN ChinaOtherYes ChinaP ClimateModels CoefK CoefO CoefZ CohortBase Cold
Confidence Cool CoolOR CrossDepth CrossRhoNinety CrossRhoSeven CrossRhoThirty CvGain DarkCut DemandGrid
DoseLow DoseMid DoseTop DoyEnd DoyStart Drho Dtemp EffFull EffPartial EndYear EuFone GammaGrid GammaHalf
GammaHigh GlmBMatchN GlmBMean GlmBMed GlmBP GlmBPos GlmIceCovMean GlmIceCovP GlmIceCovPos GlmIceFreeMean
GlmIceFreeP GlmIceFreePos GlmNinetyMean GlmNinetyMed GlmNinetyP GlmNinetyPos GlmNinetyPraw
GlmOwnThirtyMean GlmOwnThirtyP GlmOwnThirtyPos GlmSedDampPct GlmSedOffMean GlmSedOffP GlmSedOffPos
GlmSedOnMean GlmSedOnP GlmSedOnPos GlmSevenMean GlmSevenMed GlmSevenP GlmSevenPos GlmSevenPraw
GlmThirtyMean GlmThirtyMed GlmThirtyP GlmThirtyPos GlmThirtyPraw GlmVersion GlobalN HeatQuant HighSSP
HumicN HumicYes IceDays IceMin IceYears Intercept IsoBMatchAu IsoBMatchOm IsoBMatchOn IsoBMatchOv
IsoBOmOnHi IsoBOmOnLo IsoBOmOnMean IsoBOmOnMed IsoBOmOnN IsoBOmOnOxyP IsoBOmOnP IsoBOmOnPos IsoBOmOnPraw
IsoBOvOnHi IsoBOvOnLo IsoBOvOnMean IsoBOvOnMed IsoBOvOnN IsoBOvOnOxyP IsoBOvOnP IsoBOvOnPos IsoBOvOnPraw
IsoOmOnHalfYrMean IsoOmOnHalfYrMed IsoOmOnHalfYrP IsoOmOnHalfYrPos IsoOmOnHalfYrPraw IsoOmOnNinetyMean
IsoOmOnNinetyMed IsoOmOnNinetyP IsoOmOnNinetyPos IsoOmOnNinetyPraw IsoOmOnOneYrMean IsoOmOnOneYrMed
IsoOmOnOneYrP IsoOmOnOneYrPos IsoOmOnOneYrPraw IsoOmOnSevenMean IsoOmOnSevenMed IsoOmOnSevenP
IsoOmOnSevenPos IsoOmOnSevenPraw IsoOmOnThirtyMean IsoOmOnThirtyMed IsoOmOnThirtyP IsoOmOnThirtyPos
IsoOmOnThirtyPraw IsoOvOnHalfYrMean IsoOvOnHalfYrMed IsoOvOnHalfYrP IsoOvOnHalfYrPos IsoOvOnHalfYrPraw
IsoOvOnNinetyMean IsoOvOnNinetyMed IsoOvOnNinetyP IsoOvOnNinetyPos IsoOvOnNinetyPraw IsoOvOnOneYrMean
IsoOvOnOneYrMed IsoOvOnOneYrP IsoOvOnOneYrPos IsoOvOnOneYrPraw IsoOvOnSevenMean IsoOvOnSevenMed
IsoOvOnSevenP IsoOvOnSevenPos IsoOvOnSevenPraw IsoOvOnThirtyMean IsoOvOnThirtyMed IsoOvOnThirtyP
IsoOvOnThirtyPos IsoOvOnThirtyPraw KillN LagHalf LagNinety LagSeven LagThirty LagYear LowTarget MatchTol
MidSSP NlaEnd NlaFirst NlaLfeAnoxChl NlaLfeAnoxChlP NlaLfeAnoxCol NlaLfeAnoxColP NlaLfeDOChl NlaLfeDOChlP
NlaLfeDOCol NlaLfeDOColP NlaLfeH17Chl NlaLfeH17ChlP NlaLfeH17Col NlaLfeH17ColP NlaLfeTbotChl
NlaLfeTbotChlP NlaLfeTbotCol NlaLfeTbotColP NlaLfeVisits NlaLfeZthChl NlaLfeZthChlP NlaLfeZthCol
NlaLfeZthColP NlaRepLakes NlaRepSpanMax NlaRepSpanMed NlaTwfeAnoxChl NlaTwfeAnoxChlP NlaTwfeAnoxCol
NlaTwfeAnoxColP NlaTwfeDOChl NlaTwfeDOChlP NlaTwfeDOCol NlaTwfeDOColP NlaTwfeH17Chl NlaTwfeH17ChlP
NlaTwfeH17Col NlaTwfeH17ColP NlaTwfeTbotChl NlaTwfeTbotChlP NlaTwfeTbotCol NlaTwfeTbotColP NlaTwfeVisits
NlaTwfeZthChl NlaTwfeZthChlP NlaTwfeZthCol NlaTwfeZthColP NzTimeOR OptFolds OptTailHi OptTailLo OxyLimit
ParP ParR PulseAmp PulseDays RankHi RankLo RepeatDepth RootZero SearchEnd SearchStart SimIceCovMean
SimIceCovN SimIceCovP SimIceCovPos SimIceFreeMean SimIceFreeN SimIceFreeP SimIceFreePos SimVersion
SodMaxDampPct SodPrescHalf SodPrescHigh SodPrescMax SodPrescQtr SodPrescZero SodRealHalf SodRealHiHalf
SodRealHiHigh SodRealHiMax SodRealHiQtr SodRealHiZero SodRealHigh SodRealLoHalf SodRealLoHigh
SodRealLoMax SodRealLoQtr SodRealLoZero SodRealMax SodRealQtr SodRealZero SpaceChem SpaceDepth SpinYear
StepSim SurvP SwP SwSlope TargetDelta TargetHeat Thin TrainR WesternN WindGrid WindowAfter YearEarly
YearLate YearMiddle YearRef IceGateIceFreeN IceGateMaxIceOverall IceGateMinOpenGap IceGateNearIceDays
IceGateNearIceM IceGateNearQnet IceGatePrimIceDays IceGatePrimIceFrac IceGatePrimIceM IceGatePrimQnet
IceGateSeasonalIceN IceGateWeakIceDays IceGateWeakIceFrac IceGateWeakIceM IceGateWeakQnet
""".split())
CALL = re.compile(r"\\(VT?)\s*\{([^{}]*)\}")
COMMENT = re.compile(r"(?<!\\)(?:\\\\)*%")
CONTACT = r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|file:/{3}|[A-Za-z]:[\\/]Users[\\/]"
IDENTITY = re.compile(CONTACT + r"|Quan05|consortium|OxyStrata", re.I)
BLIND = re.compile(r"v(?:11|12)|to[d]o|dr[a]ft|fix[m]e", re.I)
BUNDLE_VERSION = re.compile(r"(?:\b(?:v(?:[5-9]|1[0-2])(?:\.\d+)?|V" + r"eleven|V" + r"twelve|v" + r"Twelve)\b|v(?:[5-9]|1[0-2])_)", re.I)
BINARY = {".exe", ".dll", ".ttf", ".otf", ".png", ".pdf", ".xlsx", ".docx", ".pptx"}
LOG_ERROR = re.compile(r"(?im)^!|(?:LaTeX|Package \S+|Class \S+) Warning:|Overfull \\[hv]box|Missing character:|undefined (?:reference|citation)")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_text(label, value, blind=False, bundle=False):
    regexes = [IDENTITY]
    if blind:
        regexes.append(BLIND)
    if bundle:
        regexes.append(BUNDLE_VERSION)
    for regex in regexes:
        hit = regex.search(value)
        require(not hit, f"Disclosure in {label}: {hit.group() if hit else ''}")


def scan_bundle(folder):
    require((folder/"README_REVIEWER.md").is_file(), f"Missing staged reviewer package at {folder}")
    counts = dict(files=0, text=0, office=0)
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        label = str(path.relative_to(folder))
        clean_text(label, label, bundle=True)
        suffix = path.suffix.lower()
        counts["files"] += 1
        if suffix in {".xlsx",".docx",".pptx"}:
            counts["office"] += 1
            with ZipFile(path) as archive:
                for inner in archive.namelist():
                    if inner.endswith((".xml",".rels")):
                        content = archive.read(inner).decode("utf8")
                        clean_text(label+"/"+inner, content, bundle=True)
                        if inner.startswith("docProps/"):
                            for el in ET.fromstring(content).iter():
                                if el.tag.rsplit("}",1)[-1] in ("creator","lastModifiedBy","Company","Manager"):
                                    require(not (el.text or "").strip(), f"Office identity property in {label}")
        elif suffix==".pdf":
            with pymupdf.open(path) as doc:
                clean_text(label, str(doc.metadata)+doc.get_xml_metadata(), bundle=True)
                for page in doc:
                    clean_text(label, page.get_text(), bundle=True)
        elif suffix not in BINARY:
            # Fail closed for unexpected files or encodings.
            content = path.read_text(encoding="utf-8-sig")
            clean_text(label, content, bundle=True)
            counts["text"] += 1
    require(counts["office"] and counts["text"], "Reviewer inputs incomplete")
    return counts


def check_logs(base, keys):
    log = base.with_suffix(".log").read_text(encoding="utf8", errors="replace")
    require(not LOG_ERROR.search(log), f"Typesetting warning/error in {base}.log")
    blg = base.with_suffix(".blg").read_text(errors="replace")
    require(not re.search(r"(?im)^Warning--|error message|I couldn't open",blg), f"BibTeX diagnostic in {base}")
    cited = set(re.findall(r"\\bibitem\{([^}]+)\}",base.with_suffix(".bbl").read_text(encoding="utf8")))
    require(cited==keys, f"Bibliography mismatch in {base}")
    return log


def check_figures():
    for n in range(1,6):
        stem = ROOT/"figures"/f"fig{n}_ng"
        for ext in (".pdf",".png"):
            canonical = stem.with_name(f"fig{n}_v12").with_suffix(ext)
            require(digest(stem.with_suffix(ext))==digest(canonical), f"Figure {n} copies differ")
        with pymupdf.open(stem.with_suffix(".pdf")) as doc:
            require(all(not doc.metadata[k] for k in ("author","creator","producer")),f"Figure {n} metadata")
            require(len(doc)==1 and doc[0].get_fonts() and doc[0].get_drawings() and not doc[0].get_images(), f"Figure {n} vector")
            width = doc[0].rect.width
        with Image.open(stem.with_suffix(".png")) as im:
            require(all(abs(d-300)<.05 for d in im.info["dpi"]) and abs(im.width-width*300/72)<=1, f"Figure {n} resolution")


def definitions():
    vals = {}
    for fname, original, family, prefix in [("values_primary","v11_values","V","StudyBase"),("values_extended","v12_values","VT","StudyExt")]:
        path = TEX/(fname+".tex")
        require(digest(path)==digest(TEX/(original+".tex")), f"Macro copies differ for {fname}")
        for name, value in re.findall(r"\\def\\csname "+prefix+r"(\w+)\\endcsname\{(.*)\}",path.read_text(encoding="utf8")):
            key=(family,name)
            require(key not in vals and value.strip() and value.strip().lower() not in {"nan","inf","-inf","none"},f"Invalid {key}")
            vals[key]=value
    missing = ORIGINAL_EXTENDED_KEYS - {k for f,k in vals if f=="VT"}
    require(not missing, f"Missing original extended definitions: {sorted(missing)}")
    return vals


def check_edition(lang, vals, work):
    stem = f"Manuscript_{lang}_DoubleBlind_NG"
    src = (TEX/(stem+".tex")).read_text(encoding="utf8")
    clean_text(stem,src,True)
    require(not re.search(r"\\(?:author|affiliation|thanks|email)\s*\{",src),stem)
    require(all(r"\input{"+k+".tex}" in src for k in ("values_primary","values_extended")),stem)
    require(not re.search(r"\\VT?\b", CALL.sub("", src)), "Unparsed numeric macro call in "+stem)
    calls=CALL.findall(src)
    used=sorted(set(calls))
    require(bool(calls) and set(used)<=vals.keys(), f"Missing values {set(used)-vals.keys()}")
    summary = re.search(r"\{\\bfseries (.*?)\\par\}",src.split(r"\begin{document}",1)[1],re.S).group(1)
    require(r"\cite" not in summary, "Lead contains citations")
    lead=CALL.sub(lambda m: vals[m.groups()],summary)
    if lang=="EN":
        words=len(re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b",lead))
    else:
        # ICU dictionary break iteration for unspaced Chinese via Windows NLS or PyICU.
        words=chinese_words(lead)
    require(words<=200,f"{lang} lead contains {words} words")
    keys={k for group in re.findall(r"\\citep\{([^}]+)\}",src) for k in group.split(",")}
    require({"SimstratRelease","Gaudard2019GMD","Hipsey2019GMD","BiwaKU1","MashuNIES","FiveStateFishkills","Tye2022LOL"}<=keys,"Missing field provenance")
    require(src.count(r"\label{tab:season}")==1, f"Missing seasonal table label in {lang}")
    require(re.findall(r"\\plate\{([1-5])\}", src)==list("12345"),stem)
    # Measure each actual expansion with XeTeX. A missing csname has zero width.
    probes=[]
    for i,(fam,key) in enumerate(used):
        expr="\\"+fam+"{"+key+"}"
        boxed=expr if "$" in vals[fam,key] else "$"+expr+"$"
        probes.append(r"\setbox0=\hbox{"+boxed+r"}\typeout{VALUE-"+str(i)+r"=\the\wd0}")
    wrapper=work/(lang+"-replay.tex")
    wrapper.write_text(r"\AtBeginDocument{\begingroup"+"\n"+"\n".join(probes)+"\n"+r"\endgroup}"+"\n"+r"\input{"+stem+".tex}", encoding="utf8")
    replay=compile_edition(lang,work,str(wrapper))
    log=check_logs(replay,keys)
    widths=re.findall(r"^VALUE-(\d+)=([.\d]+)pt",log,re.M)
    require(len(widths)==len(used) and all(float(w)>0 for i,w in widths),f"Empty expanded values in {lang}")
    target=ROOT/(stem+".pdf")
    require(digest(target)==digest(TEX/target.name),f"Root PDF mismatch {lang}")
    if (TEX/(stem+".log")).exists():
        check_logs(TEX/stem,keys)
    with pymupdf.open(target) as doc,pymupdf.open(replay) as ref:
        require(len(doc)==len(ref),f"Stale pagination in {lang}")
        require(all(not doc.metadata[k] for k in ("author","creator","producer")),f"PDF identity metadata {lang}")
        require(not doc.get_xml_metadata() and not doc.embfile_count(),stem)
        fonts={f[3] for page in doc for f in page.get_fonts()}
        families=["LibertinusSerif","NotoSans-"]
        if lang=="ZH":
            families.extend(["LXGWNeoZhiSong","NotoSansSC-Regular","NotoSansSC-Bold"])
        require(all(any(family in font for font in fonts) for family in families),f"Missing publication font in {lang}")
        clean_text(stem,str(doc.metadata),True)
        for p,r in zip(doc,ref):
            label=f"{lang} page {p.number+1}"
            txt=p.get_text()
            clean_text(label,txt,True)
            require("??" not in txt and "\ufffd" not in txt and not p.first_annot,label)
            require(p.get_text("words")==r.get_text("words") and p.get_pixmap(dpi=96).digest==r.get_pixmap(dpi=96).digest, f"PDF differs from regenerated values or figures: {label}")
            for link in p.get_links():
                clean_text(label,link.get("uri",""),True)
            bounds=p.rect+(-.25,-.25,.25,.25)
            require(all(bounds.contains(pymupdf.Rect(b[:4])) for b in p.get_text("blocks")),label)
        return dict(pages=len(doc),calls=len(calls),used=len(used),lead_words=words,sha256=digest(target)),Counter(calls),re.findall(r"\\citep\{([^}]+)\}",src)


def chinese_words(text):
    # The ICU C API ships with Windows 10+ and with libicu on Linux/macOS.
    import ctypes as c
    from ctypes.util import find_library
    lib=c.CDLL("icu.dll" if os.name=="nt" else find_library("icuuc"))
    def fn(name):
        for suffix in [""]+["_"+str(i) for i in range(100,49,-1)]:
            if hasattr(lib,name+suffix):
                return getattr(lib,name+suffix)
        raise RuntimeError("ICU break iterator unavailable")
    start,advance,status,close=map(fn,["ubrk_open","ubrk_next","ubrk_getRuleStatus","ubrk_close"])
    start.restype=c.c_void_p
    start.argtypes=[c.c_int,c.c_char_p,c.c_void_p,c.c_int,c.POINTER(c.c_int)]
    for f in (advance,status,close): f.argtypes=[c.c_void_p]
    buf=c.create_string_buffer(text.encode("utf-16-le")); err=c.c_int(0)
    it=start(1,b"zh",buf,len(buf.raw[:-1])//2,c.byref(err))
    require(it and err.value<=0, "ICU word segmentation failed")
    count=0
    try:
        while advance(it)!=-1:
            count+=status(it)>=100
    finally:
        close(it)
    return count


def check(skip_absent=False):
    subprocess.run([sys.executable,str(ROOT/"scripts/v12_report.py")],cwd=ROOT,check=True)
    require(digest(ROOT/"data/v11_gamma_star_unseen16_predictions_frozen.csv")==FROZEN,"Frozen predictions changed")
    for p in TEX.rglob("*.tex"):
        require(not COMMENT.search(p.read_text(encoding="utf8")),f"Unescaped percent in {p.name}")
    vals=definitions()
    check_figures()
    out={"definitions":len(vals),"frozen_sha256":FROZEN}
    pdfs=[ROOT/f"Manuscript_{l}_DoubleBlind_NG.pdf" for l in ("EN","ZH")]
    if skip_absent and not any(p.exists() or (TEX/p.name).exists() for p in pdfs):
        for path in TEX.glob("*_DoubleBlind_NG.tex"):
            text=path.read_text(encoding="utf8")
            clean_text(path.name,text,True)
            require(all(key in vals for key in CALL.findall(text)),f"Missing values in {path.name}")
        out["pdfs"]="absent"
    else:
        with tempfile.TemporaryDirectory() as tmp:
            en,en_calls,en_keys=check_edition("EN",vals,Path(tmp))
            zh,zh_calls,zh_keys=check_edition("ZH",vals,Path(tmp))
        require(en_calls==zh_calls and en_keys==zh_keys,"Bilingual coverage differs")
        out.update(EN=en,ZH=zh)
    folder=ROOT if (ROOT/"README_REVIEWER.md").is_file() else BUNDLE
    if folder.is_dir():
        out["reviewer_scan"]=scan_bundle(folder)
        if folder!=ROOT:
            for path in [*pdfs, *(TEX/f"values_{part}.tex" for part in ("primary","extended")),
                         *TEX.glob("*_DoubleBlind_NG.tex"), *(ROOT/"figures").glob("fig[1-5]_ng.*")]:
                other=folder/path.relative_to(ROOT)
                if path.suffix==".pdf" and path.parent.name=="figures":
                    # Cairo records wall-clock creation time on an otherwise identical render.
                    pattern=rb"/CreationDate\\s*\\(D:[^)]*\\)"
                    same=re.sub(pattern,b"",path.read_bytes())==re.sub(pattern,b"",other.read_bytes())
                else:
                    same=digest(path)==digest(other)
                require(same, f"Stale reviewer copy of {path.name}")
            for lang in ("EN","ZH"):
                fname=f"Manuscript_{lang}_DoubleBlind_NG.pdf"
                require(digest(folder/fname)==digest(folder/"tex"/fname),f"Reviewer PDF copies differ for {lang}")
    else:
        require(skip_absent and out.get("pdfs")=="absent","Reviewer archive absent")
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-pdf-if-absent",action="store_true")
    print(json.dumps(check(parser.parse_args().skip_pdf_if_absent),indent=2))

