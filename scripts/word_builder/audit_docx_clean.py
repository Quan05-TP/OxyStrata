#!/usr/bin/env python3
"""Strict automated quality, zero-engineering-jargon, zero-markup-leak, zero-comment,
zero-revision, zero-Consolas, citation-coverage, image-count, alt-text, and bilingual
structural parity audit for '温氧英文.docx' and '温氧中文.docx'.
"""
from __future__ import annotations
import os, re, sys, zipfile
import xml.etree.ElementTree as ET
from docx import Document

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

STRAY_MD_PATTERNS = [
    (r"\*\*", "bold **"),
    (r"(?<!\w)\*[^*\s]", "italic *"),
    (r"`", "backtick `"),
    (r"\^[0-9\-–,]+\^", "sup ^...^"),
    (r"~[a-zA-Z0-9,]+~", "sub ~...~"),
]

# Engineering, pipeline, version, code-level, or stale artifacts forbidden in BOTH languages
FORBIDDEN_SHARED_REGEX = [
    (r"\bv6\b", "version tag v6"),
    (r"\bv5\b", "version tag v5"),
    (r"\bRoute\s*A\b", "internal Route A"),
    (r"\bModule\s*B\b", "internal Module B"),
    (r"\bP0[-–]", "priority tag P0"),
    (r"\bExp\s*[123]\b", "internal Exp 1/2/3"),
    (r"data/v6_", "raw CSV path data/v6_"),
    (r"scripts/v6_nw", "raw script path"),
    (r"Absorption\.dat", "code filename Absorption.dat"),
    (r"DateOffset", "pandas DateOffset"),
    (r"np\.interp", "numpy np.interp"),
    (r"linear_sum_assignment", "scipy linear_sum_assignment"),
    (r"default_0\.55", "code tag default_0.55"),
    (r"bit-for-bit", "software jargon bit-for-bit"),
    (r"\bCTRL\b", "code token CTRL"),
    (r"rw0\+sn", "shorthand rw0+sn"),
    (r"\b\d+\.\d+e[+-]\d{2}\b", "programmer scientific notation (e.g. 1.1e-07)"),
    (r"KO2\s*=\s*0\.25|K_?O2\s*=\s*0\.25", "wrong KO2 = 0.25"),
    (r"1,001 casts", "wrong sampling unit 1,001 casts"),
]

FORBIDDEN_ZH_PHRASES = [
    "统计上为零",
    "完全吻合",
    "括号界定",
    "海冰",
    "显著优于",
    "真实连续基线",
    "86,454",
    "649 湖",
    "596 湖",
    "11,216",
    "纳木错",
    "2015–2094",
    "±25%",
    "1 与 85 m",
    "震后",
    "0–14 d",
    "0–14 天",
    "生产协议",
    "审计队列",
    "审计",
    "台账",
    "建档",
    "闭环",
    "模块 B",
    "实验一",
    "实验二",
    "实验三",
    "路线A",
    "值得注意的是",
    "综上所述",
    "不难发现",
    "赋能",
]

FORBIDDEN_EN_PHRASES = [
    "86,454",
    "649-lake",
    "649 unique",
    "596-lake",
    "596 unique",
    "11,216",
    "Nam Co",
    "Leave-NTL-LTER-Out",
    "log-linear transfer",
    "2015–2094",
    "≥ 21.2 km",
    "±25%",
    "1 & 85 m",
    "85 m records",
    "below spring inventory",
    "solely on static",
    "0–14 d",
    "0–14-day",
    "production protocol",
    "audited cohort",
    "audit ledger",
    "workflow outputs is deprecated",
]


def _parse_citation_order(doc: Document) -> tuple[set[int], int]:
    """Collect all superscript citation numbers and verify strict order of first appearance before References."""
    cited = set()
    first_seen = []
    n_refs = 0
    in_refs = False
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt in ("References", "参考文献"):
            in_refs = True
            continue
        if in_refs:
            if re.match(r"^\d+\.\s", txt):
                n_refs += 1
            elif txt in ("Acknowledgements", "致谢"):
                in_refs = False
            continue
        for r in p.runs:
            if r.font.superscript:
                s = r.text.strip()
                if re.fullmatch(r"[0-9,\-–\s]+", s):
                    for part in re.split(r"[,\s]+", s):
                        if not part:
                            continue
                        if "–" in part or "-" in part:
                            a, b = re.split(r"[–\-]", part)
                            if a.isdigit() and b.isdigit():
                                for k in range(int(a), int(b) + 1):
                                    if k not in cited:
                                        cited.add(k); first_seen.append(k)
                        elif part.isdigit():
                            k = int(part)
                            if k not in cited:
                                cited.add(k); first_seen.append(k)
    # Check monotonic first-appearance order across main text + methods + availability
    assert first_seen == list(range(1, len(first_seen) + 1)), f"Citations not in order of first appearance: {first_seen[:15]}"
    return cited, n_refs


def audit_docx(path: str, lang: str):
    assert os.path.exists(path), f"Missing {path}"
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        assert "word/comments.xml" not in names, f"{path}: contains word/comments.xml!"
        doc_xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
        assert "<w:ins " not in doc_xml and "<w:del " not in doc_xml, f"{path}: contains tracked changes!"
        assert "Consolas" not in doc_xml, f"{path}: contains monospace Consolas code font!"
        media = [n for n in names if n.startswith("word/media/")]
        root_el = ET.fromstring(doc_xml.encode("utf-8"))
        ns = {"wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"}
        docPrs = root_el.findall(".//wp:docPr", ns)
        n_alt = sum(1 for d in docPrs if d.attrib.get("descr", "").strip())

    doc = Document(path)
    all_texts = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                all_texts.append(cell.text)
    joined = "\n".join(all_texts)

    # Zero accidental unpaired ~ subscript toggles (longest valid subscript is 'late-summer,min' = 15 chars)
    bad_subs = []
    for i, p in enumerate(doc.paragraphs):
        for r in p.runs:
            if r.font.subscript and len(r.text) > 16:
                bad_subs.append(f"P{i}: {r.text[:40]!r}")
    for ti, t in enumerate(doc.tables):
        for ri, row in enumerate(t.rows):
            for ci, cell in enumerate(row.cells):
                for p in cell.paragraphs:
                    for r in p.runs:
                        if r.font.subscript and len(r.text) > 16:
                            bad_subs.append(f"T{ti}R{ri}C{ci}: {r.text[:40]!r}")
    assert not bad_subs, f"{path}: accidental subscript run(s) detected (literal ~ bug!): {bad_subs[:5]}"

    # Zero stray markdown tokens
    leaks = []
    for pat, lbl in STRAY_MD_PATTERNS:
        m = re.search(pat, joined)
        if m:
            ctx = joined[max(0, m.start() - 25):min(len(joined), m.end() + 25)].replace("\n", " ")
            leaks.append(f"{lbl}: '{ctx}'")
    assert not leaks, f"{path} stray markdown leaks: {leaks[:5]}"

    # Zero engineering / version / code regexes
    for pat, lbl in FORBIDDEN_SHARED_REGEX:
        m = re.search(pat, joined)
        if m:
            ctx = joined[max(0, m.start() - 25):min(len(joined), m.end() + 25)].replace("\n", " ")
            raise AssertionError(f"{path}: forbidden engineering artifact ({lbl}): '{ctx}'")

    # Language-specific forbidden phrases
    if lang == "zh":
        for bad in FORBIDDEN_ZH_PHRASES:
            assert bad not in joined, f"{path}: forbidden ZH phrase '{bad}' found!"
    else:
        for bad in FORBIDDEN_EN_PHRASES:
            assert bad not in joined, f"{path}: forbidden EN phrase '{bad}' found!"

    # Zero stale v5 cohort counts
    for stale in ["261 audited", "261-lake", "139-lake", "261 湖", "139 湖探测", "139 湖光学"]:
        assert stale not in joined, f"{path}: stale cohort phrase '{stale}' found!"

    # All references cited in exact order of first appearance
    cited, n_refs = _parse_citation_order(doc)
    missing_refs = sorted(set(range(1, n_refs + 1)) - cited)
    assert not missing_refs, f"{path}: uncited references: {missing_refs}"

    return {
        "file": os.path.basename(path),
        "size_mb": round(os.path.getsize(path) / 1e6, 2),
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "images": len(media),
        "alt_texts": n_alt,
        "refs_total": n_refs,
        "refs_cited": len(cited),
        "consolas_runs": 0,
        "comments": 0,
        "tracked_changes": 0,
        "stray_md": 0,
    }


def main():
    en_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "温氧英文.docx")
    zh_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "温氧中文.docx")
    en = audit_docx(en_path, "en")
    zh = audit_docx(zh_path, "zh")
    print("[EN AUDIT]", en)
    print("[ZH AUDIT]", zh)
    assert en["images"] == 15 and zh["images"] == 15, f"Expected 15 embedded images, got EN={en['images']}, ZH={zh['images']}"
    assert en["alt_texts"] == 15 and zh["alt_texts"] == 15, f"Expected 15 alt-texts, got EN={en['alt_texts']}, ZH={zh['alt_texts']}"
    assert en["tables"] == zh["tables"], f"Table count mismatch: EN={en['tables']} vs ZH={zh['tables']}"
    print(f"[PASS] Both bilingual Word manuscripts passed ALL zero-jargon, zero-Consolas, {en['refs_cited']}/{en['refs_total']}-citation, zero-comment, zero-revision, zero-markup, 15-image, alt-text, and structural parity checks!")


if __name__ == "__main__":
    main()
