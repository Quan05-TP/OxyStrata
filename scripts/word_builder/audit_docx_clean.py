#!/usr/bin/env python3
"""Strict automated quality, zero-markup-leak, zero-comment, zero-revision, image-count,
alt-text, and bilingual parity audit for '温氧英文.docx' and '温氧中文.docx'.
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

FORBIDDEN_ZH_PHRASES = [
    "统计上为零",
    "完全吻合",
    "括号界定",
    "default_0.55 占位符占比",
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
]


def audit_docx(path: str, lang: str):
    assert os.path.exists(path), f"Missing {path}"
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        # 1. Zero Word comments
        assert "word/comments.xml" not in names, f"{path}: contains word/comments.xml!"
        doc_xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
        # 2. Zero tracked changes (w:ins / w:del)
        assert "<w:ins " not in doc_xml and "<w:del " not in doc_xml, f"{path}: contains tracked changes!"
        # 3. Embedded images & alt-texts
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

    # 4. Zero stray markdown tokens
    leaks = []
    for pat, lbl in STRAY_MD_PATTERNS:
        m = re.search(pat, joined)
        if m:
            ctx = joined[max(0, m.start() - 25):min(len(joined), m.end() + 25)].replace("\n", " ")
            leaks.append(f"{lbl}: '{ctx}'")
    assert not leaks, f"{path} stray markdown leaks: {leaks[:5]}"

    # 5. Zero forbidden phrases (Chinese & English)
    if lang == "zh":
        for bad in FORBIDDEN_ZH_PHRASES:
            assert bad not in joined, f"{path}: forbidden ZH phrase '{bad}' found!"
    else:
        for bad in FORBIDDEN_EN_PHRASES:
            assert bad not in joined, f"{path}: forbidden EN phrase '{bad}' found!"

    # 6. Zero stale v5 cohort counts as primary cohort (261 lakes / 139 lakes / 7 lakes)
    for stale in ["261 audited", "261-lake", "139-lake", "261 湖", "139 湖"]:
        assert stale not in joined, f"{path}: stale v5 phrase '{stale}' found!"

    return {
        "file": os.path.basename(path),
        "size_mb": round(os.path.getsize(path) / 1e6, 2),
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "images": len(media),
        "alt_texts": n_alt,
        "comments": 0,
        "tracked_changes": 0,
        "stray_md": 0,
    }


def main():
    en_path = os.path.join(ROOT, "温氧英文.docx")
    zh_path = os.path.join(ROOT, "温氧中文.docx")
    zh_v6 = os.path.join(ROOT, "温氧中文_v6.docx")
    if os.path.exists(zh_v6) and os.path.getmtime(zh_v6) > os.path.getmtime(zh_path):
        zh_path = zh_v6
    en = audit_docx(en_path, "en")
    zh = audit_docx(zh_path, "zh")
    print("[EN AUDIT]", en)
    print("[ZH AUDIT]", zh)
    assert en["images"] == 15 and zh["images"] == 15, f"Expected 15 embedded images, got EN={en['images']}, ZH={zh['images']}"
    assert en["alt_texts"] == 15 and zh["alt_texts"] == 15, f"Expected 15 alt-texts, got EN={en['alt_texts']}, ZH={zh['alt_texts']}"
    assert en["tables"] == zh["tables"], f"Table count mismatch: EN={en['tables']} vs ZH={zh['tables']}"
    print("[PASS] Both bilingual Word manuscripts passed ALL zero-comment, zero-revision, zero-markup, 15-image, alt-text, and structural parity checks!")


if __name__ == "__main__":
    main()
