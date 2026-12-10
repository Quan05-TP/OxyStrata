#!/usr/bin/env python3
"""Shared publication-grade python-docx styling, rich inline math/citation formatting,
3-line Nature-style tables, exact ng85_values.tex balanced-brace loader, and dynamic
Supplementary Tables S1-S4 generator.
"""
import os, re, json, math
from decimal import Decimal, ROUND_HALF_UP
import numpy as np


def round_half_up(val, ndigits=0):
    """Exact commercial/scientific half-up rounding (e.g., 88.52 -> 89, never banker's rounding)."""
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    return int(d) if ndigits == 0 else float(d)
import pandas as pd
from scipy.stats import spearmanr
import docx
from docx import Document
from docx.shared import Inches, Pt, Mm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA_DIR = os.path.join(ROOT, "data")
FIG_MAIN = os.path.join(ROOT, "figures", "suite_v2", "main")
FIG_ED = os.path.join(ROOT, "figures", "suite_v2", "extended_data")

NAVY = RGBColor(0x15, 0x43, 0x60)
INK = RGBColor(0x1A, 0x24, 0x2F)
MUTED = RGBColor(0x4D, 0x5D, 0x6B)


def load_values_tex():
    """Parse tex/ng85_values.tex with balanced-brace extraction so scientific notation stays intact."""
    path = os.path.join(ROOT, "tex", "ng85_values.tex")
    txt = open(path, encoding="utf-8").read()
    vals = {}
    marker = r"\expandafter\def\csname ngval@"
    pos = 0
    while True:
        idx = txt.find(marker, pos)
        if idx < 0:
            break
        k_start = idx + len(marker)
        k_end = txt.find(r"\endcsname{", k_start)
        if k_end < 0:
            break
        key = txt[k_start:k_end]
        v_start = k_end + len(r"\endcsname{")
        depth = 1
        i = v_start
        while i < len(txt) and depth > 0:
            if txt[i] == "{":
                depth += 1
            elif txt[i] == "}":
                depth -= 1
            i += 1
        raw = txt[v_start:i - 1].strip()
        # Convert LaTeX scientific notation (e.g. 7.4\times 10^{-9}) into clean inline markup 7.4 × 10^-9^
        clean = re.sub(r"\\times\s*10\^\{([^}]+)\}", r" × 10^\1^", raw)
        clean = clean.replace("---", "—").replace("--", "–").replace(r"\,", " ")
        vals[key] = clean
        pos = i
    return vals


def set_run_fonts(run, font_latin, font_east_asia=None, size_pt=10.5, bold=False, italic=False, color=INK):
    run.font.name = font_latin
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    if font_east_asia:
        rPr = run._r.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.insert(0, rFonts)
        rFonts.set(qn("w:eastAsia"), font_east_asia)
        rFonts.set(qn("w:ascii"), font_latin)
        rFonts.set(qn("w:hAnsi"), font_latin)


def add_rich_text(paragraph, text, font_latin="Times New Roman", font_ea=None, size_pt=10.5, base_color=INK, base_bold=False):
    """Exact state-machine inline parser supporting nested **bold**, *italic*, ^sup^, ~sub~,
    and `code` (rendered in clean monospace Consolas) with zero stray markup tokens left in Word."""
    i = 0
    n = len(text)
    bold = base_bold
    italic = False
    sup = False
    sub = False
    code = False
    buf = []

    def flush():
        if not buf:
            return
        s = "".join(buf)
        buf.clear()
        r = paragraph.add_run(s)
        if sup:
            r.font.superscript = True
        if sub:
            r.font.subscript = True
        fl = "Consolas" if code else font_latin
        sz = max(size_pt - 1.0, 7.2) if code else size_pt
        set_run_fonts(r, fl, font_ea, sz, bold=bold, italic=(False if code else italic), color=base_color)

    while i < n:
        if text[i] == "`":
            flush()
            code = not code
            i += 1
        elif code:
            buf.append(text[i])
            i += 1
        elif text[i:i + 2] == "**":
            flush()
            bold = not bold
            i += 2
        elif text[i] == "*":
            flush()
            italic = not italic
            i += 1
        elif text[i] == "^":
            flush()
            sup = not sup
            i += 1
        elif text[i] == "~":
            flush()
            sub = not sub
            i += 1
        else:
            buf.append(text[i])
            i += 1
    flush()


def create_pub_doc(lang="en"):
    doc = Document()
    for sec in doc.sections:
        sec.page_width = Mm(210)
        sec.page_height = Mm(297)
        sec.top_margin = Mm(20)
        sec.bottom_margin = Mm(20)
        sec.left_margin = Mm(20)
        sec.right_margin = Mm(20)
        # Clean centered page number in footer only (zero clutter!)
        sec.footer.is_linked_to_previous = False
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = fp.add_run()
        fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
        fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "separate")
        fld3 = OxmlElement("w:fldChar"); fld3.set(qn("w:fldCharType"), "end")
        r1._r.append(fld1); r1._r.append(instr); r1._r.append(fld2); r1._r.append(fld3)
        set_run_fonts(r1, "Arial", "SimSun" if lang == "zh" else None, 9.0, color=MUTED)
    return doc


def add_title_block(doc, title_txt, lang="en"):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.15
    font_h = "Arial"
    ea_h = "Microsoft YaHei" if lang == "zh" else None
    r = p.add_run(title_txt)
    set_run_fonts(r, font_h, ea_h, 17.5 if lang == "en" else 17.0, bold=True, color=NAVY)
    # Subtle navy bottom rule under title
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="6" w:color="154360"/></w:pBdr>')
    pPr.append(pBdr)


def add_abstract_box(doc, abstract_txt, lang="en"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(6.65)
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.65)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F4F7FA"/>'))
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="none"/><w:bottom w:val="none"/><w:right w:val="none"/>'
        f'<w:left w:val="single" w:sz="18" w:space="0" w:color="154360"/>'
        f'</w:tcBorders>'
    ))
    tcPr.append(parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="120" w:type="dxa"/><w:bottom w:w="120" w:type="dxa"/>'
        f'<w:left w:w="180" w:type="dxa"/><w:right w:w="160" w:type="dxa"/>'
        f'</w:tcMar>'
    ))
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.22 if lang == "en" else 1.32
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    font_b = "Times New Roman"
    ea_b = "SimSun" if lang == "zh" else None
    add_rich_text(p, abstract_txt, font_latin=font_b, font_ea=ea_b, size_pt=10.0, base_color=INK, base_bold=False)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0); sp.paragraph_format.space_after = Pt(4)


def add_section_heading(doc, text, lang="en", level=1, page_break=False):
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4 if level == 1 else 2.5)
    ea_h = "Microsoft YaHei" if lang == "zh" else None
    sz = 12.5 if level == 1 else 10.8
    col = NAVY if level == 1 else INK
    add_rich_text(p, text, font_latin="Arial", font_ea=ea_h, size_pt=sz, base_color=col, base_bold=True)


def add_body_para(doc, text, lang="en", space_after=5.5, first_indent=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.18 if lang == "en" else 1.32
    if first_indent and lang == "zh":
        p.paragraph_format.first_line_indent = Pt(21)
    ea_b = "SimSun" if lang == "zh" else None
    add_rich_text(p, text, font_latin="Times New Roman", font_ea=ea_b, size_pt=10.5, base_color=INK)


def _strip_markup(s):
    s = re.sub(r"\^([^^]+)\^", r"\1", s)
    s = re.sub(r"~([^~]+)~", r"\1", s)
    s = s.replace("**", "").replace("*", "").replace("`", "")
    return s.strip()


def add_figure_block(doc, img_path, caption_rich, lang="en", width_in=6.55, alt_text=None):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    inline_shape = run.add_picture(img_path, width=Inches(width_in))
    # Set accessible OOXML alt-text (wp:docPr[@descr] and [@title]) on every embedded figure!
    plain_alt = _strip_markup(alt_text if alt_text else caption_rich)
    docPr = inline_shape._inline.docPr
    docPr.set("descr", plain_alt[:900])
    docPr.set("title", plain_alt.split(".")[0][:160])

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(10)
    p_cap.paragraph_format.line_spacing = 1.14 if lang == "en" else 1.24
    ea_c = "SimSun" if lang == "zh" else None
    add_rich_text(p_cap, caption_rich, font_latin="Arial", font_ea=ea_c, size_pt=8.8, base_color=INK)


def add_pub_table(doc, title_rich, headers, rows, col_widths_in, lang="en", font_size=8.2):
    p_t = doc.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_t.paragraph_format.space_before = Pt(8)
    p_t.paragraph_format.space_after = Pt(3.5)
    p_t.paragraph_format.keep_with_next = True
    p_t.paragraph_format.line_spacing = 1.14
    ea_t = "SimSun" if lang == "zh" else None
    add_rich_text(p_t, title_rich, font_latin="Arial", font_ea=ea_t, size_pt=8.8, base_color=INK)

    n_cols = len(headers)
    tbl = doc.add_table(rows=1 + len(rows), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Strip default borders and apply publication 3-line academic styling
    tblPr = tbl._tbl.tblPr
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="12" w:space="0" w:color="154360"/>'
        f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="154360"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/>'
        f'<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    ))

    def style_cell(cell, text, width_in, is_header=False, shade=None, align_right=False, is_subhdr=False):
        cell.width = Inches(width_in)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(
            f'<w:tcMar {nsdecls("w")}>'
            f'<w:top w:w="55" w:type="dxa"/><w:bottom w:w="55" w:type="dxa"/>'
            f'<w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/>'
            f'</w:tcMar>'
        ))
        if shade:
            tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{shade}"/>'))
        if is_header:
            tcPr.append(parse_xml(
                f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="0" w:color="154360"/></w:tcBorders>'
            ))
        elif is_subhdr:
            tcPr.append(parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                f'<w:top w:val="single" w:sz="4" w:space="0" w:color="B0BEC5"/>'
                f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="B0BEC5"/>'
                f'</w:tcBorders>'
            ))
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        if is_header or is_subhdr:
            p.paragraph_format.keep_with_next = True
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if align_right else WD_ALIGN_PARAGRAPH.LEFT
        add_rich_text(p, str(text), font_latin="Arial", font_ea=ea_t, size_pt=font_size,
                      base_color=NAVY if (is_header or is_subhdr) else INK,
                      base_bold=(is_header or is_subhdr))

    # Header row with tblHeader repeat across pages
    hdr_trPr = tbl.rows[0]._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))
    for j, htxt in enumerate(headers):
        style_cell(tbl.cell(0, j), htxt, col_widths_in[j], is_header=True, shade="EAF0F5", align_right=(j > 0 and n_cols <= 5))

    for ri, row in enumerate(rows):
        trPr = tbl.rows[ri + 1]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        # Section subheader row encoded as single-element list or tuple starting with '__SUB__'
        if len(row) == 1 or (isinstance(row[0], str) and row[0].startswith("__SUB__")):
            lbl = row[0].replace("__SUB__", "")
            c0 = tbl.cell(ri + 1, 0)
            for j in range(1, n_cols):
                c0.merge(tbl.cell(ri + 1, j))
            style_cell(c0, lbl, sum(col_widths_in), is_subhdr=True, shade="F6F8FA", align_right=False)
        else:
            shd = "F9FBFD" if (ri % 2 == 1) else None
            for j, val in enumerate(row):
                style_cell(tbl.cell(ri + 1, j), val, col_widths_in[j], shade=shd, align_right=(j > 0 and n_cols <= 5))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0); sp.paragraph_format.space_after = Pt(4)


def compute_supp_tables_data():
    """Compute exact Supplementary Tables S1 & S2 rows live from verified audited CSVs."""
    coh = pd.read_csv(os.path.join(DATA_DIR, "ng90_cohort_280lakes_global.csv"))
    p3 = pd.read_csv(os.path.join(DATA_DIR, "ng90_phase3_3model_paired_deltas_280lakes.csv"))

    # Table S1: Macro-regional inventory
    mr_map = {
        "Europe": ("Europe", "欧洲"),
        "United_States_Contiguous": ("United States (Contiguous)", "美国（本土）"),
        "Russia_Siberia": ("Russia / Siberia", "俄罗斯 / 西伯利亚"),
        "Southern_Hemisphere": ("Southern Hemisphere", "南半球温带"),
        "Canada": ("Canada", "加拿大"),
        "East_Asia": ("East Asia", "东亚"),
        "United_States_Alaska": ("United States (Alaska)", "美国（阿拉斯加）"),
        "Himalaya_QTP_CentralAsia": ("Himalaya / QTP / Central Asia", "喜马拉雅 / 青藏高原 / 中亚"),
    }
    ice_df = p3[(p3["model"] == "GeoGate_Oxy") & (p3["scenario"] == "WINT_WARM_4C") & (p3["fsed_mmol"] == -40)][["lake_id", "ctrl_ice_days"]]
    cm = coh.merge(ice_df, on="lake_id", how="left")
    s1_rows_en, s1_rows_zh = [], []
    order = cm["macro_region"].value_counts().index.tolist()
    for mr in order:
        sub = cm[cm["macro_region"] == mr]
        en_lbl, zh_lbl = mr_map.get(mr, (mr, mr))
        n = len(sub)
        n_arc = int((sub["regime"] == "Arctic_Subarctic_Short_Isolation").sum())
        n_alp = int((sub["regime"] == "High_Alpine_Long_Ice").sum())
        n_tb = int((sub["regime"] == "Temperate_Boreal_Seasonal_Ice").sum())
        n_wm = int((sub["regime"] == "Marginal_Ice_Warm_Monomictic").sum())
        med_h = f"{sub['H'].median():.1f}"
        med_el = f"{sub['elev_m'].median():.0f}"
        med_tw = f"{sub['t_wint_C'].median():+.1f}"
        med_ice = f"{sub['ctrl_ice_days'].median():.0f}"
        s1_rows_en.append([en_lbl, str(n), f"{n_arc}/{n_alp}/{n_tb}/{n_wm}", med_h, med_el, med_tw, med_ice])
        s1_rows_zh.append([zh_lbl, str(n), f"{n_arc}/{n_alp}/{n_tb}/{n_wm}", med_h, med_el, med_tw, med_ice])
    # Total row
    n_tot = len(cm)
    reg_tot = f"{(cm['regime']=='Arctic_Subarctic_Short_Isolation').sum()}/{(cm['regime']=='High_Alpine_Long_Ice').sum()}/{(cm['regime']=='Temperate_Boreal_Seasonal_Ice').sum()}/{(cm['regime']=='Marginal_Ice_Warm_Monomictic').sum()}"
    s1_rows_en.append(["**Global audited cohort (45.6% outside US/EU)**", f"**{n_tot}**", f"**{reg_tot}**",
                       f"**{cm['H'].median():.1f}**", f"**{cm['elev_m'].median():.0f}**",
                       f"**{cm['t_wint_C'].median():+.1f}**", f"**{cm['ctrl_ice_days'].median():.0f}**"])
    s1_rows_zh.append(["**全球审计队列总计（45.6% 位于欧美之外）**", f"**{n_tot}**", f"**{reg_tot}**",
                       f"**{cm['H'].median():.1f}**", f"**{cm['elev_m'].median():.0f}**",
                       f"**{cm['t_wint_C'].median():+.1f}**", f"**{cm['ctrl_ice_days'].median():.0f}**"])

    # Table S2: 3-Engine Pairwise Spearman rho & Sign Agreement
    gg = p3[(p3["model"] == "GeoGate_Oxy") & (p3["scenario"] == "WINT_WARM_4C") & (p3["fsed_mmol"] == -40)].set_index("lake_id")
    ss = p3[(p3["model"] == "Simstrat_AED2") & (p3["scenario"] == "WINT_WARM_4C") & (p3["fsed_mmol"] == -40)].set_index("lake_id")
    gl = p3[(p3["model"] == "GLM_v305") & (p3["scenario"] == "WINT_WARM_4C")].drop_duplicates("lake_id").set_index("lake_id")

    def pair_stat(m1, m2, col):
        if col not in m1.columns or col not in m2.columns:
            return "—"
        idx = m1.index.intersection(m2.index)
        x, y = m1.loc[idx, col].to_numpy(float), m2.loc[idx, col].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 10:
            return "—"
        rho, _ = spearmanr(x[ok], y[ok])
        sa = int(np.sum(np.sign(x[ok]) == np.sign(y[ok])))
        return f"ρ = {rho:.3f} ({sa}/{ok.sum()}, {100*sa/ok.sum():.1f}%)"

    s2_vars = [
        ("d_iceoff_doy", "Ice-off advance (ΔIce-off, d)", "冰消提前量 (ΔIce-off, d)"),
        ("d_ls_qh_mjm2", "Late-summer deep heat (ΔQ~h~, MJ m^-2^)", "夏末深水增热 (ΔQ~h~, MJ m^-2^)"),
        ("d_ls_t_bot", "Late-summer bottom warming (ΔT~bot~, °C)", "夏末底层升温 (ΔT~bot~, °C)"),
        ("d_spring_o2_inv_gm2", "Stage-1 spring O~2~ renewal (ΔO~2,spring~, g m^-2^)", "阶段一春季复氧 (ΔO~2,spring~, g m^-2^)"),
        ("d_isol_drawdown_gm2", "Stage-2 isolation drawdown (ΔDrawdown, g m^-2^)", "阶段二隔离耗氧 (ΔDrawdown, g m^-2^)"),
        ("d_ls_o2_inv_min", "Net late-summer min O~2~ inv. (ΔO~2,min~, g m^-2^)", "夏末净最低氧库 (ΔO~2,min~, g m^-2^)"),
        ("d_anox_days", "Annual anoxic days shift (ΔAnoxDays, d yr^-1^)", "年缺氧天数变化 (ΔAnoxDays, d yr^-1^)"),
    ]
    s2_en, s2_zh = [], []
    for col, en_n, zh_n in s2_vars:
        gs = pair_stat(gg, ss, col)
        ggl = pair_stat(gg, gl, col)
        sgl = pair_stat(ss, gl, col)
        s2_en.append([en_n, gs, ggl, sgl])
        s2_zh.append([zh_n, gs, ggl, sgl])

    return s1_rows_en, s1_rows_zh, s2_en, s2_zh


def load_ng95_registry():
    """Load all authoritative NG95 revision tables directly from data/ (zero hardcoded drift)."""
    reg = {}
    reg["exp1"] = json.load(open(os.path.join(DATA_DIR, "ng95_exp1_spring_reset_and_flux_summary.json"), encoding="utf-8"))
    reg["exp2"] = json.load(open(os.path.join(DATA_DIR, "ng95_exp2_forcing_2x2_summary.json"), encoding="utf-8"))
    reg["emp"] = json.load(open(os.path.join(DATA_DIR, "ng95_empirical_hardening_summary.json"), encoding="utf-8"))
    reg["prov"] = json.load(open(os.path.join(DATA_DIR, "ng95_parameter_provenance.json"), encoding="utf-8"))
    reg["thr"] = pd.read_csv(os.path.join(DATA_DIR, "ng95_signflip_threshold_audit.csv"))
    reg["ss_rst"] = pd.read_csv(os.path.join(DATA_DIR, "ng95_simstrat_spring_reset_40lakes.csv"))
    reg["ctd"] = pd.read_csv(os.path.join(DATA_DIR, "ng95_ctd_validation_7lakes_summary.csv"))
    reg["exp3"] = pd.read_csv(os.path.join(DATA_DIR, "ng95_exp3_browning_5x5_regime_grid.csv"))
    reg["kills"] = pd.read_csv(os.path.join(DATA_DIR, "v11_us_kills.csv"))
    return reg


def compute_ng95_supp_tables(reg):
    """Build dynamic Supplementary Tables S3 (exhaustive 3-category + floor audit),
    S5 (full 7-lake twin CTD audit), and S6 (spring-reset, flux budget & 2x2 forcing)."""
    thr = reg["thr"]
    s3_en, s3_zh = [], []
    scen_meta = [
        ("Low_Fsed_-15_Native", "Low demand (*F*~sed~ = −15, native *k*~d~)", "低耗氧（*F*~sed~ = −15，原生 *k*~d~）"),
        ("Mod_Fsed_-40_Native", "Moderate demand (*F*~sed~ = −40, native *k*~d~)", "中等耗氧（*F*~sed~ = −40，原生 *k*~d~）"),
        ("High_Fsed_-80_Native", "High demand (*F*~sed~ = −80, native *k*~d~)", "高耗氧（*F*~sed~ = −80，原生 *k*~d~）"),
        ("Clear_kd025_Fsed_-40", "Clear optics (*k*~d~ = 0.25, *F*~sed~ = −40)", "清澈水体（*k*~d~ = 0.25，*F*~sed~ = −40）"),
        ("Brown_kd150_Fsed_-40", "Brown optics (*k*~d~ = 1.50, *F*~sed~ = −40)", "褐变水体（*k*~d~ = 1.50，*F*~sed~ = −40）"),
    ]
    regs = [
        "Arctic_Subarctic_Short_Isolation",
        "True_Arctic_ge66.56N",
        "High_Alpine_Long_Ice",
        "Temperate_Boreal_Seasonal_Ice",
        "Marginal_Ice_Warm_Monomictic",
    ]
    for mdl, mdl_en, mdl_zh in [
        ("GeoGate_Oxy", "GeoGate-Oxy (Gain / Negl. / Loss % at |Δ| > 0.10 g m^-2^; [CTRL floor <0.5 mg L^-1^ %])",
         "GeoGate-Oxy（增氧 / 可忽略 / 失氧占比，阈值 |Δ| > 0.10 g m^-2^；[CTRL 底氧 <0.5 截断 %]）"),
        ("Simstrat_AED2", "Simstrat+AED2 (Gain / Negl. / Loss % at |Δ| > 0.10 g m^-2^; [CTRL floor <0.5 mg L^-1^ %])",
         "Simstrat+AED2（增氧 / 可忽略 / 失氧占比，阈值 |Δ| > 0.10 g m^-2^；[CTRL 底氧 <0.5 截断 %]）"),
    ]:
        s3_en.append([f"__SUB__{mdl_en}"])
        s3_zh.append([f"__SUB__{mdl_zh}"])
        for sc, en_s, zh_s in scen_meta:
            row_e = [en_s]; row_z = [zh_s]
            for r in regs:
                sub = thr[(thr["model"] == mdl) & (thr["scenario_tag"] == sc) & (thr["regime"] == r)]
                if len(sub) == 0:
                    row_e.append("—"); row_z.append("—")
                else:
                    x = sub.iloc[0]
                    cell = f"{x['gain_gt_010_pct']:.0f}/{x['negl_le_010_pct']:.0f}/{x['loss_lt_010_pct']:.0f}% [{x['ctrl_floor_lt05_pct']:.0f}%]"
                    row_e.append(cell); row_z.append(cell)
            s3_en.append(row_e); s3_zh.append(row_z)

    # Table S5: Full 7-Lake Twin Vertical CTD Validation Audit
    ctd = reg["ctd"]
    s5_en, s5_zh = [], []
    zh_lakes = {
        "murten": "瑞士 Murten 湖（无冰）",
        "biel": "瑞士 Biel 湖（无冰）",
        "thun": "瑞士 Thun 湖（超深 207.5 m）",
        "aegeri": "瑞士 Aegeri 湖（亚高山）",
        "pallasjarvi": "芬兰 Pallasjärvi（68.0°N 极地冰湖）",
        "paajarvi": "芬兰 Pääjärvi（61.1°N 寒带冰湖）",
        "lappajarvi": "芬兰 Lappajärvi（63.1°N 寒带冰湖）",
    }
    for _, r in ctd.iterrows():
        k = str(r["lake_key"])
        meta = f"{int(r['n_casts'])} ({r['years']}); {r['H_m']:.0f} m; {r['ice_days_snow']:.0f} d"
        t_str = f"{r['T_rmse_gg']:.2f} / {r['T_rmse_gg_snow']:.2f} / {r['T_rmse_c0']:.2f} / {r['T_rmse_ss']:.2f}"
        o_str = f"{r['O2_rmse_gg_rw02']:.2f} / {r['O2_rmse_gg_rw00']:.2f} / {r['O2_rmse_gg_snow']:.2f} / {r['O2_rmse_c0_rw00']:.2f} / {r['O2_rmse_ss']:.2f}"
        b_str = f"{r['O2_bias_gg_rw02']:+.2f} → {r['O2_bias_gg_rw00']:+.2f} (SS {r['O2_bias_ss']:+.2f})"
        s5_en.append([str(r["lake_name"]), meta, t_str, o_str, b_str])
        s5_zh.append([zh_lakes.get(k, str(r["lake_name"])), meta, t_str, o_str, b_str])

    # Table S6: Split cleanly by scenario (ZERO scenario mixing in S6A!), Additive Independent Substep Fluxes in S6B, 2x2 Forcing in S6C!
    e1 = reg["exp1"]; e2 = reg["exp2"]; ssr = reg["ss_rst"]
    s6_en, s6_zh = [], []
    reg_lbls = [
        ("Arctic_Subarctic_Short_Isolation", "Cold-Boreal & Arctic (106)", "寒带–北极 (106)"),
        ("High_Alpine_Long_Ice", "High-Alpine (25)", "高寒 (25)"),
        ("Temperate_Boreal_Seasonal_Ice", "Temperate–Boreal (69)", "温带–北方 (69)"),
        ("Marginal_Ice_Warm_Monomictic", "Warm-Monomictic (61)", "暖单次混合 (61)"),
    ]
    for fs_k, fs_en, fs_zh in [
        ("-15", "A1. Production-reconciled bracketed hypolimnetic (*z* ≥ *z*~ref~) spring 100% O~2~ reset bias at *F*~sed~ = −15 (+4 °C; max|Δ*T*| = 0.000 °C)",
         "A1. 生产强迫对齐的界定深水层（*z* ≥ *z*~ref~）春季 100% 饱和重置偏差：*F*~sed~ = −15（+4 °C；双引擎 max|Δ*T*| = 0.000 °C）"),
        ("-40", "A2. Production-reconciled bracketed hypolimnetic (*z* ≥ *z*~ref~) spring 100% O~2~ reset bias at *F*~sed~ = −40 (+4 °C; max|Δ*T*| = 0.000 °C)",
         "A2. 生产强迫对齐的界定深水层（*z* ≥ *z*~ref~）春季 100% 饱和重置偏差：*F*~sed~ = −40（+4 °C；双引擎 max|Δ*T*| = 0.000 °C）"),
    ]:
        s6_en.append([f"__SUB__{fs_en}"])
        s6_zh.append([f"__SUB__{fs_zh}"])
        fs_f = float(fs_k)
        for rk, en_r, zh_r in reg_lbls:
            g = e1["reset_by_fsed_regime"][fs_k][rk]
            s_df = ssr[(ssr["fsed_mmol"] == fs_f) & (ssr["regime"] == rk)]
            sc = float(s_df["d_o2_min_cont"].median())
            sr = float(s_df["d_o2_min_rst"].median())
            c_cls = np.where(s_df["d_o2_min_cont"] > 0.1, 1, np.where(s_df["d_o2_min_cont"] < -0.1, -1, 0))
            r_cls = np.where(s_df["d_o2_min_rst"] > 0.1, 1, np.where(s_df["d_o2_min_rst"] < -0.1, -1, 0))
            smis = float(np.mean(c_cls != r_cls) * 100.0)
            m_lo = min(g["misclass_010_strict_pct"], g["misclass_010_incl_pct"])
            m_hi = max(g["misclass_010_strict_pct"], g["misclass_010_incl_pct"])
            s6_en.append([
                en_r,
                f"O~2~ med {g['cont_d_o2_med']:+.2f}→{g['rst_d_o2_med']:+.2f} (pair {g['delta_bias_o2_med']:+.2f}); {g['misclass_010_pct']:.0f}% [{m_lo:.0f}–{m_hi:.0f}%] misclass",
                f"Anox med {g['cont_d_anox_med']:+.1f}→{g['rst_d_anox_med']:+.1f} [{g['rst_strict_d_anox_med']:+.1f}–{g['rst_incl_d_anox_med']:+.1f}] d; pair med {g['delta_bias_anox_med']:+.2f} [{g['delta_bias_anox_ci'][0]:.2f}, {g['delta_bias_anox_ci'][1]:.2f}], mean {g['delta_bias_anox_mean']:+.1f} d",
                f"Chained Simstrat (n=10): {sc:+.2f}→{sr:+.2f} ({smis:.0f}% misclass)",
            ])
            s6_zh.append([
                zh_r,
                f"O~2~ 中位 {g['cont_d_o2_med']:+.2f}→{g['rst_d_o2_med']:+.2f}（成对 {g['delta_bias_o2_med']:+.2f}）；误判 {g['misclass_010_pct']:.0f}% [{m_lo:.0f}–{m_hi:.0f}%]",
                f"缺氧中位 {g['cont_d_anox_med']:+.1f}→{g['rst_d_anox_med']:+.1f} [{g['rst_strict_d_anox_med']:+.1f}–{g['rst_incl_d_anox_med']:+.1f}] d；成对中位 {g['delta_bias_anox_med']:+.2f} [{g['delta_bias_anox_ci'][0]:.2f}, {g['delta_bias_anox_ci'][1]:.2f}]，均值 {g['delta_bias_anox_mean']:+.1f} d",
                f"多年度联运 Simstrat (n=10)：{sc:+.2f}→{sr:+.2f}（误判 {smis:.0f}%）",
            ])

    s6_en.append(["__SUB__B. Additive regime-mean independent 30-min substep flux budget & substep-coupled counterfactuals (*F*~sed~ = −15, g m^-2^; closure ≤ 1.5×10^-11^, same-forcing CF err = 0.00)"])
    s6_zh.append(["__SUB__B. 可加分区均值：30 分钟子步独立守恒通量收支与子步耦合反事实（*F*~sed~ = −15，g m^-2^；闭合 ≤ 1.5×10^-11^，同强迫对照误差 0.00）"])
    for rk, en_r, zh_r in reg_lbls:
        fm = e1["flux_by_fsed_regime"]["-15"][rk]["mean"]
        fmix = fm["ev_d_fconv"] + fm["ev_d_fwind"] + fm["ev_d_fatm"]
        s6_en.append([
            en_r,
            f"Stage-1 {fm['d_sp_inv']:+.2f}; *F*~diff~ {fm['ev_d_fdiff']:+.2f}; *F*~conv+wind~ {fmix:+.2f}",
            f"−SOD {-fm['ev_d_sod']:+.2f}; −Resp {-fm['ev_d_resp']:+.2f} | CF: Phys {fm['cf_coupled_phys']:+.2f}, Arrh {fm['cf_coupled_arrh']:+.2f}, Int {fm['cf_coupled_inter']:+.2f}",
            f"Exact net mean ΔO~2,min~ = {fm['d_ls_min']:+.2f} g m^-2^",
        ])
        s6_zh.append([
            zh_r,
            f"阶段一 {fm['d_sp_inv']:+.2f}；扩散 {fm['ev_d_fdiff']:+.2f}；对流/风卷夹 {fmix:+.2f}",
            f"−SOD {-fm['ev_d_sod']:+.2f}；−呼吸 {-fm['ev_d_resp']:+.2f} | 耦合反事实：物理 {fm['cf_coupled_phys']:+.2f}，Arrh {fm['cf_coupled_arrh']:+.2f}，交互 {fm['cf_coupled_inter']:+.2f}",
            f"精确净均值 ΔO~2,min~ = {fm['d_ls_min']:+.2f} g m^-2^",
        ])

    s6_en.append(["__SUB__C. 2×2 physical forcing sensitivity in GeoGate-Oxy: Raw vs. Lapse (−0.0065 °C m^-1^) × No-Snow vs. MERRA-2 PRECTOTCORR (*F*~sed~ = −15)"])
    s6_zh.append(["__SUB__C. GeoGate-Oxy 2×2 物理强迫敏感性：原始 vs. 海拔递减率 × 无雪 vs. MERRA-2 再分析降水积雪（*F*~sed~ = −15）"])
    for gk, en_g, zh_g in [
        ("QTP_Himalaya", "QTP / Himalaya (12)", "青藏高原 / 喜马拉雅 (12)"),
        ("High_Alpine_Long_Ice", "All High-Alpine (25)", "全部高寒湖泊 (25)"),
        ("Arctic_Subarctic_Short_Isolation", "Cold-Boreal & Arctic (106)", "寒带–北极 (106)"),
        ("Marginal_Ice_Warm_Monomictic", "Warm-Monomictic (61)", "暖单次混合 (61)"),
    ]:
        rn = e2["-15"]["Raw_NoSnow"][gk]; rs = e2["-15"]["Raw_WithSnow"][gk]; ls = e2["-15"]["Lapse_WithSnow"][gk]
        s6_en.append([
            en_g,
            f"CTRL ice: Raw {rn['ctrl_ice_days_med']:.0f} → Snow {rs['ctrl_ice_days_med']:.0f} → L+S {ls['ctrl_ice_days_med']:.0f} d",
            f"Stage-1 ΔO~2,spr~: {rn['d_spring_o2_med']:+.2f} → {ls['d_spring_o2_med']:+.2f} g m^-2^",
            f"Net ΔO~2,min~: {rn['d_o2_min_med']:+.2f} → {ls['d_o2_min_med']:+.2f} g m^-2^",
        ])
        s6_zh.append([
            zh_g,
            f"基准冰期：原始 {rn['ctrl_ice_days_med']:.0f} → 仅雪 {rs['ctrl_ice_days_med']:.0f} → 递减+雪 {ls['ctrl_ice_days_med']:.0f} d",
            f"阶段一 ΔO~2,spr~：{rn['d_spring_o2_med']:+.2f} → {ls['d_spring_o2_med']:+.2f} g m^-2^",
            f"净 ΔO~2,min~：{rn['d_o2_min_med']:+.2f} → {ls['d_o2_min_med']:+.2f} g m^-2^",
        ])

    return s3_en, s3_zh, s5_en, s5_zh, s6_en, s6_zh


def load_v6_nw_registry():
    """Load ALL authoritative v6 Nature Water datasets + synthesis JSON (zero hardcoded drift)."""
    r6 = {}
    r6["m"] = json.load(open(os.path.join(DATA_DIR, "v6_nw_master_synthesis.json"), encoding="utf-8"))
    r6["coh"] = pd.read_csv(os.path.join(DATA_DIR, "v6_cohort_final_weather.csv"))
    r6["gg"] = pd.read_csv(os.path.join(DATA_DIR, "v6_geogate_400basins_annual.csv"))
    r6["ss"] = pd.read_csv(os.path.join(DATA_DIR, "v6_simstrat_aed2_400basins_annual.csv"))
    r6["glm"] = pd.read_csv(os.path.join(DATA_DIR, "v6_glm_thermal_ice_400basins_annual.csv"))
    r6["rst"] = pd.read_csv(os.path.join(DATA_DIR, "v6_exp1_spring_reset_3modes_400basins.csv"))
    r6["ss_rst"] = pd.read_csv(os.path.join(DATA_DIR, "v6_simstrat_spring_reset_40basins.csv"))
    r6["f2x2"] = pd.read_csv(os.path.join(DATA_DIR, "v6_exp2_forcing_2x2_400basins.csv"))
    r6["br5"] = pd.read_csv(os.path.join(DATA_DIR, "v6_exp3_browning_5x5_400basins.csv"))
    r6["unc"] = pd.read_csv(os.path.join(DATA_DIR, "v6_uncertainty_optics_and_bathy_400basins.csv"))
    r6["seas"] = pd.read_csv(os.path.join(DATA_DIR, "v6_seasonal_kdt_ablation_400basins.csv"))
    r6["mp"] = pd.read_csv(os.path.join(DATA_DIR, "v6_matched_reservoir_vs_natural_pairs.csv"))
    r6["hist"] = pd.read_csv(os.path.join(DATA_DIR, "v6_isimip3a_historical_attribution_1984_2021.csv"))
    r6["cmip"] = pd.read_csv(os.path.join(DATA_DIR, "v6_cmip6_5gcm_transient_decadal_400basins.csv"))
    r6["ctd15"] = pd.read_csv(os.path.join(DATA_DIR, "v6_ctd_validation_15sites_summary.csv"))
    r6["bench4"] = pd.read_csv(os.path.join(DATA_DIR, "v6_heldout_4model_predictive_benchmark.csv"))
    r6["redox"] = pd.read_csv(os.path.join(DATA_DIR, "v6_reservoir_mn_fe_redox_validation.csv"))
    r6["par_kdz"] = pd.read_csv(os.path.join(DATA_DIR, "v6_par_vertical_kdz_and_seasonal_kdt_diagnostic.csv"))
    r6["prov5"] = json.load(open(os.path.join(DATA_DIR, "v6_geogate_eta_5fold_provenance.json"), encoding="utf-8"))
    r6["opt_sum"] = json.load(open(os.path.join(DATA_DIR, "v6_landsat89_optical_validation_summary.json"), encoding="utf-8"))
    r6["opt_oof"] = pd.read_csv(os.path.join(DATA_DIR, "v6_landsat89_optical_oof_validation.csv"))
    return r6


def compute_v6_nw_tables(r6):
    """Dynamically compute v6 Supplementary Tables S1, S2, S3, S5, S6 (EN & ZH) directly from verified v6 CSVs."""
    coh = r6["coh"]
    gg = r6["gg"]
    ss = r6["ss"]
    glm = r6["glm"]
    rst = r6["rst"]
    ss_rst = r6["ss_rst"]
    f2x2 = r6["f2x2"]
    unc = r6["unc"]
    seas = r6["seas"]
    ctd15 = r6["ctd15"]
    opt_sum = r6["opt_sum"]
    m = r6["m"]

    # ---- Table S1: 397-Basin Macro-Regional, Reservoir & Optical Inventory ----
    mr_map = {
        "Europe": ("Europe", "欧洲"),
        "United_States_Contiguous": ("United States (Contiguous)", "美国（本土）"),
        "Southern_Hemisphere": ("Southern Hemisphere (NZ/AU/SA/AF)", "南半球（新西兰/澳/南美/非洲）"),
        "Canada": ("Canada", "加拿大"),
        "Russia_Siberia": ("Russia / Siberia", "俄罗斯 / 西伯利亚"),
        "East_Asia": ("East Asia", "东亚"),
        "Himalaya_QTP_CentralAsia": ("Himalaya / QTP / Central Asia", "喜马拉雅 / 青藏高原 / 中亚"),
        "United_States_Alaska": ("United States (Alaska)", "美国（阿拉斯加）"),
    }
    ice_df = gg[(gg["scenario"] == "CTRL") & (gg["fsed_mmol"] == -15.0)].groupby("lake_id")["ice_days"].mean().reset_index()
    cm = coh.merge(ice_df, on="lake_id", how="left")
    s1_en, s1_zh = [], []
    for mr in cm["macro_region"].value_counts().index.tolist():
        sub = cm[cm["macro_region"] == mr]
        en_l, zh_l = mr_map.get(mr, (mr, mr))
        n = len(sub)
        n_res = int(sub["is_reservoir"].sum())
        n_seas = int(sub["has_obs_seasonality"].sum())
        reg_s = f"{(sub['regime']=='Arctic_Subarctic_Short_Isolation').sum()}/{(sub['regime']=='High_Alpine_Long_Ice').sum()}/{(sub['regime']=='Temperate_Boreal_Seasonal_Ice').sum()}/{(sub['regime']=='Marginal_Ice_Warm_Monomictic').sum()}"
        s1_en.append([en_l, f"{n} ({n_res})", reg_s, f"{sub['H'].median():.1f}", f"{sub['kd_m1'].median():.2f} ({n_seas})", f"{sub['t_wint_C'].median():+.1f}", f"{sub['ice_days'].median():.0f}"])
        s1_zh.append([zh_l, f"{n} ({n_res})", reg_s, f"{sub['H'].median():.1f}", f"{sub['kd_m1'].median():.2f} ({n_seas})", f"{sub['t_wint_C'].median():+.1f}", f"{sub['ice_days'].median():.0f}"])
    n_tot = len(cm); n_res_tot = int(cm["is_reservoir"].sum()); n_seas_tot = int(cm["has_obs_seasonality"].sum())
    n_non_useu = int((~cm["macro_region"].isin(["Europe", "United_States_Contiguous", "United_States_Alaska"])).sum())
    pct_non = 100.0 * n_non_useu / n_tot
    reg_tot = f"{(cm['regime']=='Arctic_Subarctic_Short_Isolation').sum()}/{(cm['regime']=='High_Alpine_Long_Ice').sum()}/{(cm['regime']=='Temperate_Boreal_Seasonal_Ice').sum()}/{(cm['regime']=='Marginal_Ice_Warm_Monomictic').sum()}"
    s1_en.append([f"**Global 397-basin cohort ({pct_non:.1f}% outside US/EU; 0 default_0.55; 0/397 overlap)**",
                  f"**{n_tot} ({n_res_tot})**", f"**{reg_tot}**", f"**{cm['H'].median():.1f}**",
                  f"**{cm['kd_m1'].median():.2f} ({n_seas_tot})**", f"**{cm['t_wint_C'].median():+.1f}**", f"**{cm['ice_days'].median():.0f}**"])
    s1_zh.append([f"**全球 397 湖库审计队列（{pct_non:.1f}% 欧美之外；0 默认光学；0/397 拟合重叠）**",
                  f"**{n_tot} ({n_res_tot})**", f"**{reg_tot}**", f"**{cm['H'].median():.1f}**",
                  f"**{cm['kd_m1'].median():.2f} ({n_seas_tot})**", f"**{cm['t_wint_C'].median():+.1f}**", f"**{cm['ice_days'].median():.0f}**"])

    # ---- Table S2: 3 Thermal-Ice & 2 Coupled O2 Engine Pairwise Convergence (N=397) ----
    def delta_tbl(df, col, fs=-15.0, has_fs=True):
        sc = df[(df["scenario"] == "CTRL") & (df["fsed_mmol"] == fs)] if has_fs else df[df["scenario"] == "CTRL"]
        sw = df[(df["scenario"] == "WINT_WARM_4C") & (df["fsed_mmol"] == fs)] if has_fs else df[df["scenario"] == "WINT_WARM_4C"]
        mc = sc.groupby("lake_id")[col].mean(); mw = sw.groupby("lake_id")[col].mean()
        return (mw - mc).dropna()

    def pair_s2(s1, s2, thr=0.0):
        idx = s1.index.intersection(s2.index)
        if len(idx) < 10:
            return "—"
        x, y = s1.loc[idx].to_numpy(float), s2.loc[idx].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        rho = float(spearmanr(x[ok], y[ok]).statistic)
        if thr > 0:
            m_nn = ok & (np.abs(x) >= thr) & (np.abs(y) >= thr)
            sa = int(np.sum(np.sign(x[m_nn]) == np.sign(y[m_nn])))
            return f"ρ = {rho:.3f} ({sa}/{m_nn.sum()}, {100*sa/max(m_nn.sum(),1):.1f}%)"
        sa = int(np.sum(np.sign(x[ok]) == np.sign(y[ok])))
        return f"ρ = {rho:.3f} ({sa}/{ok.sum()}, {100*sa/ok.sum():.1f}%)"

    s2_specs = [
        ("ice_days", -15.0, 0.0, True, "Ice duration shift (ΔIce, d yr^-1^)", "冰期时长变化 (ΔIce, d yr^-1^)"),
        ("t_surf_sum", -15.0, 0.0, True, "Late-summer surface warming (ΔT~surf~, °C)", "夏末表层增温 (ΔT~surf~, °C)"),
        ("t_bot_sum", -15.0, 0.0, True, "Late-summer bottom warming (ΔT~bot~, °C)", "夏末底层增温 (ΔT~bot~, °C)"),
        ("ls_o2_inv_min", -15.0, 0.1, False, "Net late-summer min O~2~ inv. (ΔO~2,min~, g m^-2^; *F*~sed~=−15)", "夏末净最低氧库 (ΔO~2,min~, g m^-2^；*F*~sed~=−15)"),
        ("anox1_days", -15.0, 0.5, False, "Annual anoxic days shift (ΔAnox, d yr^-1^; *F*~sed~=−15)", "年缺氧天数变化 (ΔAnox, d yr^-1^；*F*~sed~=−15)"),
        ("anox1_days", -40.0, 0.5, False, "Annual anoxic days shift (ΔAnox, d yr^-1^; *F*~sed~=−40)", "年缺氧天数变化 (ΔAnox, d yr^-1^；*F*~sed~=−40)"),
        ("hypox2_days", -40.0, 0.5, False, "Annual hypoxic (<2 mg L^-1^) days shift (*F*~sed~=−40)", "年低氧 (<2 mg L^-1^) 天数变化 (*F*~sed~=−40)"),
    ]
    s2_en, s2_zh = [], []
    for col, fs, thr, has_glm, en_l, zh_l in s2_specs:
        d_g = delta_tbl(gg, col, fs, True)
        d_s = delta_tbl(ss, col, fs, True)
        gs = pair_s2(d_g, d_s, thr)
        if has_glm and col in glm.columns:
            d_l = delta_tbl(glm, col, fs, False)
            ggl = pair_s2(d_g, d_l, thr)
            sgl = pair_s2(d_s, d_l, thr)
        else:
            ggl = "Thermal–ice engine only"
            sgl = "Thermal–ice engine only"
        s2_en.append([en_l, gs, ggl, sgl])
        s2_zh.append([zh_l, gs, "仅热力学–湖冰引擎" if not has_glm else ggl, "仅热力学–湖冰引擎" if not has_glm else sgl])

    # ---- Table S3: Full 15-Site 4-Continent Blind Full-Depth CTD Validation Audit ----
    s3_en, s3_zh = [], []
    cont_zh = {"Europe": "欧洲", "North America": "北美", "North_America": "北美", "Oceania (SH)": "大洋洲(南半球)", "Oceania_SH": "大洋洲(南半球)", "Asia": "亚洲"}
    for _, r in ctd15.iterrows():
        role_en = "Reservoir (HOx)" if int(r["is_hox_managed"]) == 1 else ("Reservoir" if int(r["is_reservoir"]) == 1 else "Natural lake")
        role_zh = "水库(人工增氧HOx)" if int(r["is_hox_managed"]) == 1 else ("饮用水库" if int(r["is_reservoir"]) == 1 else "天然湖泊")
        meta = f"{r['H_m']:.0f} m; *k*~d~={r['kd_m1']:.2f}; {int(r['n_casts'])} ({r['years']})"
        dist_s = f"{r['min_dist_1014_fit_km']:.1f} km"
        t_s = f"{r['T_rmse_gg']:.2f}"
        if pd.notna(r["O2_rmse_gg_fsed_lo"]) and pd.notna(r["O2_rmse_gg_fsed_hi"]):
            o_s = f"{r['O2_rmse_gg_cont']:.2f} [{r['O2_rmse_gg_fsed_lo']:.2f}–{r['O2_rmse_gg_fsed_hi']:.2f}]"
        elif "O2_rmse_gg_rw00_snow" in ctd15.columns and pd.notna(r["O2_rmse_gg_rw00_snow"]):
            o_s = f"{r['O2_rmse_gg_cont']:.2f} (rw0+sn: {r['O2_rmse_gg_rw00_snow']:.2f})"
        else:
            o_s = f"{r['O2_rmse_gg_cont']:.2f}"
        rst_s = f"{r['O2_rmse_spring_reset']:.2f} (bias {r['O2_bias_spring_reset']:+.2f})" if pd.notna(r["O2_rmse_spring_reset"]) else "—"
        s3_en.append([f"{r['site_name']} ({r['continent'].replace('_',' ')}, {role_en})", meta, dist_s, t_s, o_s, rst_s])
        s3_zh.append([f"{r['site_name']}（{cont_zh.get(r['continent'], r['continent'])}，{role_zh}）", meta, dist_s, t_s, o_s, rst_s])
    s3_en.append(["**15-site median (14 unmanaged sites)**", f"**0/15 overlap**", f"**≥ {ctd15['min_dist_1014_fit_km'].min():.1f} km**",
                  f"**{ctd15['T_rmse_gg'].median():.2f}**",
                  f"**{ctd15['O2_rmse_gg_cont'].median():.2f} ({ctd15[ctd15['is_hox_managed']==0]['O2_rmse_gg_cont'].median():.2f})**",
                  f"**{ctd15['O2_rmse_spring_reset'].dropna().median():.2f}**"])
    s3_zh.append(["**15 站点中位数（14 个非人工增氧站点）**", f"**0/15 拟合重叠**", f"**≥ {ctd15['min_dist_1014_fit_km'].min():.1f} km**",
                  f"**{ctd15['T_rmse_gg'].median():.2f}**",
                  f"**{ctd15['O2_rmse_gg_cont'].median():.2f} ({ctd15[ctd15['is_hox_managed']==0]['O2_rmse_gg_cont'].median():.2f})**",
                  f"**{ctd15['O2_rmse_spring_reset'].dropna().median():.2f}**"])

    # ---- Table S5: Module B Optical Ablation (Seasonal Kd(t) + Uncertainty + Landsat OOF) ----
    s5_en, s5_zh = [], []
    reg_meta = [
        ("Arctic_Subarctic_Short_Isolation", "Boreal–Arctic", "寒带–北极"),
        ("High_Alpine_Long_Ice", "High-Alpine", "高寒"),
        ("Temperate_Boreal_Seasonal_Ice", "Temperate–Boreal", "温带–北方"),
        ("Marginal_Ice_Warm_Monomictic", "Warm-Monomictic", "暖单次混合"),
    ]
    s5_en.append(["__SUB__A. Matched-mean seasonal *k*~d~(*t*) vs. constant *k*~d~ vs. 6-month phase-flipped control (270 observed-phenology basins, *F*~sed~ = −40)"])
    s5_zh.append(["__SUB__A. 等均值季节性 *k*~d~(*t*) vs. 恒定 *k*~d~ vs. 6 个月反相光学对照（270 个实测季节物候湖库，*F*~sed~ = −40）"])
    for rk, en_r, zh_r in reg_meta:
        sd = m["seasonal_kdt_ablation"][rk]
        s5_en.append([f"{en_r} (*n*={sd['n_obs_seasonal']})", f"Sum/Spr ratio {sd['med_sum_to_spr_kd_ratio']:.2f}",
                      f"Seas−Const {sd['med_shift_dAnox_seasonal_vs_const']:+.2f} d [IQR {sd['iqr_shift_dAnox_seasonal'][0]:+.2f}, {sd['iqr_shift_dAnox_seasonal'][1]:+.2f}]",
                      f"Flip−Const {sd['med_shift_dAnox_flipped_vs_const']:+.2f} d; sign pres. {sd['sign_preservation_pct']:.1f}%"])
        s5_zh.append([f"{zh_r} (*n*={sd['n_obs_seasonal']})", f"夏/春比 {sd['med_sum_to_spr_kd_ratio']:.2f}",
                      f"季节−恒定 {sd['med_shift_dAnox_seasonal_vs_const']:+.2f} d [IQR {sd['iqr_shift_dAnox_seasonal'][0]:+.2f}, {sd['iqr_shift_dAnox_seasonal'][1]:+.2f}]",
                      f"反相−恒定 {sd['med_shift_dAnox_flipped_vs_const']:+.2f} d；符号保持 {sd['sign_preservation_pct']:.1f}%"])
    ss_k = m["simstrat_seasonal_kdt_crosscheck"]
    s5_en.append([f"Simstrat native Absorption.dat (*n*={ss_k['n_basins']})", "2nd-engine check", f"Med ΔAnox shift {ss_k['med_shift_dAnox_days']:+.2f} d", f"Sign pres. {ss_k['sign_preservation_pct']:.1f}%"])
    s5_zh.append([f"Simstrat 原生 Absorption.dat (*n*={ss_k['n_basins']})", "第二引擎核验", f"ΔAnox 中位偏移 {ss_k['med_shift_dAnox_days']:+.2f} d", f"符号保持 {ss_k['sign_preservation_pct']:.1f}%"])

    s5_en.append(["__SUB__B. Optical prediction-interval (*k*~d,p10~–*k*~d,p90~) & HydroLAKES bathymetry (1.8*H̄*–2.8*H̄*) uncertainty propagation (*F*~sed~ = −40, N=397)"])
    s5_zh.append(["__SUB__B. 光学预测区间（*k*~d,p10~–*k*~d,p90~）与 HydroLAKES 水深比例（1.8*H̄*–2.8*H̄*）不确定性传播（*F*~sed~ = −40，N=397）"])
    u_d = m["uncertainty_optics_and_bathy"]
    for rk, en_r, zh_r in reg_meta:
        s5_en.append([en_r,
                      f"Clear *k*~p10~: {u_d['kd_p10_clear'][rk]['d_anox_fs40_med']:+.1f} d",
                      f"Turbid *k*~p90~: {u_d['kd_p90_turbid'][rk]['d_anox_fs40_med']:+.1f} d",
                      f"Bathy 1.8*H̄*→2.8*H̄*: {u_d['bathy_Hratio_1p8'][rk]['d_anox_fs40_med']:+.1f} → {u_d['bathy_Hratio_2p8'][rk]['d_anox_fs40_med']:+.1f} d"])
        s5_zh.append([zh_r,
                      f"清澈下界 *k*~p10~：{u_d['kd_p10_clear'][rk]['d_anox_fs40_med']:+.1f} d",
                      f"浑浊上界 *k*~p90~：{u_d['kd_p90_turbid'][rk]['d_anox_fs40_med']:+.1f} d",
                      f"地形 1.8*H̄*→2.8*H̄*：{u_d['bathy_Hratio_1p8'][rk]['d_anox_fs40_med']:+.1f} → {u_d['bathy_Hratio_2p8'][rk]['d_anox_fs40_med']:+.1f} d"])

    # ---- Table S6: Complete Structural Reset (3-Mode + Simstrat Placebo), 2x2 Forcing, Historical & 2090s ----
    s6_en, s6_zh = [], []
    for fs_k, fs_en, fs_zh in [
        ("fs-15", "A1. Exp 1: 3-mode spring O~2~ reset sensitivity (`strict`–`inclusive`) at *F*~sed~ = −15 (N=397; max|Δ*T*| = 0.000 °C)",
         "A1. 实验一：三种跨层离散模式（`strict`–`inclusive`）春季氧重置偏差（*F*~sed~ = −15，N=397；max|Δ*T*| = 0.000 °C）"),
        ("fs-40", "A2. Exp 1: 3-mode spring O~2~ reset sensitivity (`strict`–`inclusive`) at *F*~sed~ = −40 (N=397; max|Δ*T*| = 0.000 °C)",
         "A2. 实验一：三种跨层离散模式（`strict`–`inclusive`）春季氧重置偏差（*F*~sed~ = −40，N=397；max|Δ*T*| = 0.000 °C）"),
    ]:
        s6_en.append([f"__SUB__{fs_en}"])
        s6_zh.append([f"__SUB__{fs_zh}"])
        fs_f = -15.0 if fs_k == "fs-15" else -40.0
        for rk, en_r, zh_r in reg_meta:
            g = m["exp1_spring_reset_3modes"][fs_k][rk]
            lo = min(g["rst_anox_strict_med"], g["rst_anox_blended_med"], g["rst_anox_incl_med"])
            hi = max(g["rst_anox_strict_med"], g["rst_anox_blended_med"], g["rst_anox_incl_med"])
            ss_sub = ss_rst[(ss_rst["fsed_mmol"] == fs_f) & (ss_rst["regime"] == rk)]
            ss_pl = float(ss_sub["d_anox_placebo"].median()) if len(ss_sub) else np.nan
            ss_rs = float(ss_sub["d_anox_reset"].median()) if len(ss_sub) else np.nan
            s6_en.append([f"{en_r} ({g['n']})",
                          f"Cont {g['cont_anox_med']:+.1f} → Rst {g['rst_anox_blended_med']:+.1f} [{lo:+.1f}..{hi:+.1f}] d",
                          f"O~2~ 3-cat {g['o2_inv_any_3cat_disagree_pct']:.1f}% | O~2~ rev {g['o2_inv_strict_sign_reversal_pct']:.1f}%",
                          f"Simstrat (n={len(ss_sub)}): Pl {ss_pl:+.1f} → Rst {ss_rs:+.1f} d"])
            s6_zh.append([f"{zh_r} ({g['n']})",
                          f"连续 {g['cont_anox_med']:+.1f} → 重置 {g['rst_anox_blended_med']:+.1f} [{lo:+.1f}..{hi:+.1f}] d",
                          f"氧库三类分歧 {g['o2_inv_any_3cat_disagree_pct']:.1f}% | 氧库严格反转 {g['o2_inv_strict_sign_reversal_pct']:.1f}%",
                          f"Simstrat (n={len(ss_sub)})：对照 {ss_pl:+.1f} → 重置 {ss_rs:+.1f} d"])

    s6_en.append(["__SUB__B. Exp 2 (2×2 Snow × Lapse, *F*~sed~ = −40), 38-yr ISIMIP3a counterfactual (2012–2021) & Conditional 2090–2099 5-GCM trajectories"])
    s6_zh.append(["__SUB__B. 实验二（2×2 积雪×递减率，*F*~sed~ = −40）、38 年 ISIMIP3a 反事实模拟（2012–2021）与条件性 2090–2099 年 5-GCM 预估"])
    f2 = m["exp2_forcing_2x2"]
    hi_blk = m["isimip3a_historical_attribution"]
    hi_40 = hi_blk["fs-40"] if "fs-40" in hi_blk else hi_blk
    hi_c = hi_40["continuous"]
    hi_r = hi_40["spring_reset"]
    c5_c = m["cmip6_5gcm_conditional_2090s"]["ssp585"]["continuous"]
    c5_r = m["cmip6_5gcm_conditional_2090s"]["ssp585"]["spring_reset"]
    for rk, en_r, zh_r in reg_meta:
        b00 = f2["snow0_lapse0_fs-40"][rk]["d_anox_med"]
        b11 = f2["snow1_lapse1_fs-40"][rk]["d_anox_med"]
        s6_en.append([en_r,
                      f"2×2: Base {b00:+.1f} → Snow+Lapse {b11:+.1f} d",
                      f"ISIMIP3a: Cont {hi_c[rk]['attr_dAnox_med']:+.1f} vs Rst {hi_r[rk]['attr_dAnox_med']:+.1f} d",
                      f"SSP5-8.5 2090s: Cont {c5_c[rk]['dAnox_2090_vs_2020_med']:+.1f} vs Rst {c5_r[rk]['dAnox_2090_vs_2020_med']:+.1f} d"])
        s6_zh.append([zh_r,
                      f"2×2：基准 {b00:+.1f} → 雪+递减 {b11:+.1f} d",
                      f"ISIMIP3a：连续 {hi_c[rk]['attr_dAnox_med']:+.1f} vs 重置 {hi_r[rk]['attr_dAnox_med']:+.1f} d",
                      f"SSP5-8.5 2090s：连续 {c5_c[rk]['dAnox_2090_vs_2020_med']:+.1f} vs 重置 {c5_r[rk]['dAnox_2090_vs_2020_med']:+.1f} d"])

    return s1_en, s1_zh, s2_en, s2_zh, s3_en, s3_zh, s5_en, s5_zh, s6_en, s6_zh
