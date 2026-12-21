"""House styling for the TEMIX Part 1 LaTeX-derived DOCX files.

pandoc converts docs/latex/*.tex to DOCX faithfully at the level of text and
tables, but it cannot carry the LaTeX layout (coloured header rows, RM shading,
title block, footers, page size, fonts).  This module applies that styling with
python-docx so the DOCX matches the PDF compiled from the same .tex.

Called by scripts/build_latex_docs.py:

    style(tmp_docx_path, out_docx_path, kind='TEMIX_Part1_Report')
"""
from __future__ import annotations

import csv
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]

NAVY = "16324A"
TEAL = "16736B"
MUTED = "526575"
INK = "1C2B38"
RULE = "C3D0DA"
PALEBG = "EEF4F8"
ROWALT = "F6F9FB"
PASSBG = "D8EFDD"
PASSFG = "146B2E"
AMBERBG = "F7ECD2"
AMBERFG = "7D5A0A"
FAILBG = "F3DEDE"
FAILFG = "9D2B24"

BODY_FONT = "Cambria"
TABLE_FONT = "Cambria"


# --------------------------------------------------------------------- helpers

def _rgb(hexstr: str) -> RGBColor:
    return RGBColor.from_string(hexstr)


def _el(tag: str, **attrs) -> OxmlElement:
    el = OxmlElement(tag)
    for key, val in attrs.items():
        el.set(qn(key), str(val))
    return el


def shade_cell(cell, hex_fill: str | None) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)
    if hex_fill:
        tcPr.append(_el("w:shd", **{"w:val": "clear", "w:color": "auto", "w:fill": hex_fill}))


def shade_paragraph(par, hex_fill: str | None) -> None:
    pPr = par._p.get_or_add_pPr()
    for old in pPr.findall(qn("w:shd")):
        pPr.remove(old)
    if hex_fill:
        pPr.append(_el("w:shd", **{"w:val": "clear", "w:color": "auto", "w:fill": hex_fill}))


def border_paragraph(par, *, left=None, bottom=None, space: int = 4) -> None:
    """left/bottom = (colour, size_eighths_pt)."""
    pPr = par._p.get_or_add_pPr()
    pBdr = pPr.find(qn("w:pBdr"))
    if pBdr is None:
        pBdr = OxmlElement("w:pBdr")
        pPr.append(pBdr)
    for side, spec in (("left", left), ("bottom", bottom)):
        if spec is None:
            continue
        colour, sz = spec
        el = _el(f"w:{side}", **{"w:val": "single", "w:sz": sz, "w:space": space, "w:color": colour})
        pBdr.append(el)


def set_cell_margins(table, top=40, bottom=40, left=70, right=70) -> None:
    tblPr = table._tbl.tblPr
    mar = tblPr.find(qn("w:tblCellMar"))
    if mar is None:
        mar = OxmlElement("w:tblCellMar")
        tblPr.append(mar)
    for side, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = _el(f"w:{side}", **{"w:w": val, "w:type": "dxa"})
        mar.append(el)


def table_borders(table, header_rule: str = NAVY) -> None:
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    spec = {
        "top": (header_rule, 8),
        "left": (None, 0),
        "bottom": (RULE, 6),
        "right": (None, 0),
        "insideH": (RULE, 4),
        "insideV": (None, 0),
    }
    for side, (colour, sz) in spec.items():
        if colour is None:
            el = _el(f"w:{side}", **{"w:val": "nil"})
        else:
            el = _el(f"w:{side}", **{"w:val": "single", "w:sz": sz, "w:space": 0, "w:color": colour})
        borders.append(el)
    tblPr.append(borders)


def fix_widths(table, widths_cm: list[float]) -> None:
    table.autofit = False
    tblPr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    for col, w in zip(table.columns, widths_cm):
        col.width = Cm(w)
    for row in table.rows:
        for cell, w in zip(row.cells, widths_cm):
            cell.width = Cm(w)


def style_cell_text(cell, *, size=8.0, color=INK, bold=False, align=None, font=TABLE_FONT) -> None:
    for par in cell.paragraphs:
        pf = par.paragraph_format
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = 1.0
        if align is not None:
            par.alignment = align
        for run in par.runs:
            run.font.name = font
            run.font.size = Pt(size)
            run.font.color.rgb = _rgb(color)
            if bold:
                run.bold = True


def add_field(par, instr: str, *, size=7.5, color=MUTED) -> None:
    run = par.add_run()
    run._r.append(_el("w:fldChar", **{"w:fldCharType": "begin"}))
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    run._r.append(it)
    run._r.append(_el("w:fldChar", **{"w:fldCharType": "end"}))
    run.font.size = Pt(size)
    run.font.color.rgb = _rgb(color)
    run.font.name = BODY_FONT


def normalise_runs(par, *, nbsp_to_space: bool = True) -> None:
    for run in par.runs:
        if nbsp_to_space and "\u00a0" in run.text:
            run.text = run.text.replace("\u00a0", " ")


# ------------------------------------------------------------------ doc styles

def setup_page(doc: Document, *, margin_mm: float, top_mm: float, bottom_mm: float) -> None:
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(margin_mm / 10.0)
    sec.right_margin = Cm(margin_mm / 10.0)
    sec.top_margin = Cm(top_mm / 10.0)
    sec.bottom_margin = Cm(bottom_mm / 10.0)
    sec.header_distance = Cm(0.6)
    sec.footer_distance = Cm(0.55)


def setup_styles(doc: Document, *, body_pt: float, h1_pt: float, h2_pt: float, ink: str) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(body_pt)
    normal.font.color.rgb = _rgb(ink)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(2)
    normal.paragraph_format.line_spacing = 1.04

    for name in ("Body Text", "First Paragraph", "Compact"):
        if name in doc.styles:
            st = doc.styles[name]
            st.font.name = BODY_FONT
            st.font.size = Pt(body_pt)
            st.font.color.rgb = _rgb(ink)
            st.paragraph_format.space_before = Pt(0)
            st.paragraph_format.space_after = Pt(2.6)
            st.paragraph_format.line_spacing = 1.04

    h1 = doc.styles["Heading 1"]
    h1.font.name = BODY_FONT
    h1.font.size = Pt(h1_pt)
    h1.font.bold = True
    h1.font.italic = False
    h1.font.color.rgb = _rgb(NAVY)
    h1.paragraph_format.space_before = Pt(8)
    h1.paragraph_format.space_after = Pt(3)
    h1.paragraph_format.keep_with_next = True
    pPr = h1.element.get_or_add_pPr()
    old = pPr.find(qn("w:pBdr"))
    if old is not None:
        pPr.remove(old)
    pBdr = OxmlElement("w:pBdr")
    pBdr.append(_el("w:bottom", **{"w:val": "single", "w:sz": 8, "w:space": 2, "w:color": TEAL}))
    pPr.append(pBdr)

    h2 = doc.styles["Heading 2"]
    h2.font.name = BODY_FONT
    h2.font.size = Pt(h2_pt)
    h2.font.bold = True
    h2.font.italic = False
    h2.font.color.rgb = _rgb(TEAL)
    h2.paragraph_format.space_before = Pt(6)
    h2.paragraph_format.space_after = Pt(2)
    h2.paragraph_format.keep_with_next = True


def clean_heading_text(par, *, joint: str | None = None) -> None:
    """Pandoc separates the section number with non-breaking spaces."""
    text = par.text.replace("\u00a0", " ").strip()
    if joint is not None and joint in text:
        head, tail = text.split(joint, 1)
        text = head.rstrip() + "  |  " + tail.strip()
    else:
        # collapse the run of spaces after the number, e.g. "1.   Campaign" -> "1. Campaign"
        parts = text.split(" ", 1)
        text = parts[0] + " " + parts[1].lstrip() if len(parts) == 2 else text
    runs = par.runs
    if not runs:
        return
    runs[0].text = text
    for run in runs[1:]:
        run.text = ""


# ------------------------------------------------------------------------- footer

def setup_footer(doc: Document, *, kind: str, usable_cm: float) -> None:
    sec = doc.sections[0]
    footer = sec.footer
    footer.is_linked_to_previous = False
    par = footer.paragraphs[0]
    par.text = ""
    par.paragraph_format.space_before = Pt(0)
    par.paragraph_format.space_after = Pt(0)
    tabs = par.paragraph_format.tab_stops
    if kind == "report":
        tabs.add_tab_stop(Cm(usable_cm / 2), WD_TAB_ALIGNMENT.CENTER)
        tabs.add_tab_stop(Cm(usable_cm), WD_TAB_ALIGNMENT.RIGHT)
        r = par.add_run("TEMIX Part 1 technical report")
        r.font.size = Pt(7.5)
        r.font.color.rgb = _rgb(MUTED)
        r.font.name = BODY_FONT
        par.add_run("\t")
        add_field(par, "PAGE")
        r = par.add_run(" of ")
        r.font.size = Pt(7.5)
        r.font.color.rgb = _rgb(MUTED)
        r.font.name = BODY_FONT
        add_field(par, "NUMPAGES")
    else:
        tabs.add_tab_stop(Cm(usable_cm), WD_TAB_ALIGNMENT.RIGHT)
        par.add_run("\t")
        r = par.add_run("TEMIX  |  ")
        r.font.size = Pt(7.5)
        r.font.color.rgb = _rgb(MUTED)
        r.font.name = BODY_FONT
        add_field(par, "PAGE")
        r = par.add_run("  /  ")
        r.font.size = Pt(7.5)
        r.font.color.rgb = _rgb(MUTED)
        r.font.name = BODY_FONT
        add_field(par, "NUMPAGES")


# ------------------------------------------------------------------------- report

def style_report(doc: Document) -> None:
    setup_page(doc, margin_mm=13, top_mm=11, bottom_mm=12)
    setup_styles(doc, body_pt=10.0, h1_pt=12.0, h2_pt=11.0, ink=INK)
    usable = 21.0 - 2.6
    setup_footer(doc, kind="report", usable_cm=usable)

    paras = doc.paragraphs

    # --- title block (kicker / title / subtitle / meta)
    kicker, title, sub, meta = paras[0], paras[1], paras[2], paras[3]
    for par in (kicker, title, sub, meta):
        normalise_runs(par)
    kicker.paragraph_format.space_after = Pt(2)
    for run in kicker.runs:
        run.font.size = Pt(8)
        run.bold = True
        run.font.color.rgb = _rgb(TEAL)
    title.paragraph_format.space_before = Pt(2)
    title.paragraph_format.space_after = Pt(3)
    title.paragraph_format.line_spacing = 1.0
    for run in title.runs:
        run.font.size = Pt(20)
        run.bold = True
        run.font.color.rgb = _rgb(NAVY)
    sub.paragraph_format.space_after = Pt(3)
    for run in sub.runs:
        run.font.size = Pt(10.5)
        run.font.color.rgb = _rgb(MUTED)
    meta.paragraph_format.space_after = Pt(6)
    for run in meta.runs:
        run.font.size = Pt(7.5)
        run.font.color.rgb = _rgb(MUTED)
    border_paragraph(meta, bottom=(NAVY, 12), space=4)

    # --- drop the empty paragraph that pandoc leaves where \rule stood
    for par in paras[:6]:
        if not par.text.strip():
            el = par._p
            el.getparent().remove(el)
    paras = doc.paragraphs

    # --- summary box paragraphs
    for par in paras[:8]:
        if par.text.startswith("Bottom line.") or par.text.startswith("Predictive QoS."):
            shade_paragraph(par, PALEBG)
            border_paragraph(par, left=(NAVY, 20))

    # --- small-print notes and headings
    for par in doc.paragraphs:
        text = par.text.lstrip()
        style = par.style.name
        if style == "Heading 1":
            clean_heading_text(par)
        elif style == "Heading 2":
            clean_heading_text(par)
        if text.startswith("Requirement —") or text.startswith("AP is average precision"):
            par.paragraph_format.space_before = Pt(1)
            par.paragraph_format.space_after = Pt(4)
            for run in par.runs:
                run.font.size = Pt(7.5)
                run.font.color.rgb = _rgb(MUTED)
        elif text.startswith("References.") or text.startswith("AI use."):
            par.paragraph_format.space_before = Pt(2)
            par.paragraph_format.space_after = Pt(2)
            par.paragraph_format.line_spacing = 1.03
            for run in par.runs:
                run.font.size = Pt(7.5)
                run.font.color.rgb = _rgb(MUTED)
                if run.text.strip() in ("References.", "AI use."):
                    run.bold = True

    # --- tables
    widths = [
        [4.45, 4.35, 5.6],                      # findings
        [2.0, 3.0, 3.0, 3.0, 3.0],              # 12-cell matrix
        [4.3, 4.1, 5.9],                        # recommendations
        [4.9, 1.9, 1.7, 1.3, 2.1, 2.6],         # model comparison
    ]
    verdicts = matrix_verdicts()
    names = ["quay_crane", "yard_crane", "agv"]
    techs = ["LTE", "NR_NSA", "NR_SA", "WIFI6"]

    for ti, table in enumerate(doc.tables):
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table_borders(table)
        set_cell_margins(table)
        if ti < len(widths):
            fix_widths(table, widths[ti])

        # header
        hdr = table.rows[0]
        for cell in hdr.cells:
            shade_cell(cell, NAVY)
            style_cell_text(cell, size=8.0 if ti != 1 else 8.5, color="FFFFFF", bold=True)
        # repeat header row if the table breaks
        trPr = hdr._tr.get_or_add_trPr()
        trPr.append(_el("w:tblHeader", **{"w:val": "true"}))

        for ri, row in enumerate(table.rows[1:], start=1):
            if ti == 1:  # 12-cell matrix
                dev = names[ri - 1]
                shade_cell(row.cells[0], NAVY)
                style_cell_text(row.cells[0], size=8.5, color="FFFFFF", bold=True)
                for ci, tech in enumerate(techs, start=1):
                    ul_ok, rtt_ok = verdicts[(dev, tech)]
                    meet = ul_ok and rtt_ok
                    if dev == "yard_crane":
                        fill, fg = (PASSBG, PASSFG) if meet else (AMBERBG, AMBERFG)
                    else:
                        fill, fg = (PASSBG, PASSFG) if meet else (FAILBG, FAILFG)
                    cell = row.cells[ci]
                    shade_cell(cell, fill)
                    style_cell_text(cell, size=8.5, color=fg, align=WD_ALIGN_PARAGRAPH.CENTER)
                    for par in cell.paragraphs:
                        for run in par.runs:
                            if run.text.strip() in ("Meets¹", "Meets²", "Fails", "Fails²"):
                                run.bold = True
            else:
                for cell in row.cells:
                    if ri % 2 == 0:
                        shade_cell(cell, ROWALT)
                if ti in (0, 2, 3):
                    if ti == 3:
                        selected = row.cells[0].text.startswith("M2 Logistic")
                        for cell in row.cells:
                            if selected:
                                shade_cell(cell, PALEBG)
                        style_cell_text(row.cells[0], size=8.5, bold=selected)
                        for cell in row.cells[1:]:
                            style_cell_text(cell, size=8.5, bold=selected,
                                            align=WD_ALIGN_PARAGRAPH.CENTER)
                    else:
                        style_cell_text(row.cells[0], size=8.0, bold=True)
                        for cell in row.cells[1:]:
                            style_cell_text(cell, size=8.0)


def matrix_verdicts() -> dict[tuple[str, str], tuple[bool, bool]]:
    """(ul_empirical == PASS, rtt_empirical == PASS) straight from Task 2 output."""
    path = ROOT / "outputs" / "task2" / "feasibility_matrix.csv"
    out: dict[tuple[str, str], tuple[bool, bool]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            out[(row["device_type"], row["tech"])] = (
                row["ul_empirical"] == "PASS",
                row["rtt_empirical"] == "PASS",
            )
    return out


# ----------------------------------------------------------------------- proposal

def style_proposal(doc: Document) -> None:
    setup_page(doc, margin_mm=14, top_mm=12, bottom_mm=13)
    setup_styles(doc, body_pt=10.5, h1_pt=14.0, h2_pt=10.5, ink="253B49")
    usable = 21.0 - 2.8
    setup_footer(doc, kind="proposal", usable_cm=usable)

    paras = doc.paragraphs
    # page-1 title block
    kicker, title, sub = paras[0], paras[1], paras[2]
    for par in (kicker, title, sub):
        normalise_runs(par)
    for run in kicker.runs:
        run.font.size = Pt(9)
        run.bold = True
        run.font.color.rgb = _rgb(TEAL)
    kicker.paragraph_format.space_after = Pt(2)
    title.paragraph_format.space_after = Pt(0)
    title.paragraph_format.line_spacing = 1.0
    for run in title.runs:
        run.font.size = Pt(28)
        run.bold = True
        run.font.color.rgb = _rgb(NAVY)
    sub.paragraph_format.space_after = Pt(4)
    for run in sub.runs:
        run.font.size = Pt(13)
        run.font.color.rgb = _rgb(MUTED)

    # page-2 kicker and title
    for i, par in enumerate(paras):
        t = par.text.replace("\u00a0", " ").strip()
        if t.startswith("TEMIX") and "PILOT AND SAFETY" in t:
            par.paragraph_format.page_break_before = True
            par.paragraph_format.keep_with_next = True
            par.paragraph_format.space_before = Pt(0)
            par.paragraph_format.space_after = Pt(2)
            for run in par.runs:
                run.text = run.text.replace("\u00a0", " ")
                run.font.size = Pt(9)
                run.bold = True
                run.font.color.rgb = _rgb(TEAL)
        elif t == "Pilot and scale-up decision":
            par.paragraph_format.keep_with_next = True
            par.paragraph_format.space_after = Pt(4)
            par.paragraph_format.line_spacing = 1.0
            for run in par.runs:
                run.font.size = Pt(26)
                run.bold = True
                run.font.color.rgb = _rgb(NAVY)

    # headings, device sub-heads, notes
    for par in doc.paragraphs:
        text = par.text.strip()
        if par.style.name != "Heading 1":
            if text and all(r.bold for r in par.runs if r.text.strip()) and "·" in text:
                par.paragraph_format.space_before = Pt(5)
                par.paragraph_format.space_after = Pt(1)
                par.paragraph_format.keep_with_next = True
                for run in par.runs:
                    run.font.size = Pt(10.5)
                    run.bold = True
                    run.font.color.rgb = _rgb(TEAL)
            elif text.startswith("Figure 1."):
                par.paragraph_format.space_before = Pt(1)
                par.paragraph_format.space_after = Pt(4)
                for run in par.runs:
                    run.font.size = Pt(8.5)
                    run.font.color.rgb = _rgb(MUTED)
            elif text.startswith("[1] Candidate README"):
                par.paragraph_format.space_before = Pt(4)
                par.paragraph_format.space_after = Pt(1)
                par.paragraph_format.line_spacing = 1.03
                for run in par.runs:
                    run.font.size = Pt(8.5)
                    run.font.color.rgb = _rgb(MUTED)
            elif text.startswith("AI use:"):
                par.paragraph_format.space_before = Pt(2)
                par.paragraph_format.space_after = Pt(2)
                par.paragraph_format.line_spacing = 1.03
                for run in par.runs:
                    run.font.size = Pt(8.5)
                    run.font.color.rgb = _rgb(MUTED)
                    if run.text.strip() == "AI use:":
                        run.bold = True
            elif text.startswith("Fallback plan:"):
                par.paragraph_format.space_before = Pt(6)

    # proposal section headings use the "1  |  Title" style of the approved document
    for par in doc.paragraphs:
        if par.style.name == "Heading 1":
            text = par.text.replace("\u00a0", " ").strip()
            head, _, tail = text.partition("|")
            if tail.strip():
                new = f"{head.strip()}  |  {tail.strip()}"
            else:
                new = text
            if par.runs:
                par.runs[0].text = new
                for run in par.runs[1:]:
                    run.text = ""

    # figure: fill the text column
    if doc.inline_shapes:
        shape = doc.inline_shapes[0]
        target_w = Cm(usable * 0.985)
        scale = target_w / shape.width
        shape.width = int(shape.width * scale)
        shape.height = int(shape.height * scale)
        # centre the picture paragraph
        for par in doc.paragraphs:
            if par._p.findall(".//" + qn("w:drawing")):
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                par.paragraph_format.space_before = Pt(2)
                par.paragraph_format.space_after = Pt(1)

    # single table: header navy, first column bold navy, alternating rows
    for table in doc.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table_borders(table)
        set_cell_margins(table)
        fix_widths(table, [3.1, 13.4])
        for cell in table.rows[0].cells:
            shade_cell(cell, NAVY)
            style_cell_text(cell, size=9.0, color="FFFFFF", bold=True)
        for ri, row in enumerate(table.rows[1:], start=1):
            for cell in row.cells:
                if ri % 2 == 0:
                    shade_cell(cell, ROWALT)
            style_cell_text(row.cells[0], size=9.0, color=NAVY, bold=True)
            style_cell_text(row.cells[1], size=9.0)


# ------------------------------------------------------------------------- entry

def style(tmp_docx: Path, out_docx: Path, *, kind: str) -> Path:
    doc = Document(str(tmp_docx))
    if kind == "TEMIX_Part1_Report":
        style_report(doc)
    elif kind == "TEMIX_Part1_Proposal":
        style_proposal(doc)
    else:
        raise ValueError(f"unknown document kind {kind}")
    cp = doc.core_properties
    cp.author = "Luong Minh Quan"
    cp.last_modified_by = "Luong Minh Quan"
    cp.title = ("TEMIX Part 1 - Technical Report" if kind == "TEMIX_Part1_Report"
                else "TEMIX Part 1 - Smart Port Connectivity Proposal")
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    return out_docx
