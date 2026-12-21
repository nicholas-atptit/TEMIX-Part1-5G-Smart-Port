"""Page styling for the TEMIX Part 1 LaTeX-derived DOCX files.

pandoc converts docs/latex/*.tex to DOCX at the level of text, headings, tables
and figures, but it does not carry the page layout.  This module applies a plain
academic style with python-docx (black text, numbered captions, tables ruled at
the top, header and bottom) so the DOCX reads like the PDF built from the same
.tex.

Called by scripts/build_latex_docs.py:

    style(tmp_docx_path, out_docx_path, kind='TEMIX_Part1_Report')
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph

BLACK = RGBColor(0x00, 0x00, 0x00)
FONT = "Cambria"

LAYOUTS = {
    "TEMIX_Part1_Report": dict(
        title="TEMIX Part 1 - Technical Report",
        side_cm=2.0, top_cm=1.8, bottom_cm=2.0, body_pt=10.0, table_pt=8.5,
        widths=[
            [5.0, 3.6, 8.4],                       # data and design findings
            [3.0, 2.6, 2.8, 2.6, 3.0],             # requirements
            [3.4, 3.4, 3.4, 3.4, 3.4],             # twelve-cell matrix
            [4.4, 4.9, 7.7],                       # recommendations
            [4.4, 1.9, 1.9, 1.6, 3.2, 4.0],        # model comparison
        ],
    ),
    "TEMIX_Part1_Proposal": dict(
        title="TEMIX Part 1 - Smart Port Connectivity Proposal",
        side_cm=1.8, top_cm=1.4, bottom_cm=1.6, body_pt=10.0, table_pt=9.0,
        widths=[
            [3.8, 13.6],                           # technology roles
            [3.4, 14.0],                           # pilot measures
        ],
    ),
}


def _el(tag: str, **attrs) -> OxmlElement:
    element = OxmlElement(tag)
    for key, value in attrs.items():
        element.set(qn(key), str(value))
    return element


def _set_style(doc, name: str, *, size: float, bold: bool | None = None, italic: bool | None = None,
               before: float = 0, after: float = 0, align=None, keep: bool = False,
               indent_cm: float | None = None) -> None:
    if name not in [s.name for s in doc.styles]:
        return
    st = doc.styles[name]
    st.font.name = FONT
    st.font.size = Pt(size)
    st.font.color.rgb = BLACK
    if bold is not None:
        st.font.bold = bold
    if italic is not None:
        st.font.italic = italic
    # theme font attributes override an explicit font name, so remove them
    rfonts = st.element.get_or_add_rPr().find(qn("w:rFonts"))
    if rfonts is not None:
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            rfonts.attrib.pop(qn(attr), None)
    pf = st.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.03
    pf.keep_with_next = keep
    if align is not None:
        pf.alignment = align
    if indent_cm is not None:
        pf.left_indent = pf.right_indent = Cm(indent_cm)
        pf.first_line_indent = Cm(0)


def _page(doc, layout: dict) -> float:
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(layout["side_cm"])
    sec.top_margin, sec.bottom_margin = Cm(layout["top_cm"]), Cm(layout["bottom_cm"])
    sec.footer_distance = Cm(0.8)
    footer = sec.footer
    footer.is_linked_to_previous = False
    par = footer.paragraphs[0]
    par.text = ""
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run()
    run._r.append(_el("w:fldChar", **{"w:fldCharType": "begin"}))
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    run._r.append(instr)
    run._r.append(_el("w:fldChar", **{"w:fldCharType": "end"}))
    run.font.size = Pt(9)
    run.font.name = FONT
    return 21.0 - 2 * layout["side_cm"]


def _styles(doc, layout: dict) -> None:
    body = layout["body_pt"]
    justify = WD_ALIGN_PARAGRAPH.JUSTIFY
    centre = WD_ALIGN_PARAGRAPH.CENTER
    _set_style(doc, "Normal", size=body, after=3)
    for name in ("Body Text", "First Paragraph"):
        _set_style(doc, name, size=body, after=4, align=justify)
    _set_style(doc, "Compact", size=body, after=1)
    _set_style(doc, "Title", size=15, bold=True, after=5, align=centre)
    _set_style(doc, "Author", size=body + 0.5, bold=False, after=2, align=centre)
    _set_style(doc, "Date", size=body - 1, bold=False, after=6, align=centre)
    _set_style(doc, "Abstract Title", size=body - 0.5, bold=True, after=2, align=centre, keep=True)
    _set_style(doc, "Abstract", size=body - 0.5, after=4, align=justify, indent_cm=0.9)
    _set_style(doc, "Heading 1", size=body + 2, bold=True, before=9, after=4, keep=True)
    _set_style(doc, "Heading 2", size=body + 0.5, bold=True, before=7, after=3, keep=True)
    _set_style(doc, "Table Caption", size=body - 1, italic=False, before=5, after=3, align=centre, keep=True)
    _set_style(doc, "Image Caption", size=body - 1, italic=False, before=2, after=6, align=centre)
    _set_style(doc, "Captioned Figure", size=body, before=4, after=2, align=centre, keep=True)


def _captions(doc) -> None:
    counters = {"Table Caption": ["Table", 0], "Image Caption": ["Figure", 0]}
    for par in doc.paragraphs:
        entry = counters.get(par.style.name)
        if entry is None:
            continue
        entry[1] += 1
        run = par.add_run(f"{entry[0]} {entry[1]}. ")
        run.bold = True
        first = par._p.find(qn("w:r"))
        first.addprevious(run._r)


def _borders(element, spec: dict) -> None:
    for side, size in spec.items():
        if size:
            element.append(_el(f"w:{side}", **{"w:val": "single", "w:sz": size, "w:space": 0,
                                               "w:color": "000000"}))
        else:
            element.append(_el(f"w:{side}", **{"w:val": "nil"}))


def _table(table, widths: list[float], size: float) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblPr = table._tbl.tblPr
    for tag in ("w:tblBorders", "w:tblLayout", "w:tblCellMar"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    _borders(borders, {"top": 10, "left": 0, "bottom": 10, "right": 0, "insideH": 0, "insideV": 0})
    tblPr.append(borders)
    tblPr.append(_el("w:tblLayout", **{"w:type": "fixed"}))
    margins = OxmlElement("w:tblCellMar")
    for side, value in (("top", 25), ("left", 70), ("bottom", 25), ("right", 70)):
        margins.append(_el(f"w:{side}", **{"w:w": value, "w:type": "dxa"}))
    tblPr.append(margins)

    for column, width in zip(table.columns, widths):
        column.width = Cm(width)
    header = table.rows[0]
    header._tr.get_or_add_trPr().append(_el("w:tblHeader", **{"w:val": "true"}))
    for r, row in enumerate(table.rows):
        row._tr.get_or_add_trPr().append(_el("w:cantSplit", **{"w:val": "true"}))
        for cell, width in zip(row.cells, widths):
            cell.width = Cm(width)
            tcPr = cell._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:tcBorders")) + tcPr.findall(qn("w:shd")):
                tcPr.remove(old)
            if r == 0:
                cell_borders = OxmlElement("w:tcBorders")
                _borders(cell_borders, {"bottom": 6})
                tcPr.append(cell_borders)
            for par in cell.paragraphs:
                par.paragraph_format.space_before = Pt(0)
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.line_spacing = 1.0
                for run in par.runs:
                    run.font.name = FONT
                    run.font.size = Pt(size)
                    if r == 0:
                        run.bold = True


def style(tmp_docx: Path, out_docx: Path, *, kind: str) -> Path:
    if kind not in LAYOUTS:
        raise ValueError(f"unknown document kind {kind}")
    layout = LAYOUTS[kind]
    doc = Document(str(tmp_docx))
    usable = _page(doc, layout)
    _styles(doc, layout)
    _captions(doc)
    if len(doc.tables) != len(layout["widths"]):
        raise ValueError(f"{kind}: expected {len(layout['widths'])} tables, found {len(doc.tables)}")
    for table, widths in zip(doc.tables, layout["widths"]):
        _table(table, widths, layout["table_pt"])
        following = table._tbl.getnext()
        if following is not None and following.tag == qn("w:p"):
            Paragraph(following, table._parent).paragraph_format.space_before = Pt(5)
    # figures: keep the proportions, set the width used in the PDF
    for shape in doc.inline_shapes:
        share = 0.9 if kind == "TEMIX_Part1_Proposal" else 0.45
        target = Cm(usable * share)
        shape.height = int(shape.height * target / shape.width)
        shape.width = int(target)
    cp = doc.core_properties
    cp.author = "Luong Minh Quan"
    cp.last_modified_by = "Luong Minh Quan"
    cp.title = layout["title"]
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    return out_docx
