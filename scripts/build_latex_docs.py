"""Build TEMIX Part 1 documents from LaTeX sources.

Single source of truth is docs/latex/*.tex:
  TEMIX_Part1_Report.tex   -> submission/TEMIX_Part1_Report.pdf   + .docx
  TEMIX_Part1_Proposal.tex -> submission/TEMIX_Part1_Proposal.pdf + .docx
  TEMIX_Part1_Slides.tex   -> submission/TEMIX_Part1_Slides.pdf   (.pptx stays the
                              PowerPoint render of the same 8-slide narrative)

PDF is compiled by pdflatex; DOCX is converted from the SAME .tex by pandoc and
then styled with python-docx (pandoc's LaTeX reader cannot express custom
column types, coloured cells or page furniture).

Usage (from repository root):
    python scripts/build_latex_docs.py            # build all
    python scripts/build_latex_docs.py report     # one target: report|proposal|slides
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX_DIR = ROOT / "docs" / "latex"
SUB = ROOT / "submission"

# PDF layout limits that the assessment enforces.
MAX_PAGES = {"report": 5, "proposal": 2, "slides": 8}


def run(cmd: list[str], cwd: Path | None = None) -> None:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-25:]
        raise RuntimeError(f"{' '.join(cmd)} failed:\n" + "\n".join(tail))


def pdf_pages(pdf: Path) -> int:
    from pypdf import PdfReader

    return len(PdfReader(str(pdf)).pages)


def compile_tex(tex: Path) -> Path:
    """Run pdflatex twice (refs, LastPage) and return the PDF path."""
    for _ in range(2):
        run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=TEX_DIR)
    pdf = tex.with_suffix(".pdf")
    if not pdf.exists():
        raise RuntimeError(f"pdflatex produced no PDF for {tex.name}")
    return pdf


def clean_latex_aux() -> None:
    for ext in (".aux", ".log", ".out", ".toc", ".fls", ".fdb_latexmk", ".synctex.gz",
                ".nav", ".snm", ".vrb", ".xdv"):
        for f in TEX_DIR.glob(f"*{ext}"):
            f.unlink()


def _pandoc_safe_tex(text: str) -> str:
    """Strip tabular column modifiers pandoc's LaTeX reader cannot parse.

    pandoc silently drops plain-text cells in columns declared as
    ``>{...}p{...}``; the PDF build keeps them.  Stripping the modifier only for
    the DOCX conversion preserves every cell, and style_docx re-applies the
    intended alignment afterwards.
    """
    import re

    def fix(m: re.Match) -> str:
        spec = re.sub(r">\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "", m.group(1))
        return r"\begin{tabular}{" + spec + "}"

    return re.sub(r"\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*\})*)\}", fix, text)


def build_docx_from_tex(tex: Path, docx_out: Path) -> None:
    """Convert the LaTeX source to DOCX and apply the house styling."""
    tmp_tex = TEX_DIR / f".{tex.stem}.pandoc.tex"
    tmp = docx_out.with_name(docx_out.stem + ".pandoc.tmp.docx")
    tmp_tex.write_text(_pandoc_safe_tex(tex.read_text(encoding="utf-8")), encoding="utf-8")
    try:
        run(["pandoc", tmp_tex.name, "-o", str(tmp)], cwd=TEX_DIR)
    finally:
        tmp_tex.unlink(missing_ok=True)
    import style_docx  # local module next to this script

    style_docx.style(tmp, docx_out, kind=tex.stem)
    tmp.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*", default=["report", "proposal", "slides"])
    ap.add_argument("--no-docx", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    SUB.mkdir(exist_ok=True)

    names = {
        "report": "TEMIX_Part1_Report",
        "proposal": "TEMIX_Part1_Proposal",
        "slides": "TEMIX_Part1_Slides",
    }
    for t in args.targets:
        if t not in names:
            raise SystemExit(f"unknown target {t}")
        stem = names[t]
        tex = TEX_DIR / f"{stem}.tex"
        if not tex.exists():
            raise SystemExit(f"missing {tex}")
        pdf = compile_tex(tex)
        pages = pdf_pages(pdf)
        limit = MAX_PAGES[t]
        if pages > limit:
            raise SystemExit(f"{stem}: {pages} pages exceeds the {limit}-page limit")
        shutil.copy2(pdf, SUB / f"{stem}.pdf")
        print(f"{stem}.pdf: {pages} page(s) -> submission/")
        if not args.no_docx and t in ("report", "proposal"):
            out = SUB / f"{stem}.docx"
            build_docx_from_tex(tex, out)
            print(f"{stem}.docx: {out.stat().st_size} bytes -> submission/")
    clean_latex_aux()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
