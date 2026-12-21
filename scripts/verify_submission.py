"""Verify the LaTeX-generated submission: limits, PDF/DOCX parity, refs, AI use."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pymupdf
from pypdf import PdfReader
import docx

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / 'submission'
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = '') -> None:
    results.append((name, bool(ok), detail))
    print(('PASS ' if ok else 'FAIL ') + name + (f' — {detail}' if detail else ''))


def pdf_text(p: Path) -> str:
    return ''.join(pg.get_text() for pg in pymupdf.open(str(p)))


def docx_text(p: Path) -> str:
    d = docx.Document(p)
    parts = [par.text for par in d.paragraphs]
    for t in d.tables:
        for r in t.rows:
            parts.extend(c.text for c in r.cells)
    return '\n'.join(parts)


def norm(s: str) -> str:
    return re.sub(r'\s+', ' ', s.replace('\u00a0', ' ').replace('\u2019', "'")).strip()


def has_term(text: str, term: str) -> bool:
    return term.lower() in norm(text).lower()


def squash(s: str) -> str:
    """Ignore whitespace: PyMuPDF drops some spaces between Vietnamese words."""
    return ''.join(s.split()).lower()


# 1. exactly seven deliverables
expected = {'TEMIX_Part1_Report.pdf', 'TEMIX_Part1_Report.docx', 'TEMIX_Part1_Proposal.pdf',
            'TEMIX_Part1_Proposal.docx', 'TEMIX_Part1_Slides.pdf', 'TEMIX_Part1_Slides.pptx',
            'pqos_predictions.csv'}
present = {p.name for p in SUB.iterdir() if p.is_file()}
check('submission has exactly seven deliverables', present == expected,
      f'{len(present)} files; extra={sorted(present - expected)} missing={sorted(expected - present)}')

# 2. page counts
rep_pages = len(PdfReader(str(SUB / 'TEMIX_Part1_Report.pdf')).pages)
prop_pages = len(PdfReader(str(SUB / 'TEMIX_Part1_Proposal.pdf')).pages)
slide_pages = len(pymupdf.open(str(SUB / 'TEMIX_Part1_Slides.pdf')))
check('report <= 5 pages', rep_pages <= 5, f'{rep_pages}')
check('proposal == 2 pages', prop_pages == 2, f'{prop_pages}')
check('slides <= 8 frames', slide_pages <= 8, f'{slide_pages}')
check('slides 16:9', abs(pymupdf.open(str(SUB / 'TEMIX_Part1_Slides.pdf'))[0].rect.width /
                         pymupdf.open(str(SUB / 'TEMIX_Part1_Slides.pdf'))[0].rect.height - 16 / 9) < 0.02)

# 3. PDF vs DOCX numeric parity (every number in the PDF appears in the DOCX)
for stem in ('TEMIX_Part1_Report', 'TEMIX_Part1_Proposal'):
    pt = pdf_text(SUB / f'{stem}.pdf')
    dt = docx_text(SUB / f'{stem}.docx')
    pn = re.findall(r'\d[\d,]*(?:\.\d+)?', pt)
    dn = set(re.findall(r'\d[\d,]*(?:\.\d+)?', dt))
    missing = sorted({n for n in pn if n not in dn})
    check(f'{stem}: every PDF number present in DOCX', not missing, f'missing={missing[:8]}')
    # word-level parity after normalising whitespace and separating hyphenation
    pw = norm(pt).split()
    dw = norm(dt).split()
    check(f'{stem}: DOCX word count within 2% of PDF', abs(len(dw) - len(pw)) / max(len(pw), 1) < 0.02,
          f'pdf {len(pw)} docx {len(dw)}')

# 4. references and AI Use Declaration in both formats
REPORT_REFS = ('ITU-R', 'M.2410-0', '23.288', 'MEC 003', '13849-1', '3691-4', 'AI use')
PROPOSAL_REFS = ('Candidate README', 'Task 1 data audit', 'Task 3.1 final verification',
                 '13849-1', '3691-4', 'Multi-access Edge', 'AI use')
for stem, terms in (('TEMIX_Part1_Report', REPORT_REFS), ('TEMIX_Part1_Proposal', PROPOSAL_REFS)):
    pt, dt = pdf_text(SUB / f'{stem}.pdf'), docx_text(SUB / f'{stem}.docx')
    for term in terms:
        check(f'{stem}: "{term}" in PDF and DOCX', has_term(pt, term) and has_term(dt, term))

# proposal: all four of its own numbered references are cited in the body
prop_pt = pdf_text(SUB / 'TEMIX_Part1_Proposal.pdf')
body, _, refs = prop_pt.partition('[1] Candidate README')
cited_prop = set(re.findall(r'\[([1-4](?:[,\s\u2013-]+[1-4])*)\]', body))
cited_nums = set()
for grp in cited_prop:
    for tok in re.findall(r'[1-4]', grp):
        cited_nums.add(tok)
check('proposal: all four references cited in body', cited_nums == {'1', '2', '3', '4'},
      f'cited={sorted(cited_nums)}')

# 5. report has no uncited reference number: every [n] in body maps to the list
rep_pt = pdf_text(SUB / 'TEMIX_Part1_Report.pdf')
body_text, _, ref_text = rep_pt.partition('\nReferences')
cited = set(re.findall(r'\[(\d)\]', body_text))
listed = set(re.findall(r'\[(\d)\]', ref_text))
check('report: every body citation matches a listed reference', cited and cited <= listed,
      f'cited={sorted(cited)} listed={sorted(listed)}')

# 6. prediction CSV against locked hash
sha = hashlib.sha256((SUB / 'pqos_predictions.csv').read_bytes()).hexdigest()
import json
locked = json.loads((ROOT / 'outputs/task3/prediction_validation.json').read_text())['sha256']
check('pqos_predictions.csv matches locked SHA-256', sha == locked, sha)
check('submission CSV == deliverables CSV',
      (SUB / 'pqos_predictions.csv').read_bytes() == (ROOT / 'deliverables/pqos_predictions.csv').read_bytes())

# 7. slide text invariants
slides = [pg.get_text() for pg in pymupdf.open(str(SUB / 'TEMIX_Part1_Slides.pdf'))]
allt = '\n'.join(slides)
for term in ('2/12', '99.86', '40.0', '99.98', '45.0', '182.3', '619.3', '0.300', '0.072', 'Sử dụng AI'):
    check(f'slides mention: {term}', squash(term) in squash(allt))
check('slide titles in expected order',
      all(squash(k) in squash(slides[i]) for i, k in enumerate(['5G smart port', 'Kiểm tra dữ liệu', 'Khả thi',
                                                         'Khuyến nghị', 'Phương pháp', 'Kết quả',
                                                         'Kiến trúc', 'Kế hoạch pilot'])))

ok = sum(1 for _, b, _ in results if b)
print(f'\n{ok}/{len(results)} submission checks passed')
sys.exit(0 if ok == len(results) else 1)
