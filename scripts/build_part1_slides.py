"""Build the TEMIX Part 1 slide deck (8 slides, 16:9) from the audited outputs.

Outputs:
    submission/TEMIX_Part1_Slides.pptx  (8-slide editable deck)
    outputs/part1_slides/slide2_coverage.png
    outputs/part1_slides/slide6_models.png

The PDF slide deck is compiled from docs/latex/TEMIX_Part1_Slides.tex by
scripts/build_latex_docs.py.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

OUT = ROOT / "outputs" / "part1_slides"
SUB = ROOT / "submission"
OUT.mkdir(parents=True, exist_ok=True)
SUB.mkdir(parents=True, exist_ok=True)

NAVY = RGBColor(0x16, 0x32, 0x4A)
TEAL = RGBColor(0x16, 0x73, 0x6B)
INK = RGBColor(0x1C, 0x2B, 0x38)
MUTED = RGBColor(0x52, 0x65, 0x75)
PALE = RGBColor(0xEE, 0xF4, 0xF8)
PALE2 = RGBColor(0xF6, 0xF9, 0xFB)
GREEN = RGBColor(0xD8, 0xEF, 0xDD)
GREEN_D = RGBColor(0x14, 0x6B, 0x2E)
AMBER = RGBColor(0xF7, 0xEC, 0xD2)
AMBER_D = RGBColor(0x7D, 0x5A, 0x0A)
RED = RGBColor(0xF3, 0xDE, 0xDE)
RED_D = RGBColor(0x9D, 0x2B, 0x24)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RULE = RGBColor(0xC3, 0xD0, 0xDA)

W = Inches(13.333)
H = Inches(7.5)


def load():
    t1 = ROOT / "outputs/task1"
    t2 = ROOT / "outputs/task2"
    t3 = ROOT / "outputs/task3"
    return dict(
        fm=pd.read_csv(t2 / "feasibility_matrix.csv"),
        imb=pd.read_csv(t1 / "campaign_imbalance.csv"),
        mc=pd.read_csv(t3 / "model_comparison.csv"),
        ff=pd.read_csv(t3 / "fixed_fpr_comparison.csv"),
        ev=pd.read_csv(t3 / "event_metric_reconciliation.csv").set_index("metric").value,
        lock=json.loads((t3 / "final_model_selection.json").read_text()),
        issues=pd.read_csv(t1 / "data_issue_register.csv").set_index("issue_id"),
    )


def make_figures(d):
    fm = d["fm"]
    # ---- slide 2: exposure heatmap by device type x technology ----
    order = [("quay_crane", "Quay crane"), ("yard_crane", "Yard crane"), ("agv", "AGV")]
    techs = [("LTE", "LTE"), ("NR_NSA", "5G NSA"), ("NR_SA", "5G SA"), ("WIFI6", "Wi-Fi 6")]
    mat = np.array([[fm[(fm.device_type == dv) & (fm.tech == tc)].observed_seconds.iloc[0] / 3600
                     for tc, _ in techs] for dv, _ in order])
    fig, ax = plt.subplots(figsize=(6.6, 2.9), dpi=200)
    im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=mat.max() * 1.05)
    ax.set_xticks(range(4), [t for _, t in techs], fontsize=10)
    ax.set_yticks(range(3), [t for _, t in order], fontsize=10)
    for i in range(3):
        for j in range(4):
            ax.text(j, i, f"{mat[i, j]:.1f} h", ha="center", va="center", fontsize=10,
                    color="white" if mat[i, j] > mat.max() * 0.55 else "#16324a")
    ax.set_title("Observed exposure per device type and technology (probe-hours)", fontsize=11,
                 color="#16324a", fontweight="bold", pad=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout(pad=0.5)
    fig.savefig(OUT / "slide2_coverage.png", facecolor="white")
    plt.close(fig)

    # ---- slide 6: model comparison ----
    mc = d["mc"].set_index("model")
    ff = d["ff"].set_index(["model", "target_fpr"])
    models = ["M0", "M1", "M2", "M2_WEIGHTED", "M3", "M4"]
    labels = ["M0", "M1", "M2", "M2w", "M3", "M4"]
    ap = [mc.loc[m, "average_precision"] for m in models]
    rec = [ff.loc[(m, 0.05), "recall"] * 100 for m in models]
    cols = ["#8b9baa", "#a04d2f", "#16736b", "#6d8fa8", "#7c622c", "#6d5488"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), dpi=200)
    fig.subplots_adjust(bottom=0.32)
    x = np.arange(len(models))
    axes[0].bar(x, ap, color=cols, width=0.68)
    axes[0].set_xticks(x, labels, fontsize=9)
    axes[0].set_ylim(0, 0.42)
    axes[0].set_title("Temporal-block average precision (AP)", fontsize=11, color="#16324a",
                      fontweight="bold")
    for xi, v in zip(x, ap):
        axes[0].text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=8.5, color="#1c2b38")
    axes[0].axhline(mc.loc["M2", "prevalence"], color="#8b9baa", ls=":", lw=1.2)
    axes[0].set_facecolor("white")
    axes[1].bar(x, rec, color=cols, width=0.68)
    axes[1].set_xticks(x, labels, fontsize=9)
    axes[1].set_ylim(0, 50)
    axes[1].set_title("Recall at ~5% false-positive rate (%)", fontsize=11, color="#16324a",
                      fontweight="bold")
    for xi, v in zip(x, rec):
        axes[1].text(xi, v + 0.9, f"{v:.1f}", ha="center", fontsize=8.5, color="#1c2b38")
    axes[1].set_facecolor("white")
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(axis="y", labelsize=8.5)
    fig.text(0.5, 0.015,
             "M0 prevalence  \u00b7  M1 engineering rules  \u00b7  M2 logistic (locked)  \u00b7  M2w balanced logistic  \u00b7  M3 LightGBM  \u00b7  M4 XGBoost",
             ha="center", fontsize=7.4, color="#526575")
    fig.tight_layout(pad=0.6, rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "slide6_models.png", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- helpers

def add_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def txt(slide, left, top, width, height, runs, size=16, color=INK, bold=False,
        align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.0, space_after=6, font="Segoe UI"):
    """runs is a list of (text, opts) tuples rendered as one paragraph of runs.

    opts may override size, color, bold, italic, font.
    """
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = spacing
    p.space_after = Pt(space_after)
    for item in runs:
        text, opts = item if isinstance(item, tuple) else (item, {})
        r = p.add_run()
        r.text = text
        r.font.size = Pt(opts.get("size", size))
        r.font.color.rgb = opts.get("color", color)
        r.font.bold = opts.get("bold", bold)
        r.font.italic = opts.get("italic", False)
        r.font.name = opts.get("font", font)
    return box


def rect(slide, left, top, width, height, fill, line=None, radius=None, shape=MSO_SHAPE.RECTANGLE):
    shp = slide.shapes.add_shape(shape, left, top, width, height)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.75)
    shp.shadow.inherit = False
    if shp.has_text_frame:
        shp.text_frame.text = ""
    return shp


def title_bar(slide, kicker, title):
    rect(slide, Inches(0), Inches(0), W, Inches(0.09), NAVY)
    txt(slide, Inches(0.55), Inches(0.3), Inches(11.5), Inches(0.3),
        [(kicker, {"size": 10, "bold": True, "color": TEAL})], size=10, space_after=0)
    txt(slide, Inches(0.55), Inches(0.56), Inches(12.2), Inches(0.6),
        [(title, {"size": 24, "bold": True, "color": NAVY})], size=24, space_after=0)
    rect(slide, Inches(0.55), Inches(1.22), Inches(12.23), Emu(9525), RULE)


def footer(slide, n, total=8):
    txt(slide, Inches(0.55), Inches(7.12), Inches(8.0), Inches(0.22),
        [("TEMIX · Part 1 · 5G connectivity feasibility and predictive QoS", {"size": 8, "color": MUTED})],
        size=8, space_after=0)
    txt(slide, Inches(11.3), Inches(7.12), Inches(1.48), Inches(0.22),
        [(f"{n} / {total}", {"size": 8, "color": MUTED})], size=8, space_after=0, align=PP_ALIGN.RIGHT)


def bullets(slide, left, top, width, height, items, size=15, color=INK, bullet_color=TEAL,
            gap=7, marker="\u25aa  "):
    paras = []
    for it in items:
        if isinstance(it, str):
            paras.append([(marker, {"color": bullet_color, "size": size * 0.8, "bold": True}),
                          (it, {"size": size, "color": color})])
        else:
            lead, rest = it
            paras.append([(marker, {"color": bullet_color, "size": size * 0.8, "bold": True}),
                          (lead, {"size": size, "color": color, "bold": True}),
                          (rest, {"size": size, "color": color})])
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    for i, runs in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.02
        for text, opts in runs:
            r = p.add_run()
            r.text = text
            r.font.size = Pt(opts.get("size", size))
            r.font.color.rgb = opts.get("color", color)
            r.font.bold = opts.get("bold", False)
            r.font.name = "Segoe UI"
    return box


def native_table(slide, left, top, width, height, rows, col_widths, header=True,
                 font_size=12, header_size=12, row_height=None):
    """rows: list of list of (text, dict) where dict may set fill/fg/bold/size/align."""
    nrow, ncol = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nrow, ncol, left, top, width, height)
    table = shape.table
    total = sum(col_widths)
    for j, cw in enumerate(col_widths):
        table.columns[j].width = Emu(int(width * cw / total))
    if row_height:
        for i, rh in enumerate(row_height):
            table.rows[i].height = Emu(rh)
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            text, opts = cell if isinstance(cell, tuple) else (cell, {})
            c = table.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = opts.get("fill", NAVY if (header and i == 0) else (PALE2 if i % 2 else WHITE))
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = opts.get("align", PP_ALIGN.LEFT)
            r = p.add_run()
            r.text = text
            r.font.size = Pt(opts.get("size", header_size if (header and i == 0) else font_size))
            r.font.bold = opts.get("bold", header and i == 0)
            r.font.color.rgb = opts.get("fg", WHITE if (header and i == 0) else INK)
            r.font.name = "Segoe UI"
    return table


# ---------------------------------------------------------------- slides

def slide1(prs, d):
    s = add_slide(prs)
    rect(s, Inches(0), Inches(0), W, Inches(0.09), NAVY)
    rect(s, Inches(0), Inches(0.09), Inches(0.22), Inches(7.41), NAVY)
    txt(s, Inches(0.75), Inches(0.55), Inches(11.8), Inches(0.3),
        [("TEMIX · PART 1 · 5G SMART PORT ASSESSMENT", {"size": 11, "bold": True, "color": TEAL})], space_after=0)
    txt(s, Inches(0.75), Inches(0.95), Inches(11.8), Inches(1.4),
        [("Is 5G really needed?", {"size": 40, "bold": True, "color": NAVY})], space_after=0)
    txt(s, Inches(0.75), Inches(1.62), Inches(11.8), Inches(0.9),
        [("Connectivity feasibility and 10-second early warning for remote cranes and AGVs at a Vietnamese container terminal",
          {"size": 19, "color": MUTED})], space_after=0)
    rect(s, Inches(0.75), Inches(2.55), Inches(11.8), Emu(12700), RULE)

    txt(s, Inches(0.75), Inches(2.78), Inches(5.55), Inches(0.3),
        [("THE QUESTION", {"size": 10.5, "bold": True, "color": TEAL})], space_after=4)
    bullets(s, Inches(0.75), Inches(3.08), Inches(5.55), Inches(2.4), [
        ("Remote cranes: ", "4 HD camera streams need uplink; remote commands need low latency."),
        ("AGVs: ", "telemetry plus a hard safety-stop latency bound."),
        ("Options on the table: ", "public LTE, 5G NSA, 5G SA, private Wi-Fi 6, or a mix."),
        ("Management asks: ", "which connectivity for which machine, what evidence, and what happens when the link degrades?"),
    ], size=13.5, gap=7, marker="\u2022  ")

    txt(s, Inches(6.75), Inches(2.78), Inches(5.8), Inches(0.3),
        [("ASSESSMENT OBJECTIVES", {"size": 10.5, "bold": True, "color": TEAL})], space_after=4)
    bullets(s, Inches(6.75), Inches(3.08), Inches(5.8), Inches(2.4), [
        ("Task 1 — ", "audit a 14-day synthetic campaign: coverage, quality, fair comparisons."),
        ("Task 2 — ", "decide 12 device × technology cells against the supplied requirements."),
        ("Task 3 — ", "predict P(UL < 30 Mbps or link loss) within the next 10 s."),
        ("Task 4 — ", "a two-page pilot proposal with fallback and responsible-AI rules."),
    ], size=13.5, gap=7, marker="\u2022  ")

    rect(s, Inches(0.75), Inches(5.75), Inches(11.8), Inches(0.72), PALE)
    txt(s, Inches(0.95), Inches(5.84), Inches(11.4), Inches(0.56),
        [("Requirements (requirements.csv)   ", {"size": 11.5, "bold": True, "color": NAVY}),
         ("Quay crane ≥30 Mbps UL for 99% · RTT ≤50 ms at P99.9    |    Yard crane ≥20 Mbps for 99% · ≤50 ms at P99.9    |    AGV ≥2 Mbps for 99.9% · ≤30 ms at P99.99",
          {"size": 11.5, "color": INK})], space_after=0)
    txt(s, Inches(0.75), Inches(6.75), Inches(11.8), Inches(0.3),
        [("All campaign data are synthetic. Evidence from Tasks 1–3 of the candidate package; presentation 10 min + Q&A.",
          {"size": 10, "color": MUTED})], space_after=0)
    footer(s, 1)


def slide2(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 1 · DATA AUDIT", "Campaign overview and data-quality findings")
    s.shapes.add_picture(str(OUT / "slide2_coverage.png"), Inches(0.55), Inches(1.55), width=Inches(6.15))
    txt(s, Inches(0.55), Inches(4.05), Inches(6.15), Inches(0.25),
        [("Uneven exposure dominates pooled summaries: 12.6k–83.6k s per cell; 43 of 224 tech × day × shift cells empty.",
          {"size": 10.5, "color": MUTED})], space_after=0)
    bullets(s, Inches(0.55), Inches(4.45), Inches(6.15), Inches(2.4), [
        ("5–18 Oct 2026 (UTC+7), ", "12 probes, 4 technologies, 1 Hz, 329,524 rows"),
        ("573 campaign sessions ", "(538 completed, 35 aborted, 0 missing) + 267 held out from Task 3"),
        ("34 ship calls ", "as a schedule-based berth proxy"),
    ], size=12.5, gap=5, marker="\u2022  ")

    txt(s, Inches(7.0), Inches(1.52), Inches(5.8), Inches(0.3),
        [("ISSUES THAT CHANGE CONCLUSIONS", {"size": 10.5, "bold": True, "color": TEAL})], space_after=4)
    rows = [
        [("Issue (evidence)", {}), ("Handling", {})],
        [("984 exact duplicate rows", {"bold": True}), ("one representative per session-second", {})],
        [("22,872 UL rows > 500 Mbps — all on R03, integers, median 92,299", {"bold": True}),
         ("unit suspect; excluded from strict UL, bounds reported", {})],
        [("24,827 negative one-way delays (one device)", {"bold": True}), ("OWD unused; RTT retained", {})],
        [("1,609 zero-UL rows, all Wi-Fi 6", {"bold": True}), ("kept as recorded UL", {})],
        [("1,325 origin coordinates; 66,201 rows with AP label only", {"bold": True}), ("geometry/spatial only; no AP attribution", {})],
        [("35 aborts only on quay cranes (26/158 on 5G SA); 15,260 s unobserved", {"bold": True}),
         ("kept as failure evidence; conservative scenario C", {})],
        [("7,538 coincident device-seconds across sessions", {"bold": True}), ("distinct sessions; block resampling", {})],
    ]
    native_table(s, Inches(7.0), Inches(1.85), Inches(5.8), Inches(4.2), rows, [4.1, 1.9],
                 font_size=9.5, header_size=10)
    txt(s, Inches(7.0), Inches(6.05), Inches(5.8), Inches(0.9),
        [("Fair comparisons: 3 pre-set levels — all 18 pairs descriptive (A); 18/18 coarse conditional (B); only 5/18 fine contrasts supported (C), 12 insufficient, 1 not comparable. Technology assignment was not randomised.",
          {"size": 10, "color": MUTED})], space_after=0)
    footer(s, 2)


def slide3(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 2 · FEASIBILITY", "Feasibility results: 2 of 12 cells meet both observed thresholds")
    fm = d["fm"].set_index(["device_type", "tech"])
    techs = [("LTE", "LTE"), ("NR_NSA", "5G NSA"), ("NR_SA", "5G SA"), ("WIFI6", "Wi-Fi 6")]
    devs = [("quay_crane", "Quay crane"), ("yard_crane", "Yard crane"), ("agv", "AGV")]

    def cellrow(dev):
        r = [("", {"fill": NAVY}),]
        row = [(dev[1], {"fill": NAVY, "fg": WHITE, "bold": True, "size": 13})]
        for tc, tname in techs:
            x = fm.loc[(dev[0], tc)]
            ok_ul = x.ul_empirical == "PASS"
            ok_rtt = x.rtt_empirical == "PASS"
            meet = ok_ul and ok_rtt
            if dev[0] == "yard_crane":
                fill, fg = (GREEN, GREEN_D) if meet else (AMBER, AMBER_D)
                v = "Meets*" if meet else "Fails*"
            else:
                fill, fg = (GREEN, GREEN_D) if meet else (RED, RED_D)
                v = "Meets" if meet else "Fails"
            four = [("", {})]
            text = f"{x.ul_observed_pct:.2f}% UL\n{x.rtt_observed_ms:.1f} ms P{x.rtt_percentile:g}"
            row.append((text, {"fill": fill, "fg": fg, "bold": False, "size": 12.5, "align": PP_ALIGN.CENTER}))
        return row

    # Build a custom cell grid with verdict lines by overlaying labels
    rows = [[("Device", {"fill": NAVY, "fg": WHITE, "bold": True, "size": 12.5, "align": PP_ALIGN.CENTER})]
            + [(t[1], {"fill": NAVY, "fg": WHITE, "bold": True, "size": 13, "align": PP_ALIGN.CENTER}) for t in techs]]
    for dev in devs:
        row = [(dev[1], {"fill": NAVY, "fg": WHITE, "bold": True, "size": 13})]
        for tc, tname in techs:
            x = fm.loc[(dev[0], tc)]
            ok_ul, ok_rtt = x.ul_empirical == "PASS", x.rtt_empirical == "PASS"
            meet = ok_ul and ok_rtt
            if dev[0] == "yard_crane":
                fill, fg, v = (GREEN, GREEN_D, "Meets*") if meet else (AMBER, AMBER_D, "Fails*")
            else:
                fill, fg, v = (GREEN, GREEN_D, "Meets") if meet else (RED, RED_D, "Fails")
            row.append((f"{x.ul_observed_pct:.2f}% UL\n{x.rtt_observed_ms:.1f} ms P{x.rtt_percentile:g}\n{v}",
                        {"fill": fill, "fg": fg, "bold": False, "size": 12.5, "align": PP_ALIGN.CENTER}))
        rows.append(row)
    native_table(s, Inches(0.55), Inches(1.48), Inches(8.15), Inches(3.35), rows, [1.55, 1.65, 1.65, 1.65, 1.65],
                 font_size=12.5, header_size=12.5, row_height=[Inches(0.42)] + [Inches(0.95)] * 3)
    txt(s, Inches(0.55), Inches(4.92), Inches(8.15), Inches(0.5),
        [("Cell: observed UL time-availability · RTT at the required percentile · verdict.  ", {"size": 10, "color": MUTED}),
         ("* ", {"size": 10, "color": MUTED, "bold": True}),
         ("Yard-crane UL magnitude unresolved (device R03): strict estimates shown, scheduled bounds 78.4–99.98% for 5G SA.", {"size": 10, "color": MUTED})],
        space_after=0)

    bullets(s, Inches(9.05), Inches(1.5), Inches(3.75), Inches(4.9), [
        ("Two observed passes: ", "quay Wi-Fi 6 (99.864%, 40.0 ms) and yard 5G SA (99.979%, 45.0 ms)."),
        ("All AGV arms miss 30 ms P99.99: ", "best is 5G SA at 182.3 ms."),
        ("Assurance insufficient everywhere: ", "1.26–83.64 expected tail rows per cell."),
        ("Conservative abort scenario: ", "quay 5G SA UL drops to 73.6%, cellular RTT quantiles infinite; Wi-Fi 6 unchanged."),
        ("Where it fails: ", "berth proxy 35.7% vs 2.8% UL misses; 06–12h 24.4% vs 2.1% at night."),
    ], size=12.5, gap=6, marker="\u25aa  ")
    footer(s, 3)


def slide4(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 2 · RECOMMENDATIONS", "Technology recommendations across all three device categories")
    rows = [
        [("Device", {}), ("Recommendation (pilot basis)", {}), ("Evidence", {}), ("What must change / be assumed", {})],
        [("Quay cranes", {"bold": True, "fill": NAVY, "fg": WHITE}),
         ("Private Wi-Fi 6 on the measured crane corridor, with an independently enforced local safe pause.", {}),
         ("Wi-Fi 6 99.864% UL, 40.0 ms P99.9, 0/27 aborts; 5G SA 83.439%, 60.4 ms, 26/158 aborts.", {}),
         ("Instrument AP identity and roaming; test interference, concurrent camera load and redundant coverage; fail-safe handoff at berth extremes. 5G SA secondary only after failover tests.", {})],
        [("Yard cranes", {"bold": True, "fill": NAVY, "fg": WHITE}),
         ("Conditional 5G SA pilot after re-measuring the disputed uplink scale and all scheduled exposure.", {}),
         ("5G SA 99.979% strict UL, 45.0 ms P99.9; scheduled bounds 78.4–99.98%. Wi-Fi 6 missed RTT (239.6 ms).", {}),
         ("Recalibrate UL units across stack geometries; confirm operator coverage and QoS commitments; test handovers and cell-edge coverage; local safe hold and supervised handback.", {})],
        [("AGVs", {"bold": True, "fill": NAVY, "fg": WHITE}),
         ("Keep time-critical control on-board; wireless only for supervised traffic and telemetry until a route trial verifies P99.99.", {}),
         ("All four miss 30 ms P99.99: 182.3 (5G SA), 263.1 (NSA), 273.0 (LTE), 619.3 (Wi-Fi 6) ms; Wi-Fi 6 also misses UL (94.33%).", {}),
         ("Route trials with added cells, private 5G SA and on-site edge breakout; verify fail-safe with independent route traversals and measured switchover.", {})],
    ]
    native_table(s, Inches(0.55), Inches(1.45), Inches(12.23), Inches(4.35), rows, [1.45, 3.4, 3.3, 4.1],
                 font_size=11.5, header_size=12, row_height=[Inches(0.4)] + [Inches(1.28)] * 3)
    rect(s, Inches(0.55), Inches(6.0), Inches(12.23), Inches(0.86), PALE)
    txt(s, Inches(0.75), Inches(6.09), Inches(11.85), Inches(0.7),
        [("Assumptions: ", {"size": 11, "bold": True, "color": NAVY}),
         ("synthetic campaign; no network slicing, QoS flow or operator SLA is assumed; LTE and 5G NSA failed both crane requirements in every tested cell configuration; fallbacks are local and independent of the network. These are pilot candidates, not deployment approvals.",
          {"size": 11, "color": INK})], space_after=0)
    footer(s, 4)


def slide5(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 3 · METHOD", "Predictive QoS: a 10-second drop warning from trailing history")
    # left: target + features
    txt(s, Inches(0.55), Inches(1.45), Inches(6.0), Inches(0.3),
        [("TARGET", {"size": 10.5, "bold": True, "color": TEAL})], space_after=3)
    bullets(s, Inches(0.55), Inches(1.78), Inches(6.0), Inches(2.2), [
        "For each query: quay crane on 5G SA with a healthy link (UL ≥ 40 Mbps over the last 10 s) and 60 s of 1 Hz history.",
        "Predict P(UL < 30 Mbps at any second in t+1…t+10 s, or the link is lost).",
        "Only the UL part is observable: 35 aborts have no loss-onset timestamp; all end below 30 Mbps (max 3.6).",
    ], size=12.5, gap=5)
    txt(s, Inches(0.55), Inches(3.65), Inches(6.0), Inches(0.3),
        [("FEATURES (278, FIVE GROUPS)", {"size": 10.5, "bold": True, "color": TEAL})], space_after=3)
    bullets(s, Inches(0.55), Inches(3.98), Inches(6.0), Inches(2.0), [
        ("UL/DL level 76 · UL/DL change 49: ", "trailing means, percentiles, slopes, run lengths over 1–60 s."),
        ("Radio 72 · latency & loss 72: ", "SINR/RSRP, RTT, packet loss over 5–60 s windows."),
        ("Context 9: ", "position, cell distance, serving changes, time of day."),
        ("Only data at or before the anchor; ", "future-perturbation test confirmed identical features."),
    ], size=12, gap=4)

    # right: timeline diagram (all coordinates converted to EMU here)
    x0, y0 = 6.95, 1.62
    rect(s, Inches(x0), Inches(y0), Inches(5.83), Inches(3.05), PALE2, line=RULE)
    txt(s, Inches(x0 + 0.18), Inches(y0 + 0.07), Inches(5.5), Inches(0.25),
        [("ANCHOR CONSTRUCTION (1 Hz GRID)", {"size": 9.5, "bold": True, "color": TEAL})], space_after=0)
    bx, by, bw, bh = x0 + 0.25, y0 + 0.62, 5.35, 0.52
    nl = chr(10)
    seg = [(0.0, 0.80, "60 s trailing history" + nl + "(t\u221259 \u2026 t)", NAVY, WHITE, 9.0),
           (0.80, 0.20, "horizon" + nl + "t+1 \u2026 t+10", RGBColor(0x8B, 0x5A, 0x2B), WHITE, 8.5)]
    for frac, width, label, fill, fg, fsize in seg:
        shp = rect(s, Inches(bx + frac * bw), Inches(by), Inches(width * bw), Inches(bh), fill)
        tf = shp.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Emu(0)
        tf.margin_top = tf.margin_bottom = Emu(0)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 0.95
        r = p.add_run()
        r.text = label
        r.font.size = Pt(fsize)
        r.font.bold = True
        r.font.color.rgb = fg
        r.font.name = "Segoe UI"
    # healthy sub-window: the last 10 s of the history, drawn as a teal rail underneath
    rail_y = by + bh + 0.06
    rail_x = bx + 0.80 * bw - 0.10 * bw
    rect(s, Inches(rail_x), Inches(rail_y), Inches(0.10 * bw), Inches(0.07), TEAL)
    txt(s, Inches(bx), Inches(rail_y + 0.14), Inches(0.80 * bw), Inches(0.22),
        [("healthy 10 s = last 10 s of the history, all UL \u2265 40 Mbps", {"size": 8.5, "color": TEAL, "bold": True})],
        space_after=0, align=PP_ALIGN.RIGHT)
    # anchor marker at the boundary between history and horizon
    ax = bx + 0.80 * bw
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(ax), Inches(by - 0.22), Emu(19050), Inches(bh + 0.30))
    line.fill.solid(); line.fill.fore_color.rgb = NAVY; line.line.fill.background(); line.shadow.inherit = False
    txt(s, Inches(ax - 0.55), Inches(by - 0.50), Inches(0.9), Inches(0.24),
        [("anchor t", {"size": 8.5, "bold": True, "color": NAVY})], space_after=0, align=PP_ALIGN.CENTER)
    txt(s, Inches(bx), Inches(by + bh + 0.48), Inches(bw), Inches(0.22),
        [("label = 1 if UL < 30 Mbps at any second in the horizon, or the link is lost; bar not to scale (60 s : 10 s).",
          {"size": 8.5, "color": MUTED})], space_after=0)
    txt(s, Inches(x0 + 0.25), Inches(y0 + 2.42), Inches(5.3), Inches(0.30),
        [("42,921 of 74,628 complete-history seconds are healthy anchors; 2,314 positive anchors (316 episodes), 39,945 negative, 662 unresolved.",
          {"size": 8.5, "color": MUTED})], space_after=0)

    # chronological blocks
    txt(s, Inches(x0), Inches(y0 + 3.25), Inches(5.83), Inches(0.3),
        [("CHRONOLOGICAL VALIDATION — WHOLE DAYS, WHOLE SESSIONS", {"size": 9.5, "bold": True, "color": TEAL})], space_after=0)
    nl = chr(10)
    blocks = [("Fit 5\u20139 Oct" + nl + "20,390 labels", NAVY),
              ("Calibrate" + nl + "10 Oct", RGBColor(0x36, 0x6F, 0xA5)),
              ("Threshold" + nl + "11 Oct", TEAL),
              ("Evaluate" + nl + "12\u201314 Oct" + nl + "14,407 labels", RGBColor(0x7C, 0x62, 0x2C))]
    step = 5.83 / 4
    bw2 = step - 0.08
    for i, (label, fill) in enumerate(blocks):
        shp = rect(s, Inches(x0 + i * step), Inches(y0 + 3.58), Inches(bw2), Inches(0.78), fill)
        tf = shp.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Emu(0)
        tf.margin_top = tf.margin_bottom = Emu(0)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 0.95
        r = p.add_run()
        r.text = label
        r.font.size = Pt(9)
        r.font.bold = True
        r.font.color.rgb = WHITE
        r.font.name = "Segoe UI"
    txt(s, Inches(x0), Inches(y0 + 4.45), Inches(5.83), Inches(0.5),
        [("267 held-out sessions (3,455 queries) quarantined with a device-time embargo and opened only after model, calibrator and threshold lock.",
          {"size": 9, "color": MUTED})], space_after=0)

    rect(s, Inches(0.55), Inches(6.42), Inches(6.0), Inches(0.55), PALE)
    txt(s, Inches(0.72), Inches(6.5), Inches(5.7), Inches(0.42),
        [("Families: ", {"size": 10.5, "bold": True, "color": NAVY}),
         ("prevalence baseline · 3-feature rules · L2 logistic (locked) · balanced logistic · LightGBM · XGBoost.", {"size": 10.5, "color": INK})],
        space_after=0)
    footer(s, 5)


def slide6(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 3 · RESULTS", "Model performance and the limits of the warning")
    s.shapes.add_picture(str(OUT / "slide6_models.png"), Inches(0.55), Inches(1.42), width=Inches(7.25))
    ev = d["ev"]
    txt(s, Inches(0.55), Inches(4.35), Inches(7.25), Inches(0.3),
        [("Temporal block: 14,407 labelled anchors, 790 positive (5.48%); 3 evaluation days.",
          {"size": 10, "color": MUTED})], space_after=0)
    bullets(s, Inches(0.55), Inches(4.75), Inches(7.25), Inches(2.2), [
        ("Discrimination: ", "AP 0.300 vs 0.072 for the rule baseline; at a common 4.99% FPR recall 35.19% vs 8.10%."),
        ("Locked operating threshold: ", "37.72% recall at 6.10% FPR — and 63.2 false-alarm clusters per labelled session-hour."),
        ("Event coverage: ", "50/477 episodes detected; exactly 10 s ahead for 29/477. 133 episodes had an eligible anchor; first-hit attribution assigns 103 of them an opportunity (81 at −10 s, 35.8% timely)."),
    ], size=12.5, gap=5, marker="\u25aa  ")

    rect(s, Inches(8.05), Inches(1.42), Inches(4.73), Inches(5.35), PALE2, line=RULE)
    txt(s, Inches(8.25), Inches(1.54), Inches(4.35), Inches(0.3),
        [("WHAT THE NUMBERS DO NOT SAY", {"size": 10.5, "bold": True, "color": TEAL})], space_after=4)
    bullets(s, Inches(8.25), Inches(1.88), Inches(4.35), Inches(4.6), [
        ("Link loss is unlabelled: ", "the target is the observable UL-drop proxy only."),
        ("Not calibrated: ", "top bin 0.42 predicted vs 0.26 observed; low bin 0.004 vs 0.023."),
        ("No actuation margin: ", "10 s is a timestamp lead; sensing, scoring and crane reaction are extra."),
        ("Small sample: ", "3 evaluation days; 344 episodes had no healthy anchor in the prior 10 s."),
        ("Colab tuning (300 trials: 186 completed) ", "raised development AP 0.529→0.535 with no operating-day gain; not adopted."),
        ("Rare-event tails are unverifiable ", "at 99.9%/99.99% with this exposure."),
    ], size=11, gap=5, marker="\u25aa  ")
    footer(s, 6)


def slide7(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 4 · ARCHITECTURE", "Proposed architecture: measured findings, proposed design, assumptions")
    s.shapes.add_picture(str(ROOT / "docs/assets/proposal_architecture.png"), Inches(0.55), Inches(1.42), width=Inches(12.23))
    txt(s, Inches(0.55), Inches(4.72), Inches(12.23), Inches(0.25),
        [("Figure 1 of the two-page proposal. Independent safety controllers on every machine operate through radio, edge or model failure.",
          {"size": 9.5, "color": MUTED})], space_after=0)
    bullets(s, Inches(0.55), Inches(5.1), Inches(5.95), Inches(1.85), [
        ("Two classes of traffic: ", "camera uplink (capacity) and control (latency, reliability) — separated in tests."),
        ("Per-machine paths: ", "quay Wi-Fi 6 primary with a separate 5G SA path; yard 5G SA pilot; AGV 5G SA route trial."),
        ("Local safety independent of the network: ", "interlock, safe hold, onboard stop."),
    ], size=11.5, gap=4, marker="\u25aa  ")
    bullets(s, Inches(6.85), Inches(5.1), Inches(5.93), Inches(1.85), [
        ("One segmented on-site OT gateway ", "and one edge node for video, telemetry and fleet coordination."),
        ("Only quay NR_SA telemetry enters ", "the locked pQoS model; predictions are logged in shadow mode."),
        ("Proposed, not measured: ", "private 5G, edge breakout, extra cells and operator QoS are pilot hypotheses."),
    ], size=11.5, gap=4, marker="\u25aa  ")
    footer(s, 7)


def slide8(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 4 · PILOT PLAN", "Pilot plan, measurable KPIs and conclusions")
    rows = [
        [("Pilot measure", {}), ("Acceptance or reporting rule (from the proposal)", {})],
        [("UL and tail RTT", {"bold": True}),
         ("Quay ≥30 Mbps for 99% and P99.9 ≤50 ms · Yard ≥20 Mbps for 99% and P99.9 ≤50 ms · AGV ≥2 Mbps for 99.9% and P99.99 ≤30 ms", {})],
        [("Loss and failover", {"bold": True}),
         ("Losses per equipment-hour; duration P95 and max; joint loss; transition P95/P99; command or video gap — limits agreed with OEMs before drills", {})],
        [("Operational impact", {"bold": True}),
         ("Interruptions per equipment-hour; halted minutes; manual handbacks — compared with the current workflow by route or shift", {})],
        [("Prediction and safety", {"bold": True}),
         ("AP; recall at fixed FPR; false-alarm clusters per monitored hour; end-to-end lead ≥10 s; zero unsafe motion or restart in scripted drills", {})],
    ]
    native_table(s, Inches(0.55), Inches(1.42), Inches(12.23), Inches(3.15), rows, [2.25, 9.95],
                 font_size=11, header_size=11.5, row_height=[Inches(0.34)] + [Inches(0.68)] * 4)
    txt(s, Inches(0.55), Inches(4.72), Inches(12.23), Inches(0.3),
        [("PILOT DESIGN: one unit per category in a controlled area; calibrated UL probes; synchronized loss, recovery and heartbeat logs; repeat across independent devices, routes, shifts and days; drills before supervised trials.",
          {"size": 10.5, "color": MUTED})], space_after=0)

    txt(s, Inches(0.55), Inches(5.2), Inches(6.0), Inches(0.3),
        [("CONCLUSIONS", {"size": 10.5, "bold": True, "color": TEAL})], space_after=3)
    bullets(s, Inches(0.55), Inches(5.5), Inches(6.0), Inches(1.5), [
        "Show, don't assume: 2/12 cells passed observed thresholds; no cell has SLA-grade assurance.",
        "Recommended pilot split: Wi-Fi 6 (quay), conditional 5G SA (yard), onboard control + supervised wireless (AGV).",
        "pQoS is a supplementary shadow-mode signal with no motion authority.",
    ], size=11, gap=4, marker="\u25aa  ")
    txt(s, Inches(6.9), Inches(5.2), Inches(5.9), Inches(0.3),
        [("ACCOUNTABILITY & NEXT STEPS", {"size": 10.5, "bold": True, "color": TEAL})], space_after=3)
    bullets(s, Inches(6.9), Inches(5.5), Inches(5.9), Inches(1.5), [
        "Operators keep stop authority; OEMs define safe states; an independent assessor validates them; the port safety lead signs off.",
        "One command reproduces every table, figure and the 3,455-row prediction CSV; 41 tests pass.",
    ], size=11, gap=4, marker="\u25aa  ")
    rect(s, Inches(0.55), Inches(6.62), Inches(12.23), Inches(0.38), PALE)
    txt(s, Inches(0.7), Inches(6.67), Inches(11.95), Inches(0.3),
        [("AI use: AI-powered development tools (OpenAI Codex; Hermes Agent, DeepSeek) assisted with code, debugging, refactoring and documentation; the authors directed the research, validated all work, and retain full responsibility. See report AI use.",
          {"size": 8.5, "color": INK})], space_after=0)
    footer(s, 8)


def main():
    d = load()
    make_figures(d)
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H
    slide1(prs, d)
    slide2(prs, d)
    slide3(prs, d)
    slide4(prs, d)
    slide5(prs, d)
    slide6(prs, d)
    slide7(prs, d)
    slide8(prs, d)
    prs.core_properties.author = "Luong Minh Quan"
    prs.core_properties.last_modified_by = "Luong Minh Quan"
    prs.core_properties.title = "TEMIX Part 1 - 5G Smart Port Feasibility and Predictive QoS"
    out = SUB / "TEMIX_Part1_Slides.pptx"
    prs.save(out)
    print("Saved", out, len(prs.slides.__iter__.__self__._sldIdLst), "slides")
    print("slides:", len(prs.slides))


if __name__ == "__main__":
    main()
