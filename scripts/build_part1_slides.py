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
    txt(s, Inches(0.75), Inches(0.5), Inches(11.8), Inches(0.3),
        [("TEMIX · PART 1 · 5G SMART PORT ASSESSMENT", {"size": 12, "bold": True, "color": TEAL})], space_after=0)
    txt(s, Inches(0.75), Inches(0.9), Inches(11.8), Inches(0.75),
        [("Is 5G really needed?", {"size": 40, "bold": True, "color": NAVY})], space_after=0)
    txt(s, Inches(0.75), Inches(1.7), Inches(11.8), Inches(0.4),
        [("Connectivity and 10-second early warning for remote cranes and AGVs at a Vietnamese container terminal",
          {"size": 16, "color": MUTED})], space_after=0)
    txt(s, Inches(0.75), Inches(2.14), Inches(11.8), Inches(0.3),
        [("Luong Minh Quan", {"size": 13, "bold": True, "color": NAVY}),
         (" · Independent researcher, Hanoi", {"size": 13, "color": NAVY})], space_after=0)
    rect(s, Inches(0.75), Inches(2.62), Inches(11.8), Emu(12700), RULE)

    txt(s, Inches(0.75), Inches(2.85), Inches(5.4), Inches(0.3),
        [("THE QUESTION", {"size": 13, "bold": True, "color": TEAL})], space_after=4)
    bullets(s, Inches(0.75), Inches(3.25), Inches(5.4), Inches(2.5), [
        "Remote cranes need camera uplink and low command latency.",
        "AGVs add a hard stop-latency bound.",
        "Options: LTE, 5G NSA, 5G SA, private Wi-Fi 6, or a mix.",
        "Which link for which machine, on what evidence, and what happens when it degrades?",
    ], size=15, gap=8)

    txt(s, Inches(6.6), Inches(2.85), Inches(5.95), Inches(0.3),
        [("THE ANSWER (PILOT BASIS)", {"size": 13, "bold": True, "color": TEAL})], space_after=4)
    bullets(s, Inches(6.6), Inches(3.25), Inches(5.95), Inches(2.5), [
        ("Not everywhere: ", "only 2 of 12 device × technology cells met both thresholds."),
        ("Quay cranes: ", "private Wi-Fi 6."),
        ("Yard cranes: ", "5G SA, once uplink is re-measured."),
        ("AGVs: ", "no tested option meets 30 ms; keep control onboard."),
    ], size=15, gap=8)

    rect(s, Inches(0.75), Inches(5.85), Inches(11.8), Inches(0.72), PALE)
    txt(s, Inches(0.95), Inches(5.93), Inches(11.4), Inches(0.56),
        [("Requirements   ", {"size": 12, "bold": True, "color": NAVY}),
         ("Quay crane ≥30 Mbps uplink for 99%, RTT ≤50 ms at P99.9   |   Yard crane ≥20 Mbps for 99%, ≤50 ms at P99.9   |   AGV ≥2 Mbps for 99.9%, ≤30 ms at P99.99",
          {"size": 12, "color": INK})], space_after=0)
    txt(s, Inches(0.75), Inches(6.72), Inches(11.8), Inches(0.3),
        [("All campaign data are synthetic.", {"size": 10, "color": MUTED})], space_after=0)
    footer(s, 1)


def slide2(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 1 · DATA AUDIT", "Data audit: usable, but uneven and not designed for comparison")
    s.shapes.add_picture(str(OUT / "slide2_coverage.png"), Inches(0.55), Inches(1.5), width=Inches(5.9))
    bullets(s, Inches(0.55), Inches(4.45), Inches(5.9), Inches(2.3), [
        ("5–18 Oct 2026: ", "12 probes, 4 technologies, 1 Hz, 329,524 rows"),
        ("573 campaign sessions ", "(35 aborted) + 267 held out for Task 3"),
        ("34 ship calls ", "used as a berth-occupancy proxy"),
    ], size=14, gap=7)

    txt(s, Inches(6.75), Inches(1.45), Inches(6.0), Inches(0.3),
        [("ISSUES THAT CHANGE CONCLUSIONS", {"size": 12, "bold": True, "color": TEAL})], space_after=4)
    rows = [
        [("Issue (evidence)", {}), ("Handling", {})],
        [("43 of 224 technology × day × shift cells empty", {}), ("compare on shared support only", {})],
        [("984 exact duplicate rows", {}), ("one row per session-second", {})],
        [("22,872 uplink values > 500 Mbps, all on crane R03", {}), ("unit suspect: excluded, bounds reported", {})],
        [("24,827 negative one-way delays", {}), ("not used; RTT kept", {})],
        [("35 aborted sessions, all quay cranes (26/158 on 5G SA)", {}), ("kept as failures; worst case tested", {})],
        [("1,325 rows at (0,0); Wi-Fi APs not identified", {}), ("no per-AP analysis", {})],
        [("7,538 overlapping device-seconds", {}), ("kept; block resampling", {})],
    ]
    native_table(s, Inches(6.75), Inches(1.8), Inches(6.03), Inches(3.9), rows, [3.45, 2.55],
                 font_size=12, header_size=12, row_height=[Inches(0.36)] + [Inches(0.5)] * 7)
    rect(s, Inches(6.75), Inches(5.9), Inches(6.03), Inches(0.95), PALE)
    txt(s, Inches(6.9), Inches(5.98), Inches(5.8), Inches(0.8),
        [("Fair comparisons: ", {"size": 12, "bold": True, "color": NAVY}),
         ("all 18 technology pairs are descriptive only; just 5 of 18 matched contrasts (same device, day and location) are supported. No randomisation, so no causal claims.",
          {"size": 12, "color": INK})], space_after=0)
    footer(s, 2)


def slide3(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 2 · FEASIBILITY", "Feasibility: 2 of 12 cells meet both observed thresholds")
    fm = d["fm"].set_index(["device_type", "tech"])
    techs = [("LTE", "LTE"), ("NR_NSA", "5G NSA"), ("NR_SA", "5G SA"), ("WIFI6", "Wi-Fi 6")]
    devs = [("quay_crane", "Quay crane"), ("yard_crane", "Yard crane"), ("agv", "AGV")]
    head = {"fill": NAVY, "fg": WHITE, "bold": True, "size": 14, "align": PP_ALIGN.CENTER}
    rows = [[("Device", head)] + [(t[1], head) for t in techs]]
    for dev in devs:
        row = [(dev[1], {"fill": NAVY, "fg": WHITE, "bold": True, "size": 14})]
        for tc, _ in techs:
            x = fm.loc[(dev[0], tc)]
            meet = x.ul_empirical == "PASS" and x.rtt_empirical == "PASS"
            if dev[0] == "yard_crane":
                fill, fg, v = (GREEN, GREEN_D, "Meets*") if meet else (AMBER, AMBER_D, "Fails*")
            else:
                fill, fg, v = (GREEN, GREEN_D, "Meets") if meet else (RED, RED_D, "Fails")
            row.append((f"{x.ul_observed_pct:.2f}% UL\n{x.rtt_observed_ms:.1f} ms P{x.rtt_percentile:g}\n{v}",
                        {"fill": fill, "fg": fg, "bold": False, "size": 14, "align": PP_ALIGN.CENTER}))
        rows.append(row)
    native_table(s, Inches(0.55), Inches(1.48), Inches(8.15), Inches(4.0), rows, [1.55, 1.65, 1.65, 1.65, 1.65],
                 font_size=14, header_size=14, row_height=[Inches(0.46)] + [Inches(1.18)] * 3)
    txt(s, Inches(0.55), Inches(5.7), Inches(8.15), Inches(0.7),
        [("Each cell: share of time the uplink floor was met · RTT at the required percentile.  * Yard-crane uplink units unresolved on R03: strict values shown; scheduled-time bounds 78.4–99.98% for 5G SA.",
          {"size": 11, "color": MUTED})], space_after=0)

    bullets(s, Inches(9.05), Inches(1.5), Inches(3.75), Inches(5.3), [
        ("Passes: ", "quay Wi-Fi 6 and yard 5G SA."),
        ("AGVs: ", "best RTT is 182.3 ms against a 30 ms bound."),
        ("Where quay 5G SA fails: ", "uplink misses 35.7% inside berth windows vs 2.8% outside; 24.4% at 06–12 h vs 2.1% at night."),
        ("Aborts counted as failures: ", "quay 5G SA uplink falls to 73.6%; Wi-Fi 6 is unchanged."),
        ("Confidence: ", "too few tail samples to verify 99.9% or 99.99% in any cell."),
    ], size=14, gap=10)
    footer(s, 3)


def slide4(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 2 · RECOMMENDATIONS", "Recommendation: a different link for each machine")
    dev = {"bold": True, "fill": NAVY, "fg": WHITE}
    rows = [
        [("Device", {}), ("Recommendation", {}), ("Evidence", {}), ("Before any rollout", {})],
        [("Quay cranes", dev),
         ("Private Wi-Fi 6 on the crane corridor, with a local safe pause.", {}),
         ("Wi-Fi 6: 99.864% uplink, 40.0 ms, 0/27 aborts. 5G SA: 83.439%, 60.4 ms, 26/158 aborts.", {}),
         ("Identify access points; test interference, full camera load, roaming and redundant coverage; add 5G SA as backup only after failover tests.", {})],
        [("Yard cranes", dev),
         ("5G SA pilot, after re-measuring the disputed uplink values.", {}),
         ("5G SA: 99.979% uplink, 45.0 ms. Wi-Fi 6 missed RTT (239.6 ms).", {}),
         ("Calibrate probes; confirm operator coverage; test handovers and cell edges between stack rows.", {})],
        [("AGVs", dev),
         ("Control stays onboard; wireless for supervision and telemetry.", {}),
         ("All four miss 30 ms: 182.3 (5G SA), 263.1 (NSA), 273.0 (LTE), 619.3 (Wi-Fi 6) ms.", {}),
         ("Route trials with more cells, private 5G and on-site edge; measure switchover and verify P99.99.", {})],
    ]
    native_table(s, Inches(0.55), Inches(1.45), Inches(12.23), Inches(4.3), rows, [1.6, 3.0, 3.5, 4.1],
                 font_size=14, header_size=13, row_height=[Inches(0.45)] + [Inches(1.28)] * 3)
    rect(s, Inches(0.55), Inches(6.05), Inches(12.23), Inches(0.82), PALE)
    txt(s, Inches(0.75), Inches(6.15), Inches(11.85), Inches(0.65),
        [("Assumptions: ", {"size": 13, "bold": True, "color": NAVY}),
         ("no network slicing, QoS guarantee or operator SLA; LTE and 5G NSA fail both crane requirements; every fallback is local. These are pilot candidates, not deployment approvals.",
          {"size": 13, "color": INK})], space_after=0)
    footer(s, 4)


def slide5(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 3 · METHOD", "Predictive QoS: warn of an uplink drop 10 seconds ahead")
    txt(s, Inches(0.55), Inches(1.45), Inches(5.6), Inches(0.3),
        [("TARGET", {"size": 12, "bold": True, "color": TEAL})], space_after=3)
    bullets(s, Inches(0.55), Inches(1.8), Inches(5.6), Inches(2.0), [
        "Quay crane on 5G SA, healthy link (≥40 Mbps for 10 s), 60 s of 1 Hz history.",
        "Will uplink fall below 30 Mbps, or the link be lost, within 10 s?",
        "Link loss has no timestamp, so only the uplink drop can be learned.",
    ], size=14, gap=6)
    txt(s, Inches(0.55), Inches(4.0), Inches(5.6), Inches(0.3),
        [("FEATURES (278)", {"size": 12, "bold": True, "color": TEAL})], space_after=3)
    bullets(s, Inches(0.55), Inches(4.35), Inches(5.6), Inches(1.9), [
        "Uplink/downlink level and change (125)",
        "Radio SINR/RSRP (72); latency and loss (72)",
        "Location and serving context (9)",
        "Only past data; a future-perturbation test left features unchanged.",
    ], size=14, gap=5)

    # right: one training example, drawn to fit inside its panel
    x0, y0, pw = 6.55, 1.45, 6.23
    rect(s, Inches(x0), Inches(y0), Inches(pw), Inches(2.45), PALE2, line=RULE)
    txt(s, Inches(x0 + 0.18), Inches(y0 + 0.1), Inches(4.5), Inches(0.28),
        [("ONE TRAINING EXAMPLE (1 Hz)", {"size": 11, "bold": True, "color": TEAL})], space_after=0)
    bx, by, bw, bh = x0 + 0.2, y0 + 0.75, pw - 0.4, 0.72
    split = 0.70
    for left, width, label, fill in [(0.0, split, "60 s history\nfeatures", NAVY),
                                     (split, 1 - split, "next 10 s\nlabel", RGBColor(0x8B, 0x5A, 0x2B))]:
        shp = rect(s, Inches(bx + left * bw), Inches(by), Inches(width * bw), Inches(bh), fill)
        tf = shp.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Emu(0)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.size, r.font.bold, r.font.name = Pt(13), True, "Segoe UI"
        r.font.color.rgb = WHITE
    ax = bx + split * bw
    rect(s, Inches(ax), Inches(by - 0.14), Emu(25400), Inches(bh + 0.28), NAVY)
    txt(s, Inches(ax - 0.5), Inches(by - 0.42), Inches(1.0), Inches(0.24),
        [("now", {"size": 11, "bold": True, "color": NAVY})], space_after=0, align=PP_ALIGN.CENTER)
    rect(s, Inches(ax - 0.17 * bw), Inches(by + bh + 0.06), Inches(0.17 * bw), Inches(0.08), TEAL)
    txt(s, Inches(bx), Inches(by + bh + 0.18), Inches(split * bw), Inches(0.24),
        [("last 10 s healthy (≥40 Mbps)", {"size": 11, "bold": True, "color": TEAL})],
        space_after=0, align=PP_ALIGN.RIGHT)
    txt(s, Inches(bx), Inches(by + bh + 0.55), Inches(bw), Inches(0.24),
        [("label = 1 if uplink < 30 Mbps in any of the next 10 s (not to scale)", {"size": 11, "color": MUTED})],
        space_after=0)

    txt(s, Inches(x0), Inches(4.1), Inches(pw), Inches(0.3),
        [("CHRONOLOGICAL SPLIT, WHOLE SESSIONS", {"size": 12, "bold": True, "color": TEAL})], space_after=0)
    blocks = [("Fit 5–9 Oct\n20,390 labels", NAVY), ("Calibrate\n10 Oct", RGBColor(0x36, 0x6F, 0xA5)),
              ("Threshold\n11 Oct", TEAL), ("Test 12–14 Oct\n14,407 labels", RGBColor(0x7C, 0x62, 0x2C))]
    step = pw / 4
    for i, (label, fill) in enumerate(blocks):
        shp = rect(s, Inches(x0 + i * step), Inches(4.48), Inches(step - 0.07), Inches(0.82), fill)
        tf = shp.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Emu(0)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.size, r.font.bold, r.font.name = Pt(12), True, "Segoe UI"
        r.font.color.rgb = WHITE
    txt(s, Inches(x0), Inches(5.42), Inches(pw), Inches(0.6),
        [("2,314 positive and 39,945 negative healthy seconds. The 267 held-out sessions (3,455 queries) were opened only after model and threshold were locked.",
          {"size": 11, "color": MUTED})], space_after=0)

    rect(s, Inches(0.55), Inches(6.35), Inches(12.23), Inches(0.58), PALE)
    txt(s, Inches(0.75), Inches(6.47), Inches(11.9), Inches(0.4),
        [("Compared: ", {"size": 13, "bold": True, "color": NAVY}),
         ("constant baseline · 3-feature rules · L2 logistic regression (chosen) · balanced logistic · LightGBM · XGBoost.",
          {"size": 13, "color": INK})], space_after=0)
    footer(s, 5)


def slide6(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 3 · RESULTS", "Results: far better than rules, still too noisy to automate")
    s.shapes.add_picture(str(OUT / "slide6_models.png"), Inches(0.55), Inches(1.42), width=Inches(7.2))
    bullets(s, Inches(0.55), Inches(4.5), Inches(7.2), Inches(2.4), [
        ("AP 0.300 vs 0.072 ", "for rules; recall 35.19% vs 8.10% at a 4.99% false-positive rate."),
        ("Events: ", "50 of 477 drops warned, 29 a full 10 s ahead (103 had a usable warning opportunity)."),
        ("Cost: ", "at the operating threshold, 37.72% recall at 6.10% FPR and 63.2 false-alarm clusters per session-hour."),
    ], size=14, gap=8)

    rect(s, Inches(8.05), Inches(1.42), Inches(4.73), Inches(5.4), PALE2, line=RULE)
    txt(s, Inches(8.25), Inches(1.57), Inches(4.35), Inches(0.3),
        [("DRIVERS, CHOICE AND LIMITS", {"size": 12, "bold": True, "color": TEAL})], space_after=4)
    bullets(s, Inches(8.25), Inches(2.0), Inches(4.35), Inches(4.7), [
        ("Drivers: ", "radio quality and uplink level; packet loss and RTT over 30–60 s."),
        ("Why logistic: ", "best on the selection folds (AP 0.529 vs 0.398 XGBoost). Trees did better on the later test days (0.352); the lock was kept."),
        ("Not calibrated: ", "top bin predicts 0.86, observed 0.74."),
        ("Uplink only: ", "link loss is not predicted."),
        ("Small test: ", "3 days; 10 s leaves no margin to act."),
    ], size=16, gap=12)
    footer(s, 6)


def slide7(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 4 · ARCHITECTURE", "Proposed architecture: a separate path for each machine")
    s.shapes.add_picture(str(ROOT / "docs/assets/proposal_architecture.png"), Inches(0.55), Inches(1.42), width=Inches(12.23))
    bullets(s, Inches(0.55), Inches(5.0), Inches(5.95), Inches(1.95), [
        "Camera uplink and control traffic are tested separately.",
        "LTE and 5G NSA: noncritical messaging only.",
        "Safety is local and works without the network.",
    ], size=14, gap=7)
    bullets(s, Inches(6.85), Inches(5.0), Inches(5.93), Inches(1.95), [
        "One on-site gateway and edge node for video, telemetry and fleet coordination.",
        "The model sees quay 5G SA telemetry only, in shadow mode.",
        ("Proposed, not measured: ", "private 5G, edge breakout, extra cells, operator QoS."),
    ], size=14, gap=7)
    footer(s, 7)


def slide8(prs, d):
    s = add_slide(prs)
    title_bar(s, "TASK 4 · PILOT PLAN", "Pilot plan, fallback and conclusions")
    rows = [
        [("Pilot measure", {}), ("Acceptance or reporting rule", {})],
        [("Uplink floor", {"bold": True}),
         ("Quay ≥30 Mbps for 99% · Yard ≥20 Mbps for 99% · AGV ≥2 Mbps for 99.9%", {})],
        [("RTT bound", {"bold": True}),
         ("Quay ≤50 ms at P99.9 · Yard ≤50 ms at P99.9 · AGV ≤30 ms at P99.99", {})],
        [("Loss and failover", {"bold": True}),
         ("Losses per equipment-hour, outage duration, switchover time, command and video gaps", {})],
        [("Operations", {"bold": True}),
         ("Interruptions, halted minutes and manual handbacks, against today's workflow", {})],
        [("Prediction, safety", {"bold": True}),
         ("Recall at fixed FPR, false alarms per hour, ≥10 s usable lead; zero unsafe motion in drills", {})],
    ]
    native_table(s, Inches(0.55), Inches(1.42), Inches(12.23), Inches(2.4), rows, [2.4, 9.8],
                 font_size=13, header_size=13, row_height=[Inches(0.4)] + [Inches(0.42)] * 5)

    txt(s, Inches(0.55), Inches(4.1), Inches(5.95), Inches(0.3),
        [("FALLBACK AND ACCOUNTABILITY", {"size": 12, "bold": True, "color": TEAL})], space_after=3)
    bullets(s, Inches(0.55), Inches(4.45), Inches(5.95), Inches(1.8), [
        "Safe pause, hold or stop on the machine; supervised handback.",
        "Missed alert: local fallback still acts. False alarm: logged only.",
        "Operators keep stop authority; the port safety lead signs off expansion.",
    ], size=14, gap=6)
    txt(s, Inches(6.85), Inches(4.1), Inches(5.93), Inches(0.3),
        [("CONCLUSIONS AND NEXT STEPS", {"size": 12, "bold": True, "color": TEAL})], space_after=3)
    bullets(s, Inches(6.85), Inches(4.45), Inches(5.93), Inches(1.8), [
        "Wi-Fi 6 for quay, 5G SA for yard, onboard control for AGVs.",
        "Next: calibrate probes, drill failures, trial one unit per type.",
        "One command rebuilds every result; 41 tests pass.",
    ], size=14, gap=6)

    rect(s, Inches(0.55), Inches(6.4), Inches(12.23), Inches(0.55), PALE)
    txt(s, Inches(0.7), Inches(6.47), Inches(11.95), Inches(0.42),
        [("AI use: ", {"size": 10, "bold": True, "color": NAVY}),
         ("OpenAI Codex and Hermes Agent (DeepSeek) assisted with code and documentation; Claude Code with the final audit, editing and layout. The author directed and checked the work and takes full responsibility.",
          {"size": 10, "color": INK})], space_after=0)
    footer(s, 8)


NOTES = [
    "(0:50) The port asks which link each machine needs. My answer up front: 5G is not needed everywhere. Quay cranes do best on private Wi-Fi 6, yard cranes on 5G SA, and no tested option is fast enough for AGV control. All data are synthetic.",
    "(1:10) Fourteen days, twelve probes, four technologies. The main problem is design: exposure is very uneven and technologies were not tested side by side. Only 5 of 18 matched contrasts are supported, so I describe performance and do not claim causes.",
    "(1:40) Each cell is judged on two tests: uplink available for the required share of time, and RTT at the required percentile. Only two cells pass. Quay 5G SA fails mostly inside berth windows and in the morning. No cell has enough tail samples to guarantee 99.9 or 99.99 percent.",
    "(1:15) The recommendation differs by machine. Each comes with the tests that must pass before rollout. None of these is a deployment approval.",
    "(1:10) The model looks at 60 seconds of history on a healthy link and asks whether uplink will drop in the next 10 seconds. Splits are by whole days and sessions, and the official queries stayed sealed until model and threshold were locked.",
    "(1:45) Average precision is 0.300 against 0.072 for rules. But it warns for 50 of 477 drops and raises about 63 false-alarm clusters an hour, so it stays in shadow mode. Logistic regression was locked on the selection folds; the tree models scored higher on the later days, and I did not switch after seeing that.",
    "(0:55) Each machine gets its own radio path to one on-site gateway. Safety controllers sit on the machine and work without the network. Private 5G, edge breakout and extra cells are proposals to test, not measured results.",
    "(1:15) The pilot has measurable acceptance rules. If the link or the model fails, the machine pauses, holds or stops locally. Operators keep stop authority and the port safety lead signs off any expansion.",
]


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
    for slide, note in zip(prs.slides, NOTES):
        slide.notes_slide.notes_text_frame.text = note
    prs.core_properties.author = "Luong Minh Quan"
    prs.core_properties.last_modified_by = "Luong Minh Quan"
    prs.core_properties.title = "TEMIX Part 1 - 5G Smart Port Feasibility and Predictive QoS"
    out = SUB / "TEMIX_Part1_Slides.pptx"
    prs.save(out)
    print("Saved", out, len(prs.slides.__iter__.__self__._sldIdLst), "slides")
    print("slides:", len(prs.slides))


if __name__ == "__main__":
    main()
