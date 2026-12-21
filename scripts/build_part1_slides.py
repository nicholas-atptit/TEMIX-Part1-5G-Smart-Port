"""Build the TEMIX Part 1 slide deck (8 slides, 16:9) from the audited outputs.

Outputs:
    submission/TEMIX_Part1_Slides.pptx  (8-slide editable deck)
    outputs/part1_slides/slide2_coverage.png
    outputs/part1_slides/slide6_models.png
    outputs/part1_slides/report_reliability.png  (used by the LaTeX report)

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
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

OUT = ROOT / "outputs" / "part1_slides"
SUB = ROOT / "submission"
OUT.mkdir(parents=True, exist_ok=True)
SUB.mkdir(parents=True, exist_ok=True)

NAVY = RGBColor(0x16, 0x32, 0x4A)
BLACK = RGBColor(0x00, 0x00, 0x00)
MUTED = RGBColor(0x55, 0x55, 0x55)

W = Inches(13.333)
H = Inches(7.5)


def load():
    t1 = ROOT / "outputs/task1"
    t2 = ROOT / "outputs/task2"
    t3 = ROOT / "outputs/task3"
    return dict(
        fm=pd.read_csv(t2 / "feasibility_matrix.csv"),
        cal=pd.read_csv(t3 / "calibration_metrics.csv"),
        imb=pd.read_csv(t1 / "campaign_imbalance.csv"),
        mc=pd.read_csv(t3 / "model_comparison.csv"),
        ff=pd.read_csv(t3 / "fixed_fpr_comparison.csv"),
        ev=pd.read_csv(t3 / "event_metric_reconciliation.csv").set_index("metric").value,
        lock=json.loads((t3 / "final_model_selection.json").read_text()),
        issues=pd.read_csv(t1 / "data_issue_register.csv").set_index("issue_id"),
    )


def make_figures(d):
    fm = d["fm"]
    plt.rcParams.update({"font.family": "sans-serif", "text.color": "black", "axes.edgecolor": "black",
                         "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black"})
    navy, grey = "#16324a", "#b4b4b4"

    # ---- exposure heatmap by device type x technology (data audit slide) ----
    order = [("quay_crane", "Quay crane"), ("yard_crane", "Yard crane"), ("agv", "AGV")]
    techs = [("LTE", "LTE"), ("NR_NSA", "5G NSA"), ("NR_SA", "5G SA"), ("WIFI6", "Wi-Fi 6")]
    mat = np.array([[fm[(fm.device_type == dv) & (fm.tech == tc)].observed_seconds.iloc[0] / 3600
                     for tc, _ in techs] for dv, _ in order])
    ramp = LinearSegmentedColormap.from_list("navy", ["#ffffff", navy])
    fig, ax = plt.subplots(figsize=(6.6, 2.6), dpi=200)
    ax.imshow(mat, cmap=ramp, aspect="auto", vmin=0, vmax=mat.max() * 1.05)
    ax.set_xticks(range(4), [t for _, t in techs], fontsize=11)
    ax.set_yticks(range(3), [t for _, t in order], fontsize=11)
    for i in range(3):
        for j in range(4):
            ax.text(j, i, f"{mat[i, j]:.1f} h", ha="center", va="center", fontsize=11,
                    color="white" if mat[i, j] > mat.max() * 0.55 else "black")
    ax.tick_params(length=0)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "slide2_coverage.png", facecolor="white")
    plt.close(fig)

    # ---- model comparison (results slide); the locked model is the dark bar ----
    mc = d["mc"].set_index("model")
    ff = d["ff"].set_index(["model", "target_fpr"])
    models = ["M0", "M1", "M2", "M2_WEIGHTED", "M3", "M4"]
    labels = ["M0", "M1", "M2", "M2w", "M3", "M4"]
    ap = [mc.loc[m, "average_precision"] for m in models]
    rec = [ff.loc[(m, 0.05), "recall"] * 100 for m in models]
    cols = [navy if m == "M2" else grey for m in models]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), dpi=200)
    x = np.arange(len(models))
    for axis, values, top, title, fmt, lift in (
            (axes[0], ap, 0.42, "Average precision, 12\u201314 Oct", "{:.3f}", 0.008),
            (axes[1], rec, 46, "Recall at ~5% false-positive rate (%)", "{:.1f}", 0.9)):
        axis.bar(x, values, color=cols, width=0.66)
        axis.set_xticks(x, labels, fontsize=10)
        axis.set_ylim(0, top)
        axis.set_title(title, fontsize=11)
        for xi, v in zip(x, values):
            axis.text(xi, v + lift, fmt.format(v), ha="center", fontsize=9)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.tick_params(axis="y", labelsize=9)
    axes[0].axhline(mc.loc["M2", "prevalence"], color="black", ls=":", lw=1.0)
    fig.text(0.5, 0.02,
             "M0 prevalence  \u00b7  M1 rules  \u00b7  M2 logistic (locked)  \u00b7  M2w balanced  \u00b7  "
             "M3 LightGBM  \u00b7  M4 XGBoost", ha="center", fontsize=8.5)
    fig.tight_layout(pad=0.6, rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "slide6_models.png", facecolor="white")
    plt.close(fig)

    # ---- reliability diagram of the locked model (report) ----
    cal = d["cal"]
    bins = cal[(cal.record_type == "RELIABILITY_BIN") & (cal.model == "M2") & (cal.calibration == "raw")
               & (cal.split == "temporal_evaluation")].sort_values("bin_low")
    fig, ax = plt.subplots(figsize=(3.4, 2.7), dpi=300)
    ax.plot([0, 1], [0, 1], color="black", ls="--", lw=0.8, label="Perfect calibration")
    ax.plot(bins.mean_probability, bins.observed_fraction, color=navy, marker="o", ms=4, lw=1.2,
            label="Logistic regression")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted score", fontsize=8.5)
    ax.set_ylabel("Observed fraction of drops", fontsize=8.5)
    ax.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "report_reliability.png", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- helpers
# The editable deck mirrors docs/latex/TEMIX_Part1_Slides.tex: white background,
# black text, navy titles, tables with horizontal rules only.

FONT = "Calibri"
NO_STYLE_TABLE = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"


def add_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def add_runs(paragraph, text, size, color, bold=False):
    """Text with **bold** spans."""
    for index, piece in enumerate(text.split("**")):
        if not piece:
            continue
        run = paragraph.add_run()
        run.text = piece
        font = run.font
        font.name, font.size, font.bold = FONT, Pt(size), bold or index % 2 == 1
        font.color.rgb = color


def hanging_bullet(paragraph, size):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.2)))
    pPr.set("indent", str(-Inches(0.2)))
    pPr.append(pPr.makeelement(qn("a:buSzPts"), {"val": str(size * 100)}))
    pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": FONT}))
    pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "\u2022"}))


def textbox(slide, x, y, w, h, paragraphs, size, color=BLACK, bold=False, after=0,
            align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, bullet=False):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = Emu(0)
    for i, text in enumerate(paragraphs):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment = align
        p.space_after = Pt(after)
        if bullet:
            hanging_bullet(p, size)
        add_runs(p, text, size, color, bold)
    return shape


def bullets(slide, x, y, w, h, rows, size=16, after=7):
    return textbox(slide, x, y, w, h, rows, size, after=after, bullet=True)


def subhead(slide, x, y, w, text):
    textbox(slide, x, y, w, 0.3, [text], 16, bold=True)


def rule(slide, x1, y1, x2, y2, color=BLACK, width=0.75):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color
    line.line.width = Pt(width)
    return line


def cell_borders(cell, top, bottom):
    """Horizontal rules only (booktabs). Widths in points; 0 means no line."""
    tcPr = cell._tc.get_or_add_tcPr()
    for index, (tag, width) in enumerate((("a:lnL", 0), ("a:lnR", 0), ("a:lnT", top), ("a:lnB", bottom))):
        line = tcPr.makeelement(qn(tag), {"w": str(Pt(width)), "cmpd": "sng"})
        if width:
            fill = line.makeelement(qn("a:solidFill"), {})
            fill.append(fill.makeelement(qn("a:srgbClr"), {"val": "000000"}))
            line.append(fill)
        else:
            line.append(line.makeelement(qn("a:noFill"), {}))
        tcPr.insert(index, line)


def booktabs(slide, x, y, w, rows, widths, heights, size=14, center_from=None, group_rule=()):
    """Native table: rows[0] is the header; cell text may hold newlines."""
    frame = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(sum(heights)))
    grid = frame.table
    grid.first_row = False
    grid.horz_banding = False
    grid._tbl.tblPr.find(qn("a:tableStyleId")).text = NO_STYLE_TABLE
    total = sum(widths)
    for c, share in enumerate(widths):
        grid.columns[c].width = Inches(w * share / total)
    last = len(rows) - 1
    for r, row in enumerate(rows):
        grid.rows[r].height = Inches(heights[r])
        for c, value in enumerate(row):
            cell = grid.cell(r, c)
            cell.fill.background()
            cell_borders(cell,
                         top=1.25 if r == 0 else (0.75 if r == 1 else (0.5 if r in group_rule else 0)),
                         bottom=0.75 if r == 0 else (1.25 if r == last else 0))
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            frame_ = cell.text_frame
            frame_.word_wrap = True
            for i, line in enumerate(value.split("\n")):
                p = frame_.paragraphs[0] if i == 0 else frame_.add_paragraph()
                if center_from is not None and c >= center_from:
                    p.alignment = PP_ALIGN.CENTER
                add_runs(p, line, size, BLACK, bold=r == 0)


def title(slide, text):
    textbox(slide, 0.6, 0.38, 12.13, 0.5, [text], 26, NAVY, bold=True)
    rule(slide, 0.6, 1.02, 12.73, 1.02, NAVY)


def message(slide, text):
    """The one message of the slide, stated at the foot."""
    rule(slide, 0.6, 6.5, 12.73, 6.5)
    textbox(slide, 0.6, 6.62, 12.13, 0.32, [text], 16, bold=True)


def footer(slide, n, total=8):
    textbox(slide, 0.6, 7.12, 8.0, 0.22, ["Lương Minh Quân \u00b7 TEMIX Part 1"], 9, MUTED)
    textbox(slide, 11.73, 7.12, 1.0, 0.22, [f"{n} / {total}"], 9, MUTED, align=PP_ALIGN.RIGHT)


# ---------------------------------------------------------------- slides

def slide1(prs, d):
    s = add_slide(prs)
    textbox(s, 0.6, 0.55, 12.1, 0.6, ["Is 5G needed?"], 34, NAVY, bold=True)
    textbox(s, 0.6, 1.3, 12.1, 0.35,
            ["5G smart port: connectivity and 10-second early warning for remote cranes and AGVs "
             "at a Vietnamese container terminal"], 17)
    textbox(s, 0.6, 1.75, 12.1, 0.3,
            ["Lương Minh Quân \u00b7 December 2026"], 14, MUTED)
    rule(s, 0.6, 2.2, 12.73, 2.2, NAVY)

    subhead(s, 0.6, 2.45, 5.6, "Question")
    bullets(s, 0.6, 2.85, 5.6, 1.8, [
        "Which radio link should each machine use, on what evidence, and what happens when it degrades?",
        "Options: LTE, 5G NSA, 5G SA, private Wi-Fi 6, or a mix.",
    ])
    subhead(s, 6.6, 2.45, 6.1, "Answer (pilot basis)")
    bullets(s, 6.6, 2.85, 6.1, 2.0, [
        "Not everywhere: only 2 of 12 device \u00d7 technology cells met both thresholds.",
        "Quay cranes: private Wi-Fi 6.",
        "Yard cranes: 5G SA, once uplink is re-measured.",
        "AGVs: no tested option meets 30 ms; keep control on board.",
    ])
    booktabs(s, 0.6, 5.15, 9.3, [
        ["Requirement", "Quay crane", "Yard crane", "AGV"],
        ["Uplink floor, share of time", "\u226530 Mbps, 99%", "\u226520 Mbps, 99%", "\u22652 Mbps, 99.9%"],
        ["Round-trip time bound", "\u226450 ms at P99.9", "\u226450 ms at P99.9", "\u226430 ms at P99.99"],
    ], [3.0, 2.1, 2.1, 2.1], [0.4, 0.34, 0.34], center_from=1)
    textbox(s, 10.2, 5.55, 2.53, 0.3, ["All campaign data are synthetic."], 12, MUTED, align=PP_ALIGN.RIGHT)
    footer(s, 1)


def slide2(prs, d):
    s = add_slide(prs)
    title(s, "Data audit: usable, but uneven and not designed for comparison")
    subhead(s, 0.6, 1.3, 5.4, "Observed probe-hours")
    s.shapes.add_picture(str(OUT / "slide2_coverage.png"), Inches(0.6), Inches(1.7), width=Inches(5.4))
    bullets(s, 0.6, 4.15, 5.4, 2.0, [
        "5\u201318 October 2026: 12 probes, 4 technologies, 1 Hz, 329,524 rows",
        "573 campaign sessions (35 aborted) and 267 held out for Task 3",
        "34 ship calls as a berth-occupancy proxy",
    ], size=15)
    subhead(s, 6.35, 1.3, 6.38, "Issues that change conclusions")
    booktabs(s, 6.35, 1.7, 6.38, [
        ["Issue", "Handling"],
        ["43 of 224 technology \u00d7 day \u00d7 shift cells empty", "compare on shared support only"],
        ["984 exact duplicate rows", "one row per session-second"],
        ["22,872 uplink values > 500 Mbps, all on crane R03", "unit suspect: excluded, bounds reported"],
        ["24,827 negative one-way delays", "not used; RTT kept"],
        ["35 aborted sessions, all quay cranes (26/158 on 5G SA)", "kept as failures; worst case tested"],
        ["1,325 rows at (0,0); Wi-Fi APs not identified", "no per-AP analysis"],
        ["7,538 overlapping device-seconds", "kept; block resampling"],
    ], [3.75, 2.63], [0.4] + [0.53] * 7, size=14)
    message(s, "Only 5 of 18 matched contrasts (same device, day and location) are supported: "
               "results are descriptive, not causal.")
    footer(s, 2)


def slide3(prs, d):
    s = add_slide(prs)
    title(s, "Feasibility: 2 of 12 cells meet both observed thresholds")
    fm = d["fm"].set_index(["device_type", "tech"])
    techs = [("LTE", "LTE"), ("NR_NSA", "5G NSA"), ("NR_SA", "5G SA"), ("WIFI6", "Wi-Fi 6")]
    devs = [("quay_crane", "Quay crane"), ("yard_crane", "Yard crane"), ("agv", "AGV")]
    rows = [["Device"] + [label for _, label in techs]]
    for device, label in devs:
        row = [f"{label}\n(P{fm.loc[(device, 'LTE')].rtt_percentile:g})"]
        for tech, _ in techs:
            x = fm.loc[(device, tech)]
            meets = x.ul_empirical == "PASS" and x.rtt_empirical == "PASS"
            verdict = "**Meets" if meets else "Fails"
            if device == "yard_crane":
                verdict += "*"
            if meets:
                verdict += "**"
            row.append(f"{x.ul_observed_pct:.2f}% UL\n{x.rtt_observed_ms:.1f} ms\n{verdict}")
        rows.append(row)
    booktabs(s, 0.6, 1.4, 7.7, rows, [1.7, 1.5, 1.5, 1.5, 1.5], [0.42] + [1.1] * 3, size=15,
             center_from=1, group_rule=(2, 3))
    textbox(s, 0.6, 5.35, 7.7, 0.7,
            ["Cell: share of time the uplink floor was met; RTT at the required percentile. *Yard-crane uplink "
             "units unresolved on R03: strict values shown; scheduled-time bounds 78.4\u201399.98% for 5G SA."],
            11, MUTED)
    bullets(s, 8.75, 1.45, 3.98, 4.9, [
        "AGVs: the best RTT is 182.3 ms against a 30 ms bound.",
        "Quay 5G SA uplink misses: 35.7% inside berth windows, 2.8% outside; 24.4% at 06\u201312 h, 2.1% at night.",
        "With aborts counted as failures, quay 5G SA uplink falls to 73.6%; Wi-Fi 6 is unchanged.",
        "Too few tail samples to verify 99.9% or 99.99% in any cell.",
    ], size=16, after=10)
    message(s, "Only quay Wi-Fi 6 and yard 5G SA pass, and both are pilot candidates rather than "
               "proven service levels.")
    footer(s, 3)


def slide4(prs, d):
    s = add_slide(prs)
    title(s, "Recommendations: a different link for each machine")
    booktabs(s, 0.6, 1.4, 12.13, [
        ["Device", "Recommendation", "Evidence", "Before any rollout"],
        ["Quay cranes",
         "Private Wi-Fi 6 on the crane corridor, with a local safe pause.",
         "Wi-Fi 6: 99.864% uplink, 40.0 ms, 0/27 aborts. 5G SA: 83.439%, 60.4 ms, 26/158 aborts.",
         "Identify access points; test interference, full camera load, roaming and redundant coverage; "
         "add 5G SA as backup only after failover tests."],
        ["Yard cranes",
         "5G SA pilot, after re-measuring the disputed uplink values.",
         "5G SA: 99.979% uplink, 45.0 ms. Wi-Fi 6 missed RTT (239.6 ms).",
         "Calibrate probes; confirm operator coverage; test handover and cell edges between stack rows."],
        ["AGVs",
         "Control stays on board; wireless for supervision and telemetry.",
         "All four miss 30 ms: 182.3 (5G SA), 263.1 (NSA), 273.0 (LTE), 619.3 (Wi-Fi 6) ms.",
         "Route trials with more cells, private 5G and on-site edge; measure switchover and verify P99.99."],
    ], [1.6, 2.9, 3.5, 4.13], [0.42, 1.15, 1.0, 1.0], size=15, group_rule=(2, 3))
    textbox(s, 0.6, 5.3, 12.13, 0.6,
            ["**Assumptions:** no network slicing, QoS guarantee or operator SLA; LTE and 5G NSA fail both "
             "crane requirements; every fallback is local."], 15)
    message(s, "These are candidates for a field pilot, not deployment approvals.")
    footer(s, 4)


def slide5(prs, d):
    s = add_slide(prs)
    title(s, "Method: predicting an uplink drop 10 seconds ahead")
    subhead(s, 0.6, 1.3, 5.7, "Target (quay crane on 5G SA, uplink u(t))")
    textbox(s, 0.6, 1.75, 5.7, 0.8,
            ["y(t) = 1 if min u(t+k) < 30 Mbps for k = 1\u202610,",
             "given min u(t\u2212k) \u2265 40 Mbps for k = 0\u20269"], 16, align=PP_ALIGN.CENTER)
    # one training example on a time axis
    x0, split, x1, top, height = 0.8, 4.5, 6.1, 2.95, 0.5
    for left, right, label in ((x0, split, "60 s history: 278 features"), (split, x1, "next 10 s: label")):
        box = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(right - left), Inches(height))
        box.fill.background()
        box.line.color.rgb = BLACK
        box.line.width = Pt(0.75)
        box.shadow.inherit = False
        textbox(s, left, top, right - left, height, [label], 13, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    rule(s, split, top - 0.1, split, top + height + 0.1, NAVY, 2.0)
    textbox(s, split - 0.5, top - 0.36, 1.0, 0.24, ["now"], 12, align=PP_ALIGN.CENTER)
    bullets(s, 0.6, 3.85, 5.7, 2.2, [
        "Link loss has no timestamp, so only the uplink drop can be learned.",
        "Features: uplink/downlink level and change (125), SINR/RSRP (72), latency and loss (72), "
        "location and serving context (9).",
    ], size=15)

    subhead(s, 6.75, 1.3, 5.98, "Chronological split, whole sessions")
    booktabs(s, 6.75, 1.7, 5.98, [
        ["Role", "Days (October)", "Labelled seconds"],
        ["Fit", "5\u20139", "20,390"],
        ["Calibration", "10", ""],
        ["Threshold selection", "11", ""],
        ["Temporal evaluation", "12\u201314", "14,407"],
    ], [2.4, 1.7, 1.88], [0.4] + [0.34] * 4, size=14)
    bullets(s, 6.75, 3.75, 5.98, 2.6, [
        "2,314 positive and 39,945 negative healthy seconds.",
        "Only past data: perturbing all future rows left the features unchanged.",
        "The 267 held-out sessions (3,455 queries) were opened only after model and threshold were locked.",
        "Compared: constant baseline, 3-feature rules, L2 logistic regression (chosen), weighted logistic, "
        "LightGBM, XGBoost.",
    ], size=15)
    message(s, "The evaluation is chronological and the official queries stayed sealed until the model was locked.")
    footer(s, 5)


def slide6(prs, d):
    s = add_slide(prs)
    title(s, "Results: much better than rules, too noisy to automate")
    s.shapes.add_picture(str(OUT / "slide6_models.png"), Inches(0.6), Inches(1.3), width=Inches(7.0))
    bullets(s, 0.6, 4.3, 7.0, 2.1, [
        "AP 0.300 against 0.072 for rules; recall 35.19% against 8.10% at a 4.99% false-positive rate.",
        "50 of 477 drops warned, 29 a full 10 s ahead (103 had a usable warning opportunity).",
        "At the operating threshold: 37.72% recall at 6.10% FPR and 63.2 false-alarm clusters per session-hour.",
    ], size=15)
    subhead(s, 8.0, 1.3, 4.73, "Drivers, choice and limits")
    bullets(s, 8.0, 1.75, 4.73, 4.6, [
        "Drivers: radio quality and uplink level; packet loss and RTT over 30\u201360 s.",
        "Logistic regression was best on the selection folds (AP 0.529 against 0.398 for XGBoost). Trees did "
        "better on the later test days (0.352); the lock was kept.",
        "Scores are not calibrated: top bin predicts 0.86, observed 0.74.",
        "Uplink only: link loss is not predicted.",
        "Three test days; 10 s leaves no margin to act.",
    ], size=16, after=9)
    message(s, "Keep the model in shadow mode: it ranks risk, but its alarm burden rules out automatic action.")
    footer(s, 6)


def slide7(prs, d):
    s = add_slide(prs)
    title(s, "Architecture: a separate radio path for each machine")
    s.shapes.add_picture(str(ROOT / "docs/assets/proposal_architecture.png"), Inches(1.17), Inches(1.3),
                         width=Inches(11.0))
    bullets(s, 0.6, 5.3, 5.9, 1.1, [
        "Camera uplink and control traffic are tested separately.",
        "LTE and 5G NSA: noncritical messaging only.",
        "One on-site gateway and edge node for video, telemetry and fleet coordination.",
    ], size=14, after=4)
    bullets(s, 6.83, 5.3, 5.9, 1.1, [
        "The model reads quay 5G SA telemetry only, in shadow mode.",
        "Proposed, not measured: private 5G, edge breakout, extra cells, operator QoS.",
    ], size=14, after=4)
    message(s, "Safety is local to each machine and works without the network.")
    footer(s, 7)


def slide8(prs, d):
    s = add_slide(prs)
    title(s, "Pilot plan, fallback and conclusions")
    booktabs(s, 0.6, 1.3, 12.13, [
        ["Pilot measure", "Acceptance or reporting rule"],
        ["Uplink floor", "Quay \u226530 Mbps for 99%; yard \u226520 Mbps for 99%; AGV \u22652 Mbps for 99.9%"],
        ["RTT bound", "Quay \u226450 ms at P99.9; yard \u226450 ms at P99.9; AGV \u226430 ms at P99.99"],
        ["Loss and failover", "Losses per equipment-hour, outage duration, switchover time, command and video gaps"],
        ["Operations", "Interruptions, halted minutes and manual handbacks, against the current workflow"],
        ["Prediction, safety", "Recall at fixed FPR, false alarms per hour, \u226510 s usable lead; "
                               "zero unsafe motion in drills"],
    ], [2.4, 9.73], [0.4] + [0.36] * 5, size=15)
    subhead(s, 0.6, 3.85, 5.9, "Fallback and accountability")
    bullets(s, 0.6, 4.25, 5.9, 1.6, [
        "Safe pause, hold or stop on the machine; supervised handback.",
        "Missed alert: local fallback still acts. False alarm: logged only.",
        "Operators keep stop authority; the port safety lead approves expansion.",
    ], size=15, after=5)
    subhead(s, 6.83, 3.85, 5.9, "Next steps")
    bullets(s, 6.83, 4.25, 5.9, 1.6, [
        "Calibrate probes and drill failures.",
        "Trial one unit per machine type.",
        "One command rebuilds every result; 41 tests pass.",
    ], size=15, after=5)
    textbox(s, 0.6, 5.9, 12.13, 0.5,
            ["**AI use:** OpenAI Codex and Hermes Agent (DeepSeek) assisted with code and documentation; "
             "Anthropic Claude Code with consistency checks, rewriting, translation, figures and layout; ChatGPT assisted with the final language revision. The author "
             "directed and checked the work and takes full responsibility."], 11, MUTED)
    message(s, "Wi-Fi 6 for quay cranes, 5G SA for yard cranes, on-board control for AGVs.")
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
    prs.core_properties.author = "Lương Minh Quân"
    prs.core_properties.last_modified_by = "Lương Minh Quân"
    prs.core_properties.title = "TEMIX Part 1 - 5G Smart Port Feasibility and Predictive QoS"
    out = SUB / "TEMIX_Part1_Slides.pptx"
    prs.save(out)
    print("Saved", out, len(prs.slides), "slides")


if __name__ == "__main__":
    main()
