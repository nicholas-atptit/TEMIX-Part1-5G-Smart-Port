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
    order = [("quay_crane", "Cẩu bờ"), ("yard_crane", "Cẩu bãi"), ("agv", "AGV")]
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
            (axes[0], ap, 0.42, "Average precision, 12\u201314/10", "{:.3f}", 0.008),
            (axes[1], rec, 46, "Recall tại false-positive rate ~5% (%)", "{:.1f}", 0.9)):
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
             "M0 prevalence  \u00b7  M1 luật  \u00b7  M2 logistic (đã khoá)  \u00b7  M2w có trọng số  \u00b7  "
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
    textbox(s, 0.6, 0.55, 12.1, 0.6, ["Có cần 5G không?"], 34, NAVY, bold=True)
    textbox(s, 0.6, 1.3, 12.1, 0.35,
            ["5G smart port: kết nối và cảnh báo sớm 10 giây cho cẩu điều khiển từ xa và AGV "
             "tại một cảng container Việt Nam"], 17)
    textbox(s, 0.6, 1.75, 12.1, 0.3,
            ["Lương Minh Quân \u00b7 Tháng 12/2026"], 14, MUTED)
    rule(s, 0.6, 2.2, 12.73, 2.2, NAVY)

    subhead(s, 0.6, 2.45, 5.6, "Câu hỏi")
    bullets(s, 0.6, 2.85, 5.6, 1.8, [
        "Mỗi loại máy nên dùng đường vô tuyến nào, dựa trên bằng chứng gì, và xử lý ra sao khi chất lượng suy giảm?",
        "Phương án: LTE, 5G NSA, 5G SA, private Wi-Fi 6, hoặc kết hợp.",
    ])
    subhead(s, 6.6, 2.45, 6.1, "Trả lời (cho giai đoạn pilot)")
    bullets(s, 6.6, 2.85, 6.1, 2.0, [
        "Không phải ở đâu cũng cần: chỉ 2/12 tổ hợp thiết bị \u00d7 công nghệ đạt cả hai ngưỡng.",
        "Cẩu bờ: private Wi-Fi 6.",
        "Cẩu bãi: 5G SA, sau khi đo lại uplink.",
        "AGV: không phương án nào đạt 30 ms; giữ điều khiển trên xe.",
    ])
    booktabs(s, 0.6, 5.15, 9.3, [
        ["Yêu cầu", "Cẩu bờ", "Cẩu bãi", "AGV"],
        ["Ngưỡng uplink, tỷ lệ thời gian", "\u226530 Mbps, 99%", "\u226520 Mbps, 99%", "\u22652 Mbps, 99.9%"],
        ["Giới hạn RTT", "\u226450 ms tại P99.9", "\u226450 ms tại P99.9", "\u226430 ms tại P99.99"],
    ], [3.0, 2.1, 2.1, 2.1], [0.4, 0.34, 0.34], center_from=1)
    textbox(s, 10.2, 5.55, 2.53, 0.3, ["Dữ liệu chiến dịch là tổng hợp."], 12, MUTED, align=PP_ALIGN.RIGHT)
    footer(s, 1)


def slide2(prs, d):
    s = add_slide(prs)
    title(s, "Kiểm tra dữ liệu: dùng được, nhưng lệch và không thiết kế để so sánh")
    subhead(s, 0.6, 1.3, 5.4, "Số giờ đo của probe")
    s.shapes.add_picture(str(OUT / "slide2_coverage.png"), Inches(0.6), Inches(1.7), width=Inches(5.4))
    bullets(s, 0.6, 4.15, 5.4, 2.0, [
        "5\u201318/10/2026: 12 probe, 4 công nghệ, 1 Hz, 329,524 dòng",
        "573 phiên đo (35 bị ngắt) và 267 phiên giữ lại cho Task 3",
        "34 lượt tàu làm proxy cho việc chiếm bến",
    ], size=15)
    subhead(s, 6.35, 1.3, 6.38, "Vấn đề làm thay đổi kết luận")
    booktabs(s, 6.35, 1.7, 6.38, [
        ["Vấn đề", "Xử lý"],
        ["43/224 ô công nghệ \u00d7 ngày \u00d7 ca bị trống", "chỉ so trên phần chung"],
        ["984 dòng trùng hoàn toàn", "một dòng mỗi session-second"],
        ["22,872 giá trị uplink > 500 Mbps, đều ở cẩu R03", "nghi sai đơn vị: loại ra, báo cáo khoảng cận"],
        ["24,827 one-way delay âm", "không dùng; giữ RTT"],
        ["35 phiên bị ngắt, đều là cẩu bờ (26/158 trên 5G SA)", "tính là lỗi; thử trường hợp xấu nhất"],
        ["1,325 dòng ở (0,0); không định danh được Wi-Fi AP", "không phân tích theo AP"],
        ["7,538 giây bị chồng lấn thiết bị", "giữ lại; block resampling"],
    ], [3.75, 2.63], [0.4] + [0.53] * 7, size=14)
    message(s, "Chỉ 5/18 cặp so sánh (cùng thiết bị, ngày, vị trí) đủ dữ liệu: "
               "kết quả mang tính mô tả, không nhân quả.")
    footer(s, 2)


def slide3(prs, d):
    s = add_slide(prs)
    title(s, "Khả thi: 2/12 ô đạt cả hai ngưỡng quan sát")
    fm = d["fm"].set_index(["device_type", "tech"])
    techs = [("LTE", "LTE"), ("NR_NSA", "5G NSA"), ("NR_SA", "5G SA"), ("WIFI6", "Wi-Fi 6")]
    devs = [("quay_crane", "Cẩu bờ"), ("yard_crane", "Cẩu bãi"), ("agv", "AGV")]
    rows = [["Thiết bị"] + [label for _, label in techs]]
    for device, label in devs:
        row = [f"{label}\n(P{fm.loc[(device, 'LTE')].rtt_percentile:g})"]
        for tech, _ in techs:
            x = fm.loc[(device, tech)]
            meets = x.ul_empirical == "PASS" and x.rtt_empirical == "PASS"
            verdict = "**Đạt" if meets else "Không đạt"
            if device == "yard_crane":
                verdict += "*"
            if meets:
                verdict += "**"
            row.append(f"{x.ul_observed_pct:.2f}% UL\n{x.rtt_observed_ms:.1f} ms\n{verdict}")
        rows.append(row)
    booktabs(s, 0.6, 1.4, 7.7, rows, [1.7, 1.5, 1.5, 1.5, 1.5], [0.42] + [1.1] * 3, size=15,
             center_from=1, group_rule=(2, 3))
    textbox(s, 0.6, 5.35, 7.7, 0.7,
            ["Mỗi ô: tỷ lệ thời gian đạt ngưỡng uplink; RTT tại percentile yêu cầu. *Đơn vị uplink cẩu bãi trên R03 "
             "chưa xác định: hiển thị giá trị strict; khoảng cận theo thời gian lịch là 78.4\u201399.98% với 5G SA."],
            11, MUTED)
    bullets(s, 8.75, 1.45, 3.98, 4.9, [
        "AGV: RTT tốt nhất là 182.3 ms so với giới hạn 30 ms.",
        "Cẩu bờ 5G SA hụt uplink: 35.7% khi có tàu cập bến, 2.8% khi không; 24.4% lúc 06\u201312 h, 2.1% ban đêm.",
        "Tính phiên bị ngắt là lỗi, uplink 5G SA cẩu bờ còn 73.6%; Wi-Fi 6 không đổi.",
        "Quá ít mẫu ở đuôi để xác nhận 99.9% hay 99.99% ở bất kỳ ô nào.",
    ], size=16, after=10)
    message(s, "Chỉ Wi-Fi 6 cho cẩu bờ và 5G SA cho cẩu bãi đạt, đều là ứng viên pilot, "
               "chưa phải mức dịch vụ đã chứng minh.")
    footer(s, 3)


def slide4(prs, d):
    s = add_slide(prs)
    title(s, "Khuyến nghị: mỗi loại máy một đường kết nối")
    booktabs(s, 0.6, 1.4, 12.13, [
        ["Thiết bị", "Khuyến nghị", "Bằng chứng", "Cần làm trước khi triển khai"],
        ["Cẩu bờ",
         "Private Wi-Fi 6 dọc hành lang cẩu, kèm safe pause cục bộ.",
         "Wi-Fi 6: uplink 99.864%, 40.0 ms, 0/27 phiên ngắt. 5G SA: 83.439%, 60.4 ms, 26/158 phiên ngắt.",
         "Định danh access point; thử nhiễu, tải đủ camera, roaming, phủ sóng dự phòng; "
         "chỉ thêm 5G SA làm backup sau khi thử failover."],
        ["Cẩu bãi",
         "Pilot 5G SA, sau khi đo lại các giá trị uplink còn nghi vấn.",
         "5G SA: uplink 99.979%, 45.0 ms. Wi-Fi 6 trượt RTT (239.6 ms).",
         "Hiệu chuẩn probe; xác nhận vùng phủ của nhà mạng; thử handover và rìa cell giữa các dãy container."],
        ["AGV",
         "Điều khiển giữ trên xe; vô tuyến dùng để giám sát và telemetry.",
         "Cả bốn đều trượt 30 ms: 182.3 (5G SA), 263.1 (NSA), 273.0 (LTE), 619.3 (Wi-Fi 6) ms.",
         "Thử trên tuyến với thêm cell, private 5G và edge tại chỗ; đo switchover và xác minh P99.99."],
    ], [1.6, 2.9, 3.5, 4.13], [0.42, 1.15, 1.0, 1.0], size=15, group_rule=(2, 3))
    textbox(s, 0.6, 5.3, 12.13, 0.6,
            ["**Giả định:** không có network slicing, cam kết QoS hay SLA của nhà mạng; LTE và 5G NSA trượt cả hai "
             "yêu cầu của cẩu; mọi fallback đều cục bộ."], 15)
    message(s, "Đây là các ứng viên cho pilot thực địa, không phải phê duyệt triển khai.")
    footer(s, 4)


def slide5(prs, d):
    s = add_slide(prs)
    title(s, "Phương pháp: dự báo uplink sụt trước 10 giây")
    subhead(s, 0.6, 1.3, 5.7, "Mục tiêu (cẩu bờ dùng 5G SA, uplink u(t))")
    textbox(s, 0.6, 1.75, 5.7, 0.8,
            ["y(t) = 1 nếu min u(t+k) < 30 Mbps, k = 1\u202610,",
             "khi min u(t\u2212k) \u2265 40 Mbps, k = 0\u20269"], 16, align=PP_ALIGN.CENTER)
    # one training example on a time axis
    x0, split, x1, top, height = 0.8, 4.5, 6.1, 2.95, 0.5
    for left, right, label in ((x0, split, "60 s lịch sử: 278 feature"), (split, x1, "10 s tới: nhãn")):
        box = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(right - left), Inches(height))
        box.fill.background()
        box.line.color.rgb = BLACK
        box.line.width = Pt(0.75)
        box.shadow.inherit = False
        textbox(s, left, top, right - left, height, [label], 13, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    rule(s, split, top - 0.1, split, top + height + 0.1, NAVY, 2.0)
    textbox(s, split - 0.5, top - 0.36, 1.0, 0.24, ["hiện tại"], 12, align=PP_ALIGN.CENTER)
    bullets(s, 0.6, 3.85, 5.7, 2.2, [
        "Mất kết nối không có timestamp, nên chỉ học được việc uplink sụt.",
        "Feature: mức và biến thiên uplink/downlink (125), SINR/RSRP (72), latency và loss (72), "
        "vị trí và serving context (9).",
    ], size=15)

    subhead(s, 6.75, 1.3, 5.98, "Chia theo thời gian, giữ nguyên phiên")
    booktabs(s, 6.75, 1.7, 5.98, [
        ["Vai trò", "Ngày (tháng 10)", "Giây có nhãn"],
        ["Fit", "5\u20139", "20,390"],
        ["Calibration", "10", ""],
        ["Chọn threshold", "11", ""],
        ["Đánh giá theo thời gian", "12\u201314", "14,407"],
    ], [2.4, 1.7, 1.88], [0.4] + [0.34] * 4, size=14)
    bullets(s, 6.75, 3.75, 5.98, 2.6, [
        "2,314 giây positive và 39,945 giây negative khi link đang tốt.",
        "Chống data leakage: chỉ dùng quá khứ; làm nhiễu mọi dòng tương lai, feature không đổi.",
        "267 phiên giữ lại (3,455 query) chỉ mở sau khi khoá model và threshold.",
        "So sánh: baseline hằng số, luật 3 feature, L2 Logistic Regression (chọn), logistic có trọng số, "
        "LightGBM, XGBoost.",
    ], size=15)
    message(s, "Đánh giá theo đúng trình tự thời gian; query chính thức được niêm phong đến khi khoá model.")
    footer(s, 5)


def slide6(prs, d):
    s = add_slide(prs)
    title(s, "Kết quả: tốt hơn luật nhiều, nhưng còn quá nhiễu để tự động hoá")
    s.shapes.add_picture(str(OUT / "slide6_models.png"), Inches(0.6), Inches(1.3), width=Inches(7.0))
    bullets(s, 0.6, 4.3, 7.0, 2.1, [
        "AP 0.300 so với 0.072 của luật; recall 35.19% so với 8.10% ở false-positive rate 4.99%.",
        "Cảnh báo được 50/477 lần sụt, 29 lần sớm đủ 10 s (103 lần có cơ hội cảnh báo).",
        "Tại threshold vận hành: recall 37.72% ở FPR 6.10%, 63.2 cụm báo động giả mỗi session-hour.",
    ], size=15)
    subhead(s, 8.0, 1.3, 4.73, "Yếu tố chính, lựa chọn và giới hạn")
    bullets(s, 8.0, 1.75, 4.73, 4.6, [
        "Yếu tố chính: chất lượng vô tuyến và mức uplink; packet loss và RTT trong 30\u201360 s.",
        "Logistic Regression tốt nhất trên các fold chọn model (AP 0.529 so với 0.398 của XGBoost). Mô hình cây "
        "cao hơn trên các ngày test sau (0.352); vẫn giữ lựa chọn đã khoá.",
        "Điểm số chưa calibrate: bin cao nhất dự báo 0.86, thực tế 0.74.",
        "Chỉ dự báo uplink, không dự báo mất kết nối.",
        "Ba ngày test; 10 s không còn dư địa để hành động.",
    ], size=16, after=9)
    message(s, "Giữ model ở shadow mode: xếp hạng rủi ro được, nhưng báo động giả quá nhiều để tự động hoá.")
    footer(s, 6)


def slide7(prs, d):
    s = add_slide(prs)
    title(s, "Kiến trúc: mỗi loại máy một đường vô tuyến riêng")
    s.shapes.add_picture(str(ROOT / "docs/assets/architecture_vi.png"), Inches(1.17), Inches(1.3),
                         width=Inches(11.0))
    bullets(s, 0.6, 5.3, 5.9, 1.1, [
        "Uplink camera và luồng điều khiển được thử riêng.",
        "LTE và 5G NSA: chỉ cho tin nhắn không quan trọng.",
        "Một gateway và edge node tại chỗ cho video, telemetry và điều phối đội xe.",
    ], size=14, after=4)
    bullets(s, 6.83, 5.3, 5.9, 1.1, [
        "Model chỉ đọc telemetry 5G SA của cẩu bờ, ở shadow mode.",
        "Đề xuất, chưa đo: private 5G, edge breakout, thêm cell, QoS của nhà mạng.",
    ], size=14, after=4)
    message(s, "An toàn nằm ngay trên từng máy và vẫn hoạt động khi mất mạng.")
    footer(s, 7)


def slide8(prs, d):
    s = add_slide(prs)
    title(s, "Kế hoạch pilot, fallback và kết luận")
    booktabs(s, 0.6, 1.3, 12.13, [
        ["Chỉ số pilot", "Tiêu chí nghiệm thu hoặc báo cáo"],
        ["Ngưỡng uplink", "Cẩu bờ \u226530 Mbps trong 99%; cẩu bãi \u226520 Mbps trong 99%; AGV \u22652 Mbps trong 99.9%"],
        ["Giới hạn RTT", "Cẩu bờ \u226450 ms tại P99.9; cẩu bãi \u226450 ms tại P99.9; AGV \u226430 ms tại P99.99"],
        ["Mất kết nối, failover", "Số lần mất mỗi equipment-hour, thời lượng, thời gian switchover, gián đoạn lệnh và video"],
        ["Vận hành", "Số lần gián đoạn, số phút dừng, số lần bàn giao thủ công, so với quy trình hiện tại"],
        ["Dự báo, an toàn", "Recall tại FPR cố định, báo động giả mỗi giờ, lead time dùng được \u226510 s; "
                               "không chuyển động mất an toàn khi drill"],
    ], [2.4, 9.73], [0.4] + [0.36] * 5, size=15)
    subhead(s, 0.6, 3.85, 5.9, "Fallback và trách nhiệm")
    bullets(s, 0.6, 4.25, 5.9, 1.6, [
        "Safe pause, hold hoặc stop trên máy; bàn giao lại có giám sát.",
        "Bỏ sót: fallback cục bộ vẫn hoạt động. Báo giả: chỉ ghi log.",
        "Người vận hành giữ quyền dừng; trưởng an toàn cảng duyệt mở rộng.",
    ], size=15, after=5)
    subhead(s, 6.83, 3.85, 5.9, "Bước tiếp theo")
    bullets(s, 6.83, 4.25, 5.9, 1.6, [
        "Hiệu chuẩn probe và drill các tình huống lỗi.",
        "Thử một máy mỗi loại.",
        "Một lệnh dựng lại toàn bộ kết quả; 41 test đạt.",
    ], size=15, after=5)
    textbox(s, 0.6, 5.9, 12.13, 0.5,
            ["**Sử dụng AI:** OpenAI Codex và Hermes Agent (DeepSeek) hỗ trợ code và tài liệu; Anthropic Claude Code "
             "hỗ trợ rà soát nhất quán, viết lại và hiệu đính, dịch sang tiếng Việt, hình và dàn trang. Kết quả được "
             "đối chiếu bằng bộ kiểm tra tự động; tác giả chỉ đạo, kiểm tra và chịu hoàn toàn trách nhiệm."], 11, MUTED)
    message(s, "Wi-Fi 6 cho cẩu bờ, 5G SA cho cẩu bãi, điều khiển trên xe cho AGV.")
    footer(s, 8)


NOTES = [
    "(0:50) Cảng cần biết mỗi loại máy nên dùng đường kết nối nào. Em trả lời trước: không phải ở đâu cũng cần 5G. Cẩu bờ tốt nhất với private Wi-Fi 6, cẩu bãi với 5G SA, còn điều khiển AGV thì chưa phương án nào đủ nhanh. Toàn bộ dữ liệu là dữ liệu tổng hợp.",
    "(1:10) Mười bốn ngày, mười hai probe, bốn công nghệ. Vấn đề chính nằm ở thiết kế đo: mức phơi nhiễm rất lệch và các công nghệ không được thử song song. Chỉ 5 trong 18 cặp so sánh đủ dữ liệu, nên em chỉ mô tả hiệu năng, không khẳng định quan hệ nhân quả.",
    "(1:40) Mỗi ô được xét hai điều kiện: uplink đủ trong tỷ lệ thời gian yêu cầu, và RTT tại percentile yêu cầu. Chỉ hai ô đạt. Cẩu bờ dùng 5G SA hỏng chủ yếu khi có tàu cập bến và vào buổi sáng. Không ô nào đủ mẫu ở đuôi để cam kết 99.9 hay 99.99 phần trăm.",
    "(1:15) Khuyến nghị khác nhau theo loại máy. Mỗi khuyến nghị đi kèm các phép thử phải đạt trước khi triển khai. Không có cái nào là phê duyệt triển khai.",
    "(1:10) Model nhìn 60 giây lịch sử khi link đang tốt và hỏi: uplink có sụt trong 10 giây tới không. Dữ liệu chia theo trọn ngày và trọn phiên để tránh data leakage, và bộ query chính thức được niêm phong đến khi khoá model và threshold.",
    "(1:45) Average precision đạt 0.300 so với 0.072 của luật. Nhưng model chỉ cảnh báo được 50 trên 477 lần sụt và tạo khoảng 63 cụm báo động giả mỗi giờ, nên chỉ chạy shadow mode. Logistic Regression được khoá dựa trên các fold chọn model; mô hình cây cho điểm cao hơn ở các ngày sau, nhưng em không đổi lựa chọn sau khi đã thấy kết quả.",
    "(0:55) Mỗi loại máy có đường vô tuyến riêng về một gateway tại chỗ. Bộ điều khiển an toàn nằm trên máy và hoạt động khi mất mạng. Private 5G, edge breakout và thêm cell là đề xuất cần thử, chưa phải kết quả đo.",
    "(1:15) Pilot có tiêu chí nghiệm thu đo được. Nếu kết nối hoặc model hỏng, máy tự tạm dừng, giữ vị trí hoặc dừng tại chỗ. Người vận hành giữ quyền dừng, và trưởng an toàn cảng ký duyệt mọi bước mở rộng. Em xin cảm ơn.",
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
    prs.core_properties.title = "TEMIX Part 1 - Đánh giá 5G cho cảng thông minh"
    out = SUB / "TEMIX_Part1_Slides.pptx"
    prs.save(out)
    print("Saved", out, len(prs.slides), "slides")


if __name__ == "__main__":
    main()
