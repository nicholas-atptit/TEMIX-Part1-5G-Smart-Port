"""Render the offline Vietnamese report, PDFs and two owner-review workbooks."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
from html import escape
from io import BytesIO
import os
from pathlib import Path
import re
import textwrap
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

# Pin openpyxl's pure-Python XML writer so workbook bytes do not depend on
# whether the optional lxml package happens to be installed.
os.environ.setdefault("OPENPYXL_LXML", "False")

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.image import imread
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from pypdf import PdfReader

from src.eda_narrative import content, number


STAMP=datetime(2026,12,10,tzinfo=timezone.utc)
NAVY="#163656"
MUTED="#4B5968"


def asset(stage,root,name):
    pending=stage/name
    return pending if pending.is_file() else root/name


def offline_html(path,title,sections,stage,root):
    toc=[]
    body=[]
    for block in sections:
        kind,*content=block
        if kind=="chapter":
            slug=f"chuong-{len(toc)+1}"
            toc.append(f'<li><a href="#{slug}">{escape(content[0])}</a></li>')
            body.append(f'<h2 id="{slug}">{escape(content[0])}</h2>')
        elif kind=="section":
            body.append(f"<h3>{escape(content[0])}</h3>")
        elif kind=="paragraph":
            body.append(f"<p>{escape(content[0])}</p>")
        elif kind=="table":
            head,rows=content
            cells="".join(f"<th scope='col'>{escape(str(x))}</th>" for x in head)
            values="".join("<tr>"+"".join(f"<td>{escape(str(x))}</td>" for x in row)+"</tr>" for row in rows)
            body.append(f"<div class='table-scroll'><table><thead><tr>{cells}</tr></thead><tbody>{values}</tbody></table></div>")
        elif kind=="figure":
            name,caption=content
            payload=base64.b64encode(asset(stage,root,name).read_bytes()).decode("ascii")
            body.append(f'<figure><img alt="{escape(caption,quote=True)}" src="data:image/png;base64,{payload}">'
                        f'<figcaption>{escape(caption)}</figcaption></figure>')
    css="""html{color:#1c3449;background:#e9eff4;font:16px/1.62 system-ui,"Segoe UI",sans-serif}
    main{max-width:1000px;margin:2rem auto;background:#fff;padding:2.5rem 3rem}
    header{border-bottom:4px solid #15817b;margin-bottom:1.5rem}h1,h2,h3{line-height:1.23;color:#163656}
    h1{font-size:2.25rem;margin-top:.4rem}h2{font-size:1.55rem;border-bottom:1px solid #ccd9e4;padding-bottom:.3rem;margin-top:2.6rem}
    h3{font-size:1.15rem;margin-top:1.6rem}a{color:#12695f}.tag{font-size:.82rem;letter-spacing:.08em;font-weight:700}
    nav{background:#eef5f8;padding:1rem 1.4rem;margin-bottom:1.5rem}nav ul{margin-top:.4rem;columns:2}
    p{margin:.65rem 0 1rem}.table-scroll{overflow:auto;margin:1.1rem 0}table{width:100%;border-collapse:collapse}
    th,td{text-align:left;padding:.48rem .65rem;vertical-align:top;border-bottom:1px solid #d7e1e8}
    th{background:#163656;color:white}tbody tr:nth-child(even){background:#f1f6f9}
    figure{margin:1.35rem 0;padding:.65rem;border:1px solid #dae3e9}img{display:block;width:100%;height:auto}
    figcaption{font-size:.9rem;color:#3a4e60;padding:.5rem .2rem .15rem}footer{margin-top:2rem;color:#4b5968}
    @media(max-width:720px){main{padding:1rem;margin:0}nav ul{columns:1}h1{font-size:1.7rem}}
    @media print{main{padding:0;margin:0}html{background:white}figure,table{break-inside:avoid}h2,h3{break-after:avoid}}"""
    path.write_text("<!doctype html><html lang='vi'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{escape(title)}</title><style>{css}</style><main><header>"
        f"<div class='tag'>TEMIX | PHÂN TÍCH THĂM DÒ</div><h1>{escape(title)}</h1></header>"
        f"<nav aria-label='Mục lục'><b>Mục lục</b><ul>{''.join(toc)}</ul></nav>{''.join(body)}"
        "<footer>Phân tích thăm dò · 10/12/2026</footer></main></html>",
        encoding="utf-8",newline="\n")


def paginated_pdf(path,title,sections,stage,root):
    """A4 flow layout using embedded DejaVu Unicode and fixed PDF provenance."""
    mpl.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","pdf.compression":6})
    metadata={"Title":title,"Author":"TEMIX","Subject":"Phân tích thăm dò",
              "CreationDate":STAMP,"ModDate":STAMP,"Creator":"TEMIX local EDA"}
    with PdfPages(path,metadata=metadata) as pdf:
        n=0
        y=0
        fig=None
        def new_page():
            nonlocal fig,y,n
            if fig is not None:
                pdf.savefig(fig)
            n+=1
            fig=Figure(figsize=(8.27,11.69),facecolor="white")
            fig.text(.075,.961,"TEMIX  /  PHÂN TÍCH THĂM DÒ",color=NAVY,fontsize=8,fontweight="bold")
            fig.text(.075,.035,"Phân tích thăm dò  ·  10/12/2026",color=MUTED,fontsize=7.5)
            fig.text(.925,.035,str(n),ha="right",color=NAVY,fontsize=8)
            y=.925
        def reserve(height):
            if y-height<.065:
                new_page()
        def text(value,size=10.3,width=93,weight="normal",color="#20354B",after=.013):
            nonlocal y
            rows=textwrap.wrap(value,width=width,break_long_words=True,replace_whitespace=False) or [""]
            step=(size+3.0)/(72*11.69)
            reserve(step*len(rows)+after)
            for row in rows:
                fig.text(.075,y,row,va="top",fontsize=size,fontweight=weight,color=color)
                y-=step
            y-=after
        def grid(head,rows):
            nonlocal y
            weights=[min(42,max(10,len(head[i])+2,max(len(str(row[i])) for row in rows))) for i in range(len(head))]
            fractions=[.85*w/sum(weights) for w in weights]
            x=[.075]
            for w in fractions[:-1]:
                x.append(x[-1]+w)
            def draw(values,heading=False):
                nonlocal y
                wrapped=[textwrap.wrap(str(v),max(8,int(w*113)-2),break_long_words=True) or [""]
                         for v,w in zip(values,fractions)]
                h=.0125*max(map(len,wrapped))+.014
                for loc,w,parts in zip(x,fractions,wrapped):
                    fig.text(loc+.006,y-.007,"\n".join(parts),color="white" if heading else "#20354B",
                             fontsize=8.1,va="top",fontweight="bold" if heading else "normal",linespacing=1.22)
                from matplotlib.patches import Rectangle
                fig.add_artist(Rectangle((.075,y-h),.85,h,transform=fig.transFigure,
                    color=NAVY if heading else "#F0F5F8",linewidth=0,zorder=-1))
                y-=h+.002
            reserve(.070)
            draw(head,True)
            for row in rows:
                height=.0125*max(len(textwrap.wrap(str(v),max(8,int(w*113)-2))) for v,w in zip(row,fractions))+.018
                if y-height<.065:
                    new_page()
                    draw(head,True)
                draw(row)
            y-=.016
        new_page()
        text(title,24,40,"bold",NAVY,.024)
        for index,item in enumerate(sections):
            kind,*values=item
            if kind=="page":
                new_page()
            elif kind=="chapter":
                following=sections[index+1] if index+1<len(sections) else None
                if following and following[0]=="figure":
                    next_image=imread(asset(stage,root,following[1]))
                    next_height=min(.355,.85*8.27*next_image.shape[0]/next_image.shape[1]/11.69)
                    reserve(.076+next_height+.015*len(textwrap.wrap(following[2],108)))
                else:
                    reserve(.10)
                text(values[0],16,68,"bold",NAVY,.014)
            elif kind=="section":
                reserve(.072)
                text(values[0],12.2,86,"bold",NAVY,.009)
            elif kind=="paragraph":
                text(values[0])
            elif kind=="table":
                grid(*values)
            elif kind=="figure":
                name,caption=values
                image=imread(asset(stage,root,name))
                height=min(.355,.85*8.27*image.shape[0]/image.shape[1]/11.69)
                w=height*11.69*image.shape[1]/image.shape[0]/8.27
                steps=len(textwrap.wrap(caption,108))
                reserve(height+.023+steps*.015)
                box=fig.add_axes([(.5-w/2),y-height,w,height])
                box.imshow(image)
                box.axis("off")
                y-=height+.006
                text(caption,8.4,108,"normal",MUTED,.014)
        pdf.savefig(fig)


FIELD_INFO={
    "device_id":"Mã probe hoặc thiết bị. Dùng nối danh mục và kiểm tra chồng thời gian trên cùng thiết bị.",
    "device_type":"Nhóm thiết bị quay_crane, yard_crane hoặc agv. Khóa nối ngưỡng dịch vụ.",
    "use_case":"Mô tả vai trò vận hành trong danh mục thiết bị.",
    "tech":"Công nghệ đo. LTE, NR_NSA, NR_SA, WIFI6.",
    "ul_min_mbps":"Sàn uplink theo yêu cầu của loại thiết bị.",
    "ul_availability_pct":"Tỷ lệ thời gian tối thiểu đạt sàn uplink.",
    "rtt_max_ms":"Trần RTT cần đạt tại percentile quy định.",
    "rtt_percentile":"Percentile yêu cầu ở thang 0–100.",
    "site_id":"Mã macro hoặc AP trong danh mục site.",
    "kind":"Loại site. Hai macro công cộng hoặc AP riêng.",
    "session_id":"Mã phiên thử. Khóa nối roster, phép đo và query.",
    "start_local":"Bắt đầu phiên theo giờ địa phương UTC+7.",
    "end_local":"Biên cuối recorded, loại khỏi khoảng [start,end). Thiếu ở held-out.",
    "status":"completed, aborted do mất link, hoặc held_out dành cho Task 3.",
    "ts_local":"Thời điểm probe. UTC+7 được brief xác nhận cho measurements; history có giả định audit.",
    "serving":"Nhãn cell/AP phục vụ. AP chung của Wi-Fi không nhận diện từng AP.",
    "x_m":"Tọa độ x phẳng theo mét dọc bến; không phải tọa độ GPS.",
    "y_m":"Tọa độ y phẳng theo mét; mép cầu bến y=0. Cặp (0,0) là cờ kiểm tra.",
    "rsrp_dbm":"Công suất tín hiệu tham chiếu theo dBm. Encoding Wi-Fi chưa được xác minh.",
    "sinr_db":"Tỷ số tín hiệu trên nhiễu cộng giao thoa theo dB.",
    "ul_mbps":"Throughput uplink theo nhãn nguồn Mbps. Audit screen >500 chỉ đánh dấu nghi vấn.",
    "dl_mbps":"Throughput downlink theo Mbps.",
    "rtt_ms":"Thời gian khứ hồi theo ms. Giữ đuôi RTT dương nếu phép đo hợp lệ.",
    "owd_ul_ms":"One-way uplink delay theo ms. Giá trị âm vô hiệu; kiểm tra đồng hồ.",
    "pkt_loss_pct":"Tỷ lệ mất gói theo phần trăm, thang 0–100.",
    "call_id":"Mã lượt tàu cập bến.",
    "berth_start_utc":"Bắt đầu berth theo UTC có Z, inclusive trong phép nối.",
    "berth_end_utc":"Kết thúc berth theo UTC có Z, exclusive trong phép nối.",
    "quay_x_from_m":"Biên x đầu đoạn cầu bến ghi trong lịch tàu, mét.",
    "quay_x_to_m":"Biên x cuối đoạn cầu bến ghi trong lịch tàu, mét.",
    "loa_m":"Length overall, chiều dài toàn tàu theo mét.",
    "air_draft_m":"Chiều cao air draft của tàu theo mét, không phải che khuất đã quan sát.",
    "query_id":"Mã query held-out, dùng nối history và yêu cầu dự đoán.",
    "t_query_local":"Timestamp query, mốc cutoff lịch sử; UTC+7 suy ra từ cấu trúc và cần ghi rõ.",
    "rel_s":"Số giây tương đối so với query, từ -59 đến 0 trong cấu trúc đã audit.",
}


def write_sheet(wb,name,columns,rows):
    sheet=wb.create_sheet(name)
    sheet.append(columns)
    for row in rows:
        sheet.append([None if pd.isna(x) else x.item() if hasattr(x,"item") else x for x in row])
    sheet.freeze_panes="B2"
    sheet.auto_filter.ref=sheet.dimensions
    for c in sheet[1]:
        c.fill=PatternFill("solid",fgColor="163656")
        c.font=Font(color="FFFFFF",bold=True)
        c.alignment=Alignment(wrap_text=True,vertical="center")
    sheet.row_dimensions[1].height=30
    for col,cells in enumerate(sheet.columns,1):
        size=max(len(str(cell.value or "")) for cell in cells)
        sheet.column_dimensions[get_column_letter(col)].width=min(58,max(12,min(size+3,60)))
        for cell in cells[1:]:
            cell.alignment=Alignment(vertical="top",wrap_text=True)
            if cell.row%2==0:
                cell.fill=PatternFill("solid",fgColor="EEF4F8")
    for row in sheet.iter_rows(min_row=2):
        lines=max(len(textwrap.wrap(str(c.value or ""),max(8,int(sheet.column_dimensions[c.column_letter].width)-2)))
                  for c in row)
        sheet.row_dimensions[row[0].row].height=min(120,max(19,15*(lines+.5)))


def save_workbook(wb,path):
    wb.properties.created=wb.properties.modified=STAMP.replace(tzinfo=None)
    wb.properties.creator="TEMIX"
    content=BytesIO()
    wb.save(content)
    with ZipFile(content) as original,ZipFile(path,"w",compression=ZIP_DEFLATED) as final:
        for name in sorted(original.namelist()):
            payload=original.read(name)
            if name=="docProps/core.xml":
                payload=re.sub(rb"(<dcterms:modified[^>]*>)[^<]+",rb"\g<1>2026-12-10T00:00:00Z",payload)
            entry=ZipInfo(name,(2026,12,10,0,0,0))
            entry.compress_type=ZIP_DEFLATED
            final.writestr(entry,payload)


def workbooks(root,output,tables):
    inventory=pd.read_csv(root/"outputs/task1/data_inventory.csv")
    schema=pd.read_csv(root/"outputs/task1/schema_validation.csv")
    wb=Workbook()
    wb.remove(wb.active)
    write_sheet(wb,"Tệp dữ liệu",["Tệp","Mục đích nguồn","Dòng","Cột","Khóa","Quan hệ","Phạm vi","Khoảng UTC kiểm tra","Bytes","SHA-256"],
      [(r.filename,r.purpose,r.row_count,r.column_count,r.candidate_key,r.foreign_keys,r.downstream_usage,
        r.utc_timestamp_ranges,r.bytes,r.sha256) for r in inventory.itertuples()])
    write_sheet(wb,"Trường dữ liệu",["Tệp","Trường","Ý nghĩa","Kiểu quan sát","Đơn vị","Timezone","Khóa","Null","Không hợp lệ","Lưu ý"],
      [(r.dataset,r.column,FIELD_INFO[r.column],r.parsed_dtype,r.units,r.timestamp_timezone,r.key_component,
        r.raw_missing,r.invalid_values,r.source_discrepancy) for r in schema.itertuples()])
    write_sheet(wb,"Quan hệ và cờ",["Tên","Ý nghĩa và sử dụng"],[
      ("measurements → sessions","many-to-one session_id. Validated device_id và tech, kiểm tra [start,end)."),
      ("sessions → devices → requirements","Khóa device_id, sau đó device_type. Nối ngưỡng đến đúng loại thiết bị."),
      ("measurements → sites","Nối serving với macro site_id. AP chung của Wi-Fi bị giữ unresolved."),
      ("ship calls ↔ measurements","Đếm khớp UTC và x theo vùng quayside, không nhân bản dòng. Không khẳng định che khuất."),
      ("queries → sessions; history → queries","Khóa session_id và query_id. Nguồn held-out ở ngoài EDA."),
      ("source_row","Thứ tự bản ghi dữ liệu một-based từ CSV gốc. Định vị bằng tệp và chỉ số dòng."),
      ("descriptive_eligible","Giữ đo liên kết hợp lệ; một session-second, loại payload xung đột khỏi thống kê trị số."),
      ("throughput_eligible","UL hợp lệ cho strict. Cờ >500 loại khỏi mẫu số strict nhưng giữ giá trị."),
      ("latency_eligible","RTT dương hữu hạn. Đuôi cực trị hợp lệ được giữ."),
      ("pqos_development_sample_eligible","NR_SA quay crane, campaign, đủ cờ UL và không thuộc same-device embargo."),
      ("has label under EDA rule","Dương khi thấy UL <30 trong +1…+10; âm khi đủ tương lai và không thấp; còn lại chưa rõ."),
    ])
    save_workbook(wb,output/"TEMIX_DATA_DICTIONARY.xlsx")
    wb=Workbook()
    wb.remove(wb.active)
    t=tables["insight_register"]
    titles=["ID","Câu hỏi","Phát hiện","Số liệu","Quần thể / mẫu số","Bằng chứng","Hình",
            "Phương pháp","Giới hạn","Giải thích khác","Vận hành","Hàm ý Task 3","Mức chứng cứ","Loại bằng chứng"]
    write_sheet(wb,"Sổ insight",titles,t.itertuples(index=False,name=None))
    write_sheet(wb,"Cách đọc",["Mức chứng cứ","Nghĩa"],[
       ("VERIFIED_DESCRIPTIVE","Định lượng đã đối chiếu nguồn và có mẫu số."),
       ("SUPPORTED_ASSOCIATION","Liên hệ có hỗ trợ trong mẫu; không phải nhân quả."),
       ("EXPLORATORY_SIGNAL","Tín hiệu mô tả cần đánh giá vào thời điểm query."),
       ("ENGINEERING_HYPOTHESIS","Giả thuyết cần đo thêm để kiểm chứng."),
       ("INSUFFICIENT_EVIDENCE","Nguồn hiện có chưa chứng minh câu hỏi."),
    ])
    save_workbook(wb,output/"TEMIX_INSIGHT_REGISTER.xlsx")


def notes(stage,tables,verified,cuts):
    folder=stage/"docs"; folder.mkdir()
    ep=tables["failure_event_registry"]
    e=ep.loc[ep.record_type.eq("UL_DEGRADATION")]
    pair=tables["healthy_control_comparisons"].loc[lambda x:x.record_type.eq("PAIR_MEMBERSHIP")]
    s=tables["sample_sufficiency"].loc[lambda x:x.scope.eq("overall")].iloc[0]
    files={
       "DATA_AUDIT_AND_INSIGHT_REPORT.md":"""# Hồ sơ EDA cho chủ dự án TEMIX

Đọc [bản đầy đủ ngoại tuyến](../reports/TEMIX_EDA_FULL_REPORT.html) hoặc [PDF](../reports/TEMIX_EDA_FULL_REPORT.pdf). [Tóm tắt điều hành](../reports/TEMIX_EDA_EXECUTIVE_SUMMARY.pdf) là bản duyệt nhanh. Các workbook [từ điển dữ liệu](../reports/TEMIX_DATA_DICTIONARY.xlsx) và [sổ insight](../reports/TEMIX_INSIGHT_REGISTER.xlsx) cho phép tra cứu số liệu, đơn vị và giới hạn.

Nguồn Task 1 và Task 2 được kiểm tra bằng manifest và giữ nguyên. Phân tích sự kiện chỉ dùng campaign 5G SA cẩu bờ với cờ phát triển hợp lệ. Không dùng dữ liệu held-out để chọn biến hoặc phương pháp. Quyết định mô hình thuộc phạm vi Task 3.

[Lệnh tái tạo](../README.md) · [Evidence register](../outputs/eda/insight_register.csv) · [Manifest](../outputs/eda/artifact_manifest.csv)""",
       "FAILURE_EVENT_ANALYSIS.md":f"""# Phân tích đợt suy giảm

Cohort có {number(len(e))} đợt UL <30 Mbps, gồm {number(e.observed_low_seconds.sum())} giây thấp. Episode chính là một run liên tiếp trong trace cùng phiên. Không nối qua gap dữ liệu, phiên hoặc cờ loại. Nối tối đa 2 hoặc 5 giây quan sát trên ngưỡng chỉ là sensitivity. Cờ sustained là ≥5 giây thấp và persistent là ≥10 giây. Intermittent đếm ít nhất hai lần bắt đầu run trong 30 giây; ở biên thiếu theo dõi, số đếm là tối thiểu.

Onset UL là mẫu đầu tiên nhìn thấy dưới ngưỡng. Left/right censoring khiến thời lượng quan sát thành giới hạn dưới. Recovery cần ≥40 Mbps trong 10 giây liên tiếp trước run tiếp theo. Báo cáo thời điểm bắt đầu và thời điểm đủ 10 giây riêng. 26 phiên abort là sự kiện cấp phiên với thời gian phát sinh và thời lượng chưa rõ. Không điền dòng sau abort.

Đột ngột là bước UL ít nhất 10 Mbps từ mẫu trước ≥40. Giảm dần dùng chênh median 10 giây đầu và cuối của 60 giây lịch sử ≥8 Mbps khi cờ đột ngột vắng mặt. Radio giảm áp dụng mức 3 dB, còn RTT hoặc loss thay đổi dùng 10 ms hoặc 0,5 điểm phần trăm. Đây là quy tắc quan sát, không suy nguyên nhân.

[Registry](../outputs/eda/failure_event_registry.csv) · [Đếm sự kiện](../outputs/eda/event_accounting.csv) · [Taxonomy](../outputs/eda/failure_pattern_summary.csv)""",
       "PREDICTABILITY_ASSESSMENT.md":f"""# Đánh giá thông tin dự báo

Có {len(pair)} cặp hồi cứu nguyên phiên, không chồng footprint ở cùng thiết bị và một cặp mỗi phiên. Event cần tiền sử sạch và đủ điều kiện tại t=-10. Đối chứng cần 60 giây không thấp, điều kiện khỏe tại t=-10 và tương lai quan sát không thấp đến +9 quanh pseudo-onset. Ghép cùng vị trí băng x, shift, serving và berth proxy của mức nền, với UL median đầu cửa sổ cách ≤15 Mbps. Kiểm tra lag 1–60 s đọc KPI tại t và UL tại t+lag, không sử dụng tương lai làm input.

Bootstrap cặp theo block hai ngày, cố định seed 20261210 và 1.000 lần lặp. Khoảng 95% mô tả cohort khi có ít nhất tám ngày, đủ draw và không suy biến. Tín hiệu ứng viên tại 10–19 s cần ít nhất 20 cặp, ba thiết bị, chênh vượt ngưỡng hiển thị, khoảng block không phủ 0 và cùng hướng ở ba thiết bị có ≥3 cặp. Đây là sàng lọc mô tả trong cohort. So sánh thêm median ở cutoff -10 với lịch sử 1, 5, 10, 20, 30, 60 giây.

Tín hiệu giảm UL gần onset không đủ để xác nhận ≥10 giây warning. Dấu hiệu giảm ≥5 Mbps trong 3 giây so với UL nền dùng đúng dữ liệu đã quan sát trong cửa sổ; nó cũng xuất hiện ở đối chứng. Không fit mô hình và không suy PR-AUC, khả năng nhận diện prospective hoặc thời gian can thiệp.

[Pre-failure](../outputs/eda/pre_failure_trajectories.csv) · [Đối chứng và cutoff](../outputs/eda/healthy_control_comparisons.csv) · [Thông tin biến](../outputs/eda/predictor_information_audit.csv) · [Warning](../outputs/eda/warning_time_diagnostics.csv)""",
       "TASK3_DATA_READINESS.md":f"""# Data readiness cho Task 3

**Dữ liệu phát triển sẵn sàng cho đánh giá theo thời gian.** Có {number(s.healthy_anchors)} anchor khỏe, {number(s.positive_anchors)} dương quan sát, {number(s.negative_anchors)} âm đủ horizon và {number(s.unresolved_anchors)} chưa rõ. Dương quy về {number(s.positive_distinct_episodes)} đợt. Từ cửa sổ quan sát, loss cấp phiên không được tự gắn timestamp.

Kiểm tra phân vùng cắt tại UTC `{cuts[0]}` và `{cuts[1]}`. Giữ phiên nguyên, purge nếu giao biên. Cần khóa đánh giá anchor lẫn event, kiểm tra overlap device-time và lead. Thiết bị chung và ít ngày muộn giới hạn khả năng tổng quát hóa.

Giữ những KPI có ý nghĩa tại cutoff. Loại từ danh sách predictor những trường hậu nghiệm như abort, recovery, end và berth context thiếu nguồn as-of.

[Sample sufficiency](../outputs/eda/sample_sufficiency.csv) · [Đánh giá tín hiệu](../outputs/eda/predictor_information_audit.csv) · [Hồ sơ đầy đủ](../reports/TEMIX_EDA_FULL_REPORT.html)""",
       "EDA_LEGACY_REUSE_LEDGER.md":"""# Sổ tái sử dụng EDA

| Mục | Nguồn (kho cũ chỉ đọc, không kèm) | Phạm vi |
|---|---|---|
| L01 REUSED | `research_executor/audit/hashes.py` | Import bản local của SHA-256 từ Task 1 để khóa cả hai manifest. |
| L08 ADAPTED | `prior-work/VSEF/pit-h5/h5_core.py` | Kiểm tra cutoff và maturity theo giây, intact session và purge; bỏ lịch giao dịch, symbol và target tài chính. |
| L09 ADAPTED | `prior-work/VSEF/pit-h5/h5_core.py` | Dùng kiểm tra support theo điều kiện thực tế. Tách coarse và fine, không lấy phân tầng tài chính. |
| L11 REUSED THROUGH TASK 2 | `prior-work/VSEF/financial_ml_transferability/inference/bootstrap.py` | Bản local circular_block_weights trong Task 2 giữ cặp nguyên ngày. Không bootstrap hàng 1 Hz hoặc fit. |
| L12 ADAPTED CONCEPT | `prior-work/RAIDS/statistics.py` | Tách đợt, interruption và censoring. Giữ cùng thiết bị và cùng ngày để đánh giá phụ thuộc. Không mang sang mô hình time-to-event, nhãn tài chính hoặc epsilon tài chính. |

Các bản gốc chỉ đọc và không được phân phối kèm kho này. EDA không cần runtime nguồn cũ. [Phương pháp Task 2](TASK2_STATISTICAL_METHODOLOGY.md)""",
    }
    for name,value in files.items():
        (folder/name).write_text(value+"\n",encoding="utf-8",newline="\n")


def build_reports(stage,root,tables,verified,cuts):
    output=stage/"reports"
    output.mkdir()
    full,executive=content(root,tables)
    title="TEMIX — Phân tích dữ liệu và đợt suy giảm"
    offline_html(output/"TEMIX_EDA_FULL_REPORT.html",title,full,stage,root)
    paginated_pdf(output/"TEMIX_EDA_FULL_REPORT.pdf",title,full,stage,root)
    paginated_pdf(output/"TEMIX_EDA_EXECUTIVE_SUMMARY.pdf","TEMIX — Tóm tắt điều hành EDA",executive,stage,root)
    workbooks(root,output,tables)
    notes(stage,tables,verified,cuts)
    executive_pdf=PdfReader(output/"TEMIX_EDA_EXECUTIVE_SUMMARY.pdf")
    complete_pdf=PdfReader(output/"TEMIX_EDA_FULL_REPORT.pdf")
    if not 2<=len(executive_pdf.pages)<=3 or len(complete_pdf.pages)<len(executive_pdf.pages):
        raise ValueError(f"Unexpected PDF pagination: full={len(complete_pdf.pages)}, executive={len(executive_pdf.pages)}")
    if not all((page.extract_text() or "").strip() for page in complete_pdf.pages):
        raise ValueError("Full PDF has a page with no extractable text")
