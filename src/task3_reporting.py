
"""Vietnamese Task 3 report and figures driven only by published evaluation records."""
from __future__ import annotations

from datetime import datetime, timezone
from bisect import bisect_left
import re
import textwrap

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.image import imread
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.eda_report import offline_html


NAVY="#163656"
INK="#223748"
TEAL="#16736b"
RUST="#a04d2f"
MUTED="#526575"
PALETTE=("#8b9baa","#a04d2f","#366fa5","#7c622c","#16736b","#6d5488")
FIGDIR="outputs/task3/figures"
TASK="Task 3 · Predictive QoS"
STAMP=datetime(2026,12,11,tzinfo=timezone.utc)


def pct(value):
    return "—" if pd.isna(value) else f"{100*value:.2f}%"


def dec(value,digits=3):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def count(value):
    return f"{int(value):,}"


def plot_figures(stage,tables,lock,curves,examples,measurements):
    """Save compact plots with explicit populations and capture their captions."""
    out={}
    chosen=lock["model"]
    primary=lock["primary_fpr"]
    comparison=tables["model_comparison"]
    row=comparison.loc[comparison.selected].iloc[0]
    samples=f"Nhãn quan sát trong khối cuối | n={count(row.n)}, dương={count(row.positives)}"
    colors=dict(zip(comparison.model,PALETTE))
    labels=dict(zip(comparison.model,comparison.model_name))
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
        "axes.edgecolor":"#8697a5","axes.labelcolor":INK,"text.color":INK,"axes.titlecolor":NAVY,"savefig.dpi":175})

    def canvas(title,subtitle,width=9.2,height=4.4):
        fig=Figure(figsize=(width,height),layout="constrained",facecolor="white")
        fig.suptitle(f"{title}\n{subtitle}",fontsize=12,color=NAVY,fontweight="bold",linespacing=1.5)
        return fig

    def save(fig,name,caption):
        path=f"{FIGDIR}/{name}.png"
        fig.savefig(stage/path,metadata={"Software":"TEMIX Task 3"})
        out[name]=("figure",path,f"Hình {len(out)+1}. {caption}")

    fig=canvas("Precision–recall theo mô hình",samples)
    ax=fig.subplots()
    for name,(y,p) in curves.items():
        precision,recall,_=precision_recall_curve(y,p)
        if name=="M0":
            ax.axhline(y.mean(),color=colors[name],ls=":",lw=1.4,label=f"M0 · AP {y.mean():.3f}")
        else:
            ap=comparison.loc[comparison.model.eq(name),"average_precision"].iloc[0]
            ax.step(recall,precision,where="post",label=f"{name} · AP {ap:.3f}",color=colors[name],
                    lw=2.2 if name==chosen else 1.15)
    ax.set(xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1.02))
    ax.grid(alpha=.18)
    ax.legend(ncol=2,fontsize=9)
    save(fig,"precision_recall","Average Precision (AP) tổng hợp precision theo mức tăng recall. Đường M0 bằng tỷ lệ dương. Các đường dùng cùng nhãn UL quan sát và cùng khối thời gian.")

    fig=canvas("Recall theo tỷ lệ báo nhầm đạt được",samples)
    ax=fig.subplots()
    for model,g in tables["operating_thresholds_evaluation"].groupby("model",sort=False):
        ax.plot(g.fpr*100,g.recall*100,"o-",color=colors[model],label=model,lw=2 if model==chosen else 1.15)
    ax.axvline(primary*100,color=MUTED,ls=":",lw=1.2,label="Mục tiêu chọn ngưỡng")
    ax.set(xlabel="FPR đạt được trên khối đánh giá (%)",ylabel="Recall (%)",xlim=(-.35,None),ylim=(-1,None))
    ax.grid(alpha=.18)
    ax.legend(ncol=2,fontsize=9)
    save(fig,"recall_false_alarm","Mỗi điểm là ngưỡng khóa trên ngày vận hành với mục tiêu FPR 1%, 5% hoặc 10%. Tỷ lệ đạt được có thể lệch mục tiêu khi phân phối thay đổi.")

    fig=canvas(f"Hiệu chỉnh xác suất của {chosen}",samples)
    ax=fig.subplots()
    cal=tables["calibration_metrics"]
    g=cal.loc[cal.record_type.eq("RELIABILITY_BIN")&cal.model.eq(chosen)]
    ax.plot([0,1],[0,1],":",color=MUTED,label="Đường lý tưởng")
    for mode,b in g.groupby("calibration",sort=False):
        brier=cal.loc[cal.record_type.eq("METRICS")&cal.model.eq(chosen)&cal.calibration.eq(mode),"brier"].iloc[0]
        ax.plot(b.mean_probability,b.observed_fraction,"o-",lw=2,color=TEAL if mode==lock["calibration"] else RUST,
                label=f"{mode} · Brier {brier:.4f}")
        ax.scatter(b.mean_probability,b.observed_fraction,s=14+55*np.sqrt(b.n/b.n.max()),alpha=.5)
    ax.set(xlabel="Xác suất dự báo trung bình",ylabel="Tỷ lệ dương quan sát",xlim=(0,1),ylim=(0,1.02))
    ax.grid(alpha=.18)
    ax.legend()
    save(fig,"probability_calibration","Mỗi điểm gộp một dải xác suất, kích thước tăng theo số anchor. Brier càng nhỏ càng tốt. Dải hiếm và ba ngày đánh giá giới hạn việc diễn giải.")

    _,_,_,detail=examples
    fig=canvas("Thời gian cảnh báo đầu tiên trước khi UL giảm",
               f"{chosen} | FPR mục tiêu {primary:.0%} | {count(len(detail))} đợt có giây khởi phát quan sát")
    ax=fig.subplots()
    by_second=detail.lead_seconds.value_counts().reindex(range(1,11),fill_value=0)
    ax.bar(by_second.index,by_second.values,color=[TEAL]*9+[RUST],width=.78)
    ax.axvline(9.5,ls=":",color=RUST,linewidth=1.2)
    ax.set(xticks=range(1,11),xlabel="Số giây từ cảnh báo đầu tiên đến khởi phát",ylabel="Số đợt")
    ax.grid(axis="y",alpha=.18)
    save(fig,"warning_lead_time",f"Cột 10 giây là cơ hội đạt yêu cầu trong cửa sổ chính thức. Biểu đồ gồm {count(detail.detected.sum())} đợt phát hiện. Có {count(detail.eligible_anchors.eq(0).sum())} đợt thiếu mọi cơ hội anchor.")

    fig=canvas(f"Yếu tố chi phối điểm của {chosen}",samples,height=4.8)
    left,right=fig.subplots(1,2,gridspec_kw={"width_ratios":[1.28,1]})
    imp=tables["feature_importance"]
    native=imp.loc[imp.record_type.eq("NATIVE")].head(8).iloc[::-1]
    if len(native):
        left.barh(native.feature,native.value,color=TEAL)
        left.set(xlabel="Điểm mức quan trọng",title="Đặc trưng xếp đầu")
        left.tick_params(axis="y",labelsize=8)
    else:
        left.text(.5,.5,"Mô hình hằng",ha="center",va="center",transform=left.transAxes)
    groups=imp.loc[imp.record_type.eq("TEMPORAL_GROUP_PERMUTATION")]
    right.barh(groups.feature,groups.value,color=RUST)
    right.axvline(0,color=MUTED,lw=1)
    right.set(xlabel="Mức giảm AP",title="Dịch vòng từng nhóm trong phiên")
    save(fig,"feature_importance","Điểm gốc của mô hình và mức giảm AP khi phá căn chỉnh thời gian của cả nhóm. Các đặc trưng cùng cửa sổ chia sẻ thông tin. Phép thử trên khối phát triển cuối có ý nghĩa mô tả.")

    fig=canvas(f"Hiệu năng qua các ngày của {chosen}",samples)
    ax=fig.subplots()
    days=tables["robustness_results"].loc[lambda a:a.scope.eq("day")]
    x=np.arange(len(days))
    ax.bar(x-.18,days.average_precision,.36,label="AP",color=TEAL)
    ax.bar(x+.18,days.recall,.36,label="Recall tại ngưỡng khóa",color=RUST)
    ax.set(xticks=x,xticklabels=[f"{r.stratum}\n({int(r.positive_episodes)} đợt dương)" for r in days.itertuples()],
           ylabel="Tỷ lệ",ylim=(0,1))
    ax.grid(axis="y",alpha=.18)
    ax.legend()
    save(fig,"temporal_performance","Các ngày có số đợt dương khác nhau. Ba ngày và các phiên chồng lấn giới hạn suy luận về độ ổn định khi triển khai.")

    fig=canvas("So sánh các nhóm đặc trưng trên cùng mô hình",samples)
    ax=fig.subplots()
    ab=tables["ablation_results"]
    names={"full":"Toàn bộ","throughput":"Chỉ throughput","short_1_to_20":"Cửa sổ ≤20 s","long_30_to_60":"Hiện tại và 30–60 s",
           "no_spatial":"Bỏ F5"}
    x=np.arange(len(ab))
    ax.bar(x-.18,ab.validation_ap,.36,color=TEAL,label="AP trung bình hai fold")
    ax.bar(x+.18,ab.average_precision,.36,color=RUST,label="AP khối thời gian cuối")
    ax.set(xticks=x,xticklabels=[f"{names[r.feature_set]}\n{r.features} biến" for r in ab.itertuples()],ylabel="AP",ylim=(0,1))
    ax.grid(axis="y",alpha=.18)
    ax.legend()
    save(fig,"feature_group_ablation",f"Các biến thể thuộc {ab.model.iloc[0]} và dùng cùng phân chia theo thời gian. Kết quả trên khối cuối được báo cáo sau khi lựa chọn đã khóa.")

    actual,score,_,detail=examples
    ordered=detail.sort_values(["onset_utc","event_id"])
    timely=ordered.loc[ordered.timely]
    positive_example=timely if len(timely) else ordered.loc[ordered.detected]
    adverse=ordered.loc[ordered.outcome.eq("MODEL_MISSED")]
    if not len(adverse):
        adverse=ordered.loc[ordered.outcome.eq("NO_HEALTHY_ANCHOR_OPPORTUNITY")]
    candidates=[g.iloc[0] if len(g) else None for g in (positive_example,adverse)]
    fig=canvas("Hai quỹ đạo đo thật quanh thời điểm giảm UL",
               f"{chosen} | Mỗi ô gồm 1 đợt | Chọn theo thứ tự thời gian trong nhóm",height=4.8)
    axes=fig.subplots(1,2)
    threshold=lock["cutoff"][f"{primary:.2f}"]
    notes=[]
    for ax,e in zip(axes,candidates):
        if e is None:
            ax.text(.5,.5,"Không có ca phù hợp",ha="center",transform=ax.transAxes)
            continue
        tr=measurements.loc[measurements.session_id.eq(e.session_id)&measurements.pqos_development_sample_eligible]
        t=(tr.ts_utc-e.onset_utc).dt.total_seconds()
        show=t.between(-55,12)
        ax.plot(t[show],tr.loc[show,"ul_mbps"],color=TEAL,lw=1.45)
        ax.axhline(30,ls="--",color=RUST,lw=1)
        ax.axhline(40,ls=":",color=MUTED,lw=1)
        ax.axvline(0,color=RUST,lw=1)
        candidate_times=actual.ts_utc.loc[actual.episode_id.eq(e.event_id)&(score>=threshold)]
        alerts=(candidate_times-e.onset_utc).dt.total_seconds()
        for j,when in enumerate(alerts):
            ax.axvline(when,color=NAVY,lw=1.1,alpha=.8,ls="--",label="Anchor báo động" if j==0 else None)
        if len(alerts):
            ax.legend(loc="upper right",fontsize=8)
        label={"DETECTED_TIMELY":"Cảnh báo đúng 10 giây","DETECTED_LATE":"Cảnh báo dưới 10 giây",
               "MODEL_MISSED":"Bỏ sót dù có anchor","NO_HEALTHY_ANCHOR_OPPORTUNITY":"Thiếu anchor hợp lệ"}[e.outcome]
        ax.set(title=f"{label}\n{e.event_id}",xlabel="Giây so với khởi phát",ylabel="UL (Mbps ghi trong gói)")
        ax.set_xlim(-55,12)
        notes.append(f"{e.event_id} ({label.lower()})")
    save(fig,"representative_warnings"," và ".join(notes)+". Đường ngang tại 30 và 40 Mbps là hai ngưỡng chính thức. Hai ca minh họa cách đếm, còn tỷ lệ chung lấy từ toàn bộ khối đánh giá.")
    return out


def pdf_report(path,title,blocks,stage):
    """A4 layout with embedded Vietnamese text, repeated table headers, captions and page numbers."""
    mpl.rcParams.update({"pdf.fonttype":42,"pdf.compression":6,"font.family":"DejaVu Sans"})
    metadata={"Title":title,"Author":"TEMIX","Subject":TASK,"CreationDate":STAMP,"ModDate":STAMP,
              "Creator":"TEMIX local Task 3"}
    text_width=TextToPath()

    def wrap_points(value,width,size,weight="normal"):
        font=FontProperties(family="DejaVu Sans",size=size,weight=weight)
        lines=[""]
        for word in value.split():
            candidate=f"{lines[-1]} {word}".strip()
            measured,_,_=text_width.get_text_width_height_descent(candidate,font,ismath=False)
            if lines[-1] and measured>width:
                lines.append(word)
            else:
                lines[-1]=candidate
        return lines

    with PdfPages(path,metadata=metadata) as pdf:
        page=None
        num=0
        y=0
        def new_page():
            nonlocal page,num,y
            if page is not None:
                pdf.savefig(page)
            num+=1
            page=Figure(figsize=(8.27,11.69),facecolor="white")
            page.text(.075,.96,"TEMIX  /  PREDICTIVE QoS",fontsize=8.5,fontweight="bold",color=NAVY)
            page.text(.075,.036,"Kết quả thực nghiệm Task 3  ·  11/12/2026",fontsize=8,color=MUTED)
            page.text(.925,.036,str(num),ha="right",fontsize=8,color=NAVY)
            y=.925

        def reserve(height):
            if y-height<.064:
                new_page()

        def prose(value,size=10.4,weight="normal",shade=INK,gap=.013):
            nonlocal y
            wrapped=wrap_points(value,.85*8.27*72,size,weight)
            step=(size+3)/(72*11.69)
            reserve(len(wrapped)*step+gap)
            page.text(.075,y,"\n".join(wrapped),va="top",fontsize=size,fontweight=weight,color=shade,linespacing=1.3)
            y-=len(wrapped)*step+gap

        def table(head,rows):
            nonlocal y
            weights=[max(10,min(44,max(len(str(r[i])) for r in [head,*rows])+2)) for i in range(len(head))]
            widths=[.85*w/sum(weights) for w in weights]
            xs=.075+np.r_[0,np.cumsum(widths[:-1])]

            def prepare(row):
                return [wrap_points(str(v),(w-.015)*8.27*72,8.1)
                        for v,w in zip(row,widths)]

            def draw(cells,header):
                nonlocal y
                h=max(map(len,cells))*.0125+.014
                page.add_artist(Rectangle((.075,y-h),.85,h,transform=page.transFigure,
                    facecolor=NAVY if header else "#edf3f7",edgecolor="none"))
                for x,cell in zip(xs,cells):
                    page.text(x+.006,y-.006,"\n".join(cell),va="top",fontsize=8.1,linespacing=1.2,
                        fontweight="bold" if header else "normal",color="white" if header else INK)
                y-=h+.002

            reserve(.09)
            header=prepare(head)
            draw(header,True)
            for row in rows:
                detail=prepare(row)
                if y-(max(map(len,detail))*.0125+.017)<.064:
                    new_page()
                    draw(header,True)
                draw(detail,False)
            y-=.012

        new_page()
        prose(title,23,"bold",NAVY,.026)
        for kind,*args in blocks:
            if kind=="page":
                new_page()
            elif kind in ("chapter","section"):
                reserve(.075)
                prose(args[0],15 if kind=="chapter" else 12,"bold",NAVY,.011)
            elif kind=="paragraph":
                prose(args[0])
            elif kind=="table":
                table(*args)
            elif kind=="figure":
                image=imread(stage/args[0])
                h=min(.35,.85*8.27*image.shape[0]/image.shape[1]/11.69)
                w=h*11.69*image.shape[1]/image.shape[0]/8.27
                reserve(h+.025+.014*len(textwrap.wrap(args[1],111)))
                axes=page.add_axes([.5-w/2,y-h,w,h])
                axes.imshow(image)
                axes.axis("off")
                y-=h+.007
                prose(args[1],8.4,"normal",MUTED,.015)
        pdf.savefig(page)


def render(stage,root,tables,lock,q,curves,examples,measurements,runtime):
    figures=plot_figures(stage,tables,lock,curves,examples,measurements)
    comparison=tables["model_comparison"]
    best=comparison.loc[comparison.selected].iloc[0]
    base=comparison.loc[comparison.model.eq("M1")].iloc[0]
    highest=comparison.loc[comparison.average_precision.idxmax()]
    events=tables["event_level_metrics"]
    ev=events.loc[events.model.eq(lock["model"])&events.target_fpr.eq(lock["primary_fpr"])].iloc[0]
    engineering=events.loc[events.model.eq("M1")&events.target_fpr.eq(lock["primary_fpr"])].iloc[0]
    dates=tables["fold_summary"]
    plan=dates.loc[dates.fold.eq("deployment_development")]
    test=plan.loc[plan.role.eq("temporal_evaluation")].iloc[0]
    counts=tables["target_reconciliation"].set_index("metric")["task3"]
    c=tables["censoring_audit"]
    boundary_added=c.additional_boundary_marker_positives.sum()
    observed_partial=c.partial_positive_windows.sum()
    ab=tables["ablation_results"].set_index("feature_set")
    patterns=tables["robustness_results"].loc[lambda a:a.scope.eq("event_pattern")]
    gates=tables["leakage_audit"]
    actual,_,_,detail=examples
    stamped={sid:sorted(group.ts_utc.tolist()) for sid,group in actual.groupby("session_id",sort=False)}
    horizon=pd.Timedelta(seconds=10)
    any_eligible=0
    for event in detail.itertuples():
        times=stamped.get(event.session_id,())
        any_eligible+=int(bisect_left(times,event.onset_utc)>bisect_left(times,event.onset_utc-horizon))
    rounded=lambda x: dec(x,4)
    table=("table",["Mô hình","AP","Recall","FPR","Precision","Brier"],[
        [f"{r.model} {r.model_name}"+(" ✓" if r.selected else ""),*(rounded(v) for v in
            (r.average_precision,r.recall,r.fpr,r.precision,r.brier))]
        for r in comparison.itertuples()])
    warning_rows=("table",["Chỉ tiêu đợt","M1","Đã khóa"],[
        ["Đợt phát hiện, lead 1–10 s",count(engineering.event_detections),count(ev.event_detections)],
        ["Đợt đạt 10 s",count(engineering.timely_events),count(ev.timely_events)],
        ["Lead trung vị, giây",dec(engineering.lead_median_s,1),dec(ev.lead_median_s,1)],
        ["Cụm báo nhầm / giờ phiên có nhãn",dec(engineering.false_alert_runs_per_labelled_hour,1),dec(ev.false_alert_runs_per_labelled_hour,1)],
        ["Anchor báo lặp trong đợt được phát hiện",count(engineering.repeated_alert_anchors),count(ev.repeated_alert_anchors)]])
    overview=(f"Mô hình khóa là {lock['model']} ({lock['model_name']}), nhóm đặc trưng {lock['feature_set']}, "
        f"hiệu chỉnh {lock['calibration']}. Trong {count(best.n)} anchor có nhãn của {count(test.sessions)} phiên, "
        f"AP đạt {dec(best.average_precision)} so với {dec(base.average_precision)} của M1. "
        f"Tại ngưỡng đặt mục tiêu 5%, recall và FPR thực tế lần lượt {pct(best.recall)} và {pct(best.fpr)}. "
        f"M1 đạt recall {pct(base.recall)} tại FPR thực tế {pct(base.fpr)}. Đánh giá chỉ phản ánh chiến dịch mô phỏng.")
    warning=(f"Có {count(ev.events_with_observed_onset)} đợt giảm UL có giây khởi phát quan sát. "
        f"{count(any_eligible)} đợt có ít nhất một anchor hợp lệ trong 10 giây trước đó; theo quy kết first-hit "
        f"(mỗi anchor chỉ tính một lần, cho đợt khởi phát đầu tiên), {count(ev.events_with_eligible_opportunity)} đợt "
        f"trong số đó có cơ hội được gán và {count(ev.events_with_timely_opportunity)} đợt có cơ hội báo đúng 10 giây. "
        f"Mô hình phát hiện {count(ev.event_detections)} đợt và báo đúng 10 giây cho {count(ev.timely_events)} đợt "
        f"({pct(ev.timely_fraction)}). {count(ev.events_missed_with_opportunity)} đợt có cơ hội nhưng bị bỏ sót. "
        f"Lead trung vị là {dec(ev.lead_median_s,1)} giây trong các đợt được phát hiện.")
    outcome=(f"CSV có {count(q['written_rows'])} query duy nhất theo thứ tự gốc. {count(q['valid_history_queries'])} lịch sử qua kiểm tra; "
        f"{count(q['fallback_queries'])} query dùng fallback. Khoảng xác suất [{q['minimum']:.8f}, {q['maximum']:.8f}]. "
        "Kết quả chấm trên query chính thức nằm ngoài bằng chứng đánh giá hiện có.")
    absent_end=q["written_rows"]-q["session_end_supplied_queries"]
    heldout_limit=(f"{count(absent_end)} query thuộc phiên giấu thời điểm kết thúc. Kiểm tra ghép phiên và timestamp xác minh "
        "thời điểm bắt đầu, đủ 60 giây liên tiếp, đúng thiết bị và NR_SA. Đích tương lai ở query chính thức không quan sát được.")
    limits=("Nhật ký link loss ở cấp phiên chưa cung cấp giây bắt đầu đủ tin cậy. Mô hình ước lượng biến cố UL <30 Mbps "
        "quan sát được, là phần nhận diện được của target ghép. Đơn vị UL theo tài liệu vẫn cần xác minh độc lập. "
        "Mức báo đúng 10 giây xuất phát từ timestamp ghi đo. Khi vận hành, thu thập dữ liệu, tính điểm, truyền quyết định "
        "và phản ứng của cẩu đều tiêu tốn thời gian.")
    intro=("Quay crane là cẩu bờ. NR_SA là chế độ 5G Standalone. UL đo tốc độ gửi dữ liệu từ thiết bị và DL đo "
        "tốc độ nhận. RTT đo thời gian khứ hồi của gói, packet loss đo phần trăm gói mất, "
        "SINR và RSRP lần lượt phản ánh chất lượng và công suất tín hiệu vô tuyến.")
    target=(f"Từ {count(counts['eligible_seconds'])} giây đã audit, có {count(counts['valid_60s_histories'])} anchor đủ "
        f"lịch sử và {count(counts['healthy_anchors'])} anchor có UL ≥40 Mbps liên tục 10 giây. "
        f"Có {count(counts['positive_anchors'])} dương thuộc {count(counts['positive_distinct_episodes'])} đợt, "
        f"{count(counts['negative_anchors'])} âm và {count(counts['unresolved_anchors'])} chưa xác định. "
        f"{count(observed_partial)} anchor dương có tương lai thiếu nhưng biến cố đã được đo. "
        f"Kịch bản đầu mút phiên aborted bổ sung {count(boundary_added)} dương.")
    scope_text=("Tại giây t, khoảng đầu vào từ t−59 đến t và điều kiện healthy lấy t−9 đến t. "
        "Dương khi có UL <30 trong t+1 đến t+10, âm khi cả mười giây được quan sát liên tục mà không gặp ngưỡng. "
        "Tương lai thiếu và chưa quan sát biến cố được giữ lại trong hồ sơ với nhãn unknown. "
        "Các hàng chồng thiết bị–thời gian thuộc những phiên đo khác nhau vẫn giữ provenance.")
    training=(f"Hai fold forward-chaining được dùng để chọn họ mô hình và nhóm biến. Cây chọn số vòng từ ngày riêng trong "
        f"khối huấn luyện rồi refit. Nội suy giá trị thiếu bằng median và scaling của logistic đều fit trên dữ liệu fit. "
        f"Ngày riêng để fit sigmoid có {count(lock['calibration_positive_episodes'])} đợt dương. "
        "Một ngày sau đó quyết định dùng raw hay sigmoid theo Brier và khóa ngưỡng. "
        "Isotonic được giữ ngoài benchmark vì số ngày và đợt hiệu chỉnh quá nhỏ.")
    selection=(f"{lock['model']} đạt AP forward trung bình {dec(lock['chosen_variant_validation_ap'])} với "
        f"{len(lock['features'])} biến. Họ có AP forward toàn biến cao nhất là {lock['best_full_validation_family']} "
        f"({dec(lock['best_full_family_validation_ap'])}). Quy tắc chọn yêu cầu AP, recall và tỷ lệ đúng 10 giây "
        f"nằm trong biên đã định rồi xét độ đơn giản, Brier và ổn định. AP cao nhất trong khối cuối là "
        f"{highest.model} ({dec(highest.average_precision)}). Mô hình đã được khóa trước lần đọc query trong pipeline.")
    cal=tables["calibration_metrics"].loc[lambda d:d.model.eq(lock["model"])&d.record_type.eq("METRICS")].set_index("calibration")
    calibration_text=(f"Trên ngày khóa ngưỡng, Brier raw={dec(cal.loc['raw','operating_day_brier'],4)}. "
        f"Trên khối cuối, Brier raw={dec(cal.loc['raw','brier'],4)}.")
    if "sigmoid" in cal.index:
        calibration_text+=(
            f" Giá trị sigmoid ở hai khối lần lượt là {dec(cal.loc['sigmoid','operating_day_brier'],4)} "
            f"và {dec(cal.loc['sigmoid','brier'],4)}. Phương án {lock['calibration']} được giữ theo ngày khóa ngưỡng.")
    subgroup=("Đánh giá theo thiết bị, ngày và dải tọa độ x rộng 300 m được lưu với số phiên và đợt. "
        "Các anchor và lịch sử chồng lấn, cùng thiết bị và ngày, làm giảm lượng thông tin độc lập. "
        "Với ba ngày đánh giá, các so sánh mô tả được ưu tiên; khoảng tin cậy dùng bootstrap chưa đủ cơ sở. "
        "Đợt bật tụt ở sát lúc khởi phát có thể ít dấu hiệu sớm trong lịch sử.")
    excess=("So sánh ngưỡng khóa cùng mục tiêu phản ánh đánh đổi ngoài tập fit. "
        f"Mô hình được chọn sinh {count(ev.confirmed_false_alert_runs)} cụm báo nhầm trên "
        f"{dec(ev.labelled_monitoring_session_hours,2)} giờ phiên có nhãn, tương đương "
        f"{dec(ev.false_alert_runs_per_labelled_hour,1)} cụm mỗi giờ. "
        f"Có {count(ev.events_without_opportunity)} đợt thiếu cơ hội cảnh báo theo quy tắc healthy. "
        f"{count(ev.unresolved_loss_sessions)} phiên ghi nhận link loss và {count(ev.left_censored_ul_episodes)} đợt UL "
        "thiếu giây khởi phát nằm ngoài mẫu số lead.")
    use=("F1/F2 giữ mức throughput, độ dốc, độ biến động và độ chênh cửa sổ. F3 dùng RSRP và SINR; F4 dùng RTT và packet loss. "
        "F5 thêm vị trí, khoảng cách hình học đến điểm phát nhận diện được, đổi serving ID và giờ địa phương. "
        "OWD, ship-call hồi cứu, ID thô, trạng thái phiên và dữ liệu sau t đứng ngoài các biến dự báo. "
        "UL vượt màn rà soát 500 Mbps là giá trị thiếu của biến đầu vào khi có mặt. "
        "Giới hạn này là quy tắc audit cho biến, đơn vị Mbps ghi trong gói và quy tắc nhãn vẫn được giữ.")
    full=[
        ("chapter","1. Kết luận cho chủ dự án"),("paragraph",overview),("paragraph",warning),("paragraph",limits),
        ("chapter","2. Dữ liệu và cách gắn nhãn"),("paragraph",intro),("paragraph",scope_text),("paragraph",target),
        ("chapter","3. Đặc trưng, huấn luyện và ngăn leakage"),("paragraph",use),("paragraph",training),
        ("table",["Vai trò","Ngày địa phương","Phiên","Dương","Âm","Unknown","Đợt dương"],[
            [r.role,f"{r.start_local} đến {r.end_local}",count(r.sessions),count(r.positives),count(r.negatives),count(r.unknown),count(r.positive_episodes)]
            for r in plan.itertuples()]),
        ("paragraph",f"{count(len(gates))} kiểm tra leakage và tái lập đạt. Giữ trọn phiên trong từng vai trò và tách toàn bộ footprint thời gian, "
            "gồm lịch sử và thời điểm kết thúc nhãn. EDA trước đó đã xem cả giai đoạn phát triển; khối cuối là đánh giá theo thời gian."),
        ("chapter","4. Benchmark và hiệu chỉnh"),("paragraph",selection),table,figures["precision_recall"],figures["recall_false_alarm"],
        ("paragraph",calibration_text),figures["probability_calibration"],
        ("chapter","5. Cảnh báo vận hành theo đợt"),("paragraph",warning),warning_rows,figures["warning_lead_time"],
        ("paragraph",excess),("paragraph","False positive là anchor âm quan sát được đi qua ngưỡng. Các giây liền nhau trong cùng phiên tạo một cụm cảnh báo. "
            "Giờ theo dõi tính trên anchor hợp lệ có nhãn. Cụm ở các phiên chồng lấn có thể cùng thuộc một thiết bị–thời gian."),
        ("table",["Nhóm đợt UL","Tổng","Có anchor","Phát hiện","Đúng 10 s"],[
            [r.stratum,count(r.events),count(r.opportunity_events),count(r.detected),count(r.timely)] for r in patterns.itertuples()]),
        figures["representative_warnings"],
        ("chapter","6. Giải thích mô hình và kiểm tra độ ổn định"),("paragraph",subgroup),figures["temporal_performance"],
        ("paragraph",f"Trên khối cuối, AP cho toàn bộ biến là {dec(ab.loc['full','average_precision'])}, throughput "
            f"{dec(ab.loc['throughput','average_precision'])}, cửa sổ ≤20 giây {dec(ab.loc['short_1_to_20','average_precision'])} "
            f"và hiện tại kết hợp cửa sổ 30–60 giây {dec(ab.loc['long_30_to_60','average_precision'])}. "
            "Ablation giữ cùng họ mô hình, chia thời gian và quy tắc đánh giá."),figures["feature_group_ablation"],figures["feature_importance"],
        ("chapter","7. Dự đoán chính thức và giới hạn vận hành"),("paragraph",outcome),("paragraph",heldout_limit),("paragraph",limits),
        ("paragraph","Bằng chứng phù hợp cho nghiên cứu cảnh báo phụ trợ trong chiến dịch. "
            "Đánh giá can thiệp cẩu cần timestamp link loss, SLA báo nhầm, độ trễ đầu-cuối và thu thập độc lập theo ngày/địa điểm."),
        ("section","Các bảng truy vết"),("paragraph","outputs/task3/model_comparison.csv, operating_thresholds_evaluation.csv, event_level_metrics.csv, "
            "warning_lead_time.csv, robustness_results.csv, heldout_query_validation.csv và artifact_manifest.csv.")]
    summary_warning=figures["warning_lead_time"]
    short=[
        ("chapter","1. Kết quả chính"),("paragraph",overview),table,figures["precision_recall"],
        ("page",),("chapter","2. Cảnh báo đúng hạn và dự đoán"),("paragraph",warning),warning_rows,
        (*summary_warning[:2],summary_warning[2].replace("Hình 4.","Hình 2.",1)),
        ("paragraph",outcome),("paragraph",limits)]
    title="TEMIX · Kết quả Predictive QoS"
    report=stage/"reports"
    html=report/"TEMIX_TASK3_FULL_REPORT.html"
    offline_html(html,title,full,stage,root)
    ui=html.read_text(encoding="utf-8")
    ui=re.sub(r"<div class='tag'>[^<]*</div>","<div class='tag'>TEMIX | PREDICTIVE QoS</div>",ui,count=1)
    ui=re.sub(r"<footer>[^<]*</footer>","<footer>Kết quả thực nghiệm Task 3 · 11/12/2026</footer>",ui,count=1)
    html.write_text(ui,encoding="utf-8",newline="\n")
    pdf_report(report/"TEMIX_TASK3_FULL_REPORT.pdf",title,full,stage)
    pdf_report(report/"TEMIX_TASK3_EXECUTIVE_SUMMARY.pdf","TEMIX · Tóm tắt Predictive QoS",short,stage)
    write_docs(stage,runtime,overview,warning,outcome,heldout_limit,limits,target,scope_text,use,training,selection,subgroup,calibration_text,excess)


def write_docs(stage,runtime,overview,warning,outcome,heldout_limit,limits,target,scope,use,training,selection,subgroup,calibration_text,excess):
    out="outputs/task3"
    venv_python=r".\.venv-task3\Scripts\python.exe"
    cmd=f"{venv_python} -B scripts/reproduce.py --task 3"
    doc={
        "TARGET_DEFINITION":f"""# Task 3 — Target definition

Authority is the [original candidate README](../source/Candidate_Package/Part1_5G_Smart_Port/README_CANDIDATE.md), Task 3. The composite requested outcome is a future UL <30 Mbps or link loss in seconds +1 through +10.

{scope}

{target}

For known losses, the log has a recorded abort boundary and no independently timed loss onset. The supplied campaign has no defensible link-loss-only seconds to add to the supervised labels. An explicitly separate boundary-marker policy treats an unresolved forward window intersecting the recorded abort boundary as a scenario positive. This policy assigns no measured loss timestamp. A second sensitivity omits anchors around the aborted boundary. Aborted measurements that satisfy the observed target remain in the primary analysis.

Evidence is in [{out}/target_reconciliation.csv](../{out}/target_reconciliation.csv), [censoring audit](../{out}/censoring_audit.csv), [development labels](../data/task3/development_labels.parquet) and [event registry](../data/task3/event_registry.parquet).
""",
        "FEATURE_ENGINEERING":f"""# Task 3 — Point-in-time feature engineering

{use}

Definitions, units via original source fields, availability, missing-value rules and lookbacks are recorded [per predictor](../{out}/feature_registry.csv). Windows include t, lag 59 is the oldest input, and native order is frozen in the model lock. A missing measurement invalidates its ID-free aggregate window. Median imputation uses only the fit portion and scaling is limited to logistic regression. Serving-ID changes are observed changes in the supplied identifiers and serve as a proxy for network transition. Distance is in meters and uses the mapped serving site for the recorded coordinates. This pipeline does not use a source-derived calendar stratum as a feature, although it uses location and local time at t.

The same function constructs development and held-out query features. Retrospective labels, event identifiers and session metadata live outside the prediction matrices. An automated real-data mutation after t verifies that earlier feature rows do not change. [Quality by split](../{out}/feature_quality.csv).
""",
        "VALIDATION_PROTOCOL":f"""# Task 3 — Chronological validation protocol

{training}

Local calendar boundaries use UTC+7 and sessions stay intact within a role. Accept an anchor only when the complete session and the history-to-outcome footprint fit its role. Cross-role chronology requires the latest label end of the earlier role to precede every later history start. This stronger global test also prevents across-session overlap on the same device. Same-role overlaps are still present. The latest development block was covered by previous EDA and is called a temporal evaluation block throughout.

Average Precision is the non-interpolated, recall-increment-weighted sum of precision. At each of 1%, 5% and 10% FPR the threshold is the most permissive operating-day threshold satisfying the budget without breaking tied scores. FPR at 5% is the predeclared primary comparison, with achieved FPR and all confusion counts reported. Brier averages squared probability error. PR curves and reliability bins use observed known-class anchors.

The operational denominator includes UL episodes with a measured onset within eligible development sessions in the temporal block. Operational lead uses the first qualifying alert tied to each observed onset. Eligible alerts cover +1…+10, so lead ≥10 s requires the anchor at exactly onset−10 s. Event opportunities, unresolved loss sessions and left-censored UL runs are separate. Negative alert groups join successive seconds in the same session. The denominator for false-alert rates is eligible labelled session-hours. Unknown anchors can alert and their counts are separate. {subgroup}

[Calendar roles](../{out}/fold_summary.csv), [expanded fold assignments](../data/task3/fold_assignments.parquet), [leakage audit](../{out}/leakage_audit.csv) and [operating thresholds](../{out}/operating_thresholds.csv).
""",
        "MODEL_SELECTION":f"""# Task 3 — Model selection and interpretation

{selection}

The anchor baseline uses training prevalence. M1 is a fixed sigmoid score based on the current UL margin to 30, the trailing 10-second UL slope and recent DL deterioration. M2 is L2 logistic regression, including a balanced-weight experiment. M3 and M4 are regularized, single-threaded LightGBM and XGBoost with early-stopped inner chronological rounds. Each family uses the same observed labels and outer folds.

Candidate ranking uses forward-day macro AP and margins in recall and timely detection. More complex alternatives remain in the benchmark and were not eligible for selection from the temporal block. The score-to-probability transform was chosen on the operating day after fit on the preceding calibration day. {overview}

{calibration_text}

Grouped feature importance jointly shifts features within a session, preserving much of the local serial structure while disrupting their alignment to the label. Correlated feature groups and the campaign's small number of dates limit interpretation. [Frozen decision](../{out}/final_model_selection.json), [benchmark](../{out}/model_comparison.csv), [ablation](../{out}/ablation_results.csv) and [importance](../{out}/feature_importance.csv).
""",
        "LIMITATIONS":f"""# Task 3 — Limitations and operational meaning

{limits}

{warning}

{excess}

Operational FPR in the temporal block can differ from its validation target. Counts at exactly 10 s cover the benchmark's second-level measurements and exclude additional intervention latency. Healthy-link eligibility creates structural holes in event coverage. Pseudoreplication remains within calendar roles, and evidence from three development evaluation dates does not establish transportability. The model applies to NR_SA quay cranes in this campaign. It should be evaluated as a supplementary warning signal before any safety automation. Official future outcomes were unavailable during development and final inference.

[Warning records](../{out}/warning_lead_time.csv), [event-level metrics](../{out}/event_level_metrics.csv) and [robustness](../{out}/robustness_results.csv).
""",
        "LEGACY_REUSE_LEDGER":"""# Task 3 — Legacy reuse ledger

| Status | Prior source (read-only, not redistributed) | Local use and verification |
|---|---|---|
| REUSED | `research_executor/audit/hashes.py`, streaming SHA-256 | Reuse the verified primitive in `src/task1_data.py`. Compare the full protected manifest before and after Task 3 and independently check every published file's size and digest. |
| REUSED | `src/eda_events.py`, `development_traces` and `complete_anchors` | Reuse locked contiguous traces, official UL guards and abort accounting. Independently recompute targets by list slicing and reconcile all seven EDA reference counts. |
| ADAPTED | `prior-work/VSEF/pit-h5/h5_core.py` and `prior-work/VSEF/financial_ml_transferability/evaluation/splits.py` | Adapt cutoff, maturity and purge concepts. Replace trading dates, ticker and finance targets with intact sessions and complete time footprints. Automated cross-role tests inspect timestamps and IDs. |
| ADAPTED CONCEPT | `prior-work/RAIDS/statistics.py` | Preserve within-session structure in descriptive group perturbation and treat dates with overlapping device exposures as dependence blocks. Three evaluation dates do not support precise block intervals. |
| REUSED | `src/eda_report.py` | Reuse the offline HTML renderer, with local PNG embedding. Task 3 PDF layout renders the same analytical content. |
| REFERENCE ONLY | Legacy finance rolling features and probability protocols (private prior work, not included) | Feature implementation here uses exact trailing seconds and the same encoder for 60-row official histories. No finance indicators, trading calendar, market-level calibration or legacy runtime imports. |

Prior-work repositories were accessed read-only during discovery. Task 3 needs only the workspace and pinned package versions.
""",
        "EXECUTION_ENVIRONMENT":f"""# Task 3 — Execution environment

The locked Task 3 model and official held-out inference run locally on CPU. `scripts/reproduce.py --all` rebuilds the task outputs from tracked inputs and pinned packages; no external service or credential is required.

Actual runtime uses Python {runtime['python']}, NumPy {runtime['numpy']}, pandas {runtime['pandas']}, scikit-learn {runtime['scikit-learn']}, LightGBM {runtime['lightgbm']}, XGBoost {runtime['xgboost']} and PyArrow {runtime['pyarrow']}. Package pins are in [requirements-task3.txt](../requirements-task3.txt). The isolated runtime uses a fixed random seed and one CPU thread.

From an empty environment with access to the pinned wheels, create a virtual environment with Python 3.13.5 and install `requirements-task3.txt`.

```powershell
py -3.13 -m venv .venv-task3
{venv_python} -m pip install -r requirements-task3.txt
{cmd}
```

Append `--verify-repeat` for the repeat-build gate. It demands exact bytes for tabular, prediction, chart and report outputs. Exported probabilities are checked against serialized inference at absolute tolerance 1e−12.

The separate exploratory tuning record in `outputs/task3_optimization/` is not part of the locked model or of `scripts/reproduce.py`.
""",
        "FINAL_EXECUTION_REPORT":f"""# Task 3 — Final execution report

**PASS_WITH_WARNINGS**

{overview}

{target}

{warning}

{outcome}

{heldout_limit}

{limits}

Submission contract and local inference replay are verified independently. [Prediction validation](../{out}/prediction_validation.json) and [complete provenance manifest](../{out}/artifact_manifest.csv).

## Owner reports

- [Executive PDF](../reports/TEMIX_TASK3_EXECUTIVE_SUMMARY.pdf)
- [Full PDF](../reports/TEMIX_TASK3_FULL_REPORT.pdf)
- [Offline HTML](../reports/TEMIX_TASK3_FULL_REPORT.html)

## Reproduce

```powershell
{cmd}
```

Tests run with `python -B -m unittest discover -s tests -p "test_*.py" -v` in the Task 3 venv. Task 4 is delivered as the two-page proposal in `submission/`.
""",
    }
    for name,body in doc.items():
        (stage/"docs"/f"TASK3_{name}.md").write_text(body,encoding="utf-8",newline="\n")
