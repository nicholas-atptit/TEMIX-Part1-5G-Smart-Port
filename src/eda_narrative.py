"""Vietnamese owner-facing interpretation tied to the local evidence tables."""
from __future__ import annotations

import pandas as pd

from src.eda_figures import LABELS


def number(x, precision=0):
    if pd.isna(x):
        return "—"
    return f"{float(x):,.{precision}f}".replace(",","@").replace(".",",").replace("@",".")


def line(x):
    return ("paragraph",x)


def section(x):
    return ("section",x)


def table(head,rows):
    return ("table",head,list(rows))


def figure(path,caption):
    return ("figure",path,caption)


def chapter(x):
    return ("chapter",x)


def content(root,tables):
    inv=pd.read_csv(root/"outputs/task1/data_inventory.csv")
    decision=pd.read_csv(root/"outputs/task2/feasibility_matrix.csv")
    e=tables["failure_event_registry"]
    low=e.loc[e.record_type.eq("UL_DEGRADATION")]
    a=tables["sample_sufficiency"]
    overall=a.loc[a.scope.eq("overall")].iloc[0]
    split=a.loc[a.scope.eq("partition")].set_index("value")
    late=split.loc["late_evaluation"]
    shift=tables["spatial_diagnostics"]
    b=shift.loc[shift.record_type.eq("BERTH_STRATIFIED")&shift.scope.eq("overall")].iloc[0]
    fine=shift.loc[shift.record_type.eq("POOLED_SHARED_CONTEXT")&shift.scope.eq("device_date_shift_x_band")].iloc[0]
    coarse=shift.loc[shift.record_type.eq("POOLED_SHARED_CONTEXT")&shift.scope.eq("device_shift_x_band")].iloc[0]
    s=tables["healthy_control_comparisons"]
    pair=s.loc[s.record_type.eq("PAIR_MEMBERSHIP")]
    lead=s.loc[s.record_type.eq("LEAD_BAND_SUMMARY")&s.scope.eq("overall")]
    bio=lead.loc[lead.lead_band.eq("10–19 s")].set_index("metric")
    last=lead.loc[lead.lead_band.eq("1–4 s")].set_index("metric")
    warning=tables["warning_time_diagnostics"]
    lead10=warning.loc[warning.record_type.eq("OFFICIAL_HORIZON_LEAD")&warning.relative_or_lead_seconds.eq(10)].iloc[0]
    wp=warning.loc[warning.record_type.eq("MATCHED_PRECURSOR_DIAGNOSTIC")].groupby("arm").trigger_by_minus_10.sum()
    d=tables["distribution_summary"]
    strict=d.loc[d.scope.eq("development_overall")].set_index("metric")
    auto=tables["temporal_structure"]
    ul_auto=auto.loc[auto.record_type.eq("SUMMARY")&auto.metric.eq("ul_mbps")].set_index("scale_s")
    cors=tables["cross_kpi_relationships"]
    rho=cors.loc[cors.record_type.eq("SUMMARY")].set_index(["signal","outcome"])
    findings=tables["insight_register"]
    between=low.elapsed_since_prior_onset_s.dropna().median()
    waits=low.recovery_wait_s.dropna().median()
    recovery=low.recovery_state.value_counts()
    rules=tables["event_accounting"].loc[lambda x:x.record_type.eq("RULE_TOTALS")]
    cases=tables["event_accounting"].loc[lambda x:x.record_type.eq("REPRESENTATIVE_CASE")]
    audit=tables["predictor_information_audit"]
    support=audit.loc[audit.classification.eq("SUPPORTED_CANDIDATE_PREDICTOR"),"signal"].tolist()
    candidate_phrase=", ".join(LABELS.get(x,x) for x in support) or "không có KPI đáp ứng đồng thời điều kiện về độ lớn và tính nhất quán"
    history=s.loc[s.record_type.eq("FIXED_CUTOFF_SUMMARY")].set_index(["metric","history_length_s"])
    prevalence=[100*split.loc[k,"positive_anchors"]/(split.loc[k,"positive_anchors"]+split.loc[k,"negative_anchors"])
                for k in ("early_development","middle_calibration","late_evaluation")]
    rtt=decision.loc[(decision.device_type=="quay_crane")&(decision.tech=="WIFI6")].iloc[0]
    yard=decision.loc[(decision.device_type=="yard_crane")&(decision.tech=="NR_SA")].iloc[0]
    shared_case=decision.loc[(decision.device_type=="quay_crane")&(decision.tech=="NR_SA")].iloc[0]
    ls=low.timing_category.value_counts()
    needs={
        "devices.csv":"Danh mục thiết bị và nhóm chức năng cơ sở.",
        "requirements.csv":"Ngưỡng UL và RTT dùng đánh giá; không phải telemetry.",
        "sites.csv":"Vị trí 2 macro và 8 AP; không suy ra AP phục vụ từ khoảng cách.",
        "sessions.csv":"Phiên 10 phút theo dự kiến; start/end và trạng thái thử nghiệm.",
        "measurements.csv.gz":"Dữ liệu probe 1 Hz, khóa ứng viên session_id và timestamp.",
        "ship_calls.csv":"Thời gian UTC, đoạn cầu bến, chiều dài tàu và chiều cao trên mặt nước.",
        "pqos_queries.csv":"Danh sách anchor khỏe để chấm dự đoán Task 3.",
        "pqos_history.csv.gz":"60 dòng KPI trước và tại mỗi query, tách khỏi EDA.",
    }
    outcome_names={"PASS":"Đạt","FAIL":"Trượt"}
    tech_names={"LTE":"LTE","NR_NSA":"5G NSA","NR_SA":"5G SA","WIFI6":"Wi-Fi 6"}
    dev_names={"agv":"AGV","yard_crane":"Cẩu bãi","quay_crane":"Cẩu bờ"}
    figure_notes={
        "data_lineage":"Hình 1. Quan hệ 8 tệp gốc, khóa nối và nhánh held-out. Các AP có tọa độ nhưng nhãn AP của mẫu Wi-Fi 6 không phân biệt từng AP.",
        "coverage":"Hình 2. Mật độ giây quan sát trên 12 thiết bị và 4 công nghệ. Chênh lệch màu cho thấy mức phân bổ phép đo, không phải hiệu năng.",
        "quality":"Hình 3. Cờ chất lượng theo tỷ lệ dòng gốc của từng công nghệ. OWD âm là lỗi vật lý; UL lớn là nghi vấn đơn vị và tọa độ gốc là cờ kiểm tra.",
        "distributions":"Hình 4. Phân phối KPI cho 83.640 giây phát triển 5G SA cẩu bờ (n hợp lệ trên từng ô). Vạch đứt là 30 Mbps và 50 ms; trục RTT/OWD dùng log.",
        "lag":"Hình 5. Spearman trung vị theo trace cho KPI tại t và UL tại t+lag. Nhiều cặp nguyên giây dùng chung trạng thái; biểu đồ không đo hiệu năng dự báo.",
        "feas":"Hình 6. Hai ô đạt đồng thời các ngưỡng quan sát. Kết luận cẩu bãi 5G SA có điều kiện về UL. Màu không xác nhận vận hành an toàn.",
        "rtt":"Hình 7. Tỷ lệ vượt RTT theo mức latency. Vạch đứng là trần RTT, vạch ngang là xác suất vượt tối đa. Đây là dữ liệu quan sát, chưa tính phần sau abort.",
        "cases":"Hình 8. Hai trace từ dữ liệu tổng hợp gốc, chọn theo thời lượng gần trung vị và dài nhất trong các đợt đủ 60 giây tiền sử và không bị cắt ở phía cuối. Vùng tô là các giây thấp.",
        "duration":f"Hình 9. Thời lượng quan sát và hình thái của {number(len(low))} đợt UL dưới 30 Mbps. Thời lượng ở biên phiên là giá trị tối thiểu.",
        "concentration":f"Hình 10. Số đợt theo bốn cẩu và 10 ngày. Mật độ phụ thuộc cả lịch thử lẫn điều kiện; tổng {number(len(low))} đợt là số quan sát, không phải số sự cố độc lập.",
        "berth":"Hình 11. Phân tách UL dưới 30 Mbps theo thiết bị và berth proxy. Vị trí gốc không đáng tin được giữ ngoài so sánh không gian.",
        "pre":f"Hình 12. Trung vị và IQR của {len(pair)} cặp cùng phiên. Đường chấm là t=-10 s. Sự khác biệt cuối cửa sổ gần onset có ít thời gian can thiệp.",
        "effects":f"Hình 13. Chênh lệch trung vị theo dải lead của {len(pair)} cặp. Màu tỷ lệ với ngưỡng hiển thị riêng cho mỗi KPI; đọc số có đơn vị trong ô.",
        "funnel":"Hình 14. Funnel 83.640 giây phát triển. Ba nhánh dương, âm và chưa rõ cộng về số anchor khỏe. Số anchor chồng lấp và lớn hơn số đợt.",
    }
    figpaths={key:"outputs/eda/figures/"+name+".png" for key,name in {
       "data_lineage":"data_lineage","distributions":"kpi_distributions","lag":"lagged_relationships",
       "cases":"representative_trajectories","duration":"failure_duration_taxonomy","concentration":"event_concentration",
       "berth":"berth_context","pre":"pre_failure_trajectories","effects":"healthy_control_effects","funnel":"eligibility_funnel"}.items()}
    figpaths.update(coverage="outputs/task1/figures/device_technology_coverage.png",
      quality="outputs/task1/figures/measurement_validity_by_technology.png",
      feas="outputs/task2/figures/feasibility_matrix.png",rtt="outputs/task2/figures/rtt_tail_ccdf.png")
    def panel(key):
        return figure(figpaths[key],figure_notes[key])
    front=[
        line("Báo cáo cho chủ dự án TEMIX | Chiến dịch tổng hợp 5G smart port | Dữ liệu phát triển, không có huấn luyện mô hình."),
        line("Kết luận đọc nhanh. Có cấu trúc thời gian và các dấu hiệu liên quan đến suy giảm UL, nhưng tín hiệu chủ yếu rõ hơn khi đã gần onset. Đơn vị UL cẩu bãi, timestamp mất link và tính độc lập của sự kiện vẫn là giới hạn chính."),
    ]
    full=[*front,
        chapter("1. Hiểu bộ dữ liệu"),
        line("Bối cảnh là cảng container giả lập, nơi cẩu bờ truyền video lên uplink và cần độ trễ thấp cho điều khiển, cẩu bãi làm việc sau cầu bến, và AGV di chuyển giữa các vùng. Hướng dẫn mô tả chiến dịch 14 ngày, 12 thiết bị, bốn công nghệ LTE, 5G NSA, 5G SA và Wi-Fi 6, cùng phiên thử danh nghĩa 10 phút. Các quan sát cách nhau 1 giây trong cửa sổ đo xác nhận. Không có nhật ký về tải mạng hoặc lý do phân bổ phiên."),
        table(["Tệp","Số dòng","Vai trò"],[(r.filename.split("/")[-1],number(r.row_count),needs[r.filename.split("/")[-1]]) for r in inv.itertuples()]),
        panel("data_lineage"),
        section("Biến và đơn vị"),
        table(["Biến","Đại lượng và cách đọc"],[
            ("UL, DL (Mbps)","Tốc độ truyền từ thiết bị lên mạng hoặc từ mạng xuống thiết bị. UL liên quan trực tiếp luồng camera đi ra từ cẩu."),
            ("RTT, OWD (ms)","Thời gian khứ hồi của phép đo và thời gian một chiều uplink. RTT không phải thời gian ứng dụng thực thi lệnh. OWD âm vô hiệu."),
            ("RSRP (dBm), SINR (dB)","Công suất tín hiệu tham chiếu và tỷ số tín hiệu trên nhiễu cộng giao thoa. Giá trị Wi-Fi gắn nhãn RSRP chưa có đặc tả tương đương."),
            ("Packet loss (%)","Tỷ lệ gói mất theo phép đo nguồn. Zero UL và packet loss có ý nghĩa khác với một phiên bị abort."),
            ("x_m, y_m, serving","Tọa độ phẳng theo mét, mép cầu bến y=0, phía biển y<0 theo brief. serving là nhãn cell hoặc AP. Không đồng nhất với vị trí thiết bị."),
            ("Thời gian và status","Measurement/session là UTC+7. Ship call có UTC rõ. Query/history lệch khớp cấu trúc với giả định UTC+7 của audit. completed/aborted/held_out tách riêng."),
        ]),
        line("Workbook TEMIX_DATA_DICTIONARY.xlsx ghi toàn bộ trường gốc, kiểu dữ liệu, đơn vị, ý nghĩa, khóa, số null và một số cờ phân tích. Nguồn yêu cầu là README ứng viên, PRIMER và requirements.csv. Thẩm định hiện trường cần dữ liệu vận hành thực."),
        chapter("2. Chất lượng và độ tin cậy"),
        line("Task 1 xác minh 329.524 dòng measurements, 984 bản sao thừa và 328.540 session-second phân biệt. Không có khóa xung đột trong measurement. Sau gộp đúng khóa, các cửa sổ recorded đã xác minh có đủ giây. Có 538 phiên completed, 35 aborted và 267 held-out trong roster. Khoảng 15.260 giây danh nghĩa sau abort không quan sát được, tách khỏi missing trong cửa sổ recorded."),
        line("24.827 dòng OWD âm không thể biểu diễn thời gian đi thực tế. Sai lệch đồng hồ hoặc cách mã hóa là giả thuyết. 22.872 dòng UL trên màn chắn 500 Mbps thuộc chế độ độ lớn bất thường; 500 chỉ là audit screen. Giữ số theo nguồn, sử dụng cờ strict, nhấn mạnh ảnh hưởng tới cẩu bãi trong Task 2. Kết quả RTT hợp lệ và UL thấp thật được giữ."),
        line("Có 7.538 dòng session-second cùng device-time qua nhiều phiên và 4.396 cùng công nghệ. Payload có thể khác, vì vậy không xóa như bản sao. Trong cohort 5G SA cẩu bờ, 2.862 giây có trùng device-time cùng công nghệ qua phiên. Khi ghép cửa sổ, chính cặp và mọi khoảng thời gian cùng thiết bị đều không được chồng lấp. Tọa độ (0,0) chỉ bị loại khỏi ngữ cảnh không gian."),
        panel("quality"),
        panel("coverage"),
        line("Phép đo có thể tin cậy cho mô tả khi đã xác minh giá trị và cửa sổ. RSRP Wi-Fi, AP cụ thể, thang đo UL bất thường, thời điểm loss và phần sau abort cần diễn giải có điều kiện hoặc giữ chưa rõ. Query và history held-out không dùng để chọn tín hiệu, phương pháp, ngưỡng hay đối chứng. Các tệp được kiểm tra hash để bảo toàn nguồn."),
        chapter("3. Phân phối, độ biến thiên và liên hệ KPI"),
        line("Bảng dưới là cohort phát triển 5G SA cẩu bờ, không gộp history của query. Bảng bằng chứng còn tách theo thiết bị, ngày, phiên, status, shift, berth và mọi tổ hợp công nghệ. Peak histogram là dấu hiệu mô tả, chưa xác định số chế độ sinh dữ liệu."),
        table(["KPI","N hợp lệ","P25 / trung vị / P75","P99","Zero"],
              [(LABELS[k],number(v.eligible),f"{number(v.p25,2)} / {number(v['median'],2)} / {number(v.p75,2)} {v.units}",number(v.p99,2),number(v.zero_count)) for k,v in strict.iterrows()]),
        panel("distributions"),
        line(f"Spearman UL nội trace có trung vị {number(ul_auto.loc[1,'rank_autocorrelation'],2)} tại 1 s, {number(ul_auto.loc[10,'rank_autocorrelation'],2)} tại 10 s và {number(ul_auto.loc[60,'rank_autocorrelation'],2)} tại 60 s. Pooled row counts không thể thay cho phiên độc lập. Bảng temporal_structure lưu thay đổi tuyệt đối, rolling variability và chênh phần đầu/cuối trace ở thang 1, 5, 10, 20, 30 và 60 s. Phần đầu và cuối rất khác ở một số phiên dù chỉ số trọng tâm có thể nhỏ."),
        line(f"Spearman đồng thời SINR–UL {number(rho.loc[('sinr_db','ul_mbps'),'rank_correlation'],2)}, RSRP–UL {number(rho.loc[('rsrp_dbm','ul_mbps'),'rank_correlation'],2)}, RTT–UL {number(rho.loc[('rtt_ms','ul_mbps'),'rank_correlation'],2)} và packet loss–UL {number(rho.loc[('pkt_loss_pct','ul_mbps'),'rank_correlation'],2)} là hệ số trung vị theo trace. Tải, lịch thử và vị trí có thể tác động đồng thời. Kiểm tra lag chỉ so KPI tại t với UL ở t+lag, không đưa thông tin tương lai vào input."),
        panel("lag"),
        chapter("4. Khả thi kết nối theo Task 2"),
        line(f"Quan sát thấy Wi-Fi 6 cẩu bờ đạt {number(rtt.ul_observed_pct,3)}% UL và P99.9 RTT {number(rtt.rtt_observed_ms,1)} ms. 5G SA cẩu bãi đạt {number(yard.ul_observed_pct,3)}% và {number(yard.rtt_observed_ms,1)} ms trên phần UL hợp lệ, khoảng UL trên thời gian danh nghĩa {number(yard.ul_scheduled_worst_pct,3)}–{number(yard.ul_scheduled_best_pct,3)}%. Mọi cấu hình AGV trượt RTT P99.99 30 ms. Chênh lệch quan sát không chứng minh chưa cần hoặc luôn cần 5G."),
        table(["Thiết bị / công nghệ","UL (%)","RTT yêu cầu (ms)","Kết quả quan sát","Abort / phiên"],
            [(f"{dev_names[r.device_type]} / {tech_names[r.tech]}",number(r.ul_observed_pct,3),number(r.rtt_observed_ms,1),
              f"{outcome_names[r.ul_empirical]} UL / {outcome_names[r.rtt_empirical]} RTT"+(" *" if r.unresolved_ul_magnitude_rows else ""),
              f"{r.recorded_abort_sessions}/{r.sessions}") for r in decision.itertuples()]),
        line("* UL cẩu bãi có điều kiện về độ lớn chưa giải quyết. Thống kê thực nghiệm tách khỏi statistical assurance, thiếu cho cả 12 ô. Ưu tiên thử Wi-Fi 6 cho cẩu bờ, 5G SA cẩu bãi sau kiểm tra UL, và điều khiển AGV an toàn tại chỗ trong khi thử lại đường truyền."),
        panel("feas"),
        panel("rtt"),
        figure("outputs/task2/figures/uplink_distributions.png","Hình 7b. Phân phối UL theo nhãn gốc và ngưỡng từng nhóm. Hai vùng độ lớn ở cẩu bãi thể hiện lý do giữ phân tích strict và as-recorded riêng."),
        line(f"Ở 5G SA cẩu bờ, UL thay đổi {number(shared_case.ul_observed_pct,3)}% (A) → {number(shared_case.ul_b_boundary_pct,3)}% (B thêm cơ hội lỗi ở ranh giới) → {number(shared_case.ul_c_nominal_abort_pct,3)}% (C giả định phần danh nghĩa sau abort là lỗi). B và C là sensitivity, không định vị onset hoặc thời lượng loss. Task 2 có 5 cặp fine support có điều kiện, 12 cặp thiếu dữ liệu và 1 cặp không có support. P99.99 AGV chỉ có 1,26–3,84 quan sát upper tail theo kỳ vọng danh nghĩa."),
        chapter("5. Hiểu đợt suy giảm của 5G SA cẩu bờ"),
        line(f"Có {number(low.observed_low_seconds.sum())} giây UL <30 Mbps trong {number(len(low))} đợt liên tiếp. Một đợt bắt đầu ở giây thấp đầu tiên được thấy. Khoảng cách trung vị giữa onset quan sát liên tiếp trong cùng trace là {number(between,1)} s. Có {number(low.left_censored.eq(True).sum())} đợt bị cắt ở biên trái và {number(low.right_censored.eq(True).sum())} ở biên phải. Các khoảng này không được bù bằng giây giả."),
        table(["Khoảng cách tối đa được nối","Số đợt","Số đợt ≥5 giây thấp"],[(f"{int(r.merge_gap_seconds)} giây quan sát",number(r.episode_count),number(r.sustained_episode_count)) for r in rules.itertuples()]),
        line(f"Recovery cần 10 giây liên tiếp UL ≥40 trước khi gặp lần thấp tiếp theo trong trace. Quan sát được {number(recovery.get('OBSERVED',0))} đợt phục hồi theo định nghĩa này, với trung vị {number(waits,1)} s tới giây khỏe đầu tiên. {number(recovery.get('RE_DEGRADATION_BEFORE_CONFIRMED_RECOVERY',0))} đợt lại giảm trước recovery xác nhận và {number(recovery.get('CENSORED_AT_TRACE_END',0))} đợt chưa rõ khi hết trace. 26 abort của cohort có mốc biên phiên và mẫu cuối, không suy ra thời điểm hoặc thời lượng mất link."),
        panel("duration"),
        line(f"Phân loại: {number(ls.get('abrupt_observed_step',0))} bước giảm đột ngột từ mức ≥40 tới dưới 30, {number(ls.get('gradual_observed_decline',0))} giảm dần theo độ đổi median đầu–cuối, {number(ls.get('ambiguous_pattern',0))} mơ hồ và {number(ls.get('insufficient_pre_history',0))} thiếu tiền sử. Cờ persistent, intermittent, radio và latency/loss có thể cùng xuất hiện. Đây là hình thái đo được, chưa xác định nguyên nhân mạng."),
        panel("cases"),
        line("Mỗi ví dụ có event ID và source_row trong event registry. Hình minh họa hai mức thời lượng bằng quy tắc chọn tái lập. Phân bố toàn bộ đợt và bảng nồng độ theo thiết bị/ngày là cơ sở kết luận."),
        panel("concentration"),
        panel("berth"),
        line(f"UL <30 nằm ở {number(b.ul_failure_pct_inside,2)}% trên {number(b.n_inside)} giây trong berth proxy và {number(b.ul_failure_pct_outside,2)}% trên {number(b.n_outside)} giây ngoài. Dấu chênh hiện diện ở cả bốn thiết bị và cả 10 ngày. Support chặt theo thiết bị–ngày–shift–x còn {number(fine.retained_strata)} strata. Bỏ ngày khỏi khóa, có {number(coarse.retained_strata)} strata hỗ trợ và chênh chuẩn hóa {number(coarse.difference_inside_minus_outside_pp,2)} điểm phần trăm. Các băng x trong hình gắn chặt với danh tính cẩu. Lịch tàu là proxy, chưa chứng minh che khuất hoặc tắc nghẽn."),
        chapter("6. Điều gì xảy ra trước suy giảm?"),
        line(f"Chọn {len(pair)} cặp event–control, tối đa một cặp mỗi phiên, không chồng khoảng thời gian của cùng thiết bị. Các đợt có 60 giây trước onset không có UL <30 và thỏa lịch sử/điều kiện khỏe ở t=-10. Ghép đối chứng trong phiên với vùng, băng x, shift, berth proxy, serving lúc đầu và UL nền cách không quá 15 Mbps. Đối chứng cũng đạt điều kiện ở t=-10 và không có UL thấp trong cửa sổ kiểm tra. Điều này ưu tiên những lần suy giảm riêng biệt trong phiên có đối chứng nên không bao phủ mọi failure mode."),
        panel("pre"),
        panel("effects"),
        table(["KPI","10–19 s Δ","1–4 s Δ","95% block interval tại 10–19 s"],
            [(LABELS.get(k,k),number(v.paired_median_difference,2),number(last.loc[k,"paired_median_difference"],2),
              f"{number(v.paired_lower_95,2)} đến {number(v.paired_upper_95,2)}") for k,v in bio.iterrows()]),
        line(f"UL chênh {number(bio.loc['ul_mbps','paired_median_difference'],2)} Mbps ở dải 10–19 s và {number(last.loc['ul_mbps','paired_median_difference'],2)} Mbps ở 1–4 s. Các dải cuối có thể phản ánh chính quá trình tiến tới onset; cảnh báo tại đó thường trễ với yêu cầu 10 giây. DL, RSRP, SINR, RTT, packet loss và biến động UL được so theo cùng mẫu. Serving-cell changes và thay đổi vị trí ít có bằng chứng tách biệt ở cohort này, và không được gọi là lỗi handover."),
        line("Cửa sổ, cutoff, n theo thiết bị/ngày và block interval có trong CSV. Block hai ngày giữ cặp nguyên vẹn, chỉ phản ánh dao động trong cohort này. IQR mô tả biến thiên cặp. Kết quả không phải PR-AUC hoặc recall."),
        chapter("7. Khả năng dự báo và độ đủ của dữ liệu"),
        panel("funnel"),
        line(f"Từ {number(overall.eligible_seconds)} giây, có {number(overall.valid_60s_histories)} lịch sử đủ và {number(overall.healthy_anchors)} anchor khỏe. {number(overall.full_observed_future_windows)} anchor có đủ 10 giây tương lai. Có {number(overall.positive_anchors)} dương quan sát và {number(overall.negative_anchors)} âm xác nhận; {number(overall.unresolved_anchors)} chưa rõ. {number(overall.positive_partial_future_windows)} dương có UL thấp đã quan sát mặc dù thiếu phần cuối horizon. Độ nhạy đánh dấu abort tại biên không tạo thêm dương từ nhóm khỏe chưa rõ."),
        table(["Khối thời gian","Phiên / ngày","Anchor dương / âm","Đợt dương phân biệt"],
            [(title,f"{int(split.loc[k,'sessions'])} / {int(split.loc[k,'dates'])}",
              f"{number(split.loc[k,'positive_anchors'])} / {number(split.loc[k,'negative_anchors'])}",
              number(split.loc[k,'positive_distinct_episodes'])) for k,title in
              [("early_development","Đầu kỳ"),("middle_calibration","Giữa kỳ"),("late_evaluation","Cuối kỳ")]]),
        line(f"Anchor dương quy về {number(overall.positive_distinct_episodes)} đợt trên {number(overall.positive_sessions)} phiên. Có {number(overall.adjacent_anchor_pairs_overlapping_70s_footprint)} cặp anchor là hàng xóm trong cùng trace có footprint chồng lấp. Khối cuối có {number(late.dates)} ngày nên có thể kiểm tra quy trình theo thời gian, nhưng khoảng bất định cho hiệu năng hiếm sẽ rộng. Thiết bị lặp giữa các khối nên đây là đánh giá trên cohort đã thấy thiết bị."),
        line(f"Tỷ lệ dương trong anchor đã xác định nhãn ở đầu, giữa và cuối kỳ lần lượt là {number(prevalence[0],2)}%, {number(prevalence[1],2)}% và {number(prevalence[2],2)}%. Biến động nội bộ này có thể phản ánh lịch phiên và độ đủ lịch sử khác nhau. Không sử dụng dữ liệu holdout để ước tính dịch chuyển."),
        line(f"Chỉ có {number(lead10.distinct_episodes)} đợt với anchor khỏe đúng 10 s trước UL thấp quan sát. Dấu hiệu giảm UL thử nghiệm (≥5 Mbps so với mức nền, giữ 3 s) kích ở {int(wp['event'])}/{len(pair)} cửa sổ event và {int(wp['control'])}/{len(pair)} đối chứng trước hoặc đúng -10 s. Đây là chứng cứ chống việc dùng dấu hiệu đơn lẻ như cảnh báo. Các failure mode abrupt, history thiếu và loss chỉ ghi cấp phiên đặc biệt khó đánh giá lead."),
        line(f"Dữ liệu có thông tin ngắn hạn liên quan đến KPI và trạng thái hiện tại. Ở dải 10–19 s, kết quả sàng lọc mô tả là {candidate_phrase}. Bảng độ nhạy theo cửa sổ 1, 5, 10, 20, 30, 60 s khóa cutoff ở -10. Nó tách thông tin thực sự đã quan sát khi đó khỏi diễn biến xuất hiện sau cutoff."),
        line(f"Tại cutoff -10 s, chênh median DL với lịch sử 10 giây là {number(history.loc[('dl_mbps',10),'paired_median_difference'],2)} Mbps, còn lịch sử 60 giây là {number(history.loc[('dl_mbps',60),'paired_median_difference'],2)} Mbps. UL tương ứng {number(history.loc[('ul_mbps',10),'paired_median_difference'],2)} và {number(history.loc[('ul_mbps',60),'paired_median_difference'],2)} Mbps. Tổng hợp dài có thể che mất thay đổi ngắn. Kết quả chưa quyết định độ dài feature cho Task 3."),
        chapter("8. Insight ưu tiên và ý nghĩa kỹ thuật"),
    ]
    for row in findings.itertuples():
        full.extend([section(f"{row.insight_id} · {row.question}"),
            line(f"{row.finding} {row.numerical_evidence} Quần thể/đơn vị: {row.population_and_denominator}. Mức chứng cứ: {row.evidence_strength}."),
            line(f"Diễn giải: {row.operational_interpretation} Giải thích khác: {row.alternative_explanations} Giới hạn: {row.limitations} Hàm ý Task 3: {row.task3_implication}"),
            line(f"Bằng chứng: {row.supporting_artifact}. Hình: {row.visualization}.")])
    full.extend([
        chapter("9. Data readiness cho Task 3"),
        line("Cơ sở dữ liệu đủ cho một bài đánh giá hồi cứu có phạm vi hẹp. Giữ target chính thức: 60 s lịch sử gồm timestamp anchor; 10 s cuối ≥40 Mbps; dự báo có UL <30 Mbps trong +1…+10 hoặc mất link. Nếu có low quan sát thì dương ngay cả khi horizon bị cắt; nếu thiếu evidence và chưa thấy sự kiện thì chưa rõ. Chính sách mất link theo mốc hành chính là giả định cần tách riêng."),
        table(["Nhóm tín hiệu","Hàm ý"],
          [("UL mức hiện tại, biến động và xu thế quá khứ","Giữ làm ứng viên thăm dò hợp lý, tránh nhiều lag kề nhau vì phụ thuộc và dư thừa."),
           ("SINR/RSRP, DL, RTT, packet loss","Kiểm tra giá trị tăng thêm trên các cutoff đã khóa, dấu hiệu có thể chưa ổn định giữa thiết bị, ngày và loại đợt."),
           ("Vị trí và cell/mobility proxy","Có thể quan sát nếu telemetry cung cấp; phân biệt proxy và dấu thay đổi phục vụ với handover được xác nhận."),
           ("Lịch tàu, session status, thời lượng đến end, recovery","Berth proxy thiếu nguồn as-of. Các trạng thái hồi cứu còn lại là nhãn hoặc thông tin tương lai."),
           ("Dữ liệu và đánh giá","Chia theo nguyên phiên, purge footprint và kiểm tra cùng device-time. Báo cáo cả cảnh báo sự kiện, false alarm và lead ≥10 s."),
           ("Rủi ro cần lưu ý","Đo trực tiếp onset loss, kiểm tra query-time availability, thiết kế split và operating point, và ghi nhận giới hạn về quyền xử lý dữ liệu."),
          ]),
        line("Chênh lệch sớm/giữa/muộn trong tỷ lệ dương hoặc điều kiện vận hành chỉ là bằng chứng dịch chuyển nội bộ. Không dùng held-out để chọn đặc trưng hay phương pháp. Không có ground truth về thao tác, mạng triển khai thật hoặc thời gian thực thi can thiệp."),
        chapter("10. Kết luận"),
        line("Bộ dữ liệu cho thấy các đợt UL suy giảm phân biệt, cấu trúc phụ thuộc và liên hệ rõ với berth proxy. Chất lượng và hỗ trợ so sánh đã được khoanh vùng. Phân tích trước onset giúp tìm những dấu hiệu nên kiểm tra tiếp và xác định những dấu hiệu cùng xuất hiện trong cửa sổ khỏe."),
        line("Mức sẵn sàng của lớp EDA là sẵn sàng có điều kiện cho Task 3. Tại thời điểm EDA (10/12/2026), chưa chọn kiến trúc, chưa fit mô hình và chưa chấm held-out; Task 3 sau đó đặc tả riêng cách ghi nhận loss và đánh giá cảnh báo ≥10 s."),
    ])
    executive=[
        line("Bản đọc nhanh cho chủ dự án TEMIX | Dữ liệu tổng hợp 5G smart port"),
        chapter("1. Kết luận chính"),
        line("Task 1 và Task 2 cung cấp nền dữ liệu đã kiểm tra. Kết quả khả thi quan sát ưu tiên Wi-Fi 6 cho cẩu bờ, 5G SA cẩu bãi sau kiểm tra UL, và giữ điều khiển thời gian tới hạn của AGV tại chỗ. Không ô nào đạt statistical assurance theo dữ liệu hiện tại."),
        table(["Hạng mục","Bằng chứng","Ý nghĩa"],
            [("Nguồn", "329.524 dòng đo, 984 trùng nguyên văn", "Dùng session-second thay cho dòng thô."),
             ("Quality","24.827 OWD âm, 22.872 UL bị screen","OWD âm vô hiệu; thang UL cẩu bãi chưa xác minh."),
             ("Cohort",f"{number(overall.eligible_seconds)} giây, {int(overall.sessions)} phiên và 4 cẩu","Chỉ NR_SA cẩu bờ, held-out tách riêng."),
             ("Suy giảm",f"{number(len(low))} đợt UL thấp và 26 abort","Onset loss chưa rõ; không gộp đợt UL với abort."),
             ("Berth proxy",f"{number(b.ul_failure_pct_inside,2)}% trong và {number(b.ul_failure_pct_outside,2)}% ngoài","Liên hệ mô tả, không xác nhận nguyên nhân.")]),
        panel("funnel"),
        ("page",),
        chapter("2. Dữ liệu có hứa hẹn cho cảnh báo sớm?"),
        line(f"Đủ {number(overall.healthy_anchors)} anchor khỏe, nhưng {number(overall.positive_anchors)} dương chỉ phân bố trên {number(overall.positive_distinct_episodes)} đợt. Số anchor trùng footprint lớn. Cohort có thể chia nguyên phiên theo thời gian, với {int(late.dates)} ngày ở khối muộn; quy mô đánh giá nhỏ cho sự kiện hiếm."),
        line(f"Có {int(lead10.distinct_episodes)} đợt có anchor hợp lệ đúng 10 giây trước quan sát UL thấp. Chỉ báo UL đơn giản kích sớm trong {int(wp['event'])}/{len(pair)} cửa sổ trước suy giảm và {int(wp['control'])}/{len(pair)} cửa sổ khỏe. Các khác biệt gần onset không bảo đảm còn thời gian can thiệp."),
        panel("pre"),
        line("Điểm cần đặc tả cho Task 3: chính sách loss/censoring, dữ liệu as-of, phân vùng theo thời gian và cách đo false alarm/lead theo đợt. EDA không huấn luyện mô hình."),
    ]
    return full,executive
