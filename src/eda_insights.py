"""Evidence-indexed insights for the owner review and Task 3 handoff."""
from __future__ import annotations

import pandas as pd


def evidence_register(tables, events, pairs, warning, overlap):
    sf=tables["sample_sufficiency"]
    overall=sf.loc[sf.scope.eq("overall")].iloc[0]
    last=sf.loc[sf.scope.eq("partition")&sf.value.eq("late_evaluation")].iloc[0]
    first=sf.loc[sf.scope.eq("partition")&sf.value.eq("early_development")].iloc[0]
    ul=events.loc[events.record_type.eq("UL_DEGRADATION")]
    spatial=tables["spatial_diagnostics"]
    berth=spatial.loc[spatial.record_type.eq("BERTH_STRATIFIED")&spatial.scope.eq("overall")].iloc[0]
    devices=spatial.loc[spatial.record_type.eq("BERTH_STRATIFIED")&spatial.scope.eq("device")]
    days=spatial.loc[spatial.record_type.eq("BERTH_STRATIFIED")&spatial.scope.eq("date")]
    fine=spatial.loc[spatial.record_type.eq("POOLED_SHARED_CONTEXT")&spatial.scope.eq("device_date_shift_x_band")].iloc[0]
    prepared=tables["temporal_structure"]
    auto=prepared.loc[prepared.record_type.eq("SUMMARY")&prepared.metric.eq("ul_mbps")].set_index("scale_s")
    similarities=tables["cross_kpi_relationships"]
    contemporaneous=similarities.loc[similarities.record_type.eq("SUMMARY")].set_index(["signal","outcome"])
    lead=warning.loc[warning.record_type.eq("OFFICIAL_HORIZON_LEAD")&warning.relative_or_lead_seconds.eq(10)].iloc[0]
    precursor=warning.loc[warning.record_type.eq("MATCHED_PRECURSOR_DIAGNOSTIC")].groupby("arm").trigger_by_minus_10.sum()
    lead_band=tables["healthy_control_comparisons"]
    cutoff=lead_band.loc[lead_band.record_type.eq("LEAD_BAND_SUMMARY")&lead_band.scope.eq("overall")
                         &lead_band.lead_band.eq("10–19 s")].set_index("metric")
    history=lead_band.loc[lead_band.record_type.eq("FIXED_CUTOFF_SUMMARY")].set_index(["metric","history_length_s"])
    categories=warning.loc[warning.record_type.eq("TAXONOMY_WARNING_OPPORTUNITY")].set_index("timing_category")
    records=[]
    def emit(question,finding,evidence,population,path,figure,method,limitations,alternatives,operation,task3,strength,evidence_type):
        records.append(dict(insight_id=f"EDA-{len(records)+1:02d}",question=question,finding=finding,numerical_evidence=evidence,
          population_and_denominator=population,supporting_artifact=path,visualization=figure,method=method,limitations=limitations,
          alternative_explanations=alternatives,operational_interpretation=operation,task3_implication=task3,
          evidence_strength=strength,evidence_type=evidence_type))
    emit("Có bao nhiêu giây hợp lệ?","Bản ghi nguồn và giây phân tích có đơn vị đếm khác nhau.",
         "329.524 dòng gốc, 984 dòng lặp nguyên văn, 328.540 session-second phân biệt.",
         "Toàn bộ measurements.csv.gz","outputs/task1/referential_integrity.csv","outputs/task1/figures/device_technology_coverage.png",
         "Đếm theo session_id và timestamp đã xác minh","Một thời điểm có thể thuộc hai phiên khác nhau.",
         "Nhiều phép đo cùng thời điểm có thể có payload khác nhau.","Giữ nguồn và gộp đúng khóa khi tính KPI.", "Purge theo phiên và thời gian thiết bị.","VERIFIED_DESCRIPTIVE","CONFIRMED_OBSERVATION")
    emit("Sai số nào ảnh hưởng đến KPI?","OWD âm là lỗi vật lý; nhóm UL lớn chưa rõ thang đo.",
         "24.827 OWD âm và 22.872 dòng UL >500 Mbps trong dữ liệu gốc.",
         "329.524 dòng gốc","outputs/task1/measurement_quality.csv","outputs/task1/figures/measurement_validity_by_technology.png",
         "Cờ vật lý và audit screen Task 1","500 Mbps là ngưỡng kiểm tra, không phải giới hạn vật lý.",
         "Lệch đồng hồ, mã hóa hoặc thay đổi cấu hình sinh dữ liệu.","Giữ RTT hợp lệ; thận trọng với UL cẩu bãi.","Không tự đổi đơn vị; kiểm tra miền áp dụng theo cohort.","VERIFIED_DESCRIPTIVE","CONFIRMED_OBSERVATION")
    emit("Thiết bị nào đạt ngưỡng quan sát?","Hai tổ hợp đạt cả hai ngưỡng thực nghiệm.",
         "Wi-Fi 6 cẩu bờ 99,864% UL và 40,0 ms P99.9; 5G SA cẩu bãi 99,979% và 45,0 ms, có điều kiện về UL.",
         "12 tổ hợp thiết bị × công nghệ","outputs/task2/feasibility_matrix.csv","outputs/task2/figures/feasibility_matrix.png",
         "Kết quả khóa Task 2 theo ngưỡng ứng viên","Mẫu tổng hợp, phụ thuộc theo phiên và thời gian mất quan sát.",
         "Lịch thử và vị trí khác nhau.","Dùng để ưu tiên thử nghiệm theo thiết bị.","Không diễn giải mô hình QoS như thẩm định an toàn.","VERIFIED_DESCRIPTIVE","CONFIRMED_OBSERVATION")
    emit("Thời gian sau khi phiên kết thúc ra sao?","Abort xác nhận có sự kiện ở cấp phiên.",
         f"{int(events.record_type.eq('DOCUMENTED_LINK_LOSS').sum())} abort 5G SA cẩu bờ, không có timestamp khởi phát đáng tin cậy.",
         f"{int(overall.sessions)} phiên phát triển của cohort","outputs/eda/failure_event_registry.csv","outputs/eda/figures/failure_duration_taxonomy.png",
         "Đọc trạng thái phiên và giữ mốc cuối quan sát","Không biết chính xác khoảng mất kết nối.",
         "Thiết bị ghi đo có thể dừng ngay khi mất liên lạc.","Theo dõi riêng dấu thời gian mất và khôi phục.","Không tự gán onset từ end_utc.","VERIFIED_DESCRIPTIVE","CONFIRMED_OBSERVATION")
    emit("Bao nhiêu đợt suy giảm?","Một đợt có thể chứa nhiều giây dưới ngưỡng.",
         f"{int(ul.observed_low_seconds.sum()):,} giây thấp thuộc {len(ul):,} đợt liên tiếp.",
         f"{int(overall.eligible_seconds):,} giây phát triển NR_SA cẩu bờ","outputs/eda/event_accounting.csv","outputs/eda/figures/failure_duration_taxonomy.png",
         "Gộp các giây liên tiếp UL <30; thử nối khoảng cách 2 và 5 giây","Biên phiên làm mất thông tin trước và sau đợt.",
         "Dao động quanh ngưỡng làm tăng số crossing.","Đếm đợt riêng khi thiết kế cảnh báo.","Báo cáo recall theo đợt nếu có thể.","VERIFIED_DESCRIPTIVE","CONFIRMED_OBSERVATION")
    emit("Mức phụ thuộc thời gian thế nào?","UL có tự tương quan tại lag ngắn.",
         f"Spearman trung vị theo trace tại 1 s = {auto.loc[1,'rank_autocorrelation']:.2f}, 10 s = {auto.loc[10,'rank_autocorrelation']:.2f}, 60 s = {auto.loc[60,'rank_autocorrelation']:.2f}.",
         "Phiên NR_SA cẩu bờ đủ cặp theo từng lag","outputs/eda/temporal_structure.csv","outputs/eda/figures/lagged_relationships.png",
         "Xếp hạng trong trace, không nối phiên.","Hệ số trung vị có thể che hiện tượng không dừng.",
         "Môi trường và tác vụ thay đổi theo phiên.","Phân tích theo cụm phiên/ngày.","Không chia ngẫu nhiên các dòng 1 Hz.","VERIFIED_DESCRIPTIVE","CONFIRMED_OBSERVATION")
    emit("Berth proxy có liên hệ không?","Tỷ lệ UL thấp cao hơn trong vùng lịch tàu ở từng thiết bị và từng ngày quan sát có hai phía.",
         f"{berth.ul_failure_pct_inside:.2f}% so với {berth.ul_failure_pct_outside:.2f}%; cùng chiều ở {int(devices.difference_inside_minus_outside_pp.gt(0).sum())}/{len(devices)} thiết bị và {int(days.difference_inside_minus_outside_pp.gt(0).sum())}/{len(days)} ngày; {int(fine.retained_strata)} strata chặt đủ hỗ trợ.",
         f"{int(berth.n_inside):,} giây trong và {int(berth.n_outside):,} giây ngoài","outputs/eda/spatial_diagnostics.csv","outputs/eda/figures/berth_context.png",
         "Lặp lại Task 2 và phân tầng thiết bị/ngày; giữ support chặt.","Không sẵn nhật ký tàu as-of, tải hoặc vật cản thực.",
         "Lịch thử, tác vụ, vùng cầu bến và tải mạng có thể cùng thay đổi.","Chọn điều kiện cần đo thêm trong pilot.","Giữ berth proxy ở vai trò giải thích hồi cứu.","SUPPORTED_ASSOCIATION","STATISTICAL_ASSOCIATION")
    emit("Các KPI đồng biến ra sao?","Tương quan đồng thời không đo khả năng cảnh báo.",
         f"Spearman median SINR–UL {contemporaneous.loc[('sinr_db','ul_mbps'),'rank_correlation']:.2f}; RTT–UL {contemporaneous.loc[('rtt_ms','ul_mbps'),'rank_correlation']:.2f}.",
         "Cặp giây hợp lệ trong từng trace","outputs/eda/cross_kpi_relationships.csv","outputs/eda/figures/lagged_relationships.png",
         "Spearman nội trace và lag từ quá khứ đến tương lai.","Phụ thuộc thời gian và điều kiện vận hành.",
         "Tải chung hoặc bước thay đổi chế độ.","Đồng bộ KPI phục vụ chẩn đoán.","Kiểm tra giá trị tăng thêm ở cutoff, giữ tập biến gọn.","SUPPORTED_ASSOCIATION","STATISTICAL_ASSOCIATION")
    emit("Signal trước 10 giây tách biệt đến đâu?","Phân tích cặp cho mức độ tách biệt tại các lead band.",
         f"{len(pairs)} cặp; chênh lệch trung vị UL {cutoff.loc['ul_mbps','paired_median_difference']:+.2f} Mbps và SINR {cutoff.loc['sinr_db','paired_median_difference']:+.2f} dB ở dải 10–19 s.",
         f"{len(pairs)} cặp cùng phiên ở {pairs.device_id.nunique()} thiết bị","outputs/eda/healthy_control_comparisons.csv",
         "outputs/eda/figures/healthy_control_effects.png","Ghép điều kiện ban đầu; block theo ngày cho bất định.",
         "Chỉ xét đợt sạch đủ lịch sử và có đối chứng.", "Cách chọn cửa sổ và chế độ nền có thể ảnh hưởng hiệu ứng.",
         "Không dùng một chỉ báo làm bảo đảm thời gian can thiệp.","Đánh giá theo cutoff và kiểm tra stability qua ngày/thiết bị.","EXPLORATORY_SIGNAL","STATISTICAL_ASSOCIATION")
    emit("Có đủ anchor và đợt độc lập?","Nhãn dương tập trung vào một phần nhỏ số đợt.",
         f"{int(overall.healthy_anchors):,} anchor khỏe, {int(overall.positive_anchors):,} dương, {int(overall.negative_anchors):,} âm, {int(overall.unresolved_anchors):,} chưa rõ. Dương quy về {int(overall.positive_distinct_episodes):,} đợt.",
         f"{int(overall.sessions)} phiên, {int(overall.devices)} thiết bị","outputs/eda/sample_sufficiency.csv","outputs/eda/figures/eligibility_funnel.png",
         "Cửa sổ 60 s và target +1…+10; ghi rõ censoring.",
         f"{overlap:,} giây trùng thời gian với phiên khác cùng thiết bị/công nghệ.",
         "Một đợt có thể tạo nhiều anchor liền nhau.","Không coi mỗi anchor là một sự cố độc lập.","Chia theo thời gian và kiểm tra overlap footprint.","VERIFIED_DESCRIPTIVE","CONFIRMED_OBSERVATION")
    emit("Có thể kiểm tra cảnh báo trước 10 giây?","Cơ hội đúng 10 giây tồn tại, khả năng phân biệt ở thời điểm đó còn hạn chế.",
         f"{int(lead.distinct_episodes)} đợt có anchor khỏe đúng +10 giây; trigger UL thử nghiệm báo trước ≥10 s ở {int(precursor['event'])}/{len(pairs)} cửa sổ sự kiện và {int(precursor['control'])}/{len(pairs)} đối chứng.",
         "Các đợt có dương quan sát và cặp đủ điều kiện","outputs/eda/warning_time_diagnostics.csv",
         "outputs/eda/figures/pre_failure_trajectories.png","Đếm lead thời gian thực và dấu hiệu hồi cứu không fit.",
         "Chưa có sequence cảnh báo, độ trễ can thiệp hoặc onset loss đáng tin cậy.",
         "Dao động bình thường cũng kích hoạt ngưỡng.","Cần thước đo false alarm và lead theo từng đợt.","Không dùng kết quả này làm bằng chứng hiệu năng.","INSUFFICIENT_EVIDENCE","UNSUPPORTED_INTERPRETATION")
    emit("Có thể chia theo thời gian?","Chia theo thời gian chạy được cho một đánh giá giới hạn.",
         f"Khối sớm {int(first.positive_distinct_episodes)} đợt dương; khối muộn {int(last.positive_distinct_episodes)} đợt trên {int(last.dates)} ngày.",
         "Cùng thiết bị, phân vùng theo nguyên phiên","outputs/eda/sample_sufficiency.csv","outputs/eda/figures/event_concentration.png",
         "Cutoff giữa ngày, loại phiên giao biên.",
         "Phạm vi ngày đánh giá hẹp, xác nhận độc lập còn thiếu.",
         "Thiết bị xuất hiện lặp qua các khối.","Chỉ nên xem là pilot hồi cứu.","Chốt quy trình trước khi triển khai.","INSUFFICIENT_EVIDENCE","UNRESOLVED_QUESTION")
    emit("Cửa sổ dài có giữ tín hiệu?","Mức tách biệt DL giảm khi lấy median lịch sử dài hơn.",
         f"Tại cùng cutoff -10 s, ΔDL {history.loc[('dl_mbps',10),'paired_median_difference']:+.2f} Mbps với 10 s và {history.loc[('dl_mbps',60),'paired_median_difference']:+.2f} Mbps với 60 s.",
         f"{len(pairs)} cặp cùng phiên", "outputs/eda/healthy_control_comparisons.csv","outputs/eda/figures/healthy_control_effects.png",
         "Giữ nguyên cutoff và cặp, thay độ dài tổng hợp 1–60 s.", "Độ dài tối ưu và hiệu năng ngoài cohort chưa biết.",
         "Median dài làm loãng thay đổi cục bộ hoặc phản ánh mức nền.", "Ưu tiên độ phân giải thời gian trong logging.",
         "Giữ một nhóm thang đo gọn để xác minh khi được phép.", "EXPLORATORY_SIGNAL","STATISTICAL_ASSOCIATION")
    sudden,gradual=(categories.loc[x] for x in ("abrupt_observed_step","gradual_observed_decline"))
    emit("Nhóm giảm dần có nhiều cơ hội cảnh báo hơn?","Điều kiện anchor khỏe làm thay đổi support theo hình thái.",
         f"Anchor khỏe đúng -10 s có ở {int(sudden.episodes_with_exact_10s_healthy_anchor)}/{int(sudden.distinct_episodes)} đợt đột ngột, và {int(gradual.episodes_with_exact_10s_healthy_anchor)}/{int(gradual.distinct_episodes)} đợt giảm dần.",
         "Các đợt theo hình thái UL", "outputs/eda/warning_time_diagnostics.csv","outputs/eda/figures/failure_duration_taxonomy.png",
         "Đếm footprint đủ điều kiện đúng lead 10 giây, không chấm cảnh báo.", "Cơ hội cấu trúc khác khả năng dự đoán.",
         "Giảm dần có thể làm UL dưới 40 trước cutoff, khiến query không còn khỏe.", "Đếm riêng các đợt không có cơ hội.",
         "Báo cáo khả năng cảnh báo có điều kiện và coverage theo hình thái.", "VERIFIED_DESCRIPTIVE","CONFIRMED_OBSERVATION")
    emit("Tàu có gây suy giảm vật lý?","Lịch tàu phù hợp như một giả thuyết cần kiểm tra.",
         f"Chênh trong–ngoài {berth.difference_inside_minus_outside_pp:.2f} điểm phần trăm; không có đo vật cản.",
         "Giây cẩu bờ có dữ liệu tọa độ","outputs/eda/spatial_diagnostics.csv","outputs/eda/figures/berth_context.png",
         "Đối chiếu thời gian UTC và span x theo Task 1.","Không đo hướng anten, mô hình tàu, tải hoặc công việc.",
         "Có thể do lịch tác vụ hoặc môi trường tàu/vật cản.","Đo trực tiếp điều kiện để kiểm chứng cơ chế.","Không đưa vào feature nếu thiếu nguồn as-of.","ENGINEERING_HYPOTHESIS","ENGINEERING_HYPOTHESIS")
    return pd.DataFrame(records)
