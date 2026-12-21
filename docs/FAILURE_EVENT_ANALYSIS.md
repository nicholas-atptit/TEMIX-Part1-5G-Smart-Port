# Phân tích đợt suy giảm

Cohort có 1.743 đợt UL <30 Mbps, gồm 13.852 giây thấp. Episode chính là một run liên tiếp trong trace cùng phiên. Không nối qua gap dữ liệu, phiên hoặc cờ loại. Nối tối đa 2 hoặc 5 giây quan sát trên ngưỡng chỉ là sensitivity. Cờ sustained là ≥5 giây thấp và persistent là ≥10 giây. Intermittent đếm ít nhất hai lần bắt đầu run trong 30 giây; ở biên thiếu theo dõi, số đếm là tối thiểu.

Onset UL là mẫu đầu tiên nhìn thấy dưới ngưỡng. Left/right censoring khiến thời lượng quan sát thành giới hạn dưới. Recovery cần ≥40 Mbps trong 10 giây liên tiếp trước run tiếp theo. Báo cáo thời điểm bắt đầu và thời điểm đủ 10 giây riêng. 26 phiên abort là sự kiện cấp phiên với thời gian phát sinh và thời lượng chưa rõ. Không điền dòng sau abort.

Đột ngột là bước UL ít nhất 10 Mbps từ mẫu trước ≥40. Giảm dần dùng chênh median 10 giây đầu và cuối của 60 giây lịch sử ≥8 Mbps khi cờ đột ngột vắng mặt. Radio giảm áp dụng mức 3 dB, còn RTT hoặc loss thay đổi dùng 10 ms hoặc 0,5 điểm phần trăm. Đây là quy tắc quan sát, không suy nguyên nhân.

[Registry](../outputs/eda/failure_event_registry.csv) · [Đếm sự kiện](../outputs/eda/event_accounting.csv) · [Taxonomy](../outputs/eda/failure_pattern_summary.csv)
