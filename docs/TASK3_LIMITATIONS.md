# Task 3 — Limitations and operational meaning

Nhật ký link loss ở cấp phiên chưa cung cấp giây bắt đầu đủ tin cậy. Mô hình ước lượng biến cố UL <30 Mbps quan sát được, là phần nhận diện được của target ghép. Đơn vị UL theo tài liệu vẫn cần xác minh độc lập. Mức báo đúng 10 giây xuất phát từ timestamp ghi đo. Khi vận hành, thu thập dữ liệu, tính điểm, truyền quyết định và phản ứng của cẩu đều tiêu tốn thời gian.

Có 477 đợt giảm UL có giây khởi phát quan sát. 133 đợt có ít nhất một anchor hợp lệ trong 10 giây trước đó; theo quy kết first-hit (mỗi anchor chỉ tính một lần, cho đợt khởi phát đầu tiên), 103 đợt trong số đó có cơ hội được gán và 81 đợt có cơ hội báo đúng 10 giây. Mô hình phát hiện 50 đợt và báo đúng 10 giây cho 29 đợt (6.08%). 53 đợt có cơ hội nhưng bị bỏ sót. Lead trung vị là 10.0 giây trong các đợt được phát hiện.

So sánh ngưỡng khóa cùng mục tiêu phản ánh đánh đổi ngoài tập fit. Mô hình được chọn sinh 253 cụm báo nhầm trên 4.00 giờ phiên có nhãn, tương đương 63.2 cụm mỗi giờ. Có 374 đợt thiếu cơ hội cảnh báo theo quy tắc healthy. 7 phiên ghi nhận link loss và 5 đợt UL thiếu giây khởi phát nằm ngoài mẫu số lead.

Operational FPR in the temporal block can differ from its validation target. Counts at exactly 10 s cover the benchmark's second-level measurements and exclude additional intervention latency. Healthy-link eligibility creates structural holes in event coverage. Pseudoreplication remains within calendar roles, and evidence from three development evaluation dates does not establish transportability. The model applies to NR_SA quay cranes in this campaign. It should be evaluated as a supplementary warning signal before any safety automation. Official future outcomes were unavailable during development and final inference.

[Warning records](../outputs/task3/warning_lead_time.csv), [event-level metrics](../outputs/task3/event_level_metrics.csv) and [robustness](../outputs/task3/robustness_results.csv).
