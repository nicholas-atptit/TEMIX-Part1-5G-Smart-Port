# Data readiness cho Task 3

**Dữ liệu phát triển sẵn sàng cho đánh giá theo thời gian.** Có 42.921 anchor khỏe, 2.314 dương quan sát, 39.945 âm đủ horizon và 662 chưa rõ. Dương quy về 316 đợt. Từ cửa sổ quan sát, loss cấp phiên không được tự gắn timestamp.

Kiểm tra phân vùng cắt tại UTC `2026-10-09 17:00:00+00:00` và `2026-10-11 17:00:00+00:00`. Giữ phiên nguyên, purge nếu giao biên. Cần khóa đánh giá anchor lẫn event, kiểm tra overlap device-time và lead. Thiết bị chung và ít ngày muộn giới hạn khả năng tổng quát hóa.

Giữ những KPI có ý nghĩa tại cutoff. Loại từ danh sách predictor những trường hậu nghiệm như abort, recovery, end và berth context thiếu nguồn as-of.

[Sample sufficiency](../outputs/eda/sample_sufficiency.csv) · [Đánh giá tín hiệu](../outputs/eda/predictor_information_audit.csv) · [Hồ sơ đầy đủ](../reports/TEMIX_EDA_FULL_REPORT.html)
