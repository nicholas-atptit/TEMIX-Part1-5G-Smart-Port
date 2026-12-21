# Đánh giá thông tin dự báo

Có 63 cặp hồi cứu nguyên phiên, không chồng footprint ở cùng thiết bị và một cặp mỗi phiên. Event cần tiền sử sạch và đủ điều kiện tại t=-10. Đối chứng cần 60 giây không thấp, điều kiện khỏe tại t=-10 và tương lai quan sát không thấp đến +9 quanh pseudo-onset. Ghép cùng vị trí băng x, shift, serving và berth proxy của mức nền, với UL median đầu cửa sổ cách ≤15 Mbps. Kiểm tra lag 1–60 s đọc KPI tại t và UL tại t+lag, không sử dụng tương lai làm input.

Bootstrap cặp theo block hai ngày, cố định seed 20261210 và 1.000 lần lặp. Khoảng 95% mô tả cohort khi có ít nhất tám ngày, đủ draw và không suy biến. Tín hiệu ứng viên tại 10–19 s cần ít nhất 20 cặp, ba thiết bị, chênh vượt ngưỡng hiển thị, khoảng block không phủ 0 và cùng hướng ở ba thiết bị có ≥3 cặp. Đây là sàng lọc mô tả trong cohort. So sánh thêm median ở cutoff -10 với lịch sử 1, 5, 10, 20, 30, 60 giây.

Tín hiệu giảm UL gần onset không đủ để xác nhận ≥10 giây warning. Dấu hiệu giảm ≥5 Mbps trong 3 giây so với UL nền dùng đúng dữ liệu đã quan sát trong cửa sổ; nó cũng xuất hiện ở đối chứng. Không fit mô hình và không suy PR-AUC, khả năng nhận diện prospective hoặc thời gian can thiệp.

[Pre-failure](../outputs/eda/pre_failure_trajectories.csv) · [Đối chứng và cutoff](../outputs/eda/healthy_control_comparisons.csv) · [Thông tin biến](../outputs/eda/predictor_information_audit.csv) · [Warning](../outputs/eda/warning_time_diagnostics.csv)
