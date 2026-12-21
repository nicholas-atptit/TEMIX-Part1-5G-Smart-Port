# Task 3 — Final execution report

**PASS_WITH_WARNINGS**

Mô hình khóa là M2 (Logistic regression), nhóm đặc trưng full, hiệu chỉnh raw. Trong 14,407 anchor có nhãn của 49 phiên, AP đạt 0.300 so với 0.072 của M1. Tại ngưỡng đặt mục tiêu 5%, recall và FPR thực tế lần lượt 37.72% và 6.10%. M1 đạt recall 7.34% tại FPR thực tế 4.08%. Đánh giá chỉ phản ánh chiến dịch mô phỏng.

Từ 83,640 giây đã audit, có 74,628 anchor đủ lịch sử và 42,921 anchor có UL ≥40 Mbps liên tục 10 giây. Có 2,314 dương thuộc 316 đợt, 39,945 âm và 662 chưa xác định. 32 anchor dương có tương lai thiếu nhưng biến cố đã được đo. Kịch bản đầu mút phiên aborted bổ sung 0 dương.

Có 477 đợt giảm UL có giây khởi phát quan sát. 133 đợt có ít nhất một anchor hợp lệ trong 10 giây trước đó; theo quy kết first-hit (mỗi anchor chỉ tính một lần, cho đợt khởi phát đầu tiên), 103 đợt trong số đó có cơ hội được gán và 81 đợt có cơ hội báo đúng 10 giây. Mô hình phát hiện 50 đợt và báo đúng 10 giây cho 29 đợt (6.08%). 53 đợt có cơ hội nhưng bị bỏ sót. Lead trung vị là 10.0 giây trong các đợt được phát hiện.

CSV có 3,455 query duy nhất theo thứ tự gốc. 3,455 lịch sử qua kiểm tra; 0 query dùng fallback. Khoảng xác suất [0.00000017, 0.97434809]. Kết quả chấm trên query chính thức nằm ngoài bằng chứng đánh giá hiện có.

3,455 query thuộc phiên giấu thời điểm kết thúc. Kiểm tra ghép phiên và timestamp xác minh thời điểm bắt đầu, đủ 60 giây liên tiếp, đúng thiết bị và NR_SA. Đích tương lai ở query chính thức không quan sát được.

Nhật ký link loss ở cấp phiên chưa cung cấp giây bắt đầu đủ tin cậy. Mô hình ước lượng biến cố UL <30 Mbps quan sát được, là phần nhận diện được của target ghép. Đơn vị UL theo tài liệu vẫn cần xác minh độc lập. Mức báo đúng 10 giây xuất phát từ timestamp ghi đo. Khi vận hành, thu thập dữ liệu, tính điểm, truyền quyết định và phản ứng của cẩu đều tiêu tốn thời gian.

Submission contract and local inference replay are verified independently. [Prediction validation](../outputs/task3/prediction_validation.json) and [complete provenance manifest](../outputs/task3/artifact_manifest.csv).

## Owner reports

- [Executive PDF](../reports/TEMIX_TASK3_EXECUTIVE_SUMMARY.pdf)
- [Full PDF](../reports/TEMIX_TASK3_FULL_REPORT.pdf)
- [Offline HTML](../reports/TEMIX_TASK3_FULL_REPORT.html)

## Reproduce

```powershell
.\.venv-task3\Scripts\python.exe -B scripts/reproduce.py --task 3
```

Tests run with `python -B -m unittest discover -s tests -p "test_*.py" -v` in the Task 3 venv. Task 4 is delivered as the two-page proposal in `submission/`.
