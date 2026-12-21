# Task 3 — Model selection and interpretation

M2 đạt AP forward trung bình 0.529 với 278 biến. Họ có AP forward toàn biến cao nhất là M2 (0.529). Quy tắc chọn yêu cầu AP, recall và tỷ lệ đúng 10 giây nằm trong biên đã định rồi xét độ đơn giản, Brier và ổn định. AP cao nhất trong khối cuối là M4 (0.352). Mô hình đã được khóa trước lần đọc query trong pipeline.

The anchor baseline uses training prevalence. M1 is a fixed sigmoid score based on the current UL margin to 30, the trailing 10-second UL slope and recent DL deterioration. M2 is L2 logistic regression, including a balanced-weight experiment. M3 and M4 are regularized, single-threaded LightGBM and XGBoost with early-stopped inner chronological rounds. Each family uses the same observed labels and outer folds.

Candidate ranking uses forward-day macro AP and margins in recall and timely detection. More complex alternatives remain in the benchmark and were not eligible for selection from the temporal block. The score-to-probability transform was chosen on the operating day after fit on the preceding calibration day. Mô hình khóa là M2 (Logistic regression), nhóm đặc trưng full, hiệu chỉnh raw. Trong 14,407 anchor có nhãn của 49 phiên, AP đạt 0.300 so với 0.072 của M1. Tại ngưỡng đặt mục tiêu 5%, recall và FPR thực tế lần lượt 37.72% và 6.10%. M1 đạt recall 7.34% tại FPR thực tế 4.08%. Đánh giá chỉ phản ánh chiến dịch mô phỏng.

Trên ngày khóa ngưỡng, Brier raw=0.0583. Trên khối cuối, Brier raw=0.0460. Giá trị sigmoid ở hai khối lần lượt là 0.0593 và 0.0448. Phương án raw được giữ theo ngày khóa ngưỡng.

Grouped feature importance jointly shifts features within a session, preserving much of the local serial structure while disrupting their alignment to the label. Correlated feature groups and the campaign's small number of dates limit interpretation. [Frozen decision](../outputs/task3/final_model_selection.json), [benchmark](../outputs/task3/model_comparison.csv), [ablation](../outputs/task3/ablation_results.csv) and [importance](../outputs/task3/feature_importance.csv).
