# Sổ tái sử dụng EDA

| Mục | Nguồn (kho cũ chỉ đọc, không kèm) | Phạm vi |
|---|---|---|
| L01 REUSED | `research_executor/audit/hashes.py` | Import bản local của SHA-256 từ Task 1 để khóa cả hai manifest. |
| L08 ADAPTED | `prior-work/VSEF/pit-h5/h5_core.py` | Kiểm tra cutoff và maturity theo giây, intact session và purge; bỏ lịch giao dịch, symbol và target tài chính. |
| L09 ADAPTED | `prior-work/VSEF/pit-h5/h5_core.py` | Dùng kiểm tra support theo điều kiện thực tế. Tách coarse và fine, không lấy phân tầng tài chính. |
| L11 REUSED THROUGH TASK 2 | `prior-work/VSEF/financial_ml_transferability/inference/bootstrap.py` | Bản local circular_block_weights trong Task 2 giữ cặp nguyên ngày. Không bootstrap hàng 1 Hz hoặc fit. |
| L12 ADAPTED CONCEPT | `prior-work/RAIDS/statistics.py` | Tách đợt, interruption và censoring. Giữ cùng thiết bị và cùng ngày để đánh giá phụ thuộc. Không mang sang mô hình time-to-event, nhãn tài chính hoặc epsilon tài chính. |

Các bản gốc chỉ đọc và không được phân phối kèm kho này. EDA không cần runtime nguồn cũ. [Phương pháp Task 2](TASK2_STATISTICAL_METHODOLOGY.md)
