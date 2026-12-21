# Task 3 — Target definition

Authority is the [original candidate README](../source/Candidate_Package/Part1_5G_Smart_Port/README_CANDIDATE.md), Task 3. The composite requested outcome is a future UL <30 Mbps or link loss in seconds +1 through +10.

Tại giây t, khoảng đầu vào từ t−59 đến t và điều kiện healthy lấy t−9 đến t. Dương khi có UL <30 trong t+1 đến t+10, âm khi cả mười giây được quan sát liên tục mà không gặp ngưỡng. Tương lai thiếu và chưa quan sát biến cố được giữ lại trong hồ sơ với nhãn unknown. Các hàng chồng thiết bị–thời gian thuộc những phiên đo khác nhau vẫn giữ provenance.

Từ 83,640 giây đã audit, có 74,628 anchor đủ lịch sử và 42,921 anchor có UL ≥40 Mbps liên tục 10 giây. Có 2,314 dương thuộc 316 đợt, 39,945 âm và 662 chưa xác định. 32 anchor dương có tương lai thiếu nhưng biến cố đã được đo. Kịch bản đầu mút phiên aborted bổ sung 0 dương.

For known losses, the log has a recorded abort boundary and no independently timed loss onset. The supplied campaign has no defensible link-loss-only seconds to add to the supervised labels. An explicitly separate boundary-marker policy treats an unresolved forward window intersecting the recorded abort boundary as a scenario positive. This policy assigns no measured loss timestamp. A second sensitivity omits anchors around the aborted boundary. Aborted measurements that satisfy the observed target remain in the primary analysis.

Evidence is in [outputs/task3/target_reconciliation.csv](../outputs/task3/target_reconciliation.csv), [censoring audit](../outputs/task3/censoring_audit.csv), [development labels](../data/task3/development_labels.parquet) and [event registry](../data/task3/event_registry.parquet).
