# Báo cáo cải tiến Detector + RL

## Các phương án đã triển khai

1. **Rainbow DQN tinh chỉnh proposal:** Faster R-CNN tạo box ban đầu, RL dịch chuyển hoặc chốt box.
2. **PPO tọa độ liên tục:** policy dự đoán trực tiếp `(Δx, Δy, Δw, Δh)` từ đặc trưng FPN của detector.
3. **RL contextual bandit top‑5:** RL chọn một trong năm proposal có điểm cao nhất. Policy giữ confidence detector làm prior và chỉ học residual xếp hạng.
4. **Safety gate:** chỉ bật RL khi không giảm cả TP lẫn mean IoU trên validation; test không dùng để chọn checkpoint.

## Kết quả CADICA

| Phương pháp | Validation | Test 40 ảnh dương, 56 GT |
|---|---|---|
| RL tìm từ toàn ảnh | 0 TP | 0 TP, IoU 0,019 |
| Detector top‑1 | 50 TP/131 GT, IoU 0,354 | **16 TP, 17 FP, IoU 0,291** |
| Rainbow tinh chỉnh | Thấp hơn proposal gốc | 16 TP; gần như chốt ngay proposal |
| PPO liên tục, pilot nhỏ | 19 so với 18 TP | 16 TP; IoU giảm còn 0,283 |
| PPO liên tục, train mở rộng | 51 so với 50 TP nhưng IoU giảm | 14 TP; IoU 0,259 |
| Bandit chọn top‑5 | Không vượt top‑1 | Safety gate giữ detector top‑1 |

Top‑5 oracle dùng GT để kiểm tra trần đạt 68 TP trên validation và 21 TP trên test, nên các proposal có chứa thêm box đúng. Tuy nhiên policy chưa học được cách chọn chúng ổn định từ ảnh. Con số oracle không phải hiệu năng mô hình.

## Kết luận

Kết quả tốt và ổn định nhất hiện tại là **mô hình lai với detector top‑1 và safety gate**, đạt 16 TP thay vì 0 TP của RL thuần. Phần RL chưa tạo được cải thiện có khả năng tổng quát hóa, nên bị safety gate tắt. Tiếp tục chỉnh trên test hiện tại sẽ làm sai quy trình đánh giá.

Muốn RL tạo thêm giá trị cần thêm bệnh nhân/miền dữ liệu train hoặc cải thiện detector nền. Khi có dữ liệu mới, nên giữ bài toán top‑K bandit hoặc PPO residual nhỏ và đánh giá trên một test mới chưa từng mở.
