# BÁO CÁO THỬ NGHIỆM NHỎ — RL TÌM BOX TRÊN KVASIR CAPSULE

Ngày chạy: 15/10/2026. Bản mã nguồn: `664c65c`.

## 1. Phạm vi thử nghiệm

Thử nghiệm nhanh trên 251 ảnh có box, thuộc 21 video Kvasir Capsule: 156 ảnh/13 video train, 36 ảnh/3 video validation và 59 ảnh/5 video test. Lấy tối đa 12 ảnh/video, phân bổ theo nhóm nhãn và vị trí trong video; các video không giao nhau giữa ba tập. Seed = 0. Tổng thời gian chuẩn bị mô hình và train ba cấu hình: khoảng 10.0 phút (không tính cài môi trường).

## 2. Thuật toán và các biến thể

Dùng Grid-attention Rainbow DQN trong `rl_localize_grid.py`: lưới 6×6, agent chọn một ô hoặc STOP, tối đa 9 ô; box đầu ra là hình chữ nhật bao các ô đã chọn. Rainbow gồm Double DQN, Dueling, PER, n-step, Noisy Nets và C51. Mỗi cấu hình chạy 6.000 episode, lưu mốc 0/2.000/4.000/6.000. Lượt thăm dò 1.500 episode trước đó còn dừng sớm, nên tăng ngân sách đồng đều cho cả ba cấu hình dựa trên validation; chưa mở test. Replay bắt đầu cập nhật sau 256 transition, batch 32. Cùng một backbone ResNet50-FPN được fine-tune bằng Faster R-CNN trong 5 epoch trên tập train; chọn backbone bằng validation. RL chỉ lấy feature ảnh, không nhận box đề xuất từ detector. Vì backbone đã được huấn luyện với GT, đây không phải hệ thống hoàn toàn học từ reward.

Cấu hình gốc: +1 khi chọn ô có ≥30% diện tích nằm trong GT; −0,5 cho ô nền; cuối lượt cộng 5×IoU. Biến thể reward bổ sung cộng thêm 2×ΔIoU, trừ 0,02 mỗi bước và phạt phần diện tích nền tăng thêm trong box (chuẩn hóa theo diện tích ảnh). Biến thể quỹ đạo mẫu dùng cùng reward bổ sung, nạp 442 transition mẫu tạo từ GT train vào replay, rồi cập nhật 100 batch trước khi chạy RL; vì vậy biến thể này có thêm chi phí và hướng dẫn từ GT, không phải so sánh ngang tuyệt đối về số lần cập nhật.

## 3. Cách đánh giá

Tính IoU với GT; nếu một ảnh có nhiều GT, lấy IoU lớn nhất. “Tìm đúng” là tỷ lệ ảnh có IoU ≥0,5, không phải mAP hay recall tất cả tổn thương. Chọn checkpoint và phương pháp theo IoU validation, khóa lựa chọn trước khi đánh giá test. Episode 0 là đối chứng chưa học và cũng được ghi nhận nếu train không cải thiện. Suy luận không đọc GT; nhãn test chỉ dùng để chấm điểm và vẽ đối chiếu. Box vượt biên được cắt về kích thước 336×336; nhãn cùng ảnh được gom lại.

## 4. Kết quả

| Phương pháp | Episode chọn | IoU train | IoU val | IoU test | Tìm đúng trên test |
| --- | --- | --- | --- | --- | --- |
| Rainbow lưới (gốc) | 6000 | 0.420 | 0.127 | 0.151 | 10/59 (16.9%) |
| Rainbow + reward bổ sung | 4000 | 0.383 | 0.138 | 0.153 | 10/59 (16.9%) |
| Reward bổ sung + quỹ đạo mẫu | 2000 | 0.326 | 0.109 | 0.157 | 9/59 (15.3%) |

Các đối chứng cùng tập test:

| Đối chứng | IoU test | Tìm đúng @0,5 |
| --- | --- | --- |
| Chọn ô ngẫu nhiên (20 lượt/ảnh) | 0.112 | 4.8% |
| Box phủ toàn ảnh | 0.115 | 5.1% |
| Box trung vị từ train | 0.093 | 1.7% |
| Faster R-CNN tham chiếu | 0.385 | 47.5% |

![Đường học validation](validation_curves.png)

### Box tìm được qua các mốc train — Rainbow + reward bổ sung

Cùng ba ảnh validation cố định, mỗi video một ảnh. GT màu xanh; dự đoán màu đỏ nét đứt. Ảnh được chọn theo vị trí thời gian, không theo kết quả tốt/xấu.

![Box qua các mốc](progress_dense.png)

### Đối chiếu trên video test

Mỗi video lấy một ảnh cố định theo vị trí thời gian; hiển thị cả trường hợp thất bại.

![So sánh test](test_comparison.png)

![Hai trường hợp IoU cao nhất và thấp nhất](best_worst_examples.png)

Hình trên chọn theo IoU để minh họa hai đầu phân bố, không đại diện cho tỷ lệ thành công chung.

## 5. Nhận xét

Validation chọn “Rainbow + reward bổ sung”. IoU test tăng từ 0.151 lên 0.153, nhưng số ảnh tìm đúng là 10/59 so với 10/59 của cấu hình gốc. Chênh lệch nhỏ này chưa cho thấy lợi ích thuyết phục. Tỷ lệ tìm đúng còn dưới 50%, nên chưa thể gọi kết quả hiện tại là tốt.

Kiểm tra reward: 15/156 ảnh train và 7/36 ảnh validation không có ô nào đạt ngưỡng phủ GT 30%; ở các ảnh này, thành phần reward chọn ô gốc luôn là −0,5, dù một ô có thể chứa tổn thương nhỏ (reward tổng còn có phần IoU). Trên test, phương pháp được chọn đi trung bình 4.8 bước và kết thúc với đúng một ô ở 23/59 ảnh. Các con số này giúp kiểm tra hiện tượng dừng sớm và ảnh hưởng của độ thô lưới, nhưng chưa chứng minh một nguyên nhân duy nhất. IoU train của phương pháp này là 0.383, so với 0.153 trên test; 9/10 ảnh tìm đúng tập trung ở một video. Detector tham chiếu đạt IoU 0.385, tìm đúng 28/59 ảnh, cao hơn nhánh RL trong cùng pilot.

Pilot chỉ có ít ảnh mỗi video và chỉ chứa ảnh có GT, nên chưa đo được báo động giả trên ảnh bình thường hoặc hiệu quả trên video dài. Backbone chỉ train 5 epoch và RL chỉ 6.000 episode; không tương đương cấu hình đầy đủ trong repo. Test chỉ có Angiectasia, Erosion, Erythema, Foreign Body và Lymphangiectasia; chưa có Polyp, Ulcer hoặc các nhóm Blood. Lưới 6×6 giới hạn độ chính xác biên box; chọn thêm một ô sai có thể kéo box bao ra cả nền. Ba video validation và năm video test cũng chưa đủ để kết luận ổn định. Không có checkpoint/báo cáo kết quả cũ trong bản Git được clone, nên pilot này chưa xác nhận đã tái lập kết quả tốt mà người dùng từng quan sát.

Đối chiếu hình học dùng GT để chọn box tốt nhất trên lưới: IoU 0.522, tìm đúng 29/59 ảnh (49.2%). Như vậy 30 ảnh test không thể đạt ngưỡng 0,5 với dạng box theo lưới 6×6, dù agent chọn ô tối ưu. Đây là trần biểu diễn của lưới, không phải kết quả dự đoán của mô hình.

## 6. Hướng tiếp theo

Giữ checkpoint được chọn bằng validation để làm mốc. Bước tiếp theo là chạy lại đúng lệnh/checkpoint từng cho kết quả tốt, sau đó tăng số ảnh/video và thử lưới mịn hơn hoặc tinh chỉnh biên box. Chỉ giữ phương pháp mới nếu cải thiện lặp lại trên video chưa thấy; chưa cần chuyển sang tìm nhiều box ở giai đoạn này.

## Tệp kèm theo

- [Ảnh tiến trình: Rainbow lưới (gốc)](progress_baseline.png)
- [Ảnh tiến trình: Rainbow + reward bổ sung](progress_dense.png)
- [Ảnh tiến trình: Reward bổ sung + quỹ đạo mẫu](progress_dense_demo.png)
- [Dự đoán toàn bộ ảnh test](test_predictions.csv)
- [Kết quả chi tiết](final_results.json)
- [Danh sách ảnh và split](manifest.json)

Mã thử nghiệm thêm: `pilot_kvasir_rl.py`, `report_pilot_kvasir.py`. Các file huấn luyện gốc được giữ nguyên.
