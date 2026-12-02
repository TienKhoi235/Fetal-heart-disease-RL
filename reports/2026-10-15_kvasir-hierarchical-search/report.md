# RL tìm kiếm phân cấp: chọn ô, phóng to và quay lại

Kvasir Capsule · 15/10/2026 · Chạy thử trên tập nhỏ, seed 0

## 1. Đã triển khai

Agent bắt đầu từ **toàn ảnh**, không dùng box Faster R-CNN, bản đồ điểm ô hay detector để khởi tạo. Tại mỗi vùng đang quan sát, agent có 11 hành động: chọn một trong 9 cửa sổ con chồng lấn (3×3), quay về cửa sổ cha (BACK), hoặc STOP. Mỗi vùng con có cạnh bằng một nửa vùng cha; hai vùng con kề nhau chồng lấn 50% cạnh.

Các mức cạnh: **336 → 168 → 84 → 42 → 21 pixel**. Tối đa 4 lần đi sâu, 12 bước tổng cộng. Agent nhớ các vùng đã thăm, không chọn lại cửa sổ con đã thăm; BACK vẫn được phép. Box đầu ra chính là cửa sổ vuông tại lúc STOP/hết bước. Chưa có hồi quy bốn cạnh, chưa xử lý nhiều tổn thương/ảnh.

Mỗi cửa sổ được cắt từ ảnh gốc, lấy mẫu lại thành 112×112 và đưa qua ResNet18 ImageNet giữ cố định. State gồm đặc trưng vùng hiện tại, toàn ảnh, vùng cha, tọa độ, độ sâu, số bước, hành động trước và lịch sử đã thăm. GT không nằm trong state. Để chạy nhanh, đã cache đặc trưng của 1.245 cửa sổ/ảnh; policy chỉ truy cập các vùng trong state. Việc cache toàn bộ cửa sổ khiến thời gian chạy thử này **không chứng minh lợi thế tốc độ của tìm kiếm chủ động**.

## 2. Huấn luyện và reward

- Giữ nguyên 243 ảnh: 143 train/12 video, 48 validation/4 video, 52 test/5 video. Tất cả ảnh có một GT; encoder và thống kê chuẩn hóa không học từ validation/test.
- DQN thường: Double + Dueling DQN, 2.000 vòng, 64 môi trường; không dùng nhãn hành động mẫu.
- DQN có hướng dẫn: thêm 400 cập nhật khởi tạo và một loss phụ trọng số 0,1 trong quá trình RL. Mục tiêu hướng dẫn là giá trị tương lai ước lượng từ các cửa sổ con theo GT **train**. Đây là DQN kết hợp hướng dẫn có giám sát, không phải RL thuần túy hay oracle chính xác cho mọi trạng thái.
- Reward kết thúc: `IoU(box, GT) + 0,5 × [IoU ≥ 0,5]`; trừ 0,01 cho mỗi hành động không phải STOP. Thêm shaping `0,95 × Φ(sau) − Φ(trước)`, với `Φ = 0,2 × GIoU` và Φ trạng thái kết thúc bằng 0. Đã kiểm thử tính triệt tiêu theo chuỗi của thành phần shaping.
- Checkpoint và ngưỡng STOP δ chọn theo validation trước khi chấm test. Đã kiểm tra thay GT bằng NaN khi suy luận vẫn trả đúng cùng chuỗi box.

## 3. Kết quả

Một ca được tính đúng khi box cuối đạt IoU ≥ 0,5.

| Agent đã được huấn luyện | Train | Validation | Test | IoU TB test |
|---|---:|---:|---:|---:|
| Double + Dueling DQN | 29/143 | 12/48 | 0/52 | 0.110 |
| DQN có hướng dẫn từ GT train | 85/143 | 15/48 | 0/52 | 0.113 |

**Hai agent đã huấn luyện đều chưa đạt ca đúng nào trên test**, dù bản có hướng dẫn học được nhiều ca train. Đây là thất bại của cấu hình thử hiện tại, không phải bằng chứng mọi phương pháp RL phân cấp đều không khả thi.

Chi tiết chọn checkpoint: quy tắc ban đầu có cả mốc chưa học. Với DQN thường, nó chọn mốc 0, δ=0,5 (13/48 validation, 0/52 test, IoU test 0,066). Vì mốc đó chưa học, bảng trên báo riêng checkpoint tốt nhất trong các mốc **sau cập nhật DQN**, cũng chọn chỉ trên validation: vòng 1.000, δ=0,1. Đây là phân tích bổ sung, không âm thầm thay quy tắc ban đầu. Bản có hướng dẫn chọn 400 bước hướng dẫn + 2.000 vòng DQN, δ=0,5; không có khác biệt giữa hai cách chọn ở bản này.

Các mốc chẩn đoán trên test:

- Giữ nguyên toàn ảnh: 0/52, IoU TB 0,117.
- Policy ngẫu nhiên, một lượt với seed 0: 0/52, IoU TB 0.031; chỉ là kiểm tra tham khảo, không phải đánh giá ổn định nhiều seed.
- Nếu biết GT và chọn cửa sổ tốt nhất trong toàn bộ 1.245 cửa sổ: **31/52**, IoU TB 0.517. Đây là giới hạn hình học của tập cửa sổ đã thiết kế, không phải hiệu năng một model triển khai được.
- Lượt lưới ghép ô trước đây đạt 11/52. So sánh này chỉ mang tính tham khảo vì khác biểu diễn, cách huấn luyện và không gian box.

## 4. Vì sao chưa tốt?

**Dừng sớm là hành vi quan sát được rõ nhất.** DQN đã train STOP ngay ở 50/52 ảnh; bản có hướng dẫn STOP ngay ở 47/52 ảnh. Bản có hướng dẫn chỉ có tổng cộng 6 lần zoom và 2 lần BACK trên test. Vì vậy, khả năng phóng to/quay lại có trong thuật toán nhưng chưa được policy tận dụng hiệu quả.

**Validation ưu ái box lớn hơn test.** Diện tích GT trung bình bằng 4,2% ảnh ở train, 33,6% ở validation và 11,7% ở test. Riêng hành động giữ toàn ảnh đã đạt 12/48 ca validation, nhưng 0/52 ca test. Đây là bằng chứng cụ thể cho việc chỉ chọn theo số ca đạt IoU 0,5 trên validation này có thể ưu tiên chiến thuật STOP ở vùng lớn. Chưa đo ablation để tách toàn bộ ảnh hưởng của sai lệch này khỏi lỗi mô hình.

**Không gian box còn quá hạn chế.** Chỉ có hình vuông và vài mức kích thước/vị trí; 21/52 GT test không thể đạt ngưỡng 0,5 với bất kỳ cửa sổ nào. Tuy nhiên, vẫn còn 31 ca có thể đạt về mặt hình học mà agent chưa giải được: không thể quy kết toàn bộ thất bại cho hình vuông.

**Khả năng tổng quát còn yếu.** Bản có hướng dẫn đạt 85/143 trên train nhưng 0/52 test; dữ liệu độc lập chỉ gồm ít video, lớp bệnh và kích thước GT lệch giữa các tập. Backbone cố định, ngân sách ngắn và teacher xấp xỉ là các yếu tố cần kiểm tra tiếp, chưa đủ bằng chứng để khẳng định yếu tố nào chi phối.

## 5. Bước tiếp theo phù hợp

Nếu tiếp tục hướng này, nên sửa hai điểm trước khi tăng số vòng train: (1) tạo phiên bản split nhỏ nhưng cân bằng hơn về nhóm bệnh/kích thước GT, vẫn tách video hoặc bệnh nhân; (2) cho cửa sổ kết thúc có nhiều tỉ lệ rộng/cao hoặc thêm bước hiệu chỉnh bốn cạnh. Giữ một test mới cho đánh giá cuối. Tập test hiện tại đã được xem qua nhiều thử nghiệm, nên số liệu này chỉ là đánh giá khám phá, không phải kiểm định cuối cùng.

## 6. Hình ảnh

GT xanh, cửa sổ dự đoán đỏ nét đứt. Ví dụ test lấy frame giữa mỗi video; ảnh đường đi được chọn riêng để thấy thao tác, không dùng làm bằng chứng về độ chính xác chung.

### Box test và giới hạn hình học

![Box test và giới hạn hình học](test_boxes.png)

### Phóng to và quay lại: đường đi thực tế

![Phóng to và quay lại: đường đi thực tế](zoom_back_trajectory.png)

### Box qua các mốc huấn luyện

![Box qua các mốc huấn luyện](training_progress.png)

Mã mới: `<WORKSPACE>\Fetal-congetinal-heart-disease-main-current-20261015\hierarchical_grid_search.py`. Checkpoint, manifest và log: `<WORKSPACE>\Fetal-congetinal-heart-disease-main-current-20261015\data\hierarchical_grid_search`. Hồ sơ `evidence.json` kèm báo cáo lưu kết quả, hành động, tọa độ mỗi bước và cấu hình. Mã kiến trúc cũ được giữ nguyên.
