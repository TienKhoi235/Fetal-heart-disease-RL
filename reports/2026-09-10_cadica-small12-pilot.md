# Báo cáo thử nghiệm nhỏ trên phần CADICA đã gán nhãn

Ngày chạy: 10/09/2026

## 1. Mục tiêu và phạm vi

Thử nhanh pipeline hai bước trên **chỉ các frame đã được xác minh nhãn** của CADICA:

1. Huấn luyện detector để phát hiện vùng hẹp mạch.
2. Đóng băng detector, huấn luyện selector bằng REINFORCE từ reward do detector và ground truth tạo ra.
3. Đánh giá selector trên bệnh nhân chưa xuất hiện trong train/validation, với ngân sách chọn frame cố định 15%.

Đây là phép thử khả thi tạm thời, chưa phải kết quả nghiên cứu cuối cùng.

## 2. Tập con sử dụng

| Phần | Bệnh nhân | Video | Frame dương | Frame âm | Tổng frame | Bounding box |
|---|---:|---:|---:|---:|---:|---:|
| Train | 8 | 71 | 759 | 429 | 1.188 | 1.113 |
| Validation | 2 | 20 | 245 | 51 | 296 | 275 |
| Test | 2 | 25 | 252 | 46 | 298 | 347 |
| **Tổng** | **12** | **116** | **1.256** | **526** | **1.782** | **1.735** |

Các bệnh nhân được lấy bên trong split train/validation/test đã khóa từ trước, nên không có bệnh nhân bị chuyển giữa các split. Tập con không chứa frame `unknown`, không thiếu file và cả 7 nhóm tổn thương của CADICA đều xuất hiện ở mỗi split.

Các bệnh nhân:

- Train: p8, p9, p14, p16, p25, p34, p36, p39.
- Validation: p23, p30.
- Test: p11, p20.

## 3. Cấu hình thử nghiệm

- Detector: Faster R-CNN ResNet-50 FPN v2, ảnh đầu vào 512×512, huấn luyện 5 epoch, batch size 4, chọn checkpoint có F1 validation tốt nhất.
- Checkpoint detector tốt nhất: epoch 3.
- Selector: mạng MLP, REINFORCE, detector được đóng băng, huấn luyện 20 epoch với 8 episode/epoch.
- Checkpoint selector tốt nhất: epoch 17 theo reward validation.
- Ngân sách: chọn xấp xỉ 15% frame trong từng video; do làm tròn theo từng video, tỷ lệ tổng trên test là 12,75% (38/298 frame).
- Ghép dự đoán với ground truth tại IoU >= 0,5.
- Baseline: chọn đều theo thời gian và chọn ngẫu nhiên 20 seed, đều dùng đúng cùng số frame K của từng video.

## 4. Kết quả detector trên validation

| Epoch | Train loss | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 1 | 0,1614 | 2,67% | 10,18% | 4,23% |
| 2 | 0,0995 | 3,30% | 2,55% | 2,87% |
| **3** | **0,0773** | **9,41%** | **5,82%** | **7,19%** |
| 4 | 0,0693 | 1,88% | 1,09% | 1,38% |
| 5 | 0,0576 | 8,97% | 4,73% | 6,19% |

Loss huấn luyện giảm đều, nhưng các chỉ số validation dao động mạnh. Điều này cho thấy detector đang học nhưng chưa tổng quát ổn định trên tập rất nhỏ. Chọn checkpoint epoch 3 giúp tránh dùng mô hình epoch cuối kém hơn.

## 5. Kết quả selector trên test

| Phương pháp | Frame được chọn | TP | FP | FN | Recall box đã gán nhãn | Precision trên dự đoán đã kiểm chứng | Reward/video |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RL selector** | **38/298** | **4** | **17** | **343** | **1,15%** | **19,05%** | **-0,01620** |
| Chọn đều theo thời gian | 38/298 | 2 | 17 | 345 | 0,58% | 10,53% | -0,02122 |
| Chọn ngẫu nhiên, trung bình 20 seed | 38/298 | 1,65 ± 0,93 | 17,05 ± 3,43 | 345,35 ± 0,93 | 0,48% ± 0,27% | 9,22% ± 5,77% | -0,02117 ± 0,00795 |
| Detector trên toàn bộ frame — chỉ để chẩn đoán | 298/298 | 13 | 131 | 334 | 3,75% | 9,03% | -0,12334 |

RL đạt TP cao gấp đôi baseline chọn đều và cao hơn trung bình chọn ngẫu nhiên, trong khi reward cũng tốt hơn (ít âm hơn). Tuy nhiên, RL chỉ ngang với lần ngẫu nhiên tốt nhất về TP: trong 20 seed ngẫu nhiên, TP dao động 0–4. Vì test chỉ có 2 bệnh nhân và 347 box, chưa thể kết luận selector đã học được chính sách tốt hơn một cách có ý nghĩa thống kê.

Không dùng dòng “detector trên toàn bộ frame” như một baseline công bằng cho reward, vì nó không tuân theo ngân sách 15% và bị phạt chọn nhiều/false positive. Dòng này chỉ cho biết trần hiệu năng hiện tại của detector khi không bỏ frame.

## 6. Kết luận hiện tại

1. Pipeline hoàn chỉnh **selector → detector → bounding box → so với GT → reward → cập nhật selector** đã chạy được trên dữ liệu thật và detector được giữ cố định đúng thiết kế.
2. Selector RL có tín hiệu tích cực sơ bộ so với chọn đều và trung bình chọn ngẫu nhiên khi cùng ngân sách.
3. Kết quả tuyệt đối còn thấp: RL chỉ thu hồi 4/347 box; kể cả chạy detector trên toàn bộ frame cũng chỉ thu hồi 13/347 box. Vì vậy nút thắt chính hiện tại là detector.
4. Thử nghiệm chưa đủ quy mô để đưa ra kết luận khoa học: validation và test chỉ có 2 bệnh nhân mỗi phần, các frame liên tiếp tương quan cao và 20 seed ngẫu nhiên vẫn có độ phân tán lớn.

## 7. Hướng xử lý đề xuất

Ưu tiên tiếp theo nên là nâng detector trước khi mở rộng RL:

1. Chạy detector trên toàn bộ tập frame đã gán nhãn, vẫn chia theo bệnh nhân; dùng nhiều epoch hơn, early stopping và theo dõi precision–recall theo nhiều ngưỡng score.
2. Xử lý mất cân bằng và kích thước tổn thương nhỏ bằng augmentation phù hợp ảnh mạch, oversampling frame dương/hard-negative mining, và kiểm tra kích thước anchor.
3. Chỉ khi detector đạt recall validation đủ dùng, đóng băng checkpoint đó rồi huấn luyện lại selector.
4. Báo cáo selector với ít nhất ba baseline cùng K: random nhiều seed, uniform/temporal, và supervised frame-ranking oracle-label; chạy nhiều seed RL và báo cáo trung bình, độ lệch chuẩn hoặc khoảng tin cậy theo bệnh nhân.
5. Giữ bộ test khóa hoàn toàn; mọi chọn epoch, threshold, reward weight và budget chỉ dựa trên train/validation.

## 8. Giới hạn cách diễn giải

Recall ở đây là recall trên các bounding box thuộc **những frame CADICA đã được gán nhãn**, không phải recall trên toàn video hoặc trên số tổn thương giải phẫu độc lập. Nhiều frame liên tiếp có thể mô tả cùng một tổn thương. CADICA là ảnh chụp mạch vành người lớn, nên kết quả này chỉ kiểm chứng pipeline kỹ thuật trước khi chuyển sang dữ liệu siêu âm tim thai; không thể suy rộng trực tiếp sang bài toán tim thai.

Toàn bộ 22 kiểm thử tự động của pipeline đã đạt sau lần chạy này.
