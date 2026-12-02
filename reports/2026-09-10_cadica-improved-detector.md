# Báo cáo detector cải tiến trên toàn bộ CADICA đã gán nhãn

Ngày chạy: 10/09/2026

## 1. Phạm vi dữ liệu

Detector được huấn luyện và đánh giá trên toàn bộ frame CADICA có nhãn xác minh. Frame `unknown` vẫn có trong manifest nhưng không được coi là negative và không tham gia lần chạy này.

| Split | Bệnh nhân | Video | Frame dương | Frame âm | Tổng frame dùng | GT box |
|---|---:|---:|---:|---:|---:|---:|
| Train | 30 | 259 | 2.636 | 1.475 | 4.111 | 4.372 |
| Validation | 6 | 61 | 787 | 378 | 1.165 | 1.011 |
| Test | 6 | 62 | 573 | 277 | 850 | 778 |

Split được khóa theo bệnh nhân. Detector cũ và mới có cùng SHA-256 manifest, nên phép so sánh không bị thay đổi bệnh nhân giữa các tập.

## 2. Cấu hình detector cải tiến

- Faster R-CNN ResNet-50 FPN v2, một lớp `lesion` và background;
- ảnh 512×512;
- pretrained COCO;
- AdamW, learning rate ban đầu 1e-4;
- mixed precision trên NVIDIA GeForce RTX 5050;
- augmentation: horizontal flip, brightness, contrast và gamma nhẹ;
- sampler cân bằng đóng góp giữa các bệnh nhân;
- anchor FPN bắt đầu từ 16 px thay vì 32 px;
- cosine learning-rate scheduler;
- IoU TP = 0,5;
- quét confidence threshold trên validation;
- chọn checkpoint bằng AP50, không bằng train loss;
- tối đa 15 epoch, early stopping patience 4.

Huấn luyện thực tế dừng sau epoch 6. Checkpoint tốt nhất là epoch 2.

## 3. Diễn biến huấn luyện

| Epoch | Train loss | AP50 validation | Threshold có F1 tốt nhất | F1 validation | Trạng thái |
|---:|---:|---:|---:|---:|---|
| 1 | 0,12798 | 12,36% | 0,75 | 18,06% | Lưu checkpoint |
| **2** | **0,09841** | **15,40%** | **0,70** | **23,64%** | **Checkpoint tốt nhất** |
| 3 | 0,08368 | 14,62% | 0,65 | 23,03% | Không cải thiện AP50 |
| 4 | 0,07568 | 12,21% | 0,20 | 18,69% | Không cải thiện AP50 |
| 5 | 0,06562 | 12,67% | 0,65 | 22,19% | Không cải thiện AP50 |
| 6 | 0,05830 | 9,59% | 0,55 | 21,35% | Early stopping |

Train loss giảm liên tục nhưng AP50 đạt đỉnh ở epoch 2 rồi suy giảm. Đây là bằng chứng overfit rõ; dùng epoch cuối sẽ làm AP50 validation giảm 37,7% so với checkpoint tốt nhất.

Tổng thời gian sáu epoch khoảng 31,8 phút. Peak GPU memory được ghi nhận khoảng 2,01 GiB.

## 4. Kết quả checkpoint mới tại điểm vận hành đã chọn

Confidence threshold 0,70 được chọn hoàn toàn từ validation. Quét mở rộng đến 0,95 xác nhận 0,70 vẫn có F1 validation tốt nhất, không phải do giới hạn dải quét ban đầu.

| Split | AP50 | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 15,40% | 209 | 548 | 802 | 27,61% | 20,67% | 23,64% |
| Test | 12,34% | 187 | 571 | 591 | 24,67% | 24,04% | 24,35% |

Test chỉ được chạy sau khi epoch và threshold đã chốt bằng validation.

## 5. So sánh với detector cũ

### So sánh threshold-independent

| Split | AP50 detector cũ | AP50 detector mới | Thay đổi tương đối |
|---|---:|---:|---:|
| Validation | 10,72% | 15,40% | +43,6% |
| Test | 6,87% | 12,34% | +79,7% |

AP50 không phụ thuộc việc chọn một confidence threshold duy nhất. Vì vậy mức tăng này xác nhận mô hình mới xếp hạng prediction tốt hơn, không chỉ được lợi từ đổi threshold.

### So sánh tại cùng confidence threshold 0,25 trên test

| Detector | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Cũ | 207 | 1.890 | 571 | 9,87% | 26,61% | 14,40% |
| **Mới** | **286** | **1.935** | **492** | **12,88%** | **36,76%** | **19,07%** |

Ở cùng threshold, detector mới tăng cả TP, precision, recall và F1. Điều này cho thấy augmentation/sampling/anchor/training đã cải thiện bản thân detector.

### So sánh tại điểm vận hành riêng được chọn từ validation

| Detector | Threshold | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cũ | 0,25 cố định | 207 | 1.890 | 571 | 9,87% | 26,61% | 14,40% |
| **Mới** | **0,70** | **187** | **571** | **591** | **24,67%** | **24,04%** | **24,35%** |

Tại threshold vận hành, detector mới giảm FP khoảng 69,8% và tăng F1 khoảng 69,1%, nhưng TP giảm 9,7% và recall giảm 2,57 điểm phần trăm. Đây là trade-off do threshold 0,70 tối ưu F1, không tối ưu riêng recall.

Một lần đánh giá cũ đã lưu trước đây cho TP=208/FP=1.887 thay vì TP=207/FP=1.890 khi chạy lại trực tiếp. Sai khác rất nhỏ này có thể đến từ phép toán CUDA không hoàn toàn deterministic; kết luận so sánh không thay đổi. Báo cáo dùng kết quả chạy lại cùng code AP50 để nhất quán.

## 6. Ý nghĩa đối với selector/RL

Detector mới là teacher tốt hơn vì:

- AP50 test gần gấp đôi;
- tại threshold 0,70, số FP giảm mạnh;
- tại threshold 0,25, số TP tăng rõ, cho phép tạo reward ít thưa hơn.

Tuy nhiên threshold phù hợp cho detector cuối và threshold phù hợp để tạo reward RL có thể không giống nhau:

- threshold 0,70 cho F1/precision tốt hơn và giảm phạt FP;
- threshold 0,25 cho recall cao hơn và reward TP dày hơn, nhưng tạo rất nhiều FP.

Không được chọn threshold này bằng test. Nên quyết định trên validation dựa trên mục tiêu: F1, F2/recall, hoặc trực tiếp reward selector validation.

## 7. Hạn chế còn lại

1. AP50 test 12,34% và recall vận hành 24,04% vẫn thấp, chưa đủ cho ứng dụng y khoa.
2. Đây là một gói thay đổi; chưa có ablation để biết small anchor, augmentation, sampler hay threshold calibration đóng góp bao nhiêu.
3. Chỉ chạy một seed detector. Cần tối thiểu ba seed và khoảng tin cậy theo bệnh nhân.
4. Validation/test chỉ có sáu bệnh nhân mỗi tập; độ bất định giữa bệnh nhân có thể lớn.
5. Metric tính trên annotation instances của keyframe đã gán nhãn, không phải recall toàn video hoặc số tổn thương giải phẫu duy nhất.
6. Bảy mức độ hẹp CADICA đang được gộp thành một lớp lesion.

## 8. Kết luận

Detector cải tiến tốt hơn detector cũ một cách rõ ràng theo AP50 và F1 test. Cải thiện không chỉ đến từ threshold: tại cùng threshold 0,25, detector mới cũng có recall và F1 cao hơn. Điểm vận hành 0,70 giảm FP rất mạnh nhưng hy sinh một phần recall; với mục tiêu sàng lọc y khoa, cần cân nhắc thêm threshold tối ưu recall/F2 trên validation trước khi chốt cấu hình cuối.

Checkpoint được lưu tại run `full_detector_improved_e15`, epoch 2. Toàn bộ test của pipeline đã đạt 22/22 trước lần huấn luyện này.
