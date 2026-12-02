# Báo cáo kết quả hiện tại và hướng giải quyết — CADICA

Ngày tổng hợp: 10/09/2026

## 1. Kết luận ngắn

Pipeline `selector -> detector cố định -> bbox -> so GT -> reward -> cập nhật selector` đã chạy end-to-end trên dữ liệu CADICA thật. Hạ tầng dữ liệu, CUDA, detector, cache reward, RL selector và đánh giá test đều hoạt động.

Tuy nhiên, kết quả pilot **chưa chứng minh RL selector tốt hơn baseline**:

- RL tốt hơn trung bình chọn ngẫu nhiên về reward, nhưng kém chọn cách đều.
- Recall box của RL thấp hơn cả uniform và trung bình random.
- Train reward tăng trong khi validation xấu đi: selector overfit rõ.
- Detector mới được huấn luyện 1 epoch, còn nhiều false positive và chưa đủ tốt để làm teacher ổn định.

Không nên dùng các số pilot này làm kết quả NCKH cuối cùng.

Run detector 10 epoch đã được khởi động sau pilot nhưng bị ngắt trước khi hoàn thành epoch 1. Hiện không còn tiến trình chạy nền và thư mục run đó chưa có checkpoint/historical result hợp lệ.

## 2. Kiểm tra dữ liệu

Nguồn dữ liệu: `<HOME>\OneDrive\Documents\CADICA\CADICA`.

| Hạng mục | Số lượng |
|---|---:|
| Bệnh nhân | 42 |
| Video được chuyên gia chọn | 382 |
| File PNG thô | 18.154 |
| Frame hợp lệ đưa vào manifest | 18.153 |
| Frame dương tính có box | 3.996 |
| Frame âm tính được xác nhận | 2.130 |
| Frame chưa đủ nhãn, giữ là `unknown` | 12.027 |
| Tổng bounding box | 6.161 |
| Frame có nhiều hơn một box | 1.457 |

Các con số 3.996 positive, 2.130 negative và 6.161 box khớp mô tả của CADICA. Box mẫu đã được vẽ lên ảnh 512×512 và nhìn phù hợp với vị trí mạch được chú thích.

Phát hiện một lỗi dữ liệu:

- `selectedVideos\p32\v10\input\p30_v2_00021.png` sai bệnh nhân/video theo tên.
- File này giống hệt theo SHA-256 với file chuẩn `selectedVideos\p30\v2\input\p30_v2_00021.png`.
- Chuỗi `p32_v10` vẫn có file đúng `p32_v10_00021.png`.
- Adapter bỏ qua bản sao lạc thư mục và ghi anomaly vào manifest; dữ liệu gốc không bị sửa.

## 3. Split đã khóa

Split được tạo theo **bệnh nhân**, không có bệnh nhân xuất hiện ở hai tập. Một phép tìm kiếm phân tầng xác định trước cân bằng video, positive/negative/unknown, tổng box và bảy mức hẹp. Không dùng prediction hay kết quả test để chọn split.

| Split | Bệnh nhân | Video | Positive | Negative | Unknown | Box |
|---|---:|---:|---:|---:|---:|---:|
| Train | 30 | 259 | 2.636 | 1.475 | 8.190 | 4.372 |
| Validation | 6 | 61 | 787 | 378 | 1.639 | 1.011 |
| Test | 6 | 62 | 573 | 277 | 2.198 | 778 |

Cả bảy nhãn `p0_20`, `p20_50`, `p50_70`, `p70_90`, `p90_98`, `p99`, `p100` đều có mặt ở cả ba split. Detector pilot hiện gộp chúng thành một lớp `lesion`; nhãn gốc vẫn được bảo toàn trong manifest.

Prototype chỉ dùng 6.126 frame positive/negative được xác nhận làm candidate có reward. Frame `unknown` không bị gán thành normal.

## 4. Kiểm tra hệ thống

- GPU: NVIDIA GeForce RTX 5050, khoảng 8 GB VRAM.
- PyTorch: 2.7.1 + CUDA 12.8; torchvision 0.22.1.
- CUDA nhận GPU và backward gradient thành công.
- Smoke detector trên một frame positive và một frame negative: loss hữu hạn; đỉnh khoảng 972 MiB allocated, 1.026 MiB reserved với batch 1, mixed precision.
- Batch 4 trong run dài dùng khoảng 3,75 GB VRAM, GPU hoạt động ổn định.
- 22 unit/integration tests đạt: parser, nhiều box, unknown, patient split, reward, hard budget, gradient selector, frozen detector, checkpoint, end-to-end và suy luận không GT.

## 5. Detector pilot — 1 epoch

Mô hình: Faster R-CNN ResNet50-FPNv2, pretrained COCO, đầu ra nhị phân background/lesion; ảnh 512×512; mixed precision.

| Metric validation | Giá trị |
|---|---:|
| Train loss trung bình | 0,1556 |
| TP | 275 |
| FP | 2.123 |
| FN | 736 |
| Precision tại score ≥ 0,25; IoU ≥ 0,50 | 11,47% |
| Recall | 27,20% |
| F1 | 16,13% |

Đây là detector còn yếu: số FP lớn và recall thấp. F1 ở một ngưỡng cố định không thay thế mAP. Vì chỉ có một epoch nên checkpoint không phản ánh mức hội tụ.

## 6. RL selector pilot

Detector 1 epoch được đóng băng hoàn toàn. Kết quả detector được cache cho toàn bộ candidate có nhãn. Selector BiGRU nhận đặc trưng ResNet18 ImageNet cố định và vị trí frame; không nhận GT hoặc prediction detector làm input.

- Budget đặt 15%; do `floor` theo từng video và luôn chọn ít nhất một frame, tỷ lệ thực tế trên test là 107/850 = 12,59%.
- Huấn luyện 50 epoch, 8 sample/episode, seed 42.
- Checkpoint tốt nhất theo validation ở epoch 2.
- Train sample reward tăng từ khoảng 0,052 ở epoch 1 lên 0,103 ở epoch 50.
- Validation reward tốt nhất −0,0200 ở epoch 2, sau đó chủ yếu giảm: dấu hiệu overfit.

### Kết quả test

| Phương pháp | Frame chọn | Reward trung bình/video | Recall box | Precision |
|---|---:|---:|---:|---:|
| RL, checkpoint validation-best | 107/850 | −0,0428 | 3,34% | 10,12% |
| Uniform theo thời gian, cùng K | 107/850 | **−0,0341** | **3,60%** | **11,29%** |
| Random, cùng K, trung bình 10 seed | 107/850 | −0,0465 ± 0,0031 | 3,57% ± 0,33% | 10,31% ± 0,67% |
| Detector trên tất cả frame, chỉ để chẩn đoán | 850/850 | −0,2762 | 26,74% | 9,93% |

RL có reward cao hơn random trung bình nhưng kém uniform. Với chỉ một seed huấn luyện RL, chưa thể kiểm định ý nghĩa thống kê. Dòng all-frames khác ngân sách, không phải đối chứng công bằng; reward thấp do detector sinh rất nhiều FP và bị phạt.

## 7. Chẩn đoán nguyên nhân

### 7.1 Teacher detector chưa đủ tốt

Reward đến từ detector chỉ học một epoch. Detector trên toàn bộ test candidate đạt 208 TP nhưng 1.887 FP. Tín hiệu reward do đó bị nhiễu và dễ dạy selector tránh các frame detector hay phát hiện nhiều, thay vì ưu tiên frame thật sự có tổn thương.

### 7.2 Overfit selector

Train reward tăng gần gấp đôi, trong khi validation không tăng. ResNet18 ImageNet cố định chưa chuyên biệt cho angiography; 259 video train từ 30 bệnh nhân vẫn là quy mô nhỏ cho BiGRU + REINFORCE có variance cao.

### 7.3 Reward hiện tại là bài toán cộng theo frame

Với K cố định, reward hiện tại là tổng utility từng frame; hạng phạt budget cũng là hằng số. Không có thành phần tương tác giữa các frame, không có adaptive stop và không có phạt chọn các frame gần như trùng nhau.

Vì vậy, nghiệm tối ưu về lý thuyết chỉ là lấy top-K utility từng frame. Một mô hình supervised ranking có thể học cùng mục tiêu ổn định hơn REINFORCE. Nếu RL không thắng baseline supervised, chưa có cơ sở nói RL cần thiết.

### 7.4 Tập candidate có selection bias

Các frame được dùng là keyframe đã được chuyên gia CADICA chọn. Kết quả hiện tại chỉ trả lời: “trong tập keyframe có nhãn, chọn lại subset nào”. Nó chưa trả lời: “trong toàn video, selector có tìm được frame bất thường hay không”. 12.027 frame khác không có đủ GT để coi là negative.

### 7.5 Mục tiêu tiết kiệm tính toán chưa được chứng minh

Selector hiện cần trích ResNet18 cho tất cả frame rồi mới giảm số lần gọi Faster R-CNN. Điều này có thể giảm chi phí detector, nhưng không đồng nghĩa pipeline tổng thể nhanh hơn. Chưa đo latency/FLOPs thực tế.

## 8. Hướng giải quyết đề xuất

### Ưu tiên 1 — Hoàn thiện detector trước

1. Huấn luyện detector 10–20 epoch với AMP, batch 4; early stopping theo validation.
2. Bổ sung metric detection chuẩn: AP50, AP50:95, recall và precision–recall curve. Chọn checkpoint theo AP thay vì F1 tại một threshold duy nhất.
3. Chọn confidence threshold bằng validation sau khi model hội tụ; không điều chỉnh bằng test.
4. Báo cáo metric theo bệnh nhân và theo mức hẹp, dù model vẫn gộp binary lesion.
5. Dùng augmentation nhẹ phù hợp X-quang (intensity/contrast, affine nhỏ) sau khi kiểm tra trực quan; không dùng lật ảnh/anatomy-changing transform nếu chưa có lý do lâm sàng.
6. Chỉ tạo lại cache reward khi detector đã được chốt và đóng băng.

Điều kiện đi tiếp hợp lý: detector validation AP/recall ổn định qua vài epoch và FP giảm rõ. Không nên đặt một ngưỡng F1 tùy ý làm điều kiện khoa học cứng trước khi xem đường PR.

### Ưu tiên 2 — Thiết lập baseline selector bắt buộc

So sánh cùng patient split, cùng K và cùng frozen detector:

1. Random với ít nhất 10 seed.
2. Uniform theo thời gian.
3. Supervised regression/ranking: dự đoán utility detector–GT từng frame rồi top-K.
4. Feature diversity/temporal clustering không dùng GT.
5. RL REINFORCE.

Top-K theo utility GT thật chỉ dùng làm oracle upper bound, không phải phương pháp suy luận. Top-K theo confidence detector cần chạy detector trên mọi frame nên cũng chỉ là diagnostic, không thể quảng bá là tiết kiệm detector.

### Ưu tiên 3 — Giảm overfit/variance RL

1. Early stopping sớm; pilot cho thấy epoch 2 tốt hơn epoch 50.
2. Chạy tối thiểu 5 seed RL, báo mean ± SD và bootstrap theo bệnh nhân.
3. Dùng feature từ frozen detector backbone/FPN thay ResNet18 ImageNet độc lập; vẫn không cập nhật detector.
4. Chuẩn hóa advantage theo batch/video, thêm entropy nhỏ và giảm hidden size.
5. Quét budget 5%, 10%, 15%, 20%, 30% trên validation; test chỉ chạy sau khi khóa cấu hình.

### Ưu tiên 4 — Nếu mục tiêu khoa học thực sự cần RL

Cần làm reward không còn hoàn toàn cộng theo frame, ví dụ:

- phạt temporal redundancy giữa các frame được chọn;
- thưởng coverage của nhiều vùng/tổn thương khác nhau;
- cho phép adaptive stopping thay vì K cố định;
- đưa latency detector vào reward;
- policy online ra quyết định tuần tự nếu đó là câu hỏi nghiên cứu.

CADICA không cung cấp lesion tracking ID xuyên thời gian. Muốn reward “unique lesion coverage” đáng tin cần bổ sung tracking/annotation hoặc một protocol temporal matching được bác sĩ chấp thuận.

### Ưu tiên 5 — Kiểm chứng full-video

Chọn một tập nhỏ bệnh nhân held-out và bổ sung annotation cho toàn bộ frame hoặc ít nhất các cửa sổ thời gian được lấy mẫu có hệ thống. Khi đó mới đo được full-video frame recall, false-negative và khả năng selector tìm bất thường ngoài keyframe chuyên gia.

Nếu chưa thể bổ sung nhãn, phải ghi rõ phạm vi kết luận là **re-selection trên expert-annotated candidates**, không phải abnormal-frame detection trên toàn video.

## 9. Kế hoạch chạy tiếp được khuyến nghị

1. Giữ nguyên manifest phân tầng hiện tại và không nhìn test thêm khi tinh chỉnh.
2. Nâng evaluator detector lên AP/PR curve.
3. Chạy detector đầy đủ với checkpoint/early stopping.
4. Khóa detector và tạo cache mới.
5. Chạy supervised ranking baseline trước.
6. Chạy RL ít nhất 5 seed với early stopping.
7. So sánh trên validation, khóa toàn bộ cấu hình.
8. Chạy test một lần; báo CI theo bệnh nhân và latency.
9. Sau đó mới mở rộng sang full-video annotation/protocol.

## 10. Trạng thái artifact hiện tại

Trong repository local có manifest, detector pilot 1 epoch, cache pilot, selector pilot, history và JSON test. Đây là artifact thử nghiệm, không commit và không đẩy GitHub. Thư mục `detector_e10_seed42` của lần chạy bị ngắt không chứa checkpoint hợp lệ.

Ảnh audit bounding box: `outputs/cadica_annotation_audit.png`.

Nguồn tham khảo: [bài báo CADICA](https://arxiv.org/abs/2402.00570) và [bộ dữ liệu CADICA v5 chính thức](https://data.mendeley.com/datasets/p9bpx9ctcv/5).
