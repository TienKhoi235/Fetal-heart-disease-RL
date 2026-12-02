# Báo cáo cải tiến pipeline CADICA trên tập pilot đã gán nhãn

Ngày hoàn tất: 10/09/2026

## 1. Phạm vi thí nghiệm

Mọi phép so sánh trong báo cáo dùng lại đúng tập pilot trước đó:

- 12 bệnh nhân, tách cố định theo bệnh nhân: 8 train, 2 validation, 2 test;
- 1.782 frame đã xác minh nhãn positive/negative;
- 1.735 bounding box;
- test gồm 298 frame và 347 GT box;
- ngân sách selector giống nhau: 38/298 frame, tương đương 12,75% sau khi làm tròn theo từng video;
- test không được dùng để chọn epoch, threshold hoặc hyperparameter.

Mục tiêu của vòng này là cải tiến tuần tự, giữ lại cả kết quả thành công và thất bại.

## 2. Các cải tiến đã triển khai

### Detector

- augmentation nhẹ: horizontal flip, brightness, contrast và gamma;
- lấy mẫu cân bằng theo bệnh nhân;
- thêm anchor 16 px cho tổn thương nhỏ;
- cosine learning-rate scheduler;
- chạy validation một lần rồi quét 15 confidence threshold từ 0,05 đến 0,75;
- tính AP50 và chọn checkpoint theo AP50;
- early stopping sau 4 epoch không cải thiện;
- giữ IoU TP ở 0,5.

### Selector

- hỗ trợ chuẩn hóa độ lớn advantage;
- entropy regularization;
- auxiliary supervised frame-label loss;
- hỗ trợ supervised warm-up rồi fine-tune bằng REINFORCE;
- early stopping theo reward validation;
- thử đặc trưng đa tỉ lệ từ FPN detector;
- thử fine-tune ResNet-18 bằng nhãn frame;
- mở rộng checkpoint/inference để lưu và nạp đúng loại đặc trưng.

## 3. Kết quả detector

### Validation

| Detector | Epoch được chọn | Confidence threshold | TP | FP | FN | Precision | Recall | F1 | AP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cũ | 3/5 | 0,25 cố định | 16 | 154 | 259 | 9,41% | 5,82% | 7,19% | Chưa tính |
| **Cải tiến** | **4/8** | **0,50 từ validation** | **77** | **86** | **198** | **47,24%** | **28,00%** | **35,16%** | **27,05%** |

F1 validation tăng khoảng 4,9 lần. Train dự kiến tối đa 10 epoch nhưng dừng ở epoch 8; train loss tiếp tục giảm trong khi AP50 validation giảm sau epoch 4, cho thấy early stopping đã tránh overfit.

### Test khi detector xem toàn bộ frame

| Detector | TP | FP | FN | Precision | Recall box |
|---|---:|---:|---:|---:|---:|
| Cũ | 13 | 131 | 334 | 9,03% | 3,75% |
| **Cải tiến** | **27** | **75** | **320** | **26,47%** | **7,78%** |

Trên test chưa dùng để chọn model, TP tăng 108%, FP giảm 43%, precision tăng 2,93 lần và recall tăng 2,08 lần. Đây là cải tiến rõ nhất và có tính thuyết phục nhất của vòng thử.

## 4. Kết quả selector trên test

| Cấu hình | TP | FP | FN | Recall box | Precision | Reward/video |
|---|---:|---:|---:|---:|---:|---:|
| Pipeline cũ: detector cũ + RL | 4 | 17 | 343 | 1,15% | 19,05% | −0,01620 |
| Detector mới + RL thuần cũ | 6 | 11 | 341 | 1,73% | 35,29% | 0,00271 |
| Detector mới + hybrid RL/BCE đồng thời | 6 | 11 | 341 | 1,73% | 35,29% | 0,00272 |
| **Detector mới + supervised frame ranker** | **7** | **13** | **340** | **2,02%** | **35,00%** | **0,00624** |
| Supervised warm-up → RL fine-tune | 7 | 13 | 340 | 2,02% | 35,00% | 0,00624 |
| FPN detector feature + supervised | 5 | 9 | 342 | 1,44% | 35,71% | −0,00381 |
| Uniform cùng K | 3 | 8 | 344 | 0,86% | 27,27% | −0,00334 |
| Random cùng K, 100 seed | 3,81 ± 1,35 | 9,70 ± 2,20 | 343,19 ± 1,35 | 1,10% ± 0,39% | 28,32% ± 9,37% | −0,00448 ± 0,00600 |

Random trong 100 seed có TP từ 1 đến 7. Vì selector tốt nhất đạt TP=7, nó cao hơn trung bình random nhưng chỉ bằng lần random tốt nhất. Test chỉ có 2 bệnh nhân nên chưa đủ cơ sở thống kê để khẳng định selector học tốt hơn random.

## 5. Diễn giải từng cải tiến

### Thành công: detector

Anchor nhỏ, augmentation, cân bằng bệnh nhân, threshold calibration, AP50 checkpointing và early stopping cùng nhau tạo cải thiện rõ trên cả validation và test. Việc quét threshold đặc biệt làm giảm FP so với threshold 0,25 cố định.

Do đây là một gói thay đổi, chưa thể quy toàn bộ mức tăng cho riêng một thành phần. Muốn có kết luận phương pháp cần ablation từng yếu tố trên nhiều seed.

### Cải thiện gián tiếp: RL được teacher tốt hơn

Không thay selector, chỉ đổi detector đã làm TP selector tăng 4→6, FP giảm 17→11 và reward chuyển từ âm sang dương. Điều này xác nhận phân tích trước: teacher yếu là nút thắt chính.

### Supervised frame ranker tốt nhất trong pilot

Supervised ranker đạt TP=7 và reward cao nhất. Với tập nhỏ, nhãn positive/negative tạo tín hiệu dày và ổn định hơn reward detector sparse. Đây cũng là baseline bắt buộc phải giữ khi đánh giá RL sau này.

### Không cải thiện: hybrid và warm-start RL

Thêm BCE đồng thời không vượt RL thuần. Fine-tune bằng RL sau supervised warm-up làm reward validation giảm từ 0,02906 xuống tối đa 0,02353 trong run RL; test giữ nguyên do thay đổi policy nhỏ. REINFORCE hiện chưa bổ sung giá trị vượt supervised learning.

### Không cải thiện: global FPN feature

Global pooling năm tầng FPN đạt TP=5, kém feature ImageNet TP=7. Việc pooling toàn bản đồ đặc trưng vẫn có thể làm mất vị trí tổn thương; đồng thời feature detector ưu tiên detection head chứ không đảm bảo tối ưu cho frame ranking.

### Không cải thiện: fine-tune encoder trên tập nhỏ

Encoder ResNet-18 ghi nhớ train rất nhanh nhưng validation specificity gần 0 và AUC chỉ khoảng 0,21–0,31. Hai bệnh nhân validation không đủ để fine-tune backbone ổn định. Nhánh này bị loại và không được dùng trong kết quả cuối.

## 6. Kết luận kỹ thuật

1. **Detector cải tiến thành công**, nhưng recall toàn-frame test 7,78% vẫn thấp; đây vẫn là nút thắt số một.
2. **Selector tốt nhất hiện tại là supervised ranker**, không phải RL.
3. RL hưởng lợi từ detector mới nhưng chưa chứng minh được giá trị tăng thêm so với supervised hoặc random tốt nhất.
4. Không nên tiếp tục tinh chỉnh reward trên test nhỏ này. Mọi cải tiến tiếp theo phải dùng validation và đánh giá lại trên nhiều bệnh nhân/seed.
5. Các kết quả chỉ là recall trên annotation instances thuộc keyframe đã gán nhãn, không phải full-video recall hoặc số tổn thương giải phẫu độc lập.

## 7. Bước tiếp theo được khuyến nghị

Thứ tự tiếp theo nên là:

1. Chạy detector cải tiến trên **toàn bộ tập đã gán nhãn** với split bệnh nhân hiện có và early stopping.
2. Thực hiện ablation detector: baseline; +threshold sweep; +small anchor; +augmentation; +patient balancing. Chạy tối thiểu 3 seed.
3. Bổ sung AP50:95 và bootstrap confidence interval theo bệnh nhân.
4. Giữ supervised frame ranker làm baseline chính; chỉ quay lại RL khi detector có recall đủ cao để reward không còn sparse.
5. Khi quay lại RL, thay action có thứ tự bằng phân phối subset hoặc actor–critic, và cho phép chọn 0 frame ở video âm tính/đặt K là ngân sách tối đa thay vì bắt buộc.
6. Chưa dùng test để chọn reward weight. Cần validation nhiều bệnh nhân hơn trước khi tối ưu localization/recall/FP weights.

## 8. Trạng thái kiểm tra

- Tất cả module Python đã qua kiểm tra cú pháp.
- 22/22 kiểm thử tự động đạt sau các thay đổi.
- Các đường thực nghiệm detector cải tiến, cache ImageNet, cache FPN, RL, hybrid, supervised và warm-start đều đã được chạy thực tế trên GPU.
