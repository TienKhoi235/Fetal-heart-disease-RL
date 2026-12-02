# Cơ chế so sánh ground truth, tạo reward và phân tích nguyên nhân kết quả thấp

Ngày phân tích: 10/09/2026

## 1. Luồng xử lý hiện tại

Trong thử nghiệm này, pipeline thực hiện:

`frame đã gán nhãn → detector đóng băng → box dự đoán → so với GT → thống kê từng frame → selector chọn K frame → reward theo video → REINFORCE cập nhật selector`

Detector chỉ được huấn luyện ở bước đầu. Sau khi tạo cache, detector và bộ trích xuất đặc trưng đều được đóng băng; chỉ tham số của selector được cập nhật.

## 2. Cách box dự đoán được so với ground truth

### 2.1 Chuẩn hóa ground truth

CADICA lưu mỗi box theo `x, y, width, height, category`. Code chuyển sang:

`[x1, y1, x2, y2] = [x, y, x + width, y + height]`

Các box có kích thước không dương hoặc vượt ra ngoài ảnh bị từ chối.

### 2.2 Lọc box dự đoán

Với mỗi frame, detector tạo `predicted_boxes` và `confidence_scores`. Code hiện tại:

1. Giữ box có confidence score >= 0,25.
2. Sắp xếp box giảm dần theo confidence.
3. Tính ma trận IoU giữa mọi box dự đoán còn lại và mọi GT box.

Với hai box A và B:

`IoU(A,B) = diện tích giao(A,B) / diện tích hợp(A,B)`

### 2.3 Ghép một-một

Code duyệt dự đoán theo confidence. Mỗi dự đoán được ghép với GT chưa được dùng có IoU lớn nhất:

- IoU >= 0,5: tính một true positive (TP).
- Box dự đoán không tạo được TP: tính false positive (FP).
- Mỗi GT chỉ được ghi nhận tối đa một lần, nên nhiều dự đoán trùng nhau không được cộng nhiều TP.
- False negative (FN) được tính bằng tổng GT của cả video trừ số TP thuộc các frame đã chọn.

Song song với TP, code có một phép ghép mềm riêng: mọi overlap có IoU > 0 có thể đóng góp chính giá trị IoU vào `iou_sum`. Đây là tín hiệu định vị mềm nhằm giảm độ thưa của reward; nó không phải AP/mAP.

## 3. Công thức reward

Với một video có:

- `N`: số frame ứng viên đã gán nhãn;
- `K`: số frame selector chọn;
- `G`: tổng số GT box trên toàn bộ N frame, bao gồm cả box trong frame không được chọn;
- `TP`, `FP`: tổng kết quả detector chỉ trên K frame được chọn;
- `S_IoU`: tổng IoU từ phép ghép mềm trên K frame được chọn.

Code tính:

`localization = S_IoU / max(G, 1)`

`recall = TP / max(G, 1)`

`fp_rate = FP / N`

`selected_fraction = K / N`

`reward = localization + recall - 0,25 × fp_rate - 0,10 × selected_fraction`

Điểm quan trọng là mẫu số `G` chứa GT của cả frame không được chọn. Vì vậy selector không thể tăng reward bằng cách bỏ qua frame khó: bỏ frame có tổn thương làm mất cơ hội thu hồi GT nhưng GT đó vẫn còn trong mẫu số.

Ví dụ: N=20, K=3, G=10, `S_IoU=1,3`, TP=1 và FP=2 thì:

`reward = 1,3/10 + 1/10 - 0,25×2/20 - 0,10×3/20 = 0,19`

## 4. Selector được cập nhật như thế nào

### 4.1 Đầu vào và kiến trúc

Mỗi frame được biểu diễn bởi:

- vector 512 chiều từ ResNet-18 pretrained ImageNet, đã đóng băng;
- một giá trị vị trí frame đã chuẩn hóa.

Chuỗi vector 513 chiều được đưa qua GRU hai chiều và một lớp tuyến tính để tạo một logit cho mỗi frame.

Trong lần chạy nhỏ, hidden size là 64 và ngân sách là 15%. Code đặt:

`K = max(1, floor(0,15 × N))`

Do áp dụng riêng cho từng video và làm tròn xuống, test thực tế chọn 38/298 frame, tương đương 12,75%.

### 4.2 REINFORCE

Trong huấn luyện, K frame được lấy mẫu không hoàn lại theo phân phối do logits quyết định. Với mỗi video:

1. Lấy top-K theo logits và tính reward của nó làm baseline tự phản biện `b`.
2. Lấy mẫu 8 phương án chọn K frame.
3. Với mỗi phương án, tính reward `R` từ cache detector/GT.
4. Tính advantage `A = R - b`.
5. Tối ưu loss:

   `L = -A × Σ log π(action_t)`

Nếu `R > b`, gradient tăng xác suất của chuỗi frame vừa chọn. Nếu `R < b`, gradient giảm xác suất của chuỗi đó. Loss của 8 episode được lấy trung bình, lan truyền ngược qua GRU và lớp output; detector và ResNet-18 trích xuất đặc trưng không nhận gradient.

Sau mỗi epoch, selector được đánh giá bằng top-K trên validation. Checkpoint có mean video reward validation tốt nhất được lưu; trong lần chạy này là epoch 17.

## 5. Vì sao kết quả hiện tại thấp

### 5.1 Nguyên nhân chính: detector là một “teacher” quá yếu

Detector tốt nhất trên validation chỉ đạt:

- TP=16, FP=154, FN=259;
- precision=9,41%; recall=5,82%; F1=7,19%.

Trên test, kể cả chạy detector trên toàn bộ 298 frame, detector cũng chỉ thu hồi 13/347 box, tức recall 3,75%, với 131 FP. Selector không thể nhận reward TP cho box mà detector vốn không phát hiện được. Vì vậy feedback gửi về selector vừa thưa vừa nhiễu.

Đây là nguyên nhân lớn nhất. RL selector hiện chưa phải nút thắt đầu tiên.

### 5.2 Detector mới học 5 epoch trên 8 bệnh nhân train

Tập train nhỏ chỉ có 8 bệnh nhân, 71 video và 1.188 frame. Trong đó chỉ 51/71 video có GT box. Nhiều frame liên tiếp mô tả cùng tổn thương nên số frame lớn hơn đáng kể số mẫu độc lập thật sự.

Train loss giảm từ 0,1614 xuống 0,0576, nhưng F1 validation dao động 4,23% → 2,87% → 7,19% → 1,38% → 6,19%. Đây là dấu hiệu tổng quát hóa chưa ổn định, không phải dấu hiệu tối ưu đã hội tụ.

### 5.3 Tổn thương nhỏ và không có augmentation chuyên biệt

Trong tập train nhỏ:

- median box chỉ chiếm khoảng 0,72% diện tích ảnh;
- 39,3% box có ít nhất một chiều nhỏ hơn 32 pixel;
- phân vị 10% của chiều rộng/cao lần lượt chỉ 24/25 pixel.

Detector dùng Faster R-CNN ResNet-50 FPN v2 tại 512×512, nhưng vẫn đang dùng cấu hình anchor/RPN gần mặc định. Code detector chỉ chuyển ảnh thành tensor, chưa có augmentation, hard-negative mining, cân bằng video/bệnh nhân, learning-rate scheduler hay kiểm tra anchor theo phân bố box CADICA.

### 5.4 Domain shift của backbone pretrained

Detector khởi tạo từ COCO và selector dùng ResNet-18 ImageNet. Ảnh chụp mạch vành xám khác mạnh ảnh tự nhiên. Với selector, vector 512 chiều được global-pool từ ảnh resize 224×224; tín hiệu của vùng tổn thương dưới 1% diện tích ảnh dễ bị làm mờ. Feature extractor lại bị đóng băng hoàn toàn, nên không học được đặc trưng hẹp mạch phù hợp CADICA.

### 5.5 Reward hiện bị các khoản phạt lấn át

Trung bình theo 25 video test của RL:

- localization dương: +0,00971;
- recall dương: +0,00913;
- phạt FP: −0,01991;
- phạt budget: −0,01513;
- reward cuối: −0,01620.

Hai tín hiệu dương từ detector tổng cộng chỉ khoảng +0,01884, nhỏ hơn tổng phạt khoảng −0,03504. Khi phần lớn lựa chọn không tạo TP, nhiều episode có reward gần nhau hoặc chỉ khác bởi FP; advantage vì vậy nhỏ và nhiễu.

Ngoài ra, vì code ép đúng K frame cho mọi chính sách, `−0,10×K/N` gần như là hằng số trong cùng video. Nó bị triệt tiêu khi lấy `R - baseline` và hầu như không dạy selector chọn frame nào. Khoản này chỉ làm reward tuyệt đối âm hơn.

### 5.6 Ép chọn ít nhất một frame trong video không tổn thương

Có 20/71 video train và 5/25 video test không có GT box. Quy tắc `max(1, floor(budget×N))` vẫn bắt selector chọn ít nhất một frame trong những video này. Selector không thể chọn “không có frame bất thường”; nếu detector tạo FP, reward chỉ có thể giảm. Thiết kế này chưa hoàn toàn khớp mục tiêu lọc video/frame bất thường.

### 5.7 REINFORCE có phương sai cao trong cấu hình hiện tại

Hiện chỉ có:

- 8 episode/video;
- một baseline greedy;
- không advantage normalization;
- không entropy regularization;
- không critic học được;
- một seed RL duy nhất.

Việc lấy mẫu là chuỗi K hành động có thứ tự, trong khi reward chỉ phụ thuộc tập frame cuối cùng. Nhiều thứ tự khác nhau của cùng một tập frame nhận reward giống nhau nhưng có log-prob khác nhau, làm tăng phương sai không cần thiết.

Train sample reward tăng nhẹ từ 0,14262 lên 0,14965, trong khi validation tốt nhất vẫn âm −0,00578 và test là −0,01620. Đây là bằng chứng của tín hiệu học yếu và/hoặc overfit vào 8 bệnh nhân train.

### 5.8 Bài toán thử hiện tại chưa phải chọn từ toàn video

Theo yêu cầu pilot, selector chỉ nhìn các frame đã gán nhãn. Các frame này vốn là keyframe đã được chọn trong CADICA; frame `unknown` bị loại hoàn toàn. Do đó:

- selector đang học chọn giữa các keyframe đã sàng lọc, không phải tìm frame bất thường trong video đầy đủ;
- chuỗi đưa vào GRU là chuỗi thưa với khoảng cách frame không đều;
- kết quả không đo được full-video recall và chịu selection bias từ quy trình gán nhãn CADICA.

Thiết kế này phù hợp để kiểm tra code, nhưng chưa đủ để chứng minh selector hoạt động trên luồng video thực tế.

### 5.9 Quy mô đánh giá quá nhỏ

Validation và test chỉ có 2 bệnh nhân mỗi phần. RL đạt TP=4, nhưng lần tốt nhất trong 20 baseline random cũng đạt TP=4. Vì thế chưa thể loại trừ khả năng kết quả tốt hơn random chỉ do ngẫu nhiên hoặc đặc thù bệnh nhân.

### 5.10 Metric và threshold chưa được hiệu chỉnh đầy đủ

Detector được chọn bằng F1 tại duy nhất score threshold 0,25 và IoU 0,5. Chưa có precision–recall curve, AP/mAP, threshold sweep hoặc kết quả bootstrap theo bệnh nhân. Cache hiện chỉ lưu thống kê sau threshold, không lưu raw boxes/scores, nên muốn đổi threshold phải chạy lại detector để tạo cache.

## 6. Những phần đang làm đúng

- Ground truth được chuyển đúng từ `xywh` sang `xyxy` và kiểm tra giới hạn ảnh.
- Ghép TP là một-một, nên prediction trùng không được cộng nhiều TP.
- GT trong frame bị bỏ vẫn nằm trong mẫu số recall.
- Chỉ frame positive/negative đã xác minh được dùng; `unknown` không bị coi nhầm thành negative.
- Split theo bệnh nhân và checkpoint/cache được khóa bằng hash để ngăn trộn split/model.
- Detector thực sự được đóng băng khi huấn luyện selector.
- Các baseline random và uniform dùng cùng K với RL.
- 22 kiểm thử tự động hiện đều đạt.

Vì vậy vấn đề hiện tại không phải pipeline “không chạy” hay cách ghép GT bị sai rõ ràng. Vấn đề là chất lượng teacher, quy mô dữ liệu và tín hiệu tối ưu chưa đủ tốt.

## 7. Thứ tự cải tiến đề xuất

1. **Nâng detector trước:** dùng toàn bộ tập đã gán nhãn, thêm augmentation, sampler theo bệnh nhân/video, scheduler, early stopping; sweep score threshold và kiểm tra anchor/kích thước ảnh.
2. **Đánh giá detector đúng chuẩn:** báo cáo AP50, AP50:95, precision–recall curve và bootstrap theo bệnh nhân, ngoài TP/FP/FN tại một threshold.
3. **Tạo reward tốt hơn:** bỏ budget penalty nếu đã ép đúng K; hoặc đổi sang K tối đa và cho phép chọn 0 frame. Chuẩn hóa reward/advantage, cân lại FP so với localization/recall sau khi xem phân bố từng thành phần.
4. **Cải thiện biểu diễn selector:** thử feature đa tỉ lệ từ backbone detector, crop/attention vùng nghi ngờ hoặc fine-tune encoder; thêm supervised warm-up bằng nhãn frame trước REINFORCE.
5. **Giảm phương sai RL:** nhiều episode hơn, entropy bonus, advantage normalization hoặc actor–critic; chạy nhiều seed.
6. **Thêm baseline mạnh:** supervised frame classifier/ranker dùng nhãn train, oracle detector-score top-K, ngoài uniform và random.
7. **Sau khi pilot ổn định:** thiết kế nhãn/evaluation cho toàn video; tuyệt đối không tự coi frame chưa gán nhãn là âm.

## 8. Kết luận

Pipeline đã truyền được feedback `detector → GT → reward → selector` đúng như mục tiêu thử nghiệm với detector đóng băng. Tuy nhiên detector chỉ thu hồi 3,75% box test ngay cả khi xem toàn bộ frame, nên reward quá yếu để selector học ổn định. Cần cải thiện detector và thiết kế tín hiệu học trước; chưa có cơ sở để quy kết kết quả thấp cho riêng thuật toán RL hoặc kết luận RL tốt hơn baseline.
