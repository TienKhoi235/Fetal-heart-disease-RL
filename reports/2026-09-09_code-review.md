# Review tiến trình dự án selector → detector

Ngày review: 09/09/2026. Repository: SonTung2308/Fetal-congetinal-heart-disease. Nhánh `main`, commit `e4e657c`.

## Kết luận

Dự án đã có nhiều thành phần thực nghiệm cho cả chọn frame và định vị tổn thương. Nhánh Kvasir đã tiến xa hơn nội dung README: từ phân loại frame bằng đặc trưng ImageNet, sang fine-tune ResNet18, chấm điểm toàn video, làm mượt, chọn frame theo ngân sách, thử RL và phát triển detector Faster R-CNN qua ba phiên bản.

Tuy nhiên, bản repo hiện tại chưa chứng minh được chất lượng của một pipeline selector → detector trên tập kiểm tra độc lập. Những điểm cần ưu tiên là nhãn chưa đầy đủ bị coi là âm tính, dùng test để chọn mô hình, rò rỉ giữa các tầng huấn luyện, và đánh giá hai tầng rời nhau. Đây là vấn đề về độ tin cậy của thí nghiệm trước khi là vấn đề chọn mạng mạnh hơn.

Mục tiêu siêu âm tim thai/trẻ em được hiểu theo mô tả hiện tại của người thực hiện. Code đang dùng nhãn tổn thương Kvasir để kiểm tra phương pháp; repo chưa cung cấp bằng chứng đánh giá phát hiện bất thường tim thai.

## Phạm vi và bằng chứng

- Đọc README, code của các nhánh EchoNet, Kvasir, Cholec80, các mô hình, reward, evaluation và tiện ích; kiểm tra cú pháp 71 file Python, bao gồm các file đã được Git theo dõi nhưng bị `.gitignore` che trong tìm kiếm mặc định.
- Kiểm tra lịch sử Git: ba commit; code ban đầu ngày 18/07/2026, phần lớn thử nghiệm Kvasir được thêm cùng commit ngày 30/08/2026. Thứ tự tiến triển bên dưới được suy ra từ quan hệ phụ thuộc, tên phiên bản và comment, không phải nhật ký chạy đầy đủ theo thời gian.
- Có log huấn luyện và hai checkpoint DSN trong `output_hybrid/sup/split0`. Không có video, metadata, H5 đặc trưng, checkpoint detector hoặc log thực nghiệm Kvasir ở bản checkout này. Thư mục `data` chỉ có `.DS_Store`.
- Thực hiện sáu kiểm tra nhỏ bằng dữ liệu giả lập/hàm tách từ code để xác nhận lỗi logic. Không huấn luyện lại hoặc đo accuracy trên dữ liệu thật. Môi trường Python kiểm tra hiện có NumPy và Pillow, chưa có PyTorch, torchvision, h5py, OpenCV.
- Không sửa mã nguồn dự án. Báo cáo này phân biệt kết quả trong log, số liệu trong comment và kết luận từ phân tích code.

Đường dẫn repo khi review: `<WORKSPACE>\Fetal-congetinal-heart-disease`. Các vị trí file bên dưới tính từ thư mục này, số dòng theo commit nêu trên.

## Dự án hiện gồm những nhánh nào?

| Nhánh | Thành phần đã có | Trạng thái có thể kết luận |
|---|---|---|
| EchoNet ban đầu | Temporal stacking 2.5D, nhãn Gaussian gần ED/ES, ResNet18, DSN BiLSTM/BiGRU, MSE + REINFORCE, xuất frame | Có code, log và hai checkpoint; còn lỗi split, preprocessing và ánh xạ frame |
| Kvasir, ảnh có nhãn | RGB → ResNet18 512 chiều → MLP/DSN; fine-tune CNN; chia theo video và 5-fold | Có nhiều baseline và script đánh giá, chưa có artifact kết quả Kvasir để đối chứng |
| Kvasir, video | Chấm điểm video lấy mẫu hoặc toàn bộ frame; làm mượt; top-k, threshold, peak; lan nhãn | Có đường xử lý video, nhưng giả định nhãn toàn video và một số metric chưa phù hợp |
| RL chọn frame | BiGRU hoặc Conv1d, Bernoulli keep/drop, reward segment recall trừ chi phí chọn | Có thuật toán; chưa đủ bằng chứng cho lợi ích RL vì split nhiều tầng và cách đánh giá |
| Detector | Faster R-CNN MobileNet → ResNet50-FPN-v2 → augmentation/freeze | Có train, save checkpoint và demo độc lập; chưa đánh giá đầy đủ pipeline |
| RL sau detector | Dịch/co giãn box, STOP, global search, box head, chọn proposal | Các hướng thăm dò; không phải selector chọn frame ở bước 1 |
| Cholec80 | Trích frame và phân loại 7 phase | Nhánh thử nghiệm riêng, chưa nối vào pipeline đang được mô tả |

README gọi hai giai đoạn là **feature extraction → RL summarization**, khác với hai giai đoạn **frame selector → lesion detector** hiện tại. README chưa giới thiệu các file Kvasir, detector, chuẩn dữ liệu hay quy trình đánh giá của hướng mới. `requirements.txt` được nhắc đến nhưng không có trong checkout.

## Đường đi của dữ liệu Kvasir

Các script dùng `metadata.csv`, `video_id`, `frame_number`, `finding_class` và tọa độ bbox; đó là nhánh Kvasir-Capsule. Bộ dữ liệu gốc có ảnh có nhãn, các video tương ứng với phần ảnh có nhãn và video chưa gán nhãn; ảnh có nhãn được công bố ở định dạng PNG. [Nguồn dữ liệu gốc](https://datasets.simula.no/kvasir-capsule/).

### Bước 1: chọn frame

1. `prepare_extract_kvasir.py`: đọc ảnh có nhãn, gom theo video và sắp theo số frame, trích ResNet18 ImageNet, lưu `kvasir_capsule.h5`. Đầu ra là chuỗi ảnh đã được chọn để gán nhãn, không phải toàn bộ timeline video.
2. `classify_kvasir.py`, `kfold_kvasir_h5.py`: MLP phân loại trên đặc trưng cố định. `scripts/_kvasir.py` chạy DSN cũ với H5 Kvasir.
3. `train_kvasir_cnn*.py`, `kfold_kvasir.py`: fine-tune ResNet18 với BCE có trọng số cân bằng lớp. `train_kvasir_cnn2.py` đã có validation và early stopping, là hướng tổ chức hợp lý hơn các script dùng test trực tiếp.
4. `prepare_extract_kvasir_video.py`: giữ toàn bộ frame được ghi trong metadata và thêm nền theo stride; lưu chỉ số gốc ở `frame_idx`. `build_full_labels.py` tạo nhãn cho mọi vị trí video; `kfold_video_savescore.py` chấm toàn video theo 5-fold.
5. `improve_kvasir_rl.py`: so CNN, smoothing và BiGRU có giám sát. BiGRU trong file này dùng BCE, không phải REINFORCE.
6. `segment_analysis*.py`, `peak_select.py`: thử lựa chọn theo threshold, top-k và đỉnh cục bộ. `build_curated*` và `kfold_curated*` bổ sung positive bằng lan nhãn rộng hoặc ±3 frame.
7. `rl_kvasir_selector.py`: BiGRU trên score, score làm mượt và vị trí; `rl_kv2.py`: Conv1d trên các bin 20 frame. Cả hai dùng REINFORCE với reward phủ segment và phạt ngân sách.
8. `demo_kvasir.py`: demo hiện tại dùng **fine-tuned score + smoothing w=9 + top 1%**, không dùng policy RL. Chỉ xuất top 20 ảnh để xem; chúng không nhất thiết bằng toàn bộ tập top 1%.

### Bước 2: định vị tổn thương

`detect_kvasir.py` huấn luyện Faster R-CNN MobileNet với một lớp foreground `lesion`. `detect_kvasir_v2.py` đổi sang ResNet50-FPN-v2, AdamW và cosine schedule. `detect_kvasir_v3.py` tiếp tục thử freeze backbone và tăng augmentation. Tất cả gom các finding được chọn vào một lớp lesion, không dự đoán riêng từng loại bệnh.

Các file `rl_detect_refine*`, `rl_global.py`, `rl_boxhead.py` thử cải thiện box. `rl_selector.py` chọn một proposal bằng REINFORCE; `rl_selector_v2.py` hồi quy IoU bằng MSE rồi chọn proposal có giá trị cao nhất. Về cách triển khai hiện tại, v2 là bộ dự đoán chất lượng proposal có giám sát; nên mô tả rõ điều này khi bàn về đóng góp RL.

## Các phát hiện ưu tiên cao

### 1. P1 — Detector chọn checkpoint trực tiếp theo test

Vị trí: `detect_kvasir_v2.py:50–73`; `detect_kvasir_v3.py:68–90`.

`evaluate()` dùng `te_items`, được gọi sau mỗi epoch. Checkpoint được lưu khi mean IoU trên tập này tăng, rồi in kết quả tốt nhất. Như vậy tập mang tên test đã đóng vai trò validation. Điểm tốt nhất không còn là ước lượng độc lập sau khi lựa chọn mô hình.

Các nhánh `rl_selector.py:53–58`, `rl_selector_v2.py:50–55`, `rl_detect_refine3.py:97–102`, `rl_boxhead.py:63–68` cũng giữ hoặc báo best trên test. Một số bảng còn ghép best IoU với DR của epoch cuối, khiến hai chỉ số không cùng một trạng thái mô hình.

Hướng xử lý: cố định train/validation/test theo video hoặc bệnh nhân; chọn epoch, threshold, augmentation và policy trên validation; đánh giá test sau khi cố định toàn bộ lựa chọn. Kết quả đã dùng để lựa chọn cấu hình nên được coi là kết quả phát triển.

### 2. P1 — Frame chưa có annotation bị biến thành negative

Vị trí: `build_full_labels.py:9–18`; `prepare_extract_kvasir_video.py:59–63`.

Code dùng `vl.get(i,0)`/`vlab.get(idx,0)`. Một frame không xuất hiện trong metadata bị gán 0 giống một frame đã được xác nhận bình thường. Bài báo gốc nói rõ ngay các “labelled videos” vẫn chứa nhiều frame chưa có nhãn. Vì vậy “không có annotation” không đủ để kết luận “không có tổn thương”. [Bài báo Kvasir-Capsule, phần Labelled videos](https://pmc.ncbi.nlm.nih.gov/articles/PMC8160146/).

Điều này làm precision, AUC, số lượng âm tính và phân tích false positive trên toàn video phụ thuộc một giả định chưa được xác nhận. Không thể kết luận trước mức sai lệch hay luôn sai theo một hướng. Recall trên positive đã gán nhãn vẫn có thể báo cáo nếu định nghĩa chính xác là recall của các annotation hiện có.

Hướng xử lý: giữ trạng thái positive, negative được xác nhận, và unknown; thêm `label_mask`. Chỉ tính các metric cần true negatives trên vùng có nhãn đáng tin cậy. Đánh giá độ bao phủ toàn video cần annotation bổ sung hoặc một tập audit do chuyên gia kiểm tra.

### 3. P1 — Hai tầng chưa được đánh giá nối tiếp trên đầu ra thật

Vị trí: `demo_kvasir.py:19–40`; `demo_detect_v3.py:12–27`; `detect_kvasir_v3.py:17–24`.

Demo detector đọc thẳng ảnh có nhãn bệnh và bbox từ metadata, chọn các video nhiều ảnh bệnh để minh họa. Nó không đọc danh sách frame selector đã chọn và không giới hạn demo vào video test. Do đó ảnh demo đẹp không chứng minh selector chọn đúng, cũng không chứng minh detector hoạt động trên false positives của selector.

Các detector hiện train và evaluate chỉ trên ảnh positive có bbox hợp lệ. Có background bên trong các ảnh này, nhưng không có đánh giá trên ảnh hoàn toàn âm tính mà selector có thể đưa xuống. Chỉ số đang tính là mean IoU của top-1 box và tỷ lệ ảnh có top-1 IoU ≥ 0.5; không phải mAP dù docstring bản v1 đề cập mAP.

Hướng xử lý: có manifest frame đầu ra bước 1 với `video_id`, `frame_idx`, score và split; detector nhận chính các frame đó. Đo cả bỏ sót của selector, chất lượng bbox có điều kiện và phát hiện end-to-end, cùng false positives trên ảnh/video âm tính có nhãn.

### 4. P1 — Rò rỉ giữa CNN và tầng học trên score/feature

Vị trí: `kfold_video_savefeat.py:54–75` → `improve_kvasir_rl.py:49–67`; tương tự `kfold_video_savescore.py:54–75` → `rl_kvasir_selector.py:34–58`, `rl_kv2.py:62–82`.

Producer lưu feature/score out-of-fold: mỗi video được suy luận bằng CNN không train trên chính video đó. Điều này đúng khi đánh giá trực tiếp CNN. Nhưng consumer lại chia fold để train một mô hình mới trên các feature/score đã lưu toàn cục.

Ví dụ tầng BiGRU test trên video A, train trên video B. Feature của B có thể được tạo bởi CNN đã train với nhãn A. Khi đó nhãn của outer-test A đã ảnh hưởng dữ liệu train của BiGRU. Việc “mỗi video có prediction out-of-fold” không tự động bảo đảm độc lập cho một tầng học tiếp theo. Ngoài ra, feature 512 chiều được tạo bởi các CNN fine-tune khác nhau có thể không đồng nhất về không gian biểu diễn.

Kiểm tra giả lập với cùng cách shuffle/split của code, 10 video và 5 fold: cả 8 video outer-train có producer đã thấy nhãn của outer-test. Đây là minh họa cấu trúc rò rỉ, không phải kết quả audit metadata thật.

Hướng xử lý: chia outer split một lần trước mọi huấn luyện; trong mỗi outer fold, CNN/feature extractor chỉ được học từ outer-train. Nếu cần out-of-fold prediction cho tầng selector, thực hiện inner folds bên trong outer-train. Không dùng CNN được train trên outer-test để tạo bất cứ đầu vào train nào.

### 5. P1 — Nhánh EchoNet có rò rỉ ngay ở feature extractor

Vị trí: `Extract_features/EchoNet-Dynamic/Temporal Stacking + Gaussian Label/train.py:57–72`; `scripts/script_us_vsumm_train_test.py:69–79`.

ResNet18 chia ngẫu nhiên theo ảnh, không theo video. Sau khi train/extract toàn bộ dữ liệu, DSN mới chia theo video. Vì vậy video test của DSN có thể đã đóng góp ảnh và nhãn trong lúc fine-tune ResNet18; các frame gần nhau cũng có thể nằm ở hai phần train/validation của CNN.

Hai Subset còn cùng trỏ đến một dataset. Gán `train_dataset.dataset.transform = train_transform`, rồi gán `val_dataset.dataset.transform = val_transform` khiến cả train cũng dùng val transform. Augmentation được khai báo nhưng bị ghi đè.

Hướng xử lý: chia bệnh nhân/video trước prepare/train/extract, và dùng dataset riêng hoặc wrapper transform riêng cho từng split.

### 6. P1 — F1 tóm tắt cũ không đo recall phát hiện bất thường

Vị trí: `scripts/evaluate.py:53–59`; `scripts/vsum_tools.py:9–25`.

Ground truth summary được tạo bằng cách lấy top-k của `gtscore` với cùng ngân sách như prediction. Với nhãn bệnh nhị phân, nếu positive ít hơn ngân sách, GT summary buộc phải chứa negative; nếu positive nhiều hơn, một phần positive bị loại khỏi target. Ties cũng quyết định tùy thứ tự sắp xếp. Vì hai summary có cùng kích thước, P, R và F1 bằng nhau như log không có nghĩa ba khía cạnh phát hiện đều tốt.

Kiểm tra trực tiếp hàm: video 100 frame với đúng 1 positive, ngân sách 15 frame. Dự đoán khớp target cho F1 = 100%, nhưng precision theo nhãn bệnh thật chỉ 1/15 = 6.67%. Đây là phản ví dụ cho cách diễn giải metric, không phải kết quả của mô hình dự án.

Hướng xử lý: giữ summary-overlap như metric riêng nếu cần cho ED/ES, nhưng phát hiện bất thường phải so trực tiếp với annotation bệnh, không ép ground truth có cùng ngân sách.

### 7. P1 — Mất ánh xạ về frame gốc ở nhánh EchoNet

Vị trí: `.../Temporal Stacking + Gaussian Label/extract.py:55–99`; `prepare_extract_khoi.py:86–111`; `scripts/vsum_tools.py:9–25`; `save_picked_frames.py:25–49`.

Sau lọc, H5 ghi `n_frames = số feature` và `picks = arange(...)`, không lưu chỉ số frame gốc. `generate_summary` bỏ qua `positions`; script xuất ảnh lại coi chỉ số summary là số frame trong video gốc. Với pediatric đã lọc, lỗi có thể lớn; với temporal stacking giữ toàn bộ frame vẫn có offset vì bỏ frame đầu/cuối.

Kiểm tra trực tiếp: ba score thuộc frame gốc 10, 20, 30; score cao nhất ở frame 20 nhưng `generate_summary` đánh dấu vị trí 1. Cần lưu `frame_idx`, số frame video gốc và timestamp, rồi dùng mapping khi export. Nhánh Kvasir full timeline của `kfold_video_savescore.py` có chỉ số liên tục nên không mặc nhiên mắc cùng lỗi này.

### 8. P1 — Train/evaluate của DSN dùng preprocessing khác nhau

Vị trí: `scripts/train_eval.py:54–59`; `scripts/evaluate.py:35–45`.

Train đưa feature H5 trực tiếp vào DSN. Evaluate lại chuẩn hóa theo mean/std toàn video rồi mới dự đoán. Đây là thay đổi phân phối đầu vào giữa học và đánh giá, có thể ảnh hưởng điểm số của nhánh DSN. Cần dùng cùng quy tắc preprocessing và lưu quy tắc đó cùng model.

## Các vấn đề quan trọng tiếp theo

### P2 — Tên “lesion recall” và reward segment đang dễ gây hiểu sai

- `improve_kvasir_rl.py:25–35` tính “LesRec” bằng việc tìm được ít nhất một positive trong một video có bệnh. Đây là tỷ lệ video positive có ít nhất một frame bệnh được giữ, không phải tỷ lệ mọi tổn thương độc lập được tìm thấy; cũng chưa đủ chứng minh khả năng chẩn đoán.
- `segment_analysis*.py`, `rl_kvasir_selector.py` gộp positive cách nhau ≤45 frame rồi tính hit nếu chọn bất cứ frame nào trong khoảng, kể cả lỗ hổng không có positive annotation. Kiểm tra: positive ở 0 và 40, chọn frame 20 vẫn được tính một segment hit.
- `rl_kv2.py` tính theo bin 20 frame. Chọn một bin chạm segment chưa chứng minh frame đại diện trong bin có tổn thương; cần quy tắc xuất frame và đánh giá lại tại frame thật.
- Một số phân tích chỉ dùng video có positive, nên không đo được hành vi trên video âm tính.
- `segment_analysis.py:7` quy 45 frame ≈1.5 giây mà không đọc FPS. Khi liên hệ khoảng gộp với thời gian, cần xác minh metadata/timestamp của video thực tế.

Giữ riêng ba metric: recall frame có nhãn; coverage các đoạn được định nghĩa rõ; tỷ lệ video positive có ít nhất một hit. Không dùng một tên chung cho cả ba.

### P2 — Lan nhãn chưa phải ground truth đã được chuyên gia duyệt

`build_curated_train.py:26–27` lấp khoảng giữa positive; `build_curated_narrow.py:13–18` lan ±3 frame nếu `g[j]==0`. Vì nhãn 0 đang gộp cả unknown và normal đã xác nhận, bản narrow không thực sự chỉ chọn frame chưa có nhãn như comment. Có thể tạo cùng một nội dung mang nhãn 0 ở dữ liệu gốc và nhãn 1 ở bản bổ sung.

Các script curated đã loại video test khỏi danh sách train bổ sung, là điểm đúng cần giữ. Vấn đề ở đây là độ tin cậy nhãn và nguồn gốc nhãn. Nên đánh dấu pseudo-label, bảo vệ negative đã xác nhận và đánh giá trên annotation độc lập với quy tắc lan nhãn.

### P2 — Augmentation detector v3 có thể làm ảnh và bbox không khớp

Vị trí: `detect_kvasir_v3.py:27–53`.

Khi scale/crop làm bbox quá nhỏ, code khôi phục bbox ban đầu nhưng giữ ảnh đã crop/flip. Kiểm tra bằng hàm jitter thật: bbox `[0,100,10,150]` sau crop mất hết chiều rộng, rồi fallback trở lại bbox ban đầu trên ảnh đã đổi. Đây là nhãn huấn luyện sai hình học.

Hướng xử lý: retry augmentation hoặc rollback cả ảnh lẫn bbox; quản lý target rỗng nếu thiết kế cho phép crop hết lesion. Không chỉ trả lại box gốc.

### P2 — Feature FPN cho RL bỏ qua transform của detector

Vị trí: `rl_detect_prep2.py:29–33`; `rl_select_prep.py:31–33`.

Code lấy prediction qua `net(imgs)` nhưng lấy FPN bằng `net.backbone(torch.stack(imgs))` trực tiếp trên tensor RGB 0–1 ở 336×336. Luồng chuẩn của torchvision thực hiện normalization/resize trước backbone. Do đó feature RL không phải feature trong cùng forward pass đã sinh detection. [GeneralizedRCNN](https://raw.githubusercontent.com/pytorch/vision/main/torchvision/models/detection/generalized_rcnn.py), [transform](https://raw.githubusercontent.com/pytorch/vision/main/torchvision/models/detection/transform.py).

Cần thống nhất transform và hệ tọa độ bbox/ROI với tensor thực sự dùng để trích feature; không chỉ thêm resize mà vẫn giữ nguyên hệ số hard-code `FS/W`. Mức ảnh hưởng định lượng chưa được đo vì không có checkpoint/dữ liệu Kvasir.

### P2 — AUC tự viết không xử lý score bằng nhau

Vị trí điển hình: `kfold_kvasir_h5.py:9–12`, `kfold_kvasir.py:37–40`, `train_kvasir_cnn2.py:34–37`; nhiều bản sao khác.

Code gán rank tuần tự thay vì average rank cho ties. Kiểm tra hai score đều 0.5: AUC trả 1.0 khi thứ tự nhãn là `[0,1]`, và 0.0 khi là `[1,0]`; giá trị đúng là 0.5. Không thể đo mức ảnh hưởng trên kết quả hiện có nếu thiếu prediction. Nên dùng implementation chuẩn với kiểm tra một lớp và ties.

### P2 — Ablation DSN trộn train và test

`eval_kvasir_ablation.py:16–29` chọn mọi video hỗn hợp trong H5 để đánh giá một checkpoint, không lọc theo test split của checkpoint. So sánh RL/uniform/random có thể chứa video train. Cần lưu split trong checkpoint/manifest và chỉ so sánh trên cùng tập held-out.

### P2 — Reward của DSN chưa chứa tín hiệu detector Kvasir

`prepare_extract_kvasir.py` không tạo `det_scores` và `det_class`. `scripts/train_eval.py:91–99` thay hai trường thiếu bằng 0, nên thành phần detection reward bằng 0. Với `sup`, mô hình vẫn học MSE từ gtscore và reward diversity/representativeness; không phải hoàn toàn không học. Nhưng không nên diễn giải `Rall` là đã tích hợp detector tổn thương trong pipeline Kvasir. Penalty tại dòng 60 hướng xác suất chọn trung bình về 0.5, trong khi inference dùng ngân sách khác, cần đưa vào ablation.

### P2 — Tái lập và chạy trên máy hiện tại còn thiếu

- Hầu hết script Kvasir chỉ tìm `*.jpg`; bản chuẩn công bố PNG. `prepare_extract_kvasir.py` hỗ trợ cả hai, nhưng các bước sau không đồng nhất. Chưa có dữ liệu thật để biết bản nhóm đã đổi định dạng hay chưa. Cần kiểm tra số file match metadata, không để train trên tập rỗng hoặc thiếu ảnh mà không báo rõ.
- Nhiều file đặt `dev='cuda'` và chạy DataLoader nhiều worker ở top-level, không có `if __name__ == '__main__'`. Cần xử lý CUDA availability và entry point trước khi chạy trên Windows. Nhánh EchoNet CNN lại chỉ chọn MPS/CPU.
- Nhiều script seed phép chia NumPy nhưng không seed Python random và PyTorch cho initialization/augmentation; “cùng seed split” không đồng nghĩa chạy lặp lại ra cùng kết quả.
- Các file `kfold_video_savefeat/savescore` lưu prediction nhưng không lưu checkpoint CNN từng fold, cấu hình hoặc fold membership. Demo không nhận một video mới và model đã lưu để chạy đầy đủ hai bước.
- `train.sh:6` xóa `output_hybrid`, trong đó hiện có log/checkpoint cũ. Không chạy script này trong đợt review. Nên dùng thư mục riêng theo run.
- `train.sh:36–38` gọi `scripts/evaluate.py --model ... --save-name ...`, nhưng file evaluate chỉ định nghĩa hàm và không có CLI tương ứng. Dòng này không thực hiện inference như comment; kết quả H5 nếu có đến từ lời gọi evaluate trong train.
- `scripts/train_eval.py`: `--resume` không gán `start_epoch`; `stepsize <= 0` không tạo scheduler nhưng vẫn gọi `scheduler.step()`; max epoch dưới 50 có thể dùng `Fscore` chưa được gán khi save. Đây là lỗi ở các nhánh cấu hình cụ thể, không phải khẳng định cấu hình mặc định nào cũng crash.
- `rl_select_prep.py` thiếu kiểm tra buffer rỗng ở lần flush cuối; có thể lỗi khi số ảnh là bội số batch. Hai H5 proposal/feature ghép bằng `img000001` theo thứ tự thay vì định danh ảnh; nên lưu filename và kiểm tra GT/video khi join.
- Các tiện ích KTS/visualization cũ còn giả định Python/API/schema trước đây; luồng `generate_summary` hiện là top-k, không gọi KTS hoặc knapsack. Có file tiện ích không có nghĩa chúng đang tham gia phương pháp.

## Những con số thực sự có thể xác nhận

| Bằng chứng | Nội dung | Giới hạn |
|---|---|---|
| `output_hybrid/sup/split0/log_Rall1e-05sup.txt` | DSN 1.57747M tham số, sup/Rall, 100 epoch, CPU; F45 từ 85.15% ở epoch 50 xuống 78.84% ở epoch 100 | Log nhánh cũ; không ghi dataset path, video split hoặc checksum, không dùng làm kết quả Kvasir |
| Hai checkpoint cũ | Tên chứa `ep49_F72.92` và `ep99_F68.83` | Theo code save hiện tại, trường F tại save trong train là F ở ngân sách 15%; không phải AUC/accuracy/lesion recall |
| Comment detector v2/v3 | v1 IoU 0.578, DR 71.8%; v2 IoU 0.590, DR 72.0%; demo v3 ghi IoU 0.610 | Chỉ là số ghi trong mã nguồn, chưa có log/checkpoint/prediction Kvasir để xác minh |
| Comment demo selector | Top 1% gắn ghi chú LesRecall 95% | Chưa có artifact xác minh; tên metric có thể là video-hit rate, không phải tất cả lesion |
| Comment RL chọn proposal | Một số baseline/oracle như 0.785, 0.814, 0.613 | Khác tập hoặc thiết lập; không được ghép thành một bảng so sánh chung |

Log cũ cho thấy reward tăng trong khi F45 giảm ở hai mốc cuối. Đây là dấu hiệu cần kiểm tra độ khớp giữa objective và evaluation; chỉ hai mốc này chưa đủ kết luận nguyên nhân là overfit hay do thành phần reward nào.

Không nên nhân “95% selector” với “DR detector” để báo chất lượng chung: các chỉ số khác đơn vị, khác tập và chưa đo trên đầu ra nối tiếp. Với cùng tập frame/lesion và định nghĩa hit thống nhất, pipeline chỉ thành công khi cả giữ đúng frame và định vị đúng; cần đo trực tiếp.

## Phần nên giữ lại

- Cách gom và chia theo video trong phần lớn baseline Kvasir, và validation riêng ở `train_kvasir_cnn2.py`.
- Các baseline từ đơn giản đến phức tạp: feature cố định, fine-tune, smoothing, temporal model, RL. Đây là cơ sở tốt cho ablation nếu thống nhất split và nhãn.
- Việc chuyển từ ảnh đã gán nhãn sang video dài và quan tâm ngân sách/coverage; sát mục tiêu giảm lượng frame phải xử lý hơn chỉ báo accuracy.
- Các phép thử oracle trên proposal hoặc box perturbation hữu ích để đo tiềm năng cải thiện, miễn ghi rõ oracle không phải phương pháp chạy được khi thiếu ground truth.
- Detector và selector đã có code đủ cụ thể để xây dựng lại một baseline hai bước có thể tái lập, không cần bắt đầu từ đầu.

## Thứ tự công việc đề xuất

1. **Chốt protocol dữ liệu:** inventory ảnh/video/metadata, mapping lớp, PNG/JPG, frame numbering, FPS/timestamp, annotation mask, nhiều bbox nếu có, đơn vị bệnh nhân/video. Lưu manifest có version.
2. **Chốt split dùng chung cho toàn pipeline:** train/val/test hoặc outer CV; không fine-tune backbone trên outer-test. Lưu split và provenance cho feature/score/checkpoint.
3. **Sửa lỗi làm sai phép đo:** GT summary, frame mapping, train/eval normalization, AUC ties, segment definition và augmentation bbox. Chốt test trước khi chạy lại.
4. **Tạo baseline end-to-end:** ResNet18 fine-tune + smoothing/top-k → Faster R-CNN trên frame thực sự được chọn. So detector chạy mọi frame trên cùng video held-out; ghi thời gian tổng gồm cả CNN selector, không chỉ số frame detector giảm.
5. **Đánh giá selector đúng mục tiêu:** recall trên positive annotation, precision trên tập có nhãn, coverage theo đoạn định nghĩa rõ, video-hit rate, số frame được giữ và missed findings. Có cả video âm tính được xác nhận.
6. **Đánh giá detector và pipeline:** AP50/AP@[.5:.95] khi bộ nhãn đủ phù hợp; mean IoU/DR như chỉ số bổ sung; end-to-end recall và false positives. Báo cáo theo loại finding, video và khoảng bất định ở đơn vị độc lập phù hợp.
7. **Sau baseline mới đánh giá đóng góp RL:** cùng split, nhãn, backbone, budget, threshold selection và điều kiện test. RL chọn frame và RL chỉnh box là hai giả thuyết nghiên cứu riêng; không cần áp dụng RL ở cả hai để có một câu hỏi nghiên cứu rõ.
8. **Cập nhật README và lưu kết quả:** mô tả pipeline mới, lệnh chạy, dependencies, sơ đồ input/output, bảng thí nghiệm và link artifact có kiểm soát. Chọn cấu hình để triển khai tiếp phải dựa trên log có provenance, không chỉ comment “v3”.

Kvasir là bằng chứng kiểm tra phương pháp trên dữ liệu nội soi. Để tiến tới mục tiêu tim thai/trẻ em, cần thống nhất với nhóm hướng dẫn mục tiêu bất thường cụ thể, đơn vị đánh giá, loại nhãn và dữ liệu siêu âm đích. Nhãn ED/ES hiện có trong nhánh cũ chỉ dẫn vị trí thời điểm, không tự cung cấp nhãn loại bất thường hoặc vùng tổn thương tim.

## Dữ liệu cần bổ sung để review kết quả nghiên cứu sâu hơn

Các báo cáo `BAOCAO_*.md`/`KICHBAN_*.md` bị ignore, log Kvasir, prediction từng video, split dùng trong run, checkpoint CNN/detector và bản mô tả annotation sẽ giúp xác định biến thể nào thực sự đã chạy tốt. Nếu các file này đang ở máy khác hoặc một thư mục khác của nhóm, review hiện tại không phản ánh phần tiến độ chưa được đưa vào repo.

## Kết quả kiểm tra nhỏ đã thực hiện

| Kiểm tra | Kết quả |
|---|---|
| Parse 71 file Python | Không có lỗi cú pháp; một cảnh báo escape sequence ở `scripts/parse_log.py` |
| GT top-k với 1 positive/100 frame, budget 15% | F1 summary 1.0 dù pathology precision 0.0667 |
| Mapping score đến frame gốc [10,20,30] | Hàm chọn index 1 thay vì original frame 20 |
| AUC của hai score bằng nhau | Trả 1.0 hoặc 0.0 theo thứ tự nhãn, đúng phải 0.5 |
| Positive ở 0 và 40, chọn khoảng trống 20 | Được tính segment hit dù không chọn positive annotation |
| Nested split giả lập 10 video/5-fold | 8/8 feature producer của outer-train đã train với nhãn outer-test |
| Crop bbox ở biên trong detector v3 | Bbox bị crop hết rồi khôi phục box gốc trên ảnh vẫn đã crop |

Các kiểm tra trên xác nhận hành vi code trong những tình huống cụ thể; không thay thế đánh giá mô hình với dataset thực tế.
