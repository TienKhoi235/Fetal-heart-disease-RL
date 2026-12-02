# CADICA: frozen detector -> RL frame selector

Thử nghiệm mới dùng RL định vị box **trực tiếp** nằm riêng tại [coordinate_rl/README.md](coordinate_rl/README.md); pipeline selector → detector trong tài liệu này vẫn được giữ nguyên.

Nhánh thực nghiệm độc lập, giữ nguyên pipeline Kvasir cũ. Pipeline đã được chạy thử trên bản CADICA cục bộ với split theo bệnh nhân; kết quả pilot vẫn chỉ có ý nghĩa kỹ thuật, không phải kết luận lâm sàng.

## 1. Phạm vi nghiên cứu

[Bài báo CADICA](https://arxiv.org/abs/2402.00570) mô tả chụp mạch vành bằng X-quang, không phải siêu âm tim thai. Đây là bộ dữ liệu để kiểm chứng phương pháp; kết quả không trực tiếp chứng minh khả năng phát hiện bệnh tim bẩm sinh.

[Nguồn dữ liệu chính thức, phiên bản 5](https://data.mendeley.com/datasets/p9bpx9ctcv/5) cung cấp ảnh theo bệnh nhân/video, keyframe do chuyên gia chọn và box dạng `x y w h`. Có thể có nhiều tổn thương trên một frame. Kiểm tra phiên bản tải vì số video có thể thay đổi.

Lựa chọn hiện tại của chủ dự án: **huấn luyện detector trước rồi đóng băng; chỉ cập nhật RL selector**. Đây là thiết kế thí nghiệm mới của dự án, không phải thuật toán được sao chép từ bài báo CADICA.

## 2. Vòng huấn luyện

1. Tạo manifest, chia bệnh nhân một lần thành train/validation/test (~70/15/15).
2. Huấn luyện Faster R-CNN ResNet50-FPNv2, 2 lớp gồm background và lesion. Tạm gộp cả bảy mức hẹp trong nhãn thành lesion, giữ nguyên nhãn gốc trong manifest. Đây không phải phân loại hẹp có ý nghĩa lâm sàng theo ngưỡng phần trăm.
3. Chọn checkpoint detector bằng F1 hoặc AP50 trên validation. Chế độ cải tiến chạy detector một lần rồi quét confidence threshold trên validation; không dùng test để chọn checkpoint/threshold.
4. Đóng băng detector (`eval`, không gradient); mặc định trích đặc trưng ảnh bằng ResNet18 ImageNet cố định. Có thể thử encoder fine-tune CADICA hoặc đặc trưng FPN của detector. Chạy detector trên mọi **candidate có nhãn xác nhận**, so bbox dự đoán với GT và lưu thống kê reward.
5. Selector BiGRU nhận đặc trưng ảnh và vị trí frame gốc; lấy mẫu K frame không lặp. Reward của tập frame đã chọn cập nhật selector bằng REINFORCE, baseline là reward của lựa chọn greedy hiện tại. Lặp qua các video/epoch. Detector không cập nhật.
6. Chọn checkpoint selector theo reward validation. Sau khi chốt cấu hình, chạy test một lần và so với uniform/random cùng K; detector trên tất cả candidate là đối chứng riêng không cùng ngân sách.

Vì detector cố định, chạy độc lập từng ảnh, không augmentation ngẫu nhiên khi tính reward, lưu thống kê trước tương đương gọi lại detector cho các frame đó trong mỗi episode. Cache không đo được thời gian suy luận thực tế.

Đây là lựa chọn tập frame offline: BiGRU thấy cả chuỗi candidate trước khi chọn. Nó chưa phải tác tử online xem frame tuần tự hoặc cập nhật trạng thái từ bbox sau từng hành động. Vòng lặp hiện tại là **chọn -> reward -> cập nhật policy -> chọn lại ở episode tiếp theo**.

## 3. Giới hạn quan trọng của nhãn

- `selectedVideos` là lựa chọn video của chuyên gia, không phải kết quả selector RL.
- GT box xác nhận frame dương tính. Keyframe thuộc `nonlesionVideos.txt` xác nhận frame âm tính.
- Không có GT ở frame khác: ghi `unknown`, **không biến thành ảnh bình thường**.
- Prototype chỉ train/evaluate trên candidate có nhãn xác nhận. Frame unknown vẫn có mặt trong manifest, nhưng không được dùng tính reward.
- Parser dừng nếu keyframe của video lesion thiếu box, box vượt ảnh, ID mâu thuẫn hoặc định dạng chưa được hỗ trợ. Phải kiểm tra dữ liệu, không sửa bằng cách mặc định thiếu GT là âm tính.
- Chưa xác minh quy ước tọa độ 0-based/1-based trên file tải thật. Phải vẽ box đè lên một số ảnh trước huấn luyện; không tự động trừ 1 hay cắt box ngoài ảnh.

Do đó không báo cáo kết quả là recall trên toàn video hoặc recall tổn thương giải phẫu duy nhất. Cùng một tổn thương xuất hiện qua nhiều frame được tính thành nhiều **box annotation instances**. Để kiểm chứng lọc toàn video cần protocol nhãn bổ sung, đặc biệt cho các frame chưa được chú thích.

## 4. Reward ban đầu

Với N candidate có nhãn, tổng G box GT trên **toàn bộ N frame**, tập S được chọn:

```text
R(S) = sum(matched IoU on S) / max(G, 1)
     + TP(S) / max(G, 1)
     - 0.25 * FP(S) / N
     - 0.10 * |S| / N
```

Mặc định confidence >= 0.25, TP cần IoU >= 0.50. Box được ghép một-một theo confidence; dự đoán trùng không nhận thêm credit. Thành phần IoU mềm dùng phép ghép riêng, có thể nhận tín hiệu khi IoU chưa đủ TP; đó là utility phục vụ reward, **không phải AP**.

Không chỉ chia cho GT của frame đã chọn: những box bị bỏ qua vẫn nằm trong mẫu số và làm giảm recall. Ảnh âm tính được phạt nếu detector báo nhầm.

Áp dụng `K = max(1, floor(budget * N))`, mặc định budget = 0.15. Với N rất nhỏ, tỷ lệ thực tế có thể vượt 15%; báo cáo luôn có số lượng/tỷ lệ thực. Chọn đúng K giúp so sánh công bằng, nhưng vẫn buộc chọn ít nhất một frame ở video âm tính. Hành động không chọn frame nào và ngân sách thích ứng là hướng mở rộng, chưa triển khai.

Ở K cố định, hạng phạt ngân sách là hằng số trong một video; chính ràng buộc K mới kiểm soát số frame. Reward hiện tại cộng theo frame, nên đây là bài toán chọn subset có feedback kiểu contextual bandit; nên bổ sung baseline supervised ranking/distillation trước khi kết luận RL cần thiết. Chưa có thành phần giảm trùng lặp theo tổn thương giải phẫu.

Các trọng số là cấu hình khởi đầu, chưa tối ưu. Nếu thay reward/ngưỡng phải tái tạo artifact tương ứng và chỉ điều chỉnh dựa trên train/validation, không test.

## 5. Cài và chạy

Chạy từ thư mục gốc repository. Dùng Python 3.10+ và môi trường riêng. Cặp đã kiểm thử CPU: torch 2.7.1 / torchvision 0.22.1. Với NVIDIA, chọn bộ cài tương thích GPU/driver từ [PyTorch](https://pytorch.org/get-started/locally/), rồi xác minh tensor và detector forward trên GPU trước buổi train. Môi trường kiểm thử hiện tại chỉ cài CPU, không dùng được CUDA dù máy có GPU.

```powershell
python -m venv .venv-cadica
.\.venv-cadica\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv-cadica\Scripts\python.exe -m pip install -r cadica/requirements.txt
```

Các lệnh dưới dùng `python` của môi trường đã kích hoạt. Thay `D:\datasets\CADICA` bằng đường dẫn thật. `runs/cadica` chỉ là đường dẫn ví dụ đầu ra; không dùng lại thư mục run đã có. Các lệnh có thể tải pretrained weights từ nguồn torchvision vào bộ nhớ đệm; nếu muốn giữ trong dự án, đặt `$env:TORCH_HOME` vào thư mục con trước khi chạy.

```powershell
python -m cadica.data --root "D:\datasets\CADICA" --out runs/cadica/manifest.json
python -m cadica.run train-detector --manifest runs/cadica/manifest.json --out runs/cadica/detector --epochs 20 --batch-size 2 --workers 0 --amp --augment --patient-balanced --small-anchors --threshold-sweep --selection-metric ap50 --patience 5
python -m cadica.run cache --manifest runs/cadica/manifest.json --detector runs/cadica/detector/detector.pt --out runs/cadica/feedback.pt --batch-size 2 --amp
python -m cadica.run train-selector --cache runs/cadica/feedback.pt --out runs/cadica/selector --budget 0.15 --epochs 50 --episodes 8
python -m cadica.run evaluate --cache runs/cadica/feedback.pt --selector runs/cadica/selector/selector.pt --out runs/cadica/test.json --random-seeds 10
```

Manifest đầu tiên cần audit: số bệnh nhân, ảnh positive/negative/unknown, số box từng split; train và validation phải có GT dương tính. Adapter có stratification theo bệnh nhân và tập pilot có thể được lấy trong từng split đã khóa bằng `python -m cadica.subset`. Không thử nhiều seed rồi chọn theo kết quả test. Script cố ý hỗ trợ workers=0 và main guard để phù hợp Windows. Nếu GPU thiếu bộ nhớ, giảm batch-size xuống 1.

Artifacts gắn mã SHA-256 của manifest, detector và cache để phát hiện dùng nhầm split/checkpoint. Không sửa manifest sau khi huấn luyện detector. Chỉ nạp checkpoint từ nguồn tin cậy; mã dùng `weights_only=True`. Chưa hỗ trợ resume optimizer giữa run.

## 6. Suy luận ảnh/video mới không cần GT

```powershell
python -m cadica.infer --frames "D:\one_video\input" --selector runs/cadica/selector/selector.pt --detector runs/cadica/detector/detector.pt --out runs/cadica/prediction
```

Đầu vào là ảnh của **một video**, tên kết thúc bằng chỉ số frame gốc duy nhất. Selector chọn bằng ảnh; detector chỉ chạy trên ảnh đã chọn. Xuất JSON box/confidence và ảnh vẽ box. Không so GT, không tính reward, không tự cập nhật RL. Đặc trưng ảnh vẫn cần tính cho tất cả frame; vì vậy giảm số lần gọi detector chưa đồng nghĩa tăng tốc toàn pipeline.

Chạy trên toàn bộ frame video mới là đổi phân phối so với tập keyframe có nhãn dùng huấn luyện. Lệnh có thể chạy nhưng khả năng này **chưa được kiểm chứng**. Không dùng các box này làm kết luận y khoa.

## 7. Kiểm thử và tiêu chí báo cáo

```powershell
python -m unittest discover -s cadica/tests -v
```

Kiểm thử dùng ảnh/GT/đặc trưng giả lập, không tải pretrained weights. Bao gồm: giữ frame ID, nhiều box, unknown không phải negative, split bệnh nhân, reward trên toàn candidate, hard K, gradient, frozen detector, học một bài toán reward giả lập, checkpoint roundtrip, train-only normalization, forward detector với target rỗng.

Trước báo cáo nghiên cứu: chạy nhiều seed selector, so baseline cùng K trên cùng patient split, báo precision/annotated-box recall cùng phần trăm frame đã chọn. Validation detector hiện có AP50 và threshold sweep; vẫn cần bổ sung AP50:95, bootstrap theo bệnh nhân và đo latency toàn pipeline. `test.json` cung cấp reward, TP/FP/FN, precision/recall trên candidate xác nhận và các seed random. Đối chứng all-frames không phải oracle có nhãn và không được so như cùng chi phí.

Detector và selector dùng cùng train-patient pool có thể khiến selector học điểm mạnh do teacher đã thấy ảnh. Validation/test tách bệnh nhân kiểm tra phần nào vấn đề đó; thiết kế teacher cross-fitting là hướng kiểm chứng thêm, không được giả vờ đã thực hiện.
