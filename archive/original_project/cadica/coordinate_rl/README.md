# Thử nghiệm RL định vị box trực tiếp trên CADICA

Nhánh này **độc lập** với pipeline `selector → Faster R-CNN` trong `cadica/`. Không xoá hoặc sửa checkpoint detector/selector cũ. Mục tiêu là kiểm tra đề xuất dùng RL cho bước định vị, chưa phải mô hình đủ chất lượng để dùng thực tế.

## Thiết kế

- Mỗi episode bắt đầu bằng box gần phủ toàn ảnh. Agent quan sát ảnh gốc, crop ở box hiện tại và bốn tọa độ chuẩn hoá; chọn trong 4 hành động zoom về góc, 4 dịch chuyển, mở rộng, chốt box, hoặc bỏ qua ảnh. Tối đa 16 bước, tối đa **một box/frame**.
- Reward train dựa trên thay đổi IoU, khoảng cách tâm và thưởng/phạt khi chốt box. GT chỉ vào môi trường train để tính reward và vào đánh giá; `run_policy` không nhận GT.
- Mạng sử dụng các thành phần Rainbow DQN: Double DQN, dueling network, prioritized replay, n-step return, distributional C51 và noisy layers. Có thêm replay từ quỹ đạo GT-guided ở **train only**; biến thể dương tính dùng thêm imitation loss.
- Chia train/validation/test theo bệnh nhân từ manifest có sẵn. Chỉ dùng frame được xác nhận nhãn, không đổi frame `unknown` thành âm tính. Chọn checkpoint theo validation, test chỉ đánh giá sau cùng.

## Cách chạy

Từ thư mục gốc repo, trong môi trường Python có PyTorch, torchvision, Pillow và NumPy:

```powershell
python -m unittest cadica.coordinate_rl.test_coordinate_rl -v
python -m cadica.coordinate_rl.run --help
```

Pilot gồm ba cấu hình, cùng seed 42. Đường dẫn checkpoint Faster R-CNN chỉ dùng để **đối chiếu**, không dùng tạo reward hay cập nhật agent:

```powershell
python -m cadica.coordinate_rl.run --manifest runs/cadica/small12_manifest.json --parent-manifest runs/cadica/manifest.json --detector runs/cadica/full_detector_improved_e15/detector.pt --out runs/cadica/coordinate_rainbow_guided_seed42 --train-frames 240 --val-frames 80 --test-frames 80 --episodes 1000 --eval-every 100 --demo-frames 240 --demo-updates 1000 --random-seeds 10
python -m cadica.coordinate_rl.run --manifest runs/cadica/small12_manifest.json --parent-manifest runs/cadica/manifest.json --detector runs/cadica/full_detector_improved_e15/detector.pt --out runs/cadica/coordinate_rainbow_positive_forced_seed42 --train-frames 120 --val-frames 40 --test-frames 40 --episodes 1000 --eval-every 100 --demo-frames 120 --demo-updates 1000 --imitation-weight 0.5 --positive-only --random-seeds 10
```

`--positive-only` là bài toán **định vị với thông tin sẵn rằng ảnh có tổn thương**; bỏ hành động abstain và buộc xuất box khi hết bước. Nó không phải bài toán detector đầy đủ và không được dùng để báo cáo độ đặc hiệu.

## Kết quả pilot, IoU ≥ 0,5

| Thiết lập | Test | RL TP / FP | RL recall | Faster R-CNN TP / FP, cùng frame |
|---|---:|---:|---:|---:|
| Dương + âm | 80 frame, 56 GT box | 0 / 0; bỏ qua cả 80 frame | 0% | 14 / 28 |
| Chỉ dương, buộc xuất box | 40 frame, 56 GT box | 0 / 40 | 0% | 14 / 17 |

Random policy cũng đạt 0 TP trên các cấu hình này. Ở test dương tính, **oracle chọn hành động bằng GT** đạt 33/40 frame có box IoU ≥ 0,5; con số này chỉ chứng minh không gian hành động có thể chạm tới nhiều box, tuyệt đối không phải hiệu năng suy luận hoặc baseline công bằng. Agent được học có mean IoU 0,041, max IoU 0,445.

Diễn giải: kết quả hiện tại **không ủng hộ thay detector cũ bằng RL**. Trên dữ liệu pilot ít bệnh nhân, tín hiệu thưởng thưa và GT tổn thương nhỏ, agent dễ học bỏ qua hoặc di chuyển thiếu chính xác. Việc nén ảnh xuống 64×64 và giới hạn một box/frame cũng có thể làm mất thông tin và làm giảm trần recall khi một frame có nhiều GT. Cần ablation nhiều seed, tăng dữ liệu và đặc trưng ảnh, xem ảnh dự đoán sai, thử reward/khởi tạo tốt hơn trước khi đánh giá tiếp. Chưa có bằng chứng chuyển được sang siêu âm tim thai.

Chi tiết từng dự đoán, lịch sử validation và checkpoint lưu trong `runs/cadica/coordinate_rainbow_*/`; không dùng các file test để tinh chỉnh siêu tham số sau khi nhìn kết quả.

Tham khảo phương pháp: [Rainbow](https://arxiv.org/abs/1710.02298), [Active Object Localization](https://openaccess.thecvf.com/content_iccv_2015/papers/Caicedo_Active_Object_Localization_ICCV_2015_paper.pdf).

## Kvasir-Capsule pilot (RGB)

Nguồn là `kvasir-capsule-labeled-images` gồm các gói ảnh theo lớp. File `metadata.csv` chính thức phải được tải riêng: [OSF Kvasir-Capsule](https://osf.io/dv2ag/), file `metadata.csv` (`https://osf.io/download/kzc8w/`). Không dùng tên thư mục lớp làm GT box. Script `prepare_kvasir.py` đổi bốn góc annotation sang `xyxy`, loại box ngoài ảnh, lấy các lớp bệnh lý có box và `Normal clean mucosa` làm âm tính, chia **theo video nguồn**. Bản pilot seed 42 dùng 11/3/3 video cho train/val/test, 600/80/80 frame; 108 box nguồn vượt kích thước 336×336 bị loại, không âm thầm clip.

```powershell
python -m cadica.coordinate_rl.prepare_kvasir --metadata PATH_TO_METADATA.csv --archives PATH_TO_labelled_images --out PATH_TO_PILOT --train-frames 600 --val-frames 80 --test-frames 80 --seed 42
python -m cadica.coordinate_rl.run --manifest PATH_TO_PILOT/manifest.json --out runs/kvasir_capsule_coordinate_rainbow_rgb96_seed42 --train-frames 600 --val-frames 80 --test-frames 80 --episodes 1200 --eval-every 100 --demo-frames 600 --demo-updates 1000 --imitation-weight 0.5 --replay-capacity 6000 --image-mode RGB --observation-size 96 --random-seeds 10
python -m cadica.coordinate_rl.run --manifest PATH_TO_PILOT/manifest.json --out runs/kvasir_capsule_coordinate_rainbow_positive_rgb96_seed42 --train-frames 300 --val-frames 40 --test-frames 40 --episodes 1200 --eval-every 100 --demo-frames 300 --demo-updates 1000 --imitation-weight 0.5 --positive-only --replay-capacity 6000 --image-mode RGB --observation-size 96 --random-seeds 10
```

| Test, IoU ≥ 0,5 | TP / FP | Recall | Hành vi |
|---|---:|---:|---|
| 40 dương + 40 âm; 40 GT | 0 / 0 | 0% | Bỏ qua cả 80 ảnh |
| 40 dương, buộc xuất box; 40 GT | 0 / 40 | 0% | Mean IoU 0,074; thường chốt quá sớm |

Trong kiểm tra GT-guided trên 40 ảnh dương tính, một heuristic dùng GT để chọn hành động đạt 37/40 frame có IoU ≥ 0,5; đây **không phải** hiệu năng agent. Baseline random 10 seed đạt trung bình 0,3 TP/40 ảnh dương tính. Không có detector Kvasir được huấn luyện làm baseline trong lần thử này. Ngoài ra, video-grouped split có 7/40 test dương thuộc hai lớp không xuất hiện ở train; 33 ảnh còn lại thuộc lớp đã thấy ở train nhưng agent cũng không tìm được box đúng. Kết luận giới hạn ở pilot một seed, không đại diện toàn bộ dataset hay bài toán siêu âm tim thai.

## Thử khắc phục hành vi bỏ qua và chốt sớm

Các cờ mới là **tùy chọn**; mặc định vẫn giữ reward và hành động của các lượt chạy trước. `--reward-profile shaped` phạt bỏ sót ảnh dương nặng hơn, giảm thưởng bỏ qua ảnh âm và tăng tín hiệu khi box tiến gần GT. `--min-trigger-steps` và `--min-abstain-steps` khóa hành động kết thúc trong vài bước đầu ở cả inference lẫn Bellman backup. `--persistent-demos` giữ quỹ đạo GT-guided ở buffer riêng để không bị các episode online ghi đè. Với `--positive-only`, checkpoint được chọn theo TP rồi mean IoU validation.

Trên **đúng các split seed 42 đã dùng ở trên**, pilot cải tiến cho kết quả:

| Bài toán | Trước | Sau | Nhận xét |
|---|---:|---:|---|
| CADICA, 40 ảnh dương, 56 GT | 0 TP; mean IoU 0,041 | 0 TP; mean IoU 0,019 | Xấu hơn |
| Kvasir, 40 ảnh dương, 40 GT | 0 TP; mean IoU 0,074 | 1 TP; mean IoU 0,084 | Tăng rất nhỏ, chưa ổn định |
| Kvasir, 40 dương + 40 âm | 0 TP, 0 FP; bỏ qua 40/40 ảnh dương | 0 TP, 2 FP; bỏ qua 39/40 ảnh dương | Reward mới chưa khắc phục bỏ qua |
| Kvasir dương + âm, khóa thêm abstain 4 bước | — | 0 TP, 2 FP; bỏ qua 38/40 ảnh dương | Chỉ trì hoãn hành động bỏ qua |

Chạy cải tiến dương tính với `--positive-only --min-trigger-steps 4 --reward-profile shaped --persistent-demos --demo-fraction 0.5 --imitation-weight 1.0`, 1.600 episode và 1.500 demo update. Lượt dương–âm Kvasir dùng 1.200 episode và 1.000 demo update, thêm `--min-abstain-steps 4` ở ablation cuối. Kết quả nằm ở các thư mục `runs/cadica/coordinate_rainbow_positive_shaped_seed42/` và `runs/kvasir_capsule_coordinate_rainbow_*shaped*_seed42/`.

Đây là **thí nghiệm khám phá một seed**, đồng thời thay đổi reward, action mask, demo sampling và ngân sách huấn luyện; không thể quy mức chênh lệch cho riêng thành phần nào. Sau khi đã xem test, không nên tiếp tục điều chỉnh trên cùng test rồi coi đó là kết quả xác nhận. Bước hợp lý tiếp theo là khóa cấu hình theo validation, dùng encoder ảnh mạnh hơn và đánh giá trên test mới hoặc nhiều split/seed.

## Thử nghiệm behavior cloning + curriculum + ResNet-18

Nhánh Rainbow có thêm các cờ tùy chọn `--bc-updates`, `--curriculum-episodes`, `--encoder resnet18`, `--encoder-weights` và `--freeze-encoder`. Agent học bắt chước quỹ đạo GT trên **train** trước, sau đó học RL từ các cửa sổ gần tổn thương rồi dần quay về điểm xuất phát toàn ảnh. ResNet-18 tiền huấn luyện trích đặc trưng chung cho ảnh toàn cảnh và crop; RL vẫn quyết định chuỗi hành động và box cuối. Các cấu hình mặc định và pipeline cũ không thay đổi.

Trên cùng test seed 42, bản tốt nhất đạt **1/40 TP, mean IoU 0,050** ở Kvasir dương tính, so với bản Rainbow shaped trước là **1/40 TP, mean IoU 0,084**. Trên CADICA dương tính, bản mới vẫn **0/56 TP**, mean IoU tăng nhẹ từ 0,019 lên **0,025**. Như vậy cải tiến chưa làm tăng số box đúng. Loss bắt chước thấp nhưng validation vẫn yếu, gợi ý mô hình ghi nhớ quỹ đạo train và không tổng quát hóa được. Bước tiếp theo nên thử policy liên tục bằng PPO/SAC hoặc biểu diễn tọa độ theo coarse-to-fine, thay vì tiếp tục tinh chỉnh reward cho action rời rạc hiện tại.

## Mô hình lai: detector đề xuất, RL tinh chỉnh

`--hybrid-refinement` dùng box có điểm cao nhất từ Faster R-CNN cố định làm cửa sổ ban đầu; Rainbow DQN chỉ tinh chỉnh box hoặc chốt ngay. Nếu detector không có proposal, hệ thống giữ quyết định không dự đoán thay vì cho RL bắt đầu từ toàn ảnh. Việc có dùng RL hay không được chọn hoàn toàn trên validation: RL chỉ được bật khi cặp `(TP, mean IoU)` cao hơn proposal gốc.

Pilot CADICA dương tính seed 42 cho thấy proposal gốc đạt **16 TP/56 GT**, 17 FP, 7 ảnh không có proposal và mean IoU 0,291. Policy tốt nhất đạt 17 TP trên validation, thấp hơn 18 TP của proposal gốc; trên test nó chốt ngay ở bước đầu và giữ **16 TP**, không tạo cải thiện định vị có ý nghĩa. Vì vậy safety gate chọn **giữ proposal detector**, không bật RL. Kết quả cho thấy mô hình lai an toàn hơn RL tìm từ toàn ảnh, nhưng Rainbow hiện tại chưa đem lại lợi ích bổ sung.

Hai biến thể tiếp theo nằm trong `hybrid_ppo.py` và `hybrid_bandit.py`. PPO liên tục có lúc tăng validation 1 TP nhưng không lặp lại trên test; khi tăng train từ 120 lên 600 frame, test giảm từ 16 xuống 14 TP. Top‑5 detector chứa box đúng trên 21/40 ảnh test (oracle dùng GT), nhưng bandit học chọn proposal không vượt top‑1 trên validation. Safety gate cuối dùng điều kiện Pareto: chỉ bật RL khi cả TP và mean IoU không giảm, đồng thời ít nhất một chỉ số tăng. Vì vậy cấu hình triển khai an toàn vẫn là detector top‑1.
