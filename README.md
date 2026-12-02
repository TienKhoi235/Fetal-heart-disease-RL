# Định vị tổn thương trong ảnh y khoa bằng học tăng cường

Dự án nghiên cứu khoa học sinh viên: dùng học tăng cường (RL) để tìm bounding box của vùng tổn thương, so với một mô hình học có giám sát. Mục tiêu cuối là video siêu âm tim thai; hiện phương pháp mới được kiểm chứng trên Kvasir Capsule (nội soi viên nang) và CADICA (chụp mạch vành).

**English summary.** Student research project on lesion localisation with reinforcement learning. The task is split into two coarse-to-fine agents without a stop action: one finds the lesion centre, the other adjusts the box size. DQN (ε-greedy) and PCL (Path Consistency Learning, entropy-based exploration) are compared against a supervised CenterNet-style baseline on all 4,224 box-labelled Kvasir-Capsule images, with 5-fold cross-validation by video. One seed per configuration; see the limitations below.

## Kết quả hiện tại (Kvasir Capsule)

Một ảnh được tính là đúng khi box dự đoán có IoU ≥ 0,5 với box chuẩn. Mỗi cấu hình mới chạy một seed.

**Kiểm tra trên video mới** (5 phần chia theo video, 4.224 ảnh, mỗi ảnh làm kiểm tra một lần):

| Phương pháp | Đúng tâm (với cỡ box chuẩn) | Box đúng |
|---|---:|---:|
| Baseline có giám sát (heatmap tâm) | 58,0% | 41,1% |
| Chuỗi RL, DQN (tâm + kích thước) | 58,0% | 39,0% |
| Agent tìm tâm PCL | 56,8% | chưa chạy |
| Ghép tâm của 3 mô hình theo đồng thuận + kích thước RL | 62,3% | 45,7% |

**Kiểm tra trong cùng video** (mỗi video và loại bệnh góp 65% frame đầu để huấn luyện, 20% frame cuối để kiểm tra; 841 ảnh kiểm tra). Cách chia này đo khả năng với ca đã gặp, không đo khả năng với bệnh nhân mới:

| Phương pháp | Đúng tâm (với cỡ box chuẩn) | Box đúng |
|---|---:|---:|
| Baseline có giám sát | 85,4% | 72,7% |
| Chuỗi RL, DQN | 72,3% | 66,5% |
| Chuỗi RL, PCL | 76,7% | 65,3% |

Nhận xét ngắn:

- Agent RL tìm đúng vùng tổn thương ngang baseline trên video mới, nhưng kém ở độ chính xác tới 8 pixel (22–25% so với 31%).
- Khi cho sẵn tâm đúng, agent chỉnh kích thước của RL tốt hơn đầu ra kích thước của baseline (70,1% so với 57,0% trên video mới). Chuỗi RL thua vì tâm.
- Khoảng cách lớn giữa hai cách kiểm tra cho thấy nút thắt chính là số video ít (21 video; ba lớp chỉ có 1–2 video).

Báo cáo đầy đủ: [reports/2026-11-26_center-then-box/report.tex](reports/2026-11-26_center-then-box/report.tex). Các hướng đã thử trước đó: [docs/experiment-history.md](docs/experiment-history.md).

![Baseline và RL trên cùng ảnh](reports/2026-11-26_center-then-box/figures/baseline_vs_rl_fold1.png)

Hàng trên là baseline (heatmap, dấu X là tâm, khung xanh dương là box). Hàng dưới là chuỗi RL (đường đi của agent tìm tâm, ngôi sao là tâm, khung đỏ là box). Khung xanh lá là box chuẩn. Ảnh lấy theo quy tắc cố định (frame giữa của mỗi video kiểm tra), nên có cả ca sai.

## Phương pháp

- **Baseline:** mạng kiểu CenterNet trên ResNet18 + FPN. Nhìn toàn ảnh một lần, dự đoán heatmap tâm trên lưới 84×84 ô cùng chiều rộng và chiều cao của box.
- **Agent tìm tâm:** một điểm di chuyển trái/phải/lên/xuống với ba mức bước 32, 12, 4 pixel. Không có hành động dừng; khi agent dao động thì môi trường chuyển sang bước nhỏ hơn. Phần thưởng là quãng đường rút ngắn tới tâm chuẩn.
- **Agent chỉnh kích thước:** giữ tâm cố định, nới hoặc thu chiều rộng và chiều cao. Phần thưởng là mức tăng của log(IoU).
- **Thuật toán:** DQN (Double + Dueling, chính sách ε-greedy, có mạng đích) và PCL (chính sách softmax theo nhiệt độ τ, loss nhất quán trên đoạn 5 bước). Cả hai dựa trên giá trị Q và học bằng sai phân thời gian.

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `src/` | Mã nguồn |
| `datasets/` | Phần Kvasir Capsule đã dùng; nguồn và giấy phép ở [datasets/README.md](datasets/README.md) |
| `experiments/` | Manifest chia dữ liệu, kết quả JSON và log của từng lượt chạy (không kèm checkpoint) |
| `reports/` | Báo cáo và hình, đặt tên theo ngày |
| `docs/` | Hướng dẫn cài đặt, lịch sử thí nghiệm |
| `tools/` | Script phụ trợ: kiểm tra dữ liệu, xuất bản sao để đẩy lên GitHub |
| `archive/` | Mã và kết quả của các thí nghiệm trước, gồm nhánh CADICA |
| `run.ps1` | Gọi một script trong `src/` bằng môi trường Python của dự án |
| `requirements.txt` | Thư viện cần cài |

Các script chính trong `src/`:

| Script | Việc |
|---|---|
| `kvasir_center_split.py` | Chia 5 phần theo video; chia trong từng video; trích tập con ảnh bình thường |
| `center_heatmap_baseline.py` | Baseline có giám sát |
| `center_rl_agent.py` | Agent tìm tâm (DQN, PCL) |
| `size_rl_agent.py` | Agent chỉnh kích thước |
| `center_fusion_quick.py`, `hybrid_centre_size.py` | Ghép tâm theo đồng thuận; lai tâm và kích thước giữa các mô hình |
| `within_report.py` | Tổng hợp kết quả trên cách chia trong từng video |
| `report_center_pipeline.py` | Vẽ hình minh họa |

## Cài đặt

Cần Windows, Python 3.12 và GPU NVIDIA có CUDA. Cấu hình đã dùng: PyTorch 2.7.1, torchvision 0.22.1, CUDA 12.8, GPU 8 GB.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

Chi tiết hơn ở [docs/setup.md](docs/setup.md).

## Chạy lại

Mọi lệnh gọi từ thư mục gốc qua `run.ps1`. Manifest chia dữ liệu đã có sẵn trong `experiments/kvasir_center_split_v1/`, nên không cần tạo lại. Repo không kèm checkpoint; mỗi lượt huấn luyện mất khoảng 6–10 phút cho một phần trên GPU 8 GB.

```powershell
# Kiểm thử nhanh
.\run.ps1 kvasir_center_split.py tests
.\run.ps1 center_heatmap_baseline.py tests
.\run.ps1 center_rl_agent.py tests
.\run.ps1 size_rl_agent.py tests

# Kiểm tra trên video mới (5 phần)
.\run.ps1 center_heatmap_baseline.py train --fold -1
.\run.ps1 center_heatmap_baseline.py finalize
.\run.ps1 center_rl_agent.py train --algo dqn --fold -1
.\run.ps1 center_rl_agent.py train --algo pcl --fold -1
.\run.ps1 center_rl_agent.py finalize
.\run.ps1 size_rl_agent.py train --algo dqn --fold -1
.\run.ps1 size_rl_agent.py finalize --tags dqn
.\run.ps1 hybrid_centre_size.py
```

Cách chia trong từng video dùng biến môi trường `KVASIR_SPLIT`:

```powershell
$env:KVASIR_SPLIT = 'within'
.\run.ps1 center_heatmap_baseline.py train --fold 0 --iters 2000 --tag within_main
.\run.ps1 center_rl_agent.py train --algo dqn --fold 0 --iters 2000 --tag within_dqn
.\run.ps1 center_rl_agent.py train --algo pcl --fold 0 --iters 2000 --tag within_pcl
.\run.ps1 size_rl_agent.py train --algo dqn --fold 0 --iters 2000 --tag within_dqn --centre-tag within_dqn
.\run.ps1 size_rl_agent.py train --algo pcl --fold 0 --iters 2000 --tag within_pcl --centre-tag within_pcl
.\run.ps1 within_report.py
$env:KVASIR_SPLIT = ''
```

## Hạn chế

- Mỗi cấu hình một seed; chênh lệch giữa DQN và PCL nhỏ hơn dao động giữa các phần.
- Phần thưởng của agent tính từ chính nhãn box, nên RL không có thêm thông tin so với baseline.
- Chỉ đánh giá ảnh có tổn thương, một box mỗi ảnh; chưa đo báo động giả trên ảnh bình thường cho chuỗi RL.
- Phần 0 của cách chia theo video đã bị xem kết quả kiểm tra ở một thiết kế trước, nên không còn hoàn toàn khách quan.
- Chưa có thí nghiệm nào trên siêu âm tim thai.

## Dữ liệu và ghi công

- Kvasir-Capsule: Smedsrud và cộng sự, https://github.com/simula/kvasir-capsule, giấy phép CC BY 4.0. Điều khoản và phần đã thay đổi ghi ở [datasets/README.md](datasets/README.md).
- CADICA: không kèm trong repo; nguồn tải ở [datasets/README.md](datasets/README.md).
- Mã trong `src/` phát triển tiếp từ repo của nhóm, https://github.com/SonTung2308/Fetal-congetinal-heart-disease; phần mã gốc theo giấy phép MIT trong [src/LICENSE](src/LICENSE).
