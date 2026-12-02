# Cài đặt và chạy lại

## Tạo môi trường trên Windows

Cần Python 3.12 x64 và GPU NVIDIA có driver hỗ trợ CUDA. Cấu hình đã dùng là PyTorch 2.7.1, torchvision 0.22.1 và CUDA 12.8. Lần cài thư viện đầu cần Internet. Mở PowerShell trong thư mục gốc của repo, rồi chạy:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Dòng cuối cần in ra `True` thì mới chạy được các agent. Nếu máy đã có môi trường tương thích khác, đặt biến `MEDICAL_RL_PYTHON` thành đường dẫn tới Python của môi trường đó. [Tài liệu cài PyTorch theo phiên bản](https://pytorch.org/get-started/previous-versions/)

## Cách gọi script

Mọi script nằm trong `src/` và được gọi từ thư mục gốc qua `run.ps1`:

```powershell
.\run.ps1 center_rl_agent.py tests
```

Tên lệnh con và tùy chọn của từng script xem bằng `--help`. Các lệnh của hướng "tìm tâm rồi tìm box" được liệt kê trong [README](../README.md).

Trong Windows PowerShell 5.1, không chuyển hướng stderr (`2>&1`, `*>`) khi gọi `run.ps1`: một dòng cảnh báo của PyTorch sẽ làm script dừng.

## Các thí nghiệm tháng 10/2026

Bốn lượt thử trước trên Kvasir có script đánh giá và script xuất báo cáo riêng. Cả hai đều đọc checkpoint trong `experiments/`; repo trên GitHub không kèm checkpoint, nên phải huấn luyện lại trước.

| Thí nghiệm | Script đánh giá | Script xuất báo cáo |
|---|---|---|
| Sửa box detector | `run_latest_vg_small.py finalize` | `report_latest_vg_small.py` |
| Lưới ô vuông | `grid_square_rl_pilot.py finalize` | `report_grid_square_pilot.py` |
| Tìm kiếm phân cấp | `hierarchical_grid_search.py finalize` | `report_hierarchical_search.py` |
| Rainbow trên lưới 6×6 | `pilot_kvasir_rl.py finalize` | `report_pilot_kvasir.py` |

`tools/verify_data.ps1` kiểm tra rằng ảnh mà bốn manifest này trỏ tới đều có mặt, rồi chạy hai kiểm thử nhanh.

## Dữ liệu

- Ảnh Kvasir mà các manifest trỏ tới nằm ở `datasets/kvasir_capsule/prepared/labelled_images/`, cùng `metadata.csv`. Manifest dùng đường dẫn tương đối tính từ thư mục gốc.
- CADICA không kèm trong repo. Nguồn tải và vị trí đặt thư mục ghi ở [datasets/README.md](../datasets/README.md).
- Đường dẫn tuyệt đối còn sót trong các báo cáo hoặc log cũ mô tả vị trí tại thời điểm chạy, không dùng để chạy lại.

## Chạy lại nhánh CADICA

Mã CADICA nằm ở `archive/original_project/cadica/`. Sau khi tải CADICA về `datasets/cadica/`, tạo manifest:

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
Push-Location .\archive\original_project
try {
    & $python -m cadica.data --root ..\..\datasets\cadica --out ..\..\experiments\cadica_replay\manifest.json --seed 42
} finally {
    Pop-Location
}
```

Lệnh yêu cầu tệp đầu ra chưa tồn tại. Sau đó dùng manifest mới với detector hoặc selector của nhánh tương ứng. [Hướng dẫn của mã CADICA](../archive/original_project/cadica/README.md)
