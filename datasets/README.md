# Dữ liệu

Repo chỉ kèm phần dữ liệu cần để chạy lại các thí nghiệm trên Kvasir Capsule. Phần còn lại phải tải từ nguồn gốc.

## Kvasir-Capsule (có trong repo)

| Thư mục | Nội dung |
|---|---|
| `kvasir_capsule/prepared/labelled_images/` | 4.266 ảnh bệnh lý 336×336 thuộc 9 lớp, cùng `metadata.csv` gốc (tọa độ box) |
| `kvasir_capsule/normal_subset/` | 5.033 ảnh không tổn thương (Normal clean mucosa, Ileocecal valve, Pylorus, Reduced mucosal view) |

Nguồn: Smedsrud P. H. và cộng sự, "Kvasir-Capsule, a video capsule endoscopy dataset", https://github.com/simula/kvasir-capsule, bài báo https://osf.io/gr7bn (DOI 10.31219/osf.io/gr7bn).

Giấy phép: tệp `LICENSE.md` của repo gốc là Creative Commons Attribution 4.0 International (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). README của repo gốc ghi thêm rằng dữ liệu được phát hành cho mục đích nghiên cứu và giáo dục, và việc dùng cho cuộc thi hoặc mục đích thương mại cần sự cho phép bằng văn bản của nhóm tác giả (Simula). Nếu bạn dùng lại dữ liệu ở đây, hãy trích dẫn bài báo trên và tuân theo các điều khoản đó.

Thay đổi so với bản gốc: chỉ chọn tập con, không sửa điểm ảnh hay nhãn.

- `prepared/labelled_images/` giữ toàn bộ ảnh của 9 lớp bệnh lý.
- `normal_subset/` lấy tối đa 60 ảnh cho mỗi cặp (video, lớp), rải đều theo số frame, bằng lệnh `python kvasir_center_split.py normals`. Danh sách ảnh nằm ở `experiments/kvasir_center_split_v1/normals.json`.

Không có trong repo: 14 gói nén gốc (`kvasir_capsule/original_archives/`, khoảng 520 MB). Tải từ repo gốc nếu cần mở rộng tập ảnh.

## CADICA (không có trong repo)

Bộ ảnh chụp mạch vành dùng trong các thí nghiệm tháng 9/2026 (mã ở `archive/original_project/cadica/`). Dung lượng khoảng 2,9 GB nên không kèm theo.

- Tải tại https://data.mendeley.com/datasets/p9bpx9ctcv/5 và giải nén vào `datasets/cadica/` sao cho có `selectedVideos/`, `nonselectedVideos/` và `metadata.xlsx`.
- Bài báo: https://arxiv.org/abs/2402.00570. Xem điều khoản sử dụng trên trang tải.

## Trọng số tiền huấn luyện

`run.ps1` đặt `TORCH_HOME` về `models/pretrained/`. Lần chạy đầu torchvision sẽ tự tải ResNet18 (ImageNet) vào đó; cần có Internet.
