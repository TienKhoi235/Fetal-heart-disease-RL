# Thử nghiệm nhỏ RL tìm một bounding box — 15/10/2026

Mã nguồn nền: commit `664c65c9979d9232c3fb29b39f9c11d0e50687f3`.
Các script gốc được giữ nguyên; pilot tái sử dụng mạng, replay và biểu diễn trạng thái từ `rl_localize_grid.py`.

## Phạm vi

- 251 ảnh có nhãn, tối đa 12 ảnh/video: train 156 ảnh/13 video, validation 36 ảnh/3 video, test 59 ảnh/5 video.
- Lấy mẫu theo lớp và vị trí thời gian, không dựa trên kết quả của mô hình.
- Gom nhiều GT cùng tên ảnh; giới hạn tọa độ vào kích thước 336×336.
- Chỉ cần tìm một vùng đúng: điểm của ảnh là `max IoU(prediction, each GT)`.
- Chưa đánh giá ảnh âm tính, video đầy đủ hoặc khả năng tìm tất cả tổn thương.

## Cấu hình

Backbone ResNet50-FPN của Faster R-CNN v2, tiền huấn luyện COCO, fine-tune 5 epoch trên train;
chọn checkpoint bằng validation. Ảnh vào detector được đặt min/max size 336 để chạy nhanh.
Feature dùng cho RL được chuẩn hóa bằng mean/std của detector trước khi đi qua backbone.
RL không dùng các box đề xuất của detector.

Rainbow grid-jump 6×6, tối đa 9 ô, STOP sau ít nhất một ô. Seed 0. Batch 32,
replay capacity 20.000, warmup 256 transition, cập nhật mỗi 4 bước, đồng bộ target mỗi 500 bước.
Mỗi biến thể chạy 6.000 episode, lưu mỗi 2.000 episode và trước train.
Đây là cấu hình pilot giảm ngân sách, không phải tái lập nguyên vẹn thí nghiệm đầy đủ của tác giả.

Ba biến thể:

1. `baseline`: reward chọn ô/terminal IoU như repo.
2. `dense`: thêm `2 * delta IoU - 0.02 - 0.5 * max(0, delta excess_area / image_area)`.
3. `dense_demo`: reward như dense, thêm replay quỹ đạo mẫu tạo từ GT train và 100 cập nhật khởi đầu.

Lượt thăm dò 1.500 episode được giữ ở `data/pilot_small_20261015/screening_1500`.
Cả ba cấu hình được chạy lại từ seed 0 với 6.000 episode sau khi xem validation;
không xem test trong quá trình này. Do độ dài episode khác nhau, số transition/cập nhật của ba phương pháp khác nhau.

## Chạy lại

Chạy từ thư mục repo, trong môi trường có PyTorch CUDA, torchvision, numpy, Pillow, h5py, matplotlib:

```powershell
python pilot_kvasir_rl.py selftest
python pilot_kvasir_rl.py prepare --cap 12 --det-epochs 5
python pilot_kvasir_rl.py train --method baseline --episodes 6000 --eval-every 2000
python pilot_kvasir_rl.py train --method dense --episodes 6000 --eval-every 2000
python pilot_kvasir_rl.py train --method dense_demo --episodes 6000 --eval-every 2000
python pilot_kvasir_rl.py finalize
python report_pilot_kvasir.py
```

`finalize` khóa lựa chọn từ validation trước khi đọc nhãn test để chấm điểm. Không dùng GT khi rollout suy luận.
Kết quả này dùng cho đánh giá pilot một lần; không điều chỉnh phương pháp theo test rồi gọi cùng tập đó là test độc lập.

Checkpoint, tọa độ từng mốc, log và kết quả chi tiết ở `data/pilot_small_20261015`.
Báo cáo Markdown/HTML và ảnh ở thư mục workspace `outputs/2026-10-15_kvasir-grid-rainbow-pilot`.
