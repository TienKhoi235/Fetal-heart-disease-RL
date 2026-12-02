# Kết quả mô hình lai Detector + RL

Đã triển khai Faster R-CNN tạo box ban đầu và Rainbow DQN chỉ tinh chỉnh box hoặc dừng. GT chỉ dùng để tính reward ở train và đánh giá. Nếu detector không sinh box, RL không tự tạo box mới. Một safety gate trên validation chỉ bật RL khi nó tốt hơn proposal gốc.

## Kết quả CADICA pilot

| Phương pháp | TP / 56 GT | FP | Mean IoU |
|---|---:|---:|---:|
| RL tìm từ toàn ảnh | 0 | 40 | 0,019 |
| Proposal đầu từ Faster R-CNN | **16** | **17** | **0,291** |
| RL bắt đầu từ proposal | **16** | 17 sau khi giữ abstain | 0,292 trước hiệu chỉnh abstain |

RL hầu như chốt proposal ngay ở bước đầu. Trên validation, RL đạt tối đa 17 TP trong khi proposal gốc đạt 18 TP, nên safety gate chọn **giữ detector gốc**.

## Kết luận

Mô hình lai giải quyết được thất bại lớn của RL tìm từ toàn ảnh: kết quả tăng từ 0 lên 16 TP nhờ detector khởi tạo. Tuy nhiên phần RL chưa cải thiện được detector; đóng góp hiện tại đến từ proposal có giám sát. Hướng tiếp theo nên thay Rainbow action rời rạc bằng PPO/SAC điều chỉnh liên tục `(Δx, Δy, Δw, Δh)` và chỉ chấp nhận khi vượt proposal trên validation.
