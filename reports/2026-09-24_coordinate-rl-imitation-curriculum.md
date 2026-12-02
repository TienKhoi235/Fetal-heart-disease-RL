# Đề xuất và thử nghiệm tiếp RL tìm tọa độ

## Các hướng có thể thử

1. **Học bắt chước + curriculum + encoder tiền huấn luyện:** cho agent học trước quỹ đạo đúng, tập từ vị trí gần tổn thương rồi tăng dần độ khó; dùng ResNet-18 để cải thiện đặc trưng ảnh.
2. **PPO/SAC với hành động liên tục:** dự đoán trực tiếp mức thay đổi tâm, chiều rộng và chiều cao của box, tránh giới hạn của các bước dịch chuyển rời rạc.
3. **Tìm kiếm coarse-to-fine:** chọn vùng lớn trước, sau đó tinh chỉnh tọa độ ở độ phân giải cao; phù hợp hơn với tổn thương nhỏ.

## Phương pháp đã triển khai

Đã triển khai hướng 1 vì có thể tận dụng Rainbow DQN hiện tại và kiểm tra trực tiếp giả thuyết agent chưa học được cách di chuyển. Các thay đổi đều là tùy chọn, không xóa pipeline cũ: behavior cloning từ GT train, curriculum gần-GT → toàn ảnh và ResNet-18 tiền huấn luyện dùng chung cho ảnh toàn cảnh/crop.

| Bộ dữ liệu, test chỉ ảnh dương | Rainbow trước | Bản mới |
|---|---:|---:|
| CADICA: 40 ảnh, 56 GT | 0 TP; IoU TB 0,019 | **0 TP; IoU TB 0,025** |
| Kvasir: 40 ảnh, 40 GT | 1 TP; IoU TB 0,084 | **1 TP; IoU TB 0,050** |

## Kết luận

Phương pháp mới **chưa tăng số box đúng**. Loss bắt chước trên train giảm mạnh nhưng validation/test vẫn thấp, cho thấy agent có thể ghi nhớ quỹ đạo train nhưng chưa học được quy luật thị giác tổng quát. Điểm nghẽn không còn chỉ là hành động “bỏ qua”, vì thử nghiệm đã buộc xuất box mà vẫn thất bại.

Hướng ưu tiên tiếp theo là **PPO với hành động tọa độ liên tục**, kết hợp encoder tiền huấn luyện và huấn luyện trước trên ảnh dương. Nếu PPO vẫn không vượt được baseline định vị có giám sát, không nên dùng RL thuần làm detector; nên dùng detector có giám sát tạo box ban đầu và chỉ để RL tinh chỉnh box hoặc chọn chuỗi frame.
