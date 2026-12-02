# Báo cáo thử nghiệm Rainbow DQN trên CADICA và Kvasir Capsule

## Kết luận

Chúng tôi đã thử kiến trúc RL tìm tọa độ trực tiếp bằng Rainbow DQN trên hai bộ dữ liệu. Ở các pilot hiện tại, agent chưa tìm đúng bounding box nào theo ngưỡng IoU ≥ 0,5. Agent thường bỏ qua ảnh hoặc chốt box quá sớm. Kết quả này chưa đủ để kết luận Rainbow DQN nói chung không phù hợp, nhưng **chưa ủng hộ việc thay detector hiện tại bằng agent đã huấn luyện**.

## Thiết kế thử nghiệm

Agent bắt đầu với cửa sổ gần phủ toàn ảnh, rồi dịch chuyển, phóng to, mở rộng, chốt box hoặc bỏ qua. Reward huấn luyện tính trực tiếp từ IoU và khoảng cách tới ground truth (GT); detector cũ không cấp reward. Mỗi ảnh hiện chỉ xuất tối đa một box. Agent được hỗ trợ bằng quỹ đạo hướng dẫn bởi GT ở tập train. CADICA chia train/validation/test theo bệnh nhân; Kvasir-Capsule chia theo video nguồn để tránh trùng các frame gần nhau giữa các tập. Các checkpoint được chọn trên validation.

## Kết quả

| Dữ liệu | Test dương và âm | Test chỉ ảnh dương buộc xuất box |
|---|---|---|
| CADICA | 80 ảnh, 56 GT box: **0 TP, 0 FP**; bỏ qua cả 80 | 40 ảnh, 56 GT box: **0 TP, 40 FP**; IoU trung bình **0,041** |
| Kvasir-Capsule | 80 ảnh, 40 GT box: **0 TP, 0 FP**; bỏ qua cả 80 | 40 ảnh, 40 GT box: **0 TP, 40 FP**; IoU trung bình **0,074** |

Ở đúng 80 ảnh CADICA trên, Faster R-CNN cũ đạt **14 TP, 28 FP**. Chúng tôi chưa huấn luyện một detector riêng trên cùng split Kvasir, nên không có so sánh detector–RL tương đương ở bộ này.

## Vì sao agent chưa hoạt động tốt

**Hành vi dừng đang lấn át tìm kiếm.** Khi có cả ảnh dương và âm, agent chọn bỏ qua tất cả. Khi chỉ còn ảnh dương và buộc xuất box, nó vẫn định vị sai. Trên Kvasir, 35/40 ảnh dương kết thúc bằng hành động chốt, với số bước trung vị là **một**. Điều này phù hợp với giả thuyết reward và quy tắc dừng hiện tại khiến việc bỏ qua hoặc chốt sớm có lợi hơn tiếp tục dò tìm. Cần thử thay đổi reward và kiểm tra hành vi từng bước để xác định quan hệ nhân quả.

**Chi tiết tổn thương nhỏ và dữ liệu độc lập ít.** Ở đầu vào CADICA 64 × 64, 55/56 GT box test có ít nhất một chiều dưới 8 pixel. Pilot CADICA chỉ có 8 bệnh nhân train. Kvasir dùng ảnh RGB 96 × 96 và box lớn hơn nhưng vẫn thất bại, cho thấy độ phân giải không phải nguyên nhân duy nhất. Pilot Kvasir có 11 video train; 7/40 ảnh dương test thuộc hai lớp không xuất hiện ở train, song 33 ảnh thuộc các lớp đã thấy cũng không có box đúng. Mỗi cấu hình mới chạy một seed và khoảng 1.000–1.200 episode, nên chưa tách được tác động của từng yếu tố.

**Đầu ra chưa xử lý nhiều tổn thương.** Trong 40 ảnh CADICA dương tính test, 16 ảnh có hai GT box, trong khi agent chỉ xuất một box/ảnh. Điều này giới hạn recall ngay cả khi agent tìm đúng một tổn thương.

Một heuristic được **GT chỉ đường ở từng bước** đạt IoU ≥ 0,5 trên 33/40 ảnh CADICA và 37/40 ảnh Kvasir dương tính. Đây không phải kết quả suy luận của agent; nó chỉ cho thấy nhiều box có thể chạm tới bằng bộ hành động hiện có. Điểm yếu quan sát được là policy chưa học cách chọn các hành động ấy từ ảnh.

## Hướng tiếp theo

1. Tập trung vào ảnh dương tính trước: ngăn chốt box quá sớm, đo IoU theo từng bước và chỉ đưa lại ảnh âm cùng hành động bỏ qua khi khả năng định vị đã cải thiện.
2. Tăng chất lượng đặc trưng ảnh bằng crop đa tỉ lệ hoặc encoder tiền huấn luyện; kiểm tra riêng tác động của độ phân giải và từng thành phần reward.
3. Giữ các quỹ đạo hướng dẫn trong replay, chạy nhiều seed trên split cố định, sau đó hỗ trợ nhiều box/ảnh và so với detector huấn luyện trên cùng tập dữ liệu.

CADICA là ảnh chụp mạch vành; Kvasir-Capsule là ảnh nội soi tiêu hóa. Hai pilot không phải phép so sánh trực tiếp độ khó giữa các bộ dữ liệu và chưa chứng minh khả năng áp dụng trên siêu âm tim thai.

## Tài liệu tham khảo

- [Rainbow DQN](https://arxiv.org/abs/1710.02298)
- [Bài báo CADICA](https://arxiv.org/abs/2402.00570)
- [Nguồn chính thức Kvasir-Capsule](https://github.com/simula/kvasir-capsule)
