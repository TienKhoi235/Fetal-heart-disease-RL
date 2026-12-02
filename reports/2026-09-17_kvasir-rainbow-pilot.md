# Báo cáo ngắn: Rainbow DQN tìm tọa độ trên Kvasir-Capsule

**Dữ liệu.** Dùng ảnh bạn cung cấp và `metadata.csv` bounding box chính thức từ [Kvasir-Capsule](https://github.com/simula/kvasir-capsule). Chỉ lấy lớp bệnh lý có box làm dương tính và “Normal clean mucosa” làm âm tính. Chia theo **video nguồn**, không để frame từ cùng video rơi vào train và test: 11 video/600 frame train, 3/80 validation, 3/80 test. Có 108 annotation box vượt biên ảnh nên bị loại khỏi tập ứng viên, không tự sửa nhãn. Đây là pilot nhỏ một seed, không phải đánh giá trên toàn bộ 47 nghìn ảnh.

**Cách thử.** Rainbow DQN điều khiển cửa sổ tìm kiếm bằng hành động dịch chuyển, zoom, chốt box hoặc bỏ qua. Quan sát ảnh RGB/crop 96×96, tối đa 16 bước/frame. Reward train lấy trực tiếp từ GT (IoU và khoảng cách tâm), **không dùng detector để cấp reward**. Có quỹ đạo GT-guided trong train để hỗ trợ học; checkpoint chọn trên validation. TP nghĩa là box dự đoán có IoU ≥ 0,5 với GT.

| Thử nghiệm test | TP | FP | Recall |
|---|---:|---:|---:|
| 40 ảnh dương + 40 ảnh âm, 40 GT box | 0 | 0 | 0%; agent bỏ qua toàn bộ |
| Chỉ 40 ảnh dương, buộc xuất box | 0 | 40 | 0%; IoU trung bình 0,074 |

Ở thử nghiệm thứ hai, agent chốt box rất sớm (trung vị 1 bước, 35/40 frame kết thúc bằng hành động chốt). Trên đúng 40 ảnh đó, heuristic **dùng GT để chỉ hành động** có thể đạt IoU ≥ 0,5 ở 37 ảnh. Đây chỉ là phép kiểm tra khả năng của không gian hành động, không phải mô hình suy luận. Policy ngẫu nhiên đạt trung bình 0,3 TP/40 qua 10 seed. Chưa huấn luyện detector Kvasir độc lập làm baseline trong lượt này.

**Kết luận.** Chuyển sang Kvasir và dùng RGB chưa khắc phục được hai lỗi: agent chọn “bỏ qua” ở bài toán đầy đủ, hoặc chốt sai tọa độ quá sớm ở bài toán chỉ ảnh dương. Khả năng tổng quát hóa cao hơn kiến trúc cũ **chưa được chứng minh**. Split theo video cũng làm 7/40 ảnh test dương thuộc hai lớp không có ở train; tuy vậy 33 ảnh thuộc lớp đã thấy cũng không có TP. Không suy diễn kết quả này sang siêu âm tim thai.

**Bước sửa ưu tiên.** Trong bài toán dương tính, chặn hành động chốt trong vài bước đầu hoặc tới khi cửa sổ đủ nhỏ; chỉnh reward để chốt sai sớm không có lợi; kiểm tra learning curve IoU trên validation và giữ demonstration trong replay. Chỉ sau khi định vị dương tính cải thiện mới thêm lại ảnh âm, rồi đánh giá nhiều seed và so với detector được train trên đúng split Kvasir này. Kiến trúc selector → detector cũ vẫn được giữ nguyên.
