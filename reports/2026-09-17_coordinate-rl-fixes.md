# Kết quả thử khắc phục Rainbow DQN bỏ qua ảnh

Đã thêm bốn thay đổi vào nhánh RL tìm tọa độ, **không ghi đè mô hình hoặc pipeline selector → detector cũ**: khóa chốt box trong 4 bước đầu, reward phạt bỏ sót ảnh dương rõ hơn và khuyến khích tiến gần GT, giữ quỹ đạo hướng dẫn trong replay riêng, chọn checkpoint theo IoU validation khi chưa có TP. Ở lượt Kvasir cuối, hành động “bỏ qua” cũng bị khóa trong 4 bước đầu. GT chỉ dùng cho reward/demonstration ở train và đánh giá, không đưa vào quan sát suy luận.

| Tập test và phép thử | Cấu hình trước | Cấu hình cải tiến |
|---|---|---|
| CADICA, 40 ảnh dương, 56 GT box | 0 TP, 40 FP; mean IoU 0,041 | **0 TP, 40 FP; mean IoU 0,019** |
| Kvasir, 40 ảnh dương, 40 GT box | 0 TP, 40 FP; mean IoU 0,074 | **1 TP, 39 FP; mean IoU 0,084** |
| Kvasir, 40 dương + 40 âm, 40 GT box | 0 TP, 0 FP; bỏ qua 40/40 ảnh dương | **0 TP, 2 FP; bỏ qua 39/40 ảnh dương** |
| Kvasir dương + âm, khóa “bỏ qua” 4 bước | — | **0 TP, 2 FP; bỏ qua 38/40 ảnh dương** |

**Kết luận:** Kvasir chỉ tăng từ 0 lên **1/40** box đúng trong bài toán định vị trên ảnh đã biết dương tính. CADICA không cải thiện. Ở bài toán detector đầy đủ, agent vẫn chủ yếu bỏ qua ảnh dương sau khi hết thời gian khóa. Vì vậy các thay đổi hiện **chưa khắc phục được** vấn đề; khóa hành động chỉ trì hoãn quyết định, không làm agent học được dấu hiệu thị giác đủ tốt.

**Giới hạn:** Đây là pilot một seed trên các split nhỏ. Bản cải tiến thay đồng thời nhiều thành phần và huấn luyện lâu hơn bản trước; không thể quy chênh lệch cho một sửa đổi riêng. Kết quả test đã được xem trong quá trình thăm dò, nên cần một test mới hoặc nhiều split/seed để xác nhận bất kỳ cấu hình tiếp theo nào. Không suy ra hiệu quả trên siêu âm tim thai.

**Bước tiếp theo đáng làm:** thay encoder CNN học từ đầu bằng đặc trưng ảnh mạnh hơn, kiểm tra ảnh/crop và IoU sau mỗi hành động, sau đó thử nghiệm tách từng thay đổi trên validation. Chỉ đưa ảnh âm và hành động bỏ qua trở lại khi recall định vị trên ảnh dương tăng ổn định.
