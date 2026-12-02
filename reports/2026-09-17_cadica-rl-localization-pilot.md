# Báo cáo ngắn: thử RL định vị trực tiếp trên CADICA

**Mục tiêu.** Thử đề xuất cho agent RL tự dịch chuyển, thu/phóng và chốt tọa độ vùng tổn thương trên ảnh, thay vì dùng RL chỉ để chọn frame. Đây là nhánh thử nghiệm riêng; pipeline selector → Faster R-CNN cũ được giữ nguyên.

**Cách thử.** Dùng frame CADICA đã xác nhận nhãn, chia theo bệnh nhân, không dùng frame chưa gán nhãn. Agent Rainbow DQN nhận ảnh/crop và box hiện tại; reward huấn luyện dựa vào IoU với GT và mức tiến gần tổn thương. Mỗi frame tối đa một box. Cùng 80 frame test gồm 40 dương, 40 âm và 56 GT box, so với Faster R-CNN đã huấn luyện trước; ngưỡng đúng là IoU ≥ 0,5.

| Phương án | TP | FP | Recall trên 56 GT |
|---|---:|---:|---:|
| RL tìm box, test dương + âm | 0 | 0 | 0% |
| Faster R-CNN cũ, cùng 80 frame | 14 | 28 | 25% |

RL đã chọn bỏ qua cả 80 frame. Để tách lỗi “bỏ qua ảnh” khỏi lỗi định vị, chúng tôi thử thêm 40 frame dương tính, không cho bỏ qua và buộc xuất box khi hết bước: RL vẫn **0 TP/40 FP**, mean IoU 0,041; Faster R-CNN trên đúng 40 frame đó đạt **14 TP/17 FP**. Chỉ khi dùng GT để chọn hành động ở mỗi bước (oracle, không phải mô hình thật), chuỗi hành động mới chạm IoU ≥ 0,5 ở 33/40 frame. Kết quả oracle chỉ cho biết không gian hành động có khả năng biểu diễn nhiều box.

**Nhận xét.** Cách này hiện **chưa thay được detector**. Agent học hành vi bỏ qua hoặc tìm sai vị trí; tín hiệu reward thưa, tổn thương nhỏ, số bệnh nhân train ít, ảnh đầu vào bị thu xuống 64×64 và mỗi frame chỉ xuất một box trong khi có thể có nhiều tổn thương. Đây là các giả thuyết nguyên nhân cần kiểm chứng thêm, không phải kết luận độc lập về từng yếu tố. Kết quả CADICA chụp mạch vành cũng không chứng minh hiệu quả trên siêu âm tim thai.

**Hướng tiếp theo.** Giữ Faster R-CNN làm mốc; xem trực quan các box RL sai, kiểm tra nhãn/scale ảnh, tăng số bệnh nhân và chạy nhiều seed. Nếu tiếp tục RL detector, nên thử khởi tạo box từ proposal hoặc detector, đặc trưng ảnh độ phân giải cao hơn, reward chốt box rõ ràng hơn và hỗ trợ nhiều box/frame. Chỉ chuyển sang siêu âm thai sau khi protocol nhãn, chia bệnh nhân và baseline của chính miền dữ liệu đó được xác lập.
