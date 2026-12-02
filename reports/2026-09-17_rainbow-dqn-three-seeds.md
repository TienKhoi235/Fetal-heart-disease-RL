# Báo cáo ngắn: RL detector trên CADICA và Kvasir-Capsule

**Thuật toán.** Mô hình dùng **Rainbow DQN** để di chuyển cửa sổ quan sát và tìm bounding box trực tiếp, không qua selector hay detector truyền thống. Khi huấn luyện, agent nhận thưởng theo mức tăng IoU giữa box dự đoán và ground truth; một box được tính đúng khi **IoU ≥ 0,5**. Kiến trúc cũ vẫn được giữ nguyên.

**Kết quả pilot trên cùng tập test, 3 seed (42, 43, 44):**

| Dữ liệu | Kết quả |
|---|---|
| CADICA, 40 ảnh có tổn thương, 56 box GT | **0/56 box đúng** ở cả 3 seed khi buộc mô hình xuất box |
| Kvasir, 40 ảnh có tổn thương, 40 box GT | **1/40, 0/40, 0/40 box đúng** khi buộc xuất box |
| Kvasir, 40 ảnh có tổn thương + 40 ảnh bình thường | **0 box đúng** ở cả 3 seed; bỏ qua **38/40, 37/40, 40/40** ảnh có tổn thương |

**Vì sao chưa tốt?** Agent thường học cách **bỏ qua ảnh**; nhưng ngay cả khi buộc xuất box, nó vẫn định vị sai. Tổn thương nhỏ, ảnh CADICA thu xuống 64×64, dữ liệu huấn luyện độc lập ít và reward IoU khó học trong quá trình tìm kiếm có thể góp phần gây ra kết quả này. Đây là các **giả thuyết**, chưa được kiểm chứng riêng từng yếu tố.

**Kết luận.** Cấu hình Rainbow DQN hiện tại **chưa thể thay detector cũ**. Cần cải thiện đặc trưng ảnh và khả năng định vị trên ảnh dương trước khi xử lý ảnh âm và hành động bỏ qua. Đây chỉ là pilot trên CADICA (ảnh mạch vành) và Kvasir (ảnh nội soi), **chưa suy ra hiệu quả trên siêu âm tim thai**.
