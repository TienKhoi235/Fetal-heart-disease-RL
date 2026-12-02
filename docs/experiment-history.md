# Báo cáo tổng hợp nghiên cứu định vị bất thường trong ảnh y khoa

> Tài liệu này tổng hợp các hướng đã thử đến sáng 26/11/2026, trước khi chuyển sang hướng tìm tâm rồi tìm box. Kết quả mới nhất nằm ở [README](../README.md).

Ngày tổng hợp 26/11/2026

## Bài toán và mục tiêu

Dự án hướng tới phát hiện và định vị vùng bất thường trong video siêu âm tim thai. Với mỗi khung hình cần phân tích, đầu ra mong muốn là tọa độ bounding box bao quanh vùng bất thường. Câu hỏi nghiên cứu hiện tại là liệu học tăng cường (RL) có giúp tìm hoặc tinh chỉnh tọa độ tốt hơn phương pháp phát hiện có giám sát hay không.

Pipeline ban đầu dùng **selector → detector**. Selector chọn các khung hình nghi ngờ, detector dự đoán box, rồi chất lượng box so với nhãn chuẩn (GT) được dùng làm tín hiệu thưởng để cải thiện selector. Các thử nghiệm sau chuyển sang đặt RL ở bước định vị, với hai dạng chính là sửa box detector đã tìm và tìm từ toàn ảnh. Kho mã giữ lịch sử các hướng để tiện đối chiếu.

## Dữ liệu và phạm vi

| Bộ dữ liệu | Nội dung | Vai trò trong dự án |
|---|---|---|
| Kvasir Capsule | Ảnh nội soi viên nang đường tiêu hóa | Kiểm tra các cách tìm một box. Bản gom có 4.266 ảnh bệnh đã giải nén, metadata và 14 gói ảnh gốc. |
| CADICA | Ảnh chụp mạch vành | Kiểm tra detector và RL trên một miền dữ liệu y khoa khác. Bản gom có dữ liệu đã tải và metadata. |

Các thử nghiệm gần đây trên Kvasir dùng 243 ảnh thuộc 21 video, với 143 ảnh train, 48 validation và 52 test. Các tập tách theo video. Chỉ số chính là số ảnh có box cuối đạt IoU ≥ 0,5, tức vùng chồng lấn giữa box dự đoán và GT chiếm ít nhất một nửa vùng hợp. Tập này gồm ảnh dương tính đã có GT. Việc đánh giá nhiều tổn thương trong một ảnh và xác nhận trên video siêu âm tim thai vẫn là phần việc nghiên cứu tiếp theo.

## Các hướng đã thử và kết quả

| Hướng thử nghiệm | Cách hoạt động | Kết quả trên 52 ảnh Kvasir test |
|---|---|---|
| Faster R-CNN | Dùng box có điểm cao nhất của detector | **16/52** ảnh đúng, IoU trung bình **0,300** |
| RL sửa box detector | Double + Dueling DQN dịch, nới, thu box hoặc đổi proposal. | **4/52** khi dùng ảnh đơn, **12/52** khi thêm ngữ cảnh ±3 frame. Bản ±3 frame sửa đúng 3 ảnh và làm hỏng 7 ảnh đã đúng. |
| Lưới ô vuông | Học chấm điểm các ô trên lưới 14×14, ghép vùng liên thông thành box, sau đó thử RL tinh chỉnh. | **11/52** với ghép ô, **9/52** khi thêm DQN. Bản học hành động mẫu giữ box lưới vì chất lượng trên validation thấp hơn. |
| RL tìm kiếm phân cấp | Bắt đầu từ toàn ảnh, chọn vùng con chồng lấn để phóng to, quay về vùng cha hoặc dừng. | **0/52** cho cả hai agent đã train. Bản có hướng dẫn đạt **85/143** trên train và **15/48** trên validation. |

Trên CADICA, detector cải tiến nâng **AP50 test từ 6,87% lên 12,34%** trong lần đánh giá cùng tập chia theo bệnh nhân. Trong pilot riêng gồm 56 GT, RL tìm từ toàn ảnh có 0 box đúng và Faster R-CNN top-1 có 16 box đúng. Khởi tạo bằng Faster R-CNN rồi áp dụng RL vẫn chỉ đạt 16 box đúng. AP50 của detector CADICA và số box đúng của pilot Kvasir là hai phép đo trên các thiết lập khác nhau. [Báo cáo CADICA](../reports/2026-09-10_cadica-improved-detector.md) · [Thử nghiệm detector kết hợp RL](../reports/2026-09-24_hybrid-detector-rl.md)

## Trạng thái hiện tại

Faster R-CNN là mốc có kết quả cao nhất trong các lượt Kvasir nhỏ đã đối chiếu. Chưa có biến thể RL nào cải thiện ổn định so với box mà phương pháp khởi tạo tương ứng tạo ra. Ở nhánh gần nhất, agent có hướng dẫn dừng ngay ở 47/52 ảnh test. Ngay cả khi dùng GT để chọn cửa sổ vuông tốt nhất, tập hành động hiện tại cũng chỉ có cửa sổ đạt IoU ≥ 0,5 cho 31/52 ảnh. Hai quan sát này cho thấy khó khăn nằm ở cả quyết định của agent lẫn phạm vi tọa độ mà cửa sổ vuông biểu diễn được.

Để kiểm tra tiếp hướng phân cấp, thí nghiệm cần một tập chia theo video hoặc bệnh nhân với phân bố loại và kích thước tổn thương phù hợp hơn. Có thể đo riêng lợi ích của cửa sổ nhiều tỉ lệ rộng/cao hoặc bước chỉnh bốn cạnh sau khi tìm vùng. Cần giữ một tập test độc lập cho lần đánh giá cuối. [Ảnh và báo cáo RL phân cấp](../reports/2026-10-15_kvasir-hierarchical-search/report.html) · [Báo cáo lưới ô vuông](../reports/2026-10-15_kvasir-grid-cells/report.html) · [Báo cáo RL sửa box detector](../reports/2026-10-15_kvasir-box-refinement/report.html)

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `src/` | Mã nguồn chính và các script của bốn lượt Kvasir |
| `datasets/` | Kvasir Capsule đã chuẩn bị, các gói ảnh gốc và CADICA |
| `experiments/` | Checkpoint, manifest, đặc trưng, kết quả và log theo từng lượt |
| `models/` | Trọng số tiền huấn luyện |
| `reports/` | Báo cáo chi tiết và ảnh minh họa |
| `archive/` | Mã và thí nghiệm lịch sử, gồm các lượt CADICA |
| `requirements.txt` | Phiên bản thư viện |

Khi chạy trên máy khác, làm theo hướng dẫn thiết lập Python và kiểm tra CUDA. Các manifest Kvasir chính dùng đường dẫn tương đối tính từ thư mục gốc. Các lượt CADICA trong kho lịch sử cần cấu hình lại đường dẫn theo hướng dẫn của nhánh tương ứng trước khi huấn luyện lại. [Hướng dẫn cài đặt](setup.md)
