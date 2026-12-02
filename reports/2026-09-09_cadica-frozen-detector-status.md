# CADICA — detector cố định, kiểm chứng RL selector

Cập nhật ngày 09/09/2026. Theo lựa chọn của bạn: huấn luyện detector trước, sau đó đóng băng và chỉ cập nhật selector.

## Kết quả hiện tại

Đã thêm module `cadica/` vào bản repository local `Fetal-congetinal-heart-disease` trong thư mục làm việc. Không sửa các script huấn luyện Kvasir cũ; README gốc có liên kết hướng dẫn mới. Chưa commit hoặc đẩy lên GitHub.

Pipeline đã có:

1. Lập danh mục dữ liệu và chia train/validation/test theo **bệnh nhân**.
2. Huấn luyện Faster R-CNN, chọn checkpoint bằng validation.
3. Đóng băng detector, lưu đặc trưng ảnh và thống kê bbox so với GT.
4. Huấn luyện selector bằng REINFORCE, chọn K frame, dùng reward từ detector.
5. Đánh giá riêng trên test, so chọn cách đều/ngẫu nhiên cùng K; detector trên tất cả candidate là đối chứng riêng.
6. Suy luận video mới: chọn frame từ ảnh -> detector -> xuất box và ảnh minh họa, không cần GT.

Vòng lặp học: **selector -> frame được chọn -> detector cố định -> so box với GT -> reward -> cập nhật selector -> chọn lại**. Việc lưu kết quả detector trước giúp tái sử dụng feedback qua nhiều episode; detector không bị huấn luyện lại trong vòng này.

## Reward và điều kiện kiểm chứng

Reward ban đầu kết hợp độ khớp IoU, recall của box có nhãn, phạt false positive và tỷ lệ frame chọn. Mẫu số recall gồm GT của **mọi candidate**, kể cả frame bị bỏ qua. Ghép box một-một, hỗ trợ nhiều box và không thưởng lặp cho dự đoán trùng.

Chọn đúng K = max(1, floor(15% × số candidate)) theo mặc định. Hạng phạt số frame là hằng số khi K cố định; ràng buộc K mới thực sự kiểm soát ngân sách. Các trọng số/ngưỡng hiện là cấu hình khởi đầu, chưa được kiểm chứng thực nghiệm.

Selector chỉ nhận đặc trưng ảnh và vị trí frame, không nhận GT hoặc đầu ra detector làm đầu vào. GT chỉ tạo reward trong huấn luyện và tính metric khi đánh giá. Suy luận ảnh mới không có vòng so GT/cập nhật RL.

## Giới hạn dữ liệu không được bỏ qua

[CADICA](https://arxiv.org/abs/2402.00570) là dữ liệu X-quang mạch vành, không phải siêu âm tim thai. Kết quả trên bộ này chỉ kiểm chứng phương pháp, chưa chứng minh giá trị cho bệnh tim bẩm sinh.

[Trang phát hành chính thức, phiên bản 5](https://data.mendeley.com/datasets/p9bpx9ctcv/5) mô tả nhãn box theo keyframe và danh sách video lesion/nonlesion. Thiếu box ở frame ngoài tập chú thích không đủ để kết luận frame bình thường.

Prototype vì vậy chỉ train/evaluate trên **candidate có nhãn xác nhận**. Frame chưa rõ nhãn được giữ là unknown và loại khỏi reward, không coi là negative. Cần audit định dạng ID và tọa độ box trên dữ liệu tải thật trước khi huấn luyện.

Metric hiện tại là recall của các box annotation qua frame, không phải số tổn thương giải phẫu duy nhất, không phải recall toàn video, và không phải mAP. Suy luận toàn video mới có thể chạy về mặt kỹ thuật nhưng chưa được kiểm chứng do khác phân phối candidate lúc train.

Chưa có kết quả cho thấy RL tốt hơn baseline. Với reward cộng theo từng frame và teacher cố định, nên thêm baseline supervised ranking/distillation khi làm thí nghiệm chính thức; RL có thể không cần thiết cho phiên bản đơn giản này. Chưa có adaptive stopping, giảm trùng lặp theo tổn thương hay detector-selector cập nhật luân phiên.

## Đã kiểm tra / chưa kiểm tra

- **19 kiểm thử đạt**, chạy bằng Python 3.12, torch 2.7.1+cpu, torchvision 0.22.1+cpu, trên Windows.
- Đã kiểm tra parser, nhiều box, unknown/negative, bệnh nhân không lẫn split, gradient RL, học một reward giả lập, frozen detector, lưu/nạp checkpoint, chuẩn hóa chỉ từ train.
- Đã chạy forward Faster R-CNN với trọng số ngẫu nhiên, ảnh nhỏ giả lập, gồm target có box và target rỗng.
- Đã kiểm tra nối luồng manifest -> cache -> train selector -> evaluate -> infer không GT bằng các thành phần detector/feature thay thế đơn giản. Không được hiểu là mô hình đã phát hiện tốt ảnh y khoa.
- Môi trường kiểm thử riêng nằm ở `work/cadica-test-env`; không thay đổi Python hệ thống. Môi trường này chỉ chạy CPU. Máy báo có RTX 5050 khoảng 8 GB, nhưng chưa cài/kiểm thử PyTorch CUDA.
- **Chưa có dữ liệu CADICA trong phạm vi làm việc được xác nhận, chưa chạy pretrained detector/CADICA training, chưa có metric thực nghiệm hay đo tốc độ.**

Hướng dẫn đầy đủ và các lệnh nằm trong `cadica/README.md` của repository. Đối chiếu bài báo theo skill PDF đã được dùng khi thiết kế phần đọc nhãn và phân biệt thiếu annotation với negative; việc kiểm tra ở đây dựa trên nội dung văn bản, không phải xác minh trực quan file nhãn thật.

## Bước tiếp theo cần bạn cung cấp

Đường dẫn thư mục CADICA đã giải nén, hoặc xác nhận bạn chưa tải dữ liệu. Sau đó cần audit annotation/box trên mẫu ảnh, xác nhận cách gộp nhãn lesion, chuẩn bị môi trường GPU và chạy một vòng nhỏ trước khi huấn luyện đầy đủ. Không có số liệu giả lập nào ở trên được dùng làm kết quả NCKH.
