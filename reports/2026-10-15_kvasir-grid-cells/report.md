# Thử nghiệm chia ảnh thành ô vuông để định vị tổn thương

Kvasir Capsule · 15/10/2026 · Thử nghiệm nhỏ, seed 0

## 1. Phương pháp đã triển khai

Ảnh 336×336 được biểu diễn thành **lưới 14×14**, mỗi ô ứng với 24×24 pixel. Dùng ResNet18 tiền huấn luyện ImageNet và giữ cố định để lấy đặc trưng toàn ảnh, sau đó một mạng tích chập học điểm cho từng ô. Mạng vẫn nhìn được ngữ cảnh giữa các ô; không cắt thành 196 ảnh độc lập.

Nhãn của ô bằng tỉ lệ diện tích ô giao với **bounding box GT**. Đây là nhãn phủ box, không phải mask phân đoạn tổn thương: phần mô lành nằm trong GT cũng được tính vào nhãn. Các ô qua ngưỡng được nhóm theo liên thông 4 hướng; chọn nhóm có tổng điểm lớn nhất rồi lấy hình chữ nhật bao quanh. Nếu không ô nào qua ngưỡng, chọn ô có điểm cao nhất. Vì chỉ xuất một box nên chưa giải quyết nhiều tổn thương trong một ảnh.

Tiếp theo, agent **Double + Dueling DQN** tinh chỉnh box bằng 25 hành động: 12 thao tác dịch/nới/thu cạnh ở mức 24 px, 12 thao tác tương tự ở mức 12 px và STOP. Tối đa 12 bước; không nhảy proposal, không gọi Faster R-CNN. Hai mức bước đều có thể được chọn trong một lượt, không bắt buộc tuần tự từ thô sang mịn. Toàn bộ pipeline mới không dùng detector cũ để khởi tạo hay cấp reward.

Reward khi di chuyển: `2 × ΔIoU + 0,5 × ΔGIoU − 0,01`. Khi kết thúc, cộng 2 nếu IoU ≥ 0,5. Nới box ra ngoài GT làm tăng diện tích hợp và có thể giảm IoU/GIoU, qua đó giảm reward; chưa có nhãn mask để phạt chính xác từng pixel mô lành. GT chỉ dùng cho huấn luyện/đánh giá, không dùng để quyết định hành động khi suy luận; đã kiểm chứng điều này bằng cách thay GT bằng NaN và so sánh chuỗi box.

## 2. Thiết lập chạy

- Giữ nguyên 243 ảnh của lượt trước: 143 train/12 video, 48 validation/4 video, 52 test/5 video. Không trộn video giữa các tập. Tất cả ảnh đang xét đều có GT.
- Mạng lưới học 80 epoch; chọn epoch 10 và ngưỡng 0,3 theo validation. Đặc trưng chuẩn hóa chỉ bằng train, không dùng validation/test để học trọng số hay thống kê chuẩn hóa.
- Thử DQN thường 1.500 vòng, và DQN có 400 bước học hành động mẫu trước 1.500 vòng RL. Hành động mẫu được tính từ GT train, nhằm hướng dẫn bước làm tăng IoU/GIoU. Không gọi biến thể này là RL thuần túy.
- Mỗi vòng RL tương tác 64 môi trường; replay và cập nhật Double DQN. Chọn checkpoint/ngưỡng STOP theo số box đúng trên validation, hòa thì theo IoU trung bình. Không có lợi trên validation thì giữ box lưới ban đầu.
- Tập test đã được xem trong các thử nghiệm trước; đây là đánh giá khám phá trên split cố định, chưa phải kiểm định cuối trên một tập hoàn toàn mới. Lượt này không dùng test để chọn checkpoint hay ngưỡng.

## 3. Kết quả

| Phương pháp | Box đúng / 52 | Tỉ lệ IoU ≥ 0,5 | IoU TB |
|---|---:|---:|---:|
| Lưới, chưa dùng RL | 11 | 21.15% | 0.276 |
| Lưới + Double/Dueling DQN | 9 | 17.31% | 0.267 |
| Học mẫu + DQN, có cơ chế giữ box gốc | 11 | 21.15% | 0.276 |

**RL thường sửa được 1 ca nhưng làm hỏng 3 ca**, nên lợi ròng là −2. Validation tăng từ 10/48 lên 12/48, nhưng test giảm từ 11/52 xuống 9/52. Ngưỡng STOP được chọn là 1,0, tại vòng 1.500.

Trong cấu hình DQN được chọn, agent STOP ngay trên 34/52 ảnh; tổng cộng có 56 hành động mức 24 px và chưa chọn hành động mức 12 px trên test. Như vậy, việc cung cấp hai mức bước chưa đồng nghĩa agent đã học được chiến thuật tinh chỉnh từ thô sang mịn. Chỉ số này là tỉ lệ định vị trên ảnh đã có tổn thương, không phải mAP và chưa đo báo động giả trên ảnh bình thường.

Biến thể học mẫu không vượt lưới trên validation và bị cơ chế kiểm soát loại bỏ. Kết quả 11/52 của pipeline này là do **giữ box lưới, không phải RL cải thiện**. Để chẩn đoán riêng, agent đã học ở mốc cuối khi chạy không cơ chế giữ box, δ=0, chỉ đạt 5/52, IoU TB 0.193; không dùng kết quả chẩn đoán này để chọn lại mô hình.

Đối chiếu lượt trước trên cùng test: detector ban đầu 16/52; `vg_fixmiss3` có ±3 frame 12/52. Đây chỉ là mốc tham khảo, **không phải ablation công bằng về backbone/ngân sách**: detector cũ dùng ResNet50-FPN tiền huấn luyện COCO và học trên 191 frame không-test; lưới mới dùng ResNet18 ImageNet cố định và chỉ học 143 frame train. So sánh có kiểm soát trong lượt này là lưới đơn thuần với chính lưới đó cộng RL.

## 4. Rút ra được gì?

**Ý tưởng chia ô đã triển khai được, nhưng chưa cho thấy hiệu quả tốt hơn trong lần thử này.** Ưu điểm là nhìn được bản đồ điểm và có tín hiệu giám sát cho từng ô, giảm việc tìm kiếm mù. Hạn chế chính nằm ở cả bản đồ khởi tạo lẫn quyết định tinh chỉnh:

1. Bản đồ lưới mới đúng 11/52 ca test. Nền tảng định vị chưa đủ tốt để RL sửa bằng các bước nhỏ. Mạng lưới ở checkpoint chọn đạt 53/143 ca train, 10/48 validation: chất lượng đầu vào đã hạn chế trước khi thêm RL.
2. GT hình chữ nhật không phân biệt tổn thương với mô lành bên trong box. Với ô 24 px, vùng nhỏ còn bị lượng tử hóa; ghép các ô sai có thể tạo box quá lớn hoặc lệch. Đây là các giới hạn của cách biểu diễn, chưa đo riêng mức ảnh hưởng từng yếu tố.
3. Dữ liệu độc lập ít và lệch thành phần: train không có Polyp/Blood-fresh, nhưng chúng chiếm 24/48 frame validation. Các nhóm test là Erosion, Angiectasia và Foreign body. Chọn tham số trên validation như vậy có thể không đại diện tốt cho test; chưa thể quy toàn bộ sai số cho thuật toán RL.
4. RL cải thiện ngưỡng thành công trên validation nhưng vẫn sửa hỏng box trên test. Học hành động mẫu theo lợi ích một bước cũng chưa chuyển thành chính sách ổn định sau cập nhật Q; cần kiểm tra sâu hơn trước khi kết luận nguyên nhân chính xác của biến thể này.

**Hướng nên làm tiếp:** ưu tiên nâng chất lượng bản đồ ô trước: lấy tập nhỏ nhưng đủ nhóm bệnh ở train/validation, giữ tách video/bệnh nhân; thử đa tỉ lệ 7×7, 14×14, 28×28 và fine-tune encoder có kiểm soát. Sau đó mới đánh giá RL có tăng thêm so với bước ghép ô hay không. Không đổi split/test hiện tại rồi báo như thể kết quả vẫn so sánh trực tiếp được; cần ghi phiên bản thí nghiệm mới. Chưa có bằng chứng phương án này là “tốt nhất”.

## 5. Ảnh minh họa và nguồn tham khảo

Ảnh test lấy frame giữa mỗi đoạn của cả 5 video, không chọn theo kết quả đẹp. GT xanh; box dự đoán đỏ nét đứt. Màu sáng trên bản đồ là điểm ô cao, không phải xác suất đã hiệu chuẩn.

### Lưới, điểm ô và box trên test

![Lưới, điểm ô và box trên test](grid_test_examples.png)

### Bản đồ điểm qua các mốc train

![Bản đồ điểm qua các mốc train](grid_training_progress.png)

### Các bước thay đổi tọa độ của DQN

![Các bước thay đổi tọa độ của DQN](grid_rl_trajectory.png)

Cơ sở tham khảo: [Active Object Localization with Deep Reinforcement Learning, ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/html/Caicedo_Active_Object_Localization_ICCV_2015_paper.html) nghiên cứu agent biến đổi box; [Grid R-CNN, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Lu_Grid_R-CNN_CVPR_2019_paper.html) nghiên cứu định vị có hướng dẫn bằng lưới điểm. Bản thử này là thiết kế kết hợp riêng, **không phải triển khai lại Grid R-CNN**; lưới phủ ô ở đây khác lưới điểm định vị của bài báo.

Mã mới: `<WORKSPACE>\Fetal-congetinal-heart-disease-main-current-20261015\grid_square_rl_pilot.py`. Checkpoint, log và cấu hình: `<WORKSPACE>\Fetal-congetinal-heart-disease-main-current-20261015\data\grid_square_rl_pilot`. `evidence.json` kèm báo cáo lưu manifest, số liệu, box từng bước, hành động và dấu kiểm mã nguồn. Các file thuật toán cũ không thay đổi.
