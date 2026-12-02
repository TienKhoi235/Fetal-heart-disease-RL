# Báo cáo chạy thử RL tìm tọa độ — Kvasir Capsule

Ngày 15/10/2026 · Thử nghiệm nhỏ · Seed 0

## 1. Đã chạy đúng nhánh nào?

Chạy trực tiếp `vg_fixmiss3.train` và `vg_fixmiss3.rollout` từ commit `664c65c` (13/10/2026). Các file thuật toán gốc được giữ nguyên và đã đối chiếu với Git. Chỉ bổ sung bộ chạy thử và bộ xuất báo cáo riêng; không xóa kiến trúc cũ.

Nhánh này dùng **Double + Dueling DQN**, không phải Rainbow đầy đủ. Agent bắt đầu từ box tốt nhất do Faster R-CNN đề xuất, sau đó chọn trong 23 hành động: dịch trái/phải/lên/xuống, nới hoặc thu từng cạnh, nhảy sang một trong 10 proposal, hoặc STOP. Tối đa 10 bước/ảnh; bước dịch/nới/thu là 12 px trên ảnh 336×336. Đây là RL điều chỉnh tọa độ có hỗ trợ detector, không phải selector chọn frame và cũng không phải tìm box từ đầu mà không cần detector.

Reward mỗi bước chuyển box là `GIoU(box mới, GT) − GIoU(box cũ, GT) − 0,02`; khi STOP hoặc hết lượt, cộng 2 nếu IoU cuối ≥ 0,5. Khi train, điểm xuất phát gồm 50% box detector OOF, 25% GT được làm lệch và 25% proposal khác. Khi test, chỉ khởi tạo từ detector. Đã kiểm tra bỏ GT khỏi dữ liệu suy luận và thu được chính xác cùng chuỗi box.

## 2. Phạm vi thử nghiệm

- 243 frame có GT, thuộc 21 video: train RL 143 frame/12 video; validation 48 frame/4 video; test 52 frame/5 video. Chia theo video, không trộn frame cùng video giữa ba nhóm RL.
- Mỗi video lấy tối đa 12 frame trong đoạn gán nhãn liên tiếp dài nhất, ưu tiên đoạn giữa; không lựa theo chất lượng dự đoán. Một ảnh có nhiều GT được loại trước lấy mẫu vì nhánh hiện tại chỉ xử lý một GT/ảnh.
- Huấn luyện 1 detector chính trên 191 frame không thuộc test và 4 detector OOF, mỗi model 3 epoch. Giữ kiến trúc và resize nội bộ 800 px của code gốc; dùng mixed precision, batch thực 2 tích lũy thành 6 để phù hợp GPU 8 GB.
- Hai cấu hình RL: không dùng thời gian và dùng ±3 frame; mỗi cấu hình 1.000 vòng, lưu mốc 0/250/500/750/1.000. Giữ nguyên hàm train, reward, mạng và hành động gốc. Chưa bật DINOv2 attention, ensemble 4 model RL hay tracking hai lượt.
- Checkpoint/ngưỡng δ được khóa theo validation trước khi đánh giá test: không thời gian chọn vòng 1.000, δ=0,1; ±3 frame chọn vòng 500, δ=0,25. Cả hai đều được validation cho phép hoạt động, không fallback về detector.

## 3. Kết quả

Trên validation, số frame đạt IoU ≥ 0,5 tăng từ 14/48 lên 20/48 khi không dùng thời gian, và 22/48 khi dùng ±3 frame. Tuy nhiên, mức cải thiện không duy trì trên test:

| Phương pháp | Đúng / 52 | Tỉ lệ IoU ≥ 0,5 | IoU trung bình | Sửa đúng / làm hỏng |
|---|---:|---:|---:|---:|
| Detector ban đầu | 16 | 30.77% | 0.300 | — |
| RL không thời gian | 4 | 7.69% | 0.175 | 0 / 12 |
| RL ±3 frame | 12 | 23.08% | 0.260 | 3 / 7 |

“Sửa đúng” là chuyển từ IoU < 0,5 sang ≥ 0,5; “làm hỏng” là chiều ngược lại. Đây là tỉ lệ định vị một box trên frame có tổn thương, **không phải mAP**, không đánh giá false positive trên frame bình thường.

**Kết luận:** Trong lần chạy nhỏ này, ±3 frame tốt hơn RL không thời gian nhưng vẫn thấp hơn detector ban đầu. Chưa tái lập được kết quả tốt đã chạy trước đây; không thể lấy kết quả này để kết luận toàn bộ hướng RL thất bại.

## 4. Kết quả thấp ở đâu?

1. **Cải thiện trên validation nhưng làm hỏng box trên video mới.** Bản không thời gian sửa 0 và làm hỏng 12 ca test; bản ±3 frame sửa 3 nhưng làm hỏng 7. Ngưỡng hành động chọn theo validation chưa bảo vệ được các box đúng trên test.
2. **Agent chủ yếu chọn lại proposal, chưa thể hiện khả năng chỉnh tọa độ ổn định.** Trên test, bản ±3 frame thực hiện 14 lần nhảy proposal, không có hành động dịch/nới/thu, và STOP ngay ở 40/52 ảnh. Bản không thời gian có 34 lần nhảy và 10 lần nới cạnh trên; STOP ngay ở 30/52 ảnh. Vì vậy, không nên gọi kết quả hiện tại là agent đã học tìm kiếm tọa độ hiệu quả.
3. **Chất lượng đầu vào và khả năng chọn proposal đều còn hạn chế.** Detector ban đầu chỉ đúng 16/52 ảnh. Nếu dùng GT để chọn proposal tốt nhất trong top-10, có thể đúng 33/52 ảnh; đây chỉ là chỉ số chẩn đoán có dùng đáp án, không phải kết quả mô hình. Agent chưa khai thác được các proposal sẵn có này. Con số 33 không phải giới hạn trên của toàn bộ không gian chỉnh box.
4. **Ngân sách và dữ liệu đã rút gọn đáng kể.** Chỉ 3 epoch detector và 1.000 vòng RL, so với mặc định 20 epoch detector và 12.000 vòng của `vg_fixmiss3`. Các frame gần nhau có tương quan cao; 52 frame test chỉ đến từ 5 video. Đây là những yếu tố có thể góp phần gây kết quả thấp, chưa phải nguyên nhân được chứng minh qua ablation.

Reward có GIoU nên không hoàn toàn bằng 0 khi box chưa chạm GT. Tuy nhiên, thưởng kết thúc theo ngưỡng 0,5 không trực tiếp tối ưu việc bám sát biên tổn thương; STOP khi box đã đủ tốt có thể là hành vi hợp lý. Vấn đề ở lần chạy này là hành động sửa sai gây thiệt hại nhiều hơn lợi ích.

## 5. Đối chiếu và bước tiếp theo

Lần thử trước dùng `rl_localize_grid.py`, không phải nhánh đang báo cáo; không dùng kết quả đó để đại diện cho `vg_fixmiss3`. Lần này đúng hàm gốc nhưng **chưa phải tái lập đầy đủ** thí nghiệm tốt trước đây: khác quy mô mẫu, checkpoint detector, ngân sách train và có thể khác các tùy chọn attention/ensemble. Cần đúng lệnh chạy, checkpoint và danh sách split của lần tốt trước để so sánh ngang bằng.

Ưu tiên tiếp theo là tái lập cấu hình đó trước khi thay thuật toán: giữ một tập test khóa cố định, tăng dữ liệu/epoch detector, sau đó chạy đủ vòng RL; so sánh từng thành phần trên validation. Khi đánh giá chính thức cần chia độc lập đến cấp bệnh nhân nếu có định danh và dùng validation tách biệt ở mọi tầng. Quy trình OOF hiện tại theo repo tạo dự đoán ngoài fold cho từng ảnh, nhưng chưa phải nested validation hoàn toàn: detector sinh đặc trưng cho các fold RL train có thể đã học ảnh thuộc fold RL validation; chuẩn hóa đặc trưng cũng dùng toàn bộ nhóm không-test. Test vẫn được giữ riêng.

## 6. Ảnh đối chiếu

Các ảnh progression dùng cố định một frame giữa mỗi video validation, với δ=0 để thấy hành vi agent ở từng mốc, không phải cấu hình ngưỡng đã chọn để chấm test. Ảnh test lấy frame giữa của cả 5 video, không lựa ca tốt. Xanh là GT; đỏ nét đứt là box dự đoán.

### Diễn biến kết quả validation

![Diễn biến kết quả validation](validation_curve.png)

### Box sau các mốc train — RL không thời gian

![Box sau các mốc train — RL không thời gian](progress_temporal0.png)

### Box sau các mốc train — RL ±3 frame

![Box sau các mốc train — RL ±3 frame](progress_temporal3.png)

### So sánh detector và hai cấu hình RL trên test

![So sánh detector và hai cấu hình RL trên test](test_boxes.png)

### Box thay đổi theo từng bước hành động

![Box thay đổi theo từng bước hành động](coordinate_trajectory.png)

## Hồ sơ kiểm chứng

- `evidence.json`: danh sách ảnh/split, kết quả, tọa độ, hành động và SHA-256 mã gốc.
- `predictions.csv`: GT và box trước/sau RL trên từng ảnh test; `per_video.csv`: kết quả theo video.
- Checkpoint, log validation và manifest: `<WORKSPACE>\Fetal-congetinal-heart-disease-main-current-20261015\data\latest_vg_small_run`.
- Lệnh đánh giá lại: `python run_latest_vg_small.py finalize`; xuất báo cáo: `python report_latest_vg_small.py`, chạy tại thư mục clone `<WORKSPACE>\Fetal-congetinal-heart-disease-main-current-20261015`.
- Nguồn thuật toán: [vg_fixmiss3.py tại commit đã chạy](https://github.com/SonTung2308/Fetal-congetinal-heart-disease/blob/664c65c9979d9232c3fb29b39f9c11d0e50687f3/vg_fixmiss3.py).
