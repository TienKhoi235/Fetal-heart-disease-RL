# KẾT QUẢ THỬ NGHIỆM HƯỚNG RL CHO BÀI TOÁN ĐỊNH VỊ TỔN THƯƠNG

## 1. Kết quả

| Phương pháp | Kết quả chính |
|---|---|
| Rainbow DQN trên CADICA | 0/56 box đúng |
| Rainbow DQN trên Kvasir | Tốt nhất 1/40 box đúng |
| Faster R-CNN top-1 trên CADICA | 16 TP, 17 FP, IoU trung bình 0,291 |
| Faster R-CNN kết hợp Rainbow DQN/PPO | Không cải thiện số TP ổn định; một số cấu hình làm giảm TP hoặc IoU |
| Contextual bandit chọn trong top-5 proposal | Không lựa chọn proposal tốt hơn confidence gốc của detector |

Các cải tiến như điều chỉnh reward, hạn chế dừng sớm, behavior cloning, curriculum learning và encoder ResNet-18 chưa tạo ra mức cải thiện ổn định. Một số cấu hình tăng nhẹ kết quả trên validation nhưng không duy trì được trên test. Trong mô hình kết hợp, kết quả chủ yếu đến từ proposal của Faster R-CNN; RL chưa cho thấy đóng góp rõ ràng.

## 2. Nguyên nhân chính

1. **Tín hiệu reward thưa:** tổn thương nhỏ khiến IoU thường bằng hoặc gần 0 trong quá trình tìm kiếm, nên agent khó xác định hành động phù hợp.
2. **Dữ liệu độc lập còn hạn chế:** số bệnh nhân và video train chưa đủ lớn, dẫn đến hiện tượng học tốt trên train hoặc validation nhưng không tổng quát sang test.
3. **Bài toán tối ưu phức tạp:** agent phải đồng thời học vị trí, kích thước box và thời điểm kết thúc; sai lệch ở một bước có thể làm mất vùng tổn thương.
4. **Đặc trưng hình ảnh chưa đủ phân biệt:** encoder tiền huấn luyện vẫn chưa giúp policy nhận biết ổn định hướng cần dịch chuyển.
5. **RL không bổ sung giá trị cho detector:** khi bắt đầu từ proposal tốt, policy thường giữ nguyên hoặc làm giảm chất lượng box.
6. **Giới hạn một box trên mỗi ảnh:** cấu hình hiện tại chưa phù hợp với các ảnh có nhiều vùng tổn thương.

Nhìn chung, kết quả hiện tại chưa đủ tốt để sử dụng RL trực tiếp làm detector hoặc đưa hướng này thành phương pháp chính của nghiên cứu.
