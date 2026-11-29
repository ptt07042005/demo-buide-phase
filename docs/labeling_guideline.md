# Quy chuẩn Gán nhãn & Kiểm duyệt Annotation (Labeling Guideline) — M32

Tài liệu này giúp nhóm **5 thành viên** gán nhãn và kiểm duyệt (QA) bộ dữ liệu **BDD100K Subset** nhất quán trên **Roboflow** (hoặc CVAT/Label Studio), đảm bảo chất lượng nhãn cao cho vòng huấn luyện **Final Pilot**.

---

## 1. Quy trình Khuyên dùng: Model-Assisted Labeling + Human QA

Thay vì vẽ tay từ đầu 100% (rất tốn công và dễ bỏ sót biển báo/đèn nhỏ):
1. Chọn **300–500 ảnh** từ tập BDD100K subset (ưu tiên ảnh **ban đêm**, **trời mưa**, **ngã tư đông xe** và các khung hình có nhiều `rider`, `motor`, `bike`, `bus`).
2. Upload lên **Roboflow Workspace** (Free tier, mời đủ 5 thành viên) kèm nhãn pre-label từ bước MVP hoặc từ model M1.
3. Chia đều mỗi thành viên phụ trách **60–100 ảnh** để **review, sửa box lệch, gán bổ sung đối tượng bị sót và xóa box nhiễu**.
4. 1 thành viên đóng vai **QA Reviewer** kiểm tra chéo ngẫu nhiên 15% số ảnh của mỗi người trước khi Export định dạng **YOLO v8/v11 TXT**.

---

## 2. Định nghĩa 9 Class chuẩn hóa

| ID | Class Name | Mô tả & Quy tắc vẽ Box | Lưu ý dễ nhầm |
| :-: | :--- | :--- | :--- |
| 0 | `person` | Người đi bộ trên vỉa hè, qua đường, đứng ven đường. | **Không** gán `person` cho người đang lái xe đạp/xe máy (dùng `rider`). |
| 1 | `rider` | Người đang ngồi/điều khiển xe đạp hoặc xe máy. | Box chỉ ôm **người lái**, xe bên dưới gán riêng `bike` hoặc `motor`. |
| 2 | `car` | Ô tô con, sedan, SUV, hatchback, taxi, bán tải nhỏ. | Bao gồm cả xe đỗ bên đường nếu thấy rõ >30% thân xe. |
| 3 | `truck` | Xe tải, xe container, xe van cỡ lớn chở hàng. | Phân biệt với `bus` (không có hàng cửa sổ chở khách dọc thân). |
| 4 | `bus` | Xe buýt công cộng, xe khách cỡ lớn. | Ôm sát toàn thân xe kể cả phần bị che nhẹ. |
| 5 | `motor` | Xe mô tô, xe gắn máy có động cơ. | Nếu có người lái, gán thêm box `rider` tách biệt. |
| 6 | `bike` | Xe đạp thường, xe đạp thể thao. | Phân biệt rõ với `motor` qua bánh nhỏ/không có ống xả/đèn lớn. |
| 7 | `traffic light` | Cụm đèn tín hiệu giao thông (đỏ/vàng/xanh) hướng về phía xe. | Vẽ ôm **khung hộp đèn**, không gán đèn pha xe hoặc đèn đường. |
| 8 | `traffic sign` | Biển báo giao thông (tốc độ, dừng, cấm rẽ, chỉ dẫn, tên đường). | Không gán bảng quảng cáo cửa hàng thương mại. |

> **Class loại bỏ có chủ đích:** `train` (~0.01% mẫu trong BDD100K) được loại bỏ khỏi bộ 9 class để tránh chỉ số `mAP` bị méo do thiếu dữ liệu huấn luyện.

---

## 3. Quy tắc Chất lượng Box (QA Rules)

1. **Ôm sát đối tượng (Tight Box):** Viền box cách mép ngoài đối tượng không quá 2–3 px.
2. **Ngưỡng kích thước tối thiểu:** Không gán các chấm nhiễu quá xa không thể nhận dạng bằng mắt người (`< 6×6 px`). Tuy nhiên với `traffic light` và `traffic sign` còn nhận ra hình dạng/màu sắc thì **phải gán** để model học nhận diện vật thể nhỏ.
3. **Che khuất một phần (Occlusion):** Nếu thấy rõ ≥ 30% đối tượng, vẽ box bao phần nhìn thấy được (không đoán quá xa ra ngoài phần bị che kín).
4. **Không trùng box (No Duplicates):** Mỗi đối tượng chỉ có đúng 1 box duy nhất.
5. **Kiểm tra tự động trước khi train:** Sau khi export từ Roboflow, chạy ngay:
   ```bash
   python -m src.data.prepare_subset --mode team_yolo --raw-dir <thu-muc-roboflow>
   python -m src.data.audit_yolo --dataset-dir data/processed/bdd100k_yolo
   ```
   Bắt buộc `qa_passed: true` (0 lỗi tọa độ, 0 class sai, 0 data leakage giữa `train/val/test`).
