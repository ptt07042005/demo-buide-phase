# Báo cáo Huấn luyện & Đánh giá — M32: Fine-tune YOLO Detection (BDD100K Subset)

- **Ngày sinh báo cáo:** `2026-11-29 15:35:33 UTC`
- **Tập Test khóa cố định:** `150` ảnh · `2,688` ground-truth bounding boxes
- **Ngưỡng đánh giá operating point:** `conf >= 0.25`, `NMS IoU = 0.6`, `Match IoU = 0.5`

---

## 1. Bảng tổng hợp kết quả Baseline → Pilot (Toàn bộ 9 class BDD100K)

| Mốc đánh giá | Model | Input | mAP@50-95 | mAP@50 | Precision | Recall | F1 | Latency (ms/ảnh) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M0 Zero-shot** | `m0_zeroshot_coco.onnx` | `640px` | **0.1383** | 0.2376 | 0.6167 | 0.2115 | 0.3150 | 116.9 |
| **M1 Baseline FT** | `m1_baseline_ft.onnx` | `640px` | **0.1615** | 0.3064 | 0.5446 | 0.2503 | 0.3430 | 114.6 |
| **M2 Pilot FT** | `m2_pilot_ft.onnx` | `768px` | **0.1327** | 0.2695 | 0.3281 | 0.2408 | 0.2778 | 411.7 |

### Mức cải thiện định lượng (Delta)

- **M2 Pilot vs M0 Zero-shot:** `mAP50-95`: **-0.0056** | `mAP50`: **+0.0319** | `Precision`: **-0.2886** | `Recall`: **+0.0293**
- **M2 Pilot vs M1 Baseline FT:** `mAP50-95`: **-0.0288** | `mAP50`: **-0.0369** | `Precision`: **-0.2165** | `Recall`: **-0.0095**

---

## 2. So sánh công bằng trên 7 class giao nhau với COCO

> Vì Pretrained COCO không có class `rider` và chỉ có `stop sign` (không có đủ các biển báo giao thông `traffic sign`), bảng dưới đây đo riêng trên **7 class trùng khớp hoàn toàn** (`person`, `car`, `truck`, `bus`, `motor`, `bike`, `traffic light`) để chứng minh hiệu quả thu hẹp **domain gap** (góc quay camera hành trình, ban đêm, vật thể nhỏ).

| Mốc đánh giá | mAP@50-95 (7 class) | mAP@50 (7 class) | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: |
| **M0 Zero-shot** | **0.1753** | 0.3015 | 0.6501 | 0.2711 |
| **M1 Baseline FT** | **0.1729** | 0.3216 | 0.4899 | 0.2698 |
| **M2 Pilot FT** | **0.1366** | 0.2792 | 0.3456 | 0.2514 |

---

## 3. Phân tích chi tiết theo từng Class (Per-Class AP@50-95 & Recall)

| Class | GT Boxes | M0 Zero-shot AP50-95 | M1 Baseline FT AP50-95 | M2 Pilot FT AP50-95 | Pilot Prec | Pilot Rec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `person` | 197 | 0.2472 | 0.2491 | 0.2381 | 0.7563 | 0.4569 |
| `rider` | 9 | 0.0000 | 0.1105 | 0.0307 | 0.0000 | 0.0000 |
| `car` | 1,506 | 0.2735 | 0.3327 | 0.3780 | 0.6849 | 0.6308 |
| `truck` | 69 | 0.1975 | 0.2278 | 0.1141 | 0.3529 | 0.2609 |
| `bus` | 28 | 0.2970 | 0.1462 | 0.0781 | 0.0000 | 0.0000 |
| `motor` | 6 | 0.1052 | 0.1313 | 0.0000 | 0.0000 | 0.0000 |
| `bike` | 10 | 0.0762 | 0.0490 | 0.0152 | 0.0000 | 0.0000 |
| `traffic light` | 365 | 0.0305 | 0.0742 | 0.1326 | 0.6250 | 0.4110 |
| `traffic sign` | 498 | 0.0179 | 0.1328 | 0.2079 | 0.5342 | 0.4076 |

---

## 4. Đánh giá độ bền vững theo điều kiện ánh sáng (Daytime vs Night)

| Điều kiện ánh sáng | Số ảnh Test | M0 Zero-shot mAP50-95 | M1 Baseline FT mAP50-95 | M2 Pilot FT mAP50-95 |
| :--- | ---: | ---: | ---: | ---: |
| `dawn/dusk` | 15 | 0.1545 | 0.1602 | 0.1955 |
| `daytime` | 76 | 0.1563 | 0.1670 | 0.1336 |
| `night` | 59 | 0.1681 | 0.2610 | 0.2081 |

---

## 5. Phân tích lỗi (Error Analysis) & Hướng cải thiện tiếp theo

- **Các class mạnh nhất ở Pilot:** `car` (AP50-95=0.378), `person` (AP50-95=0.238), `traffic sign` (AP50-95=0.208).
- **Các class còn yếu / cần bổ sung dữ liệu label của team:** `motor` (AP50-95=0.000, GT=6), `bike` (AP50-95=0.015, GT=10), `rider` (AP50-95=0.031, GT=9).
- **Nguyên nhân lỗi điển hình trên BDD100K:** (1) Vật thể rất nhỏ ở khoảng cách xa (`traffic light`, `traffic sign` `< 20px`); (2) Chói đèn pha/thiếu sáng vào ban đêm làm giảm Recall của `person`, `rider`, `bike`; (3) Nhầm lẫn giữa `rider` + `bike`/`motor` với `person`.
- **Hành động tiếp theo (Phase 2 — Team 5 người):** Tập trung review/bổ sung nhãn cho nhóm ảnh ban đêm và các class thiểu số (`rider`, `motor`, `bike`, `bus`) trên Roboflow theo `docs/labeling_guideline.md`, sau đó chạy lại notebook để nâng tiếp mAP.

---

## 6. Biểu đồ trực quan đi kèm

- `reports/figures/dataset_distribution.png` — Phân bố class, kích thước box và thời gian trong ngày.
- `reports/figures/milestone_comparison.png` — So sánh tổng thể M0 → M1 → M2.
- `reports/figures/per_class_ap50_95.png` — So sánh chi tiết AP50-95 theo từng class.
- `reports/figures/timeofday_comparison.png` — Độ bền vững Ngày vs Đêm.
- `reports/figures/confusion_matrix_m2_pilot_ft.png` — Ma trận nhầm lẫn của bản Pilot.
- `reports/figures/qualitative/` — Ảnh so sánh trực quan side-by-side trên tập test.
