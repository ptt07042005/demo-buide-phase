# Báo cáo Data Audit & Curation — BDD100K Subset (M32)

- **Nguồn dữ liệu:** `bdd100k_json`
- **Random seed khóa split:** `42`
- **Số class chuẩn hóa:** `9` (`person, rider, car, truck, bus, motor, bike, traffic light, traffic sign`)

## 1. Phân chia tập dữ liệu (Locked Splits)

| Split | Số ảnh | Số bounding boxes | Trung bình box/ảnh |
| :--- | ---: | ---: | ---: |
| `train` | 700 | 12,579 | 17.97 |
| `val` | 150 | 2,758 | 18.39 |
| `test` | 150 | 2,688 | 17.92 |

## 2. Kết quả làm sạch & kiểm duyệt Annotation (Data Cleaning)

| Hạng mục kiểm duyệt | Số lượng |
| :--- | ---: |
| Tổng box thô đầu vào | 18,071 |
| Box giữ lại sau chuẩn hóa | 18,025 |
| Loại bỏ class không dùng (`train`, v.v.) | 2 |
| Cắt biên box vượt khung ảnh (clipped) | 0 |
| Loại bỏ box quá nhỏ / nhiễu (`<4px` hoặc `<24px²`) | 39 |
| Loại bỏ box trùng lặp cùng class (`IoU >= 0.95`) | 1 |
| Ảnh rỗng bị loại | 0 |

## 3. Phân bố theo Class

| ID | Class | Train | Val | Test | Tổng | Tỷ lệ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | `person` | 847 | 192 | 197 | 1,236 | 6.86% |
| 1 | `rider` | 33 | 8 | 9 | 50 | 0.28% |
| 2 | `car` | 6,936 | 1,520 | 1,506 | 9,962 | 55.27% |
| 3 | `truck` | 297 | 76 | 69 | 442 | 2.45% |
| 4 | `bus` | 118 | 29 | 28 | 175 | 0.97% |
| 5 | `motor` | 23 | 7 | 6 | 36 | 0.20% |
| 6 | `bike` | 58 | 10 | 10 | 78 | 0.43% |
| 7 | `traffic light` | 1,831 | 395 | 365 | 2,591 | 14.37% |
| 8 | `traffic sign` | 2,436 | 521 | 498 | 3,455 | 19.17% |

## 4. Nhận xét kỹ thuật phục vụ Pilot Fine-tune

- **Mất cân bằng class (Class Imbalance):** `car`, `traffic sign`, `traffic light` chiếm đa số trong khi `rider`, `motor`, `bike`, `bus` có số lượng thấp hơn nhiều → cần theo dõi sát per-class AP thay vì chỉ nhìn mAP tổng.
- **Tỷ lệ vật thể nhỏ cao:** Nhiều `traffic light` và `traffic sign` nằm ở nhóm `<32×32 px` → là cơ sở trực tiếp cho việc tăng độ phân giải `imgsz=800` ở mốc **M2 Pilot**.
- **Đa dạng điều kiện ánh sáng:** Dữ liệu bao gồm cả `daytime`, `night`, `dawn/dusk` → cần augmentation biến thiên ánh sáng (`hsv_v`, `hsv_s`) và đánh giá riêng theo ngày/đêm.
