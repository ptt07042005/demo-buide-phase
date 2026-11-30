# Hướng dẫn Demo chi tiết (Demo Playbook) — M32: Fine-tune YOLO Detection (BDD100K Subset)

Tài liệu này hướng dẫn từng bước thao tác, lời thoại gợi ý, chọn ảnh "Hero", xử lý sự cố và bộ câu hỏi Q&A để trình diễn sản phẩm **M32** trôi chảy, chuyên nghiệp trước giảng viên/mentor (áp dụng cho cả **1 người demo MVP** lẫn **nhóm 5 người bảo vệ chính thức**).

---

## 1. Thông tin & Liên kết Truy cập Nhanh

| Tài nguyên | Đường dẫn / Liên kết | Mục đích sử dụng khi Demo |
| :--- | :--- | :--- |
| **Web Demo Online (Chính)** | https://m32-bdd100k-yolo-demo.streamlit.app/ | Màn hình trình diễn chính (chạy trực tiếp trên trình duyệt, không cần cài đặt) |
| **GitHub Repository** | https://github.com/ptt07042005/demo-buide-phase | Chứng minh cấu trúc code sạch, lịch sử commit, config tái lập (`seed=42`) |
| **Google Colab Notebook** | https://colab.research.google.com/github/ptt07042005/demo-buide-phase/blob/main/notebooks/M32_BDD100K_YOLO_Colab.ipynb | Minh chứng pipeline huấn luyện & đánh giá tự động trên GPU T4 |
| **Báo cáo Train/Eval (.md)** | `reports/train_eval_report.md` | Nộp kèm bài & đối chiếu số liệu chính thức |
| **Báo cáo Data Audit (.md)** | `reports/data_audit_report.md` | Minh chứng quy trình làm sạch & kiểm duyệt dữ liệu |
| **Weights đầy đủ (`.pt` + `.onnx`)** | Google Drive: `MyDrive/M32-Build-Phase-Outputs/m32_full_artifacts.zip` | Gói trọng số nộp bài (gồm cả PyTorch `.pt` gốc + ONNX triển khai) |

---

## 2. Checklist Chuẩn bị Trước Giờ Demo (Bắt buộc!)

### A. Trước giờ Demo 15 phút
- [ ] Chuẩn bị sẵn trên Desktop/Downloads:
  - **1–2 ảnh giao thông ngoài tập BDD100K** (VD: ảnh camera hành trình hoặc ảnh đường phố Việt Nam `.jpg`/`.png`) để sẵn sàng upload nếu giám khảo yêu cầu test dữ liệu mới.
  - **1 clip dashcam ngắn 5–10 giây (`.mp4`, nhẹ <10 MB)** để demo suy luận video (nếu có thời gian).
- [ ] Kiểm tra bản **Backup Local Offline** phòng trường hợp Wi-Fi phòng thi bị nghẽn:
  ```powershell
  cd "d:\Build - Phase"
  .\.venv\Scripts\streamlit run streamlit_app.py
  ```
  Mở `http://localhost:8501` — giao diện và kết quả **giống hệt 100%** bản online nhưng chạy cục bộ không cần Internet!

### B. Trước giờ Demo 5 phút (Chống ngủ đông / Cold Start)
- [ ] Mở sẵn **3 tab Chrome** theo thứ tự:
  1. **Tab 1 (Chính):** https://m32-bdd100k-yolo-demo.streamlit.app/
  2. **Tab 2 (Code/Docs):** https://github.com/ptt07042005/demo-buide-phase
  3. **Tab 3 (Backup Local — tùy chọn):** `http://localhost:8501`
- [ ] Trên Tab 1 (Streamlit Cloud):
  - Nếu thấy nút **"Yes, get this app back up!"** (do free tier tự ngủ đông sau thời gian không có người truy cập), bấm ngay để đánh thức server (~20 giây).
  - Kiểm tra Sidebar bên trái hiển thị đủ **3 tích xanh**:
    - `M0 Zero-shot`: ✅ `10.2 MB`
    - `M1 Baseline FT`: ✅ `10.2 MB`
    - `M2 Pilot FT`: ✅ `36.2 MB`
  - **Warm-up cache:** Bấm sang Tab **⚖️ So sánh 3 Mốc (Side-by-Side)** một lần để cả 3 model ONNX được nạp sẵn vào `@st.cache_resource`. Từ lúc này trở đi, mọi thao tác đổi ảnh hay kéo thanh trượt sẽ phản hồi trong **~0.2–0.4 giây**.
- [ ] Đặt phóng to trình duyệt (`Ctrl + 0`, zoom 100%, tắt thanh bookmark nếu màn chiếu nhỏ) để 3 cột ảnh Side-by-Side hiển thị rõ nét nhất.

---

## 3. Làm quen Giao diện Web Demo (Bản đồ nút bấm)

### Thanh điều khiển bên trái (Sidebar — `⚙️ Cấu hình suy luận`)
- **Confidence Threshold (`0.05 – 0.90`, mặc định `0.25`):** Ngưỡng độ tự tin tối thiểu để hiển thị bounding box. Kéo **giảm** → bắt được nhiều vật thể mờ/xa hơn (tăng Recall); kéo **tăng** → lọc bớt nhận diện nhiễu (tăng Precision).
- **NMS IoU Threshold (`0.10 – 0.90`, mặc định `0.50`):** Ngưỡng gộp các khung hình chồng lấn (Non-Maximum Suppression). Giữ nguyên `0.50` khi demo.
- **Hiển thị điểm Confidence:** Bật/tắt số điểm xác suất trên nhãn (nên giữ **Bật**).
- **Lọc Class hiển thị:** Chọn hoặc bỏ chọn bất kỳ class nào trong 9 class (`person`, `rider`, `car`, `truck`, `bus`, `motor`, `bike`, `traffic light`, `traffic sign`) để tập trung quan sát từng nhóm đối tượng.

### 3 Tab chính trên màn hình
1. **`🎯 Live Inference (Ảnh & Video)`:** Suy luận chi tiết với 1 model tùy chọn (mặc định `M2 Pilot FT`), hiển thị 4 thẻ KPI (`Tổng đối tượng`, `Số class`, `Latency ms`, `FPS`), ảnh gốc vs ảnh detect, bảng đếm class, bảng tọa độ từng box và nút tải `.png` / `.mp4`.
2. **`⚖️ So sánh 3 Mốc (Side-by-Side)`:** Chạy đồng thời **M0 Zero-shot vs M1 Baseline FT vs M2 Pilot FT** trên **cùng 1 ảnh**, đặt 3 kết quả cạnh nhau kèm bảng chênh lệch số đối tượng (`Traffic Sign`, `Traffic Light`, `Person + Rider`, và từng class).
3. **`📊 Train & Eval Report`:** Dashboard báo cáo đánh giá định lượng trên tập `test` khóa cố định (`150 ảnh / 2,688 boxes`), gồm 4 thẻ Delta KPI, bảng 9 class, bảng công bằng 7 class giao COCO, toàn bộ biểu đồ PNG, Confusion Matrix, Learning Curves, lưới so sánh định tính 2×2 và nút tải báo cáo `.md` / `.json`.

---

## 4. Top 4 Ảnh "Hero" Nên Chọn Khi Demo (Đã đo thực tế qua cả 3 Model)

Các ảnh này đã có sẵn trong dropdown **`Chọn ảnh mẫu (ngày / đêm)`** ở cả Tab 1 và Tab 2 (tại ngưỡng mặc định `conf=0.25, iou=0.50`):

| Thứ tự | Tên trong Dropdown | Bối cảnh | M0 Zero-shot | M1 Baseline FT | M2 Pilot FT | Điểm nhấn nên chỉ ra cho giám khảo |
| :-: | :--- | :--- | :---: | :---: | :---: | :--- |
| **#1 (Nên mở đầu tiên!)** | `sample_01_daytime_b1d0a191.jpg [daytime]` | Phố đông, trời tuyết (`38` GT) | `15` obj (`0` sign, `0` light, `9` person) | `26` obj (`2` sign, `2` light, `13` person) | **`34` obj (`4` sign, `9` light, `12` person)** | Bước nhảy ngoạn mục nhất: M0 bỏ sót toàn bộ đèn & biển báo, M2 bắt tới **9 đèn tín hiệu + 4 biển báo** gần sát Ground Truth! |
| **#2 (Cảnh ban đêm)** | `sample_04_night_b21bfb83.jpg [night]` | Đường phố ban đêm (`41` GT) | `8` obj (`0` sign, `1` light) | `17` obj (`4` sign, `3` light) | **`22` obj (`6` sign, `8` light)** | Chứng minh độ bền vững trong điều kiện tối & chói đèn pha: M2 bắt **8 đèn tín hiệu + 6 biển báo** (gấp 8× M0). |
| **#3 (Người đi bộ & Tuyết)** | `sample_03_daytime_b2046bcf.jpg [daytime]` | Phố tuyết, vật thể nhỏ (`36` GT) | `8` obj (`0` sign, `0` light, `0` person) | `14` obj (`4` sign, `1` light, `0` person) | **`21` obj (`5` sign, `3` light, `5` person)** | M2 phát hiện tới **5 người đi bộ** mà cả M0 lẫn M1 đều bỏ sót! |
| **#4 (Hoàng hôn/Ngược sáng)** | `sample_07_dawn_dusk_b27098c3.jpg [dawn/dusk]` | Hoàng hôn ngược sáng (`37` GT) | `17` obj (`0` sign, `0` light) | `18` obj (`2` sign, `0` light) | **`28` obj (`2` sign, `2` light)** | Thể hiện hiệu quả augmentation ánh sáng `hsv_v`/`hsv_s` ở M2 (`dawn/dusk` AP tăng từ `0.155 → 0.196`). |

---

## 5. Kịch bản Demo Chi tiết Từng Phút

> **Mẹo vàng khi trình bày:** Hãy demo **Tab 2 trước → Tab 1 → Tab 3**. Lý do: Tab 2 tạo tác động thị giác mạnh nhất ngay phút đầu tiên, giúp giám khảo hiểu ngay giá trị của fine-tune trước khi đi sâu vào số liệu.

### Phiên bản A — Demo Đầy đủ (6–7 phút, khuyến nghị khi bảo vệ chính thức)

#### Phút 0:00 – 0:45 | Mở bài & Kiến trúc tổng quan
- **Thao tác màn hình:** Đứng ở trang chủ Web App, lia chuột nhẹ qua tiêu đề và Sidebar 3 model ONNX (✅).
- **Lời thoại gợi ý:**
  > *"Em xin trình bày demo đề tài **M32 — Fine-tune YOLO Detection trên BDD100K Subset**. Hệ thống hoàn thiện đầy đủ 3 đầu ra gồm: quy trình huấn luyện & báo cáo đánh giá 3 mốc, bộ trọng số `.pt`/`.onnx`, và ứng dụng Web Demo online này.*
  > *Để chứng minh hiệu quả fine-tune một cách khách quan, nhóm thiết kế **3 mốc đánh giá trên cùng một tập test khóa cố định 150 ảnh (`seed=42`)**: **M0** là pretrained YOLO11n gốc trên COCO, **M1** là Baseline fine-tune mặc định (`imgsz=640`), và **M2** là Pilot fine-tune với YOLO11s tối ưu cho camera hành trình (`imgsz=768`, augmentation ánh sáng ngày/đêm). Toàn bộ web demo chạy trực tiếp bằng **ONNX Runtime** (~180 MB RAM, không cần PyTorch) để triển khai mượt miễn phí trên CPU."*

#### Phút 0:45 – 2:45 | Demo Tab 2 — `⚖️ So sánh 3 Mốc (Side-by-Side)` *(Điểm nhấn cao trào!)*
- **Thao tác màn hình:**
  1. Bấm sang tab **`⚖️ So sánh 3 Mốc (Side-by-Side)`**.
  2. Ở mục `Chọn ảnh mẫu (ngày / đêm)`, chọn ảnh Hero #1: **`sample_01_daytime_b1d0a191.jpg [daytime]`**.
  3. Cuộn nhẹ xuống cho giám khảo thấy cả 3 khung hình song song lẫn bảng `So sánh nhanh số đối tượng phát hiện được`.
  4. Đổi sang ảnh Hero #2: **`sample_04_night_b21bfb83.jpg [night]`**.
  5. Ở Sidebar, kéo `Confidence Threshold` từ `0.25` lên `0.45`, chờ 0.3s ảnh cập nhật box, rồi trả về lại `0.25`.
- **Lời thoại gợi ý:**
  > *"Đầu tiên em xin demo trực quan sự cải thiện từ Baseline lên Pilot trên cùng một khung hình phố đông trời tuyết (`sample_01_daytime`):*
  > - *Bên trái là **M0 Zero-shot COCO**: chỉ phát hiện được **15 đối tượng** và **bỏ sót 100% biển báo và đèn giao thông** (0/0) vì domain dashcam khác ảnh COCO và COCO không có class `traffic sign` đầy đủ.*
  > - *Ở giữa là **M1 Baseline Fine-tune**: đã bắt tăng lên **26 đối tượng**, bắt đầu nhận được 2 biển báo và 2 đèn tín hiệu.*
  > - *Bên phải là **M2 Pilot Fine-tune (`768px`)**: nhận diện tới **34 đối tượng**, gồm **4 biển báo và 9 đèn tín hiệu giao thông nhỏ ở xa**.*
  > *Tiếp theo em chuyển sang cảnh **ban đêm (`sample_04_night`)** có độ chói đèn pha cao — M0 chỉ bắt được 8 vật thể (1 đèn), trong khi M2 bắt lên **22 vật thể với 8 đèn giao thông và 6 biển báo**. Khi em kéo thanh `Confidence Threshold` ở bên trái, cả 3 model ONNX đều suy luận trực tiếp lại ngay lập tức."*

#### Phút 2:45 – 4:00 | Demo Tab 1 — `🎯 Live Inference (Ảnh & Video)`
- **Thao tác màn hình:**
  1. Bấm sang tab **`🎯 Live Inference (Ảnh & Video)`**, giữ model mặc định **`M2 · Pilot Fine-tune (YOLO11s Tuned)`**.
  2. Chọn ảnh Hero #3 **`sample_03_daytime_b2046bcf.jpg [daytime]`** → chỉ vào 4 thẻ KPI (Tổng đối tượng `21`, Số class, Latency `ms`, FPS) và bảng tọa độ chi tiết phía dưới.
  3. Vào Sidebar mục **Lọc Class hiển thị**, thử bỏ chọn `car` hoặc chỉ giữ `person`, `traffic light`, `traffic sign` để minh họa lọc trực quan, rồi chọn lại tất cả.
  4. *(Nếu chuẩn bị sẵn ảnh/video ngoài máy):* Chọn **`Upload ảnh từ máy`** (hoặc chuyển sang **`Video ngắn (.mp4)`** với `stride=3`, `max_frames=60` và bấm **`🚀 Chạy nhận diện trên Video`**).
  5. Chỉ vào nút **`⬇️ Tải ảnh kết quả (.png)`**.
- **Lời thoại gợi ý:**
  > *"Ở Tab Live Inference, người dùng có thể chọn từng mốc model, lọc theo từng nhóm class cụ thể, xem tốc độ suy luận thực tế trên CPU và tải kết quả về. Hệ thống cũng hỗ trợ upload trực tiếp ảnh mới hoặc clip video `.mp4` từ máy tính."*

#### Phút 4:00 – 5:45 | Demo Tab 3 — `📊 Train & Eval Report` *(Chốt khoa học + Error Analysis)*
- **Thao tác màn hình:**
  1. Bấm sang tab **`📊 Train & Eval Report`**.
  2. Chỉ lần lượt từ trên xuống dưới:
     - **Bảng 1 (Toàn bộ 9 class)** & **Bảng 2 (7 class giao COCO)**.
     - **Biểu đồ `Tiến trình cải thiện M0 → M1 → M2`** và **`AP@50-95 chi tiết theo từng Class`**.
     - **Biểu đồ `Độ bền vững Ngày vs Đêm`**, **`Confusion Matrix — Pilot FT (M2)`** và **`Phân bố dữ liệu sau Data Audit`**.
     - **Mục 5: `Thư viện so sánh định tính (Ground Truth vs M0 vs M1 vs M2)`** — chọn `panel_01_daytime_b1d0a191.jpg` hoặc `panel_05_night_b21bfb83.jpg` để đối chiếu trực tiếp với Ground Truth!
     - Chỉ vào 2 nút tải **`⬇️ Tải Train/Eval Report (.md)`** và **`⬇️ Tải Metrics Summary (.json)`**.
- **Lời thoại gợi ý:**
  > *"Về mặt định lượng trên tập test khóa cố định 150 ảnh (`2,688` boxes):*
  > - *Trước khi train, pipeline **Data Audit** đã làm sạch từ `18,071 → 18,025` boxes (loại bỏ class `train` quá hiếm, 39 box nhiễu `<4px`/`<24px²`, 1 box trùng lặp `IoU >= 0.95`) và chạy QA audit xác nhận **0 data leakage**.*
  > - ***M1 Baseline FT** đã cải thiện rõ rệt so với **M0 Zero-shot**: `mAP@50-95` từ `0.1383 → 0.1615`, `mAP@50` từ `0.2376 → 0.3064 (+6.9%)`, `Recall` từ `0.2115 → 0.2503`; đặc biệt ở ảnh **ban đêm**, `mAP@50-95` tăng mạnh từ `0.1681 → 0.2610`.*
  > - *Trên biểu đồ **Per-Class AP@50-95**, **M2 Pilot FT** tạo bước nhảy lớn nhất ở các đối tượng trọng tâm & nhỏ: `car` (`0.274 → 0.378`), `traffic light` (`0.031 → 0.133`, **gấp 4.3 lần M0**), `traffic sign` (`0.018 → 0.208`, **gấp 11.6 lần M0**) và bối cảnh `dawn/dusk` (`0.155 → 0.196`).*
  > - *Tuy nhiên qua **Error Analysis & Confusion Matrix**, nhóm cũng thẳng thắn phát hiện một điểm cần tối ưu: ở vòng MVP `fast` (700 ảnh train), 4 class thiểu số (`motor` chỉ có 23 box train, `rider` 33 box, `bike` 58 box) quá ít mẫu, cộng với `AdamW lr0=0.005` hơi cao khiến macro-mAP trung bình 9 class của M2 (`0.1327`) tạm thấp hơn M1 (`0.1615`)."*

#### Phút 5:45 – 6:30 | Kết luận & Lộ trình nâng cấp Bản Final (Phase 2)
- **Thao tác màn hình:** Chuyển nhanh qua Tab GitHub (chỉ vào `docs/labeling_guideline.md`, `configs/train_config.yaml`, `notebooks/M32_BDD100K_YOLO_Colab.ipynb`).
- **Lời thoại gợi ý:**
  > *"Từ phát hiện Error Analysis này, lộ trình nâng cấp bản Final cùng cả nhóm 5 người đã rất rõ ràng và không cần sửa code: nhóm tập trung review/bổ sung nhãn cho 4 class hiếm (`rider`, `motor`, `bike`, `bus`) và ảnh ban đêm trên Roboflow theo `docs/labeling_guideline.md`, hạ `lr0=0.001` cho M2, bật `DATA_MODE = 'team_yolo'` + `PROFILE = 'full'` (1,600 ảnh) trên Colab — toàn bộ weights, báo cáo và link Web Demo này sẽ tự động cập nhật. Em xin cảm ơn và sẵn sàng nhận câu hỏi ạ!"*

---

### Phiên bản B — Demo Siêu nhanh (3 phút, khi thời lượng báo cáo gấp)
1. **0:00 – 0:30:** Giới thiệu nhanh đề M32, 3 mốc (M0 → M1 → M2) và kiến trúc ONNX Runtime trên trang chủ.
2. **0:30 – 1:45:** Vào ngay **Tab 2 (Side-by-Side)** mở `sample_01_daytime_b1d0a191.jpg` (ban ngày: `15 → 26 → 34` obj; `0 → 9` đèn, `0 → 4` biển báo) và `sample_04_night_b21bfb83.jpg` (ban đêm: `8 → 17 → 22` obj).
3. **1:45 – 2:30:** Sang **Tab 3 (Train & Eval Report)** chỉ nhanh bảng 9 class, biểu đồ Per-Class AP (`car`/`traffic light`/`traffic sign`), lưới 2×2 đối chiếu Ground Truth và nhận xét Error Analysis 4 class hiếm.
4. **2:30 – 3:00:** Chốt lộ trình Phase 2 (gắn annotation nhóm 5 người `team_yolo` + hạ `lr0=0.001` cho M2).

---

## 6. Phân vai khi Demo Nhóm 5 Người (Nếu bảo vệ tập thể)

| Thành viên | Phần trình bày | Thời lượng |
| :--- | :--- | :---: |
| **TV 1 (Lead)** | Giới thiệu bài toán M32, kiến trúc pipeline (Colab → ONNX → Streamlit Cloud) & điều khiển máy demo chính | 1 phút |
| **TV 2 & TV 3 (Data)** | Trình bày Data Audit (`18,071 → 18,025` boxes, QA 0 leakage) & quy chuẩn gán nhãn 9 class (`labeling_guideline.md`) | 1.5 phút |
| **TV 5 (Demo Live)** | Trình diễn trực tiếp **Tab 2 (Side-by-Side)** với ảnh ngày/đêm + **Tab 1 (Live Inference)** upload ảnh/video | 2 phút |
| **TV 4 (Eval & ML)** | Trình bày **Tab 3 (Train & Eval Report)**, phân tích số liệu 3 mốc, Confusion Matrix, Error Analysis & kế hoạch tối ưu Final | 2 phút |

---

## 7. Bộ 8 Câu hỏi Q&A Thường Gặp & Cách Trả lời Ăn Điểm

1. **Hỏi: *"Đề yêu cầu dùng annotation của team, sao bản demo này đang dùng BDD100K subset?"***
   - **Đáp:** Để ra sản phẩm chạy thật sớm nhất và kiểm chứng toàn bộ kiến trúc end-to-end, nhóm triển khai theo 2 giai đoạn: Phase 1 (MVP) dùng BDD100K subset đã qua pipeline **Data Audit & Cleaning** riêng của nhóm (`src/data/prepare_subset.py`, `audit_yolo.py`); đồng thời đã viết sẵn chế độ `--mode team_yolo` và `docs/labeling_guideline.md` để Phase 2 nhóm 5 người review/bổ sung nhãn trên Roboflow (Model-Assisted Labeling + QA) rồi cắm thẳng vào notebook re-train mà không phải sửa code.

2. **Hỏi: *"Tại sao M0 Zero-shot trên 9 class và 7 class giao COCO có Precision cao (`0.617` / `0.650`) hơn M1 nhưng mAP lại thấp hơn?"***
   - **Đáp:** Pretrained COCO rất "bảo thủ" trên góc quay dashcam BDD100K — nó chỉ bắt những xe lớn ở gần camera (ít False Positive nên Precision cao), nhưng bỏ sót rất nhiều vật thể nhỏ/xa/ban đêm và gần như không biết `traffic sign`/`rider`, dẫn đến **Recall rất thấp (`0.2115`)** và kéo `mAP@50-95` (`0.1383`) và `mAP@50` (`0.2376`) xuống thấp hơn hẳn M1 (`0.1615` / `0.3064`).

3. **Hỏi: *"Vì sao M2 Pilot FT có macro-mAP tổng 9 class (`0.1327`) tạm thấp hơn M1 (`0.1615`)?"***
   - **Đáp:** Nhìn bảng Per-Class sẽ thấy ngay bản chất: M2 **thắng vượt trội** ở các class đủ dữ liệu & vật thể nhỏ (`car`: `0.378` vs `0.333`, `traffic light`: `0.133` vs `0.074`, `traffic sign`: `0.208` vs `0.133`). Macro-mAP tổng 9 class tính trung bình đều cho cả 4 class siêu hiếm (`motor` chỉ có 23 box train, `rider` 33 box, `bike` 58 box), trong khi vòng `fast` dùng `AdamW lr0=0.005` hơi lớn làm model `yolo11s` lớn hơn dễ quá khớp trên class hiếm. Giải pháp rất rõ: hạ `lr0=0.001` (hoặc `optimizer="auto"`) + tăng dữ liệu tập `full` (1,600 ảnh) / bổ sung nhãn nhóm 5 người cho 4 class hiếm.

4. **Hỏi: *"Tại sao nhóm lại tách riêng bảng so sánh 7 class giao nhau với COCO?"***
   - **Đáp:** Vì COCO-80 không có class `rider` và chỉ có `stop sign` (chứ không có đủ các biển báo tốc độ/chỉ dẫn của `traffic sign`). Nếu chỉ so trên 9 class thì có thể bị bắt bẻ là "so không công bằng cho COCO". Tách thêm bảng **7 class trùng khớp 1-1** (`person`, `car`, `truck`, `bus`, `motor`, `bike`, `traffic light`) giúp tách bạch rạch ròi giữa *lợi thế học thêm class mới* và *lợi thế thu hẹp domain gap (dashcam/ban đêm/vật thể nhỏ)*.

5. **Hỏi: *"Nhóm tính `mAP@50-95`, `Precision`, `Recall` bằng công cụ gì để đảm bảo 3 mốc chấm công bằng?"***
   - **Đáp:** Nếu gọi trực tiếp `ultralytics.val()` trên M0 COCO thì chỉ số class ID bị lệch hoàn toàn (ví dụ COCO ID `1` là `bicycle` còn BDD100K ID `1` là `rider`). Do đó nhóm tự xây bộ đánh giá thống nhất `src/eval/metrics_engine.py` chuẩn **COCO 101-point interpolation** (khớp `pycocotools`), áp dụng map class tường minh cho M0 (`configs/classes.yaml`) và chấm cả 3 file ONNX trên cùng 1 tập `test` khóa cố định (`seed=42`).

6. **Hỏi: *"Tại sao triển khai web lại dùng ONNX Runtime thay vì load trực tiếp `.pt` của PyTorch?"***
   - **Đáp:** Free tier Streamlit Cloud giới hạn ~1 GB RAM; cài `PyTorch + Ultralytics` ngốn >1 GB RAM rất dễ crash OOM và cài đặt chậm. Export sang ONNX kết hợp bộ letterbox + vectorized NMS thuần NumPy (`src/inference/onnx_detector.py`) giúp app chỉ dùng **~150–200 MB RAM**, khởi động trong ~19 giây và suy luận CPU nhanh gấp ~2–3×, trong khi vẫn giữ đầy đủ file `.pt` gốc để nộp bài và fine-tune tiếp.

7. **Hỏi: *"Làm sao nhóm đảm bảo không bị Data Leakage giữa tập `train`, `val` và `test`?"***
   - **Đáp:** Tập `train` được lấy tách biệt hoàn toàn từ official BDD100K train shards, còn `val` và `test` được chia không trùng lặp từ official BDD100K val shard theo chiến lược phân tầng ánh sáng (`stratified by timeofday`, `seed=42`). Trước khi train, script `src/data/audit_yolo.py` tự động kiểm tra giao tập ID ảnh giữa 3 split (`train_val_overlap = 0`, `train_test_overlap = 0`, `val_test_overlap = 0`) và lưu kết quả tại `reports/qa_audit.json`.

8. **Hỏi: *"Nếu triển khai thực tế trên xe / edge device thì chọn M1 hay M2?"*
   - **Đáp:** Có đánh đổi rõ ràng giữa độ trễ và độ chính xác vật thể nhỏ: **M1 (`yolo11n@640`, 10.2 MB)** rất nhẹ (~33 ms/ảnh trên CPU laptop), phù hợp thiết bị nhúng cấu hình thấp ưu tiên FPS cao; **M2 (`yolo11s@768`, 36.2 MB)** nhận diện biển báo & đèn tín hiệu ở xa tốt hơn rõ rệt, phù hợp thiết bị có GPU biên (Jetson Orin Nano / TensorRT FP16) nơi tốc độ vẫn đạt real-time >30 FPS.

---

## 8. Xử lý Sự cố Nhanh Trong Lúc Demo (Troubleshooting)

| Tình huống | Cách xử lý ngay trong 10 giây |
| :--- | :--- |
| **Streamlit Cloud hiện màn hình ngủ đông (*"This app has gone to sleep"*)** | Bấm nút xanh **"Yes, get this app back up!"** → đợi ~20 giây. Trong lúc chờ, trình bày phần Mở bài & Kiến trúc tổng quan. |
| **Wi-Fi phòng thi chậm / mất mạng** | Chuyển ngay sang tab Backup Local đã bật sẵn bằng `.\.venv\Scripts\streamlit run streamlit_app.py` (`http://localhost:8501`) — chạy mượt 100% offline! |
| **Upload video `.mp4` chạy hơi lâu trên CPU miễn phí** | Đặt `Lấy mẫu mỗi N frame = 4` hoặc `5` và `Số frame tối đa = 45` (hoặc `60`) để video xử lý xong trong ~10–15 giây. |
| **Muốn làm mới lại toàn bộ ảnh/cache trên Web** | Nhấn phím **`R`** trên bàn phím (hoặc bấm menu `⋮` góc trên phải → **Rerun**). |
