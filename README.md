# M32 — Fine-tune YOLO Detection trên BDD100K Subset

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ptt07042005/demo-buide-phase/blob/main/notebooks/M32_BDD100K_YOLO_Colab.ipynb)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://m32-bdd100k-yolo-demo.streamlit.app/)

- **Live Web Demo:** https://m32-bdd100k-yolo-demo.streamlit.app/
- **Hướng dẫn Demo chi tiết (Playbook + Ảnh Hero + Q&A):** [docs/demo_guide.md](docs/demo_guide.md)

Hệ thống end-to-end cho đề tài **M32 (Build Phase — Catalogue mở rộng)**: huấn luyện, kiểm định, đánh giá 3 mốc (**Baseline → Pilot**) và triển khai Web Inference Demo miễn phí cho bài toán phát hiện đối tượng giao thông từ camera hành trình (**BDD100K Subset**).

---

## 1. Tổng quan 3 Đầu ra chính (Deliverables)

1. **Train / Eval Report (`reports/`):**
   - Báo cáo tự động `reports/train_eval_report.md` + dữ liệu chuẩn hóa `reports/metrics_summary.json` & `reports/data_audit.json`.
   - Đối chiếu đầy đủ chỉ số **`mAP@50-95`**, **`mAP@50`**, **`Precision`**, **`Recall`**, **`F1`** trên cùng 1 tập `test` khóa cố định (`seed=42`).
   - Phân tích chuyên sâu: **All 9 BDD100K classes** vs **7 COCO-shared classes** (chứng minh thu hẹp domain gap), **Daytime vs Nighttime**, **Confusion Matrix**, **Learning Curves**, và lưới ảnh **Qualitative Error Analysis 2×2**.
2. **Model Weights (`weights/`):**
   - PyTorch weights gốc (`weights/pt/*.pt`) để nộp bài & tái huấn luyện.
   - ONNX weights tối ưu (`weights/onnx/*.onnx`) dùng cho suy luận nhẹ trên CPU (~150–200 MB RAM, không cần PyTorch).
3. **Web Inference Demo (`app/app.py` / `streamlit_app.py`):**
   - **Tab 1 — Live Inference:** Chọn ảnh mẫu BDD100K ngày/đêm hoặc upload ảnh/video `.mp4`, chỉnh `Confidence`/`IoU`, lọc class, xem tốc độ (ms/FPS), tải kết quả.
   - **Tab 2 — So sánh 3 Mốc Side-by-Side:** Chạy song song **M0 Zero-shot vs M1 Baseline FT vs M2 Pilot FT** trên cùng 1 khung hình + bảng chênh lệch số đối tượng từng class.
   - **Tab 3 — Train & Eval Report Dashboard:** Hiển thị trực tiếp các chỉ số Delta, biểu đồ và tải báo cáo ngay trên web.

---

## 2. Thiết kế 3 Mốc Đánh giá (Baseline → Pilot)

Bộ 9 class chuẩn hóa (loại bỏ `train` quá hiếm sau Data Audit):  
`person`, `rider`, `car`, `truck`, `bus`, `motor`, `bike`, `traffic light`, `traffic sign`.

| Mốc | Model | Input | Cấu hình chính | Mục đích |
| :--- | :--- | :---: | :--- | :--- |
| **M0 · Zero-shot** | `yolo11n` (COCO) | `640px` | Pretrained gốc, map 8 class COCO → BDD100K | Đo khoảng cách domain & thiếu class (`rider`, `traffic sign`) |
| **M1 · Baseline FT** | `yolo11n` | `640px` | Fine-tune mặc định, 30 epochs, `seed=42` | Mốc fine-tune cơ sở |
| **M2 · Pilot FT** | `yolo11s` | `800px` | `AdamW`, `cos_lr`, dashcam HSV/mosaic/mixup aug, 50 epochs | Kéo Recall vật thể nhỏ (`traffic light`/`sign`) & cảnh đêm |

---

## 3. Hướng dẫn Triển khai Nhanh (Từ 0 đến Link Web Online)

### Bước 1 — Đưa repo lên GitHub
Khởi tạo Git và push toàn bộ thư mục dự án lên GitHub repository của bạn (public để deploy Streamlit Cloud miễn phí).

### Bước 2 — Chạy Google Colab Notebook (~35–45 phút trên T4 GPU)
1. Mở [notebooks/M32_BDD100K_YOLO_Colab.ipynb](notebooks/M32_BDD100K_YOLO_Colab.ipynb) trên **Google Colab**.
2. Chọn **Runtime → Change runtime type → T4 GPU**.
3. Điền `GIT_REPO_URL` (hoặc upload thư mục dự án lên Google Drive tại `DRIVE_PROJECT_DIR`).
4. Chọn **Runtime → Run all**. Notebook sẽ tự động:
   - Tải BDD100K subset từ Hugging Face shards (`ChaymaeRami/BDD100kSubset`, ~300 MB, không cần API key).
   - Chạy Data Audit & Cleaning + QA check 0 leakage.
   - Train & Export đủ 3 mốc (`.pt` + `.onnx`) và backup tự động lên Google Drive.
   - Chấm điểm cả 3 mốc trên cùng tập `test` và xuất `reports/` + `sample_images/` + `m32_web_deploy_artifacts.zip`.

### Bước 3 — Cập nhật Artifacts & Deploy Web Miễn phí (Streamlit Community Cloud)
1. Tải `m32_web_deploy_artifacts.zip` từ Google Drive (thư mục `M32-Build-Phase-Outputs`) và giải nén đè vào thư mục gốc dự án (`weights/onnx/`, `reports/`, `sample_images/`).
2. Commit & push lên GitHub:
   ```bash
   git add weights/onnx reports sample_images
   git commit -m "Add trained M0/M1/M2 ONNX weights and eval reports"
   git push
   ```
3. Truy cập [share.streamlit.io](https://share.streamlit.io) → **New app**:
   - Chọn GitHub repository & branch `main`.
   - **Main file path:** `streamlit_app.py` (hoặc `app/app.py`).
   - Bấm **Deploy!** — Web online sẽ chạy trong ~1–2 phút và dùng chưa tới 250 MB RAM nhờ **ONNX Runtime** (không cần PyTorch).

> **Lưu ý về file `.pt` trên GitHub:** Các file `.onnx` của `yolo11n`/`yolo11s` chỉ ~10–38 MB nên push trực tiếp lên GitHub rất gọn. File `m32_full_artifacts.zip` (gồm cả `.pt`) đã được lưu an toàn trên Google Drive để nộp bài.

---

## 4. Chạy thử Web Demo trên máy Local

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

---

## 5. Gắn bộ Annotation chính chủ của Nhóm 5 người (Phase 2)

Khi nhóm 5 người hoàn thành review/gán nhãn bổ sung trên **Roboflow** hoặc **CVAT** theo [docs/labeling_guideline.md](docs/labeling_guideline.md):
1. Export dataset theo định dạng **YOLOv8 / YOLO11 TXT** và tải lên Google Drive (VD: `/content/drive/MyDrive/M32-Team-Roboflow-Export`).
2. Trong Colab Notebook, chỉ cần đổi 2 biến:
   ```python
   DATA_MODE = "team_yolo"
   TEAM_DATASET_DIR = "/content/drive/MyDrive/M32-Team-Roboflow-Export"
   ```
3. Bấm **Run all** — toàn bộ Data Audit, Training 3 mốc, Eval Report và Web Demo sẽ tự động cập nhật mà **không cần sửa bất kỳ dòng code nào**.

---

## 6. Cấu trúc thư mục

```text
├── app/app.py                        # Ứng dụng Streamlit Web Demo (3 tab)
├── streamlit_app.py                  # Entrypoint gốc cho Streamlit Community Cloud
├── configs/
│   ├── classes.yaml                  # 9 class BDD100K, alias & mapping COCO -> BDD100K
│   └── train_config.yaml             # Cấu hình subset & siêu tham số 3 mốc M0/M1/M2
├── docs/
│   ├── demo_guide.md                 # Kịch bản & hướng dẫn Demo chi tiết (kèm ảnh Hero & Q&A)
│   ├── labeling_guideline.md         # Quy chuẩn gán nhãn & QA cho nhóm 5 người
│   └── team_plan.md                  # Bảng phân công 5 thành viên (MVP -> Final)
├── notebooks/
│   └── M32_BDD100K_YOLO_Colab.ipynb  # Colab Notebook chạy trọn gói trên GPU T4
├── src/
│   ├── data/                         # Download shard HF, chuẩn hóa, làm sạch & QA audit
│   ├── train/                        # Orchestrator train & export .pt + .onnx
│   ├── eval/                         # Metrics engine COCO-style & sinh báo cáo tự động
│   └── inference/                    # Detector ONNX Runtime thuần (không cần PyTorch)
├── tests/test_pipeline.py            # Kiểm thử tự động end-to-end
├── weights/                          # Lưu .pt và .onnx của 3 mốc
├── reports/                          # Báo cáo Markdown, JSON metrics & biểu đồ PNG
└── sample_images/                    # Ảnh mẫu BDD100K ngày/đêm cho Web Demo
```
