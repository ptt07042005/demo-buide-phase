# Kế hoạch Phân công Nhóm 5 Thành viên — M32 (MVP → Final)

## Giai đoạn 1 — Bản MVP Demo Sớm (1 thành viên chính triển khai trước)
- Dựng xong toàn bộ codebase, Colab Notebook, chạy đủ 3 mốc (**M0 → M1 → M2**) trên BDD100K curated subset, sinh `reports/train_eval_report.md` và deploy link Web Online miễn phí trên **Streamlit Community Cloud**.
- Mục tiêu: Có ngay sản phẩm chạy thật để báo cáo tiến độ và làm khung plug-and-play cho cả nhóm.

---

## Giai đoạn 2 — Ghép Annotation chính chủ & Hoàn thiện Báo cáo (Nhóm 5 người)

| Thành viên | Vai trò | Nhiệm vụ cụ thể | Đầu ra bàn giao |
| :--- | :--- | :--- | :--- |
| **TV 1 (Lead / Dev)** | Pipeline & Deployment | Quản lý Git repo, chạy lại Colab Notebook khi nhóm hoàn tất data (`DATA_MODE="team_yolo"`), cập nhật weights ONNX & re-deploy Streamlit Cloud. | Link Web Demo chính thức + `weights/` (.pt & .onnx) |
| **TV 2 (Data Lead)** | Data Curation & QA | Tạo Roboflow Workspace, upload 400 ảnh BDD100K ưu tiên ảnh đêm/nhiều biển báo, review chéo QA 15%, chạy `audit_yolo.py`. | Export YOLO sạch (`qa_passed: true`) + log QA |
| **TV 3 (Annotator + EDA)** | Labeling & Data Audit | Gán nhãn/hiệu chỉnh 100 ảnh theo `labeling_guideline.md`; tổng hợp phân tích phân bố class, mất cân bằng dữ liệu & vật thể nhỏ từ `data_audit_report.md`. | 100 ảnh đã QA + phần Data Analysis trong báo cáo |
| **TV 4 (ML Eval)** | Experiment & Error Analysis | Phân tích bảng đối chiếu M0 → M1 → M2 (`mAP50-95`, `Precision`, `Recall`, 7 class giao COCO, Ngày vs Đêm), chọn các case FP/FN tiêu biểu từ `reports/figures/qualitative/`. | Phần Evaluation & Error Analysis + đề xuất cải tiến |
| **TV 5 (Product / Slide)** | Demo Script & Presentation | Kịch bản demo trực tiếp trên Web Online (chọn sẵn ảnh ngày/đêm ấn tượng nhất cho Tab Side-by-Side), thiết kế slide bảo vệ & chuẩn bị Q&A. | Slide thuyết trình + Video backup demo 2 phút |

---

## Checklist Trước Buổi Chấm / Bảo vệ
- [ ] Link Web Online Streamlit Cloud mở nhanh, chạy mượt cả 3 Tab (`Live Inference`, `Side-by-Side 3 Mốc`, `Train & Eval Report`).
- [ ] File `reports/train_eval_report.md` và biểu đồ PNG khớp 100% số liệu với bảng trên Slide.
- [ ] Có bằng chứng quy trình annotation/QA của nhóm (ảnh chụp Roboflow Workspace + `data_audit_report.md` + `qa_audit.json`).
- [ ] Lưu dự phòng 1 video quay màn hình Web Demo (~1–2 phút) phòng trường hợp mạng phòng thi yếu.
