"""M32 — BDD100K YOLO Detection Web Demo & Eval Dashboard (Streamlit + ONNX Runtime).

Lightweight deployment entrypoint (~150-200 MB RAM, zero PyTorch dependency)
optimized for Streamlit Community Cloud free tier.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# Ensure repo root is on sys.path whether invoked via `app/app.py` or `streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.onnx_detector import ONNXDetector, annotate_video, draw_detections
from src.inference.registry import MilestoneModelInfo, discover_milestone_models
from src.utils.config_loader import load_classes_config, load_train_config

WEIGHTS_DIR = PROJECT_ROOT / "weights"
REPORTS_DIR = PROJECT_ROOT / "reports"
SAMPLES_DIR = PROJECT_ROOT / "sample_images"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@st.cache_resource(show_spinner="Đang tải model ONNX vào bộ nhớ...")
def load_cached_detector(onnx_path_str: str, is_coco_model: bool, default_imgsz: int) -> ONNXDetector:
    classes_cfg = load_classes_config()
    return ONNXDetector(
        onnx_path=onnx_path_str,
        classes_cfg=classes_cfg,
        is_coco_model=is_coco_model,
        default_imgsz=default_imgsz,
        providers=["CPUExecutionProvider"],
    )


def list_sample_images() -> List[Dict[str, Any]]:
    """Return curated BDD100K sample images from sample_images/."""
    if not SAMPLES_DIR.exists():
        return []
    manifest_path = SAMPLES_DIR / "manifest.json"
    manifest_map: Dict[str, Dict[str, Any]] = {}
    if manifest_path.exists():
        try:
            for item in json.loads(manifest_path.read_text(encoding="utf-8")):
                manifest_map[item["file"]] = item
        except Exception:
            pass

    samples: List[Dict[str, Any]] = []
    for p in sorted(SAMPLES_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            info = manifest_map.get(p.name, {})
            tod = info.get("timeofday", "sample")
            samples.append(
                {
                    "path": p,
                    "label": f"{p.name} [{tod}]",
                    "meta": info,
                }
            )
    return samples


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def image_to_png_bytes(img_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return buf.getvalue()


def render_onboarding_notice(models: List[MilestoneModelInfo]) -> None:
    """Display friendly guidance when ONNX weights have not yet been copied from Colab."""
    st.warning(
        "**Chưa tìm thấy file weights ONNX trong `weights/onnx/`!** "
        "Ứng dụng đã sẵn sàng 100%, bạn chỉ cần chạy Notebook Colab để huấn luyện và export 3 mốc model."
    )
    with st.expander("Hướng dẫn 3 bước để kích hoạt đầy đủ model thật", expanded=True):
        st.markdown(
            """
1. Mở **`notebooks/M32_BDD100K_YOLO_Colab.ipynb`** trên **Google Colab** (chọn Runtime -> **T4 GPU**).
2. Chạy toàn bộ notebook (~35–45 phút) để tự động tải BDD100K subset, audit dữ liệu, train & đánh giá đủ 3 mốc (**M0 Zero-shot → M1 Baseline FT → M2 Pilot FT**) và export file `.pt` + `.onnx` + `reports/`.
3. Giải nén gói `m32_artifacts.zip` từ Colab vào thư mục gốc dự án (ghi đè `weights/`, `reports/`, `sample_images/`), rồi đẩy lên GitHub để Streamlit Cloud tự cập nhật!
            """
        )
        status_rows = [
            {
                "Mốc": m.name,
                "File ONNX kỳ vọng": f"weights/onnx/{m.onnx_path.name}",
                "Trạng thái ONNX": "✅ Sẵn sàng" if m.onnx_exists else "⏳ Chưa có",
                "File PyTorch (.pt)": "✅ Sẵn sàng" if m.pt_exists else "⏳ Chưa có",
            }
            for m in models
        ]
        st.dataframe(pd.DataFrame(status_rows), width="stretch", hide_index=True)


def pick_input_image(key_prefix: str, samples: List[Dict[str, Any]]) -> Optional[tuple[np.ndarray, str]]:
    """Shared widget to pick a curated BDD100K sample or upload an image."""
    source_options = ["Ảnh mẫu BDD100K", "Upload ảnh từ máy"] if samples else ["Upload ảnh từ máy"]
    src = st.radio("Nguồn ảnh đầu vào", source_options, horizontal=True, key=f"{key_prefix}_src")

    if src == "Ảnh mẫu BDD100K" and samples:
        labels = [s["label"] for s in samples]
        chosen_lbl = st.selectbox("Chọn ảnh mẫu (ngày / đêm)", labels, key=f"{key_prefix}_sample")
        chosen = next(s for s in samples if s["label"] == chosen_lbl)
        img = Image.open(chosen["path"]).convert("RGB")
        return np.array(img), chosen["path"].name

    uploaded = st.file_uploader(
        "Tải lên ảnh giao thông (.jpg, .png, .webp)",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"{key_prefix}_upload",
    )
    if uploaded is not None:
        img = Image.open(uploaded).convert("RGB")
        return np.array(img), uploaded.name

    return None


def render_tab_live_inference(
    available_models: List[MilestoneModelInfo],
    samples: List[Dict[str, Any]],
    classes_cfg: Dict[str, Any],
    conf_thres: float,
    iou_thres: float,
    selected_classes: List[str],
    show_conf: bool,
) -> None:
    st.subheader("Live Inference — Nhận diện đối tượng giao thông (ONNX Runtime CPU)")

    if not available_models:
        st.info("Cần ít nhất 1 file model `.onnx` trong `weights/onnx/` để chạy suy luận trực tiếp.")
        return

    # Default to Pilot FT (last available milestone)
    model_names = [m.name for m in available_models]
    chosen_name = st.selectbox(
        "Chọn mô hình suy luận",
        model_names,
        index=len(model_names) - 1,
        key="live_model_select",
    )
    m_info = next(m for m in available_models if m.name == chosen_name)
    st.caption(f"ℹ️ {m_info.description} · Input `{m_info.imgsz}×{m_info.imgsz}` · Size `{m_info.onnx_size_mb:.2f} MB`")

    media_mode = st.radio("Chế độ đầu vào", ["Ảnh (Image)", "Video ngắn (.mp4)"], horizontal=True, key="media_mode")
    detector = load_cached_detector(str(m_info.onnx_path), m_info.is_coco_model, m_info.imgsz)

    if media_mode == "Ảnh (Image)":
        picked = pick_input_image("live_img", samples)
        if picked is None:
            st.info("Chọn một ảnh mẫu BDD100K hoặc upload ảnh để bắt đầu nhận diện.")
            return

        img_rgb, img_name = picked
        dets, lat_ms = detector.predict(
            image_rgb=img_rgb,
            conf_threshold=conf_thres,
            iou_threshold=iou_thres,
            allowed_classes=selected_classes,
        )
        annotated = draw_detections(img_rgb, dets, classes_cfg=classes_cfg, show_conf=show_conf)

        # KPI Strip
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Tổng đối tượng", f"{len(dets)}")
        k2.metric("Số class phát hiện", f"{len({d.class_name for d in dets})}")
        k3.metric("Thời gian xử lý", f"{lat_ms:.1f} ms")
        k4.metric("Tốc độ ước tính", f"{(1000.0 / lat_ms):.1f} FPS" if lat_ms > 0 else "N/A")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Ảnh gốc**")
            st.image(img_rgb, width="stretch")
        with c_right:
            st.markdown(f"**Kết quả — {m_info.short_name}**")
            st.image(annotated, width="stretch")

        st.download_button(
            label="⬇️ Tải ảnh kết quả (.png)",
            data=image_to_png_bytes(annotated),
            file_name=f"pred_{m_info.milestone_id}_{Path(img_name).stem}.png",
            mime="image/png",
        )

        # Detection breakdown
        if dets:
            col_a, col_b = st.columns([1, 2])
            counts = Counter(d.class_name for d in dets)
            df_counts = pd.DataFrame(
                [{"Class": k, "Số lượng": v} for k, v in counts.most_common()]
            )
            with col_a:
                st.markdown("**Thống kê theo Class**")
                st.dataframe(df_counts, width="stretch", hide_index=True)
            with col_b:
                st.markdown("**Chi tiết Bounding Boxes**")
                df_dets = pd.DataFrame(
                    [
                        {
                            "Class": d.class_name,
                            "Confidence": round(d.score, 3),
                            "x1": int(round(d.box_xyxy[0])),
                            "y1": int(round(d.box_xyxy[1])),
                            "x2": int(round(d.box_xyxy[2])),
                            "y2": int(round(d.box_xyxy[3])),
                        }
                        for d in dets
                    ]
                )
                st.dataframe(df_dets, width="stretch", hide_index=True, height=240)
        else:
            st.info("Không phát hiện đối tượng nào ở ngưỡng Confidence hiện tại. Hãy thử giảm thanh trượt Confidence.")
    else:
        uploaded_vid = st.file_uploader("Upload video dashcam ngắn (.mp4, tối đa ~15 giây để chạy nhanh trên CPU)", type=["mp4", "mov", "avi"])
        c1, c2 = st.columns(2)
        frame_stride = c1.slider("Lấy mẫu mỗi N frame (tăng để chạy nhanh hơn)", 1, 6, 3)
        max_frames = c2.slider("Số frame tối đa xử lý", 30, 240, 90, step=15)

        if uploaded_vid is not None and st.button("🚀 Chạy nhận diện trên Video", type="primary"):
            with st.spinner("Đang suy luận từng frame bằng ONNX Runtime..."):
                with tempfile.TemporaryDirectory() as tmpdir:
                    in_path = Path(tmpdir) / uploaded_vid.name
                    out_path = Path(tmpdir) / "annotated_output.mp4"
                    in_path.write_bytes(uploaded_vid.read())
                    stats = annotate_video(
                        detector=detector,
                        input_video_path=in_path,
                        output_video_path=out_path,
                        conf_threshold=conf_thres,
                        iou_threshold=iou_thres,
                        frame_stride=frame_stride,
                        max_frames=max_frames,
                        allowed_classes=selected_classes,
                    )
                    video_bytes = out_path.read_bytes()

            m1, m2, m3 = st.columns(3)
            m1.metric("Frames đã xử lý", stats["frames_processed"])
            m2.metric("Tổng đối tượng phát hiện", stats["total_detections"])
            m3.metric("Latency TB / frame", f"{stats['avg_latency_ms']:.1f} ms")
            st.video(video_bytes)
            st.download_button(
                "⬇️ Tải Video kết quả (.mp4)",
                data=video_bytes,
                file_name=f"pred_{m_info.milestone_id}_{Path(uploaded_vid.name).stem}.mp4",
                mime="video/mp4",
            )


def render_tab_compare_milestones(
    available_models: List[MilestoneModelInfo],
    samples: List[Dict[str, Any]],
    classes_cfg: Dict[str, Any],
    conf_thres: float,
    iou_thres: float,
    selected_classes: List[str],
    show_conf: bool,
) -> None:
    st.subheader("So sánh trực quan 3 Mốc: Zero-shot COCO vs Baseline FT vs Pilot FT")
    st.caption("Chạy đồng thời tất cả các mốc trên cùng 1 khung hình với cùng ngưỡng Confidence & IoU để quan sát rõ sự khác biệt.")

    if not available_models:
        st.info("Chưa có file `.onnx` trong `weights/onnx/` để chạy so sánh.")
        return

    picked = pick_input_image("cmp_img", samples)
    if picked is None:
        st.info("Chọn ảnh mẫu hoặc upload ảnh để so sánh các mốc.")
        return

    img_rgb, _ = picked
    cols = st.columns(len(available_models))
    counts_by_model: Dict[str, Counter] = {}
    summary_rows: List[Dict[str, Any]] = []

    for col, m_info in zip(cols, available_models):
        detector = load_cached_detector(str(m_info.onnx_path), m_info.is_coco_model, m_info.imgsz)
        dets, lat_ms = detector.predict(
            image_rgb=img_rgb,
            conf_threshold=conf_thres,
            iou_threshold=iou_thres,
            allowed_classes=selected_classes,
        )
        vis = draw_detections(img_rgb, dets, classes_cfg=classes_cfg, show_conf=show_conf)
        counts = Counter(d.class_name for d in dets)
        counts_by_model[m_info.short_name] = counts

        with col:
            st.markdown(f"#### {m_info.short_name}")
            st.caption(f"`{m_info.imgsz}px` · **{len(dets)}** đối tượng · `{lat_ms:.1f} ms`")
            st.image(vis, width="stretch")

        summary_rows.append(
            {
                "Mốc": m_info.short_name,
                "Tổng đối tượng": len(dets),
                "Số class": len(counts),
                "Latency (ms)": round(lat_ms, 1),
                "Traffic Sign": counts.get("traffic sign", 0),
                "Traffic Light": counts.get("traffic light", 0),
                "Person + Rider": counts.get("person", 0) + counts.get("rider", 0),
            }
        )

    st.markdown("---")
    st.markdown("**So sánh nhanh số đối tượng phát hiện được trên khung hình này**")
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    # Full per-class breakdown matrix
    all_present = sorted({c for cnt in counts_by_model.values() for c in cnt.keys()})
    if all_present:
        matrix_rows = []
        for cls_name in all_present:
            row: Dict[str, Any] = {"Class": cls_name}
            for m_name, cnt in counts_by_model.items():
                row[m_name] = cnt.get(cls_name, 0)
            matrix_rows.append(row)
        st.markdown("**Chi tiết số đối tượng theo từng Class**")
        st.dataframe(pd.DataFrame(matrix_rows), width="stretch", hide_index=True)


def render_tab_eval_report() -> None:
    st.subheader("Train & Eval Report Dashboard (Baseline → Pilot)")

    metrics_path = REPORTS_DIR / "metrics_summary.json"
    audit_path = REPORTS_DIR / "data_audit.json"
    report_md_path = REPORTS_DIR / "train_eval_report.md"
    fig_dir = REPORTS_DIR / "figures"

    summary = load_json_if_exists(metrics_path)
    audit = load_json_if_exists(audit_path)

    if summary is None:
        st.info(
            "Chưa tìm thấy `reports/metrics_summary.json`. Sau khi chạy xong Google Colab Notebook "
            "(`notebooks/M32_BDD100K_YOLO_Colab.ipynb`), copy thư mục `reports/` vào repo để hiển thị đầy đủ dashboard báo cáo."
        )
        return

    milestones: Dict[str, Any] = summary.get("milestones", {})
    m_keys = [k for k in ("m0_zeroshot", "m1_baseline_ft", "m2_pilot_ft") if k in milestones]

    st.caption(
        f"Tập Test khóa cố định: **{summary.get('test_num_images', 0)} ảnh** · "
        f"**{summary.get('test_num_boxes', 0):,} boxes** · Cập nhật: `{summary.get('generated_at', '')}`"
    )

    # Top KPI Delta Cards (Pilot vs Baseline FT, or latest vs first)
    if len(m_keys) >= 2:
        ref_key = "m1_baseline_ft" if ("m1_baseline_ft" in milestones and "m2_pilot_ft" in milestones) else m_keys[0]
        top_key = m_keys[-1]
        ref_ov = milestones[ref_key]["overall"]
        top_ov = milestones[top_key]["overall"]
        ref_label = milestones[ref_key]["short_name"]

        st.markdown(f"#### Kết quả nổi bật: **{milestones[top_key]['name']}** *(so với {ref_label})*")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("mAP@50-95", f"{top_ov['mAP50_95']:.4f}", f"{top_ov['mAP50_95'] - ref_ov['mAP50_95']:+.4f}")
        c2.metric("mAP@50", f"{top_ov['mAP50']:.4f}", f"{top_ov['mAP50'] - ref_ov['mAP50']:+.4f}")
        c3.metric("Precision", f"{top_ov['precision']:.4f}", f"{top_ov['precision'] - ref_ov['precision']:+.4f}")
        c4.metric("Recall", f"{top_ov['recall']:.4f}", f"{top_ov['recall'] - ref_ov['recall']:+.4f}")

    # Benchmark Table (All 9 Classes)
    st.markdown("#### 1. Bảng đối chiếu 3 mốc (Toàn bộ 9 class BDD100K)")
    rows_all = []
    for mk in m_keys:
        m = milestones[mk]
        ov = m["overall"]
        rows_all.append(
            {
                "Mốc": m["short_name"],
                "Model ONNX": m["onnx_filename"],
                "Input": f"{m['imgsz']}px",
                "Size (MB)": m.get("onnx_size_mb", 0),
                "mAP@50-95": ov["mAP50_95"],
                "mAP@50": ov["mAP50"],
                "Precision": ov["precision"],
                "Recall": ov["recall"],
                "F1": ov["f1"],
                "Latency (ms)": m["avg_latency_ms"],
            }
        )
    st.dataframe(pd.DataFrame(rows_all), width="stretch", hide_index=True)

    # Fair 7-class COCO-shared comparison
    st.markdown("#### 2. So sánh công bằng trên 7 class giao nhau với COCO (Domain-Gap Proof)")
    rows_shared = []
    for mk in m_keys:
        m = milestones[mk]
        sh = m.get("coco_shared_7_classes", {})
        if sh:
            rows_shared.append(
                {
                    "Mốc": m["short_name"],
                    "mAP@50-95 (7 class)": sh["mAP50_95"],
                    "mAP@50 (7 class)": sh["mAP50"],
                    "Precision (7 class)": sh["precision"],
                    "Recall (7 class)": sh["recall"],
                }
            )
    if rows_shared:
        st.dataframe(pd.DataFrame(rows_shared), width="stretch", hide_index=True)

    # Charts Section
    st.markdown("#### 3. Biểu đồ đánh giá & Phân tích lỗi")
    chart_specs = [
        ("milestone_comparison.png", "Tiến trình cải thiện M0 → M1 → M2"),
        ("per_class_ap50_95.png", "AP@50-95 chi tiết theo từng Class"),
        ("timeofday_comparison.png", "Độ bền vững Ngày vs Đêm (Lighting Robustness)"),
        ("confusion_matrix_m2_pilot_ft.png", "Confusion Matrix — Pilot FT (M2)"),
        ("dataset_distribution.png", "Phân bố dữ liệu sau Data Audit"),
    ]
    existing_charts = [(fig_dir / fn, cap) for fn, cap in chart_specs if (fig_dir / fn).exists()]
    for idx in range(0, len(existing_charts), 2):
        row_cols = st.columns(2)
        for col, (c_path, cap) in zip(row_cols, existing_charts[idx : idx + 2]):
            with col:
                st.image(str(c_path), caption=cap, width="stretch")

    # Training curves if copied from Ultralytics runs
    curve_paths = [
        (fig_dir / "training_curves_m1_baseline_ft.png", "Learning Curves — M1 Baseline FT"),
        (fig_dir / "training_curves_m2_pilot_ft.png", "Learning Curves — M2 Pilot FT"),
    ]
    existing_curves = [(p, cap) for p, cap in curve_paths if p.exists()]
    if existing_curves:
        st.markdown("#### 4. Learning Curves trong quá trình huấn luyện")
        c_cols = st.columns(len(existing_curves))
        for col, (p, cap) in zip(c_cols, existing_curves):
            with col:
                st.image(str(p), caption=cap, width="stretch")

    # Qualitative 2x2 Comparison Gallery
    qual_dir = fig_dir / "qualitative"
    if qual_dir.exists():
        panels = sorted(p for p in qual_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if panels:
            st.markdown("#### 5. Thư viện so sánh định tính (Ground Truth vs M0 vs M1 vs M2)")
            sel_panel = st.selectbox("Chọn ảnh phân tích lỗi trên tập Test", [p.name for p in panels])
            st.image(str(qual_dir / sel_panel), width="stretch")

    # Data Audit Summary
    if audit is not None:
        with st.expander("Xem chi tiết Data Audit & Cleaning Stats"):
            st.json(audit)

    # Full Markdown Report Viewer & Downloads
    if report_md_path.exists():
        report_text = report_md_path.read_text(encoding="utf-8")
        with st.expander("Đọc toàn văn Báo cáo Markdown (`reports/train_eval_report.md`)"):
            st.markdown(report_text)
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "⬇️ Tải Train/Eval Report (.md)",
            data=report_text.encode("utf-8"),
            file_name="M32_train_eval_report.md",
            mime="text/markdown",
        )
        dl2.download_button(
            "⬇️ Tải Metrics Summary (.json)",
            data=metrics_path.read_bytes(),
            file_name="M32_metrics_summary.json",
            mime="application/json",
        )


def main() -> None:
    st.set_page_config(
        page_title="M32 · BDD100K YOLO Detection Demo",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    classes_cfg = load_classes_config()
    train_cfg = load_train_config()
    models = discover_milestone_models(WEIGHTS_DIR)
    available_models = [m for m in models if m.onnx_exists]
    samples = list_sample_images()

    # Header
    st.title("🚗 M32 — Fine-tune YOLO Detection trên BDD100K Subset")
    st.caption(
        f"Benchmark 3 mốc (Zero-shot COCO → Baseline FT → Pilot FT) · "
        f"{len(classes_cfg['class_list'])} class giao thông · ONNX Runtime Lightweight Deployment"
    )

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Cấu hình suy luận")
        conf_thres = st.slider("Confidence Threshold", 0.05, 0.90, 0.25, 0.05)
        iou_thres = st.slider("NMS IoU Threshold", 0.10, 0.90, 0.50, 0.05)
        show_conf = st.checkbox("Hiển thị điểm Confidence", value=True)
        selected_classes = st.multiselect(
            "Lọc Class hiển thị",
            options=classes_cfg["class_list"],
            default=classes_cfg["class_list"],
        )

        st.markdown("---")
        st.subheader("📦 Trạng thái Model Weights")
        for m in models:
            badge = f"✅ `{m.onnx_size_mb:.1f} MB`" if m.onnx_exists else "⏳ Chưa có"
            st.markdown(f"- **{m.short_name}**: {badge}")

        st.markdown("---")
        st.caption(
            f"Project `{train_cfg['project']['code']}` · Seed `{train_cfg['project']['seed']}` · "
            "Chạy nhẹ bằng ONNX Runtime (không cần PyTorch)."
        )

    if not available_models:
        render_onboarding_notice(models)

    tab1, tab2, tab3 = st.tabs(
        [
            "🎯 Live Inference (Ảnh & Video)",
            "⚖️ So sánh 3 Mốc (Side-by-Side)",
            "📊 Train & Eval Report",
        ]
    )

    with tab1:
        render_tab_live_inference(
            available_models=available_models,
            samples=samples,
            classes_cfg=classes_cfg,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            selected_classes=selected_classes,
            show_conf=show_conf,
        )

    with tab2:
        render_tab_compare_milestones(
            available_models=available_models,
            samples=samples,
            classes_cfg=classes_cfg,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            selected_classes=selected_classes,
            show_conf=show_conf,
        )

    with tab3:
        render_tab_eval_report()


if __name__ == "__main__":
    main()
