"""Publication-ready chart & Markdown Train/Eval Report generator for M32."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _setup_dark_axes(ax: Any) -> None:
    ax.set_facecolor("#1E293B")
    ax.tick_params(colors="#E2E8F0", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#94A3B8")


def plot_milestone_comparison(summary: Dict[str, Any], out_path: Path) -> None:
    """Grouped bar chart comparing M0, M1, M2 across mAP50-95, mAP50, Precision, Recall."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    milestones = summary["milestones"]
    m_keys = [k for k in ("m0_zeroshot", "m1_baseline_ft", "m2_pilot_ft") if k in milestones]
    if not m_keys:
        return

    metrics = [("mAP50_95", "mAP@50-95"), ("mAP50", "mAP@50"), ("precision", "Precision"), ("recall", "Recall")]
    x = np.arange(len(metrics))
    width = 0.25 if len(m_keys) == 3 else 0.35
    colors = {"m0_zeroshot": "#64748B", "m1_baseline_ft": "#3B82F6", "m2_pilot_ft": "#10B981"}

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#0F172A")
    _setup_dark_axes(ax)

    for idx, mk in enumerate(m_keys):
        ov = milestones[mk]["overall"]
        vals = [ov[m[0]] for m in metrics]
        offset = (idx - (len(m_keys) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=milestones[mk]["short_name"], color=colors.get(mk, "#F59E0B"))
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.015,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                color="#F8FAFC",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=10, color="#F8FAFC")
    ax.set_ylim(0.0, min(1.08, max(0.35, max(milestones[k]["overall"]["mAP50"] for k in m_keys) + 0.18)))
    ax.set_ylabel("Score (0.0 – 1.0)", color="#CBD5E1", fontsize=10)
    ax.set_title("M32 Benchmark Progression: Baseline → Pilot (All 9 BDD100K Classes)", color="#F8FAFC", fontsize=12, pad=12)
    ax.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC", frameon=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_per_class_ap(summary: Dict[str, Any], out_path: Path) -> None:
    """Grouped bar chart of per-class AP@50-95 across milestones."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    milestones = summary["milestones"]
    m_keys = [k for k in ("m0_zeroshot", "m1_baseline_ft", "m2_pilot_ft") if k in milestones]
    if not m_keys:
        return

    class_names = summary["class_names"]
    y = np.arange(len(class_names))
    height = 0.25 if len(m_keys) == 3 else 0.35
    colors = {"m0_zeroshot": "#64748B", "m1_baseline_ft": "#3B82F6", "m2_pilot_ft": "#10B981"}

    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=160)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#1E293B")
    ax.tick_params(colors="#E2E8F0", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="x", linestyle="--", alpha=0.25, color="#94A3B8")

    for idx, mk in enumerate(m_keys):
        vals = [milestones[mk]["per_class"][c]["ap50_95"] for c in class_names]
        offset = (idx - (len(m_keys) - 1) / 2.0) * height
        ax.barh(y + offset, vals, height, label=milestones[mk]["short_name"], color=colors.get(mk, "#F59E0B"))

    ax.set_yticks(y)
    ax.set_yticklabels(class_names, color="#F8FAFC", fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("AP@50-95", color="#CBD5E1", fontsize=10)
    ax.set_title("Per-Class AP@50-95 Comparison (Zero-shot → Baseline FT → Pilot FT)", color="#F8FAFC", fontsize=12, pad=12)
    ax.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC", loc="lower right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_timeofday_breakdown(summary: Dict[str, Any], out_path: Path) -> None:
    """Compare Daytime vs Nighttime mAP@50-95 across milestones if metadata slices exist."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    milestones = summary["milestones"]
    m_keys = [k for k in ("m0_zeroshot", "m1_baseline_ft", "m2_pilot_ft") if k in milestones]
    if not m_keys:
        return

    slices = sorted({s for mk in m_keys for s in milestones[mk].get("timeofday_slices", {}).keys()})
    if not slices:
        return

    x = np.arange(len(slices))
    width = 0.25 if len(m_keys) == 3 else 0.35
    colors = {"m0_zeroshot": "#64748B", "m1_baseline_ft": "#3B82F6", "m2_pilot_ft": "#10B981"}

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#0F172A")
    _setup_dark_axes(ax)

    for idx, mk in enumerate(m_keys):
        tod_map = milestones[mk].get("timeofday_slices", {})
        vals = [tod_map.get(s, {}).get("mAP50_95", 0.0) for s in slices]
        offset = (idx - (len(m_keys) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=milestones[mk]["short_name"], color=colors.get(mk, "#F59E0B"))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.3f}", ha="center", color="#F8FAFC", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels([s.title() for s in slices], color="#F8FAFC", fontsize=10)
    ax.set_ylabel("mAP@50-95", color="#CBD5E1")
    ax.set_title("Domain Robustness: mAP@50-95 by Lighting / Time of Day", color="#F8FAFC", fontsize=12, pad=12)
    ax.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_confusion_matrix(cm_list: List[List[int]], labels: List[str], title: str, out_path: Path) -> None:
    """Plot column-normalized Confusion Matrix heatmap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm_list, dtype=np.float64)
    col_sums = cm.sum(axis=0, keepdims=True)
    norm_cm = np.divide(cm, np.maximum(col_sums, 1.0))

    fig, ax = plt.subplots(figsize=(9.0, 7.6), dpi=150)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    im = ax.imshow(norm_cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#E2E8F0")

    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=40, ha="right", color="#F8FAFC", fontsize=8.5)
    ax.set_yticklabels(labels, color="#F8FAFC", fontsize=8.5)
    ax.set_xlabel("Ground Truth Class", color="#CBD5E1", fontsize=10)
    ax.set_ylabel("Predicted Class", color="#CBD5E1", fontsize=10)
    ax.set_title(title, color="#F8FAFC", fontsize=11.5, pad=12)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = norm_cm[i, j]
            if val >= 0.01:
                txt_color = "#0F172A" if val < 0.55 else "#FFFFFF"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=7.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_markdown_report(summary: Dict[str, Any], out_path: Path) -> None:
    """Compile a comprehensive Vietnamese Train/Eval Report in Markdown."""
    milestones = summary["milestones"]
    m_keys = [k for k in ("m0_zeroshot", "m1_baseline_ft", "m2_pilot_ft") if k in milestones]
    class_names = summary["class_names"]

    lines: List[str] = [
        "# Báo cáo Huấn luyện & Đánh giá — M32: Fine-tune YOLO Detection (BDD100K Subset)",
        "",
        f"- **Ngày sinh báo cáo:** `{summary['generated_at']}`",
        f"- **Tập Test khóa cố định:** `{summary['test_num_images']}` ảnh · `{summary['test_num_boxes']:,}` ground-truth bounding boxes",
        f"- **Ngưỡng đánh giá operating point:** `conf >= {summary['eval_config']['op_conf_threshold']}`, `NMS IoU = {summary['eval_config']['nms_iou_threshold']}`, `Match IoU = {summary['eval_config']['match_iou_threshold']}`",
        "",
        "---",
        "",
        "## 1. Bảng tổng hợp kết quả Baseline → Pilot (Toàn bộ 9 class BDD100K)",
        "",
        "| Mốc đánh giá | Model | Input | mAP@50-95 | mAP@50 | Precision | Recall | F1 | Latency (ms/ảnh) |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for mk in m_keys:
        m = milestones[mk]
        ov = m["overall"]
        lines.append(
            f"| **{m['short_name']}** | `{m['onnx_filename']}` | `{m['imgsz']}px` | "
            f"**{ov['mAP50_95']:.4f}** | {ov['mAP50']:.4f} | {ov['precision']:.4f} | "
            f"{ov['recall']:.4f} | {ov['f1']:.4f} | {m['avg_latency_ms']:.1f} |"
        )

    # Delta summary if M2 and M0/M1 exist
    if "m2_pilot_ft" in milestones:
        m2 = milestones["m2_pilot_ft"]["overall"]
        lines.append("")
        lines.append("### Mức cải thiện định lượng (Delta)")
        lines.append("")
        if "m0_zeroshot" in milestones:
            m0 = milestones["m0_zeroshot"]["overall"]
            lines.append(
                f"- **M2 Pilot vs M0 Zero-shot:** "
                f"`mAP50-95`: **{m2['mAP50_95'] - m0['mAP50_95']:+.4f}** | "
                f"`mAP50`: **{m2['mAP50'] - m0['mAP50']:+.4f}** | "
                f"`Precision`: **{m2['precision'] - m0['precision']:+.4f}** | "
                f"`Recall`: **{m2['recall'] - m0['recall']:+.4f}**"
            )
        if "m1_baseline_ft" in milestones:
            m1 = milestones["m1_baseline_ft"]["overall"]
            lines.append(
                f"- **M2 Pilot vs M1 Baseline FT:** "
                f"`mAP50-95`: **{m2['mAP50_95'] - m1['mAP50_95']:+.4f}** | "
                f"`mAP50`: **{m2['mAP50'] - m1['mAP50']:+.4f}** | "
                f"`Precision`: **{m2['precision'] - m1['precision']:+.4f}** | "
                f"`Recall`: **{m2['recall'] - m1['recall']:+.4f}**"
            )

    # Fair 7-class COCO-shared comparison
    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. So sánh công bằng trên 7 class giao nhau với COCO",
            "",
            "> Vì Pretrained COCO không có class `rider` và chỉ có `stop sign` (không có đủ các biển báo giao thông `traffic sign`), bảng dưới đây đo riêng trên **7 class trùng khớp hoàn toàn** (`person`, `car`, `truck`, `bus`, `motor`, `bike`, `traffic light`) để chứng minh hiệu quả thu hẹp **domain gap** (góc quay camera hành trình, ban đêm, vật thể nhỏ).",
            "",
            "| Mốc đánh giá | mAP@50-95 (7 class) | mAP@50 (7 class) | Precision | Recall |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for mk in m_keys:
        m = milestones[mk]
        sh = m.get("coco_shared_7_classes", {})
        lines.append(
            f"| **{m['short_name']}** | **{sh.get('mAP50_95', 0.0):.4f}** | "
            f"{sh.get('mAP50', 0.0):.4f} | {sh.get('precision', 0.0):.4f} | {sh.get('recall', 0.0):.4f} |"
        )

    # Per-class AP50-95 & Recall breakdown
    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Phân tích chi tiết theo từng Class (Per-Class AP@50-95 & Recall)",
            "",
        ]
    )
    header = "| Class | GT Boxes | " + " | ".join(f"{milestones[k]['short_name']} AP50-95" for k in m_keys)
    if "m2_pilot_ft" in milestones:
        header += " | Pilot Prec | Pilot Rec |"
    else:
        header += " |"
    sep = "| :--- | ---: | " + " | ".join("---:" for _ in m_keys) + (" | ---: | ---: |" if "m2_pilot_ft" in milestones else " |")
    lines.extend([header, sep])

    ref_key = m_keys[-1]
    for cname in class_names:
        gt_cnt = milestones[ref_key]["per_class"][cname]["gt_count"]
        vals = " | ".join(f"{milestones[k]['per_class'][cname]['ap50_95']:.4f}" for k in m_keys)
        if "m2_pilot_ft" in milestones:
            pc2 = milestones["m2_pilot_ft"]["per_class"][cname]
            lines.append(f"| `{cname}` | {gt_cnt:,} | {vals} | {pc2['precision']:.4f} | {pc2['recall']:.4f} |")
        else:
            lines.append(f"| `{cname}` | {gt_cnt:,} | {vals} |")

    # Time-of-Day breakdown
    tod_keys = sorted({s for mk in m_keys for s in milestones[mk].get("timeofday_slices", {}).keys()})
    if tod_keys:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 4. Đánh giá độ bền vững theo điều kiện ánh sáng (Daytime vs Night)",
                "",
                "| Điều kiện ánh sáng | Số ảnh Test | " + " | ".join(f"{milestones[k]['short_name']} mAP50-95" for k in m_keys) + " |",
                "| :--- | ---: | " + " | ".join("---:" for _ in m_keys) + " |",
            ]
        )
        for tod in tod_keys:
            n_img = milestones[ref_key].get("timeofday_slices", {}).get(tod, {}).get("num_images", 0)
            vals = " | ".join(
                f"{milestones[k].get('timeofday_slices', {}).get(tod, {}).get('mAP50_95', 0.0):.4f}"
                for k in m_keys
            )
            lines.append(f"| `{tod}` | {n_img} | {vals} |")

    # Error analysis & recommendations
    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Phân tích lỗi (Error Analysis) & Hướng cải thiện tiếp theo",
            "",
        ]
    )
    if "m2_pilot_ft" in milestones:
        pc_items = [
            (c, milestones["m2_pilot_ft"]["per_class"][c])
            for c in class_names
            if milestones["m2_pilot_ft"]["per_class"][c]["gt_count"] > 0
        ]
        pc_items.sort(key=lambda x: x[1]["ap50_95"])
        weakest = pc_items[:3]
        strongest = pc_items[-3:][::-1]
        lines.append(
            "- **Các class mạnh nhất ở Pilot:** "
            + ", ".join(f"`{c}` (AP50-95={d['ap50_95']:.3f})" for c, d in strongest)
            + "."
        )
        lines.append(
            "- **Các class còn yếu / cần bổ sung dữ liệu label của team:** "
            + ", ".join(f"`{c}` (AP50-95={d['ap50_95']:.3f}, GT={d['gt_count']})" for c, d in weakest)
            + "."
        )
    lines.extend(
        [
            "- **Nguyên nhân lỗi điển hình trên BDD100K:** (1) Vật thể rất nhỏ ở khoảng cách xa (`traffic light`, `traffic sign` `< 20px`); (2) Chói đèn pha/thiếu sáng vào ban đêm làm giảm Recall của `person`, `rider`, `bike`; (3) Nhầm lẫn giữa `rider` + `bike`/`motor` với `person`.",
            "- **Hành động tiếp theo (Phase 2 — Team 5 người):** Tập trung review/bổ sung nhãn cho nhóm ảnh ban đêm và các class thiểu số (`rider`, `motor`, `bike`, `bus`) trên Roboflow theo `docs/labeling_guideline.md`, sau đó chạy lại notebook để nâng tiếp mAP.",
            "",
            "---",
            "",
            "## 6. Biểu đồ trực quan đi kèm",
            "",
            "- `reports/figures/dataset_distribution.png` — Phân bố class, kích thước box và thời gian trong ngày.",
            "- `reports/figures/milestone_comparison.png` — So sánh tổng thể M0 → M1 → M2.",
            "- `reports/figures/per_class_ap50_95.png` — So sánh chi tiết AP50-95 theo từng class.",
            "- `reports/figures/timeofday_comparison.png` — Độ bền vững Ngày vs Đêm.",
            "- `reports/figures/confusion_matrix_m2_pilot_ft.png` — Ma trận nhầm lẫn của bản Pilot.",
            "- `reports/figures/qualitative/` — Ảnh so sánh trực quan side-by-side trên tập test.",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_all_reports(summary: Dict[str, Any], reports_dir: Path | str) -> None:
    """Generate all PNG charts and the complete Markdown report."""
    rep = Path(reports_dir)
    fig_dir = rep / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_milestone_comparison(summary, fig_dir / "milestone_comparison.png")
    plot_per_class_ap(summary, fig_dir / "per_class_ap50_95.png")
    plot_timeofday_breakdown(summary, fig_dir / "timeofday_comparison.png")

    for mk in ("m1_baseline_ft", "m2_pilot_ft"):
        if mk in summary["milestones"]:
            m = summary["milestones"][mk]
            plot_confusion_matrix(
                cm_list=m["confusion_matrix"],
                labels=m["confusion_labels"],
                title=f"Normalized Confusion Matrix — {m['name']}",
                out_path=fig_dir / f"confusion_matrix_{mk}.png",
            )

    generate_markdown_report(summary, rep / "train_eval_report.md")
    print(f"[Report] Generated charts and report at {rep.resolve()}")
