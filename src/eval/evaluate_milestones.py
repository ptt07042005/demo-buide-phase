"""Unified 3-Milestone Evaluation Runner (M0 Zero-shot -> M1 Baseline FT -> M2 Pilot FT).

Runs every exported ONNX milestone on the EXACT SAME locked test split, computes
COCO-style mAP@50-95 / mAP@50 / Precision / Recall / Per-Class / Day-vs-Night metrics,
renders side-by-side qualitative comparison panels, and generates the final report.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.eval.metrics_engine import evaluate_predictions
from src.eval.report_generator import generate_all_reports
from src.inference.onnx_detector import Detection, ONNXDetector, draw_detections
from src.inference.registry import discover_milestone_models
from src.utils.config_loader import PROJECT_ROOT, load_classes_config, load_train_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_yolo_test_ground_truth(
    dataset_dir: Path,
    split: str = "test",
) -> Tuple[Dict[str, Path], Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Dict[str, Any]]]:
    """Load locked test split images, ground-truth xyxy boxes, and optional metadata."""
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    if not img_dir.exists():
        raise FileNotFoundError(f"Split images directory not found: {img_dir}")

    meta_path = dataset_dir / "metadata.json"
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    image_paths: Dict[str, Path] = {}
    gts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    meta_by_id: Dict[str, Dict[str, Any]] = {}

    for img_path in sorted(img_dir.rglob("*")):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        img_id = img_path.stem
        with Image.open(img_path) as im:
            w, h = im.size

        lbl_path = lbl_dir / f"{img_id}.txt"
        boxes_list: List[List[float]] = []
        cls_list: List[int] = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = (xc - bw / 2.0) * w
                y1 = (yc - bh / 2.0) * h
                x2 = (xc + bw / 2.0) * w
                y2 = (yc + bh / 2.0) * h
                boxes_list.append([x1, y1, x2, y2])
                cls_list.append(cid)

        image_paths[img_id] = img_path
        gts[img_id] = (
            np.array(boxes_list, dtype=np.float32).reshape(-1, 4),
            np.array(cls_list, dtype=np.int64).reshape(-1),
        )
        meta_by_id[img_id] = raw_meta.get(f"{split}/{img_path.name}", {"timeofday": "unknown"})

    return image_paths, gts, meta_by_id


def _add_banner(img_rgb: np.ndarray, title: str, bg_color: Tuple[int, int, int]) -> np.ndarray:
    """Attach a crisp top header strip to an RGB frame for side-by-side panels."""
    h, w = img_rgb.shape[:2]
    banner_h = max(34, int(h * 0.065))
    banner = np.full((banner_h, w, 3), bg_color, dtype=np.uint8)
    cv2.putText(
        banner,
        title,
        (14, int(banner_h * 0.70)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.55, w / 1600.0),
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return np.vstack([banner, img_rgb])


def save_qualitative_panels(
    image_paths: Dict[str, Path],
    gts: Dict[str, Tuple[np.ndarray, np.ndarray]],
    preds_by_milestone: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    milestone_titles: Dict[str, str],
    meta_by_id: Dict[str, Dict[str, Any]],
    classes_cfg: Dict[str, Any],
    out_dir: Path,
    op_conf: float = 0.25,
    max_panels: int = 8,
) -> List[str]:
    """Save 2x2 qualitative comparison panels (GT | M0 | M1 | M2) for visual error analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m_keys = [k for k in ("m0_zeroshot", "m1_baseline_ft", "m2_pilot_ft") if k in preds_by_milestone]
    if not m_keys:
        return []

    # Prioritize interesting frames (mix of daytime and night with >= 6 GT objects)
    scored_ids: List[Tuple[str, str, int]] = []
    for img_id, (_, g_cls) in gts.items():
        tod = str(meta_by_id.get(img_id, {}).get("timeofday", "unknown"))
        scored_ids.append((img_id, tod, int(g_cls.size)))
    scored_ids.sort(key=lambda x: (-x[2], x[0]))

    chosen: List[str] = []
    for target_tod, quota in [("daytime", max_panels // 2), ("night", max_panels - max_panels // 2)]:
        for img_id, tod, _ in scored_ids:
            if tod == target_tod and img_id not in chosen:
                chosen.append(img_id)
            if len([c for c in chosen if meta_by_id.get(c, {}).get("timeofday") == target_tod]) >= quota:
                break
    for img_id, _, _ in scored_ids:
        if len(chosen) >= max_panels:
            break
        if img_id not in chosen:
            chosen.append(img_id)

    saved_names: List[str] = []
    names = classes_cfg["names"]

    for idx, img_id in enumerate(chosen, start=1):
        img_rgb = np.array(Image.open(image_paths[img_id]).convert("RGB"))
        # Resize tiles to 640x360 so 2x2 grid is crisp and lightweight (~1280x780)
        tile_w, tile_h = 640, 360

        def _make_tile(boxes: np.ndarray, scores: Optional[np.ndarray], cids: np.ndarray, header: str, color: Tuple[int, int, int]) -> np.ndarray:
            dets: List[Detection] = []
            for i in range(boxes.shape[0]):
                sc = float(scores[i]) if scores is not None else 1.0
                if scores is not None and sc < op_conf:
                    continue
                cid = int(cids[i])
                dets.append(
                    Detection(
                        box_xyxy=(float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2]), float(boxes[i, 3])),
                        score=sc,
                        class_id=cid,
                        class_name=names.get(cid, str(cid)),
                    )
                )
            vis = draw_detections(img_rgb, dets, classes_cfg=classes_cfg, show_conf=(scores is not None))
            vis_small = cv2.resize(vis, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            return _add_banner(vis_small, f"{header} ({len(dets)} objs)", color)

        gt_boxes, gt_cls = gts[img_id]
        tod = str(meta_by_id.get(img_id, {}).get("timeofday", "unknown"))
        tiles = [_make_tile(gt_boxes, None, gt_cls, f"Ground Truth [{tod}]", (51, 65, 85))]

        header_colors = {
            "m0_zeroshot": (71, 85, 105),
            "m1_baseline_ft": (37, 99, 235),
            "m2_pilot_ft": (5, 150, 105),
        }
        for mk in m_keys:
            pb, ps, pc = preds_by_milestone[mk][img_id]
            tiles.append(_make_tile(pb, ps, pc, milestone_titles[mk], header_colors.get(mk, (30, 41, 59))))

        # Pad to 4 tiles for a neat 2x2 grid if fewer than 3 milestones ran
        while len(tiles) < 4:
            tiles.append(np.full_like(tiles[0], 15))

        top_row = np.hstack([tiles[0], tiles[1]])
        bot_row = np.hstack([tiles[2], tiles[3]])
        grid = np.vstack([top_row, bot_row])

        fname = f"panel_{idx:02d}_{tod.replace('/', '_')}_{img_id[:8]}.jpg"
        Image.fromarray(grid).save(out_dir / fname, quality=88)
        saved_names.append(fname)

    return saved_names


def run_milestone_evaluation(
    dataset_dir: Path | str,
    weights_dir: Path | str,
    reports_dir: Path | str,
    split: str = "test",
) -> Dict[str, Any]:
    """Evaluate all available ONNX milestone models on the locked test split."""
    classes_cfg = load_classes_config()
    train_cfg = load_train_config()
    eval_cfg = train_cfg["evaluation"]

    ds_path = Path(dataset_dir)
    rep_path = Path(reports_dir)
    rep_path.mkdir(parents=True, exist_ok=True)

    image_paths, gts, meta_by_id = load_yolo_test_ground_truth(ds_path, split=split)
    if not image_paths:
        raise RuntimeError(f"No images found in {ds_path / 'images' / split}")

    # Pre-load test images once (300 images fits easily in RAM and speeds up 3-milestone eval!)
    print(f"[Eval] Loaded {len(image_paths)} locked `{split}` images from {ds_path}")
    total_gt_boxes = sum(int(cls.size) for _, cls in gts.values())

    # Group image IDs by timeofday for lighting robustness analysis
    tod_groups: Dict[str, List[str]] = {}
    for img_id, meta in meta_by_id.items():
        tod = str(meta.get("timeofday", "unknown"))
        if tod != "unknown":
            tod_groups.setdefault(tod, []).append(img_id)

    models = discover_milestone_models(weights_dir)
    available = [m for m in models if m.onnx_exists]
    if not available:
        raise FileNotFoundError(
            f"No exported ONNX models found in {Path(weights_dir) / 'onnx'}. "
            "Export M0/M1/M2 ONNX models first."
        )

    milestone_results: Dict[str, Any] = {}
    preds_cache: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    milestone_titles: Dict[str, str] = {}

    for m_info in available:
        print(f"[Eval] Evaluating {m_info.name} ({m_info.onnx_path.name}, imgsz={m_info.imgsz}) ...")
        detector = ONNXDetector(
            onnx_path=m_info.onnx_path,
            classes_cfg=classes_cfg,
            is_coco_model=m_info.is_coco_model,
            default_imgsz=m_info.imgsz,
        )

        preds_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        latencies: List[float] = []
        for img_id, img_path in image_paths.items():
            img_rgb = np.array(Image.open(img_path).convert("RGB"))
            boxes, scores, cids, lat_ms = detector.predict_arrays(
                image_rgb=img_rgb,
                conf_threshold=float(eval_cfg["ap_conf_threshold"]),
                iou_threshold=float(eval_cfg["nms_iou_threshold"]),
                max_det=int(eval_cfg["max_det"]),
            )
            preds_map[img_id] = (boxes, scores, cids)
            latencies.append(lat_ms)

        eval_out = evaluate_predictions(
            predictions_by_image=preds_map,
            ground_truths_by_image=gts,
            class_names=classes_cfg["class_list"],
            coco_shared_ids=classes_cfg["coco_shared_bdd_ids"],
            op_conf_threshold=float(eval_cfg["op_conf_threshold"]),
            match_iou_threshold=float(eval_cfg["match_iou_threshold"]),
        )

        # Evaluate time-of-day slices (e.g., daytime, night, dawn/dusk) if >= 10 images in slice
        tod_slices: Dict[str, Dict[str, Any]] = {}
        for tod_name, subset_ids in sorted(tod_groups.items()):
            if len(subset_ids) < 5:
                continue
            sl_eval = evaluate_predictions(
                predictions_by_image=preds_map,
                ground_truths_by_image=gts,
                class_names=classes_cfg["class_list"],
                op_conf_threshold=float(eval_cfg["op_conf_threshold"]),
                match_iou_threshold=float(eval_cfg["match_iou_threshold"]),
                image_subset=subset_ids,
            )
            tod_slices[tod_name] = {
                "num_images": len(subset_ids),
                "mAP50_95": sl_eval["overall"]["mAP50_95"],
                "mAP50": sl_eval["overall"]["mAP50"],
                "precision": sl_eval["overall"]["precision"],
                "recall": sl_eval["overall"]["recall"],
            }

        avg_ms = float(np.mean(latencies)) if latencies else 0.0
        actual_imgsz = int(detector.input_hw[0])
        milestone_results[m_info.milestone_id] = {
            "milestone_id": m_info.milestone_id,
            "name": m_info.name,
            "short_name": m_info.short_name,
            "description": m_info.description,
            "onnx_filename": m_info.onnx_path.name,
            "onnx_size_mb": m_info.onnx_size_mb,
            "imgsz": actual_imgsz,
            "is_coco_model": m_info.is_coco_model,
            "avg_latency_ms": round(avg_ms, 2),
            "avg_fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
            "overall": eval_out["overall"],
            "coco_shared_7_classes": eval_out.get("coco_shared_7_classes", {}),
            "per_class": eval_out["per_class"],
            "timeofday_slices": tod_slices,
            "confusion_matrix": eval_out["confusion_matrix"],
            "confusion_labels": eval_out["confusion_labels"],
        }
        preds_cache[m_info.milestone_id] = preds_map
        milestone_titles[m_info.milestone_id] = m_info.short_name

        ov = eval_out["overall"]
        print(
            f"   -> {m_info.short_name}: mAP50-95={ov['mAP50_95']:.4f} | mAP50={ov['mAP50']:.4f} | "
            f"P={ov['precision']:.4f} | R={ov['recall']:.4f} | {avg_ms:.1f} ms/img"
        )

    qualitative_files = save_qualitative_panels(
        image_paths=image_paths,
        gts=gts,
        preds_by_milestone=preds_cache,
        milestone_titles=milestone_titles,
        meta_by_id=meta_by_id,
        classes_cfg=classes_cfg,
        out_dir=rep_path / "figures" / "qualitative",
        op_conf=float(eval_cfg["op_conf_threshold"]),
        max_panels=int(eval_cfg.get("num_qualitative_panels", 8)),
    )

    summary = {
        "project_code": train_cfg["project"]["code"],
        "project_title": train_cfg["project"]["title"],
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "split": split,
        "test_num_images": len(image_paths),
        "test_num_boxes": total_gt_boxes,
        "class_names": classes_cfg["class_list"],
        "eval_config": eval_cfg,
        "milestones": milestone_results,
        "qualitative_panels": qualitative_files,
    }
    (rep_path / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    generate_all_reports(summary, rep_path)
    return summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate M0, M1, M2 ONNX models on the locked test split.")
    parser.add_argument("--dataset-dir", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "bdd100k_yolo"))
    parser.add_argument("--weights-dir", type=str, default=str(PROJECT_ROOT / "weights"))
    parser.add_argument("--reports-dir", type=str, default=str(PROJECT_ROOT / "reports"))
    parser.add_argument("--split", type=str, default="test")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    run_milestone_evaluation(
        dataset_dir=args.dataset_dir,
        weights_dir=args.weights_dir,
        reports_dir=args.reports_dir,
        split=args.split,
    )


if __name__ == "__main__":
    main()
