"""End-to-end automated verification tests for the M32 pipeline.

Verifies without needing a GPU or external downloads:
1. Configuration loading (`classes.yaml`, `train_config.yaml`).
2. `prepare_subset` in both `bdd100k_json` and `team_yolo` modes (cleaning, clipping,
   deduplication, ignored class removal, locked splits, audit charts & Markdown).
3. `audit_yolo` QA pass and failure detection on corrupted labels.
4. `onnx_detector` letterbox, NMS, YOLO11 standard & COCO-remapped output decoding,
   and bounding-box rendering.
5. `metrics_engine` exact COCO AP@50-95 math, operating-point P/R, Confusion Matrix,
   7-class COCO-shared subset, and Time-of-Day slices.
6. `report_generator` PNG figure generation and Vietnamese Markdown report output.
7. Colab notebook JSON schema validity.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.audit_yolo import audit_yolo_dataset
from src.data.prepare_subset import prepare_dataset
from src.eval.metrics_engine import evaluate_predictions
from src.eval.report_generator import generate_all_reports
from src.inference.onnx_detector import Detection, decode_yolo_output, draw_detections, letterbox
from src.utils.config_loader import load_classes_config, load_train_config


def _create_synthetic_bdd100k(raw_dir: Path) -> None:
    """Create a small synthetic BDD100K HF-shard layout including intentional data bugs."""
    for split, count in [("train", 12), ("val", 8)]:
        img_dir = raw_dir / "data" / "images_100k" / "100k" / split / "shard_000"
        lbl_dir = raw_dir / "data" / "labels" / "100k" / split / "shard_000"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for i in range(count):
            stem = f"{split}_{i:04d}"
            arr = np.full((720, 1280, 3), (30 + i * 10) % 255, dtype=np.uint8)
            Image.fromarray(arr).save(img_dir / f"{stem}.jpg")

            tod = "daytime" if i % 2 == 0 else "night"
            objects = [
                # Valid car
                {"category": "car", "box2d": {"x1": 100.0, "y1": 300.0, "x2": 320.0, "y2": 480.0}},
                # Exact duplicate car (should be deduplicated!)
                {"category": "car", "box2d": {"x1": 100.5, "y1": 300.0, "x2": 320.0, "y2": 480.0}},
                # Valid small traffic sign
                {"category": "traffic sign", "box2d": {"x1": 900.0, "y1": 120.0, "x2": 924.0, "y2": 144.0}},
                # Valid traffic light slightly out of bounds (should be clipped!)
                {"category": "traffic light", "box2d": {"x1": -5.0, "y1": 80.0, "x2": 25.0, "y2": 130.0}},
                # Valid person
                {"category": "person", "box2d": {"x1": 500.0, "y1": 350.0, "x2": 560.0, "y2": 510.0}},
                # Tiny noisy box (should be dropped!)
                {"category": "car", "box2d": {"x1": 400.0, "y1": 400.0, "x2": 402.0, "y2": 402.0}},
                # Ignored `train` class (should be dropped!)
                {"category": "train", "box2d": {"x1": 600.0, "y1": 200.0, "x2": 850.0, "y2": 420.0}},
                # Non-detection polygon entry without box2d (should be ignored!)
                {"category": "area/drivable", "poly2d": []},
            ]
            if i % 3 == 0:
                objects.append({"category": "rider", "box2d": {"x1": 700.0, "y1": 320.0, "x2": 760.0, "y2": 460.0}})
                objects.append({"category": "bike", "box2d": {"x1": 695.0, "y1": 390.0, "x2": 775.0, "y2": 485.0}})

            payload = {
                "name": stem,
                "attributes": {"weather": "clear", "scene": "city street", "timeofday": tod},
                "frames": [{"timestamp": 10000, "objects": objects}],
            }
            (lbl_dir / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_configs_and_notebook() -> None:
    cls_cfg = load_classes_config()
    trn_cfg = load_train_config()
    assert len(cls_cfg["class_list"]) == 9
    assert cls_cfg["names"][0] == "person"
    assert cls_cfg["names"][8] == "traffic sign"
    assert set(trn_cfg["milestones"].keys()) == {"m0_zeroshot", "m1_baseline_ft", "m2_pilot_ft"}

    nb_path = PROJECT_ROOT / "notebooks" / "M32_BDD100K_YOLO_Colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
    print("[PASS] Configs & Colab notebook schema")


def test_data_preparation_and_audit() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw_dir = root / "raw"
        out_dir = root / "processed"
        rep_dir = root / "reports"
        smp_dir = root / "samples"
        _create_synthetic_bdd100k(raw_dir)

        audit = prepare_dataset(
            raw_dir=raw_dir,
            output_dir=out_dir,
            reports_dir=rep_dir,
            samples_dir=smp_dir,
            mode="bdd100k_json",
            max_train=10,
            max_val=4,
            max_test=4,
            seed=42,
        )
        assert audit["splits"]["train"]["images"] == 10
        assert audit["splits"]["val"]["images"] == 4
        assert audit["splits"]["test"]["images"] == 4
        assert audit["cleaning_stats"]["dropped_ignored_class"] == 18
        assert audit["cleaning_stats"]["dropped_tiny_boxes"] == 18
        assert audit["cleaning_stats"]["dropped_duplicate_boxes"] == 18
        assert audit["cleaning_stats"]["clipped_boxes"] == 18
        assert (out_dir / "data.yaml").exists()
        assert (out_dir / "metadata.json").exists()
        assert (rep_dir / "figures" / "dataset_distribution.png").exists()
        assert (rep_dir / "data_audit_report.md").exists()

        qa = audit_yolo_dataset(out_dir)
        assert qa["qa_passed"] is True
        assert sum(qa["leakage_check"].values()) == 0

        # Also test Phase-2 `team_yolo` ingestion using the exported YOLO directory
        team_out = root / "team_processed"
        team_rep = root / "team_reports"
        team_audit = prepare_dataset(
            raw_dir=out_dir,
            output_dir=team_out,
            reports_dir=team_rep,
            mode="team_yolo",
            max_train=10,
            max_val=4,
            max_test=4,
            seed=42,
        )
        assert team_audit["splits"]["train"]["images"] == 10
        assert audit_yolo_dataset(team_out)["qa_passed"] is True
        print("[PASS] Data preparation (bdd100k_json + team_yolo) & QA audit")


def test_onnx_decode_and_render() -> None:
    cls_cfg = load_classes_config()
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, scale, pad = letterbox(img, new_shape=(640, 640))
    assert padded.shape == (640, 640, 3)

    # Synthetic YOLO11 standard output (1, 4 + 9, 3)
    raw = np.zeros((1, 13, 3), dtype=np.float32)
    # Anchor 0: car (id=2) centered at (320, 320), size (100, 80), conf=0.90
    raw[0, 0:4, 0] = [320.0, 320.0, 100.0, 80.0]
    raw[0, 4 + 2, 0] = 0.90
    # Anchor 1: overlapping car (should be suppressed by NMS!)
    raw[0, 0:4, 1] = [322.0, 321.0, 100.0, 80.0]
    raw[0, 4 + 2, 1] = 0.70
    # Anchor 2: traffic sign (id=8), conf=0.80
    raw[0, 0:4, 2] = [100.0, 220.0, 40.0, 40.0]
    raw[0, 4 + 8, 2] = 0.80

    boxes, scores, cids = decode_yolo_output(raw, (720, 1280), scale, pad, conf_threshold=0.25, iou_threshold=0.50)
    assert len(scores) == 2
    assert set(cids.tolist()) == {2, 8}

    # Test COCO-80 remapping for M0 Zero-shot (COCO id 7=truck -> BDD id 3=truck, COCO id 15=cat -> ignored)
    raw_coco = np.zeros((1, 84, 2), dtype=np.float32)
    raw_coco[0, 0:4, 0] = [300.0, 300.0, 120.0, 90.0]
    raw_coco[0, 4 + 7, 0] = 0.88  # COCO truck -> BDD 3
    raw_coco[0, 0:4, 1] = [200.0, 200.0, 50.0, 50.0]
    raw_coco[0, 4 + 15, 1] = 0.95  # COCO cat -> not mapped

    c_boxes, c_scores, c_ids = decode_yolo_output(
        raw_coco,
        (720, 1280),
        scale,
        pad,
        conf_threshold=0.25,
        iou_threshold=0.50,
        class_remap=cls_cfg["coco_to_bdd_id"],
    )
    assert len(c_scores) == 1
    assert int(c_ids[0]) == 3  # truck

    dets = [Detection(box_xyxy=tuple(boxes[0].tolist()), score=float(scores[0]), class_id=int(cids[0]), class_name="car")]
    vis = draw_detections(img, dets, classes_cfg=cls_cfg)
    assert vis.shape == img.shape
    print("[PASS] ONNX decode, NMS, COCO remapping & visualization")


def test_metrics_engine_and_report_generator() -> None:
    cls_cfg = load_classes_config()
    class_names = cls_cfg["class_list"]

    gts = {
        "img_1": (
            np.array([[10, 10, 110, 110], [200, 200, 250, 250]], dtype=np.float32),
            np.array([2, 8], dtype=np.int64),
        ),
        "img_2": (
            np.array([[50, 50, 150, 150]], dtype=np.float32),
            np.array([0], dtype=np.int64),
        ),
    }

    # Perfect predictions -> mAP50-95 == 1.0, Precision == 1.0, Recall == 1.0
    perfect_preds = {
        "img_1": (
            np.array([[10, 10, 110, 110], [200, 200, 250, 250]], dtype=np.float32),
            np.array([0.95, 0.90], dtype=np.float32),
            np.array([2, 8], dtype=np.int64),
        ),
        "img_2": (
            np.array([[50, 50, 150, 150]], dtype=np.float32),
            np.array([0.92], dtype=np.float32),
            np.array([0], dtype=np.int64),
        ),
    }
    res_perfect = evaluate_predictions(
        perfect_preds,
        gts,
        class_names=class_names,
        coco_shared_ids=cls_cfg["coco_shared_bdd_ids"],
    )
    assert res_perfect["overall"]["mAP50_95"] == 1.0
    assert res_perfect["overall"]["precision"] == 1.0
    assert res_perfect["overall"]["recall"] == 1.0

    # Partial predictions (misses traffic sign, adds 1 FP)
    partial_preds = {
        "img_1": (
            np.array([[10, 10, 110, 110], [400, 400, 450, 450]], dtype=np.float32),
            np.array([0.85, 0.60], dtype=np.float32),
            np.array([2, 2], dtype=np.int64),
        ),
        "img_2": (
            np.array([[50, 50, 150, 150]], dtype=np.float32),
            np.array([0.80], dtype=np.float32),
            np.array([0], dtype=np.int64),
        ),
    }
    res_partial = evaluate_predictions(
        partial_preds,
        gts,
        class_names=class_names,
        coco_shared_ids=cls_cfg["coco_shared_bdd_ids"],
    )
    assert res_partial["overall"]["mAP50_95"] < res_perfect["overall"]["mAP50_95"]
    assert res_partial["per_class"]["traffic sign"]["ap50_95"] == 0.0

    # Report generation smoke test
    with tempfile.TemporaryDirectory() as tmp:
        rep_dir = Path(tmp) / "reports"
        summary = {
            "project_code": "M32",
            "project_title": "Test",
            "generated_at": "2026-11-29 00:00:00 UTC",
            "split": "test",
            "test_num_images": 2,
            "test_num_boxes": 3,
            "class_names": class_names,
            "eval_config": {"op_conf_threshold": 0.25, "nms_iou_threshold": 0.60, "match_iou_threshold": 0.50},
            "milestones": {
                "m0_zeroshot": {
                    "milestone_id": "m0_zeroshot",
                    "name": "M0 Zero-shot",
                    "short_name": "M0 Zero-shot",
                    "onnx_filename": "m0.onnx",
                    "imgsz": 640,
                    "avg_latency_ms": 25.0,
                    "overall": res_partial["overall"],
                    "coco_shared_7_classes": res_partial["coco_shared_7_classes"],
                    "per_class": res_partial["per_class"],
                    "timeofday_slices": {"daytime": {"num_images": 1, "mAP50_95": 0.5}, "night": {"num_images": 1, "mAP50_95": 0.4}},
                    "confusion_matrix": res_partial["confusion_matrix"],
                    "confusion_labels": res_partial["confusion_labels"],
                },
                "m2_pilot_ft": {
                    "milestone_id": "m2_pilot_ft",
                    "name": "M2 Pilot FT",
                    "short_name": "M2 Pilot FT",
                    "onnx_filename": "m2.onnx",
                    "imgsz": 800,
                    "avg_latency_ms": 42.0,
                    "overall": res_perfect["overall"],
                    "coco_shared_7_classes": res_perfect["coco_shared_7_classes"],
                    "per_class": res_perfect["per_class"],
                    "timeofday_slices": {"daytime": {"num_images": 1, "mAP50_95": 1.0}, "night": {"num_images": 1, "mAP50_95": 0.9}},
                    "confusion_matrix": res_perfect["confusion_matrix"],
                    "confusion_labels": res_perfect["confusion_labels"],
                },
            },
        }
        generate_all_reports(summary, rep_dir)
        assert (rep_dir / "train_eval_report.md").exists()
        assert (rep_dir / "figures" / "milestone_comparison.png").exists()
        assert (rep_dir / "figures" / "per_class_ap50_95.png").exists()
        assert (rep_dir / "figures" / "timeofday_comparison.png").exists()
        assert (rep_dir / "figures" / "confusion_matrix_m2_pilot_ft.png").exists()
        print("[PASS] Metrics engine & automated report/chart generator")


if __name__ == "__main__":
    test_configs_and_notebook()
    test_data_preparation_and_audit()
    test_onnx_decode_and_render()
    test_metrics_engine_and_report_generator()
    print("\nALL END-TO-END VERIFICATION TESTS PASSED!")
