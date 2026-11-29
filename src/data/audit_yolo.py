"""Standalone QA auditor for any YOLO-format object detection dataset.

Run this on either the prepared BDD100K subset or a 5-person team Roboflow/CVAT export
before training to verify zero data leakage, valid coordinates, and class coverage.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def audit_yolo_dataset(dataset_dir: Path | str) -> Dict[str, Any]:
    """Inspect a YOLO dataset directory and return structured QA diagnostics."""
    root = Path(dataset_dir)
    yaml_path = root / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing data.yaml at {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names_raw = cfg.get("names", {})
    if isinstance(names_raw, list):
        names = {i: str(n) for i, n in enumerate(names_raw)}
    else:
        names = {int(k): str(v) for k, v in names_raw.items()}
    num_classes = len(names)

    issues: Dict[str, List[str]] = {
        "missing_labels": [],
        "orphan_labels": [],
        "invalid_class_ids": [],
        "out_of_bounds_boxes": [],
        "zero_area_boxes": [],
        "malformed_lines": [],
        "empty_label_files": [],
    }
    split_ids: Dict[str, set[str]] = {}
    class_counts = Counter({names[i]: 0 for i in sorted(names.keys())})
    split_summary: Dict[str, Dict[str, int]] = {}

    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        if not img_dir.exists():
            continue

        imgs = {p.stem: p for p in img_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
        lbls = {p.stem: p for p in lbl_dir.rglob("*.txt")} if lbl_dir.exists() else {}
        split_ids[split] = set(imgs.keys())

        missing = sorted(set(imgs.keys()) - set(lbls.keys()))
        orphans = sorted(set(lbls.keys()) - set(imgs.keys()))
        issues["missing_labels"].extend(f"{split}/{m}" for m in missing)
        issues["orphan_labels"].extend(f"{split}/{o}" for o in orphans)

        box_total = 0
        for stem, lbl_path in sorted(lbls.items()):
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                issues["empty_label_files"].append(f"{split}/{stem}")
                continue
            for ln_idx, line in enumerate(lines, start=1):
                parts = line.split()
                if len(parts) != 5:
                    issues["malformed_lines"].append(f"{split}/{stem}:{ln_idx}")
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:5])
                except ValueError:
                    issues["malformed_lines"].append(f"{split}/{stem}:{ln_idx}")
                    continue

                if cid < 0 or cid >= num_classes:
                    issues["invalid_class_ids"].append(f"{split}/{stem}:{ln_idx} (cid={cid})")
                    continue
                if bw <= 0.0 or bh <= 0.0:
                    issues["zero_area_boxes"].append(f"{split}/{stem}:{ln_idx}")
                    continue
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and bw <= 1.0001 and bh <= 1.0001):
                    issues["out_of_bounds_boxes"].append(f"{split}/{stem}:{ln_idx}")
                    continue

                class_counts[names[cid]] += 1
                box_total += 1

        split_summary[split] = {"images": len(imgs), "labels": len(lbls), "boxes": box_total}

    # Cross-split leakage check
    leakage = {
        "train_val_overlap": len(split_ids.get("train", set()) & split_ids.get("val", set())),
        "train_test_overlap": len(split_ids.get("train", set()) & split_ids.get("test", set())),
        "val_test_overlap": len(split_ids.get("val", set()) & split_ids.get("test", set())),
    }

    critical_errors = (
        len(issues["missing_labels"])
        + len(issues["invalid_class_ids"])
        + len(issues["out_of_bounds_boxes"])
        + len(issues["zero_area_boxes"])
        + len(issues["malformed_lines"])
        + sum(leakage.values())
    )

    result = {
        "dataset_dir": str(root.resolve()),
        "num_classes": num_classes,
        "splits": split_summary,
        "leakage_check": leakage,
        "issue_counts": {k: len(v) for k, v in issues.items()},
        "sample_issues": {k: v[:10] for k, v in issues.items() if v},
        "class_counts": dict(class_counts),
        "qa_passed": critical_errors == 0,
    }
    return result


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Audit a YOLO dataset for QA errors and split leakage.")
    parser.add_argument("--dataset-dir", type=str, required=True, help="Path to YOLO dataset root containing data.yaml.")
    parser.add_argument("--save-json", type=str, default=None, help="Optional path to save audit JSON.")
    args = parser.parse_args(argv)

    result = audit_yolo_dataset(args.dataset_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.save_json:
        out = Path(args.save_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    if not result["qa_passed"]:
        raise SystemExit("QA Audit FAILED: fix critical issues above before training.")
    print("[QA Audit] PASSED with 0 critical errors and 0 cross-split leakage.")


if __name__ == "__main__":
    main()
