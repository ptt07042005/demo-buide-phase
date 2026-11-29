"""Prepare, clean, audit, and split a BDD100K subset into locked YOLO format.

Supports two seamless modes:
1. `bdd100k_json`: Ingests original BDD100K per-image JSON labels + JPEG frames
   downloaded from Hugging Face shards, cleans noisy boxes, drops rare `train` class,
   and creates locked stratified train/val/test splits with full metadata.
2. `team_yolo`: Ingests a team-annotated YOLO export (e.g., from Roboflow / CVAT /
   Label Studio), normalizes class names via `configs/classes.yaml`, runs identical
   cleaning/audit checks, and outputs the standardized layout for plug-and-play retraining.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

from src.utils.config_loader import PROJECT_ROOT, load_classes_config, load_train_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def deduplicate_boxes(
    boxes: List[Tuple[int, float, float, float, float]],
    iou_threshold: float = 0.95,
) -> Tuple[List[Tuple[int, float, float, float, float]], int]:
    """Remove near-duplicate boxes of the same class within an image."""
    kept: List[Tuple[int, float, float, float, float]] = []
    removed = 0
    for cand in boxes:
        cid, x1, y1, x2, y2 = cand
        cand_arr = np.array([x1, y1, x2, y2], dtype=np.float32)
        is_dup = False
        for prev in kept:
            if prev[0] != cid:
                continue
            prev_arr = np.array(prev[1:], dtype=np.float32)
            if compute_iou_xyxy(cand_arr, prev_arr) >= iou_threshold:
                is_dup = True
                break
        if is_dup:
            removed += 1
        else:
            kept.append(cand)
    return kept, removed


def clean_and_convert_boxes(
    raw_boxes: List[Tuple[str, float, float, float, float]],
    img_w: int,
    img_h: int,
    classes_cfg: Dict[str, Any],
    min_w: float,
    min_h: float,
    min_area: float,
    audit_counters: Counter,
) -> Tuple[List[str], Counter, Counter]:
    """Normalize class names, clip & filter invalid boxes, deduplicate, and format YOLO lines."""
    aliases = classes_cfg["aliases"]
    ignored = classes_cfg["ignored_classes"]
    name_to_id = classes_cfg["name_to_id"]

    valid_xyxy: List[Tuple[int, float, float, float, float]] = []
    size_buckets = Counter()
    class_counts = Counter()

    for raw_cat, x1, y1, x2, y2 in raw_boxes:
        audit_counters["raw_boxes_total"] += 1
        cat_norm = raw_cat.strip().lower()
        if cat_norm in ignored:
            audit_counters["dropped_ignored_class"] += 1
            continue
        canonical = aliases.get(cat_norm)
        if canonical is None or canonical not in name_to_id:
            audit_counters["dropped_unknown_class"] += 1
            continue

        # Ensure ordering
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        # Clip to frame boundaries
        cx1 = max(0.0, min(float(img_w), float(x1)))
        cy1 = max(0.0, min(float(img_h), float(y1)))
        cx2 = max(0.0, min(float(img_w), float(x2)))
        cy2 = max(0.0, min(float(img_h), float(y2)))
        if (cx1, cy1, cx2, cy2) != (float(x1), float(y1), float(x2), float(y2)):
            audit_counters["clipped_boxes"] += 1

        bw = cx2 - cx1
        bh = cy2 - cy1
        area = bw * bh
        if bw <= 0.0 or bh <= 0.0:
            audit_counters["dropped_degenerate_boxes"] += 1
            continue
        if bw < min_w or bh < min_h or area < min_area:
            audit_counters["dropped_tiny_boxes"] += 1
            continue

        valid_xyxy.append((name_to_id[canonical], cx1, cy1, cx2, cy2))

    deduped, dup_removed = deduplicate_boxes(valid_xyxy, iou_threshold=0.95)
    audit_counters["dropped_duplicate_boxes"] += dup_removed

    yolo_lines: List[str] = []
    for cid, x1, y1, x2, y2 in deduped:
        bw = x2 - x1
        bh = y2 - y1
        area = bw * bh
        # Standard COCO pixel-area scale definitions
        if area < 32.0 * 32.0:
            size_buckets["small (<32^2 px)"] += 1
        elif area < 96.0 * 96.0:
            size_buckets["medium (32^2-96^2 px)"] += 1
        else:
            size_buckets["large (>96^2 px)"] += 1

        xc = ((x1 + x2) / 2.0) / img_w
        yc = ((y1 + y2) / 2.0) / img_h
        wn = bw / img_w
        hn = bh / img_h
        yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
        class_counts[classes_cfg["names"][cid]] += 1
        audit_counters["kept_boxes_total"] += 1

    return yolo_lines, class_counts, size_buckets


def stratified_sample(
    records: List[Dict[str, Any]],
    limit: int,
    seed: int,
    key: str = "timeofday",
) -> List[Dict[str, Any]]:
    """Sample up to `limit` records preserving strata proportions (e.g., daytime vs night)."""
    if limit <= 0 or len(records) <= limit:
        return list(records)

    rng = random.Random(seed)
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[str(rec.get(key, "unknown"))].append(rec)

    for grp in groups.values():
        rng.shuffle(grp)

    total = len(records)
    selected: List[Dict[str, Any]] = []
    remainders: List[Dict[str, Any]] = []
    for stratum in sorted(groups.keys()):
        grp = groups[stratum]
        quota = max(1, int(round(limit * len(grp) / total)))
        quota = min(quota, len(grp))
        selected.extend(grp[:quota])
        remainders.extend(grp[quota:])

    if len(selected) > limit:
        rng.shuffle(selected)
        selected = selected[:limit]
    elif len(selected) < limit and remainders:
        rng.shuffle(remainders)
        selected.extend(remainders[: limit - len(selected)])

    selected.sort(key=lambda r: r["id"])
    return selected


def discover_bdd100k_json_pairs(raw_dir: Path, split_name: str) -> List[Tuple[Path, Path]]:
    """Find matched (image_path, json_path) pairs under HF or standard BDD100K directories."""
    candidate_img_roots = [
        raw_dir / "data" / "images_100k" / "100k" / split_name,
        raw_dir / "images" / "100k" / split_name,
        raw_dir / "images" / split_name,
        raw_dir / split_name / "images",
    ]
    candidate_lbl_roots = [
        raw_dir / "data" / "labels" / "100k" / split_name,
        raw_dir / "labels" / "100k" / split_name,
        raw_dir / "labels" / split_name,
        raw_dir / split_name / "labels",
    ]

    img_root = next((p for p in candidate_img_roots if p.exists()), None)
    lbl_root = next((p for p in candidate_lbl_roots if p.exists()), None)
    if img_root is None or lbl_root is None:
        return []

    lbl_index = {p.stem: p for p in lbl_root.rglob("*.json")}
    pairs: List[Tuple[Path, Path]] = []
    for img_path in sorted(img_root.rglob("*")):
        if img_path.suffix.lower() in IMAGE_EXTS and img_path.stem in lbl_index:
            pairs.append((img_path, lbl_index[img_path.stem]))
    return pairs


def load_bdd100k_json_records(pairs: List[Tuple[Path, Path]]) -> List[Dict[str, Any]]:
    """Parse BDD100K per-image JSON files into unified records."""
    records: List[Dict[str, Any]] = []
    for img_path, json_path in pairs:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            with Image.open(img_path) as im:
                img_w, img_h = im.size
        except Exception:
            continue

        attrs = data.get("attributes", {}) or {}
        frames = data.get("frames", [])
        objects = frames[0].get("objects", []) if frames else []
        raw_boxes: List[Tuple[str, float, float, float, float]] = []
        for obj in objects:
            box2d = obj.get("box2d")
            if not box2d:
                continue
            raw_boxes.append(
                (
                    str(obj.get("category", "")),
                    float(box2d["x1"]),
                    float(box2d["y1"]),
                    float(box2d["x2"]),
                    float(box2d["y2"]),
                )
            )
        records.append(
            {
                "id": img_path.stem,
                "img_path": img_path,
                "width": img_w,
                "height": img_h,
                "weather": str(attrs.get("weather", "unknown")),
                "scene": str(attrs.get("scene", "unknown")),
                "timeofday": str(attrs.get("timeofday", "unknown")),
                "raw_boxes": raw_boxes,
            }
        )
    return records


def load_team_yolo_records(team_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load team-annotated YOLO export (Roboflow / CVAT / Label Studio layout)."""
    yaml_candidates = list(team_dir.glob("*.yaml")) + list(team_dir.glob("*.yml"))
    if not yaml_candidates:
        raise FileNotFoundError(f"No data.yaml found in team dataset directory: {team_dir}")

    with open(yaml_candidates[0], "r", encoding="utf-8") as f:
        src_yaml = yaml.safe_load(f)

    src_names_raw = src_yaml.get("names", {})
    if isinstance(src_names_raw, list):
        src_names = {i: str(name) for i, name in enumerate(src_names_raw)}
    else:
        src_names = {int(k): str(v) for k, v in src_names_raw.items()}

    split_aliases = {
        "train": ["train", "training"],
        "val": ["val", "valid", "validation"],
        "test": ["test", "testing"],
    }
    split_records: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for target_split, aliases in split_aliases.items():
        img_dir = None
        lbl_dir = None
        for alias in aliases:
            cand_a = team_dir / alias / "images"
            cand_b = team_dir / "images" / alias
            if cand_a.exists():
                img_dir = cand_a
                lbl_dir = team_dir / alias / "labels"
                break
            if cand_b.exists():
                img_dir = cand_b
                lbl_dir = team_dir / "labels" / alias
                break
        if img_dir is None:
            continue

        for img_path in sorted(img_dir.rglob("*")):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                with Image.open(img_path) as im:
                    img_w, img_h = im.size
            except Exception:
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt" if lbl_dir else None
            raw_boxes: List[Tuple[str, float, float, float, float]] = []
            if lbl_path and lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(float(parts[0]))
                    xc, yc, bw, bh = map(float, parts[1:5])
                    x1 = (xc - bw / 2.0) * img_w
                    y1 = (yc - bh / 2.0) * img_h
                    x2 = (xc + bw / 2.0) * img_w
                    y2 = (yc + bh / 2.0) * img_h
                    raw_boxes.append((src_names.get(cid, f"unknown_{cid}"), x1, y1, x2, y2))

            split_records[target_split].append(
                {
                    "id": img_path.stem,
                    "img_path": img_path,
                    "width": img_w,
                    "height": img_h,
                    "weather": "team_curated",
                    "scene": "team_curated",
                    "timeofday": "unknown",
                    "raw_boxes": raw_boxes,
                }
            )
    return split_records


def generate_audit_charts(audit_summary: Dict[str, Any], fig_path: Path) -> None:
    """Render a clean 3-panel Data Audit visualization PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    fig.patch.set_facecolor("#0F172A")

    for ax in axes:
        ax.set_facecolor("#1E293B")
        ax.tick_params(colors="#E2E8F0", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Panel 1: Per-class instance counts
    cls_counts = audit_summary["class_distribution_total"]
    names = list(cls_counts.keys())
    vals = [cls_counts[k] for k in names]
    bars = axes[0].barh(names[::-1], vals[::-1], color="#3B82F6")
    axes[0].set_title("Instance Count per Class (All Splits)", color="#F8FAFC", fontsize=11, pad=10)
    axes[0].set_xlabel("Bounding Boxes", color="#CBD5E1")
    for bar in bars:
        w = bar.get_width()
        axes[0].text(w + max(vals, default=1) * 0.015, bar.get_y() + bar.get_height() / 2, f"{int(w):,}", va="center", color="#F8FAFC", fontsize=8)

    # Panel 2: Box scale distribution (Small / Medium / Large)
    size_dist = audit_summary["box_size_distribution"]
    s_labels = list(size_dist.keys())
    s_vals = [size_dist[k] for k in s_labels]
    s_colors = ["#EF4444", "#F59E0B", "#10B981"]
    axes[1].bar(range(len(s_labels)), s_vals, color=s_colors[: len(s_labels)])
    axes[1].set_xticks(range(len(s_labels)))
    axes[1].set_xticklabels([lbl.split(" ")[0].capitalize() + "\n" + lbl.split(" ", 1)[1] for lbl in s_labels], fontsize=8)
    axes[1].set_title("Object Scale Distribution (COCO Area)", color="#F8FAFC", fontsize=11, pad=10)
    axes[1].set_ylabel("Bounding Boxes", color="#CBD5E1")
    for idx, v in enumerate(s_vals):
        axes[1].text(idx, v + max(s_vals, default=1) * 0.02, f"{v:,}", ha="center", color="#F8FAFC", fontsize=9)

    # Panel 3: Time-of-day distribution
    tod_dist = audit_summary["timeofday_distribution"]
    t_labels = list(tod_dist.keys())
    t_vals = [tod_dist[k] for k in t_labels]
    axes[2].bar(t_labels, t_vals, color="#06B6D4")
    axes[2].set_title("Images by Time of Day", color="#F8FAFC", fontsize=11, pad=10)
    axes[2].set_ylabel("Images", color="#CBD5E1")
    axes[2].tick_params(axis="x", rotation=15)
    for idx, v in enumerate(t_vals):
        axes[2].text(idx, v + max(t_vals, default=1) * 0.02, f"{v:,}", ha="center", color="#F8FAFC", fontsize=9)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def write_data_audit_markdown(audit_summary: Dict[str, Any], md_path: Path) -> None:
    """Write a concise Vietnamese Markdown Data Audit report."""
    md_path.parent.mkdir(parents=True, exist_ok=True)
    splits = audit_summary["splits"]
    cleaning = audit_summary["cleaning_stats"]
    total_boxes = sum(audit_summary["class_distribution_total"].values())

    lines = [
        "# Báo cáo Data Audit & Curation — BDD100K Subset (M32)",
        "",
        f"- **Nguồn dữ liệu:** `{audit_summary['source_mode']}`",
        f"- **Random seed khóa split:** `{audit_summary['seed']}`",
        f"- **Số class chuẩn hóa:** `{len(audit_summary['class_names'])}` (`{', '.join(audit_summary['class_names'])}`)",
        "",
        "## 1. Phân chia tập dữ liệu (Locked Splits)",
        "",
        "| Split | Số ảnh | Số bounding boxes | Trung bình box/ảnh |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for sp in ("train", "val", "test"):
        info = splits.get(sp, {"images": 0, "boxes": 0})
        avg_b = info["boxes"] / info["images"] if info["images"] else 0.0
        lines.append(f"| `{sp}` | {info['images']:,} | {info['boxes']:,} | {avg_b:.2f} |")

    lines.extend(
        [
            "",
            "## 2. Kết quả làm sạch & kiểm duyệt Annotation (Data Cleaning)",
            "",
            "| Hạng mục kiểm duyệt | Số lượng |",
            "| :--- | ---: |",
            f"| Tổng box thô đầu vào | {cleaning.get('raw_boxes_total', 0):,} |",
            f"| Box giữ lại sau chuẩn hóa | {cleaning.get('kept_boxes_total', 0):,} |",
            f"| Loại bỏ class không dùng (`train`, v.v.) | {cleaning.get('dropped_ignored_class', 0):,} |",
            f"| Cắt biên box vượt khung ảnh (clipped) | {cleaning.get('clipped_boxes', 0):,} |",
            f"| Loại bỏ box quá nhỏ / nhiễu (`<4px` hoặc `<24px²`) | {cleaning.get('dropped_tiny_boxes', 0):,} |",
            f"| Loại bỏ box trùng lặp cùng class (`IoU >= 0.95`) | {cleaning.get('dropped_duplicate_boxes', 0):,} |",
            f"| Ảnh rỗng bị loại | {cleaning.get('dropped_empty_images', 0):,} |",
            "",
            "## 3. Phân bố theo Class",
            "",
            "| ID | Class | Train | Val | Test | Tổng | Tỷ lệ |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cid, cname in enumerate(audit_summary["class_names"]):
        tr = audit_summary["class_distribution_by_split"].get("train", {}).get(cname, 0)
        va = audit_summary["class_distribution_by_split"].get("val", {}).get(cname, 0)
        te = audit_summary["class_distribution_by_split"].get("test", {}).get(cname, 0)
        tot = tr + va + te
        pct = (tot / total_boxes * 100.0) if total_boxes else 0.0
        lines.append(f"| {cid} | `{cname}` | {tr:,} | {va:,} | {te:,} | {tot:,} | {pct:.2f}% |")

    lines.extend(
        [
            "",
            "## 4. Nhận xét kỹ thuật phục vụ Pilot Fine-tune",
            "",
            "- **Mất cân bằng class (Class Imbalance):** `car`, `traffic sign`, `traffic light` chiếm đa số trong khi `rider`, `motor`, `bike`, `bus` có số lượng thấp hơn nhiều → cần theo dõi sát per-class AP thay vì chỉ nhìn mAP tổng.",
            "- **Tỷ lệ vật thể nhỏ cao:** Nhiều `traffic light` và `traffic sign` nằm ở nhóm `<32×32 px` → là cơ sở trực tiếp cho việc tăng độ phân giải `imgsz=800` ở mốc **M2 Pilot**.",
            "- **Đa dạng điều kiện ánh sáng:** Dữ liệu bao gồm cả `daytime`, `night`, `dawn/dusk` → cần augmentation biến thiên ánh sáng (`hsv_v`, `hsv_s`) và đánh giá riêng theo ngày/đêm.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_dataset(
    raw_dir: Path | str,
    output_dir: Path | str,
    reports_dir: Path | str,
    samples_dir: Optional[Path | str] = None,
    mode: str = "bdd100k_json",
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    max_test: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Run full data ingestion, cleaning, splitting, YOLO export, and audit reporting."""
    classes_cfg = load_classes_config()
    train_cfg = load_train_config()
    ds_cfg = train_cfg["dataset"]

    seed = int(seed if seed is not None else train_cfg["project"]["seed"])
    max_train = int(max_train if max_train is not None else ds_cfg["max_train_images"])
    max_val = int(max_val if max_val is not None else ds_cfg["max_val_images"])
    max_test = int(max_test if max_test is not None else ds_cfg["max_test_images"])
    min_w = float(ds_cfg["min_box_width_px"])
    min_h = float(ds_cfg["min_box_height_px"])
    min_area = float(ds_cfg["min_box_area_px"])
    drop_empty = bool(ds_cfg.get("drop_empty_images", True))

    raw_path = Path(raw_dir)
    out_path = Path(output_dir)
    rep_path = Path(reports_dir)

    if out_path.exists():
        shutil.rmtree(out_path)
    for sp in ("train", "val", "test"):
        (out_path / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_path / "labels" / sp).mkdir(parents=True, exist_ok=True)

    # 1. Load records according to source mode
    if mode == "bdd100k_json":
        train_pairs = discover_bdd100k_json_pairs(raw_path, "train")
        val_pairs = discover_bdd100k_json_pairs(raw_path, "val")
        if not train_pairs:
            raise FileNotFoundError(f"No BDD100K train image/JSON pairs found under {raw_path}")

        all_train_records = load_bdd100k_json_records(train_pairs)
        all_val_records = load_bdd100k_json_records(val_pairs) if val_pairs else []

        if all_val_records:
            # Official BDD100K val split is strictly separated from train -> carve locked val + test from it
            val_and_test = stratified_sample(all_val_records, max_val + max_test, seed=seed)
            rng = random.Random(seed)
            # Stratified split of val_and_test into val and test
            val_records = stratified_sample(val_and_test, max_val, seed=seed)
            val_ids = {r["id"] for r in val_records}
            test_candidates = [r for r in val_and_test if r["id"] not in val_ids]
            test_records = stratified_sample(test_candidates, max_test, seed=seed + 1)
            train_records = stratified_sample(all_train_records, max_train, seed=seed)
        else:
            # Fallback when only train folder is provided: 70/15/15 split
            rng = random.Random(seed)
            shuffled = list(all_train_records)
            rng.shuffle(shuffled)
            n = len(shuffled)
            n_tr = min(max_train, int(n * 0.70))
            n_va = min(max_val, int(n * 0.15))
            n_te = min(max_test, n - n_tr - n_va)
            train_records = shuffled[:n_tr]
            val_records = shuffled[n_tr : n_tr + n_va]
            test_records = shuffled[n_tr + n_va : n_tr + n_va + n_te]

        split_map = {"train": train_records, "val": val_records, "test": test_records}
    elif mode == "team_yolo":
        split_map = load_team_yolo_records(raw_path)
        if not split_map["train"]:
            raise FileNotFoundError(f"No training images found in team YOLO export: {raw_path}")
        # If team export only has train/val and no test, carve 50% of val as locked test
        if not split_map["test"] and len(split_map["val"]) >= 2:
            rng = random.Random(seed)
            shuffled_val = list(split_map["val"])
            rng.shuffle(shuffled_val)
            mid = len(shuffled_val) // 2
            split_map["val"] = shuffled_val[:mid]
            split_map["test"] = shuffled_val[mid:]
        split_map["train"] = stratified_sample(split_map["train"], max_train, seed=seed)
        split_map["val"] = stratified_sample(split_map["val"], max_val, seed=seed)
        split_map["test"] = stratified_sample(split_map["test"], max_test, seed=seed)
    else:
        raise ValueError(f"Unsupported mode: {mode}. Use 'bdd100k_json' or 'team_yolo'.")

    # 2. Clean, convert, copy, and accumulate audit stats
    audit_counters = Counter()
    class_dist_total = Counter({c: 0 for c in classes_cfg["class_list"]})
    class_dist_by_split: Dict[str, Counter] = {
        sp: Counter({c: 0 for c in classes_cfg["class_list"]}) for sp in ("train", "val", "test")
    }
    size_dist_total = Counter(
        {"small (<32^2 px)": 0, "medium (32^2-96^2 px)": 0, "large (>96^2 px)": 0}
    )
    tod_dist = Counter()
    weather_dist = Counter()
    split_stats: Dict[str, Dict[str, int]] = {}
    metadata_records: Dict[str, Dict[str, Any]] = {}

    for sp in ("train", "val", "test"):
        img_count = 0
        box_count = 0
        for rec in split_map[sp]:
            yolo_lines, cls_cnt, sz_cnt = clean_and_convert_boxes(
                raw_boxes=rec["raw_boxes"],
                img_w=rec["width"],
                img_h=rec["height"],
                classes_cfg=classes_cfg,
                min_w=min_w,
                min_h=min_h,
                min_area=min_area,
                audit_counters=audit_counters,
            )
            if drop_empty and not yolo_lines:
                audit_counters["dropped_empty_images"] += 1
                continue

            src_img = Path(rec["img_path"])
            dst_img = out_path / "images" / sp / f"{rec['id']}{src_img.suffix.lower()}"
            dst_lbl = out_path / "labels" / sp / f"{rec['id']}.txt"
            shutil.copy2(src_img, dst_img)
            dst_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

            img_count += 1
            box_count += len(yolo_lines)
            class_dist_total.update(cls_cnt)
            class_dist_by_split[sp].update(cls_cnt)
            size_dist_total.update(sz_cnt)
            tod_dist[rec["timeofday"]] += 1
            weather_dist[rec["weather"]] += 1

            metadata_records[f"{sp}/{dst_img.name}"] = {
                "id": rec["id"],
                "split": sp,
                "filename": dst_img.name,
                "width": rec["width"],
                "height": rec["height"],
                "weather": rec["weather"],
                "scene": rec["scene"],
                "timeofday": rec["timeofday"],
                "num_boxes": len(yolo_lines),
            }
        split_stats[sp] = {"images": img_count, "boxes": box_count}

    # 3. Write Ultralytics data.yaml & metadata.json
    data_yaml = {
        "path": str(out_path.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes_cfg["class_list"]),
        "names": classes_cfg["names"],
    }
    with open(out_path / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)

    (out_path / "metadata.json").write_text(
        json.dumps(metadata_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 4. Copy curated test samples for Web Demo
    if samples_dir is not None:
        s_dir = Path(samples_dir)
        s_dir.mkdir(parents=True, exist_ok=True)
        test_meta = [v for v in metadata_records.values() if v["split"] == "test"]
        test_meta.sort(key=lambda x: (-x["num_boxes"], x["id"]))
        chosen: List[Dict[str, Any]] = []
        for target_tod, quota in [("daytime", 3), ("night", 3), ("dawn/dusk", 2)]:
            matches = [m for m in test_meta if m["timeofday"] == target_tod]
            chosen.extend(matches[:quota])
        if len(chosen) < 6:
            existing_ids = {c["id"] for c in chosen}
            for m in test_meta:
                if m["id"] not in existing_ids:
                    chosen.append(m)
                    existing_ids.add(m["id"])
                if len(chosen) >= 6:
                    break
        manifest = []
        for idx, m in enumerate(chosen[:8], start=1):
            src = out_path / "images" / "test" / m["filename"]
            if src.exists():
                tod_tag = m["timeofday"].replace("/", "_")
                dst_name = f"sample_{idx:02d}_{tod_tag}_{m['id'][:8]}{src.suffix}"
                shutil.copy2(src, s_dir / dst_name)
                manifest.append(
                    {
                        "file": dst_name,
                        "timeofday": m["timeofday"],
                        "weather": m["weather"],
                        "scene": m["scene"],
                        "num_gt_boxes": m["num_boxes"],
                    }
                )
        (s_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # 5. Save Data Audit JSON, chart, and Markdown report
    rep_path.mkdir(parents=True, exist_ok=True)
    audit_summary = {
        "source_mode": mode,
        "seed": seed,
        "class_names": classes_cfg["class_list"],
        "splits": split_stats,
        "cleaning_stats": dict(audit_counters),
        "class_distribution_total": {c: int(class_dist_total[c]) for c in classes_cfg["class_list"]},
        "class_distribution_by_split": {
            sp: {c: int(class_dist_by_split[sp][c]) for c in classes_cfg["class_list"]}
            for sp in ("train", "val", "test")
        },
        "box_size_distribution": dict(size_dist_total),
        "timeofday_distribution": dict(tod_dist),
        "weather_distribution": dict(weather_dist),
    }
    (rep_path / "data_audit.json").write_text(
        json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    generate_audit_charts(audit_summary, rep_path / "figures" / "dataset_distribution.png")
    write_data_audit_markdown(audit_summary, rep_path / "data_audit_report.md")

    print(
        f"[Prepare] Done! Splits -> train={split_stats['train']['images']}, "
        f"val={split_stats['val']['images']}, test={split_stats['test']['images']} | "
        f"kept_boxes={audit_counters['kept_boxes_total']:,}"
    )
    return audit_summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and audit BDD100K subset in YOLO format.")
    parser.add_argument("--raw-dir", type=str, default=str(PROJECT_ROOT / "data" / "raw"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "bdd100k_yolo"))
    parser.add_argument("--reports-dir", type=str, default=str(PROJECT_ROOT / "reports"))
    parser.add_argument("--samples-dir", type=str, default=str(PROJECT_ROOT / "sample_images"))
    parser.add_argument("--mode", choices=["bdd100k_json", "team_yolo"], default="bdd100k_json")
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    prepare_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        reports_dir=args.reports_dir,
        samples_dir=args.samples_dir,
        mode=args.mode,
        max_train=args.max_train,
        max_val=args.max_val,
        max_test=args.max_test,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
