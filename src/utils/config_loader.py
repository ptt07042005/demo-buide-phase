"""Configuration loader utilities for M32 BDD100K YOLO project."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"


def load_yaml(path: Path | str) -> Dict[str, Any]:
    """Load a YAML file using UTF-8 encoding."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_classes_config(path: Path | str | None = None) -> Dict[str, Any]:
    """Load canonical class taxonomy, aliases, COCO mapping, and colors."""
    cfg_path = Path(path) if path else CONFIGS_DIR / "classes.yaml"
    cfg = load_yaml(cfg_path)
    # Normalize integer keys in names and coco_to_bdd_id
    cfg["names"] = {int(k): str(v) for k, v in cfg.get("names", {}).items()}
    cfg["coco_to_bdd_id"] = {int(k): int(v) for k, v in cfg.get("coco_to_bdd_id", {}).items()}
    cfg["coco_shared_bdd_ids"] = [int(x) for x in cfg.get("coco_shared_bdd_ids", [])]
    cfg["name_to_id"] = {name: idx for idx, name in cfg["names"].items()}
    cfg["class_list"] = [cfg["names"][i] for i in sorted(cfg["names"].keys())]
    cfg["aliases"] = {str(k).strip().lower(): str(v).strip() for k, v in cfg.get("aliases", {}).items()}
    cfg["ignored_classes"] = {str(x).strip().lower() for x in cfg.get("ignored_classes", [])}
    return cfg


def load_train_config(path: Path | str | None = None) -> Dict[str, Any]:
    """Load experiment & milestone configuration."""
    cfg_path = Path(path) if path else CONFIGS_DIR / "train_config.yaml"
    return load_yaml(cfg_path)


def get_class_color(class_name: str, classes_cfg: Dict[str, Any]) -> Tuple[int, int, int]:
    """Return an RGB color tuple for a class name."""
    colors = classes_cfg.get("colors", {})
    rgb = colors.get(class_name, [245, 158, 11])
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def get_milestone_order(train_cfg: Dict[str, Any]) -> List[str]:
    """Return ordered milestone keys."""
    return ["m0_zeroshot", "m1_baseline_ft", "m2_pilot_ft"]
