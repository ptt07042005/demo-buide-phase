"""Model registry to discover trained/exported M0, M1, M2 weights cleanly."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from src.utils.config_loader import (
    PROJECT_ROOT,
    get_milestone_order,
    load_train_config,
)


@dataclass
class MilestoneModelInfo:
    milestone_id: str
    name: str
    short_name: str
    description: str
    imgsz: int
    is_coco_model: bool
    onnx_path: Path
    pt_path: Path
    onnx_exists: bool
    pt_exists: bool
    onnx_size_mb: float


def discover_milestone_models(
    weights_dir: Optional[Path | str] = None,
) -> List[MilestoneModelInfo]:
    """Return metadata & availability status for M0, M1, and M2 weights."""
    root = Path(weights_dir) if weights_dir else PROJECT_ROOT / "weights"
    train_cfg = load_train_config()
    milestones_cfg: Dict[str, dict] = train_cfg["milestones"]

    models: List[MilestoneModelInfo] = []
    for mid in get_milestone_order(train_cfg):
        mcfg = milestones_cfg[mid]
        onnx_path = root / "onnx" / mcfg["onnx_filename"]
        pt_path = root / "pt" / mcfg["pt_filename"]
        onnx_exists = onnx_path.exists() and onnx_path.stat().st_size > 0
        pt_exists = pt_path.exists() and pt_path.stat().st_size > 0
        size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2) if onnx_exists else 0.0

        models.append(
            MilestoneModelInfo(
                milestone_id=mid,
                name=mcfg["name"],
                short_name=mcfg["short_name"],
                description=mcfg["description"],
                imgsz=int(mcfg["imgsz"]),
                is_coco_model=bool(mcfg.get("is_coco_model", False)),
                onnx_path=onnx_path,
                pt_path=pt_path,
                onnx_exists=onnx_exists,
                pt_exists=pt_exists,
                onnx_size_mb=size_mb,
            )
        )
    return models
