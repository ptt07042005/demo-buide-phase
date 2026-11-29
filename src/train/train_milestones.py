"""Train & export M0 (Zero-shot COCO), M1 (Baseline FT), and M2 (Pilot FT) milestones.

Supports two presets:
- `fast`: Optimized for quick MVP demo on free Google Colab T4 (~10-15 min total,
  M1: 15 epochs @ 640px, M2: 25 epochs @ 768px).
- `full`: Full benchmark config from `configs/train_config.yaml` (~35-45 min on T4).
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("TQDM_DISABLE", "0")

from src.utils.config_loader import PROJECT_ROOT, load_train_config

FAST_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "m1_baseline_ft": {"epochs": 15, "imgsz": 640, "batch": 16},
    "m2_pilot_ft": {"epochs": 25, "imgsz": 768, "batch": 12, "close_mosaic": 5},
}


def _sync_backup(src_dir: Path, backup_root: Optional[Path], sub_name: str) -> None:
    if backup_root is None or not src_dir.exists():
        return
    dst = backup_root / sub_name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, dst, dirs_exist_ok=True)
    print(f"[Backup] Synced {src_dir} -> {dst}", flush=True)


def _verify_device(device: str) -> str:
    """Fail fast with a clear Vietnamese message if GPU was requested but not enabled."""
    if device.lower() == "cpu":
        return "cpu"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CHƯA BẬT GPU! Google Colab hiện đang chạy bằng CPU (sẽ rất chậm/đơ máy).\n"
            "Hãy vào menu: Runtime -> Change runtime type -> chọn T4 GPU -> bấm Save rồi chạy lại!"
        )
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[Device] CUDA GPU ready: {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)
    return device


def export_pt_to_onnx(pt_path: Path, dst_onnx_path: Path, imgsz: int) -> Path:
    """Export an Ultralytics .pt model to static-shape ONNX (opset=12, simplified)."""
    from ultralytics import YOLO

    dst_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(pt_path))
    exported = model.export(
        format="onnx",
        imgsz=int(imgsz),
        simplify=True,
        opset=12,
        dynamic=False,
    )
    exported_path = Path(str(exported))
    if not exported_path.exists():
        exported_path = pt_path.with_suffix(".onnx")
    if not exported_path.exists():
        raise FileNotFoundError(f"Expected ONNX export not found for {pt_path}")

    if exported_path.resolve() != dst_onnx_path.resolve():
        shutil.copy2(exported_path, dst_onnx_path)
    print(f"[Export] ONNX saved -> {dst_onnx_path} ({dst_onnx_path.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
    return dst_onnx_path


def run_milestone(
    milestone_id: str,
    mcfg: Dict[str, Any],
    data_yaml: Path,
    weights_dir: Path,
    reports_dir: Path,
    runs_dir: Path,
    seed: int,
    device: str = "0",
    workers: int = 2,
    profile: str = "fast",
    epochs_override: Optional[int] = None,
    skip_existing: bool = False,
    backup_dir: Optional[Path] = None,
) -> None:
    """Execute one milestone (export-only for M0, train + export for M1 & M2)."""
    from ultralytics import YOLO

    eff_cfg = dict(mcfg)
    eff_kwargs = dict(mcfg.get("train_kwargs") or {})
    if profile == "fast" and milestone_id in FAST_OVERRIDES:
        for k, v in FAST_OVERRIDES[milestone_id].items():
            if k in ("epochs", "imgsz", "batch"):
                eff_cfg[k] = v
            else:
                eff_kwargs[k] = v

    pt_dir = weights_dir / "pt"
    onnx_dir = weights_dir / "onnx"
    fig_dir = reports_dir / "figures"
    pt_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    dst_pt = pt_dir / eff_cfg["pt_filename"]
    dst_onnx = onnx_dir / eff_cfg["onnx_filename"]
    imgsz = int(eff_cfg["imgsz"])

    if skip_existing and dst_pt.exists() and dst_onnx.exists():
        print(f"[Skip] {eff_cfg['name']} already has {dst_pt.name} and {dst_onnx.name}.", flush=True)
        return

    print("=" * 72, flush=True)
    print(f"[Milestone] Starting {eff_cfg['name']} (profile={profile}, imgsz={imgsz})", flush=True)
    print("=" * 72, flush=True)

    if bool(eff_cfg.get("is_coco_model", False)):
        base_name = eff_cfg["base_weights"]
        model = YOLO(base_name)
        src_pt = Path(model.ckpt_path) if getattr(model, "ckpt_path", None) else Path(base_name)
        shutil.copy2(src_pt, dst_pt)
        export_pt_to_onnx(dst_pt, dst_onnx, imgsz=imgsz)
        _sync_backup(weights_dir, backup_dir, "weights")
        return

    epochs = int(epochs_override) if epochs_override is not None else int(eff_cfg["epochs"])
    model = YOLO(eff_cfg["base_weights"])

    train_args: Dict[str, Any] = {
        "data": str(data_yaml.resolve()),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": int(eff_cfg.get("batch", 16)),
        "lr0": float(eff_cfg.get("lr0", 0.01)),
        "optimizer": str(eff_cfg.get("optimizer", "auto")),
        "patience": int(eff_cfg.get("patience", 15)),
        "seed": seed,
        "deterministic": True,
        "amp": True,
        "cache": False,
        "device": device,
        "workers": workers,
        "project": str(runs_dir.resolve()),
        "name": milestone_id,
        "exist_ok": True,
        "plots": True,
        "save": True,
        "verbose": False,
    }
    for optional_key in ("lrf", "weight_decay", "warmup_epochs", "cos_lr"):
        if optional_key in eff_cfg:
            train_args[optional_key] = eff_cfg[optional_key]
    for k, v in eff_kwargs.items():
        train_args[k] = v

    results = model.train(**train_args)
    save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else (runs_dir / milestone_id)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training completed without saved weights in {save_dir}")

    shutil.copy2(best_pt, dst_pt)
    print(f"[Train] Saved best PyTorch weights -> {dst_pt}", flush=True)

    results_png = save_dir / "results.png"
    if results_png.exists():
        shutil.copy2(results_png, fig_dir / f"training_curves_{milestone_id}.png")
    results_csv = save_dir / "results.csv"
    if results_csv.exists():
        shutil.copy2(results_csv, reports_dir / f"training_log_{milestone_id}.csv")

    export_pt_to_onnx(dst_pt, dst_onnx, imgsz=imgsz)

    _sync_backup(weights_dir, backup_dir, "weights")
    _sync_backup(reports_dir, backup_dir, "reports")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & export M0/M1/M2 YOLO milestones.")
    parser.add_argument(
        "--data-yaml",
        type=str,
        default=str(PROJECT_ROOT / "data" / "processed" / "bdd100k_yolo" / "data.yaml"),
    )
    parser.add_argument("--weights-dir", type=str, default=str(PROJECT_ROOT / "weights"))
    parser.add_argument("--reports-dir", type=str, default=str(PROJECT_ROOT / "reports"))
    parser.add_argument("--runs-dir", type=str, default=str(PROJECT_ROOT / "runs" / "detect"))
    parser.add_argument(
        "--milestones",
        nargs="+",
        default=["m0_zeroshot", "m1_baseline_ft", "m2_pilot_ft"],
        choices=["m0_zeroshot", "m1_baseline_ft", "m2_pilot_ft"],
    )
    parser.add_argument("--profile", choices=["fast", "full"], default="fast", help="'fast' (~10-15 min on T4) or 'full' (~35-45 min).")
    parser.add_argument("--device", type=str, default="0", help="CUDA device ('0') or 'cpu'.")
    parser.add_argument("--workers", type=int, default=2, help="Dataloader workers (2 is safest on Colab).")
    parser.add_argument("--epochs-override", type=int, default=None, help="Optional epoch count override.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip milestones that already have exported weights.")
    parser.add_argument("--backup-dir", type=str, default=None, help="Optional Google Drive path for live backup.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    train_cfg = load_train_config()
    seed = int(train_cfg["project"]["seed"])
    backup_path = Path(args.backup_dir) if args.backup_dir else None
    device = _verify_device(args.device)

    for mid in args.milestones:
        run_milestone(
            milestone_id=mid,
            mcfg=train_cfg["milestones"][mid],
            data_yaml=Path(args.data_yaml),
            weights_dir=Path(args.weights_dir),
            reports_dir=Path(args.reports_dir),
            runs_dir=Path(args.runs_dir),
            seed=seed,
            device=device,
            workers=args.workers,
            profile=args.profile,
            epochs_override=args.epochs_override,
            skip_existing=args.skip_existing,
            backup_dir=backup_path,
        )


if __name__ == "__main__":
    main()
