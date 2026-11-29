"""Download selected BDD100K shards from Hugging Face (no API key required).

Uses `ChaymaeRami/BDD100kSubset`, where each shard contains 1,000 dashcam images
and matching original BDD100K JSON annotations (including weather/scene/timeofday).
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Iterable, List, Optional

from src.utils.config_loader import PROJECT_ROOT, load_train_config


def download_bdd100k_shards(
    output_dir: Path | str,
    repo_id: str = "ChaymaeRami/BDD100kSubset",
    train_shards: Iterable[str] = ("shard_000", "shard_001"),
    val_shards: Iterable[str] = ("shard_000",),
    max_workers: int = 8,
) -> Path:
    """Download only the specified train/val shards (~300 MB instead of 11.7 GB)."""
    from huggingface_hub import snapshot_download

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    allow_patterns: List[str] = []
    for shard in train_shards:
        allow_patterns.append(f"data/images_100k/100k/train/{shard}/*")
        allow_patterns.append(f"data/labels/100k/train/{shard}/*")
    for shard in val_shards:
        allow_patterns.append(f"data/images_100k/100k/val/{shard}/*")
        allow_patterns.append(f"data/labels/100k/val/{shard}/*")

    print(f"[Download] Repo: {repo_id}")
    print(f"[Download] Train shards: {list(train_shards)} | Val shards: {list(val_shards)}")
    print(f"[Download] Destination: {out_path.resolve()}")

    local_dir = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(out_path),
        allow_patterns=allow_patterns,
        max_workers=max_workers,
    )
    print(f"[Download] Completed -> {local_dir}")
    return Path(local_dir)


def fetch_quick_demo_samples(
    output_dir: Path | str,
    repo_id: str = "ChaymaeRami/BDD100kSubset",
    num_day: int = 3,
    num_night: int = 3,
) -> List[Path]:
    """Fetch a few real BDD100K val images (daytime & nighttime) directly via HTTPS.

    Useful for populating `sample_images/` immediately without downloading full shards.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    api_url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main/data/labels/100k/val/shard_000"
    with urllib.request.urlopen(api_url, timeout=20) as resp:
        entries = json.loads(resp.read().decode("utf-8"))

    picked_day: List[tuple[str, str]] = []
    picked_night: List[tuple[str, str]] = []

    for item in entries[:80]:
        if len(picked_day) >= num_day and len(picked_night) >= num_night:
            break
        lbl_rel = item["path"]
        lbl_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{lbl_rel}"
        try:
            with urllib.request.urlopen(lbl_url, timeout=15) as r:
                meta = json.loads(r.read().decode("utf-8"))
        except Exception:
            continue

        tod = meta.get("attributes", {}).get("timeofday", "unknown")
        objects = meta.get("frames", [{}])[0].get("objects", [])
        box_count = sum(1 for o in objects if "box2d" in o)
        if box_count < 6:
            continue

        stem = Path(lbl_rel).stem
        img_rel = f"data/images_100k/100k/val/shard_000/{stem}.jpg"
        if tod == "daytime" and len(picked_day) < num_day:
            picked_day.append((stem, img_rel))
        elif tod in ("night", "dawn/dusk") and len(picked_night) < num_night:
            picked_night.append((stem, img_rel))

    saved: List[Path] = []
    manifest = []
    for tag, group in [("day", picked_day), ("night", picked_night)]:
        for idx, (stem, img_rel) in enumerate(group, start=1):
            dst = out_path / f"bdd100k_{tag}_{idx:02d}_{stem[:8]}.jpg"
            img_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{img_rel}"
            urllib.request.urlretrieve(img_url, dst)
            saved.append(dst)
            manifest.append({"file": dst.name, "timeofday": tag, "source_id": stem})

    (out_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Samples] Saved {len(saved)} real BDD100K sample images to {out_path}")
    return saved


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    train_cfg = load_train_config()
    ds_cfg = train_cfg["dataset"]
    parser = argparse.ArgumentParser(description="Download BDD100K subset shards from Hugging Face.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "raw"),
        help="Destination directory for raw BDD100K shards.",
    )
    parser.add_argument("--repo-id", type=str, default=ds_cfg["hf_repo_id"])
    parser.add_argument("--train-shards", nargs="+", default=ds_cfg["train_shards"])
    parser.add_argument("--val-shards", nargs="+", default=ds_cfg["val_shards"])
    parser.add_argument(
        "--samples-only",
        action="store_true",
        help="Only download 6 curated demo images into sample_images/.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.samples_only:
        fetch_quick_demo_samples(PROJECT_ROOT / "sample_images", repo_id=args.repo_id)
        return
    download_bdd100k_shards(
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        train_shards=args.train_shards,
        val_shards=args.val_shards,
    )


if __name__ == "__main__":
    main()
