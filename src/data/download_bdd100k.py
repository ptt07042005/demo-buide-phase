"""Download exact-count BDD100K subset from Hugging Face without Chrome progress-bar spam.

Uses `ChaymaeRami/BDD100kSubset`, where each shard holds 1,000 dashcam images and
matching original BDD100K JSON annotations (including weather/scene/timeofday).
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

from src.utils.config_loader import PROJECT_ROOT, load_train_config


def _list_hf_shard_stems(repo_id: str, split: str, shard: str) -> List[str]:
    """List sorted file stems in one HF label shard using a single lightweight API call."""
    api_url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main/data/labels/100k/{split}/{shard}"
    with urllib.request.urlopen(api_url, timeout=30) as resp:
        entries = json.loads(resp.read().decode("utf-8"))
    stems = [Path(e["path"]).stem for e in entries if e["path"].endswith(".json")]
    stems.sort()
    return stems


def _download_one_file(url: str, dst: Path, retries: int = 3) -> bool:
    """Download a single file with skip-if-exists and light retries."""
    if dst.exists() and dst.stat().st_size > 0:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, dst)
            return True
        except Exception:
            if attempt == retries - 1:
                return False
    return False


def download_bdd100k_exact(
    output_dir: Path | str,
    repo_id: str = "ChaymaeRami/BDD100kSubset",
    max_train: int = 700,
    max_val: int = 300,
    train_shards: Iterable[str] = ("shard_000", "shard_001"),
    val_shards: Iterable[str] = ("shard_000",),
    max_workers: int = 8,
) -> Path:
    """Download ONLY the exact number of (jpg, json) pairs needed — fast & zero tqdm spam."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plan: List[Tuple[str, str, str, str]] = []  # (split, shard, stem, ext)

    def _collect_split(split: str, shards: Iterable[str], limit: int) -> int:
        picked = 0
        for shard in shards:
            if picked >= limit:
                break
            stems = _list_hf_shard_stems(repo_id, split, shard)
            need = min(len(stems), limit - picked)
            for stem in stems[:need]:
                plan.append((split, shard, stem, "jpg"))
                plan.append((split, shard, stem, "json"))
            picked += need
        return picked

    n_train = _collect_split("train", train_shards, max_train)
    n_val = _collect_split("val", val_shards, max_val)
    total_files = len(plan)
    print(
        f"[Download] Repo: {repo_id} | Target: {n_train} train + {n_val} val images "
        f"({total_files} files total, workers={max_workers})",
        flush=True,
    )

    base_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main"
    tasks: List[Tuple[str, Path]] = []
    for split, shard, stem, ext in plan:
        if ext == "jpg":
            rel = f"data/images_100k/100k/{split}/{shard}/{stem}.jpg"
        else:
            rel = f"data/labels/100k/{split}/{shard}/{stem}.json"
        tasks.append((f"{base_url}/{rel}", out_path / rel))

    done = 0
    failed = 0
    report_step = max(100, total_files // 10)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_one_file, url, dst) for url, dst in tasks]
        for fut in as_completed(futures):
            ok = fut.result()
            done += 1
            if not ok:
                failed += 1
            if done % report_step == 0 or done == total_files:
                pct = done / total_files * 100.0
                print(f"[Download] Progress: {done}/{total_files} files ({pct:.0f}%) | failed={failed}", flush=True)

    print(f"[Download] Completed -> {out_path.resolve()} (failed={failed})", flush=True)
    return out_path


def fetch_quick_demo_samples(
    output_dir: Path | str,
    repo_id: str = "ChaymaeRami/BDD100kSubset",
    num_day: int = 3,
    num_night: int = 3,
) -> List[Path]:
    """Fetch a few real BDD100K val images (daytime & nighttime) directly via HTTPS."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    stems = _list_hf_shard_stems(repo_id, "val", "shard_000")
    picked_day: List[Tuple[str, str]] = []
    picked_night: List[Tuple[str, str]] = []

    for stem in stems[:80]:
        if len(picked_day) >= num_day and len(picked_night) >= num_night:
            break
        lbl_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/data/labels/100k/val/shard_000/{stem}.json"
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
    parser = argparse.ArgumentParser(description="Download exact-count BDD100K subset from Hugging Face.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "raw"),
        help="Destination directory for raw BDD100K images & JSONs.",
    )
    parser.add_argument("--repo-id", type=str, default=ds_cfg["hf_repo_id"])
    parser.add_argument("--max-train", type=int, default=750, help="Exact number of train images to download.")
    parser.add_argument("--max-val", type=int, default=320, help="Exact number of val+test pool images to download.")
    parser.add_argument("--train-shards", nargs="+", default=ds_cfg["train_shards"])
    parser.add_argument("--val-shards", nargs="+", default=ds_cfg["val_shards"])
    parser.add_argument("--workers", type=int, default=8)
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
    download_bdd100k_exact(
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        max_train=args.max_train,
        max_val=args.max_val,
        train_shards=args.train_shards,
        val_shards=args.val_shards,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
