"""SignBridge AI — Dataset Split & Manifest Generator.

Maps downloaded raw video clips in datasets/raw/ to their official train,
validation, and test partitions, validates class balance, and generates
the central experiment manifest: datasets/metadata/manifest.csv.

If a sign class lacks official validation samples in the published
include_val.txt split file, a stratified fraction (default 15%) is moved
from train into val, keeping the official test set 100% untouched.

Usage:
    python src/data/splits.py --config configs/pilot25.yaml
    python src/data/splits.py --raw-dir datasets/raw --splits-dir datasets/splits --out datasets/metadata/manifest.csv
"""

import argparse
import csv
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

VIDEO_EXTS = {".mov", ".mp4", ".avi", ".mkv"}
VIDEO_PATH_REGEX = re.compile(r".+?\.(?:mov|mp4|avi|mkv)", re.IGNORECASE)


def normalize_path(path: str) -> str:
    """Normalize path keys for case-, slash- and separator-insensitive matching."""
    parts = str(path).replace("\\", "/").replace("_", " ").split("/")
    return "/".join(" ".join(p.lower().split()) for p in parts if p.strip())


def load_config_signs(config_path: Path) -> List[Dict]:
    """Extract signs list from YAML or CSV configuration."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    signs = []
    if config_path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            for idx, s in enumerate(cfg.get("signs", [])):
                signs.append({
                    "class_id": s.get("id", idx),
                    "label": s["label"],
                    "gloss": s.get("gloss", s["label"].upper()),
                    "category": s.get("category", s["include"].split("/")[0]),
                    "include_path": s["include"],
                })
        except ImportError:
            # Fallback regex parser for YAML
            content = config_path.read_text(encoding="utf-8")
            pattern = re.compile(
                r'-\s*\{.*?label:\s*["\']?([^"\',]+)["\']?.*?gloss:\s*["\']?([^"\',]+)["\']?.*?category:\s*["\']?([^"\',]+)["\']?.*?include:\s*["\']?([^"\'}]+)["\']?.*?\}'
            )
            for idx, m in enumerate(pattern.finditer(content)):
                label, gloss, category, inc_path = m.groups()
                signs.append({
                    "class_id": idx,
                    "label": label.strip(),
                    "gloss": gloss.strip(),
                    "category": category.strip(),
                    "include_path": inc_path.strip(),
                })
    elif config_path.suffix.lower() == ".csv":
        with open(config_path, "r", encoding="utf-8") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                signs.append({
                    "class_id": int(row.get("class_id", idx)),
                    "label": row["gloss"],
                    "gloss": row["gloss"],
                    "category": row["category"],
                    "include_path": row["dataset_source"].replace("INCLUDE/", ""),
                })
    return signs


def load_official_splits(splits_dir: Path, split_prefix: str = "include") -> Dict[str, str]:
    """Parse official AI4Bharat train/val/test split files into a normalized path -> split dictionary."""
    splits_map = {}
    for split_type in ("train", "val", "test"):
        split_file = splits_dir / f"{split_prefix}_{split_type}.txt"
        if not split_file.exists():
            continue
        try:
            content = split_file.read_text(encoding="utf-8")
            for line in content.splitlines():
                line = line.strip()
                if not line:
                    continue
                # Some official split lines have concatenated paths without newlines
                for match in VIDEO_PATH_REGEX.findall(line):
                    norm = normalize_path(match)
                    splits_map[norm] = split_type
        except Exception as e:
            print(f"[Warning] Error parsing {split_file.name}: {e}")
    return splits_map


def scan_raw_videos(raw_dir: Path) -> List[Path]:
    """Scan directory recursively for video files."""
    if not raw_dir.exists():
        return []
    videos = []
    for root, _, files in os.walk(raw_dir):
        for f in files:
            if Path(f).suffix.lower() in VIDEO_EXTS:
                videos.append(Path(root) / f)
    return sorted(videos)


def match_video_to_class(video_path: Path, raw_dir: Path, signs: List[Dict]) -> Optional[Dict]:
    """Determine which sign class a video belongs to based on relative directory path."""
    rel = video_path.relative_to(raw_dir).as_posix()
    norm_rel = normalize_path(rel)
    for s in signs:
        norm_inc = normalize_path(s["include_path"])
        if norm_inc in norm_rel:
            return s
    return None


def generate_manifest(
    config_path: Path,
    raw_dir: Path,
    splits_dir: Path,
    out_manifest: Path,
    val_from_train_ratio: float = 0.15,
    seed: int = 42,
) -> List[Dict]:
    """Build central experiment manifest mapping videos to classes and splits."""
    random.seed(seed)
    signs = load_config_signs(config_path)
    if not signs:
        raise ValueError(f"No sign classes found in {config_path}")

    # Load official split assignments
    official_splits = load_official_splits(splits_dir)
    print(f"Loaded {len(official_splits)} entries from official split lists.")

    # Find raw video files
    video_files = scan_raw_videos(raw_dir)
    print(f"Found {len(video_files)} video files in {raw_dir}")

    # Map each video to its sign class
    matched_records = []
    by_class_and_split = defaultdict(lambda: defaultdict(list))

    for v in video_files:
        sign_info = match_video_to_class(v, raw_dir, signs)
        if not sign_info:
            continue

        rel_path = v.relative_to(raw_dir).as_posix()
        norm_rel = normalize_path(rel_path)

        # Look up split from official lists
        split = official_splits.get(norm_rel)
        if not split:
            # Fallback matching by sub-path
            for norm_key, s_type in official_splits.items():
                if norm_rel.endswith(norm_key) or norm_key.endswith(norm_rel):
                    split = s_type
                    break
        split = split or "train"  # Default to train if unlisted

        record = {
            "file": rel_path,
            "class_id": sign_info["class_id"],
            "label": sign_info["label"],
            "gloss": sign_info["gloss"],
            "category": sign_info["category"],
            "split": split,
            "full_path": str(v),
        }
        matched_records.append(record)
        by_class_and_split[sign_info["gloss"]][split].append(record)

    # Stratified validation adjustment: ensure every class has validation samples
    reassigned_count = 0
    for gloss, splits in by_class_and_split.items():
        val_samples = splits["val"]
        train_samples = splits["train"]
        if len(val_samples) == 0 and len(train_samples) >= 3:
            # Move stratified percentage of train samples to val
            k = max(1, int(len(train_samples) * val_from_train_ratio))
            # Deterministic shuffle using seed
            train_copy = list(train_samples)
            random.shuffle(train_copy)
            chosen_for_val = train_copy[:k]
            for r in chosen_for_val:
                r["split"] = "val"
                splits["train"].remove(r)
                splits["val"].append(r)
                reassigned_count += 1

    if reassigned_count > 0:
        print(f"[Split Balancing] Reassigned {reassigned_count} training clips to validation for classes lacking official val entries.")

    # Save manifest CSV
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest_fields = ["file", "class_id", "label", "gloss", "category", "split"]
    with open(out_manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_fields)
        writer.writeheader()
        for r in matched_records:
            writer.writerow({k: r[k] for k in manifest_fields})

    print(f"\nManifest successfully written -> {out_manifest}")
    print(f"Total entries: {len(matched_records)}")

    # Print summary split distribution
    split_counts = defaultdict(int)
    for r in matched_records:
        split_counts[r["split"]] += 1
    for s_name in ("train", "val", "test"):
        print(f"  {s_name.upper():5s}: {split_counts[s_name]} samples ({split_counts[s_name]/max(1, len(matched_records)):.1%})")

    return matched_records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/pilot25.yaml", help="Path to config YAML or CSV")
    parser.add_argument("--raw-dir", default="datasets/raw", help="Path to downloaded videos")
    parser.add_argument("--splits-dir", default="datasets/splits", help="Path to split text files")
    parser.add_argument("--out", default="datasets/metadata/manifest.csv", help="Output manifest CSV path")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Train-to-val ratio if val samples are missing")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic split assignment")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent.parent

    def resolve(p_str: str) -> Path:
        p = Path(p_str)
        if p.is_absolute():
            return p
        if (Path.cwd() / p).exists():
            return (Path.cwd() / p).resolve()
        return (project_root / p).resolve()

    config_path = resolve(args.config)
    raw_dir = resolve(args.raw_dir)
    splits_dir = resolve(args.splits_dir)
    out_manifest = resolve(args.out)

    generate_manifest(
        config_path=config_path,
        raw_dir=raw_dir,
        splits_dir=splits_dir,
        out_manifest=out_manifest,
        val_from_train_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
