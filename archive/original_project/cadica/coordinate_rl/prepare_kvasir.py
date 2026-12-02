"""Prepare a small, video-grouped Kvasir-Capsule coordinate-search pilot.

Requires the official metadata.csv and the 14 class tar.gz archives. The
source downloads are read-only; only selected images are copied to --out.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import tarfile
from collections import defaultdict
from pathlib import Path

from PIL import Image


POSITIVE_CLASSES = {
    "Angiectasia": "angiectasia",
    "Blood - fresh": "blood_fresh",
    "Blood - hematin": "blood_hematin",
    "Erosion": "erosion",
    "Erythema": "erythema",
    "Foreign Body": "foreign_body",
    "Lymphangiectasia": "lymphangiectasia",
    "Polyp": "polyp",
    "Ulcer": "ulcer",
}
NEGATIVE_CLASS = "Normal clean mucosa"
ARCHIVE_NAMES = {**POSITIVE_CLASSES, NEGATIVE_CLASS: "normal_clean_mucosa"}


def candidate_records(metadata):
    grouped = defaultdict(list)
    with Path(metadata).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter=";"):
            label = row["finding_class"]
            if label not in ARCHIVE_NAMES:
                continue
            grouped[row["filename"]].append(row)
    invalid_boxes = 0
    candidates = []
    for filename, rows in grouped.items():
        if len({r["video_id"] for r in rows}) != 1 or len({r["finding_class"] for r in rows}) != 1:
            raise ValueError(f"Conflicting metadata for {filename}")
        label = rows[0]["finding_class"]
        positive = label in POSITIVE_CLASSES
        boxes = []
        for row in rows:
            if not positive:
                if row["x1"]:
                    raise ValueError(f"Normal frame has a box: {filename}")
                continue
            if not all(row[f"{axis}{i}"] for axis in "xy" for i in range(1, 5)):
                boxes = []
                break
            x = [float(row[f"x{i}"]) for i in range(1, 5)]
            y = [float(row[f"y{i}"]) for i in range(1, 5)]
            box = [min(x), min(y), max(x), max(y)]
            # The local images are 336x336. Out-of-range source annotations
            # are excluded rather than silently clipped or reinterpreted.
            if not (0 <= box[0] < box[2] <= 336 and 0 <= box[1] < box[3] <= 336):
                invalid_boxes += 1
                boxes = []
                break
            boxes.append({"xyxy": box, "category": label, "label": 1})
        if positive and not boxes:
            continue
        candidates.append({"filename": filename, "video_id": rows[0]["video_id"],
                           "frame_id": int(rows[0]["frame_number"]),
                           "finding_class": label,
                           "archive": ARCHIVE_NAMES[label],
                           "annotation_status": "positive" if positive else "negative",
                           "boxes": boxes})
    return candidates, invalid_boxes


def choose_video_splits(candidates, seed):
    status = defaultdict(set)
    for row in candidates:
        status[row["video_id"]].add(row["annotation_status"])
    eligible = sorted(k for k, v in status.items() if v == {"positive", "negative"})
    if len(eligible) < 9:
        raise ValueError("Need at least 9 videos with both pathology and normal frames")
    rng = random.Random(seed)
    rng.shuffle(eligible)
    return {video: ("test" if index < 3 else "val" if index < 6 else "train")
            for index, video in enumerate(eligible)}


def sample_split(candidates, video_splits, split, count, seed):
    rng = random.Random(seed)
    chosen = []
    for status in ("positive", "negative"):
        by_video = defaultdict(list)
        for row in candidates:
            if (video_splits.get(row["video_id"]) == split and
                    row["annotation_status"] == status):
                by_video[row["video_id"]].append(row)
        for items in by_video.values():
            rng.shuffle(items)
        videos = sorted(by_video)
        rng.shuffle(videos)
        goal = count // 2
        while goal and videos:
            remaining = []
            for video in videos:
                if by_video[video] and goal:
                    chosen.append(by_video[video].pop())
                    goal -= 1
                if by_video[video]:
                    remaining.append(video)
            videos = remaining
        if goal:
            raise ValueError(f"Insufficient {status} frames for {split}: short {goal}")
    rng.shuffle(chosen)
    return chosen


def prepare(args):
    if args.out.exists():
        raise FileExistsError(f"Output exists: {args.out}")
    if any(n < 2 or n % 2 for n in (args.train_frames, args.val_frames, args.test_frames)):
        raise ValueError("Frame counts must be positive even numbers")
    candidates, invalid_boxes = candidate_records(args.metadata)
    video_splits = choose_video_splits(candidates, args.seed)
    chosen = {split: sample_split(candidates, video_splits, split, count, args.seed + i)
              for i, (split, count) in enumerate((
                  ("train", args.train_frames), ("val", args.val_frames),
                  ("test", args.test_frames)))}
    all_rows = [row for rows in chosen.values() for row in rows]
    needed = defaultdict(set)
    for row in all_rows:
        needed[row["archive"]].add(row["filename"])
    args.out.mkdir(parents=True)
    dimensions = {}
    for archive, filenames in needed.items():
        path = args.archives / f"{archive}.tar.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
        with tarfile.open(path, "r:gz") as stream:
            members = {Path(m.name).name: m for m in stream if m.isfile()
                       and Path(m.name).name in filenames}
            missing = filenames - members.keys()
            if missing:
                raise FileNotFoundError(f"Missing {len(missing)} images in {path}: {sorted(missing)[:2]}")
            target_dir = args.out / "images" / archive
            target_dir.mkdir(parents=True, exist_ok=True)
            for filename, member in members.items():
                data = stream.extractfile(member).read()
                with Image.open(io.BytesIO(data)) as image:
                    dimensions[(archive, filename)] = image.size
                (target_dir / filename).write_bytes(data)
    videos = []
    for split, rows in chosen.items():
        by_video = defaultdict(list)
        for row in rows:
            width, height = dimensions[(row["archive"], row["filename"])]
            if any(b["xyxy"][2] > width or b["xyxy"][3] > height for b in row["boxes"]):
                raise ValueError(f"Box exceeds image: {row['filename']}")
            by_video[row["video_id"]].append({
                "frame_id": row["frame_id"],
                "path": str(Path("images") / row["archive"] / row["filename"]),
                "width": width, "height": height,
                "annotation_status": row["annotation_status"],
                "finding_class": row["finding_class"],
                "boxes": row["boxes"],
            })
        for video_id, frames in by_video.items():
            videos.append({"group_id": video_id, "split": split, "frames": frames})
    manifest = {"schema_version": 1, "dataset": "Kvasir-Capsule",
                "split_unit": "video", "root": str(args.out.resolve()),
                "metadata_sha256": hashlib.sha256(args.metadata.read_bytes()).hexdigest(),
                "excluded_invalid_boxes": invalid_boxes,
                "group_splits": video_splits, "videos": videos,
                "scope": "pathology with valid bbox vs normal clean mucosa; source video grouped"}
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(args.out / "manifest.json"),
                      "videos_by_split": {s: sum(v == s for v in video_splits.values())
                                          for s in ("train", "val", "test")},
                      "frames_by_split": {s: len(rows) for s, rows in chosen.items()},
                      "excluded_invalid_boxes": invalid_boxes}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-frames", type=int, default=600)
    parser.add_argument("--val-frames", type=int, default=80)
    parser.add_argument("--test-frames", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
