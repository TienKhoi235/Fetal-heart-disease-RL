"""Strict CADICA inventory; absent annotation is UNKNOWN, never background.

Run: python -m cadica.data --root PATH --out PATH/manifest.json
The output preserves original frame IDs, all boxes, and patient-level splits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

from PIL import Image

CLASSES = ("p0_20", "p20_50", "p50_70", "p70_90", "p90_98", "p99", "p100")
FRAME = re.compile(r"^(p\d+)_(v\d+)_(\d+)$", re.I)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tokens(path: Path) -> list[str]:
    return [s for s in re.split(r"[\s,;]+", path.read_text(encoding="utf-8-sig").strip()) if s]


def video_list(path: Path, patient: str) -> set[str]:
    result = set()
    if not path.exists():
        return result
    for token in tokens(path):
        token = token.strip("[]\"'")
        match = re.fullmatch(r"(?:(p\d+)_)?(v\d+)", token, re.I)
        if not match:
            raise ValueError(f"{path}: invalid video ID {token!r}")
        if match[1] and match[1].lower() != patient:
            raise ValueError(f"{path}: patient mismatch: {token}")
        result.add(match[2].lower())
    return result


def keyframes(path: Path, patient: str, video: str) -> set[int]:
    if not path.is_file():
        raise ValueError(f"Missing selectedFrames list: {path}")
    result = set()
    for token in tokens(path):
        stem = Path(token.strip("[]\"'")).stem
        if stem.isdigit():
            value = int(stem)
        else:
            match = FRAME.fullmatch(stem)
            if not match or (match[1].lower(), match[2].lower()) != (patient, video):
                raise ValueError(f"{path}: unsupported frame ID {token!r}")
            value = int(match[3])
        if value in result:
            raise ValueError(f"{path}: duplicate frame ID {value}")
        result.add(value)
    return result


def read_boxes(path: Path, width: int, height: int) -> list[dict]:
    """Accept documented x y w h class rows; keep native pixel coordinates."""
    result = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = [p for p in re.split(r"[\s,;]+", line.strip()) if p]
        if len(parts) != 5 or parts[-1] not in CLASSES:
            raise ValueError(f"{path}:{line_no}: expected x y w h category; got {line!r}")
        x, y, w, h = map(float, parts[:4])
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError(f"{path}:{line_no}: nonfinite or degenerate box")
        if x < 0 or y < 0 or x + w > width or y + h > height:
            raise ValueError(f"{path}:{line_no}: box outside {width}x{height}; inspect coordinate convention")
        result.append({"xyxy": [x, y, x + w, y + h], "category": parts[-1], "label": 1})
    return result


def patient_splits(patients: list[str], seed: int = 42) -> dict[str, str]:
    """Deterministic grouped 70/15/15 split, with at least one patient per set."""
    patients = sorted(set(patients))
    if len(patients) < 3:
        raise ValueError("At least three patients are required for train/val/test")
    random.Random(seed).shuffle(patients)
    ntest = max(1, round(len(patients) * 0.15))
    nval = max(1, round(len(patients) * 0.15))
    return {p: "test" if i < ntest else "val" if i < ntest + nval else "train"
            for i, p in enumerate(patients)}


def stratified_patient_splits(videos: list[dict], seed: int = 42,
                              trials: int = 20_000) -> tuple[dict[str, str], dict]:
    """Deterministic random search balancing annotation burden at patient level.

    Labels are allowed for split stratification, but model predictions are not.
    Every category represented by >=3 patients is required in every split.
    """
    patients = sorted({v["patient_id"] for v in videos})
    if len(patients) < 3:
        raise ValueError("At least three patients are required for train/val/test")
    ntest = max(1, round(len(patients) * 0.15))
    nval = max(1, round(len(patients) * 0.15))
    sizes = {"test": ntest, "val": nval, "train": len(patients) - ntest - nval}
    feature_names = ("videos", "positive", "negative", "unknown", "boxes") + CLASSES
    patient_vectors = {p: {name: 0 for name in feature_names} for p in patients}
    category_patients = {category: set() for category in CLASSES}
    for video in videos:
        vector = patient_vectors[video["patient_id"]]
        vector["videos"] += 1
        for frame in video["frames"]:
            vector[frame["annotation_status"]] += 1
            vector["boxes"] += len(frame["boxes"])
            for box in frame["boxes"]:
                vector[box["category"]] += 1
                category_patients[box["category"]].add(video["patient_id"])
    totals = {name: sum(v[name] for v in patient_vectors.values()) for name in feature_names}
    required = [category for category in CLASSES if len(category_patients[category]) >= 3]
    targets = {split: sizes[split] / len(patients) for split in sizes}
    rng, best = random.Random(seed), None
    for _ in range(trials):
        order = patients.copy()
        rng.shuffle(order)
        assignment = {p: "test" if i < ntest else "val" if i < ntest + nval else "train"
                      for i, p in enumerate(order)}
        split_totals = {s: {name: 0 for name in feature_names} for s in sizes}
        for patient, split in assignment.items():
            for name in feature_names:
                split_totals[split][name] += patient_vectors[patient][name]
        missing = sum(split_totals[split][category] == 0
                      for split in sizes for category in required)
        score = sum(((split_totals[split][name] / max(totals[name], 1)) - targets[split]) ** 2
                    for split in sizes for name in feature_names)
        candidate = (missing, score, tuple(assignment[p] for p in patients), assignment, split_totals)
        if best is None or candidate[:3] < best[:3]:
            best = candidate
    if best[0]:
        raise ValueError(f"Could not stratify all sufficiently represented categories; missing={best[0]}")
    metadata = {"method": "patient_grouped_deterministic_random_search",
                "trials": trials, "objective": best[1], "balanced_features": list(feature_names),
                "required_category_coverage": required, "split_totals": best[4]}
    return best[3], metadata


def inventory(root: Path, seed: int = 42) -> dict:
    root = root.resolve()
    selected = root if root.name == "selectedVideos" else root / "selectedVideos"
    if not selected.is_dir():
        raise ValueError(f"Not found: {selected}")
    videos, anomalies = [], []
    for pdir in sorted(selected.iterdir()):
        if not pdir.is_dir() or not re.fullmatch(r"p\d+", pdir.name):
            continue
        patient = pdir.name
        positive_videos = video_list(pdir / "lesionVideos.txt", patient)
        negative_videos = video_list(pdir / "nonlesionVideos.txt", patient)
        if positive_videos & negative_videos:
            raise ValueError(f"{patient}: contradictory lesion/nonlesion video lists")
        for vdir in sorted(pdir.iterdir()):
            if not vdir.is_dir() or not re.fullmatch(r"v\d+", vdir.name):
                continue
            video = vdir.name
            chosen = keyframes(vdir / f"{patient}_{video}_selectedFrames.txt", patient, video)
            frame_rows = []
            frame_ids = set()
            for image in sorted((vdir / "input").glob("*")):
                if image.suffix.lower() != ".png":
                    continue
                match = FRAME.fullmatch(image.stem)
                if not match or (match[1].lower(), match[2].lower()) != (patient, video):
                    if match:
                        canonical = selected / match[1].lower() / match[2].lower() / "input" / image.name
                        if canonical.is_file() and file_sha256(image) == file_sha256(canonical):
                            anomalies.append({"path": str(image.relative_to(root)),
                                              "reason": "exact_duplicate_outside_canonical_video",
                                              "canonical_path": str(canonical.relative_to(root)),
                                              "sha256": file_sha256(image)})
                            continue
                    raise ValueError(f"Unexpected image name without identical canonical copy: {image}")
                frame_id = int(match[3])
                if frame_id in frame_ids:
                    raise ValueError(f"Duplicate frame ID: {image}")
                frame_ids.add(frame_id)
                with Image.open(image) as im:
                    width, height = im.size
                gt_path = vdir / "groundtruth" / f"{image.stem}.txt"
                boxes = read_boxes(gt_path, width, height) if gt_path.is_file() else []
                if boxes:
                    if video in negative_videos:
                        raise ValueError(f"{image}: boxes contradict nonlesionVideos.txt")
                    status, source = "positive", "bbox_file"
                elif frame_id in chosen and video in negative_videos:
                    status, source = "negative", "selected_keyframe_and_nonlesion_video"
                else:
                    status, source = "unknown", "no_confirmed_frame_annotation"
                if frame_id in chosen and video in positive_videos and not boxes:
                    raise ValueError(f"{image}: selected frame in lesion video is missing positive GT; audit before use")
                frame_rows.append({"frame_id": frame_id, "path": str(image.relative_to(root)),
                                   "width": width, "height": height, "is_keyframe": frame_id in chosen,
                                   "annotation_status": status, "annotation_source": source, "boxes": boxes})
            if not frame_rows:
                raise ValueError(f"No PNG frames: {vdir / 'input'}")
            if chosen - frame_ids:
                raise ValueError(f"{vdir}: selected frame IDs absent from input: {sorted(chosen - frame_ids)}")
            videos.append({"patient_id": patient, "video_id": f"{patient}_{video}",
                           "frames": sorted(frame_rows, key=lambda f: f["frame_id"])})
    if not videos:
        raise ValueError("No CADICA videos found")
    splits, split_strategy = stratified_patient_splits(videos, seed)
    counts = {s: {k: 0 for k in ("patients", "videos", "positive", "negative", "unknown", "boxes")}
              for s in ("train", "val", "test")}
    for split in splits.values():
        counts[split]["patients"] += 1
    for v in videos:
        v["split"] = splits[v["patient_id"]]
        c = counts[v["split"]]
        c["videos"] += 1
        for f in v["frames"]:
            c[f["annotation_status"]] += 1
            c["boxes"] += len(f["boxes"])
    return {"schema_version": 1, "dataset": "CADICA", "root": str(root), "seed": seed,
            "split_unit": "patient", "bbox_format": "xyxy_pixels",
            "detection_task": "all_documented_stenosis_categories_as_one_lesion_class",
            "note": "Counts and annotation contract must be audited on the downloaded dataset version.",
            "patient_splits": splits, "split_strategy": split_strategy,
            "counts": counts, "anomalies": anomalies, "videos": videos}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = inventory(args.root, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    main()
