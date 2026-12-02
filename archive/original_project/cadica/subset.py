"""Create a deterministic small, patient-grouped manifest from a locked manifest."""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
from pathlib import Path

from .data import CLASSES
from .runtime import load_manifest, sha256


FEATURES = ("videos", "positive", "negative", "boxes") + CLASSES


def patient_vector(videos):
    result = {name: 0 for name in FEATURES}
    result["videos"] = len(videos)
    for video in videos:
        for frame in video["frames"]:
            if frame["annotation_status"] not in ("positive", "negative"):
                continue
            result[frame["annotation_status"]] += 1
            result["boxes"] += len(frame["boxes"])
            for box in frame["boxes"]:
                result[box["category"]] += 1
    return result


def select_patients(groups, count, seed=42, trials=20_000):
    """Choose a representative subset within one pre-locked split."""
    patients = sorted(groups)
    if count < 1 or count > len(patients):
        raise ValueError("Invalid patient count for split")
    vectors = {p: patient_vector(groups[p]) for p in patients}
    total = {name: sum(v[name] for v in vectors.values()) for name in FEATURES}
    target = count / len(patients)
    best = None
    rng = random.Random(seed)
    candidates = ({tuple(rng.sample(patients, count)) for _ in range(trials)}
                  if len(patients) > 16 else
                  set(itertools.combinations(patients, count)))
    for chosen in candidates:
        chosen = tuple(sorted(chosen))
        values = {name: sum(vectors[p][name] for p in chosen) for name in FEATURES}
        missing = sum(values[name] == 0 for name in ("positive", "negative"))
        # Prefer category coverage, then similarity to this split's annotation distribution.
        missing_categories = sum(values[name] == 0 and total[name] > 0 for name in CLASSES)
        score = sum(((values[name] / max(total[name], 1)) - target) ** 2 for name in FEATURES)
        candidate = (missing, missing_categories, score, chosen, values)
        if best is None or candidate[:4] < best[:4]:
            best = candidate
    if best[0]:
        raise ValueError("Small subset cannot contain both positive and negative annotations")
    return list(best[3]), {"missing_categories": best[1], "objective": best[2],
                           "feature_totals": best[4]}


def create_subset(manifest, counts):
    groups = {split: {} for split in counts}
    for video in manifest["videos"]:
        if video["split"] in groups:
            groups[video["split"]].setdefault(video["patient_id"], []).append(video)
    chosen, diagnostics = {}, {}
    for split, count in counts.items():
        chosen[split], diagnostics[split] = select_patients(groups[split], count,
                                                            seed=manifest["seed"] + len(split))
    keep = {p for values in chosen.values() for p in values}
    videos = []
    for source in manifest["videos"]:
        if source["patient_id"] not in keep:
            continue
        video = copy.deepcopy(source)
        video["frames"] = [f for f in video["frames"]
                           if f["annotation_status"] in ("positive", "negative")]
        if video["frames"]:
            videos.append(video)
    output = {key: copy.deepcopy(value) for key, value in manifest.items()
              if key not in ("videos", "counts", "patient_splits", "split_strategy")}
    output["patient_splits"] = {p: split for split, patients in chosen.items() for p in patients}
    output["split_strategy"] = {"method": "representative_subset_within_locked_parent_splits",
                                "parent_seed": manifest["seed"], "patients": chosen,
                                "diagnostics": diagnostics}
    output["counts"] = {split: {name: 0 for name in
                                ("patients", "videos", "positive", "negative", "unknown", "boxes")}
                        for split in counts}
    for split, patients in chosen.items():
        output["counts"][split]["patients"] = len(patients)
    for video in videos:
        count = output["counts"][video["split"]]
        count["videos"] += 1
        for frame in video["frames"]:
            count[frame["annotation_status"]] += 1
            count["boxes"] += len(frame["boxes"])
    output["videos"] = videos
    output["subset"] = {"purpose": "temporary_small_pilot", "annotated_frames_only": True,
                        "parent_manifest_sha256": manifest.pop("_source_sha256"),
                        "requested_patient_counts": counts}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-patients", type=int, default=8)
    parser.add_argument("--val-patients", type=int, default=2)
    parser.add_argument("--test-patients", type=int, default=2)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    manifest["_source_sha256"] = sha256(args.manifest)
    counts = {"train": args.train_patients, "val": args.val_patients,
              "test": args.test_patients}
    result = create_subset(manifest, counts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({"patients": result["split_strategy"]["patients"],
                      "counts": result["counts"]}, indent=2))


if __name__ == "__main__":
    main()
