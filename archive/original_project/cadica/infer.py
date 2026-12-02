"""Offline new-video inference: image-only selector -> detector, WITHOUT GT."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from .runtime import (FrameFeatures, FramePolicy, budget_count, detector_backbone_features, device_of,
                      greedy_selection, json_write, load_detector, policy_input, sha256)
from .run import new_directory
from torchvision.transforms.functional import to_tensor


@torch.no_grad()
def infer(args):
    checkpoint = torch.load(args.selector, map_location="cpu", weights_only=True)
    if sha256(args.detector) != checkpoint["detector_sha256"]:
        raise ValueError("Use the same frozen detector as selector training")
    device = device_of(args.device)
    detector, _ = load_detector(args.detector, device, checkpoint["manifest_sha256"])
    feature_source = checkpoint.get("feature_source", "imagenet")
    extractor = None
    if feature_source in ("imagenet", "cadica_supervised"):
        extractor = FrameFeatures(pretrained=False).eval().to(device)
        extractor.load_state_dict(checkpoint["feature_state_dict"])
    policy = FramePolicy(checkpoint["hidden"], checkpoint.get("feature_dim", 512)).eval().to(device)
    policy.load_state_dict(checkpoint["state_dict"])
    indexed = []
    for path in args.frames.glob("*"):
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        match = re.search(r"(\d+)$", path.stem)
        if not match:
            raise ValueError(f"Filename must end in its original numeric frame ID: {path}")
        indexed.append((int(match[1]), path))
    indexed.sort()
    ids = [i for i, _ in indexed]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Supply one video's images, with unique numeric frame IDs")
    out = new_directory(args.out)
    feature_batches = []
    for i in range(0, len(indexed), args.batch_size):
        paths = [p for _, p in indexed[i:i + args.batch_size]]
        if extractor is not None:
            feature_batches.append(extractor(extractor.batch(paths, device)))
        else:
            images = []
            for path in paths:
                with Image.open(path) as source:
                    images.append(to_tensor(source.convert("RGB")).to(device))
            feature_batches.append(detector_backbone_features(detector, images))
    features = torch.cat(feature_batches)
    x = policy_input(features, ids, checkpoint["mean"].to(device), checkpoint["std"].to(device))
    selected = greedy_selection(policy(x), budget_count(len(ids), checkpoint["budget"])).cpu().tolist()
    rows = []
    for (frame_id, path), keep in zip(indexed, selected):
        if not keep:
            continue
        with Image.open(path) as source:
            im = source.convert("RGB")
        prediction = detector([to_tensor(im).to(device)])[0]
        valid = prediction["scores"] >= checkpoint["score_threshold"]
        boxes = prediction["boxes"][valid].cpu().tolist()
        scores = prediction["scores"][valid].cpu().tolist()
        draw = ImageDraw.Draw(im)
        for box, score in zip(boxes, scores):
            draw.rectangle(box, outline="red", width=2)
            draw.text((box[0], max(0, box[1] - 12)), f"lesion {score:.2f}", fill="red")
        im.save(out / f"{path.stem}_detected.png")
        rows.append({"frame_id": frame_id, "input": str(path.resolve()), "boxes_xyxy": boxes,
                     "scores": scores, "width": im.width, "height": im.height})
    json_write(out / "predictions.json", {
        "selector_sha256": sha256(args.selector), "detector_sha256": sha256(args.detector),
        "gt_used": False, "candidate_count": len(ids), "selected_count": len(rows),
        "training_annotation_scope": checkpoint["annotation_scope"],
        "warning": "Full-video inference is unvalidated: selector training used annotated candidates only.",
        "frames": rows,
    })
    print(f"Selected {len(rows)}/{len(ids)} frames; predictions saved in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    infer(args)


if __name__ == "__main__":
    main()
