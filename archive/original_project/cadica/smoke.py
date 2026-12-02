"""Two real CADICA detector updates to verify CUDA/data/memory before a long run."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .runtime import detector_model, device_of, image_tensor, json_write, load_manifest, seed_all


def target(frame, device):
    boxes = torch.tensor([b["xyxy"] for b in frame["boxes"]], dtype=torch.float32,
                         device=device).reshape(-1, 4)
    return {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.long, device=device)}


def run(args):
    manifest = load_manifest(args.manifest)
    device = device_of(args.device)
    if device.type != "cuda":
        raise ValueError("This smoke command is specifically for the CUDA preflight")
    frames = [f for v in manifest["videos"] if v["split"] == "train" for f in v["frames"]]
    selected = [next(f for f in frames if f["annotation_status"] == status)
                for status in ("positive", "negative")]
    model = detector_model(pretrained=True, image_size=512).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    rows = []
    started = time.perf_counter()
    for frame in selected:
        model.train()
        image = image_tensor(manifest["root"], frame).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            losses = model([image], [target(frame, device)])
            loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite smoke loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0))
        scaler.step(optimizer)
        scaler.update()
        rows.append({"frame_path": frame["path"], "annotation_status": frame["annotation_status"],
                     "ground_truth_boxes": len(frame["boxes"]), "loss": float(loss.detach()),
                     "gradient_norm_before_clip": gradient_norm,
                     "loss_components": {k: float(v.detach()) for k, v in losses.items()}})
    result = {"status": "passed", "purpose": "preflight_only_not_accuracy",
              "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(device), "mixed_precision": "float16",
              "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
              "elapsed_seconds": time.perf_counter() - started, "updates": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_write(args.out, result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    seed_all(args.seed)
    run(args)


if __name__ == "__main__":
    main()
