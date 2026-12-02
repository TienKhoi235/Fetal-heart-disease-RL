"""Frozen detector -> cached bbox/GT feedback -> RL selector. See README.md."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .runtime import (
    DetectorDataset, FrameFeatures, FramePolicy, budget_count, collate,
    detector_backbone_features,
    detector_model, detector_validation, detector_validation_sweep, device_of, evaluate_policy,
    greedy_selection, image_tensor, json_write, load_detector, load_manifest,
    policy_input, prediction_stats, reward_for, sample_selection, seed_all,
    serializable_stats, sha256, verified_frames,
)


def new_directory(path):
    path.mkdir(parents=True, exist_ok=False)
    return path


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_detector(args):
    manifest = load_manifest(args.manifest)
    manifest_hash = sha256(args.manifest)
    device = device_of(args.device)
    datasets = {s: DetectorDataset(manifest, s, augment=s == "train" and args.augment)
                for s in ("train", "val")}
    if not any(f["boxes"] for f in datasets["train"].frames):
        raise ValueError("Training split has no positive boxes")
    use_amp = args.amp and device.type == "cuda"
    sampler = None
    if args.patient_balanced:
        patient_counts = Counter(datasets["train"].patient_ids)
        weights = [1.0 / patient_counts[p] for p in datasets["train"].patient_ids]
        generator = torch.Generator().manual_seed(args.seed)
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=args.batch_size,
                            shuffle=sampler is None, sampler=sampler, num_workers=args.workers,
                            collate_fn=collate, pin_memory=use_amp),
        "val": DataLoader(datasets["val"], batch_size=args.batch_size, shuffle=False,
                          num_workers=args.workers, collate_fn=collate, pin_memory=use_amp),
    }
    out = new_directory(args.out)
    model = detector_model(pretrained=True, image_size=args.image_size,
                           small_anchors=args.small_anchors).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(parameters, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                           eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, best, best_epoch = [], -float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        losses = []
        for batch_index, (images, targets) in enumerate(loaders["train"], 1):
            images = [im.to(device, non_blocking=use_amp) for im in images]
            targets = [{k: v.to(device, non_blocking=use_amp) for k, v in t.items()} for t in targets]
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = sum(model(images, targets).values())
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite detector loss")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            if batch_index % args.log_every == 0 or batch_index == len(loaders["train"]):
                print(json.dumps({"epoch": epoch, "train_batch": batch_index,
                                  "train_batches": len(loaders["train"]),
                                  "running_loss": float(np.mean(losses[-args.log_every:]))}), flush=True)
        if args.threshold_sweep:
            thresholds = np.linspace(args.sweep_min, args.sweep_max, args.sweep_steps)
            validation = detector_validation_sweep(model, loaders["val"], device, thresholds,
                                                   args.iou_threshold, use_amp)
        else:
            validation = detector_validation(model, loaders["val"], device,
                                             args.score_threshold, args.iou_threshold, use_amp)
            validation["score_threshold"] = args.score_threshold
            validation["ap50"] = None
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation": validation,
               "learning_rate": optimizer.param_groups[0]["lr"],
               "epoch_seconds": time.perf_counter() - epoch_started,
               "peak_allocated_mib": (torch.cuda.max_memory_allocated(device) / 2**20
                                      if device.type == "cuda" else None)}
        history.append(row)
        print(json.dumps(row), flush=True)
        score = validation[args.selection_metric]
        if score is None:
            raise ValueError(f"Selection metric {args.selection_metric} was not computed")
        if score > best:
            best, best_epoch = score, epoch
            torch.save({"state_dict": cpu_state(model), "manifest_sha256": manifest_hash,
                        "image_size": args.image_size, "epoch": epoch,
                        "score_threshold": validation["score_threshold"],
                        "iou_threshold": args.iou_threshold,
                        "validation": validation, "seed": args.seed,
                        "mixed_precision": use_amp,
                        "small_anchors": args.small_anchors,
                        "augmentation": args.augment,
                        "patient_balanced": args.patient_balanced,
                        "optimizer": args.optimizer,
                        "selection_metric": args.selection_metric,
                        "task": manifest["detection_task"], "selection_split": "val"}, out / "detector.pt")
        scheduler.step()
        if args.patience and epoch - best_epoch >= args.patience:
            print(json.dumps({"early_stopping": True, "epoch": epoch,
                              "best_epoch": best_epoch, "best_score": best}), flush=True)
            break
    json_write(out / "history.json", history)


@torch.no_grad()
def cache_feedback(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    manifest = load_manifest(args.manifest)
    manifest_hash = sha256(args.manifest)
    device = device_of(args.device)
    model, checkpoint = load_detector(args.detector, device, manifest_hash)
    feature_source = getattr(args, "feature_source", "imagenet")
    extractor = (FrameFeatures(pretrained=True).eval().to(device)
                 if feature_source == "imagenet" else None)
    if getattr(args, "encoder", None):
        if feature_source != "imagenet":
            raise ValueError("A fine-tuned encoder cannot be combined with detector feature source")
        encoder_checkpoint = torch.load(args.encoder, map_location="cpu", weights_only=True)
        if encoder_checkpoint["manifest_sha256"] != manifest_hash:
            raise ValueError("Frame encoder was trained with a different manifest")
        extractor.load_state_dict(encoder_checkpoint["feature_state_dict"])
        feature_source = "cadica_supervised"
    videos, skipped = [], []
    use_amp = getattr(args, "amp", True) and device.type == "cuda"
    for video in manifest["videos"]:
        frames = verified_frames(video)
        if not frames:
            skipped.append(video["video_id"])
            continue
        features, stats = [], []
        for start in range(0, len(frames), args.batch_size):
            batch = frames[start:start + args.batch_size]
            paths = [Path(manifest["root"]) / f["path"] for f in batch]
            images = [image_tensor(manifest["root"], f).to(device) for f in batch]
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                if extractor is not None:
                    batch_features = extractor(extractor.batch(paths, device))
                else:
                    batch_features = detector_backbone_features(model, images)
                features.append(batch_features.float().cpu())
                predictions = model(images)
            for frame, prediction in zip(batch, predictions):
                s = prediction_stats(prediction, [b["xyxy"] for b in frame["boxes"]],
                                     checkpoint["score_threshold"], checkpoint["iou_threshold"])
                stats.append(serializable_stats(s))
        videos.append({"patient_id": video["patient_id"], "video_id": video["video_id"],
                       "split": video["split"], "frame_ids": [f["frame_id"] for f in frames],
                       "paths": [f["path"] for f in frames], "features": torch.cat(features),
                       "annotation_statuses": [f["annotation_status"] for f in frames], "stats": stats})
        print(f"Cached {video['video_id']}: {len(frames)} verified frames", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    feature_dim = videos[0]["features"].shape[1] if videos else None
    torch.save({"schema_version": 1, "manifest_sha256": manifest_hash,
                "detector_sha256": sha256(args.detector), "frozen_detector": True,
                "feature_source": feature_source, "feature_dim": feature_dim,
                "feature_state_dict": cpu_state(extractor) if extractor is not None else {},
                "videos": videos,
                "skipped_unannotated_videos": skipped,
                "score_threshold": checkpoint["score_threshold"],
                "iou_threshold": checkpoint["iou_threshold"],
                "annotation_scope": "verified_candidates_only"}, args.out)


def load_cache(path):
    cache = torch.load(path, map_location="cpu", weights_only=True)
    if cache.get("schema_version") != 1 or cache.get("frozen_detector") is not True:
        raise ValueError("Require schema 1 frozen-detector cache")
    patient_splits = {}
    video_ids = set()
    for video in cache["videos"]:
        if video["video_id"] in video_ids:
            raise ValueError("Duplicate video in cache")
        video_ids.add(video["video_id"])
        previous = patient_splits.setdefault(video["patient_id"], video["split"])
        if previous != video["split"] or previous not in ("train", "val", "test"):
            raise ValueError("Patient leakage/invalid split in cache")
        n = len(video["frame_ids"])
        feature_dim = cache.get("feature_dim", 512)
        if not n or video["features"].shape != (n, feature_dim) or not torch.isfinite(video["features"]).all():
            raise ValueError("Invalid cached features")
        if video["frame_ids"] != sorted(set(video["frame_ids"])):
            raise ValueError("Frame IDs must be unique, in original temporal order")
        reward_for(video, np.ones(n, dtype=bool))  # Validate all annotation/statistic contracts.
    return cache


def selector_update(policy, optimizer, video, mean, std, budget, device, episodes,
                    normalize_advantage=False, entropy_weight=0.0, supervised_weight=0.0,
                    rl_weight=1.0):
    """REINFORCE with an action-independent greedy self-critical baseline."""
    x = policy_input(video["features"].to(device), video["frame_ids"], mean, std)
    logits = policy(x)
    k = budget_count(len(logits), budget)
    if k == len(logits):
        return None  # Only one possible subset: there is nothing to learn.
    baseline = reward_for(video, greedy_selection(logits.detach(), k).cpu().numpy())["reward"]
    log_probabilities, entropies, rewards = [], [], []
    for _ in range(episodes):
        selected, log_probability, entropy = sample_selection(logits, k, return_entropy=True)
        reward = reward_for(video, selected.cpu().numpy())["reward"]
        log_probabilities.append(log_probability)
        entropies.append(entropy)
        rewards.append(reward)
    advantages = logits.new_tensor(rewards) - baseline
    advantage_scale = advantages.std(unbiased=False).clamp_min(0.01) if normalize_advantage else 1.0
    policy_loss = -(advantages.detach() / advantage_scale * torch.stack(log_probabilities)).mean()
    entropy = torch.stack(entropies).mean()
    labels = logits.new_tensor([1.0 if status == "positive" else 0.0
                                for status in video["annotation_statuses"]])
    supervised_loss = F.binary_cross_entropy_with_logits(logits, labels)
    loss = rl_weight * policy_loss - entropy_weight * entropy + supervised_weight * supervised_loss
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite selector loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
    optimizer.step()
    return {"loss": float(loss.detach()), "policy_loss": float(policy_loss.detach()),
            "supervised_loss": float(supervised_loss.detach()), "entropy": float(entropy.detach()),
            "advantage_scale": float(advantage_scale), "sample_reward": float(np.mean(rewards))}


def train_selector(args):
    cache = load_cache(args.cache)
    training = [v for v in cache["videos"] if v["split"] == "train"]
    validation = [v for v in cache["videos"] if v["split"] == "val"]
    if not training or not validation:
        raise ValueError("Need nonempty train and validation videos")
    if not any(budget_count(len(v["frame_ids"]), args.budget) < len(v["frame_ids"]) for v in training):
        raise ValueError("No training video offers a choice at this budget")
    for name, subset in (("train", training), ("val", validation)):
        if not any(s["ground_truth_count"] for v in subset for s in v["stats"]):
            raise ValueError(f"No GT lesion boxes in {name}")
    out = new_directory(args.out)
    device = device_of(args.device)
    features = torch.cat([v["features"] for v in training])
    mean, std = features.mean(0).to(device), features.std(0, unbiased=False).clamp_min(1e-6).to(device)
    feature_dim = cache.get("feature_dim", 512)
    policy = FramePolicy(args.hidden, feature_dim).to(device)
    if getattr(args, "init_selector", None):
        initial = torch.load(args.init_selector, map_location="cpu", weights_only=True)
        if initial.get("cache_sha256") != sha256(args.cache) or initial.get("hidden") != args.hidden:
            raise ValueError("Initial selector is incompatible with this cache/hidden size")
        policy.load_state_dict(initial["state_dict"])
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr)
    cache_hash = sha256(args.cache)
    history, best, best_epoch = [], -float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        random.shuffle(training)
        policy.train()
        updates = [selector_update(policy, optimizer, v, mean, std, args.budget, device, args.episodes,
                                   normalize_advantage=getattr(args, "normalize_advantage", False),
                                   entropy_weight=getattr(args, "entropy_weight", 0.0),
                                   supervised_weight=getattr(args, "supervised_weight", 0.0),
                                   rl_weight=getattr(args, "rl_weight", 1.0))
                   for v in training]
        updates = [u for u in updates if u is not None]
        result = evaluate_policy(policy, validation, mean, std, args.budget, device)
        row = {"epoch": epoch, "train_loss": float(np.mean([u["loss"] for u in updates])),
               "train_policy_loss": float(np.mean([u["policy_loss"] for u in updates])),
               "train_supervised_loss": float(np.mean([u["supervised_loss"] for u in updates])),
               "train_entropy": float(np.mean([u["entropy"] for u in updates])),
               "train_sample_reward": float(np.mean([u["sample_reward"] for u in updates])),
               "validation": result["aggregate"]}
        history.append(row)
        print(json.dumps(row), flush=True)
        if result["aggregate"]["mean_video_reward"] > best:
            best, best_epoch = result["aggregate"]["mean_video_reward"], epoch
            torch.save({"state_dict": cpu_state(policy), "mean": mean.cpu(), "std": std.cpu(),
                        "hidden": args.hidden, "budget": args.budget, "epoch": epoch,
                        "feature_dim": feature_dim,
                        "feature_source": cache.get("feature_source", "imagenet"),
                        "feature_state_dict": cache["feature_state_dict"], "cache_sha256": cache_hash,
                        "manifest_sha256": cache["manifest_sha256"],
                        "detector_sha256": cache["detector_sha256"],
                         "score_threshold": cache["score_threshold"],
                        "normalize_advantage": getattr(args, "normalize_advantage", False),
                        "entropy_weight": getattr(args, "entropy_weight", 0.0),
                        "supervised_weight": getattr(args, "supervised_weight", 0.0),
                        "rl_weight": getattr(args, "rl_weight", 1.0),
                        "init_selector_sha256": (sha256(args.init_selector)
                                                  if getattr(args, "init_selector", None) else None),
                        "validation": result["aggregate"], "selection_split": "val", "seed": args.seed,
                        "annotation_scope": cache["annotation_scope"]}, out / "selector.pt")
        patience = getattr(args, "patience", 0)
        if patience and epoch - best_epoch >= patience:
            print(json.dumps({"early_stopping": True, "epoch": epoch,
                              "best_epoch": best_epoch, "best_reward": best}), flush=True)
            break
    json_write(out / "history.json", history)


def evaluate(args):
    cache = load_cache(args.cache)
    checkpoint = torch.load(args.selector, map_location="cpu", weights_only=True)
    if checkpoint["cache_sha256"] != sha256(args.cache):
        raise ValueError("Selector/cache mismatch")
    device = device_of(args.device)
    policy = FramePolicy(checkpoint["hidden"], checkpoint.get("feature_dim", 512)).to(device)
    policy.load_state_dict(checkpoint["state_dict"])
    videos = [v for v in cache["videos"] if v["split"] == "test"]
    common = (policy, videos, checkpoint["mean"].to(device), checkpoint["std"].to(device),
              checkpoint["budget"], device)
    results = {name: evaluate_policy(*common, baseline=baseline)
               for name, baseline in (("rl", None), ("uniform", "uniform"), ("all_frames_diagnostic", "all"))}
    results["random_seeds"] = [evaluate_policy(*common, baseline="random", seed=args.seed + i)
                               for i in range(args.random_seeds)]
    results["protocol"] = {"split": "test", "annotation_scope": cache["annotation_scope"],
                           "selector_sha256": sha256(args.selector), "cache_sha256": sha256(args.cache),
                           "budget": checkpoint["budget"], "random_seed_start": args.seed,
                           "warning": "Not full-video or unique-anatomical-lesion recall; not AP or runtime."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_write(args.out, results)
    print(json.dumps({k: v["aggregate"] for k, v in results.items() if isinstance(v, dict) and "aggregate" in v}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train-detector", "cache", "train-selector", "evaluate"):
        sub = commands.add_parser(name)
        sub.add_argument("--out", required=True, type=Path)
        sub.add_argument("--device", default="auto")
        sub.add_argument("--seed", type=int, default=42)
        if name in ("train-detector", "cache"):
            sub.add_argument("--manifest", required=True, type=Path)
            sub.add_argument("--batch-size", type=int, default=2)
        if name == "cache":
            sub.add_argument("--detector", required=True, type=Path)
            sub.add_argument("--feature-source", choices=("imagenet", "detector"), default="imagenet")
            sub.add_argument("--encoder", type=Path)
        if name in ("train-detector", "cache"):
            sub.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
        if name in ("train-selector", "evaluate"):
            sub.add_argument("--cache", required=True, type=Path)
        if name in ("train-detector", "train-selector"):
            sub.add_argument("--epochs", type=int, default=10 if name == "train-detector" else 50)
            sub.add_argument("--lr", type=float, default=1e-4)
        if name == "train-detector":
            sub.add_argument("--workers", type=int, default=0)
            sub.add_argument("--image-size", type=int, default=512)
            sub.add_argument("--score-threshold", type=float, default=0.25)
            sub.add_argument("--iou-threshold", type=float, default=0.5)
            sub.add_argument("--log-every", type=int, default=100)
            sub.add_argument("--augment", action=argparse.BooleanOptionalAction, default=False)
            sub.add_argument("--patient-balanced", action=argparse.BooleanOptionalAction, default=False)
            sub.add_argument("--small-anchors", action=argparse.BooleanOptionalAction, default=False)
            sub.add_argument("--threshold-sweep", action=argparse.BooleanOptionalAction, default=False)
            sub.add_argument("--sweep-min", type=float, default=0.05)
            sub.add_argument("--sweep-max", type=float, default=0.75)
            sub.add_argument("--sweep-steps", type=int, default=15)
            sub.add_argument("--selection-metric", choices=("f1", "ap50"), default="f1")
            sub.add_argument("--optimizer", choices=("adamw", "sgd"), default="adamw")
            sub.add_argument("--patience", type=int, default=0)
        if name == "train-selector":
            sub.add_argument("--budget", type=float, default=0.15)
            sub.add_argument("--hidden", type=int, default=128)
            sub.add_argument("--episodes", type=int, default=8)
            sub.add_argument("--normalize-advantage", action=argparse.BooleanOptionalAction, default=False)
            sub.add_argument("--entropy-weight", type=float, default=0.0)
            sub.add_argument("--supervised-weight", type=float, default=0.0)
            sub.add_argument("--rl-weight", type=float, default=1.0)
            sub.add_argument("--init-selector", type=Path)
            sub.add_argument("--patience", type=int, default=0)
        if name == "evaluate":
            sub.add_argument("--selector", required=True, type=Path)
            sub.add_argument("--random-seeds", type=int, default=10)
    args = parser.parse_args()
    for key in ("epochs", "batch_size", "episodes", "hidden", "image_size", "random_seeds", "lr",
                "log_every", "sweep_steps"):
        if hasattr(args, key) and getattr(args, key) <= 0:
            parser.error(f"{key} must be positive")
    if hasattr(args, "budget") and not 0 < args.budget <= 1:
        parser.error("budget must be in (0, 1]")
    if hasattr(args, "workers") and args.workers < 0:
        parser.error("workers cannot be negative")
    if hasattr(args, "score_threshold") and not 0 <= args.score_threshold <= 1:
        parser.error("score-threshold must be in [0, 1]")
    if hasattr(args, "iou_threshold") and not 0 < args.iou_threshold <= 1:
        parser.error("iou-threshold must be in (0, 1]")
    seed_all(args.seed)
    {"train-detector": train_detector, "cache": cache_feedback,
     "train-selector": train_selector, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
