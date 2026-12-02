"""RL contextual-bandit re-ranking of frozen detector coordinate proposals."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align

from cadica.reward import iou_matrix
from cadica.runtime import seed_all, sha256
from .hybrid_ppo import build_feature_cache, normalized_targets, prepared_features
from .run import load_experiment_manifest, selected_rows


class ProposalBandit(nn.Module):
    def __init__(self, input_dim, hidden=256):
        super().__init__()
        self.residual = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden),
                                      nn.ReLU(), nn.Dropout(0.20),
                                      nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))
        # Start exactly from detector confidence ordering. RL learns only a
        # residual correction, so an untrained policy cannot destroy top-1.
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, candidates):
        score = candidates[:, -2].clamp(1e-5, 1 - 1e-5)
        detector_prior = torch.logit(score)
        return detector_prior + 0.5 * torch.tanh(self.residual(candidates).squeeze(-1))


def candidate_features(item, device):
    boxes = item["candidate_boxes"]
    if not len(boxes):
        return None
    full, feature_map = prepared_features(item, device)
    height, width = feature_map.shape[-2:]
    scale = torch.tensor([width, height, width, height], device=device)
    coords = torch.as_tensor(boxes, device=device) * scale
    crops = roi_align(feature_map[None], [coords], output_size=(3, 3),
                      aligned=True).flatten(1)
    count = len(boxes)
    geometry = torch.as_tensor(
        np.c_[boxes, item["candidate_scores"],
              np.arange(count, dtype=np.float32) / max(count - 1, 1)],
        device=device, dtype=torch.float32)
    return torch.cat([full[None].expand(count, -1), crops, geometry], dim=1)


def prepare_rows(rows, cache, device):
    prepared = []
    for patient, frame in rows:
        item = cache[frame["path"]]
        features = candidate_features(item, device)
        targets = normalized_targets(frame)
        if features is None:
            overlaps = np.empty((0,), dtype=np.float32)
        else:
            overlaps = iou_matrix(item["candidate_boxes"], targets).max(1).astype(np.float32)
        prepared.append({"patient_id": patient, "frame": frame,
                         "features": None if features is None else features.cpu(),
                         "overlaps": torch.from_numpy(overlaps)})
    return prepared


def evaluate(model, rows, device, choose_top1=False):
    totals = {"frames": len(rows), "positive_frames": len(rows), "gt_boxes": 0,
              "tp": 0, "fp": 0, "fn": 0, "missing": 0, "iou_sum": 0.0}
    details = []
    if model is not None:
        model.eval()
    with torch.no_grad():
        for row in rows:
            totals["gt_boxes"] += len(row["frame"]["boxes"])
            if row["features"] is None:
                totals["missing"] += 1
                details.append({"frame_path": row["frame"]["path"], "choice": None,
                                "best_iou": 0.0})
                continue
            choice = 0 if choose_top1 else int(model(row["features"].to(device)).argmax())
            overlap = float(row["overlaps"][choice])
            hit = int(overlap >= 0.5)
            totals["tp"] += hit
            totals["fp"] += 1 - hit
            totals["iou_sum"] += overlap
            details.append({"frame_path": row["frame"]["path"], "choice": choice,
                            "best_iou": overlap})
    totals["fn"] = totals["gt_boxes"] - totals["tp"]
    totals["precision"] = totals["tp"] / max(totals["tp"] + totals["fp"], 1)
    totals["recall"] = totals["tp"] / max(totals["gt_boxes"], 1)
    totals["mean_positive_iou"] = totals.pop("iou_sum") / max(len(rows), 1)
    return totals, details


def train(args):
    started = time.time()
    if args.out.exists():
        raise FileExistsError(args.out)
    seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    manifest = load_experiment_manifest(args.manifest)
    root = manifest["root"]
    train_rows = selected_rows(manifest, "train", args.train_frames,
                               args.sampling_seed, True)
    val_rows = selected_rows(manifest, "val", args.val_frames,
                             args.sampling_seed + 1, True)
    test_rows = selected_rows(manifest, "test", args.test_frames,
                              args.sampling_seed + 2, True)
    cache = build_feature_cache(train_rows + val_rows + test_rows, root,
                                sha256(args.parent_manifest), args.detector, device,
                                args.proposal_threshold, args.feature_level, args.top_k)
    train_data = prepare_rows(train_rows, cache, device)
    val_data = prepare_rows(val_rows, cache, device)
    test_data = prepare_rows(test_rows, cache, device)
    train_data = [row for row in train_data if row["features"] is not None]
    baseline_val, _ = evaluate(None, val_data, device, choose_top1=True)
    baseline_test, _ = evaluate(None, test_data, device, choose_top1=True)
    oracle_val = sum(bool(len(row["overlaps"])) and float(row["overlaps"].max()) >= .5
                     for row in val_data)
    oracle_test = sum(bool(len(row["overlaps"])) and float(row["overlaps"].max()) >= .5
                      for row in test_data)
    print(json.dumps({"top1": {"val": baseline_val, "test": baseline_test},
                      "top_k_oracle_tp": {"val": oracle_val, "test": oracle_test}}), flush=True)
    input_dim = train_data[0]["features"].shape[1]
    model = ProposalBandit(input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    best_key = (baseline_val["tp"], baseline_val["mean_positive_iou"], -baseline_val["fp"])
    best_state = None
    best_stage = "top1"
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(1, args.bc_epochs + 1):
        order = torch.randperm(len(train_data), generator=generator).tolist()
        losses = []
        model.train()
        for index in order:
            row = train_data[index]
            features = row["features"].to(device)
            label = row["overlaps"].argmax().to(device)
            logits = model(features)
            loss = F.cross_entropy(logits[None], label[None])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        val, _ = evaluate(model, val_data, device)
        record = {"stage": "imitation", "epoch": epoch,
                  "loss": float(np.mean(losses)), "val": val}
        history.append(record)
        print(json.dumps(record), flush=True)
        key = (val["tp"], val["mean_positive_iou"], -val["fp"])
        if key > best_key:
            best_key, best_state, best_stage = key, copy.deepcopy(model.state_dict()), f"bc_{epoch}"
    if best_state is not None:
        model.load_state_dict(best_state)
    for epoch in range(1, args.rl_epochs + 1):
        model.train()
        order = torch.randperm(len(train_data), generator=generator).tolist()
        losses = []
        for index in order:
            row = train_data[index]
            features = row["features"].to(device)
            # Exact expected policy-gradient objective for the one-step bandit.
            logits = model(features)
            probabilities = logits.softmax(0)
            overlaps = row["overlaps"].to(device)
            rewards = overlaps + (overlaps >= 0.5).float()
            entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum()
            loss = -(probabilities * rewards).sum() - args.entropy_weight * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        val, _ = evaluate(model, val_data, device)
        record = {"stage": "bandit_rl", "epoch": epoch,
                  "loss": float(np.mean(losses)), "val": val}
        history.append(record)
        print(json.dumps(record), flush=True)
        key = (val["tp"], val["mean_positive_iou"], -val["fp"])
        if key > best_key:
            best_key, best_state, best_stage = key, copy.deepcopy(model.state_dict()), f"rl_{epoch}"
    if best_state is None:
        selected = "detector_top1"
        final_test, details = baseline_test, []
        final_val = baseline_val
    else:
        model.load_state_dict(best_state)
        selected = "rl_proposal_bandit"
        final_val, _ = evaluate(model, val_data, device)
        final_test, details = evaluate(model, test_data, device)
    args.out.mkdir(parents=True)
    metadata = {"architecture": "frozen_detector_topk_rl_bandit",
                "top_k": args.top_k, "selected_on_validation": selected,
                "best_stage": best_stage, "seed": args.seed,
                "training_minutes": round((time.time() - started) / 60, 2)}
    if best_state is not None:
        torch.save({"state_dict": best_state, "input_dim": input_dim,
                    "metadata": metadata}, args.out / "proposal_bandit.pt")
    report = {"metadata": metadata, "top1": {"val": baseline_val, "test": baseline_test},
              "top_k_oracle_tp": {"val": oracle_val, "test": oracle_test},
              "selected_validation": final_val, "selected_test": final_test,
              "history": history, "predictions": details}
    (args.out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"metadata": metadata, "selected_validation": final_val,
                      "selected_test": final_test}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--parent-manifest", required=True, type=Path)
    parser.add_argument("--detector", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--train-frames", type=int, default=600)
    parser.add_argument("--val-frames", type=int, default=120)
    parser.add_argument("--test-frames", type=int, default=40)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--bc-epochs", type=int, default=8)
    parser.add_argument("--rl-epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--entropy-weight", type=float, default=0.01)
    parser.add_argument("--proposal-threshold", type=float, default=0.0)
    parser.add_argument("--feature-level", default="2")
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if min(args.train_frames, args.val_frames, args.test_frames, args.top_k,
           args.bc_epochs, args.rl_epochs) < 1:
        parser.error("Counts must be positive")
    train(args)


if __name__ == "__main__":
    main()
