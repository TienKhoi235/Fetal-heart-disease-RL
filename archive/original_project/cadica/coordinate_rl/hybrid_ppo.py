"""Continuous PPO box refinement initialized by a frozen Faster R-CNN proposal."""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align

from cadica.reward import iou_matrix
from cadica.runtime import image_tensor, load_detector, seed_all, sha256
from .run import evaluate_start_boxes, load_experiment_manifest, selected_rows


def apply_continuous_action(box, action, center_scale=0.20, size_scale=0.50):
    box = np.asarray(box, dtype=np.float32)
    action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
    center = (box[:2] + box[2:]) / 2 + center_scale * action[:2]
    size = (box[2:] - box[:2]) * np.exp(size_scale * action[2:])
    size = np.clip(size, 0.02, 1.0)
    center = np.clip(center, size / 2, 1 - size / 2)
    return np.r_[center - size / 2, center + size / 2].astype(np.float32)


def expert_residual_action(box, targets, center_scale=0.20, size_scale=0.50):
    targets = np.asarray(targets, dtype=np.float32).reshape(-1, 4)
    if not len(targets):
        return np.zeros(4, dtype=np.float32)
    overlaps = iou_matrix([box], targets).reshape(-1)
    target = targets[int(overlaps.argmax())]
    center = (box[:2] + box[2:]) / 2
    size = np.maximum(box[2:] - box[:2], 1e-4)
    target_center = (target[:2] + target[2:]) / 2
    target_size = np.maximum(target[2:] - target[:2], 1e-4)
    move = (target_center - center) / center_scale
    resize = np.log(target_size / size) / size_scale
    return np.clip(np.r_[move, resize], -1.0, 1.0).astype(np.float32)


class PPORefiner(nn.Module):
    def __init__(self, input_dim, hidden=256):
        super().__init__()
        self.trunk = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden),
                                   nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.actor = nn.Linear(hidden, 4)
        self.critic = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((4,), -1.2))

    def forward(self, states):
        features = self.trunk(states)
        mean = torch.tanh(self.actor(features))
        value = self.critic(features).squeeze(1)
        return mean, value

    def distribution(self, states):
        mean, value = self(states)
        std = self.log_std.exp().expand_as(mean)
        return torch.distributions.Normal(mean, std), value


@torch.no_grad()
def build_feature_cache(rows, root, manifest_hash, detector_path, device,
                        proposal_threshold=0.0, feature_level="2", top_k=1):
    model, _ = load_detector(detector_path, device, manifest_hash)
    cache = {}
    for _, frame in rows:
        if frame["path"] in cache:
            continue
        image = image_tensor(root, frame).to(device)
        original_sizes = [tuple(image.shape[-2:])]
        transformed, _ = model.transform([image], None)
        maps = model.backbone(transformed.tensors)
        if isinstance(maps, torch.Tensor):
            maps = {"0": maps}
        rpn_proposals, _ = model.rpn(transformed, maps, None)
        detections, _ = model.roi_heads(maps, rpn_proposals,
                                        transformed.image_sizes, None)
        detections = model.transform.postprocess(detections,
                                                 transformed.image_sizes,
                                                 original_sizes)
        detection = detections[0]
        proposal = None
        score = 0.0
        candidate_boxes = np.empty((0, 4), dtype=np.float32)
        candidate_scores = np.empty((0,), dtype=np.float32)
        if len(detection["boxes"]) and float(detection["scores"][0]) >= proposal_threshold:
            scale = np.asarray([frame["width"], frame["height"],
                                frame["width"], frame["height"]], dtype=np.float32)
            proposal = np.clip(detection["boxes"][0].cpu().numpy() / scale,
                               0.0, 1.0).astype(np.float32)
            score = float(detection["scores"][0])
            keep = detection["scores"] >= proposal_threshold
            candidate_boxes = np.clip(
                detection["boxes"][keep][:top_k].cpu().numpy() / scale,
                0.0, 1.0).astype(np.float32)
            candidate_scores = detection["scores"][keep][:top_k].cpu().numpy().astype(np.float32)
        level = feature_level if feature_level in maps else list(maps)[-1]
        full = torch.cat([F.adaptive_avg_pool2d(value, 1).flatten(1)
                          for value in maps.values()], dim=1)[0]
        cache[frame["path"]] = {
            "proposal": proposal, "score": score,
            "candidate_boxes": candidate_boxes, "candidate_scores": candidate_scores,
            "full": full.detach().cpu().half(),
            "map": maps[level][0].detach().cpu().half(),
        }
    return cache


def prepared_features(item, device):
    return item["full"].to(device).float(), item["map"].to(device).float()


def state_vector(full, feature_map, box, score, step, max_steps):
    height, width = feature_map.shape[-2:]
    scale = torch.tensor([width, height, width, height],
                         device=feature_map.device, dtype=torch.float32)
    roi_box = torch.as_tensor(box, device=feature_map.device) * scale
    crop = roi_align(feature_map[None], [roi_box[None]], output_size=(3, 3),
                     aligned=True).flatten()
    geometry = torch.as_tensor(np.r_[box, step / max_steps, score],
                               device=feature_map.device, dtype=torch.float32)
    return torch.cat([full, crop, geometry])


def normalized_targets(frame):
    scale = np.asarray([frame["width"], frame["height"],
                        frame["width"], frame["height"]], dtype=np.float32)
    return np.asarray([box["xyxy"] for box in frame["boxes"]],
                      dtype=np.float32).reshape(-1, 4) / scale


def best_iou(box, targets):
    return float(iou_matrix([box], targets).max()) if len(targets) else 0.0


def make_imitation_data(rows, cache, device, max_steps):
    states, actions = [], []
    for _, frame in rows:
        item = cache[frame["path"]]
        if item["proposal"] is None:
            continue
        full, feature_map = prepared_features(item, device)
        box = item["proposal"].copy()
        targets = normalized_targets(frame)
        for step in range(max_steps):
            states.append(state_vector(full, feature_map, box, item["score"],
                                       step, max_steps).cpu())
            action = expert_residual_action(box, targets)
            actions.append(torch.from_numpy(action))
            box = apply_continuous_action(box, action)
    return torch.stack(states), torch.stack(actions)


def evaluate(model, rows, cache, device, max_steps, action_gain=1.0):
    totals = {"frames": len(rows), "positive_frames": 0, "gt_boxes": 0,
              "tp": 0, "fp": 0, "fn": 0, "missing": 0,
              "iou_sum": 0.0}
    details = []
    model.eval()
    with torch.no_grad():
        for patient, frame in rows:
            targets = normalized_targets(frame)
            totals["positive_frames"] += int(len(targets) > 0)
            totals["gt_boxes"] += len(targets)
            item = cache[frame["path"]]
            if item["proposal"] is None:
                totals["missing"] += 1
                details.append({"patient_id": patient, "frame_path": frame["path"],
                                "pred_box": None, "best_iou": 0.0})
                continue
            full, feature_map = prepared_features(item, device)
            box = item["proposal"].copy()
            for step in range(max_steps):
                state = state_vector(full, feature_map, box, item["score"], step, max_steps)
                mean, _ = model(state[None])
                box = apply_continuous_action(box, action_gain * mean[0].cpu().numpy())
            overlap = best_iou(box, targets)
            hit = int(overlap >= 0.5)
            totals["tp"] += hit
            totals["fp"] += 1 - hit
            totals["iou_sum"] += overlap
            details.append({"patient_id": patient, "frame_path": frame["path"],
                            "pred_box": box.tolist(), "best_iou": overlap})
    totals["fn"] = totals["gt_boxes"] - totals["tp"]
    totals["precision"] = totals["tp"] / max(totals["tp"] + totals["fp"], 1)
    totals["recall"] = totals["tp"] / max(totals["gt_boxes"], 1)
    totals["mean_positive_iou"] = totals.pop("iou_sum") / max(totals["positive_frames"], 1)
    return totals, details


def select_inference_gain(model, rows, cache, device, max_steps, gains):
    candidates = []
    for gain in gains:
        metrics, _ = evaluate(model, rows, cache, device, max_steps, gain)
        candidates.append((float(gain), metrics))
    gain, metrics = max(candidates,
                        key=lambda item: (item[1]["tp"],
                                          item[1]["mean_positive_iou"],
                                          -item[1]["fp"]))
    return gain, metrics, candidates


def ppo_update(model, optimizer, batch, device, epochs=4, minibatch=64,
               clip_ratio=0.2, value_weight=0.5, entropy_weight=0.01):
    states = torch.stack([row[0] for row in batch]).to(device)
    raw_actions = torch.stack([row[1] for row in batch]).to(device)
    old_logp = torch.tensor([row[2] for row in batch], device=device)
    returns = torch.tensor([row[3] for row in batch], device=device)
    advantages = torch.tensor([row[4] for row in batch], device=device)
    advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(batch), device=device)
        for start in range(0, len(batch), minibatch):
            idx = order[start:start + minibatch]
            distribution, values = model.distribution(states[idx])
            logp = distribution.log_prob(raw_actions[idx]).sum(1)
            ratio = (logp - old_logp[idx]).exp()
            surrogate = torch.minimum(ratio * advantages[idx],
                                      ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantages[idx])
            actor_loss = -surrogate.mean()
            value_loss = F.mse_loss(values, returns[idx])
            entropy = distribution.entropy().sum(1).mean()
            loss = actor_loss + value_weight * value_loss - entropy_weight * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
    return float(np.mean(losses))


def train(args):
    started = time.time()
    if args.out.exists():
        raise FileExistsError(f"Output directory already exists: {args.out}")
    seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    manifest = load_experiment_manifest(args.manifest)
    root = manifest["root"]
    train_rows = selected_rows(manifest, "train", args.train_frames,
                               args.sampling_seed, positive_only=True)
    val_rows = selected_rows(manifest, "val", args.val_frames,
                             args.sampling_seed + 1, positive_only=True)
    test_rows = selected_rows(manifest, "test", args.test_frames,
                              args.sampling_seed + 2, positive_only=True)
    cache = build_feature_cache(train_rows + val_rows + test_rows, root,
                                sha256(args.parent_manifest), args.detector, device,
                                args.proposal_threshold, args.feature_level)
    proposals = {path: item["proposal"] for path, item in cache.items()}
    baseline = {"val": evaluate_start_boxes(val_rows, proposals),
                "test": evaluate_start_boxes(test_rows, proposals)}
    print(json.dumps({"proposal_baseline": baseline}), flush=True)
    usable_train = [row for row in train_rows
                    if cache[row[1]["path"]]["proposal"] is not None]
    if not usable_train:
        raise ValueError("No detector proposals in training data")
    imitation_states, imitation_actions = make_imitation_data(
        usable_train, cache, device, args.max_steps)
    model = PPORefiner(imitation_states.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    rng = random.Random(args.seed)
    inference_gains = [float(value) for value in args.inference_gains.split(",")]
    if not inference_gains or any(value < 0 or value > 1 for value in inference_gains):
        raise ValueError("Inference gains must be comma-separated values in [0, 1]")
    if 0.0 not in inference_gains:
        inference_gains.append(0.0)
    history = []
    best_gain, initial_val, gain_rows = select_inference_gain(
        model, val_rows, cache, device, args.max_steps, inference_gains)
    best_key = (initial_val["tp"], initial_val["mean_positive_iou"], -initial_val["fp"])
    best_state = copy.deepcopy(model.state_dict())
    best_episode = 0
    bc_losses = []
    for update in range(1, args.bc_updates + 1):
        idx = torch.randint(len(imitation_states), (args.batch_size,))
        states = imitation_states[idx].to(device)
        actions = imitation_actions[idx].to(device)
        mean, values = model(states)
        loss = F.smooth_l1_loss(mean, actions) + 0.01 * values.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        bc_losses.append(float(loss.detach()))
        if update % args.bc_eval_every == 0 or update == args.bc_updates:
            gain, val, gain_rows = select_inference_gain(
                model, val_rows, cache, device, args.max_steps, inference_gains)
            record = {"episode": 0, "bc_update": update, "stage": "imitation",
                      "inference_gain": gain, "val": val,
                      "bc_loss": float(np.mean(bc_losses[-args.bc_eval_every:]))}
            history.append(record)
            print(json.dumps(record), flush=True)
            key = (val["tp"], val["mean_positive_iou"], -val["fp"])
            if key > best_key:
                best_key, best_gain = key, gain
                best_state = copy.deepcopy(model.state_dict())
    # PPO starts from the behavior-cloning checkpoint selected only on validation.
    model.load_state_dict(best_state)
    episodes_done = 0
    while episodes_done < args.episodes:
        trajectories = []
        for _ in range(min(args.rollout_episodes, args.episodes - episodes_done)):
            _, frame = usable_train[rng.randrange(len(usable_train))]
            item = cache[frame["path"]]
            targets = normalized_targets(frame)
            full, feature_map = prepared_features(item, device)
            box = item["proposal"].copy()
            episode = []
            for step in range(args.max_steps):
                state = state_vector(full, feature_map, box, item["score"],
                                     step, args.max_steps)
                with torch.no_grad():
                    distribution, value = model.distribution(state[None])
                    raw_action = distribution.sample()[0]
                    logp = float(distribution.log_prob(raw_action[None]).sum())
                action = raw_action.clamp(-1, 1).cpu().numpy()
                old_iou = best_iou(box, targets)
                next_box = apply_continuous_action(box, action)
                new_iou = best_iou(next_box, targets)
                reward = 6.0 * (new_iou - old_iou) - 0.01 * float(np.square(action).mean())
                done = step == args.max_steps - 1
                if done:
                    reward += 2.0 if new_iou >= 0.5 else -1.0
                episode.append([state.cpu(), raw_action.cpu(), logp, reward,
                                float(value.item()), done])
                box = next_box
            gae = 0.0
            next_value = 0.0
            for row in reversed(episode):
                delta = row[3] + args.gamma * next_value * (not row[5]) - row[4]
                gae = delta + args.gamma * args.gae_lambda * (not row[5]) * gae
                row.extend([gae + row[4], gae])
                next_value = row[4]
            trajectories.extend((row[0], row[1], row[2], row[6], row[7])
                                for row in episode)
        loss = ppo_update(model, optimizer, trajectories, device,
                          epochs=args.ppo_epochs, minibatch=args.batch_size)
        episodes_done += min(args.rollout_episodes, args.episodes - episodes_done)
        if episodes_done % args.eval_every == 0 or episodes_done == args.episodes:
            gain, val, gain_rows = select_inference_gain(
                model, val_rows, cache, device, args.max_steps, inference_gains)
            record = {"episode": episodes_done, "loss": loss,
                      "inference_gain": gain, "val": val}
            history.append(record)
            print(json.dumps(record), flush=True)
            key = (val["tp"], val["mean_positive_iou"], -val["fp"])
            if key > best_key:
                best_key, best_gain = key, gain
                best_state = copy.deepcopy(model.state_dict())
                best_episode = episodes_done
    model.load_state_dict(best_state)
    final_val, _ = evaluate(model, val_rows, cache, device, args.max_steps, best_gain)
    refined_test, details = evaluate(model, test_rows, cache, device, args.max_steps,
                                     best_gain)
    proposal_key = (baseline["val"]["tp"], baseline["val"]["mean_positive_iou"])
    refined_key = (final_val["tp"], final_val["mean_positive_iou"])
    use_refinement = (final_val["tp"] >= baseline["val"]["tp"] and
                      final_val["mean_positive_iou"] >=
                      baseline["val"]["mean_positive_iou"] and
                      refined_key != proposal_key)
    decision = {"selected_on_validation": "ppo_refinement" if use_refinement else "detector_proposal",
                "refinement_validation": final_val,
                "reported_test": refined_test if use_refinement else baseline["test"]}
    metadata = {"architecture": "frozen_faster_rcnn_plus_continuous_ppo",
                "seed": args.seed, "sampling_seed": args.sampling_seed,
                "max_steps": args.max_steps, "best_episode": best_episode,
                "inference_gain": best_gain,
                "training_minutes": round((time.time() - started) / 60, 2),
                "scope": "positive labelled frames; one proposal and one refined box per frame"}
    args.out.mkdir(parents=True)
    torch.save({"state_dict": best_state, "input_dim": imitation_states.shape[1],
                "metadata": metadata}, args.out / "ppo_refiner.pt")
    report = {"metadata": metadata, "proposal_baseline": baseline,
              "refined_test": refined_test, "hybrid_decision": decision,
              "history": history, "predictions": details}
    (args.out / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best_episode": best_episode, "refined_test": refined_test,
                      "hybrid_decision": decision}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-frames", type=int, default=120)
    parser.add_argument("--val-frames", type=int, default=40)
    parser.add_argument("--test-frames", type=int, default=40)
    parser.add_argument("--episodes", type=int, default=2400)
    parser.add_argument("--rollout-episodes", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--eval-every", type=int, default=320)
    parser.add_argument("--bc-updates", type=int, default=2000)
    parser.add_argument("--bc-eval-every", type=int, default=100)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--proposal-threshold", type=float, default=0.0)
    parser.add_argument("--feature-level", default="2")
    parser.add_argument("--inference-gains", default="0,0.05,0.1,0.25,0.5,1.0")
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if min(args.train_frames, args.val_frames, args.test_frames, args.episodes,
           args.rollout_episodes, args.max_steps, args.eval_every,
           args.bc_updates, args.bc_eval_every, args.ppo_epochs, args.batch_size) < 1:
        parser.error("All counts must be positive")
    if not 0 <= args.proposal_threshold <= 1:
        parser.error("--proposal-threshold must be in [0, 1]")
    train(args)


if __name__ == "__main__":
    main()
