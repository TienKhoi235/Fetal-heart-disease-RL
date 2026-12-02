"""Train/evaluate a direct box-search Rainbow agent on verified frames.

Run from the repository root: python -m cadica.coordinate_rl.run --help
This module does not call or modify the existing selector-detector pipeline.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cadica.runtime import image_tensor, load_detector, load_manifest, seed_all, sha256, verified_frames
from cadica.reward import iou_matrix, match_frame
from .core import (ACTIONS, ABSTAIN, TRIGGER, BoxSearchEnv, NStepBuffer,
                   PrioritizedReplay, RainbowBoxNet, behavior_clone_update,
                   curriculum_start_box, expert_action, mask_q_values, rainbow_update)


def selected_rows(manifest, split, limit, seed, positive_only=False):
    by_status = defaultdict(lambda: defaultdict(list))
    for video in manifest["videos"]:
        if video["split"] != split:
            continue
        group_id = video["group_id"] if "group_id" in video else video["patient_id"]
        for frame in verified_frames(video):
            by_status[frame["annotation_status"]][group_id].append(frame)
    rng = random.Random(seed)
    selected = []
    for status in (("positive",) if positive_only else ("positive", "negative")):
        groups = by_status[status]
        for values in groups.values():
            rng.shuffle(values)
        patients = sorted(groups)
        rng.shuffle(patients)
        goal = limit if positive_only else (limit // 2 if status == "positive" else limit - limit // 2)
        if not patients:
            raise ValueError(f"No {status} frames for {split}")
        while goal and patients:
            remaining = []
            for patient in patients:
                if groups[patient] and goal:
                    selected.append((patient, groups[patient].pop()))
                    goal -= 1
                if groups[patient]:
                    remaining.append(patient)
            patients = remaining
        if goal:
            raise ValueError(f"Insufficient {status} frames in {split}")
    rng.shuffle(selected)
    return selected


def make_env(root, frame, max_steps, force_trigger_on_timeout=False,
             image_mode="L", observation_size=64, min_trigger_steps=0,
             min_abstain_steps=0, reward_profile="legacy", start_box=None):
    path = Path(root) / frame["path"]
    with Image.open(path) as raw:
        image = raw.convert(image_mode)
    boxes = [b["xyxy"] for b in frame["boxes"]]
    return BoxSearchEnv(image, boxes, max_steps=max_steps,
                        start_box=start_box,
                        force_trigger_on_timeout=force_trigger_on_timeout,
                        image_mode=image_mode, observation_size=observation_size,
                        min_trigger_steps=min_trigger_steps,
                        min_abstain_steps=min_abstain_steps,
                        reward_profile=reward_profile)


@torch.no_grad()
def run_policy(model, env, device, rng=None, random_action_count=len(ACTIONS)):
    obs = env.reset()
    total = 0.0
    actions = []
    if model is not None:
        model.eval()
    while not env.done:
        if rng is None:
            pixels = torch.from_numpy(obs[0][None]).to(device)
            geometry = torch.from_numpy(obs[1][None]).to(device)
            q = mask_q_values(model.q_values(pixels, geometry), geometry,
                              env.max_steps, env.min_trigger_steps,
                              env.min_abstain_steps)
            action = int(q.argmax(dim=1).item())
        else:
            action = rng.choice(env.allowed_actions(random_action_count))
        obs, reward, _ = env.step(action)
        total += reward
        actions.append(action)
    return {"box": env.prediction_pixels(), "reward": total, "steps": len(actions),
            "actions": actions}


def evaluate_agent(model, rows, root, max_steps, device, force_trigger_on_timeout=False,
                   image_mode="L", observation_size=64, min_trigger_steps=0,
                   min_abstain_steps=0, reward_profile="legacy", proposals=None):
    totals = {"frames": 0, "positive_frames": 0, "negative_frames": 0,
              "gt_boxes": 0, "tp": 0, "fp": 0, "fn": 0,
              "abstain_positive": 0, "abstain_negative": 0,
              "reward_sum": 0.0, "steps_sum": 0, "positive_iou_sum": 0.0}
    details = []
    for patient, frame in rows:
        proposal_missing = proposals is not None and proposals.get(frame["path"]) is None
        if proposal_missing:
            # A refinement policy cannot invent a proposal. Preserve the frozen
            # detector's abstention instead of turning it into a full-image FP.
            sample = {"box": None, "reward": -2.0, "steps": 0, "actions": []}
        else:
            env = make_env(root, frame, max_steps, force_trigger_on_timeout,
                           image_mode, observation_size, min_trigger_steps,
                           min_abstain_steps, reward_profile,
                           None if proposals is None else proposals.get(frame["path"]))
            sample = run_policy(model, env, device)
        gt = np.asarray([b["xyxy"] for b in frame["boxes"]], dtype=float).reshape(-1, 4)
        pred = sample["box"]
        iou = float(iou_matrix([pred], gt).max()) if pred is not None and len(gt) else 0.0
        tp = int(iou >= 0.5)
        fp = int(pred is not None and not tp)
        totals["frames"] += 1
        totals["positive_frames" if len(gt) else "negative_frames"] += 1
        totals["gt_boxes"] += len(gt)
        totals["positive_iou_sum"] += iou
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += len(gt) - tp
        totals["abstain_positive" if len(gt) else "abstain_negative"] += int(pred is None)
        totals["reward_sum"] += sample["reward"]
        totals["steps_sum"] += sample["steps"]
        details.append({"patient_id": patient, "frame_path": frame["path"],
                        "gt_count": len(gt), "pred_box": pred, "best_iou": iou,
                        "tp": tp, "fp": fp, "steps": sample["steps"], "actions": sample["actions"]})
    totals["precision"] = totals["tp"] / max(totals["tp"] + totals["fp"], 1)
    totals["recall"] = totals["tp"] / max(totals["gt_boxes"], 1)
    totals["mean_reward"] = totals.pop("reward_sum") / max(len(rows), 1)
    totals["mean_steps"] = totals.pop("steps_sum") / max(len(rows), 1)
    totals["mean_positive_iou"] = totals.pop("positive_iou_sum") / max(totals["positive_frames"], 1)
    return totals, details


def evaluate_random(rows, root, max_steps, seeds, action_count=len(ACTIONS),
                    force_trigger_on_timeout=False, image_mode="L", observation_size=64,
                    min_trigger_steps=0, min_abstain_steps=0, reward_profile="legacy",
                    proposals=None):
    results = []
    for seed in range(seeds):
        rng = random.Random(seed + 10_000)
        tp, fp, gt_count = 0, 0, 0
        for _, frame in rows:
            if proposals is not None and proposals.get(frame["path"]) is None:
                pred = None
            else:
                env = make_env(root, frame, max_steps, force_trigger_on_timeout,
                               image_mode, observation_size, min_trigger_steps,
                               min_abstain_steps, reward_profile,
                               None if proposals is None else proposals.get(frame["path"]))
                pred = run_policy(None, env, "cpu", rng=rng,
                                  random_action_count=action_count)["box"]
            gt = np.asarray([b["xyxy"] for b in frame["boxes"]], dtype=float).reshape(-1, 4)
            hit = int(pred is not None and len(gt) and iou_matrix([pred], gt).max() >= 0.5)
            tp += hit
            fp += int(pred is not None and not hit)
            gt_count += len(gt)
        results.append({"seed": seed, "tp": tp, "fp": fp,
                        "recall": tp / max(gt_count, 1)})
    return results


@torch.no_grad()
def evaluate_faster_rcnn(rows, root, manifest_hash, checkpoint_path, device):
    model, checkpoint = load_detector(checkpoint_path, device, manifest_hash)
    threshold = float(checkpoint.get("score_threshold", 0.70))
    tp, fp, gt = 0, 0, 0
    for _, frame in rows:
        image = image_tensor(root, frame).to(device)
        result = model([image])[0]
        stats = match_frame(result["boxes"].cpu().numpy(), result["scores"].cpu().numpy(),
                            [box["xyxy"] for box in frame["boxes"]], score_threshold=threshold)
        tp += stats.true_positives
        fp += stats.false_positives
        gt += stats.ground_truth_count
    return {"tp": tp, "fp": fp, "gt_boxes": gt,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(gt, 1),
            "threshold": threshold}


@torch.no_grad()
def detector_start_boxes(rows, root, manifest_hash, checkpoint_path, device,
                         score_threshold=0.0):
    """Return one normalized detector proposal per frame, without using GT."""
    model, _ = load_detector(checkpoint_path, device, manifest_hash)
    proposals = {}
    scores = {}
    for _, frame in rows:
        result = model([image_tensor(root, frame).to(device)])[0]
        if len(result["boxes"]) and float(result["scores"][0]) >= score_threshold:
            scale = np.asarray([frame["width"], frame["height"],
                                frame["width"], frame["height"]], dtype=np.float32)
            box = result["boxes"][0].detach().cpu().numpy() / scale
            proposals[frame["path"]] = np.clip(box, 0.0, 1.0).astype(np.float32)
            scores[frame["path"]] = float(result["scores"][0])
        else:
            proposals[frame["path"]] = None
            scores[frame["path"]] = None
    return proposals, scores


def evaluate_start_boxes(rows, proposals):
    tp = fp = gt_count = missing = 0
    iou_sum = 0.0
    for _, frame in rows:
        gt = np.asarray([b["xyxy"] for b in frame["boxes"]], dtype=float).reshape(-1, 4)
        gt_count += len(gt)
        normalized = proposals.get(frame["path"])
        if normalized is None:
            missing += 1
            continue
        scale = np.asarray([frame["width"], frame["height"],
                            frame["width"], frame["height"]], dtype=np.float32)
        overlap = float(iou_matrix([normalized * scale], gt).max()) if len(gt) else 0.0
        iou_sum += overlap
        hit = int(overlap >= 0.5)
        tp += hit
        fp += 1 - hit
    positives = sum(bool(frame["boxes"]) for _, frame in rows)
    return {"tp": tp, "fp": fp, "fn": gt_count - tp, "gt_boxes": gt_count,
            "missing": missing, "recall": tp / max(gt_count, 1),
            "mean_positive_iou": iou_sum / max(positives, 1)}


def load_experiment_manifest(path):
    with Path(path).open(encoding="utf-8") as stream:
        raw = json.load(stream)
    if raw.get("split_unit") == "patient":
        return load_manifest(path)
    if raw.get("schema_version") != 1 or raw.get("split_unit") != "video":
        raise ValueError("Require patient- or video-grouped v1 manifest")
    groups = raw["group_splits"]
    for video in raw["videos"]:
        if groups[video["group_id"]] != video["split"]:
            raise ValueError("Inconsistent video split")
    return raw


def train(args):
    started = time.time()
    if args.out.exists():
        raise FileExistsError(f"Output directory already exists: {args.out}")
    seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    manifest = load_experiment_manifest(args.manifest)
    root = manifest["root"]
    sampling_seed = args.seed if args.sampling_seed is None else args.sampling_seed
    train_rows = selected_rows(manifest, "train", args.train_frames, sampling_seed, args.positive_only)
    val_rows = selected_rows(manifest, "val", args.val_frames, sampling_seed + 1, args.positive_only)
    test_rows = selected_rows(manifest, "test", args.test_frames, sampling_seed + 2, args.positive_only)
    proposals = proposal_scores = None
    proposal_baseline = None
    if args.hybrid_refinement:
        manifest_hash = sha256(args.parent_manifest)
        all_rows = train_rows + val_rows + test_rows
        proposals, proposal_scores = detector_start_boxes(
            all_rows, root, manifest_hash, args.detector, device,
            score_threshold=args.proposal_threshold)
        proposal_baseline = {
            "val": evaluate_start_boxes(val_rows, proposals),
            "test": evaluate_start_boxes(test_rows, proposals),
        }
        print(json.dumps({"proposal_baseline": proposal_baseline}), flush=True)
    online = RainbowBoxNet(actions=(len(ACTIONS) - 1 if args.positive_only else len(ACTIONS)),
                           in_channels=6 if args.image_mode == "RGB" else 2,
                           encoder_type=args.encoder,
                           encoder_weights=args.encoder_weights,
                           freeze_encoder=args.freeze_encoder).to(device)
    target = copy.deepcopy(online).to(device)
    target.eval()
    optimizer = torch.optim.AdamW(online.parameters(), lr=args.lr, weight_decay=1e-5)
    replay = PrioritizedReplay(args.replay_capacity)
    demo_replay = (PrioritizedReplay(args.replay_capacity)
                   if args.persistent_demos or args.bc_updates else None)
    nstep = NStepBuffer(args.n_step, args.gamma)
    rng = random.Random(args.seed)
    # Demonstrations are generated exclusively from train GT. They supply
    # useful terminal transitions for a sparse coordinate-search task.
    refinement_train_rows = (train_rows if proposals is None else
                             [row for row in train_rows if proposals.get(row[1]["path"]) is not None])
    if not refinement_train_rows:
        raise ValueError("The detector produced no train proposals to refine")
    for _, frame in refinement_train_rows[:args.demo_frames]:
        env = make_env(root, frame, args.max_steps, args.positive_only,
                       args.image_mode, args.observation_size, args.min_trigger_steps,
                       args.min_abstain_steps, args.reward_profile,
                       None if proposals is None else proposals.get(frame["path"]))
        obs = env.reset()
        while not env.done:
            action = expert_action(env)
            next_obs, reward, done = env.step(action)
            for transition in nstep.push(obs, action, reward, next_obs, done, demo=True):
                (demo_replay if demo_replay is not None else replay).add(transition)
            obs = next_obs
    print(json.dumps({"demo_transitions": len(demo_replay if demo_replay is not None else replay),
                      "demo_frames": min(args.demo_frames, len(refinement_train_rows))}), flush=True)
    bc_losses = []
    if args.bc_updates:
        for _ in range(args.bc_updates):
            bc_losses.append(behavior_clone_update(
                online, optimizer, demo_replay, args.batch_size, device,
                temperature=args.bc_temperature, max_steps=args.max_steps,
                min_trigger_steps=args.min_trigger_steps,
                min_abstain_steps=args.min_abstain_steps))
        target.load_state_dict(online.state_dict())
        print(json.dumps({"bc_updates": args.bc_updates,
                          "bc_loss": float(np.mean(bc_losses[-100:]))}), flush=True)
    for update in range(args.demo_updates):
        rainbow_update(online, target, optimizer,
                       demo_replay if demo_replay is not None else replay,
                       args.batch_size, device, imitation_weight=args.imitation_weight,
                       max_steps=args.max_steps, min_trigger_steps=args.min_trigger_steps,
                       min_abstain_steps=args.min_abstain_steps)
        if (update + 1) % args.target_every == 0:
            target.load_state_dict(online.state_dict())
    history = []
    best = None
    best_state = None
    if args.bc_updates:
        pretrain_val, _ = evaluate_agent(
            online, val_rows, root, args.max_steps, device,
            force_trigger_on_timeout=args.positive_only,
            image_mode=args.image_mode, observation_size=args.observation_size,
            min_trigger_steps=args.min_trigger_steps,
            min_abstain_steps=args.min_abstain_steps,
            reward_profile=args.reward_profile, proposals=proposals)
        record = {"episode": 0, "stage": "behavior_cloning",
                  "bc_loss": float(np.mean(bc_losses[-100:])),
                  "val_tp": pretrain_val["tp"], "val_fp": pretrain_val["fp"],
                  "val_recall": pretrain_val["recall"],
                  "val_precision": pretrain_val["precision"],
                  "val_mean_reward": pretrain_val["mean_reward"],
                  "val_mean_positive_iou": pretrain_val["mean_positive_iou"]}
        history.append(record)
        print(json.dumps(record), flush=True)
        best = ((pretrain_val["tp"], pretrain_val["mean_positive_iou"],
                 -pretrain_val["fp"]) if args.positive_only else
                (pretrain_val["tp"], -pretrain_val["fp"],
                 pretrain_val["mean_positive_iou"]))
        best_state = {k: v.detach().cpu().clone() for k, v in online.state_dict().items()}
        best_episode = 0
    steps = 0
    for episode in range(1, args.episodes + 1):
        _, frame = refinement_train_rows[rng.randrange(len(refinement_train_rows))]
        env = make_env(root, frame, args.max_steps, args.positive_only,
                       args.image_mode, args.observation_size, args.min_trigger_steps,
                       args.min_abstain_steps, args.reward_profile,
                       None if proposals is None else proposals.get(frame["path"]))
        if args.curriculum_episodes and proposals is None:
            progress = min(1.0, episode / args.curriculum_episodes)
            env.initial_box = curriculum_start_box(env, rng, progress)
        obs = env.reset()
        episode_return = 0.0
        losses = []
        while not env.done:
            if steps < args.warmup or rng.random() < args.epsilon:
                action = rng.choice(env.allowed_actions(online.actions))
            else:
                online.train()
                with torch.no_grad():
                    pixels = torch.from_numpy(obs[0][None]).to(device)
                    geometry = torch.from_numpy(obs[1][None]).to(device)
                    q = mask_q_values(online.q_values(pixels, geometry), geometry,
                                      args.max_steps, args.min_trigger_steps,
                                      args.min_abstain_steps)
                    action = int(q.argmax(dim=1).item())
            next_obs, reward, done = env.step(action)
            for transition in nstep.push(obs, action, reward, next_obs, done):
                replay.add(transition)
            obs = next_obs
            steps += 1
            episode_return += reward
            if len(replay) >= max(args.batch_size, args.warmup) and steps % args.update_every == 0:
                beta = min(1.0, 0.4 + 0.6 * episode / args.episodes)
                losses.append(rainbow_update(online, target, optimizer, replay,
                                             args.batch_size, device, beta,
                                             imitation_weight=args.imitation_weight,
                                             demo_replay=demo_replay,
                                             demo_fraction=args.demo_fraction,
                                             max_steps=args.max_steps,
                                             min_trigger_steps=args.min_trigger_steps,
                                             min_abstain_steps=args.min_abstain_steps))
            if steps % args.target_every == 0:
                target.load_state_dict(online.state_dict())
        if episode % args.eval_every == 0 or episode == args.episodes:
            val, _ = evaluate_agent(online, val_rows, root, args.max_steps, device,
                                    force_trigger_on_timeout=args.positive_only,
                                    image_mode=args.image_mode,
                                    observation_size=args.observation_size,
                                    min_trigger_steps=args.min_trigger_steps,
                                    min_abstain_steps=args.min_abstain_steps,
                                    reward_profile=args.reward_profile,
                                    proposals=proposals)
            record = {"episode": episode, "transitions": steps, "train_return": episode_return,
                      "loss": float(np.mean(losses)) if losses else None,
                      "val_tp": val["tp"], "val_fp": val["fp"], "val_recall": val["recall"],
                      "val_precision": val["precision"], "val_mean_reward": val["mean_reward"],
                      "val_mean_positive_iou": val["mean_positive_iou"]}
            history.append(record)
            print(json.dumps(record), flush=True)
            # Validation selection: prioritize localization recall, then FP, then reward.
            key = ((val["tp"], val["mean_positive_iou"], -val["fp"])
                   if args.positive_only else
                   (val["tp"], -val["fp"], val["mean_positive_iou"]))
            if best_state is None or key > best:
                best = key
                best_state = {k: v.detach().cpu().clone() for k, v in online.state_dict().items()}
                best_episode = episode
    online.load_state_dict(best_state)
    final_val, _ = evaluate_agent(online, val_rows, root, args.max_steps, device,
                                  force_trigger_on_timeout=args.positive_only,
                                  image_mode=args.image_mode,
                                  observation_size=args.observation_size,
                                  min_trigger_steps=args.min_trigger_steps,
                                  min_abstain_steps=args.min_abstain_steps,
                                  reward_profile=args.reward_profile,
                                  proposals=proposals)
    test, details = evaluate_agent(online, test_rows, root, args.max_steps, device,
                                   force_trigger_on_timeout=args.positive_only,
                                   image_mode=args.image_mode,
                                   observation_size=args.observation_size,
                                   min_trigger_steps=args.min_trigger_steps,
                                   min_abstain_steps=args.min_abstain_steps,
                                   reward_profile=args.reward_profile,
                                   proposals=proposals)
    random_results = evaluate_random(test_rows, root, args.max_steps, args.random_seeds,
                                     action_count=online.actions,
                                     force_trigger_on_timeout=args.positive_only,
                                     image_mode=args.image_mode,
                                     observation_size=args.observation_size,
                                     min_trigger_steps=args.min_trigger_steps,
                                     min_abstain_steps=args.min_abstain_steps,
                                     reward_profile=args.reward_profile,
                                     proposals=proposals)
    faster = None
    if args.detector is not None:
        faster = evaluate_faster_rcnn(test_rows, root, sha256(args.parent_manifest), args.detector, device)
    hybrid_decision = None
    if proposal_baseline is not None:
        refined_key = (final_val["tp"], final_val["mean_positive_iou"])
        proposal_key = (proposal_baseline["val"]["tp"],
                        proposal_baseline["val"]["mean_positive_iou"])
        use_refinement = (final_val["tp"] >= proposal_baseline["val"]["tp"] and
                          final_val["mean_positive_iou"] >=
                          proposal_baseline["val"]["mean_positive_iou"] and
                          refined_key != proposal_key)
        hybrid_decision = {
            "selected_on_validation": "rl_refinement" if use_refinement else "detector_proposal",
            "refinement_validation": final_val,
            "reported_test": test if use_refinement else proposal_baseline["test"],
            "rule": "Use RL only when neither TP nor mean IoU decreases on validation, and at least one improves.",
        }
    args.out.mkdir(parents=True)
    metadata = {"architecture": "active_box_search_rainbow_dqn", "action_names": ACTIONS[:online.actions],
                "manifest_sha256": sha256(args.manifest), "split_unit": manifest["split_unit"],
                "group_splits": manifest.get("group_splits", manifest.get("patient_splits")),
                "best_episode": best_episode, "max_steps": args.max_steps,
                "training_seed": args.seed, "sampling_seed": sampling_seed,
                "positive_only": args.positive_only, "imitation_weight": args.imitation_weight,
                "bc_updates": args.bc_updates, "bc_temperature": args.bc_temperature,
                "curriculum_episodes": args.curriculum_episodes,
                "hybrid_refinement": args.hybrid_refinement,
                "proposal_threshold": args.proposal_threshold,
                "image_mode": args.image_mode, "observation_size": args.observation_size,
                "encoder": args.encoder, "encoder_weights": (str(args.encoder_weights)
                                                               if args.encoder_weights else None),
                "freeze_encoder": args.freeze_encoder,
                "min_trigger_steps": args.min_trigger_steps,
                "min_abstain_steps": args.min_abstain_steps,
                "reward_profile": args.reward_profile,
                "persistent_demos": args.persistent_demos,
                "demo_fraction": args.demo_fraction,
                "training_minutes": round((time.time() - started) / 60, 2),
                "scope": "verified labelled frames only; one predicted box per frame"}
    torch.save({"state_dict": best_state, "metadata": metadata}, args.out / "agent.pt")
    report = {"metadata": metadata, "sample_counts": {"train": len(train_rows), "val": len(val_rows),
                                                  "test": len(test_rows)},
              "test": test, "random": random_results, "faster_rcnn_reference": faster,
              "proposal_baseline": proposal_baseline,
              "hybrid_decision": hybrid_decision,
              "history": history, "predictions": details,
              "note": "Test is used only after validation checkpoint selection; direct RL predicts at most one box per frame."}
    (args.out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"best_episode": best_episode, "test": test,
                      "hybrid_decision": hybrid_decision,
                      "faster_rcnn_reference": faster,
                      "random_mean_tp": float(np.mean([x["tp"] for x in random_results]))},
                     ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--parent-manifest", type=Path)
    parser.add_argument("--detector", type=Path)
    parser.add_argument("--hybrid-refinement", action="store_true",
                        help="Start each episode from the frozen detector's top proposal")
    parser.add_argument("--proposal-threshold", type=float, default=0.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-frames", type=int, default=240)
    parser.add_argument("--val-frames", type=int, default=80)
    parser.add_argument("--test-frames", type=int, default=80)
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=128)
    parser.add_argument("--update-every", type=int, default=4)
    parser.add_argument("--target-every", type=int, default=200)
    parser.add_argument("--replay-capacity", type=int, default=12000)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--demo-frames", type=int, default=240)
    parser.add_argument("--demo-updates", type=int, default=800)
    parser.add_argument("--imitation-weight", type=float, default=0.0)
    parser.add_argument("--bc-updates", type=int, default=0,
                        help="Pure behavior-cloning updates before Rainbow fine-tuning")
    parser.add_argument("--bc-temperature", type=float, default=0.5)
    parser.add_argument("--curriculum-episodes", type=int, default=0,
                        help="Ramp training starts from near-GT boxes to the full image")
    parser.add_argument("--persistent-demos", action="store_true",
                        help="Keep expert transitions in a separate replay buffer")
    parser.add_argument("--demo-fraction", type=float, default=0.25,
                        help="Fraction of each online batch sampled from persistent demonstrations")
    parser.add_argument("--positive-only", action="store_true",
                        help="Evaluate localization only on known positive frames; not a full detector")
    parser.add_argument("--min-trigger-steps", type=int, default=0)
    parser.add_argument("--min-abstain-steps", type=int, default=0)
    parser.add_argument("--reward-profile", choices=("legacy", "shaped"), default="legacy")
    parser.add_argument("--image-mode", choices=("L", "RGB"), default="L")
    parser.add_argument("--observation-size", type=int, default=64)
    parser.add_argument("--encoder", choices=("small", "resnet18"), default="small")
    parser.add_argument("--encoder-weights", type=Path)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--random-seeds", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling-seed", type=int,
                        help="Fix frame sampling across different training seeds; defaults to --seed")
    args = parser.parse_args()
    if args.detector is not None and args.parent_manifest is None:
        parser.error("--parent-manifest is required when --detector is provided")
    if args.hybrid_refinement and (args.detector is None or args.parent_manifest is None):
        parser.error("--hybrid-refinement requires --detector and --parent-manifest")
    if not 0 <= args.proposal_threshold <= 1:
        parser.error("--proposal-threshold must be in [0, 1]")
    if min(args.train_frames, args.val_frames, args.test_frames, args.episodes,
           args.max_steps, args.eval_every, args.batch_size, args.random_seeds) < 1:
        parser.error("Counts must be positive")
    if min(args.demo_frames, args.demo_updates, args.bc_updates,
           args.curriculum_episodes) < 0:
        parser.error("Demonstration counts must be nonnegative")
    if args.bc_temperature <= 0:
        parser.error("--bc-temperature must be positive")
    if args.encoder == "resnet18" and args.encoder_weights is None:
        parser.error("--encoder-weights is required for the pretrained resnet18 experiment")
    if args.observation_size < 32:
        parser.error("Observation size must be at least 32")
    if min(args.min_trigger_steps, args.min_abstain_steps) < 0 or max(
            args.min_trigger_steps, args.min_abstain_steps) >= args.max_steps:
        parser.error("Terminal-action limits must be between 0 and max-steps - 1")
    if not 0 <= args.demo_fraction < 1:
        parser.error("--demo-fraction must be in [0, 1)")
    if (args.persistent_demos or args.bc_updates) and args.demo_frames == 0:
        parser.error("Demonstration replay requires positive --demo-frames")
    train(args)


if __name__ == "__main__":
    main()
