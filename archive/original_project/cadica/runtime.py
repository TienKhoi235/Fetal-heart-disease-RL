"""PyTorch components for a frozen-detector CADICA selector experiment."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import to_tensor

from .reward import DetectionStats, iou_matrix, match_frame, selection_reward


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_of(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path):
    with Path(path).open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != 1 or manifest.get("split_unit") != "patient":
        raise ValueError("Require a CADICA v1 patient-split manifest")
    for video in manifest["videos"]:
        if manifest["patient_splits"][video["patient_id"]] != video["split"]:
            raise ValueError("Inconsistent patient split")
    return manifest


def verified_frames(video):
    return [f for f in video["frames"] if f["annotation_status"] in ("positive", "negative")]


def image_tensor(root, frame):
    with Image.open(Path(root) / frame["path"]) as im:
        if im.size != (frame["width"], frame["height"]):
            raise ValueError(f"Image dimensions changed: {frame['path']}")
        return to_tensor(im.convert("RGB"))


class DetectorDataset(torch.utils.data.Dataset):
    def __init__(self, manifest, split, augment=False):
        self.root = manifest["root"]
        rows = [(v["patient_id"], f) for v in manifest["videos"] if v["split"] == split
                for f in verified_frames(v)]
        self.patient_ids = [patient_id for patient_id, _ in rows]
        self.frames = [frame for _, frame in rows]
        self.augment = augment
        if not self.frames:
            raise ValueError(f"No verified frames in {split}")

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame = self.frames[index]
        boxes = torch.tensor([b["xyxy"] for b in frame["boxes"]], dtype=torch.float32).reshape(-1, 4)
        image = image_tensor(self.root, frame)
        if self.augment:
            if torch.rand(()) < 0.5:
                image = TF.hflip(image)
                if len(boxes):
                    left = frame["width"] - boxes[:, 2].clone()
                    right = frame["width"] - boxes[:, 0].clone()
                    boxes[:, 0], boxes[:, 2] = left, right
            image = TF.adjust_brightness(image, float(torch.empty(()).uniform_(0.85, 1.15)))
            image = TF.adjust_contrast(image, float(torch.empty(()).uniform_(0.85, 1.15)))
            image = TF.adjust_gamma(image, float(torch.empty(()).uniform_(0.85, 1.15)))
        return image, {
            "boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)
        }


def collate(batch):
    return tuple(zip(*batch))


def detector_model(pretrained=False, image_size=512, small_anchors=False):
    model = fasterrcnn_resnet50_fpn_v2(
        weights="DEFAULT" if pretrained else None, weights_backbone=None,
        min_size=image_size, max_size=image_size,
    )
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    if small_anchors:
        model.rpn.anchor_generator = AnchorGenerator(
            sizes=((16,), (32,), (64,), (128,), (256,)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 5,
        )
    return model


def load_detector(path, device, manifest_hash):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["manifest_sha256"] != manifest_hash:
        raise ValueError("Detector was trained with a different manifest/split")
    model = detector_model(image_size=checkpoint["image_size"],
                           small_anchors=checkpoint.get("small_anchors", False))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval().to(device).requires_grad_(False)
    return model, checkpoint


@torch.no_grad()
def detector_backbone_features(model, images):
    """Global multi-scale FPN features from the frozen domain-adapted detector."""
    transformed, _ = model.transform(images, None)
    maps = model.backbone(transformed.tensors)
    if isinstance(maps, torch.Tensor):
        maps = {"0": maps}
    return torch.cat([torch.nn.functional.adaptive_avg_pool2d(value, 1).flatten(1)
                      for value in maps.values()], dim=1)


class FrameFeatures(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.net.fc = nn.Identity()
        self.net.requires_grad_(False)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def batch(self, paths, device):
        images = []
        for path in paths:
            with Image.open(path) as im:
                images.append(self.transform(im.convert("RGB")))
        return torch.stack(images).to(device)

    def forward(self, batch):
        return self.net(batch)


class FramePolicy(nn.Module):
    """Offline sequence policy: image feature + normalized original frame ID."""
    def __init__(self, hidden=128, feature_dim=512):
        super().__init__()
        self.rnn = nn.GRU(feature_dim + 1, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, features):
        output, _ = self.rnn(features.unsqueeze(0))
        return self.head(output).reshape(-1)


def policy_input(features, frame_ids, mean, std):
    z = (features - mean) / std
    ids = torch.as_tensor(frame_ids, dtype=z.dtype, device=z.device)
    position = (ids - ids.min()) / (ids.max() - ids.min()).clamp_min(1)
    return torch.cat([z, position[:, None]], dim=1)


def sample_selection(logits, k, return_entropy=False):
    """Plackett-Luce sampling without replacement; exact joint log probability."""
    if k < 1 or k > len(logits):
        raise ValueError("Require 1 <= k <= number of candidates")
    selected = torch.zeros(len(logits), dtype=torch.bool, device=logits.device)
    log_probability = logits.new_zeros(())
    entropy = logits.new_zeros(())
    for _ in range(k):
        distribution = torch.distributions.Categorical(logits=logits.masked_fill(selected.clone(), -torch.inf))
        action = distribution.sample()
        log_probability = log_probability + distribution.log_prob(action)
        entropy = entropy + distribution.entropy()
        selected[action] = True
    if return_entropy:
        return selected, log_probability, entropy / k
    return selected, log_probability


def greedy_selection(logits, k):
    selected = torch.zeros(len(logits), dtype=torch.bool, device=logits.device)
    selected[torch.topk(logits, k).indices] = True
    return selected


def budget_count(n, budget):
    if not 0 < budget <= 1:
        raise ValueError("Budget must be in (0, 1]")
    return min(n, max(1, int(n * budget)))


def reward_for(video, mask):
    return selection_reward([DetectionStats(**s) for s in video["stats"]], mask, video["annotation_statuses"])


def prediction_stats(prediction, gt_boxes, score_threshold, iou_threshold):
    return match_frame(prediction["boxes"].detach().cpu().numpy(),
                       prediction["scores"].detach().cpu().numpy(), gt_boxes,
                       score_threshold=score_threshold, iou_threshold=iou_threshold)


@torch.no_grad()
def detector_validation(model, loader, device, score_threshold, iou_threshold, amp=False):
    model.eval()
    tp = fp = total_gt = 0
    for images, targets in loader:
        with torch.amp.autocast(device.type, dtype=torch.float16,
                                enabled=amp and device.type == "cuda"):
            predictions = model([image.to(device, non_blocking=amp) for image in images])
        for prediction, target in zip(predictions, targets):
            s = prediction_stats(prediction, target["boxes"].numpy(), score_threshold, iou_threshold)
            tp += s.true_positives; fp += s.false_positives; total_gt += s.ground_truth_count
    if total_gt == 0:
        raise ValueError("Validation split has no positive GT boxes; revise patient split")
    return {"tp": tp, "fp": fp, "fn": total_gt - tp,
            "precision": tp / max(tp + fp, 1), "recall": tp / total_gt,
            "f1": 2 * tp / max(total_gt + tp + fp, 1)}


@torch.no_grad()
def detector_validation_sweep(model, loader, device, thresholds, iou_threshold, amp=False):
    """Run validation once, report AP50 and the best operating threshold."""
    model.eval()
    predictions, targets = [], []
    for images, batch_targets in loader:
        with torch.amp.autocast(device.type, dtype=torch.float16,
                                enabled=amp and device.type == "cuda"):
            batch_predictions = model([image.to(device, non_blocking=amp) for image in images])
        predictions.extend({"boxes": p["boxes"].detach().cpu(),
                            "scores": p["scores"].detach().cpu()} for p in batch_predictions)
        targets.extend(t["boxes"].cpu() for t in batch_targets)
    total_gt = sum(len(t) for t in targets)
    if total_gt == 0:
        raise ValueError("Validation split has no positive GT boxes; revise patient split")

    threshold_rows = []
    for threshold in thresholds:
        tp = fp = 0
        for prediction, target in zip(predictions, targets):
            stats = prediction_stats(prediction, target.numpy(), threshold, iou_threshold)
            tp += stats.true_positives
            fp += stats.false_positives
        threshold_rows.append({
            "score_threshold": float(threshold), "tp": tp, "fp": fp, "fn": total_gt - tp,
            "precision": tp / max(tp + fp, 1), "recall": tp / total_gt,
            "f1": 2 * tp / max(total_gt + tp + fp, 1),
        })
    best = max(threshold_rows, key=lambda row: (row["f1"], row["precision"], row["score_threshold"]))

    records = []
    for image_index, prediction in enumerate(predictions):
        for box, score in zip(prediction["boxes"].numpy(), prediction["scores"].numpy()):
            records.append((float(score), image_index, box))
    records.sort(key=lambda row: row[0], reverse=True)
    used = [set() for _ in targets]
    labels = []
    for _, image_index, box in records:
        gt = targets[image_index].numpy()
        overlaps = iou_matrix(np.asarray(box, dtype=float).reshape(1, 4), gt).reshape(-1)
        candidates = [j for j in range(len(gt)) if j not in used[image_index]]
        if candidates:
            match = max(candidates, key=lambda j: overlaps[j])
            is_tp = overlaps[match] >= iou_threshold
            if is_tp:
                used[image_index].add(match)
        else:
            is_tp = False
        labels.append(1.0 if is_tp else 0.0)
    if labels:
        tp_curve = np.cumsum(labels)
        fp_curve = np.cumsum(1.0 - np.asarray(labels))
        recall_curve = tp_curve / total_gt
        precision_curve = tp_curve / np.maximum(tp_curve + fp_curve, 1)
        recall_envelope = np.concatenate(([0.0], recall_curve, [1.0]))
        precision_envelope = np.concatenate(([0.0], precision_curve, [0.0]))
        precision_envelope = np.maximum.accumulate(precision_envelope[::-1])[::-1]
        changes = np.flatnonzero(recall_envelope[1:] != recall_envelope[:-1])
        ap50 = float(np.sum((recall_envelope[changes + 1] - recall_envelope[changes])
                            * precision_envelope[changes + 1]))
    else:
        ap50 = 0.0
    result = dict(best)
    result.update({"ap50": ap50, "threshold_sweep": threshold_rows})
    return result


def summary_metrics(rows):
    if not rows:
        raise ValueError("No eligible videos to evaluate")
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    candidates = sum(r["candidate_frames"] for r in rows)
    selected = sum(r["selected_frames"] for r in rows)
    return {"mean_video_reward": float(np.mean([r["reward"] for r in rows])),
            "tp": tp, "fp": fp, "fn": fn,
            "annotated_box_recall": tp / (tp + fn) if tp + fn else None,
            "precision_on_verified_candidates": tp / (tp + fp) if tp + fp else None,
            "selected_fraction": selected / candidates, "selected_frames": selected,
            "candidate_frames": candidates, "video_count": len(rows),
            "annotation_scope": "verified_candidates_only"}


@torch.no_grad()
def evaluate_policy(policy, videos, mean, std, budget, device, baseline=None, seed=42):
    policy.eval()
    rng = np.random.default_rng(seed)
    rows = []
    for video in videos:
        n = len(video["frame_ids"])
        k = budget_count(n, budget)
        if baseline == "uniform":
            mask = np.zeros(n, dtype=bool); mask[np.linspace(0, n - 1, k).astype(int)] = True
        elif baseline == "random":
            mask = np.zeros(n, dtype=bool); mask[rng.choice(n, k, replace=False)] = True
        elif baseline == "all":
            mask = np.ones(n, dtype=bool)
        else:
            x = policy_input(video["features"].to(device), video["frame_ids"], mean, std)
            mask = greedy_selection(policy(x), k).cpu().numpy()
        row = reward_for(video, mask)
        row.update({"patient_id": video["patient_id"], "video_id": video["video_id"],
                    "selected_frame_ids": [f for f, keep in zip(video["frame_ids"], mask) if keep]})
        rows.append(row)
    return {"aggregate": summary_metrics(rows), "videos": rows}


def json_write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def serializable_stats(stats):
    return asdict(stats)
