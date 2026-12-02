"""Detector-feedback reward for a FIXED set of candidates with verified GT.

This first protocol evaluates annotated candidates only, not full-video recall.
Unknown candidates are rejected, including when unselected: they require an
explicit alternative supervision/evaluation protocol, not implicit negatives.
Reward is computed outside autograd and used as a REINFORCE advantage.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def box_array(boxes) -> np.ndarray:
    out = np.asarray(boxes, dtype=float)
    if out.size == 0:
        return np.empty((0, 4), dtype=float)
    if out.ndim != 2 or out.shape[1] != 4 or not np.isfinite(out).all():
        raise ValueError("Boxes must be finite Nx4 xyxy coordinates")
    if np.any(out[:, 2:] <= out[:, :2]):
        raise ValueError("Boxes must have positive width and height")
    return out


def iou_matrix(predictions, ground_truth) -> np.ndarray:
    p, g = box_array(predictions), box_array(ground_truth)
    lo = np.maximum(p[:, None, :2], g[None, :, :2])
    hi = np.minimum(p[:, None, 2:], g[None, :, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=2)
    pa = (p[:, 2:] - p[:, :2]).prod(axis=1)
    ga = (g[:, 2:] - g[:, :2]).prod(axis=1)
    return intersection / np.maximum(pa[:, None] + ga[None, :] - intersection, 1e-12)


@dataclass(frozen=True)
class DetectionStats:
    iou_sum: float
    true_positives: int
    false_positives: int
    ground_truth_count: int


def match_frame(predictions, scores, ground_truth, *, score_threshold=0.25,
                iou_threshold=0.5) -> DetectionStats:
    """Confidence-ordered one-to-one matching, with soft localization utility.

    All boxes are class-agnostic lesion boxes. Duplicates cannot receive credit.
    Soft utility credits overlap below the TP threshold to reduce sparse reward;
    TP matching is counted separately. This is a reward statistic, NOT AP.
    """
    if not 0 <= score_threshold <= 1 or not 0 < iou_threshold <= 1:
        raise ValueError("Thresholds must be valid probabilities/IoUs")
    p, g = box_array(predictions), box_array(ground_truth)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(p),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("One finite probability score per predicted box is required")
    order = np.flatnonzero(scores >= score_threshold)
    order = order[np.argsort(-scores[order], kind="stable")]
    overlaps = iou_matrix(p[order], g)
    soft_used, tp_used = set(), set()
    utility, tp = 0.0, 0
    for row in overlaps:
        for used, is_tp in ((soft_used, False), (tp_used, True)):
            candidates = [j for j in range(len(g)) if j not in used]
            if not candidates:
                continue
            best = max(candidates, key=lambda j: row[j])
            threshold = iou_threshold if is_tp else 0.0
            accepted = row[best] >= threshold if is_tp else row[best] > threshold
            if accepted:
                used.add(best)
                if is_tp:
                    tp += 1
                else:
                    utility += float(row[best])
    return DetectionStats(utility, tp, len(order) - tp, len(g))


@dataclass(frozen=True)
class RewardWeights:
    localization: float = 1.0
    recall: float = 1.0
    false_positive: float = 0.25
    budget: float = 0.1


def selection_reward(stats: list[DetectionStats], selected, annotation_statuses,
                     *, weights=RewardWeights()) -> dict:
    """Denominator includes ALL candidate GT, so dropping hard positives costs recall.

    Fixed K selection should also be enforced by the policy: a finite budget
    penalty alone does not guarantee a hard compute budget.
    """
    mask = np.asarray(selected)
    if not stats or mask.shape != (len(stats),) or len(annotation_statuses) != len(stats):
        raise ValueError("Require matching nonempty video stats, mask and annotation statuses")
    if not np.isin(mask, [0, 1]).all():
        raise ValueError("Selection mask must be binary")
    mask = mask.astype(bool)
    for s, status in zip(stats, annotation_statuses):
        if status not in ("positive", "negative"):
            raise ValueError("Unknown annotation: restrict this protocol to verified candidates")
        if (status == "positive") != (s.ground_truth_count > 0):
            raise ValueError("Annotation status does not agree with GT count")
        if (not math.isfinite(s.iou_sum) or not 0 <= s.iou_sum <= s.ground_truth_count
                or not 0 <= s.true_positives <= s.ground_truth_count or s.false_positives < 0):
            raise ValueError("Invalid detector statistics")
    total_gt = sum(s.ground_truth_count for s in stats)
    chosen = [s for s, keep in zip(stats, mask) if keep]
    tp = sum(s.true_positives for s in chosen)
    fp = sum(s.false_positives for s in chosen)
    loc = sum(s.iou_sum for s in chosen) / max(total_gt, 1)
    recall = tp / max(total_gt, 1)
    fp_rate = fp / len(stats)
    budget = float(mask.mean())
    reward = (weights.localization * loc + weights.recall * recall
              - weights.false_positive * fp_rate - weights.budget * budget)
    return {"reward": reward, "localization_coverage": loc,
            "annotated_box_recall": recall if total_gt else None,
            "tp": tp, "fp": fp, "fn": total_gt - tp,
            "selected_frames": int(mask.sum()), "candidate_frames": len(stats),
            "selected_fraction": budget, "annotation_scope": "verified_candidates_only"}
