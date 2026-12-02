"""CPU tests using synthetic features/GT. No dataset or pretrained download."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from cadica.run import evaluate, load_cache, selector_update, train_selector
from cadica.runtime import (FramePolicy, budget_count, detector_model, load_detector,
                            policy_input, sample_selection, seed_all)


def synthetic_video(split="train", index=1):
    features = torch.zeros(8, 512)
    features[3, :8] = 4
    return {"patient_id": f"p{index}", "video_id": f"p{index}_v1", "split": split,
            "frame_ids": [i * 3 + 1 for i in range(8)], "features": features,
            "annotation_statuses": ["positive"] * 8,
            "stats": [{"iou_sum": 1.0 if i == 3 else 0.0,
                       "true_positives": int(i == 3), "false_positives": 0,
                       "ground_truth_count": 1} for i in range(8)]}


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        seed_all(42)

    def test_sampling_hard_budget_and_gradient(self):
        logits = torch.tensor([-.5, .1, .7, 1.1], requires_grad=True)
        mask, logp = sample_selection(logits, 2)
        self.assertEqual(int(mask.sum()), 2)
        (-logp).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0)
        self.assertEqual(budget_count(20, .15), 3)
        self.assertEqual(budget_count(1, .15), 1)

    def test_policy_inputs_do_not_contain_gt(self):
        video = synthetic_video()
        before = policy_input(video["features"], video["frame_ids"], torch.zeros(512), torch.ones(512))
        video["stats"][0]["true_positives"] = 1
        after = policy_input(video["features"], video["frame_ids"], torch.zeros(512), torch.ones(512))
        self.assertTrue(torch.equal(before, after))
        self.assertEqual(before.shape, (8, 513))

    def test_selector_learns_synthetic_teacher_reward(self):
        video = synthetic_video()
        policy = FramePolicy(hidden=8)
        optimizer = torch.optim.Adam(policy.parameters(), lr=.01)
        mean, std = torch.zeros(512), torch.ones(512)
        for _ in range(40):
            update = selector_update(policy, optimizer, video, mean, std, .125, "cpu", episodes=16)
            self.assertTrue(np.isfinite(update["loss"]))
        with torch.no_grad():
            logits = policy(policy_input(video["features"], video["frame_ids"], mean, std))
        self.assertEqual(int(logits.argmax()), 3)

    def test_load_detector_frozen_and_split_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "detector.pt"
            tiny = torch.nn.Linear(3, 2)
            torch.save({"state_dict": tiny.state_dict(), "manifest_sha256": "expected", "image_size": 64}, path)
            with patch("cadica.runtime.detector_model", return_value=torch.nn.Linear(3, 2)):
                loaded, _ = load_detector(path, "cpu", "expected")
            self.assertFalse(loaded.training)
            self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))
            with self.assertRaisesRegex(ValueError, "different manifest"):
                load_detector(path, "cpu", "wrong")

    def test_train_evaluate_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_path = root / "cache.pt"
            cache = {"schema_version": 1, "frozen_detector": True, "feature_state_dict": {},
                     "manifest_sha256": "synthetic", "detector_sha256": "synthetic",
                     "score_threshold": .25, "annotation_scope": "verified_candidates_only",
                     "videos": [synthetic_video(split, i) for i, split in enumerate(("train", "val", "test"), 1)]}
            # Extreme held-out features must not enter normalization fitted on train.
            cache["videos"][-1]["features"] += 1000
            torch.save(cache, cache_path)
            args = SimpleNamespace(cache=cache_path, out=root / "run", device="cpu", budget=.125,
                                   hidden=8, lr=.001, epochs=2, episodes=2, seed=42)
            with contextlib.redirect_stdout(io.StringIO()):
                train_selector(args)
                evaluate(SimpleNamespace(cache=cache_path, selector=args.out / "selector.pt",
                                         out=root / "metrics.json", device="cpu", seed=42, random_seeds=2))
            checkpoint = torch.load(args.out / "selector.pt", weights_only=True)
            self.assertTrue(torch.equal(checkpoint["mean"], cache["videos"][0]["features"].mean(0)))
            result = json.loads((root / "metrics.json").read_text())
            self.assertEqual(result["protocol"]["split"], "test")
            self.assertEqual(result["rl"]["aggregate"]["selected_frames"], 1)
            self.assertEqual(result["uniform"]["aggregate"]["selected_frames"], 1)
            self.assertEqual(result["random_seeds"][0]["aggregate"]["selected_frames"], 1)
            self.assertEqual(result["all_frames_diagnostic"]["aggregate"]["selected_frames"], 8)
            cache["videos"][-1]["patient_id"] = "p1"
            torch.save(cache, cache_path)
            with self.assertRaisesRegex(ValueError, "Patient leakage"):
                load_cache(cache_path)

    def test_real_detector_forward_positive_and_empty_targets(self):
        # Architecture smoke check only: random weights, tiny images, no accuracy claim.
        model = detector_model(pretrained=False, image_size=64)
        images = [torch.rand(3, 64, 64), torch.rand(3, 64, 64)]
        targets = [{"boxes": torch.tensor([[5., 5., 30., 30.]]), "labels": torch.tensor([1])},
                   {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}]
        model.train()
        with torch.no_grad():
            losses = model(images, targets)
        self.assertTrue(all(torch.isfinite(v) for v in losses.values()))
        model.eval().requires_grad_(False)
        with torch.no_grad():
            predictions = model(images[:1])
        self.assertEqual(predictions[0]["boxes"].shape[1], 4)


if __name__ == "__main__":
    unittest.main()
