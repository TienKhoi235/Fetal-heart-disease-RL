"""Pipeline wiring test with tiny deterministic stand-ins, NOT learned detectors."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from cadica.data import inventory
from cadica.infer import infer
from cadica.run import cache_feedback, evaluate, train_selector
from cadica.runtime import sha256


class TinyFeatures(torch.nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.register_buffer("offset", torch.zeros(512))

    def batch(self, paths, device):
        return torch.arange(len(paths), dtype=torch.float32, device=device)[:, None].expand(-1, 512)

    def forward(self, x):
        return x + self.offset


class TinyDetector(torch.nn.Module):
    def forward(self, images):
        return [{"boxes": torch.tensor([[1., 2., 11., 14.]], device=im.device),
                 "scores": torch.tensor([.9], device=im.device)} for im in images]


class FlowTests(unittest.TestCase):
    def test_manifest_cache_train_evaluate_and_gt_free_inference(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for patient in ("p1", "p2", "p3"):
                pdir = root / "data" / "selectedVideos" / patient
                vdir = pdir / "v1"
                (vdir / "input").mkdir(parents=True)
                (vdir / "groundtruth").mkdir()
                (pdir / "lesionVideos.txt").write_text("v1\n")
                (vdir / f"{patient}_v1_selectedFrames.txt").write_text("1 2 3\n")
                for frame_id in (1, 2, 3):
                    stem = f"{patient}_v1_{frame_id:05d}"
                    Image.new("RGB", (64, 64)).save(vdir / "input" / f"{stem}.png")
                    (vdir / "groundtruth" / f"{stem}.txt").write_text("1 2 10 12 p50_70\n")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(inventory(root / "data")))
            detector_path = root / "detector.pt"
            checkpoint = {"manifest_sha256": sha256(manifest), "score_threshold": .25, "iou_threshold": .5}
            torch.save(checkpoint, detector_path)
            feedback = root / "feedback.pt"
            selector_dir = root / "selector"
            with contextlib.redirect_stdout(io.StringIO()):
                with patch("cadica.run.load_detector", return_value=(TinyDetector().eval(), checkpoint)), \
                     patch("cadica.run.FrameFeatures", TinyFeatures):
                    cache_feedback(SimpleNamespace(manifest=manifest, detector=detector_path, out=feedback,
                                                   device="cpu", batch_size=2))
                train_selector(SimpleNamespace(cache=feedback, out=selector_dir, device="cpu", budget=.5,
                                               hidden=8, lr=.001, epochs=1, episodes=2, seed=42))
                evaluate(SimpleNamespace(cache=feedback, selector=selector_dir / "selector.pt",
                                         out=root / "test.json", device="cpu", random_seeds=2, seed=42))
                # A separate new video contains images only: no annotation directories or manifest.
                new_video = root / "new_video"
                new_video.mkdir()
                for i in (101, 109, 115):
                    Image.new("RGB", (64, 64)).save(new_video / f"frame_{i}.png")
                with patch("cadica.infer.load_detector", return_value=(TinyDetector().eval(), checkpoint)), \
                     patch("cadica.infer.FrameFeatures", TinyFeatures):
                    infer(SimpleNamespace(selector=selector_dir / "selector.pt", detector=detector_path,
                                          device="cpu", frames=new_video, out=root / "prediction", batch_size=2))
            prediction = json.loads((root / "prediction/predictions.json").read_text())
            self.assertFalse(prediction["gt_used"])
            self.assertEqual(prediction["selected_count"], 1)
            self.assertEqual(prediction["frames"][0]["boxes_xyxy"], [[1, 2, 11, 14]])
            self.assertIn(prediction["frames"][0]["frame_id"], (101, 109, 115))
            self.assertEqual(len(list((root / "prediction").glob("*.png"))), 1)


if __name__ == "__main__":
    unittest.main()
