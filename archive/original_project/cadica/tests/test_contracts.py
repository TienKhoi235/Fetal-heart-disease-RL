import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from cadica.data import inventory, patient_splits, read_boxes, stratified_patient_splits
from cadica.reward import DetectionStats, iou_matrix, match_frame, selection_reward


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for patient in ("p1", "p2", "p3"):
            p = self.root / "selectedVideos" / patient
            for video in ("v1", "v2"):
                v = p / video
                (v / "input").mkdir(parents=True)
                (v / "groundtruth").mkdir()
                (v / f"{patient}_{video}_selectedFrames.txt").write_text("00003\n00009\n")
                for frame_id in (3, 5, 9):
                    stem = f"{patient}_{video}_{frame_id:05d}"
                    Image.new("RGB", (64, 64)).save(v / "input" / f"{stem}.png")
                    if video == "v1" and frame_id != 5:
                        (v / "groundtruth" / f"{stem}.txt").write_text("1 2 10 12 p50_70\n30 30 8 9 p90_98\n")
            (p / "lesionVideos.txt").write_text("v1\n")
            (p / "nonlesionVideos.txt").write_text("v2\n")

    def test_inventory_preserves_ids_boxes_and_unknowns(self):
        manifest = inventory(self.root)
        self.assertEqual(len(manifest["videos"]), 6)
        positive, negative = manifest["videos"][:2]
        self.assertEqual([f["frame_id"] for f in positive["frames"]], [3, 5, 9])
        self.assertEqual([f["annotation_status"] for f in positive["frames"]], ["positive", "unknown", "positive"])
        self.assertEqual([f["annotation_status"] for f in negative["frames"]], ["negative", "unknown", "negative"])
        self.assertEqual(positive["frames"][0]["boxes"][0]["xyxy"], [1, 2, 11, 14])
        self.assertEqual(len(positive["frames"][0]["boxes"]), 2)
        for patient in ("p1", "p2", "p3"):
            self.assertEqual(len({v["split"] for v in manifest["videos"] if v["patient_id"] == patient}), 1)
        self.assertEqual(set(manifest["patient_splits"].values()), {"train", "val", "test"})
        self.assertEqual(inventory(self.root / "selectedVideos")["counts"], manifest["counts"])

    def test_missing_positive_keyframe_gt_fails_closed(self):
        path = self.root / "selectedVideos/p1/v1/groundtruth/p1_v1_00003.txt"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing positive GT"):
            inventory(self.root)

    def test_out_of_bounds_box_rejected(self):
        path = self.root / "bad.txt"
        path.write_text("60 1 10 10 p50_70\n")
        with self.assertRaisesRegex(ValueError, "outside"):
            read_boxes(path, 64, 64)

    def test_identical_misplaced_duplicate_is_audited_and_skipped(self):
        canonical = self.root / "selectedVideos/p1/v1/input/p1_v1_00003.png"
        misplaced = self.root / "selectedVideos/p2/v2/input/p1_v1_00003.png"
        misplaced.write_bytes(canonical.read_bytes())
        manifest = inventory(self.root)
        self.assertEqual(len(manifest["anomalies"]), 1)
        self.assertEqual(manifest["anomalies"][0]["reason"], "exact_duplicate_outside_canonical_video")
        rows = next(v for v in manifest["videos"] if v["video_id"] == "p2_v2")["frames"]
        self.assertEqual(len(rows), 3)

    def test_nonidentical_misplaced_file_is_rejected(self):
        misplaced = self.root / "selectedVideos/p2/v2/input/p1_v1_00003.png"
        Image.new("RGB", (64, 64), "red").save(misplaced)
        with self.assertRaisesRegex(ValueError, "without identical canonical copy"):
            inventory(self.root)

    def test_patient_split_stable(self):
        patients = [f"p{i}" for i in range(42)]
        self.assertEqual(patient_splits(patients), patient_splits(patients[::-1]))
        self.assertEqual(list(patient_splits(patients).values()).count("train"), 30)

    def test_stratified_patient_split_is_stable_and_grouped(self):
        videos = inventory(self.root)["videos"]
        first, metadata = stratified_patient_splits(videos, trials=100)
        second, _ = stratified_patient_splits(videos[::-1], trials=100)
        self.assertEqual(first, second)
        self.assertEqual(set(first.values()), {"train", "val", "test"})
        self.assertEqual(metadata["method"], "patient_grouped_deterministic_random_search")


class RewardTests(unittest.TestCase):
    def test_exact_iou_and_empty_shapes(self):
        self.assertEqual(iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10]])[0, 0], 1)
        self.assertEqual(iou_matrix([], [[0, 0, 1, 1]]).shape, (0, 1))
        self.assertEqual(iou_matrix([[0, 0, 1, 1]], []).shape, (1, 0))

    def test_duplicate_not_double_credited(self):
        box = [0, 0, 10, 10]
        s = match_frame([box, box], [.9, .8], [box])
        self.assertEqual(s, DetectionStats(1, 1, 1, 1))

    def test_multiple_lesions(self):
        boxes = [[0, 0, 10, 10], [20, 20, 30, 30]]
        self.assertEqual(match_frame(boxes, [.9, .8], boxes), DetectionStats(2, 2, 0, 2))

    def test_discarded_gt_remains_in_denominator(self):
        stats = [DetectionStats(1, 1, 0, 1), DetectionStats(0, 0, 0, 1)]
        row = selection_reward(stats, [1, 0], ["positive", "positive"])
        self.assertEqual(row["annotated_box_recall"], .5)
        self.assertEqual(row["fn"], 1)
        self.assertAlmostEqual(row["reward"], .95)

    def test_all_normal_false_positive_is_penalized(self):
        row = selection_reward([DetectionStats(0, 0, 1, 0)], [1], ["negative"])
        self.assertLess(row["reward"], 0)
        self.assertIsNone(row["annotated_box_recall"])

    def test_unknown_rejected_even_if_not_selected(self):
        with self.assertRaisesRegex(ValueError, "Unknown annotation"):
            selection_reward([DetectionStats(0, 0, 0, 0)], [0], ["unknown"])

    def test_low_overlap_soft_feedback_not_tp(self):
        s = match_frame([[0, 0, 5, 5]], [.9], [[0, 0, 10, 10]])
        self.assertEqual(s, DetectionStats(.25, 0, 1, 1))

    def test_no_predictions_costs_recall(self):
        self.assertEqual(match_frame([], [], [[0, 0, 1, 1]]), DetectionStats(0, 0, 0, 1))


if __name__ == "__main__":
    unittest.main()
