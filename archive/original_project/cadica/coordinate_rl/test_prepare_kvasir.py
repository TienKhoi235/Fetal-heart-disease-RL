"""Synthetic contract checks for Kvasir-Capsule metadata preparation."""
import tempfile
import unittest
from pathlib import Path

from .prepare_kvasir import candidate_records, choose_video_splits, sample_split


class KvasirPreparationTests(unittest.TestCase):
    def test_valid_missing_and_out_of_bounds_boxes(self):
        header = "filename;video_id;frame_number;finding_category;finding_class;x1;y1;x2;y2;x3;y3;x4;y4\n"
        rows = [
            "a.jpg;v1;1;Luminal;Erosion;1;2;30;2;30;40;1;40\n",
            "b.jpg;v1;2;Luminal;Normal clean mucosa;;;;;;;;\n",
            "c.jpg;v1;3;Luminal;Erosion;1;2;349;2;349;40;1;40\n",
            "d.jpg;v1;4;Luminal;Erythema;;;;;;;;\n",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.csv"
            path.write_text(header + "".join(rows), encoding="utf-8")
            candidates, invalid = candidate_records(path)
        self.assertEqual(invalid, 1)
        self.assertEqual({x["filename"] for x in candidates}, {"a.jpg", "b.jpg"})
        self.assertEqual(candidates[0]["boxes"][0]["xyxy"], [1, 2, 30, 40])

    def test_video_split_keeps_frames_together(self):
        rows = [{"video_id": f"v{i}", "annotation_status": status,
                 "filename": f"{i}_{status}.jpg"}
                for i in range(9) for status in ("positive", "negative")]
        splits = choose_video_splits(rows, 42)
        self.assertEqual(sorted(splits.values()).count("test"), 3)
        self.assertEqual(sorted(splits.values()).count("val"), 3)
        for split in ("train", "val", "test"):
            chosen = sample_split(rows, splits, split, 2, 43)
            self.assertEqual({x["annotation_status"] for x in chosen},
                             {"positive", "negative"})
            self.assertTrue(all(splits[x["video_id"]] == split for x in chosen))


if __name__ == "__main__":
    unittest.main()
