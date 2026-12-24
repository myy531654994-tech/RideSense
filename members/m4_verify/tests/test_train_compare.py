"""成员 4 训练脚本的纯逻辑测试（不触发真实训练）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from members.m4_verify import crop_roi_init, train_compare  # noqa: E402


class ModelSpecTest(unittest.TestCase):
    def test_parse_default_specs(self):
        specs = train_compare.parse_model_specs(
            "M4_n=yolo26n-cls.pt,M4_s=yolo26s-cls.pt"
        )
        self.assertEqual(
            specs,
            [("M4_n", "yolo26n-cls.pt"), ("M4_s", "yolo26s-cls.pt")],
        )

    def test_reject_bad_spec(self):
        with self.assertRaises(SystemExit):
            train_compare.parse_model_specs("yolo26n-cls.pt")


class SelectionTest(unittest.TestCase):
    def test_auto_prefers_eligible_highest_accuracy(self):
        records = [
            {"name": "M4_n", "status": "ok", "top1_acc": 92.0, "latency_ms_mean": 2.0},
            {"name": "M4_s", "status": "ok", "top1_acc": 94.0, "latency_ms_mean": 3.0},
        ]
        chosen, _ = train_compare.choose_record(records, "auto")
        self.assertEqual(chosen["name"], "M4_s")

    def test_auto_excludes_slow_candidate(self):
        records = [
            {"name": "M4_n", "status": "ok", "top1_acc": 92.0, "latency_ms_mean": 2.0},
            {"name": "M4_s", "status": "ok", "top1_acc": 98.0, "latency_ms_mean": 8.0},
        ]
        chosen, _ = train_compare.choose_record(records, "auto")
        self.assertEqual(chosen["name"], "M4_n")

    def test_auto_falls_back_to_best_accuracy_when_none_eligible(self):
        records = [
            {"name": "M4_n", "status": "ok", "top1_acc": 80.0, "latency_ms_mean": 2.0},
            {"name": "M4_s", "status": "ok", "top1_acc": 91.0, "latency_ms_mean": 9.0},
        ]
        chosen, _ = train_compare.choose_record(records, "auto")
        self.assertEqual(chosen["name"], "M4_s")

    def test_explicit_n_selection(self):
        records = [
            {"name": "M4_n", "status": "ok", "top1_acc": 92.0, "latency_ms_mean": 2.0},
            {"name": "M4_s", "status": "ok", "top1_acc": 97.0, "latency_ms_mean": 3.0},
        ]
        chosen, _ = train_compare.choose_record(records, "n")
        self.assertEqual(chosen["name"], "M4_n")

    def test_no_valid_result(self):
        chosen, reason = train_compare.choose_record([], "auto")
        self.assertIsNone(chosen)
        self.assertIn("没有", reason)


FIXTURES = Path(__file__).resolve().parent / "fixtures"


class LabelTest(unittest.TestCase):
    def test_read_valid_and_bad_lines(self):
        boxes, bad = crop_roi_init._read_boxes(
            FIXTURES / "valid_label.txt", 640, 480
        )
        self.assertEqual(boxes, [(0.5, 0.5, 0.2, 0.2)])
        self.assertEqual(bad, 3)

    def test_empty_label_is_background(self):
        boxes, bad = crop_roi_init._read_boxes(
            FIXTURES / "empty_label.txt", 640, 480
        )
        self.assertEqual(boxes, [])
        self.assertEqual(bad, 0)

    def test_label_paths_nested_and_flat(self):
        root = ROOT_DIR
        image = root / "images" / "train" / "a.jpg"
        labels = root / "labels"
        candidates = crop_roi_init._label_candidates(image, root / "images", labels)
        self.assertEqual(candidates[0], labels / "train" / "a.txt")
        self.assertEqual(candidates[-1], labels / "a.txt")


if __name__ == "__main__":
    unittest.main()
