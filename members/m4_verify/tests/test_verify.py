"""成员 4 接口契约与几何逻辑单测（不依赖 torch/ultralytics 真实权重）。

运行（仓库根目录）：
    python -m unittest discover -s members/m4_verify/tests -v
"""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from members.m4_verify import verify  # noqa: E402


class FakeCpu:
    """模仿 torch tensor 的 detach/cpu/tolist 最小接口。"""

    def __init__(self, data):
        self.data = data

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.data


class FakeProbs:
    def __init__(self, data, top1=0, top1conf=0.0):
        self.data = FakeCpu(data)
        self.top1 = top1
        self.top1conf = top1conf


class FakeResult:
    def __init__(self, probs=None, names=None, keypoints=None):
        self.probs = probs
        self.names = names or {}
        self.keypoints = keypoints


class FakeKeypoints:
    def __init__(self, data):
        self.data = FakeCpu(data)


class FakeModel:
    def __init__(self, result, full_result=None, full_shape=None):
        self.result = result
        self.full_result = full_result
        self.full_shape = full_shape
        self.calls = 0

    def predict(self, image, **kwargs):
        self.calls += 1
        if (
            self.full_result is not None
            and self.full_shape is not None
            and tuple(image.shape[:2]) == tuple(self.full_shape)
        ):
            return [self.full_result]
        return [self.result]


def make_person(
    hip_xy=(200, 100),
    knee_xs=(195, 205),
    visible_conf=0.9,
):
    """构造 17 个 COCO 关键点（ROI 坐标系）。"""
    row = [[0.0, 0.0, 0.0] for _ in range(17)]
    for idx in (5, 6, 11, 12):
        row[idx] = [float(hip_xy[0]), float(hip_xy[1]), visible_conf]
    for idx, x in zip((13, 14, 15, 16), (knee_xs[0], knee_xs[1], knee_xs[0], knee_xs[1])):
        row[idx] = [float(x), float(hip_xy[1] + 60), visible_conf]
    return row


def make_posture_person(hip_xy=(200, 100), knee_dx=0, visible_conf=0.9):
    """完整可见的双腿；knee_dx=0 站立，knee_dx=45 屈膝骑乘。"""
    row = make_person(hip_xy=hip_xy, visible_conf=visible_conf)
    for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
        hx, hy = row[hip][0], row[hip][1]
        row[knee] = [hx + knee_dx, hy + 60, visible_conf]
        row[ankle] = [hx, hy + 120, visible_conf]
    return row


class ContractTest(unittest.TestCase):
    def test_verify_roi_signature(self):
        params = inspect.signature(verify.verify_roi).parameters
        self.assertEqual(list(params), ["crop_bgr", "thresh"])
        self.assertEqual(params["thresh"].default, 0.5)

    def test_count_riders_signature(self):
        params = inspect.signature(verify.count_riders).parameters
        self.assertEqual(list(params), ["ebike_xyxy", "img_bgr", "kpt_conf"])
        self.assertEqual(params["kpt_conf"].default, 0.3)

    def test_verify_roi_real(self):
        names = {0: "fake_bg", 1: "real_fire"}
        probs = FakeProbs([0.08, 0.92], top1=1, top1conf=0.92)
        model = FakeModel(FakeResult(probs=probs, names=names))
        crop = np.zeros((224, 224, 3), dtype=np.uint8)
        with mock.patch.multiple(
            verify, _cls_loaded=True, _cls_checked=True, _cls_model=model, _cls_error=None
        ):
            ok, score = verify.verify_roi(crop)
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 0.92, places=3)

    def test_verify_roi_rejects_fake_and_handles_class_order(self):
        names = {0: "real_fire", 1: "fake_bg"}
        probs = FakeProbs([0.05, 0.95], top1=1, top1conf=0.95)
        model = FakeModel(FakeResult(probs=probs, names=names))
        crop = np.ones((64, 64, 3), dtype=np.uint8)
        with mock.patch.multiple(
            verify, _cls_loaded=True, _cls_checked=True, _cls_model=model, _cls_error=None
        ):
            ok, score = verify.verify_roi(crop)
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.05, places=3)

    def test_verify_roi_fake_fire_name_is_negative(self):
        names = {0: "real_fire", 1: "fake_fire"}
        probs = FakeProbs([0.12, 0.88], top1=1, top1conf=0.88)
        model = FakeModel(FakeResult(probs=probs, names=names))
        with mock.patch.multiple(
            verify, _cls_loaded=True, _cls_checked=True, _cls_model=model, _cls_error=None
        ):
            ok, score = verify.verify_roi(np.zeros((32, 32, 3), dtype=np.uint8))
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.12, places=3)

    def test_verify_roi_threshold(self):
        names = {0: "fake_bg", 1: "real_fire"}
        probs = FakeProbs([0.4, 0.6], top1=1, top1conf=0.6)
        model = FakeModel(FakeResult(probs=probs, names=names))
        crop = np.zeros((32, 32, 3), dtype=np.uint8)
        with mock.patch.multiple(
            verify, _cls_loaded=True, _cls_checked=True, _cls_model=model, _cls_error=None
        ):
            self.assertTrue(verify.verify_roi(crop, thresh=0.55)[0])
            self.assertFalse(verify.verify_roi(crop, thresh=0.65)[0])

    def test_verify_roi_fail_open_without_model(self):
        with mock.patch.multiple(
            verify,
            _cls_loaded=True,
            _cls_checked=True,
            _cls_model=None,
            _cls_error="missing",
        ):
            ok, score = verify.verify_roi(np.zeros((10, 10, 3), dtype=np.uint8))
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_verify_roi_empty_input(self):
        with mock.patch.multiple(
            verify, _cls_loaded=True, _cls_checked=True, _cls_model=None
        ):
            self.assertEqual(verify.verify_roi(None), (True, 1.0))


class RiderTest(unittest.TestCase):
    def setUp(self):
        # 原图 600x400，车框 [100,150,400,300] -> 400x400 ROI 以 (55,22) 为原点。
        self.image = np.zeros((400, 600, 3), dtype=np.uint8)
        self.bbox = [100.0, 150.0, 400.0, 300.0]

    def _count(self, people):
        result = FakeResult(keypoints=FakeKeypoints(people))
        # 默认让原图回退分支返回空；若测试计数不足 2，回退不会凭空添人。
        model = FakeModel(
            result,
            full_result=FakeResult(keypoints=None),
            full_shape=self.image.shape[:2],
        )
        with mock.patch.multiple(
            verify,
            _pose_checked=True,
            _pose_model=model,
            _pose_error=None,
            _pose_source="fake",
        ):
            return verify.count_riders(self.bbox, self.image, kpt_conf=0.3)

    def test_counts_one_rider(self):
        self.assertEqual(self._count([make_person()]), 1)

    def test_counts_double_riding(self):
        self.assertEqual(
            self._count([make_person(hip_xy=(200, 100)), make_person(hip_xy=(320, 100))]),
            2,
        )

    def test_full_image_fallback_recovers_overlapping_rider(self):
        primary = FakeResult(keypoints=FakeKeypoints([make_person(hip_xy=(200, 100))]))
        # 原图坐标系下有两个骑乘者（换算到 ROI 坐标后分别约在 (195,88) 和 (275,88)）。
        full = FakeResult(
            keypoints=FakeKeypoints(
                [make_person(hip_xy=(250, 210)), make_person(hip_xy=(330, 210))]
            )
        )
        model = FakeModel(primary, full_result=full, full_shape=self.image.shape[:2])
        with mock.patch.multiple(
            verify,
            _pose_checked=True,
            _pose_model=model,
            _pose_error=None,
            _pose_source="fake",
        ):
            self.assertEqual(verify.count_riders(self.bbox, self.image, kpt_conf=0.3), 2)

    def test_ignores_person_outside_vehicle_width(self):
        self.assertEqual(self._count([make_person(hip_xy=(380, 100))]), 0)

    def test_ignores_low_confidence_keypoints(self):
        self.assertEqual(self._count([make_person(visible_conf=0.2)]), 0)

    def test_ignores_pedestrian_with_legs_outside(self):
        self.assertEqual(self._count([make_person(hip_xy=(200, 100), knee_xs=(-60, -55))]), 0)

    def test_rejects_upright_straight_leg_pedestrian(self):
        self.assertEqual(self._count([make_posture_person(knee_dx=0)]), 0)

    def test_accepts_seated_bent_knee_rider(self):
        self.assertEqual(self._count([make_posture_person(knee_dx=45)]), 1)

    def test_missing_keypoints_returns_zero(self):
        result = FakeResult(keypoints=None)
        with mock.patch.multiple(
            verify,
            _pose_checked=True,
            _pose_model=FakeModel(result),
            _pose_error=None,
        ):
            self.assertEqual(verify.count_riders(self.bbox, self.image), 0)

    def test_invalid_bbox_returns_zero(self):
        self.assertEqual(verify.count_riders([1, 2, 3], self.image), 0)
        self.assertEqual(verify.count_riders([1, 2, 1, 2], self.image), 0)

    def test_pose_model_missing_returns_zero(self):
        with mock.patch.multiple(
            verify, _pose_checked=True, _pose_model=None, _pose_error="missing"
        ):
            self.assertEqual(verify.count_riders(self.bbox, self.image), 0)


class RidingHelmetFilterTest(unittest.TestCase):
    def test_rider_above_two_wheeler_matches(self):
        # vehicle: w=200, h=200 -> riding zone x:[70, 330], y:[130, 510]
        vehicle = [100.0, 300.0, 300.0, 500.0]
        # head center: (200, 200) -> inside riding zone
        head = [175.0, 175.0, 225.0, 225.0]
        ok, matched = verify.filter_riding_no_helmet(head, [vehicle])
        self.assertTrue(ok)
        self.assertEqual(matched, [100.0, 300.0, 300.0, 500.0])

    def test_pedestrian_beside_vehicle_filtered_out(self):
        vehicle = [100.0, 300.0, 300.0, 500.0]
        # head center: (420, 200) -> far to the right of riding zone x:[70, 330]
        head = [395.0, 175.0, 445.0, 225.0]
        ok, matched = verify.filter_riding_no_helmet(head, [vehicle])
        self.assertFalse(ok)
        self.assertIsNone(matched)

    def test_pedestrian_with_no_vehicles_filtered_out(self):
        head = [175.0, 175.0, 225.0, 225.0]
        ok, matched = verify.filter_riding_no_helmet(head, [])
        self.assertFalse(ok)
        self.assertIsNone(matched)

    def test_head_above_riding_zone_filtered_out(self):
        vehicle = [100.0, 300.0, 300.0, 500.0]
        # zone top zy1 = 300 - 0.85 * 200 = 130; head center y = 100
        head = [175.0, 80.0, 225.0, 120.0]
        ok, matched = verify.filter_riding_no_helmet(head, [vehicle])
        self.assertFalse(ok)
        self.assertIsNone(matched)

    def test_multiple_vehicles_matches_correct_one(self):
        v1 = [100.0, 300.0, 260.0, 460.0]
        v2 = [500.0, 320.0, 680.0, 500.0]
        head = [560.0, 240.0, 620.0, 290.0]
        ok, matched = verify.filter_riding_no_helmet(head, [v1, v2])
        self.assertTrue(ok)
        self.assertEqual(matched, [500.0, 320.0, 680.0, 500.0])

    def test_invalid_or_degenerate_boxes_safe(self):
        valid_head = [175.0, 175.0, 225.0, 225.0]
        valid_vehicle = [100.0, 300.0, 300.0, 500.0]
        self.assertEqual(verify.filter_riding_no_helmet([1, 2, 3], [valid_vehicle]), (False, None))
        self.assertEqual(verify.filter_riding_no_helmet([20, 20, 10, 10], [valid_vehicle]), (False, None))
        self.assertEqual(
            verify.filter_riding_no_helmet(
                [float("nan"), 0.0, 10.0, 10.0], [valid_vehicle]
            ),
            (False, None),
        )
        self.assertEqual(
            verify.filter_riding_no_helmet(valid_head, [[1, 2], [10, 10, 10, 10], [float("inf"), 0, 100, 100]]),
            (False, None),
        )


if __name__ == "__main__":
    unittest.main()
