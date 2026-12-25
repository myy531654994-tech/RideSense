"""二级误报复核与零样本双载判定（成员 4 对外契约模块）。

本模块由成员 6 的 Flask 后台按需调用，**不要在 import 时加载模型**：

    from members.m4_verify.verify import verify_roi, count_riders

接口契约
--------
``verify_roi(crop_bgr, thresh=0.5) -> (bool, float)``
    二级 ROI 分类器识别 ``real_fire`` / ``fake_bg``，返回是否真实火情及分数。

``count_riders(ebike_xyxy, img_bgr, kpt_conf=0.3) -> int``
    在电瓶车框周围裁剪人物 ROI，用官方 COCO-Pose 模型零样本人头/躯干关键点，
    通过“髋/肩锚点落在车宽内 + 下半身一致性”统计有效骑乘人数。

设计约定
--------
1. 模型延迟加载，且失败时 **fail-open**：复核模型缺失/推理异常时保留一级告警，
   宁可多报也不静默漏掉真实火情。双载模块异常时返回 0，不阻断一级检测。
2. 不修改一级模型，不额外下载分类器权重。Pose 权重优先从本地 ``weights/`` 查找，
   找不到时才交给 Ultralytics 自动下载。
3. 兼容二分类 ImageFolder 的任意类别顺序，使用概率而非仅 top-1 名称打分。
"""

from __future__ import annotations

import logging
import math
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
CLS_WEIGHT = ROOT_DIR / "weights" / "stage2_cls_best.pt"
DEFAULT_POSE_MODEL = "yolo26n-pose.pt"
POSE_PERSON_CONF = 0.30
# 640 输入在前后排乘员重叠时容易把第二个人漏掉；960 对人物骨架更稳。
# 仍可通过环境变量覆盖，便于在低算力设备上退回 640。
POSE_IMGSZ = 960
try:
    POSE_IMGSZ = max(256, int(os.environ.get("RIDESENSE_POSE_IMGSZ", "960")))
except ValueError:
    POSE_IMGSZ = 960
# 站立路人通常髋部相对车框偏高、双腿接近伸直；骑乘者膝盖明显弯曲。
RIDER_HIP_MAX_FRACTION = 0.30
STANDING_KNEE_MIN_ANGLE = 150.0

# 分类文件夹/类别名的语义约定；先判断负类，避免 "fake_fire" 被 fire 命中。
_POSITIVE_HINTS = ("real", "fire", "smoke", "positive", "true", "flame")
_NEGATIVE_HINTS = ("fake", "background", "bg", "negative", "neg", "non")

_logger = logging.getLogger(__name__)
_cls_model: Any = None
_cls_loaded = False
_cls_checked = False
_cls_error: Optional[str] = None
_pose_model: Any = None
_pose_checked = False
_pose_error: Optional[str] = None
_pose_source: Optional[str] = None
_cls_lock = threading.Lock()
_pose_lock = threading.Lock()


# ---------------------------------------------------------------------------
# 模型加载（全部延迟）
# ---------------------------------------------------------------------------
def _cls_weight_path() -> Path:
    override = os.environ.get("RIDESENSE_CLS_WEIGHT")
    return Path(override).expanduser() if override else CLS_WEIGHT


def _resolve_pose_source() -> str:
    """优先本地权重，避免答辩现场无外网时卡在下载。"""
    explicit = os.environ.get("RIDESENSE_POSE_WEIGHT")
    if explicit:
        return explicit
    candidates = (
        ROOT_DIR / "weights" / "yolo26n-pose.pt",
        Path.cwd() / "yolo26n-pose.pt",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return os.environ.get("RIDESENSE_POSE_MODEL", DEFAULT_POSE_MODEL)


def _new_yolo(weight: str):
    from ultralytics import YOLO

    return YOLO(weight)


def _ensure_cls_loaded() -> Any:
    """在持有 _cls_lock 时调用。"""
    global _cls_model, _cls_loaded, _cls_checked, _cls_error
    if _cls_loaded:
        return _cls_model
    _cls_loaded = True
    _cls_checked = True
    weight = _cls_weight_path()
    if not weight.is_file():
        _cls_error = f"分类权重不存在: {weight}"
        _logger.error(_cls_error)
        return None
    try:
        _cls_model = _new_yolo(str(weight))
    except Exception as exc:  # 缺少 ultralytics / 权重损坏 / 显存异常
        _cls_error = f"加载分类权重失败: {exc}"
        _logger.exception(_cls_error)
        _cls_model = None
    return _cls_model


def _ensure_pose_loaded() -> Any:
    """在持有 _pose_lock 时调用。"""
    global _pose_model, _pose_checked, _pose_error, _pose_source
    if _pose_checked:
        return _pose_model
    _pose_checked = True
    _pose_source = _resolve_pose_source()
    try:
        _pose_model = _new_yolo(_pose_source)
    except Exception as exc:
        _pose_error = f"加载姿态权重失败 ({_pose_source}): {exc}"
        _logger.exception(_pose_error)
        _pose_model = None
    return _pose_model


def get_status() -> Dict[str, Any]:
    """返回模块装配状态，供 Flask ``/api/health`` 或答辩排错使用（不触发下载）。"""
    weight = _cls_weight_path()
    pose_source = _resolve_pose_source()
    pose_path = Path(pose_source)
    return {
        "classifier": {
            "weight": str(weight),
            "weight_exists": weight.is_file(),
            "loaded": _cls_loaded,
            "ready": weight.is_file(),
            "error": _cls_error,
        },
        "pose": {
            "source": pose_source,
            "local_weight_exists": pose_path.is_file(),
            "loaded": _pose_checked,
            "ready": _pose_model is not None if _pose_checked else True,
            "error": _pose_error,
        },
    }


def get_verify_status() -> Dict[str, bool]:
    """兼容成员 6 server.py 的本地资产可用性查询接口（不触发下载或加载）。"""
    st = get_status()
    return {
        "classifier_available": bool(st["classifier"]["weight_exists"]),
        "pose_available": bool(st["pose"]["local_weight_exists"]),
    }


# ---------------------------------------------------------------------------
# 二级火情/烟雾 ROI 复核
# ---------------------------------------------------------------------------
def _names_mapping(result: Any, model: Any) -> Dict[int, str]:
    names = getattr(result, "names", None)
    if names is None:
        names = getattr(model, "names", None)
    if isinstance(names, dict):
        out: Dict[int, str] = {}
        for key, value in names.items():
            try:
                out[int(key)] = str(value)
            except (TypeError, ValueError):
                continue
        return out
    if isinstance(names, (list, tuple)):
        return {idx: str(value) for idx, value in enumerate(names)}
    return {}


def _to_values(data: Any) -> List[float]:
    if data is None:
        return []
    if hasattr(data, "detach"):
        data = data.detach()
    if hasattr(data, "cpu"):
        data = data.cpu()
    if hasattr(data, "tolist"):
        data = data.tolist()
    if isinstance(data, (int, float)):
        return [float(data)]
    values: List[float] = []

    def _flatten(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            for sub in item:
                _flatten(sub)
        else:
            values.append(float(item))

    _flatten(data)
    return values


def _is_negative_name(name: str) -> bool:
    normalized = name.strip().lower().replace("-", "_")
    return any(hint in normalized for hint in _NEGATIVE_HINTS)


def _is_positive_name(name: str) -> bool:
    normalized = name.strip().lower().replace("-", "_")
    return any(hint in normalized for hint in _POSITIVE_HINTS)


def _real_score(result: Any, model: Any) -> float:
    """把分类概率转成 real_fire 概率，兼容类别顺序/名称变化。"""
    probs = getattr(result, "probs", None)
    if probs is None:
        raise ValueError("分类器结果缺少 probs")

    values = _to_values(getattr(probs, "data", None))
    names = _names_mapping(result, model)

    positive_idx: List[int] = []
    negative_idx: List[int] = []
    for idx, name in names.items():
        if _is_negative_name(name):
            negative_idx.append(idx)
        elif _is_positive_name(name):
            positive_idx.append(idx)

    if positive_idx:
        valid = [idx for idx in positive_idx if 0 <= idx < len(values)]
        if valid:
            score = sum(values[idx] for idx in valid)
            return min(1.0, max(0.0, float(score)))
    if negative_idx:
        valid = [idx for idx in negative_idx if 0 <= idx < len(values)]
        if valid:
            score = 1.0 - sum(values[idx] for idx in valid)
            return min(1.0, max(0.0, float(score)))

    # 没有可识别名称时，退回 Ultralytics 的 top1 结果。
    top_conf = float(getattr(probs, "top1conf", 0.0))
    top1 = int(getattr(probs, "top1", 0))
    top_name = names.get(top1, "")
    if _is_negative_name(top_name):
        return min(1.0, max(0.0, 1.0 - top_conf))
    return min(1.0, max(0.0, top_conf))


def verify_roi(crop_bgr, thresh: float = 0.5) -> Tuple[bool, float]:
    """二级 ROI 复核：过滤夕阳、红灯、白雾等一级误报框。

    Parameters
    ----------
    crop_bgr:
        OpenCV BGR 格式裁剪小图。
    thresh:
        认定为真实目标的最低概率阈值，默认 0.5。

    Returns
    -------
    (is_real, real_score)
        模型缺失或推理失败时返回 ``(True, 1.0)``（fail-open，保留告警）。
    """
    if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
        return True, 1.0
    try:
        threshold = float(thresh)
    except (TypeError, ValueError):
        threshold = 0.5
    if not math.isfinite(threshold):
        threshold = 0.5

    with _cls_lock:
        model = _ensure_cls_loaded()
        if model is None:
            return True, 1.0
        try:
            result = model.predict(crop_bgr, imgsz=224, verbose=False)[0]
            score = _real_score(result, model)
        except Exception as exc:
            _logger.warning("二级复核推理失败，已放行: %s", exc)
            return True, 1.0
    return bool(score >= threshold), round(score, 3)


# ---------------------------------------------------------------------------
# 零样本双载人数判定
# ---------------------------------------------------------------------------
def _visible(row: Sequence[Any], idx: int, kpt_conf: float) -> bool:
    return float(row[idx][2]) >= kpt_conf


def _anchor(row: Sequence[Any], kpt_conf: float) -> Optional[Tuple[float, float]]:
    """优先双髋，遮挡时退化到双肩；返回相对 ROI 的锚点。"""
    hip_xs = [float(row[i][0]) for i in (11, 12) if _visible(row, i, kpt_conf)]
    hip_ys = [float(row[i][1]) for i in (11, 12) if _visible(row, i, kpt_conf)]
    if hip_xs:
        return sum(hip_xs) / len(hip_xs), sum(hip_ys) / len(hip_ys)
    shoulder_xs = [float(row[i][0]) for i in (5, 6) if _visible(row, i, kpt_conf)]
    shoulder_ys = [float(row[i][1]) for i in (5, 6) if _visible(row, i, kpt_conf)]
    if shoulder_xs:
        return sum(shoulder_xs) / len(shoulder_xs), sum(shoulder_ys) / len(shoulder_ys)
    return None


def _knee_angle(
    row: Sequence[Any], hip: int, knee: int, ankle: int, kpt_conf: float
) -> Optional[float]:
    """返回一条腿的膝角（度）；关键点缺失或肢体过短时返回 None。"""
    if not all(_visible(row, idx, kpt_conf) for idx in (hip, knee, ankle)):
        return None
    hx, hy = float(row[hip][0]), float(row[hip][1])
    kx, ky = float(row[knee][0]), float(row[knee][1])
    ax, ay = float(row[ankle][0]), float(row[ankle][1])
    v1 = (hx - kx, hy - ky)
    v2 = (ax - kx, ay - ky)
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 < 2.0 or n2 < 2.0:
        return None
    cosine = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cosine))


def _count_from_keypoints(
    keypoints: Any,
    roi_offset: Tuple[int, int],
    ebike: Tuple[float, float, float, float],
    kpt_conf: float,
) -> int:
    if keypoints is None:
        return 0
    if hasattr(keypoints, "cpu"):
        keypoints = keypoints.cpu()
    if hasattr(keypoints, "numpy"):
        keypoints = keypoints.numpy()
    if hasattr(keypoints, "tolist"):
        keypoints = keypoints.tolist()
    if not isinstance(keypoints, (list, tuple)) or not keypoints:
        return 0

    ex1, ey1, ex2, ey2 = ebike
    ew, eh = max(ex2 - ex1, 1.0), max(ey2 - ey1, 1.0)
    rx, ry = roi_offset
    x_lo, x_hi = ex1 - 0.10 * ew, ex2 + 0.10 * ew
    y_lo, y_hi = ey1 - 0.65 * eh, ey2 + 0.10 * eh

    riders = 0
    for row in keypoints:
        if not isinstance(row, (list, tuple)) or len(row) < 17:
            continue
        visible = [i for i in range(17) if float(row[i][2]) >= kpt_conf]
        # 至少两个可见关键点，避免把单点噪声当作一个人。
        if len(visible) < 2:
            continue
        anchor = _anchor(row, kpt_conf)
        if anchor is None:
            continue
        anchor_x, anchor_y = anchor[0] + rx, anchor[1] + ry
        if not (x_lo <= anchor_x <= x_hi and y_lo <= anchor_y <= y_hi):
            continue

        # 下半身一致性：若双膝/双踝可见，至少一个应落在车宽内，
        # 用于排除站在车旁、躯干恰好贴近车宽的路人。
        lower = [i for i in (13, 14, 15, 16) if float(row[i][2]) >= kpt_conf]
        if lower:
            lower_xs = [float(row[i][0]) + rx for i in lower]
            if not any(x_lo <= x <= x_hi for x in lower_xs):
                continue

        # 姿态辅助：骑乘者膝盖明显弯曲；站立路人即使髋部靠近车宽，
        # 往往直立、膝角接近 180°。只在腿部完整可见时启用，避免遮挡误杀。
        hip_ys = [
            float(row[i][1]) + ry for i in (11, 12) if _visible(row, i, kpt_conf)
        ]
        knee_angles = [
            angle
            for angle in (
                _knee_angle(row, 11, 13, 15, kpt_conf),
                _knee_angle(row, 12, 14, 16, kpt_conf),
            )
            if angle is not None
        ]
        if hip_ys and knee_angles:
            hip_fraction = (sum(hip_ys) / len(hip_ys) - ey1) / eh
            if (
                hip_fraction < RIDER_HIP_MAX_FRACTION
                and min(knee_angles) >= STANDING_KNEE_MIN_ANGLE
            ):
                continue
        riders += 1
    return riders


def count_riders(
    ebike_xyxy: List[float], img_bgr, kpt_conf: float = 0.3
) -> int:
    """零样本姿态判定骑行人数（排除明显站立在车旁的路人）。

    Parameters
    ----------
    ebike_xyxy:
        一级检出的电瓶车框 ``[x1, y1, x2, y2]``。
    img_bgr:
        完整原图（BGR）。
    kpt_conf:
        关键点最低置信度。

    Returns
    -------
    int
        有效骑行人数；``>= 2`` 可由 Flask 追加 P2 ``double_riding`` 告警。
    """
    if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
        return 0
    try:
        x1, y1, x2, y2 = [float(v) for v in ebike_xyxy]
    except (TypeError, ValueError):
        return 0
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return 0
    try:
        height, width = int(img_bgr.shape[0]), int(img_bgr.shape[1])
    except Exception:
        return 0
    if width <= 0 or height <= 0:
        return 0

    # 把越界框裁剪到图内；完全在画面外则直接返回。
    ex1, ey1 = max(0.0, min(x1, x2)), max(0.0, min(y1, y2))
    ex2, ey2 = min(float(width), max(x1, x2)), min(float(height), max(y1, y2))
    if ex2 - ex1 < 2.0 or ey2 - ey1 < 2.0:
        return 0
    ew, eh = ex2 - ex1, ey2 - ey1

    rx1 = max(int(ex1 - 0.15 * ew), 0)
    ry1 = max(int(ey1 - 0.85 * eh), 0)
    rx2 = min(int(math.ceil(ex2 + 0.15 * ew)), width)
    ry2 = min(int(math.ceil(ey2 + 0.05 * eh)), height)
    roi = img_bgr[ry1:ry2, rx1:rx2]
    if roi is None or getattr(roi, "size", 0) == 0:
        return 0

    with _pose_lock:
        model = _ensure_pose_loaded()
        if model is None:
            return 0
        try:
            result = model.predict(
                roi, imgsz=POSE_IMGSZ, conf=POSE_PERSON_CONF, verbose=False
            )[0]
            keypoints = getattr(getattr(result, "keypoints", None), "data", None)
            count = _count_from_keypoints(
                keypoints, (rx1, ry1), (ex1, ey1, ex2, ey2), float(kpt_conf)
            )
            # 重叠双载时，裁得很紧的 ROI 可能只检出前排；若计数不足 2，
            # 用原图再复核一次，并用同一车宽/骑乘高度几何约束过滤路人。
            roi_is_full = rx1 == 0 and ry1 == 0 and rx2 == width and ry2 == height
            if count < 2 and not roi_is_full:
                full_result = model.predict(
                    img_bgr, imgsz=POSE_IMGSZ, conf=POSE_PERSON_CONF, verbose=False
                )[0]
                full_keypoints = getattr(
                    getattr(full_result, "keypoints", None), "data", None
                )
                full_count = _count_from_keypoints(
                    full_keypoints, (0, 0), (ex1, ey1, ex2, ey2), float(kpt_conf)
                )
                count = max(count, full_count)
            return count
        except Exception as exc:
            _logger.warning("姿态双载判定失败，人数按 0 处理: %s", exc)
            return 0


# ---------------------------------------------------------------------------
# 骑行头盔空间关联过滤（“有车才判头盔”）
# ---------------------------------------------------------------------------
def filter_riding_no_helmet(
    head_xyxy: Sequence[float],
    vehicle_boxes: Sequence[Sequence[float]],
    expand_up: float = 0.85,
    expand_x: float = 0.15,
    expand_down: float = 0.05,
) -> Tuple[bool, Optional[List[float]]]:
    """判断未戴头盔框是否落在任一两轮车的有效骑行区内。

    将每个两轮车框按与 ``count_riders()`` 相同的几何比例向上外扩
    ``expand_up * 车高``（默认 0.85）、左右各外扩 ``expand_x * 车宽``（默认 0.15）、
    向下外扩 ``expand_down * 车高``（默认 0.05）作为“有效骑行区”，
    仅保留中心点落在区域内的 ``no_helmet`` 框，过滤步行路人。

    Returns
    -------
    (is_rider, matched_vehicle_xyxy)
        匹配到两轮车时返回 ``(True, [x1, y1, x2, y2])``，否则 ``(False, None)``。
    """
    try:
        hx1, hy1, hx2, hy2 = [float(v) for v in head_xyxy]
    except (TypeError, ValueError):
        return False, None
    if not all(math.isfinite(v) for v in (hx1, hy1, hx2, hy2)):
        return False, None
    if hx2 <= hx1 or hy2 <= hy1:
        return False, None

    cx = (hx1 + hx2) / 2.0
    cy = (hy1 + hy2) / 2.0

    for vbox in vehicle_boxes or ():
        try:
            a, b, c, d = [float(v) for v in vbox]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (a, b, c, d)):
            continue
        vx1, vx2 = min(a, c), max(a, c)
        vy1, vy2 = min(b, d), max(b, d)
        vw, vh = vx2 - vx1, vy2 - vy1
        if vw < 2.0 or vh < 2.0:
            continue

        zx1 = vx1 - expand_x * vw
        zy1 = vy1 - expand_up * vh
        zx2 = vx2 + expand_x * vw
        zy2 = vy2 + expand_down * vh
        if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
            return True, [round(vx1, 1), round(vy1, 1), round(vx2, 1), round(vy2, 1)]

    return False, None


# ---------------------------------------------------------------------------
# 命令行自测（与手册中的调用方式兼容）
# ---------------------------------------------------------------------------
def _parse_bbox(text: str) -> Optional[Tuple[float, float, float, float]]:
    try:
        parts = [float(v) for v in text.replace("，", ",").split(",")]
    except (TypeError, ValueError):
        return None
    if len(parts) != 4:
        return None
    return parts[0], parts[1], parts[2], parts[3]


def _main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="成员 4 verify.py 独立自测")
    parser.add_argument("image", help="测试图片路径")
    parser.add_argument(
        "--crop",
        default="",
        help="二级复核裁剪框 x1,y1,x2,y2；不传时用整图（自测可如此简化）",
    )
    parser.add_argument(
        "--bbox",
        default="",
        help="电瓶车框 x1,y1,x2,y2；不传时沿用手册示意：全图下半部",
    )
    parser.add_argument("--thresh", type=float, default=0.5)
    parser.add_argument("--kpt-conf", type=float, default=0.3)
    args = parser.parse_args(argv)

    try:
        import cv2
    except ImportError:
        print("缺少 opencv-python，请先 pip install -r requirements.txt")
        return 2
    try:
        import numpy as np

        image = cv2.imdecode(
            np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR
        )
    except Exception as exc:
        print(f"读取图片失败: {exc}")
        return 1
    if image is None:
        print(f"读取图片失败: {args.image}")
        return 1

    h, w = image.shape[:2]
    crop = image
    if args.crop:
        box = _parse_bbox(args.crop)
        if box is None:
            print("--crop 需要 x1,y1,x2,y2")
            return 2
        cx1, cy1, cx2, cy2 = [int(v) for v in box]
        crop = image[max(cy1, 0) : min(cy2, h), max(cx1, 0) : min(cx2, w)]
    ok, score = verify_roi(crop, thresh=args.thresh)

    bbox = _parse_bbox(args.bbox) if args.bbox else None
    if bbox is None:
        if args.bbox:
            print("--bbox 需要 x1,y1,x2,y2")
            return 2
        bbox = (0.0, h * 0.35, float(w), float(h))
    count = count_riders(list(bbox), image, kpt_conf=args.kpt_conf)
    print(f"[verify_roi] is_real={ok}, real_score={score}")
    print(f"[count_riders] riders_count={count}")
    return 0


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python members/m4_verify/verify.py <测试图片路径>")
        print("示例: python members/m4_verify/verify.py test_imgs/fire.jpg")
        sys.exit(0)
    sys.exit(_main())
