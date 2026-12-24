"""生成成员 4 答辩截图：火情复核框 + 双载 Pose 骨骼与人数。

示例::

    python members/m4_verify/make_demo.py \
        --fire-image test_imgs/sunset.jpg \
        --fire-crop 120,80,340,280 \
        --ride-image test_imgs/double_ebike.jpg \
        --ride-bbox 80,180,620,700

不传 ``--fire-crop`` 时以整图做简化自测；不传 ``--ride-bbox`` 时按手册示意用全图。
实际答辩截图建议从一级检测结果里复制 fire 框 / ebike 框，保证输入与线上一致。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]


def _cv2_numpy():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise SystemExit("缺少 opencv-python，请先执行 pip install -r requirements.txt") from exc
    return cv2, np


def _imread(path: Path):
    cv2, np = _cv2_numpy()
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def _imwrite(path: Path, image) -> None:
    cv2, _ = _cv2_numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise SystemExit(f"写图失败: {path}")
    encoded.tofile(str(path))


def _parse_bbox(text: str) -> Optional[Tuple[float, float, float, float]]:
    try:
        values = [float(v) for v in text.replace("，", ",").split(",")]
    except ValueError:
        return None
    if len(values) != 4:
        return None
    return values[0], values[1], values[2], values[3]


def _resize_for_display(image, max_width: int = 1600):
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / float(width)
    cv2, _ = _cv2_numpy()
    return cv2.resize(image, (max_width, int(round(height * scale))))


def _draw_label(cv2, image, text: str, origin: Tuple[int, int], color) -> None:
    x, y = origin
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    y = max(y, th + baseline + 4)
    cv2.rectangle(image, (x, y - th - baseline - 4), (x + tw + 8, y + 2), color, -1)
    cv2.putText(
        image,
        text,
        (x + 4, y - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _import_verify():
    # 允许从仓库根目录或 members/m4_verify 目录直接运行。
    import sys

    root = str(ROOT_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)
    from members.m4_verify import verify

    return verify


def run_fire(args: argparse.Namespace, verify, output_dir: Path) -> Optional[Dict[str, Any]]:
    if not args.fire_image:
        return None
    # 权重缺失时 verify_roi 会 fail-open；这种情况不能拿来生成“拦截成功”截图。
    if not verify.get_status()["classifier"]["weight_exists"]:
        raise SystemExit(
            "缺少 weights/stage2_cls_best.pt，无法生成真实复核截图。"
            "请先运行 train_compare.py。"
        )
    cv2, _ = _cv2_numpy()
    image_path = Path(args.fire_image).expanduser()
    image = _imread(image_path)
    if image is None:
        raise SystemExit(f"无法读取图片: {image_path}")
    height, width = image.shape[:2]
    crop_box = _parse_bbox(args.fire_crop) if args.fire_crop else None
    if args.fire_crop and crop_box is None:
        raise SystemExit("--fire-crop 需要 x1,y1,x2,y2")

    if crop_box is None:
        x1, y1, x2, y2 = 0, 0, width, height
    else:
        bx1, by1, bx2, by2 = [int(v) for v in crop_box]
        x1, x2 = sorted((bx1, bx2))
        y1, y2 = sorted((by1, by2))
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
    crop = image[y1:y2, x1:x2]
    is_real, score = verify.verify_roi(crop, thresh=args.fire_thresh)
    with verify._cls_lock:
        if verify._cls_model is None:
            raise SystemExit(
                "分类模型未加载（缺少 ultralytics 或权重损坏），不能生成复核截图。"
            )

    canvas = _resize_for_display(image.copy())
    scale = canvas.shape[1] / float(width)
    bbox_color = (40, 180, 40) if is_real else (40, 40, 220)
    cv2.rectangle(
        canvas,
        (int(x1 * scale), int(y1 * scale)),
        (int(x2 * scale), int(y2 * scale)),
        bbox_color,
        3,
    )
    status = "REAL fire/smoke" if is_real else "REJECTED fake"
    _draw_label(
        cv2,
        canvas,
        f"{status} | real_score={score:.3f}",
        (int(x1 * scale), int(y1 * scale)),
        bbox_color,
    )
    out_path = output_dir / f"demo_fire_{image_path.stem}.jpg"
    _imwrite(out_path, canvas)
    print(f"[fire] is_real={is_real}, real_score={score:.3f} -> {out_path}")
    return {
        "image": str(image_path),
        "crop_xyxy": [x1, y1, x2, y2],
        "is_real": bool(is_real),
        "real_score": float(score),
        "output": str(out_path),
    }


def run_ride(args: argparse.Namespace, verify, output_dir: Path) -> Optional[Dict[str, Any]]:
    if not args.ride_image:
        return None
    cv2, _ = _cv2_numpy()
    image_path = Path(args.ride_image).expanduser()
    image = _imread(image_path)
    if image is None:
        raise SystemExit(f"无法读取图片: {image_path}")
    height, width = image.shape[:2]
    bbox = _parse_bbox(args.ride_bbox) if args.ride_bbox else None
    if args.ride_bbox and bbox is None:
        raise SystemExit("--ride-bbox 需要 x1,y1,x2,y2")
    if bbox is None:
        bbox = (0.0, height * 0.35, float(width), float(height))
    count = verify.count_riders(list(bbox), image, kpt_conf=args.kpt_conf)
    with verify._pose_lock:
        if verify._pose_model is None:
            raise SystemExit(
                "姿态模型未加载（缺少本地 yolo26n-pose.pt 且自动下载失败），"
                "不能生成双载截图。"
            )

    canvas = image.copy()
    # 用 Pose 在整图上画骨架，仅用于答辩可视化；计数仍走 ROI 几何约束。
    try:
        with verify._pose_lock:
            pose_model = verify._ensure_pose_loaded()
            if pose_model is not None:
                pose_result = pose_model.predict(
                    image,
                    imgsz=verify.POSE_IMGSZ,
                    conf=verify.POSE_PERSON_CONF,
                    verbose=False,
                )[0]
                plotted = pose_result.plot()
                if plotted is not None and plotted.shape[:2] == image.shape[:2]:
                    canvas = plotted
    except Exception as exc:  # 可视化失败不影响人数结果
        print(f"[ride] 骨架绘制跳过: {exc}")

    ex1, ey1, ex2, ey2 = [int(v) for v in bbox]
    color = (40, 40, 220) if count >= 2 else (40, 160, 40)
    cv2.rectangle(canvas, (ex1, ey1), (ex2, ey2), color, 3)
    _draw_label(
        cv2,
        canvas,
        f"riders_count={count} | {'DOUBLE RIDING' if count >= 2 else 'normal'}",
        (ex1, ey1),
        color,
    )
    out_path = output_dir / f"demo_ride_{image_path.stem}.jpg"
    _imwrite(out_path, canvas)
    print(f"[ride] riders_count={count} -> {out_path}")
    return {
        "image": str(image_path),
        "ebike_xyxy": list(bbox),
        "riders_count": int(count),
        "output": str(out_path),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="生成 M4 复核/双载答辩截图")
    parser.add_argument("--fire-image", default="", help="真火或夕阳/红灯测试图")
    parser.add_argument(
        "--fire-crop", default="", help="一级 fire 检测框 x1,y1,x2,y2；不传用整图"
    )
    parser.add_argument("--fire-thresh", type=float, default=0.5)
    parser.add_argument("--ride-image", default="", help="单人/双人骑行测试图")
    parser.add_argument(
        "--ride-bbox",
        default="",
        help="一级 ebike 检测框 x1,y1,x2,y2；不传按手册示意用全图下半部",
    )
    parser.add_argument("--kpt-conf", type=float, default=0.3)
    parser.add_argument(
        "--output-dir", default=str(ROOT_DIR / "results" / "m4"), help="截图输出目录"
    )
    args = parser.parse_args(argv)
    if not args.fire_image and not args.ride_image:
        parser.error("至少提供 --fire-image 或 --ride-image")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    verify = _import_verify()
    payload: Dict[str, Any] = {}
    fire_result = run_fire(args, verify, output_dir)
    ride_result = run_ride(args, verify, output_dir)
    if fire_result:
        payload["fire"] = fire_result
    if ride_result:
        payload["ride"] = ride_result
    (output_dir / "demo_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
