# -*- coding: utf-8 -*-
"""成员 3 · 纯负样本误报压测：B1 vs B2 谁更爱「瞎报警」。

在 `datasets/hard_neg_eval/`（训练时完全没有见过的纯背景图）上分别跑 B1 / B2，
统计「至少命中一个框」的图片数 = 误报张数，并自动保存 B1 误报但 B2 干净的对比拼图。

用法（仓库根目录执行）：
    python members/m3_fire/eval_false_positive.py \
        --b1 results/m3/B1_no_neg/weights/best.pt \
        --b2 results/m3/B2_neg_hprotect/weights/best.pt \
        --neg-dir datasets/hard_neg_eval --conf 0.35
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def pick_device() -> str:
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1", default=str(ROOT_DIR / "results/m3/B1_no_neg/weights/best.pt"))
    ap.add_argument("--b2", default=str(ROOT_DIR / "results/m3/B2_neg_hprotect/weights/best.pt"))
    ap.add_argument("--neg-dir", default=str(ROOT_DIR / "datasets/hard_neg_eval"))
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--conf-sweep", default="0.25,0.35,0.50",
                    help="额外统计的置信度阈值，逗号分隔")
    ap.add_argument("--out-dir", default=str(ROOT_DIR / "results/m3/fp_compare"))
    args = ap.parse_args()

    from ultralytics import YOLO

    neg_dir = Path(args.neg_dir)
    imgs = [p for p in sorted(neg_dir.glob("*")) if p.suffix.lower() in IMG_EXT]
    if not imgs:
        raise SystemExit(f"[ERR] {neg_dir} 下没有图片，请先运行 prepare_scene_b.py")

    device = pick_device()
    print(f"[INFO] 误报压测图 {len(imgs)} 张 | device={device} | conf={args.conf}")
    m1, m2 = YOLO(args.b1), YOLO(args.b2)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    thresholds = [args.conf] + [float(x) for x in args.conf_sweep.split(",") if x.strip()]
    thresholds = sorted(set(thresholds))
    fp = {t: {"b1": 0, "b2": 0} for t in thresholds}
    saved = 0
    detail = []

    for p in imgs:
        im = cv2.imread(str(p))
        if im is None:
            continue
        r1 = m1.predict(im, conf=args.conf, imgsz=640, device=device, verbose=False)[0]
        r2 = m2.predict(im, conf=args.conf, imgsz=640, device=device, verbose=False)[0]
        b1_hit, b2_hit = len(r1.boxes) > 0, len(r2.boxes) > 0
        fp[args.conf]["b1"] += int(b1_hit)
        fp[args.conf]["b2"] += int(b2_hit)
        detail.append(
            {
                "image": p.name,
                "b1_hit": bool(b1_hit),
                "b2_hit": bool(b2_hit),
                "b1_conf": [round(float(x), 3) for x in r1.boxes.conf.tolist()],
                "b2_conf": [round(float(x), 3) for x in r2.boxes.conf.tolist()],
            }
        )

        # 其它阈值只做计数（复用同一批推理结果，避免重复跑模型）
        for t in thresholds:
            if t == args.conf:
                continue
            fp[t]["b1"] += int(any(c >= t for c in r1.boxes.conf.tolist()))
            fp[t]["b2"] += int(any(c >= t for c in r2.boxes.conf.tolist()))

        if b1_hit and not b2_hit and saved < 10:
            left, right = r1.plot(), r2.plot()
            h = min(left.shape[0], right.shape[0])
            left, right = left[:h], right[:h]
            cv2.putText(left, "B1 no-neg: FALSE ALARM", (14, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(right, "B2 +neg+HSV: CLEAN", (14, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 180, 0), 2, cv2.LINE_AA)
            canvas = np.hstack([left, right])
            cv2.imwrite(str(out_dir / f"fpfix_{p.stem}.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            saved += 1

    n = len(imgs)
    summary = {
        "neg_images": n,
        "conf": args.conf,
        "b1_false_alarm_images": fp[args.conf]["b1"],
        "b2_false_alarm_images": fp[args.conf]["b2"],
        "b1_false_alarm_rate": round(fp[args.conf]["b1"] / max(n, 1), 3),
        "b2_false_alarm_rate": round(fp[args.conf]["b2"] / max(n, 1), 3),
        "sweep": {str(t): {"b1": fp[t]["b1"], "b2": fp[t]["b2"]} for t in thresholds},
        "saved_compare_images": saved,
        "detail": detail,
    }
    (out_dir / "fp_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n测试负样本总数: {n}")
    print(f"B1 误报图片数: {summary['b1_false_alarm_images']} ({summary['b1_false_alarm_rate']*100:.1f}%)")
    print(f"B2 误报图片数: {summary['b2_false_alarm_images']} ({summary['b2_false_alarm_rate']*100:.1f}%)")
    for t in thresholds:
        print(f"  conf={t:.2f}  B1={fp[t]['b1']}  B2={fp[t]['b2']}")
    print(f"经典抑误报对比图已保存 {saved} 张 -> {out_dir}")


if __name__ == "__main__":
    main()
