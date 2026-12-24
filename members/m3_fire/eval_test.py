# -*- coding: utf-8 -*-
"""成员 3 · test 集标准评测：输出 mAP@0.5、逐类召回率（由混淆矩阵反算）并落盘 JSON。

用法：
    python members/m3_fire/eval_test.py --weights results/m3/B1_no_neg/weights/best.pt \
        --data members/m3_fire/scene_b_neg.yaml --tag B1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="members/m3_fire/scene_b_neg.yaml")
    ap.add_argument("--tag", default="B1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=str(ROOT_DIR / "results/m3/eval"))
    args = ap.parse_args()

    from ultralytics import YOLO
    import torch

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data, split=args.split, imgsz=args.imgsz,
        conf=args.conf, device=device, plots=True, verbose=False,
        project=str(Path(args.out_dir)), name=vars_cache_guard(args.tag),
    )

    box = metrics.box
    names = metrics.names if isinstance(metrics.names, dict) else dict(enumerate(metrics.names))
    # ultralytics 的 box.r / box.p / box.ap50 均按 ap_class_index 对齐到类别
    idx_list = [int(i) for i in box.ap_class_index]
    recall_by_class = {
        names.get(i, str(i)): round(float(v), 4) for i, v in zip(idx_list, box.r)
    }

    result = {
        "tag": args.tag,
        "weights": str(args.weights),
        "split": args.split,
        "imgsz": args.imgsz,
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "per_class_recall": recall_by_class,
        "per_class_ap50": {
            names.get(i, str(i)): round(float(v), 4) for i, v in zip(idx_list, box.ap50)
        },
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def vars_cache_guard(tag: str) -> str:
    """ultralytics 的 project/name 目录名做一次清洗，避免带空格或中文。"""
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in tag) or "eval"


if __name__ == "__main__":
    main()
