# -*- coding: utf-8 -*-
"""成员 3 · 一键跑完 B1 / B2 对照实验（训练 → test 评测 → 纯负样本误报压测）。

用法（仓库根目录）：
    python members/m3_fire/train_b1_b2.py                     # 默认 40 epochs / batch 8（4GB 显存安全档）
    python members/m3_fire/train_b1_b2.py --epochs 60 --batch 16
    python members/m3_fire/train_b1_b2.py --only B2           # 只跑 B2

两组实验的**唯一差异**（严格的消融控制）：
    B1: scene_b_noneg.yaml + 默认增强
    B2: scene_b_neg.yaml   + hsv_h=0.003 hsv_s=0.4 hsv_v=0.4 + close_mosaic=10
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
M3_DIR = ROOT_DIR / "members" / "m3_fire"
RESULTS = ROOT_DIR / "results" / "m3"

EXPERIMENTS = {
    "B1": {
        "name": "B1_no_neg",
        "data": "members/m3_fire/scene_b_noneg.yaml",
        "extra": {},
    },
    "B2": {
        "name": "B2_neg_hprotect",
        "data": "members/m3_fire/scene_b_neg.yaml",
        "extra": {"hsv_h": 0.003, "hsv_s": 0.4, "hsv_v": 0.4, "close_mosaic": 10},
    },
}


def run_train(tag: str, args) -> Path:
    from ultralytics import YOLO

    exp = EXPERIMENTS[tag]
    model_path = args.model
    print(f"\n===== [{tag}] 开始训练：{exp['name']} | data={exp['data']} =====")
    t0 = time.time()
    model = YOLO(model_path)
    kwargs = dict(
        data=exp["data"],
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=42,
        patience=args.patience,
        project=str(RESULTS),
        name=exp["name"],
        exist_ok=True,
        plots=True,
        deterministic=True,
        cache="ram",
        **exp["extra"],
    )
    model.train(**kwargs)
    best = RESULTS / exp["name"] / "weights" / "best.pt"
    print(f"[{tag}] 训练结束，用时 {(time.time()-t0)/60:.1f} min -> {best}")
    return best


def run_eval(tag: str, best: Path, args) -> None:
    if not args.eval:
        return
    print(f"\n===== [{tag}] test 集评测 =====")
    subprocess.run(
        [sys.executable, str(M3_DIR / "eval_test.py"), "--weights", str(best),
         "--tag", tag, "--data", EXPERIMENTS[tag]["data"], "--imgsz", str(args.imgsz)],
        check=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/pretrained/yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=25, help="本机实测 25 轮（4GB 显存，约 16-21 min/组）")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=12, help="GTX1650 4GB 上 12 是安全上限（16 会拖慢）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--only", choices=["B1", "B2"], default=None)
    ap.add_argument("--eval", action="store_true", help="训练完自动跑 test 集评测")
    ap.add_argument("--fp", action="store_true", help="两组都完成后跑纯负样本误报压测")
    args = ap.parse_args()

    if not Path(args.model).exists():
        raise SystemExit(f"[ERR] 找不到预训练权重 {args.model}，请先放到该路径（可拷贝官方 yolo26n.pt）")

    tags = [args.only] if args.only else ["B1", "B2"]
    for tag in tags:
        best = run_train(tag, args)
        run_eval(tag, best, args)

    if args.fp:
        print("\n===== 纯负样本误报压测 B1 vs B2 =====")
        subprocess.run(
            [sys.executable, str(M3_DIR / "eval_false_positive.py"),
             "--b1", str(RESULTS / "B1_no_neg" / "weights" / "best.pt"),
             "--b2", str(RESULTS / "B2_neg_hprotect" / "weights" / "best.pt")],
            check=False,
        )

    print("\n完成。产物：results/m3/<实验名>/ 与 results/m3/eval/*.json")


if __name__ == "__main__":
    main()
