# -*- coding: utf-8 -*-
"""生成「AI 生成高难负样本」四宫格看板：一张图看清 B1/B2 在同一批对抗负样本上的表现。

用法：python members/m3_fire/ai_neg_board.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[2]
NEG_DIR = ROOT_DIR / "datasets/hard_neg_eval"
OUT = ROOT_DIR / "members/m3_fire/report/hardneg_ai_board.png"
CONF = 0.35
CASES = [
    ("sunset.jpg", "傍晚晚霞（大面积橙红）"),
    ("tail_light.jpg", "夜间红色尾灯与路面反光"),
    ("led_sign.jpg", "红色 LED 灯箱招牌"),
    ("white_steam.jpg", "白色水蒸气 / 雾团"),
]


def max_conf(model, img):
    res = model.predict(img, conf=CONF, imgsz=640, verbose=False)[0]
    if len(res.boxes) == 0:
        return 0.0, res
    return float(max(b.conf.item() for b in res.boxes)), res


def main() -> None:
    from ultralytics import YOLO

    b1 = YOLO(str(ROOT_DIR / "results/m3/B1_no_neg/weights/best.pt"))
    b2 = YOLO(str(ROOT_DIR / "results/m3/B2_neg_hprotect/weights/best.pt"))

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (fn, title) in zip(axes.ravel(), CASES):
        p = NEG_DIR / fn
        img = cv2.imread(str(p))
        c1, _ = max_conf(b1, img)
        c2, res2 = max_conf(b2, img)
        vis = res2.plot() if c2 > 0 else img
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title}\nB1: {'误报 %.2f' % c1 if c1 else '无告警'}   |   "
                     f"B2: {'误报 %.2f' % c2 if c2 else '无告警'}", fontsize=10)
        ax.axis("off")
    fig.suptitle(f"AI 生成对抗负样本（conf≥{CONF}，框为 B2 输出）", fontsize=13)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
