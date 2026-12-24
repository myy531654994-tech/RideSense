# -*- coding: utf-8 -*-
"""成员 3 · 训练曲线对比图：把 B1 / B2 的 results.csv 画到同一张图上。

用法：
    python members/m3_fire/plot_compare.py
输出：members/m3_fire/report/training_curves.png（mAP50 / mAP50-95 / Recall 三联图）
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[2]
EXP = {"B1 无负样本": ROOT_DIR / "results/m3/B1_no_neg/results.csv",
       "B2 +负样本+hsv_h0.003": ROOT_DIR / "results/m3/B2_neg_hprotect/results.csv"}
METRICS = [
    ("metrics/mAP50(B)", "mAP@0.5"),
    ("metrics/mAP50-95(B)", "mAP@0.5:0.95"),
    ("metrics/recall(B)", "Recall"),
]


def load(path: Path):
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k.strip(): [float(r[k]) for r in rows] for k in rows[0] if k.strip()}


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    plotted = False
    for label, path in EXP.items():
        data = load(path)
        if not data:
            continue
        plotted = True
        epochs = range(1, len(next(iter(data.values()))) + 1)
        for ax, (key, title) in zip(axes, METRICS):
            if key in data:
                ax.plot(epochs, data[key], label=label, linewidth=1.8)
                ax.set_title(title)
                ax.set_xlabel("epoch")
                ax.grid(alpha=0.25)
    if not plotted:
        raise SystemExit("[ERR] 没有找到 results.csv，请先训练 B1/B2")
    axes[0].legend(loc="lower right")
    fig.suptitle("RideSense · 场景B B1 vs B2 训练曲线（同一 val 集）", fontsize=12)
    fig.tight_layout()
    out = ROOT_DIR / "members/m3_fire/report/training_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
