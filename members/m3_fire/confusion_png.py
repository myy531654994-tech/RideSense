# -*- coding: utf-8 -*-
"""把 test 集混淆矩阵直接画成 PNG（ultralytics 只出 SVG，贴 PPT 不方便）。

ultralytics 8.4 的混淆矩阵只在 plots=True 时累积，且 conf 越低背景列会被大量低分框灌满，
因此这里固定 conf=0.25（与部署阈值同一量级），并做行归一化，便于读数。

用法：
    python members/m3_fire/confusion_png.py --weights results/m3/B1_no_neg/weights/best.pt --tag B1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[2]
CN = {"fire": "明火", "smoke": "烟雾", "background": "背景"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", default="B1")
    ap.add_argument("--data", default="members/m3_fire/scene_b_neg.yaml")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    m = model.val(data=args.data, split="test", imgsz=640, conf=args.conf, plots=True,
                  project=str(ROOT_DIR / "results/m3/cm_tmp"), name=args.tag, exist_ok=True, verbose=False)
    mat = np.array(m.confusion_matrix.matrix, dtype=float)
    names = list(m.names.values()) if isinstance(m.names, dict) else list(m.names)
    labels = [CN.get(v, v) for v in names]
    xlabels = labels + ["漏检(背景)"]
    ylabels = labels + ["误检(背景)"]

    row = mat.sum(axis=1, keepdims=True)
    pct = np.divide(mat, row, out=np.zeros_like(mat), where=row > 0)

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(xlabels)), xlabels, fontsize=9)
    ax.set_yticks(range(len(ylabels)), ylabels, fontsize=9)
    ax.set_xlabel("预测结果")
    ax.set_ylabel("真实标签（行归一化）")
    ax.set_title(f"{args.tag} · test 混淆矩阵（IoU 0.5, conf {args.conf}）", fontsize=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{pct[i, j]*100:.1f}%\n({int(mat[i, j])})", ha="center", va="center",
                    color="white" if pct[i, j] > 0.55 else "#22303f", fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="行内占比")
    fig.tight_layout()
    out = Path(args.out) if args.out else ROOT_DIR / f"members/m3_fire/report/confusion_matrix_{args.tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
