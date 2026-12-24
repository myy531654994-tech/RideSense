# -*- coding: utf-8 -*-
"""成员 3 · 数据集体检：分片统计、类别 ID 校验、抽样可视化。

用法：
    python members/m3_fire/check_dataset.py
    python members/m3_fire/check_dataset.py --out members/m3_fire/report/dataset_preview.jpg
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
NAMES = {0: "fire", 1: "smoke"}
COLORS = {0: (0, 0, 235), 1: (200, 160, 60)}


def scan(data_root: Path) -> dict:
    stats = {}
    for split in ["train", "val", "test", "train_neg_extra"]:
        img_dir = data_root / "images" / split
        lbl_dir = data_root / "labels" / split
        if not img_dir.exists():
            continue
        imgs = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        cls_counter: Counter = Counter()
        empty = 0
        bad = 0
        for lbl in lbl_dir.glob("*.txt"):
            txt = lbl.read_text(encoding="utf-8", errors="ignore").strip()
            if not txt:
                empty += 1
                continue
            for line in txt.splitlines():
                parts = line.split()
                if len(parts) != 5:
                    bad += 1
                    continue
                cid = int(float(parts[0]))
                if cid not in NAMES:
                    bad += 1
                    continue
                cls_counter[NAMES[cid]] += 1
        stats[split] = {
            "images": len(imgs),
            "labels": len(list(lbl_dir.glob("*.txt"))),
            "empty_labels": empty,
            "instances": dict(cls_counter),
            "bad_lines": bad,
        }
    return stats


def draw_sample(data_root: Path, split: str, out_path: Path, n: int = 4) -> None:
    img_dir = data_root / "images" / split
    lbl_dir = data_root / "labels" / split
    imgs = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:n]
    tiles = []
    for p in imgs:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl = lbl_dir / f"{p.stem}.txt"
        if lbl.exists():
            for line in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cid = int(float(parts[0]))
                cx, cy, bw, bh = [float(v) for v in parts[1:]]
                x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), COLORS.get(cid, (0, 255, 0)), 2)
                cv2.putText(img, NAMES.get(cid, str(cid)), (x1 + 3, max(14, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS.get(cid, (0, 255, 0)), 2)
        img = cv2.resize(img, (480, 360))
        tiles.append(img)
    if not tiles:
        return
    while len(tiles) < 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])
    cv2.imwrite(str(out_path), grid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT_DIR / "datasets/scene_b"))
    ap.add_argument("--hard-neg", default=str(ROOT_DIR / "datasets/hard_neg_eval"))
    ap.add_argument("--out", default=str(ROOT_DIR / "members/m3_fire/report/dataset_preview.jpg"))
    args = ap.parse_args()

    root = Path(args.data_root)
    if not root.exists():
        raise SystemExit(f"[ERR] {root} 不存在，请先运行 prepare_scene_b.py")
    stats = scan(root)
    stats["hard_neg_eval"] = len([p for p in Path(args.hard_neg).glob("*") if p.suffix.lower() in {".jpg", ".png"}])
    for f in ["train_noneg.txt", "train_neg.txt"]:
        p = root / f
        stats[f] = len(p.read_text(encoding="utf-8").splitlines()) if p.exists() else 0

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    draw_sample(root, "train", Path(args.out))
    print(f"抽样可视化 -> {args.out}")

    bad = sum(v["bad_lines"] for k, v in stats.items() if isinstance(v, dict) and "bad_lines" in v)
    if bad:
        print(f"[WARN] 发现 {bad} 行非法标注，请检查类别 ID 是否映射正确")
    else:
        print("[OK] 标注格式与类别 ID 全部合规（0=fire, 1=smoke）")


if __name__ == "__main__":
    main()
