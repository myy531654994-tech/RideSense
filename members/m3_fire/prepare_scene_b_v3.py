# -*- coding: utf-8 -*-
"""成员 3 升级版数据集构建：从 5 个 D-Fire parquet 分片均衡抽样并清洗远景碎火框。

特性：
- 保留现有 datasets/hard_neg_eval/（80 张纯负样本）100% 不动，确保严格同集误报对比；
- 类别重映射：D-Fire (0=smoke, 1=fire) -> 项目契约 (0=fire, 1=smoke)；
- 针对室内/充电棚消防场景清洗：过滤面积 < MIN_BOX_AREA (默认 0.0025) 的远景航拍极小火星框，
  剔除单图碎片框 > MAX_BOXES_PER_IMG (默认 6) 的杂乱野火远景图，去除无有效框样本；
- 严格 8:1:1 切分正样本（train/val/test），另抽独立纯背景负样本供 B2 训练（占比 ~20%）；
- 输出 datasets/scene_b/train_noneg.txt 与 train_neg.txt，同步更新 YAML。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "datasets" / "raw_dfire"
OUT_DIR = ROOT / "datasets" / "scene_b"
HARD_NEG_DIR = ROOT / "datasets" / "hard_neg_eval"

ID_MAP = {1: 0, 0: 1}  # D-Fire 1=fire -> 0, 0=smoke -> 1


def parse_yolo_boxes(raw_label: str, min_area: float) -> list[str]:
    lines = []
    for raw in str(raw_label or "").splitlines():
        parts = raw.replace(",", " ").split()
        if len(parts) != 5:
            continue
        try:
            src_cls = int(float(parts[0]))
            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
        except ValueError:
            continue
        if src_cls not in ID_MAP:
            continue
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            continue
        if bw * bh < min_area:
            continue
        dst_cls = ID_MAP[src_cls]
        lines.append(f"{dst_cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def load_hard_neg_fingerprints() -> tuple[set[str], list[np.ndarray]]:
    md5s: set[str] = set()
    thumbs: list[np.ndarray] = []
    if HARD_NEG_DIR.is_dir():
        for p in sorted(HARD_NEG_DIR.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                md5s.add(hashlib.md5(p.read_bytes()).hexdigest())
                im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    thumbs.append(cv2.resize(im, (16, 16)).astype(np.float32))
    return md5s, thumbs


def is_leak_with_hard_neg(img_bgr: np.ndarray, raw_bytes: bytes, md5s: set[str], thumbs: list[np.ndarray]) -> bool:
    if hashlib.md5(raw_bytes).hexdigest() in md5s:
        return True
    if not thumbs:
        return False
    g = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (16, 16)).astype(np.float32)
    return any(float(np.mean(np.abs(g - t))) < 3.0 for t in thumbs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pos-total", type=int, default=3600)
    parser.add_argument("--neg-ratio", type=float, default=0.20, help="B2 训练集中纯负样本占比")
    parser.add_argument("--min-area", type=float, default=0.0025)
    parser.add_argument("--max-boxes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    parquets = sorted(RAW_DIR.glob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"未找到 parquet 分片: {RAW_DIR}")

    hn_md5s, hn_thumbs = load_hard_neg_fingerprints()
    seen_names: set[str] = set()
    pos_both, pos_fire, pos_smoke, neg_items = [], [], [], []

    print(f"[scan] 共发现 {len(parquets)} 个分片，加载 hard_neg_eval 指纹 {len(hn_thumbs)} 张防泄漏", flush=True)
    for pq_path in parquets:
        pf = pq.ParquetFile(pq_path)
        print(f"  scanning {pq_path.name} ({pf.metadata.num_rows} rows, {pf.num_row_groups} groups)...", flush=True)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["label", "filename"])
            labs = t.column("label").to_pylist()
            names = t.column("filename").to_pylist()
            for idx, (lab, name) in enumerate(zip(labs, names)):
                fname = str(name or f"{pq_path.stem}_{rg}_{idx}")
                stem_key = Path(fname).stem.lower()
                if stem_key in seen_names:
                    continue
                raw_txt = str(lab or "").strip()
                if not raw_txt:
                    seen_names.add(stem_key)
                    neg_items.append((pq_path, rg, idx, fname, []))
                    continue
                cleaned = parse_yolo_boxes(raw_txt, args.min_area)
                if not cleaned or len(cleaned) > args.max_boxes:
                    continue
                # Also drop images whose original annotations had way more tiny boxes than kept
                orig_count = sum(1 for x in raw_txt.splitlines() if len(x.split()) == 5)
                if orig_count > len(cleaned) + 2:
                    continue
                seen_names.add(stem_key)
                classes = {int(x.split()[0]) for x in cleaned}
                item = (pq_path, rg, idx, fname, cleaned)
                if classes == {0, 1}:
                    pos_both.append(item)
                elif 0 in classes:
                    pos_fire.append(item)
                else:
                    pos_smoke.append(item)

    print(
        f"[pool] clean pos_both={len(pos_both)} | pos_fire={len(pos_fire)} | pos_smoke={len(pos_smoke)} | neg={len(neg_items)}",
        flush=True,
    )
    rng.shuffle(pos_both)
    rng.shuffle(pos_fire)
    rng.shuffle(pos_smoke)
    rng.shuffle(neg_items)

    # Balanced positive selection prioritizing fire-present & fire+smoke scenes
    want_pos = min(args.pos_total, len(pos_both) + len(pos_fire) + len(pos_smoke))
    # Aim ~1/3 each where available, backfill from remaining
    selected_pos = []
    take_both = min(len(pos_both), int(want_pos * 0.45))
    take_fire = min(len(pos_fire), int(want_pos * 0.30))
    take_smoke = min(len(pos_smoke), want_pos - take_both - take_fire)
    selected_pos.extend(pos_both[:take_both])
    selected_pos.extend(pos_fire[:take_fire])
    selected_pos.extend(pos_smoke[:take_smoke])
    rem = want_pos - len(selected_pos)
    if rem > 0:
        leftover = pos_both[take_both:] + pos_fire[take_fire:] + pos_smoke[take_smoke:]
        rng.shuffle(leftover)
        selected_pos.extend(leftover[:rem])
    rng.shuffle(selected_pos)

    n = len(selected_pos)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    splits = {
        "train": selected_pos[:n_train],
        "val": selected_pos[n_train : n_train + n_val],
        "test": selected_pos[n_train + n_val :],
    }

    want_neg = min(len(neg_items), int(round(n_train * args.neg_ratio / max(1.0 - args.neg_ratio, 0.05))))
    selected_neg = neg_items[:want_neg]

    # Rebuild OUT_DIR cleanly
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for sub in ("train", "val", "test", "train_neg_extra"):
        (OUT_DIR / "images" / sub).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / sub).mkdir(parents=True, exist_ok=True)

    # Index needed (pq_path, rg, idx) -> (split, out_img, out_lbl, lines)
    tasks: dict[tuple[Path, int], list[tuple[int, str, Path, Path, list[str]]]] = {}
    train_pos_paths: list[str] = []
    train_neg_paths: list[str] = []
    stats: dict[str, dict[str, int]] = {}

    for sp_name, items in splits.items():
        cnt = Counter()
        for seq_i, (pq_path, rg, idx, fname, lines) in enumerate(items):
            out_img = OUT_DIR / "images" / sp_name / f"{sp_name}_{seq_i:05d}.jpg"
            out_lbl = OUT_DIR / "labels" / sp_name / f"{sp_name}_{seq_i:05d}.txt"
            tasks.setdefault((pq_path, rg), []).append((idx, fname, out_img, out_lbl, lines))
            for ln in lines:
                cnt[int(ln.split()[0])] += 1
            if sp_name == "train":
                train_pos_paths.append(out_img.resolve().as_posix())
        stats[sp_name] = {"images": len(items), "fire_boxes": cnt[0], "smoke_boxes": cnt[1]}

    for seq_i, (pq_path, rg, idx, fname, lines) in enumerate(selected_neg):
        out_img = OUT_DIR / "images" / "train_neg_extra" / f"neg_{seq_i:05d}.jpg"
        out_lbl = OUT_DIR / "labels" / "train_neg_extra" / f"neg_{seq_i:05d}.txt"
        tasks.setdefault((pq_path, rg), []).append((idx, fname, out_img, out_lbl, []))
        train_neg_paths.append(out_img.resolve().as_posix())
    stats["train_neg_extra"] = {"images": len(selected_neg), "fire_boxes": 0, "smoke_boxes": 0}

    # Stream decode only selected rows by parquet & row group
    written = 0
    bad = 0
    by_pq: dict[Path, list[int]] = {}
    for pq_path, rg in sorted(tasks.keys(), key=lambda x: (str(x[0]), x[1])):
        by_pq.setdefault(pq_path, []).append(rg)

    for pq_path, rgs in by_pq.items():
        pf = pq.ParquetFile(pq_path)
        for rg in rgs:
            items = tasks[(pq_path, rg)]
            t = pf.read_row_group(rg, columns=["image"])
            raw_col = t.column("image").to_pylist()
            for idx, fname, out_img, out_lbl, lines in items:
                cell = raw_col[idx]
                raw = cell.get("bytes") if isinstance(cell, dict) else cell
                if not raw:
                    bad += 1
                    continue
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    bad += 1
                    continue
                if not lines and is_leak_with_hard_neg(img, raw, hn_md5s, hn_thumbs):
                    bad += 1
                    continue
                cv2.imwrite(str(out_img), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                out_lbl.write_text("\n".join(lines), encoding="utf-8")
                written += 1
            del t, raw_col

    # Filter out any rare bad image path from txt manifests
    valid_pos = [p for p in train_pos_paths if Path(p).is_file()]
    valid_neg = [p for p in train_neg_paths if Path(p).is_file()]
    (OUT_DIR / "train_noneg.txt").write_text("\n".join(valid_pos) + "\n", encoding="utf-8")
    (OUT_DIR / "train_neg.txt").write_text("\n".join(valid_pos + valid_neg) + "\n", encoding="utf-8")

    # Sync YAML configs
    (ROOT / "members" / "m3_fire" / "scene_b_noneg.yaml").write_text(
        f"path: ./datasets/scene_b\n"
        f"train: train_noneg.txt\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: 2\n"
        f"names: ['fire', 'smoke']\n",
        encoding="utf-8",
    )
    (ROOT / "members" / "m3_fire" / "scene_b_neg.yaml").write_text(
        f"path: ./datasets/scene_b\n"
        f"train: train_neg.txt\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: 2\n"
        f"names: ['fire', 'smoke']\n",
        encoding="utf-8",
    )

    summary = {"written": written, "bad": bad, "min_area": args.min_area, "max_boxes": args.max_boxes, "splits": stats}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
