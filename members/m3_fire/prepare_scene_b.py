# -*- coding: utf-8 -*-
"""成员 3 · Step 2：从公开 D-Fire 数据源均衡抽样，一键生成 B1 / B2 严格对照数据集。

两种数据源：
A) HuggingFace 镜像的 D-Fire（badsaarow/d-fire，parquet 三列 image/label/filename）
   python members/m3_fire/prepare_scene_b.py \
       --parquet datasets/raw_dfire/train-00008-of-00009.parquet \
                 datasets/raw_dfire/train-00000-of-00009.parquet --id-map "1:0,0:1"
B) 官方 GitHub / Kaggle 的 images + labels 目录版
   python members/m3_fire/prepare_scene_b.py \
       --src-images datasets/raw_dfire/images --src-labels datasets/raw_dfire/labels --id-map "1:0,0:1"

产物（datasets/scene_b/）：
    images/train  labels/train          正样本训练集（默认 960 张，占 pos 的 80%）
    images/val    labels/val            与 B1/B2 完全一致的正样本验证集（10%）
    images/test   labels/test           与 B1/B2 完全一致的测试集（10%）
    images/train_neg_extra labels/...   B2 专属纯背景负样本（空标签）
    train_noneg.txt                     B1 训练清单（只有正样本）
    train_neg.txt                       B2 训练清单（正样本 + 负样本）
另出 datasets/hard_neg_eval/（默认 80 张，绝不进训练集）用于误报压测。

内存安全：两遍扫描 + 按 row group 流式解码，仅解码被抽中的图片，4GB 机器也不会撑爆。
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ------------------------------------------------------------------ 标注解析
def parse_id_map(raw: str) -> dict[int, int]:
    mapping = {}
    for pair in raw.split(","):
        src, dst = pair.split(":")
        mapping[int(src)] = int(dst)
    if sorted(mapping.values()) != [0, 1]:
        raise SystemExit(f"[ERR] --id-map 必须映射到 0/1 两个类别，当前：{mapping}")
    return mapping


def to_yolo_lines(label: str, src_map: dict[int, int], w: int, h: int) -> list[str]:
    """把各种标注串统一成 `cls cx cy w h`（归一化）。"""
    label = (label or "").strip()
    if not label:
        return []
    if label.startswith("[") or label.startswith("{"):
        try:
            data = json.loads(label)
            data = data if isinstance(data, list) else data.get("annotations", [])
            out = []
            for item in data:
                cls = int(item.get("class", item.get("class_id", item.get("category", 0))))
                bbox = item.get("bbox") or item.get("box")
                if bbox is None:
                    continue
                x, y, bw, bh = [float(v) for v in bbox[:4]]
                if max(x, y, bw, bh) > 1.5:
                    x, y, bw, bh = x / w, y / h, bw / w, bh / h
                out.append(f"{src_map.get(cls, cls)} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
            return out
        except Exception:
            pass

    out = []
    for raw_line in label.splitlines():
        parts = raw_line.replace(",", " ").split()
        if len(parts) < 4:
            continue
        if len(parts) == 4:  # 无类别的 xyxy 兜底
            vals = [float(p) for p in parts]
            cls = 0
        else:
            cls = int(float(parts[0]))
            vals = [float(p) for p in parts[1:5]]
        if max(vals) > 1.5 and vals[2] > vals[0] and vals[3] > vals[1]:  # 像素 xyxy
            x1, y1, x2, y2 = vals
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
        else:  # 归一化 xywh
            cx, cy, bw, bh = vals
        out.append(f"{src_map.get(cls, cls)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return out


# ------------------------------------------------------------------ parquet 源
def scan_parquet(paths: list[Path], src_map: dict[int, int], inspect: int = 0):
    """第一遍：只读 label/filename，登记正/负样本位置，不碰图片字节。"""
    import pyarrow.parquet as pq

    pos, neg, shown = [], [], 0
    for path in paths:
        pf = pq.ParquetFile(path)
        print(f"[scan] {path.name}: {pf.metadata.num_rows} 行 / {pf.num_row_groups} 个 row group")
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg, columns=["label", "filename"])
            labs = table.column("label").to_pylist()
            names = table.column("filename").to_pylist()
            for i, lab in enumerate(labs):
                if shown < inspect and lab:
                    print(f"[inspect] {names[i]} raw_label={str(lab)[:160]!r}")
                    shown += 1
                item = {"path": path, "rg": rg, "idx": i, "name": str(names[i] or f"r{rg}_{i}")}
                (pos if str(lab or "").strip() else neg).append(item)
    return pos, neg


def write_from_parquet(selected: dict[tuple, list[tuple[dict, Path, Path]]]) -> int:
    """第二遍：只解码被抽中的图，逐 row group 流式写盘。返回写入张数。"""
    import pyarrow.parquet as pq

    written = 0
    by_file: dict[Path, dict[int, list]] = {}
    for (path, rg), items in selected.items():
        by_file.setdefault(path, {}).setdefault(rg, []).extend(items)

    for path, rgs in by_file.items():
        pf = pq.ParquetFile(path)
        for rg, items in rgs.items():
            want = {it[0]["idx"]: it for it in items}
            table = pf.read_row_group(rg, columns=["image", "label", "filename"])
            imgs = table.column("image").to_pylist()
            labs = table.column("label").to_pylist()
            for idx, (meta, img_path, lbl_path) in want.items():
                struct = imgs[idx] or {}
                raw = struct.get("bytes") if isinstance(struct, dict) else None
                if not raw:
                    continue
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                h, w = img.shape[:2]
                lines = to_yolo_lines(labs[idx] or "", META_MAP, w, h)
                write_sample(img, lines, img_path, lbl_path)
                written += 1
            del imgs, table
    return written


# ------------------------------------------------------------------ 目录源
def scan_dirs(img_dir: Path, lbl_dir: Path, inspect: int = 0):
    pos, neg, shown = [], [], 0
    for p in sorted(img_dir.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        lbl = lbl_dir / f"{p.stem}.txt"
        text = lbl.read_text(encoding="utf-8", errors="ignore") if lbl.exists() else ""
        if shown < inspect and text:
            print(f"[inspect] {p.name} raw_label={text[:160]!r}")
            shown += 1
        (pos if text.strip() else neg).append({"path": p, "text": text})
    return pos, neg


# ------------------------------------------------------------------ 落盘
def write_sample(img: np.ndarray, lines: list[str], img_path: Path, lbl_path: Path) -> None:
    cv2.imwrite(str(img_path.with_suffix(".jpg")), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    lbl_path.with_suffix(".txt").write_text("\n".join(lines), encoding="utf-8")


META_MAP: dict[int, int] = {}


def main() -> None:
    global META_MAP
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", nargs="*", default=None)
    ap.add_argument("--src-images", default=None)
    ap.add_argument("--src-labels", default=None)
    ap.add_argument("--id-map", default="1:0,0:1", help="源类别->契约类别，默认 D-Fire 1=fire,0=smoke")
    ap.add_argument("--pos", type=int, default=1200)
    ap.add_argument("--neg-train", type=int, default=300)
    ap.add_argument("--neg-eval", type=int, default=80)
    ap.add_argument("--out", default=str(ROOT_DIR / "datasets/scene_b"))
    ap.add_argument("--hard-neg-out", default=str(ROOT_DIR / "datasets/hard_neg_eval"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--inspect", type=int, default=0)
    args = ap.parse_args()

    META_MAP = parse_id_map(args.id_map)

    if args.parquet:
        paths = [Path(p) for p in args.parquet]
        pos, neg = scan_parquet(paths, META_MAP, args.inspect)
    elif args.src_images and args.src_labels:
        pos, neg = scan_dirs(Path(args.src_images), Path(args.src_labels), args.inspect)
    else:
        raise SystemExit("请提供 --parquet 或 --src-images/--src-labels")

    print(f"扫描完成: 正样本={len(pos)} | 纯背景负样本={len(neg)}")
    rng = random.Random(args.seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    pos = pos[: args.pos]
    neg_need = args.neg_train + args.neg_eval
    neg = neg[:neg_need]
    if len(neg) < neg_need:
        print(f"[WARN] 负样本只有 {len(neg)} 张，少于需求 {neg_need} 张")

    n = len(pos)
    n_tr = int(n * 0.8)
    n_va = int(n * 0.1)
    splits = {"train": pos[:n_tr], "val": pos[n_tr : n_tr + n_va], "test": pos[n_tr + n_va :]}

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    for split in splits:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    neg_img_dir = out / "images" / "train_neg_extra"
    neg_lbl_dir = out / "labels" / "train_neg_extra"
    neg_img_dir.mkdir(parents=True, exist_ok=True)
    neg_lbl_dir.mkdir(parents=True, exist_ok=True)
    hard = Path(args.hard_neg_out)
    hard.mkdir(parents=True, exist_ok=True)

    if args.parquet:
        selected: dict[tuple, list[tuple[dict, Path, Path]]] = {}
        plan = []
        for split, items in splits.items():
            for i, meta in enumerate(items):
                plan.append((meta, out / "images" / split / f"{split}_{i:05d}",
                             out / "labels" / split / f"{split}_{i:05d}"))
        for i, meta in enumerate(neg[: args.neg_train]):
            plan.append((meta, neg_img_dir / f"neg_{i:04d}", neg_lbl_dir / f"neg_{i:04d}"))
        for i, meta in enumerate(neg[args.neg_train : args.neg_train + args.neg_eval]):
            plan.append((meta, hard / f"hardneg_{i:04d}", hard / f"hardneg_{i:04d}"))
        for meta, img_path, lbl_path in plan:
            selected.setdefault((meta["path"], meta["rg"]), []).append((meta, img_path, lbl_path))
        written = write_from_parquet(selected)
        # 负样本标签强制清空（to_yolo_lines 已返回空，这里再兜底）
        for p in list(neg_lbl_dir.glob("*.txt")) + list(hard.glob("*.txt")):
            p.write_text("", encoding="utf-8")
        print(f"写入 {written} 张")
    else:
        for split, items in splits.items():
            for i, meta in enumerate(items):
                img = cv2.imread(str(meta["path"]))
                if img is None:
                    continue
                h, w = img.shape[:2]
                lines = to_yolo_lines(meta.get("text", ""), META_MAP, w, h)
                write_sample(img, lines, out / "images" / split / f"{split}_{i:05d}",
                             out / "labels" / split / f"{split}_{i:05d}")
        for i, meta in enumerate(neg[: args.neg_train]):
            img = cv2.imread(str(meta["path"]))
            if img is not None:
                write_sample(img, [], neg_img_dir / f"neg_{i:04d}", neg_lbl_dir / f"neg_{i:04d}")
        for i, meta in enumerate(neg[args.neg_train : args.neg_train + args.neg_eval]):
            img = cv2.imread(str(meta["path"]))
            if img is not None:
                cv2.imwrite(str(hard / f"hardneg_{i:04d}.jpg"), img)

    train_pos = sorted(p.resolve().as_posix() for p in (out / "images" / "train").glob("*.jpg"))
    train_neg = sorted(p.resolve().as_posix() for p in neg_img_dir.glob("*.jpg"))
    (out / "train_noneg.txt").write_text("\n".join(train_pos), encoding="utf-8")
    (out / "train_neg.txt").write_text("\n".join(train_pos + train_neg), encoding="utf-8")

    stats = {
        "pos_available": len(pos),
        "neg_available": len(neg),
        "train_pos": len(train_pos),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
        "b1_train": len(train_pos),
        "b2_train": len(train_pos) + len(train_neg),
        "b2_neg_ratio": round(len(train_neg) / max(len(train_pos) + len(train_neg), 1), 3),
        "hard_neg_eval": len(list(hard.glob("*.jpg"))),
        "id_map": {str(k): v for k, v in META_MAP.items()},
    }
    (out / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"完成 -> {out} | 独立负样本压测 -> {hard}")


if __name__ == "__main__":
    main()
