"""从 D-Fire 真值框裁剪二级复核正负 ROI，并生成 ImageFolder 数据集。

产物::

    datasets/roi_cls/
      train/real_fire/  train/fake_bg/
      val/real_fire/    val/fake_bg/
      data_manifest.csv
      summary.json

要点
----
* 正样本：按 D-Fire 真值框外扩 25% 上下文裁剪，能看见车灯外壳/燃烧物边界。
* 负样本：D-Fire 无目标纯背景随机裁剪，可额外并入 ``extra_fake`` 的
  夕阳/红灯/白雾等难负样本。
* 默认要求“纯背景图必须有空标签文件”，避免标签路径没对上时把有火图误标成负类。
  若数据源确实不给负样本标签，可显式加 ``--allow-unlabeled-negative``。
* 类别目录固定为 ``real_fire`` / ``fake_bg``，供 ``verify.py`` 按语义识别；
  不依赖 Ultralytics 的类别顺序。
* 运行：``python members/m4_verify/crop_roi_init.py``。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_IMAGES = ROOT_DIR / "datasets" / "raw_dfire" / "images"
DEFAULT_LABELS = ROOT_DIR / "datasets" / "raw_dfire" / "labels"
DEFAULT_EXTRA_FAKE = ROOT_DIR / "datasets" / "extra_fake"
DEFAULT_OUT = ROOT_DIR / "datasets" / "roi_cls"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_REAL = "real_fire"
CLASS_FAKE = "fake_bg"


def _require_cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - 环境缺依赖时给出明确提示
        raise SystemExit("缺少 opencv-python，请先执行 pip install -r requirements.txt") from exc
    return cv2


def _imread(path: Path):
    cv2 = _require_cv2()
    try:
        import numpy as np

        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _imwrite(path: Path, image) -> bool:
    cv2 = _require_cv2()
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if path.suffix.lower() in (".jpg", ".jpeg") else []
    try:
        ok, encoded = cv2.imencode(path.suffix, image, params)
        if not ok:
            return False
        encoded.tofile(str(path))
        return True
    except Exception:
        return False


def _label_candidates(
    image_path: Path, image_dir: Path, label_dir: Path
) -> List[Path]:
    """兼容 D-Fire 常见的 images/labels 镜像目录与扁平目录。"""
    candidates: List[Path] = []
    try:
        relative = image_path.relative_to(image_dir)
        candidates.append((label_dir / relative).with_suffix(".txt"))
    except ValueError:
        pass
    # 扁平 labels 目录兜底。
    candidates.append(label_dir / f"{image_path.stem}.txt")
    return candidates


def _read_boxes(
    label_path: Path, width: int, height: int
) -> Tuple[List[Tuple[float, float, float, float]], int]:
    """返回规范化框 (cx,cy,bw,bh) 与坏行数量。"""
    boxes: List[Tuple[float, float, float, float]] = []
    bad = 0
    try:
        lines = label_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return boxes, 1
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            bad += 1
            continue
        try:
            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
        except ValueError:
            bad += 1
            continue
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            bad += 1
            continue
        if not (0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            bad += 1
            continue
        # 投影到图内，避免越界框产生空裁剪。
        if cx + bw / 2 <= 0 or cx - bw / 2 >= 1 or cy + bh / 2 <= 0 or cy - bh / 2 >= 1:
            bad += 1
            continue
        boxes.append((cx, cy, bw, bh))
    return boxes, bad


def _random_negative_crop(
    rng: random.Random, image, min_side: int = 128
) -> Optional[Tuple[int, int, int, int]]:
    """随机裁一块无目标背景；小图跳过，避免放大到 >128 的失真块。"""
    height, width = image.shape[:2]
    shortest = min(width, height)
    if shortest < min_side:
        return None
    high = min(shortest, 512)
    low = min(max(min_side, shortest // 3), high)
    side = rng.randint(low, high)
    x1 = rng.randint(0, width - side)
    y1 = rng.randint(0, height - side)
    return x1, y1, x1 + side, y1 + side


def _split_files(
    rng: random.Random, files: Sequence[Path]
) -> Tuple[List[Path], List[Path]]:
    shuffled = list(files)
    rng.shuffle(shuffled)
    if len(shuffled) < 2:
        raise SystemExit("每类至少需要 2 张图片才能划分 train/val")
    cut = int(round(len(shuffled) * 0.8))
    cut = max(1, min(len(shuffled) - 1, cut))
    return shuffled[:cut], shuffled[cut:]


def _safe_clean(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    if resolved == ROOT_DIR.resolve() or resolved.parent == resolved:
        raise SystemExit(f"拒绝清理危险路径: {resolved}")
    shutil.rmtree(resolved, ignore_errors=True)


def build_dataset(args: argparse.Namespace) -> Dict[str, object]:
    images_dir = Path(args.images).expanduser().resolve()
    labels_dir = Path(args.labels).expanduser().resolve()
    extra_fake_dir = Path(args.extra_fake).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()

    if not images_dir.is_dir():
        raise SystemExit(f"找不到图片目录: {images_dir}")
    if not labels_dir.is_dir():
        raise SystemExit(f"找不到标签目录: {labels_dir}")

    image_files = [
        p
        for p in sorted(images_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    if not image_files:
        raise SystemExit(f"图片目录为空: {images_dir}")

    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            raise SystemExit(
                f"输出目录已存在且非空: {out_dir}\n"
                "确认重跑请加 --overwrite（只清理该输出目录）。"
            )
        _safe_clean(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    shuffled_images = list(image_files)
    rng.shuffle(shuffled_images)

    tmp_real = out_dir / "_tmp_real"
    tmp_fake = out_dir / "_tmp_fake"
    tmp_real.mkdir(parents=True, exist_ok=True)
    tmp_fake.mkdir(parents=True, exist_ok=True)

    stats = {
        "source_images": len(image_files),
        "missing_label_files": 0,
        "bad_label_lines": 0,
        "skipped_positive_too_small": 0,
        "skipped_negative_too_small": 0,
        "skipped_unreadable": 0,
        "extra_fake_added": 0,
    }
    records: List[Dict[str, object]] = []
    real_count = fake_count = 0

    for image_path in shuffled_images:
        if real_count >= args.max_per_class and fake_count >= args.max_per_class:
            break
        label_path = next(
            (
                candidate
                for candidate in _label_candidates(image_path, images_dir, labels_dir)
                if candidate.is_file()
            ),
            None,
        )
        image = None
        if label_path is None:
            if args.allow_unlabeled_negative:
                boxes: List[Tuple[float, float, float, float]] = []
                bad = 0
                label_exists = False
            else:
                stats["missing_label_files"] += 1
                continue
        else:
            label_exists = True
            # 先读小文本；有标注时才解码大图。
            text = label_path.read_text(encoding="utf-8", errors="ignore")
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if not lines:
                boxes, bad = [], 0
            else:
                image = _imread(image_path)
                if image is None:
                    stats["skipped_unreadable"] += 1
                    continue
                boxes, bad = _read_boxes(label_path, image.shape[1], image.shape[0])
                if bad and not boxes:
                    # 有标注但全坏：不放行成负样本。
                    stats["skipped_unreadable"] += 1
                    continue
        stats["bad_label_lines"] += bad

        if label_exists or args.allow_unlabeled_negative:
            if image is None:
                image = _imread(image_path)
            if image is None:
                stats["skipped_unreadable"] += 1
                continue
        else:  # 理论上不会走到；保留显式防御
            continue

        height, width = image.shape[:2]
        if not boxes:
            if fake_count >= args.max_per_class:
                continue
            crop = _random_negative_crop(rng, image)
            if crop is None:
                stats["skipped_negative_too_small"] += 1
                continue
            x1, y1, x2, y2 = crop
            name = f"bg_{fake_count:04d}.jpg"
            if _imwrite(tmp_fake / name, image[y1:y2, x1:x2]):
                fake_count += 1
                records.append(
                    {
                        "split": "",
                        "class": CLASS_FAKE,
                        "source_kind": "background",
                        "source_image": str(image_path),
                        "source_label": str(label_path) if label_path else "",
                        "crop_xyxy": f"{x1},{y1},{x2},{y2}",
                        "saved_file": name,
                    }
                )
            continue

        if real_count >= args.max_per_class:
            continue
        # 一张图多个框时随机选一个，避免总裁第一个框导致分布偏斜。
        cx, cy, bw, bh = rng.choice(boxes)
        # 外扩 25% 上下文：0.5 * 1.25 = 0.625。
        x1 = max(int((cx - bw * 0.625) * width), 0)
        y1 = max(int((cy - bh * 0.625) * height), 0)
        x2 = min(int((cx + bw * 0.625) * width), width)
        y2 = min(int((cy + bh * 0.625) * height), height)
        if x2 - x1 < 24 or y2 - y1 < 24:
            stats["skipped_positive_too_small"] += 1
            continue
        name = f"real_{real_count:04d}.jpg"
        if _imwrite(tmp_real / name, image[y1:y2, x1:x2]):
            real_count += 1
            records.append(
                {
                    "split": "",
                    "class": CLASS_REAL,
                    "source_kind": "annotation",
                    "source_image": str(image_path),
                    "source_label": str(label_path) if label_path else "",
                    "crop_xyxy": f"{x1},{y1},{x2},{y2}",
                    "saved_file": name,
                }
            )

    # 额外的高难人工负样本（晚霞/车尾灯/霓虹/白雾）整图并入。
    if extra_fake_dir.is_dir():
        extra_files = [
            p
            for p in sorted(extra_fake_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        for idx, path in enumerate(extra_files):
            image = _imread(path)
            if image is None:
                stats["skipped_unreadable"] += 1
                continue
            name = f"hardfake_{idx:04d}_{path.name}"
            target = tmp_fake / name
            if target.suffix.lower() not in (".jpg", ".jpeg"):
                # 统一转成 jpg，放宽格式兼容。
                target = target.with_suffix(".jpg")
                if not _imwrite(target, image):
                    continue
            else:
                shutil.copy2(path, target)
            stats["extra_fake_added"] += 1
            fake_count += 1
            records.append(
                {
                    "split": "",
                    "class": CLASS_FAKE,
                    "source_kind": "hard_negative",
                    "source_image": str(path),
                    "source_label": "",
                    "crop_xyxy": "full",
                    "saved_file": target.name,
                }
            )

    if real_count < 2 or fake_count < 2:
        raise SystemExit(
            f"样本不足：real_fire={real_count}, fake_bg={fake_count}，每类至少需要 2 张。\n"
            "请检查 D-Fire 的 images/labels 目录结构，或使用 --allow-unlabeled-negative。"
        )

    # 按类分别 8:2 划分，记录 split 与最终相对路径。
    record_by_name = {str(r["saved_file"]): r for r in records}
    split_counts: Dict[str, Dict[str, int]] = {
        "train": {CLASS_REAL: 0, CLASS_FAKE: 0},
        "val": {CLASS_REAL: 0, CLASS_FAKE: 0},
    }
    for cls_name, tmp_dir in ((CLASS_REAL, tmp_real), (CLASS_FAKE, tmp_fake)):
        files = sorted(tmp_dir.glob("*"))
        train_files, val_files = _split_files(rng, files)
        for split, subset in (("train", train_files), ("val", val_files)):
            dst_dir = out_dir / split / cls_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for file_path in subset:
                dst = dst_dir / file_path.name
                shutil.move(str(file_path), str(dst))
                split_counts[split][cls_name] += 1
                record = record_by_name.get(file_path.name)
                if record is not None:
                    record["split"] = split
                    record["saved_file"] = f"{split}/{cls_name}/{file_path.name}"
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 写可追溯清单（PPT/答辩需要说明数据来源与切分时可直接展示）。
    with (out_dir / "data_manifest.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        fieldnames = [
            "split",
            "class",
            "source_kind",
            "source_image",
            "source_label",
            "crop_xyxy",
            "saved_file",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            if record.get("split"):
                writer.writerow({k: record.get(k, "") for k in fieldnames})

    summary = {
        "seed": args.seed,
        "max_per_class_before_extra": args.max_per_class,
        "real_fire": real_count,
        "fake_bg": fake_count,
        "train": split_counts["train"],
        "val": split_counts["val"],
        "hard_negative": stats["extra_fake_added"],
        "stats": stats,
        "source_images_dir": str(images_dir),
        "source_labels_dir": str(labels_dir),
        "output_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[real_fire] total={real_count}")
    print(f"[fake_bg]   total={fake_count} (hard_negative={stats['extra_fake_added']})")
    print(
        f"[split] train: real={split_counts['train'][CLASS_REAL]}, "
        f"fake={split_counts['train'][CLASS_FAKE]} | "
        f"val: real={split_counts['val'][CLASS_REAL]}, "
        f"fake={split_counts['val'][CLASS_FAKE]}"
    )
    print(f"[missing labels skipped] {stats['missing_label_files']}")
    print(f"[output] {out_dir}")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="生成真实火情 vs 假火背景的二级复核 ImageFolder 数据集"
    )
    parser.add_argument("--images", default=str(DEFAULT_IMAGES), help="原始图片目录")
    parser.add_argument("--labels", default=str(DEFAULT_LABELS), help="YOLO 标签目录")
    parser.add_argument(
        "--extra-fake", default=str(DEFAULT_EXTRA_FAKE), help="额外高难负样本目录（可不存在）"
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="输出数据集目录")
    parser.add_argument("--max-per-class", type=int, default=400, help="每类基础上限")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-unlabeled-negative",
        action="store_true",
        help="缺少 .txt 的图像也按纯背景负样本处理（仅在数据源确实如此时开启）",
    )
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有的输出目录")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    build_dataset(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
