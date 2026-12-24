"""准备成员 5 的独立基准数据集，并生成 benchmarks 所需的 bench_data.yaml。

支持五种来源：
1. roboflow : 从 Roboflow Universe 下载公开 YOLOv8 格式数据集（需要 ROBOFLOW_API_KEY）
2. zip      : 从本地 zip 导入（Roboflow 导出的 train/valid/test 结构）
3. dir      : 从本地已解压的 YOLO 数据集目录导入
4. coco2017 : 从 COCO val2017 公开集筛选指定类别并转换为 YOLO 格式，8:1:1 切分
              （无 Roboflow Key 时可用的标准化公开替代基准集，默认筛选 bicycle）
5. coco128  : 从 Ultralytics 官方 coco128 中筛选指定 COCO 类别，重映射为单类数据集
              （3 张 bicycle 图，仅用于无网络/极速冒烟校验）

用法示例：
  python members/m5_bench/prepare_dataset.py --source roboflow \
      --roboflow-workspace <ws> --roboflow-project <proj> --roboflow-version 1
  python members/m5_bench/prepare_dataset.py --source coco2017 --class-id 2
  python members/m5_bench/prepare_dataset.py --source coco128 --class-id 1
  python members/m5_bench/prepare_dataset.py --source zip --zip /path/to/dataset.zip
  python members/m5_bench/prepare_dataset.py --source dir --dir /path/to/yolo_dataset
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "datasets" / "bench_data"
DEFAULT_YAML = MODULE / "bench_data.yaml"
COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
COCO_VAL_IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_VAL_ANNOT_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_NAMES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus", 6: "train",
    7: "truck", 8: "boat", 9: "traffic light", 10: "fire hydrant", 11: "stop sign",
    12: "parking meter", 13: "bench", 14: "bird", 15: "cat", 16: "dog", 17: "horse",
    18: "sheep", 19: "cow", 20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe",
    24: "backpack", 25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase",
    29: "frisbee", 30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite",
    34: "baseball bat", 35: "baseball glove", 36: "skateboard", 37: "surfboard",
    38: "tennis racket", 39: "bottle", 40: "wine glass", 41: "cup", 42: "fork",
    43: "knife", 44: "spoon", 45: "bowl", 46: "banana", 47: "apple", 48: "sandwich",
    49: "orange", 50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza",
    54: "donut", 55: "cake", 56: "chair", 57: "couch", 58: "potted plant", 59: "bed",
    60: "dining table", 61: "toilet", 62: "tv", 63: "laptop", 64: "mouse", 65: "remote",
    66: "keyboard", 67: "cell phone", 68: "microwave", 69: "oven", 70: "toaster",
    71: "sink", 72: "refrigerator", 73: "book", 74: "clock", 75: "vase", 76: "scissors",
    77: "teddy bear", 78: "hair drier", 79: "toothbrush",
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {
    "train": "train",
    "valid": "valid",
    "val": "valid",
    "validation": "valid",
    "test": "test",
}


def log(msg: str) -> None:
    print(f"[prepare_dataset] {msg}", flush=True)


def download_file(url: str, dst: Path, timeout: int = 120) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        log(f"复用已下载文件 {dst} ({dst.stat().st_size / 1024 / 1024:.1f} MB)")
        return dst
    log(f"下载 {url} -> {dst}")
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ridesense-m5/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, dst.open("wb") as fh:
                shutil.copyfileobj(resp, fh, length=1024 * 1024)
            return dst
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            log(f"下载失败（第 {attempt} 次）: {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"无法下载 {url}: {last_err}")


def extract_zip(zip_path: Path, tmp_dir: Path) -> Path:
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp_dir)
    children = [p for p in tmp_dir.iterdir() if p.is_dir() and not p.name.startswith("__MACOSX")]
    if len(children) == 1 and not any((tmp_dir / s).exists() for s in ("train", "valid", "test", "images", "labels")):
        return children[0]
    return tmp_dir


def read_yaml_names(yaml_path: Path) -> dict[int, str]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("需要 PyYAML：pip install pyyaml") from exc
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = data.get("names") or {}
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {}


def detect_layout(base: Path) -> dict[str, tuple[Path, Path]]:
    """识别 YOLO 数据集的 split 结构，返回 split -> (images_dir, labels_dir)。

    同时兼容：
      - base/train/images + base/train/labels
      - base/images/train + base/labels/train
      - base/train + base/labels/train （YOLOv5 常见）
    """
    layout: dict[str, tuple[Path, Path]] = {}
    candidates: list[tuple[str, Path, Path]] = []

    for raw_split in ("train", "valid", "val", "test"):
        split = SPLIT_ALIASES.get(raw_split, raw_split)
        # 结构 1: <split>/images 和 <split>/labels
        img_a = base / raw_split / "images"
        lbl_a = base / raw_split / "labels"
        if img_a.is_dir():
            candidates.append((split, img_a, lbl_a if lbl_a.is_dir() else img_a.parent / "labels"))
        # 结构 2: images/<split> 和 labels/<split>
        img_b = base / "images" / raw_split
        lbl_b = base / "labels" / raw_split
        if img_b.is_dir():
            candidates.append((split, img_b, lbl_b))
        # 结构 3: <split> 直接存放图片，labels/<split>
        img_c = base / raw_split
        lbl_c = base / "labels" / raw_split
        if img_c.is_dir() and img_c.name not in ("images", "labels") and not any(
            (img_c / sub).is_dir() for sub in ("images",)
        ) and any(p.suffix.lower() in IMG_EXTS for p in img_c.iterdir()):
            candidates.append((split, img_c, lbl_c))

    for split, img_dir, lbl_dir in candidates:
        if split not in layout:
            layout[split] = (img_dir, lbl_dir)
    return layout


def count_split_and_write(
    split: str,
    img_dir: Path,
    lbl_dir: Path,
    dest: Path,
) -> dict[str, Any]:
    """把某个 split 复制到 dest/<split>/images 与 dest/<split>/labels，并统计。"""
    split_alias = {"val": "valid"}.get(split, split)
    out_img = dest / split_alias / "images"
    out_lbl = dest / split_alias / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    labeled = 0
    instances = Counter()
    class_counter: Counter[str] = Counter()
    for img in images:
        shutil.copy2(img, out_img / img.name)
        lbl = lbl_dir / f"{img.stem}.txt"
        if lbl.is_file():
            shutil.copy2(lbl, out_lbl / lbl.name)
            lines = [ln.strip() for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            if lines:
                labeled += 1
            for ln in lines:
                parts = ln.split()
                if parts:
                    class_counter[parts[0]] += 1
                    instances["total"] += 1
    return {"images": len(images), "labeled_images": labeled, "instances": int(instances["total"]),
            "class_distribution": dict(class_counter)}


def copy_yolo_dir(src: Path, dest: Path) -> None:
    layout = detect_layout(src)
    if not layout:
        # 兼容只有一个 train 与 valid 的简单结构：直接查找 images 目录
        raise RuntimeError(f"未能在 {src} 中识别 train/valid/test 的 YOLO 目录结构")
    if "test" not in layout:
        if "valid" in layout:
            log("数据源没有 test 集，按 8:1:1 从 train 中再切出独立 test 集（固定 seed=42）")
            split_train_into_test(dest, layout)
            return
        log("数据源缺少 test 集，自动把 valid 复制为 test（仅用于流程验证，正式实验请用已切分数据集）")
        layout["test"] = layout["valid"]
    dest.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        if split not in layout:
            log(f"警告：数据源缺少 split={split}，对应目录会为空。")
            (dest / split / "images").mkdir(parents=True, exist_ok=True)
            (dest / split / "labels").mkdir(parents=True, exist_ok=True)
            continue
        img_dir, lbl_dir = layout[split]
        stats = count_split_and_write(split, img_dir, lbl_dir, dest)
        log(f"{split}: {stats['images']} 张图片 / {stats['labeled_images']} 张带标注 / {stats['instances']} 个实例")


def split_train_into_test(dest: Path, layout: dict[str, tuple[Path, Path]]) -> None:
    """当数据源没有独立 test 集时，从 train 留出 20% 作为 test，剩余 80% 作为 train（固定 seed）。"""
    train_img, train_lbl = layout["train"]
    images = sorted(p for p in train_img.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    rng = random.Random(42)
    rng.shuffle(images)
    n_test = max(1, int(round(len(images) * 0.10))) if len(images) >= 20 else max(1, len(images) // 5)
    test_imgs = set(images[:n_test])
    dest.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        (dest / split / "images").mkdir(parents=True, exist_ok=True)
        (dest / split / "labels").mkdir(parents=True, exist_ok=True)
    # train -> train（排除 test）
    for img in images:
        if img in test_imgs:
            continue
        shutil.copy2(img, dest / "train" / "images" / img.name)
        lbl = train_lbl / f"{img.stem}.txt"
        if lbl.is_file():
            shutil.copy2(lbl, dest / "train" / "labels" / lbl.name)
    # train 留出 test
    for img in test_imgs:
        shutil.copy2(img, dest / "test" / "images" / img.name)
        lbl = train_lbl / f"{img.stem}.txt"
        if lbl.is_file():
            shutil.copy2(lbl, dest / "test" / "labels" / lbl.name)
    # valid 复用（若存在）
    if "valid" in layout:
        valid_img, valid_lbl = layout["valid"]
        for img in sorted(p for p in valid_img.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS):
            shutil.copy2(img, dest / "valid" / "images" / img.name)
            lbl = valid_lbl / f"{img.stem}.txt"
            if lbl.is_file():
                shutil.copy2(lbl, dest / "valid" / "labels" / lbl.name)
    else:
        # 从 train 剩余里再取 10% 做 valid
        rest = [p for p in images if p not in test_imgs]
        n_val = max(1, int(round(len(images) * 0.10))) if len(images) >= 20 else max(1, len(rest) // 5)
        for img in rest[:n_val]:
            shutil.copy2(dest / "train" / "images" / img.name, dest / "valid" / "images" / img.name)
            lbl = dest / "train" / "labels" / f"{img.stem}.txt"
            if lbl.is_file():
                shutil.copy2(lbl, dest / "valid" / "labels" / lbl.name)


def build_from_yolo_dir(src: Path, dest: Path, source_name: str) -> dict[int, str]:
    names = read_yaml_names(src / "data.yaml") if (src / "data.yaml").is_file() else {}
    if not names:
        # 也兼容 Roboflow 的 *.yaml
        for y in sorted(src.glob("*.yaml")):
            names = read_yaml_names(y)
            if names:
                break
    if not names:
        for y in sorted(src.glob("*.yml")):
            names = read_yaml_names(y)
            if names:
                break
    copy_yolo_dir(src, dest)
    if not names:
        # 从标签文件推断类别数
        class_ids: set[int] = set()
        for lbl in dest.rglob("*.txt"):
            if "labels" not in lbl.parts:
                continue
            for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = ln.split()
                if parts and parts[0].isdigit():
                    class_ids.add(int(parts[0]))
        max_id = max(class_ids) if class_ids else 0
        names = {i: COCO_NAMES.get(i, f"class_{i}") if source_name != "coco128" else f"class_{i}" for i in range(max_id + 1)}
    return names


def build_from_coco128(dest: Path, class_id: int, max_images: int | None) -> dict[int, str]:
    """从 Ultralytics coco128 中筛选指定类别，重映射为单类（id=0）。"""
    cache_dir = ROOT / "datasets" / "_cache"
    zip_path = download_file(COCO128_URL, cache_dir / "coco128.zip")
    src = extract_zip(zip_path, cache_dir / "coco128_unzipped")
    img_dir = src / "images" / "train2017"
    lbl_dir = src / "labels" / "train2017"
    if not img_dir.is_dir():
        # 某些压缩包多一层 coco128 目录
        hits = list(src.rglob("images"))
        if not hits:
            raise RuntimeError(f"coco128 压缩包结构异常：{src}")
        img_dir = hits[0] / "train2017" if (hits[0] / "train2017").is_dir() else hits[0]
        lbl_dir = img_dir.parent / "labels" / "train2017"
        if not lbl_dir.is_dir():
            lbl_dir = img_dir.parent / "labels"

    target_name = COCO_NAMES.get(class_id, f"class_{class_id}")
    selected: list[tuple[Path, Path, list[str]]] = []
    for img in sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS):
        lbl = lbl_dir / f"{img.stem}.txt"
        if not lbl.is_file():
            continue
        kept: list[str] = []
        for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) >= 5 and parts[0].isdigit() and int(parts[0]) == class_id:
                kept.append("0 " + " ".join(parts[1:]))
        if kept:
            selected.append((img, lbl, kept))
    if not selected:
        raise RuntimeError(f"coco128 中没有找到类别 {class_id} ({target_name}) 的标注")
    rng = random.Random(42)
    rng.shuffle(selected)
    if max_images and max_images < len(selected):
        selected = selected[:max_images]

    n = len(selected)
    n_test = max(1, round(n * 0.15)) if n >= 10 else max(1, n // 5)
    n_val = max(1, round(n * 0.15)) if n >= 10 else max(1, n // 5)
    splits = {
        "train": selected[: n - n_val - n_test],
        "valid": selected[n - n_val - n_test : n - n_test],
        "test": selected[n - n_test :],
    }
    if dest.exists():
        shutil.rmtree(dest)
    for split, items in splits.items():
        (dest / split / "images").mkdir(parents=True, exist_ok=True)
        (dest / split / "labels").mkdir(parents=True, exist_ok=True)
        for img, _lbl, kept in items:
            shutil.copy2(img, dest / split / "images" / img.name)
            (dest / split / "labels" / f"{img.stem}.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
        log(f"{split}: {len(items)} 张（仅保留类别 {class_id}:{target_name}，重映射为 0:{target_name}）")
    return {0: target_name}


def build_from_coco2017(dest: Path, category_id: int, max_images: int | None) -> dict[int, str]:
    """从 COCO val2017 筛选指定类别（COCO 官方 category_id，bicycle=2），转为 YOLO 格式。"""
    import zipfile

    cache_dir = ROOT / "datasets" / "_cache"
    images_zip = download_file(COCO_VAL_IMAGES_URL, cache_dir / "val2017.zip", timeout=300)
    annot_zip = download_file(COCO_VAL_ANNOT_URL, cache_dir / "annotations_trainval2017.zip", timeout=300)
    annot_name = "annotations/instances_val2017.json"
    with zipfile.ZipFile(annot_zip) as zf:
        # 兼容不同压缩包层级
        candidates = [n for n in zf.namelist() if n.endswith("instances_val2017.json")]
        if not candidates:
            raise RuntimeError("annotations_trainval2017.zip 中未找到 instances_val2017.json")
        annot_name = candidates[0]
        ann = json.loads(zf.read(annot_name).decode("utf-8"))

    cat_names = {int(c["id"]): c["name"] for c in ann.get("categories", [])}
    if category_id not in cat_names:
        raise RuntimeError(f"COCO category_id={category_id} 不存在，可选示例：2=bicycle")
    target_name = cat_names[category_id]

    image_meta = {int(im["id"]): im for im in ann.get("images", [])}
    per_image: dict[int, list[str]] = {}
    skipped = 0
    for a in ann.get("annotations", []):
        if int(a.get("category_id", -1)) != category_id:
            continue
        if a.get("iscrowd", 0):
            continue
        img_id = int(a["image_id"])
        meta = image_meta.get(img_id)
        if not meta:
            skipped += 1
            continue
        x, y, w, h = [float(v) for v in a.get("bbox", [0, 0, 0, 0])]
        W, H = float(meta["width"]), float(meta["height"])
        if w <= 1 or h <= 1 or W <= 0 or H <= 0:
            skipped += 1
            continue
        cx = min(max((x + w / 2.0) / W, 0.0), 1.0)
        cy = min(max((y + h / 2.0) / H, 0.0), 1.0)
        nw = min(max(w / W, 0.0), 1.0)
        nh = min(max(h / H, 0.0), 1.0)
        if nw <= 0 or nh <= 0:
            skipped += 1
            continue
        per_image.setdefault(img_id, []).append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    items = [(image_meta[i], lines) for i, lines in per_image.items() if lines]
    if not items:
        raise RuntimeError(f"COCO val2017 中没有类别 {category_id} ({target_name}) 的有效标注")
    rng = random.Random(42)
    rng.shuffle(items)
    if max_images and max_images < len(items):
        items = items[:max_images]

    n = len(items)
    n_test = max(1, round(n * 0.10)) if n >= 10 else max(1, n // 5)
    n_val = max(1, round(n * 0.10)) if n >= 10 else max(1, n // 5)
    splits = {
        "train": items[: n - n_val - n_test],
        "valid": items[n - n_val - n_test : n - n_test],
        "test": items[n - n_test :],
    }
    if dest.exists():
        shutil.rmtree(dest)
    for split in ("train", "valid", "test"):
        (dest / split / "images").mkdir(parents=True, exist_ok=True)
        (dest / split / "labels").mkdir(parents=True, exist_ok=True)

    wanted = {}
    for split, split_items in splits.items():
        for meta, lines in split_items:
            wanted[meta["file_name"]] = (split, lines)

    with zipfile.ZipFile(images_zip) as zf:
        by_basename = {Path(n).name: n for n in zf.namelist() if n.lower().endswith(".jpg")}
        extracted = 0
        for fname, (split, lines) in wanted.items():
            member = by_basename.get(fname)
            if member is None:
                log(f"警告：val2017.zip 中未找到 {fname}，跳过")
                continue
            target_img = dest / split / "images" / fname
            target_img.write_bytes(zf.read(member))
            (dest / split / "labels" / f"{Path(fname).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            extracted += 1
        log(f"从 COCO val2017 提取 {extracted} 张含类别 {category_id}:{target_name} 的图片（跳过无效标注 {skipped} 条）")
    for split, split_items in splits.items():
        log(f"{split}: {len(split_items)} 张（仅保留类别 {category_id}:{target_name}，重映射为 0:{target_name}）")
    return {0: target_name}


def build_from_roboflow(args: argparse.Namespace) -> Path:
    try:
        from roboflow import Roboflow  # type: ignore
    except ImportError as exc:
        raise RuntimeError("缺少 roboflow 包，请先执行 pip install roboflow") from exc
    api_key = args.api_key or os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("需要 Roboflow API Key：--api-key 或环境变量 ROBOFLOW_API_KEY")
    if not (args.roboflow_workspace and args.roboflow_project and args.roboflow_version):
        raise RuntimeError("请同时指定 --roboflow-workspace / --roboflow-project / --roboflow-version")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(args.roboflow_workspace).project(args.roboflow_project)
    download_dir = ROOT / "datasets" / "_cache" / f"roboflow_{args.roboflow_project}"
    dataset = project.version(int(args.roboflow_version)).download(args.format, location=str(download_dir), overwrite=True)
    return Path(dataset.location)


def write_config(yaml_path: Path, names: dict[int, str]) -> None:
    names_list = [names[i] for i in sorted(names)]
    lines = [
        "# 成员 5 独立基准数据集配置（由 members/m5_bench/prepare_dataset.py 生成/更新）",
        "path: ./datasets/bench_data",
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        "",
        f"nc: {len(names_list)}",
        f"names: {names_list!r}",
        "",
    ]
    yaml_path.write_text("\n".join(lines), encoding="utf-8")
    log(f"已写入数据配置：{yaml_path}")


def verify_dataset(dest: Path) -> dict[str, Any]:
    stats: dict[str, Any] = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "splits": {}}
    total_images = 0
    total_labeled = 0
    total_instances = 0
    cls_counter: Counter[str] = Counter()
    for split in ("train", "valid", "test"):
        img_dir = dest / split / "images"
        lbl_dir = dest / split / "labels"
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS) if img_dir.is_dir() else []
        labeled = 0
        instances = 0
        for img in images:
            lbl = lbl_dir / f"{img.stem}.txt"
            if lbl.is_file():
                lines = [ln for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                if lines:
                    labeled += 1
                instances += len(lines)
                for ln in lines:
                    cls_counter[ln.split()[0]] += 1
        stats["splits"][split] = {
            "images": len(images), "labeled_images": labeled, "instances": instances,
            "exists": img_dir.is_dir(),
        }
        total_images += len(images)
        total_labeled += labeled
        total_instances += instances
    stats.update({
        "total_images": total_images,
        "total_labeled_images": total_labeled,
        "total_instances": total_instances,
        "class_distribution": dict(cls_counter),
    })
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["roboflow", "zip", "dir", "coco2017", "coco128"], required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--yaml", type=Path, default=DEFAULT_YAML)
    parser.add_argument("--zip", dest="zip_path", type=Path, default=None)
    parser.add_argument("--dir", dest="dir_path", type=Path, default=None)
    parser.add_argument("--class-id", type=int, default=None,
                        help="coco2017: COCO 官方 category_id（bicycle=2）；coco128: 0-based 索引（bicycle=1）")
    parser.add_argument("--max-images", type=int, default=None, help="可选：最多保留多少张（用于快速冒烟验证）")
    parser.add_argument("--roboflow-workspace", default=None)
    parser.add_argument("--roboflow-project", default=None)
    parser.add_argument("--roboflow-version", default=None)
    parser.add_argument("--format", default="yolov8")
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()

    dest = args.out.resolve()
    yaml_path = args.yaml.resolve()
    dest.mkdir(parents=True, exist_ok=True)

    if args.source == "coco2017":
        class_id = args.class_id if args.class_id is not None else 2
        names = build_from_coco2017(dest, class_id, args.max_images)
        source_desc = f"COCO val2017 (COCO category {class_id} -> 0; 单类 rebuilt dataset)"
    elif args.source == "coco128":
        class_id = args.class_id if args.class_id is not None else 1
        names = build_from_coco128(dest, class_id, args.max_images)
        source_desc = f"Ultralytics coco128 (COCO class {class_id} -> 0)"
    elif args.source == "roboflow":
        src = build_from_roboflow(args)
        names = build_from_yolo_dir(src, dest, "roboflow")
        source_desc = f"Roboflow {args.roboflow_workspace}/{args.roboflow_project} v{args.roboflow_version} ({args.format})"
    elif args.source == "zip":
        if not args.zip_path or not args.zip_path.is_file():
            parser.error("--source zip 需要提供存在的 --zip <file>")
        tmp = ROOT / "datasets" / "_cache" / "zip_extracted"
        src = extract_zip(args.zip_path.resolve(), tmp)
        names = build_from_yolo_dir(src, dest, "zip")
        source_desc = f"local zip: {args.zip_path}"
    elif args.source == "dir":
        if not args.dir_path or not args.dir_path.is_dir():
            parser.error("--source dir 需要提供存在的 --dir <directory>")
        names = build_from_yolo_dir(args.dir_path.resolve(), dest, "dir")
        source_desc = f"local dir: {args.dir_path}"
    else:
        parser.error("未知 --source")
        return 2

    write_config(yaml_path, names)
    stats = verify_dataset(dest)
    stats["source"] = source_desc
    (dest / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"完成。总计 {stats['total_images']} 张图片 / {stats['total_labeled_images']} 张带标注 / {stats['total_instances']} 个目标实例")
    log(f"统计已保存 -> {dest / 'dataset_stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())