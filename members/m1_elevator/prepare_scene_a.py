# prepare_scene_a.py — 清洗、重映射标签 (0: ebike, 1: bicycle) 并按 8:1:1 分层分组切分
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

# 配置区：格式 (原始图片目录, 原始标签目录, {原始class_id: 新class_id})
# 数据源: kingfisher-panther/electric-bicycle-entering-elevator (CC BY 4.0)
# 原始类别: 0=Baby-carriage, 1=Electric-bicycle, 2=bicycle, 3=person, 4=wheelchair
# 新class_id 契约: 0 = ebike (电动自行车), 1 = bicycle (普通自行车)
SRC_LIST = [
    (ROOT_DIR / "datasets" / "raw_scene_a" / "images", ROOT_DIR / "datasets" / "raw_scene_a" / "labels", {1: 0, 2: 1}),
]
OUT_DIR = ROOT_DIR / "datasets" / "scene_a"
MAX_IMAGES = 1600
SEED = 42


def get_group_id(stem: str) -> str:
    """尽量把同一视频抽帧 (如 cam01_vid02_0010.jpg) 分到同一组，防测试集泄露"""
    parts = stem.split("_")
    if len(parts) >= 3 and len(parts[-1]) == 6:
        # 兼容 download_scene_a.py 的 <name>_<id6> 命名
        core = parts[:-1]
        if len(core) >= 3:
            return "_".join(core[:2])
        return stem
    return "_".join(parts[:2]) if len(parts) >= 3 else stem


def find_label_path(img_p: Path, img_dir: Path, lbl_dir: Path) -> Path | None:
    rel = img_p.relative_to(img_dir)
    cand = lbl_dir / rel.with_suffix(".txt")
    if cand.exists():
        return cand
    cand2 = lbl_dir / f"{img_p.stem}.txt"
    if cand2.exists():
        return cand2
    return None


def parse_valid_yolo_lines(lbl_p: Path | None, id_map: dict[int, int]) -> tuple[list[str], list[int]]:
    new_lines: list[str] = []
    classes: list[int] = []
    if lbl_p is None or not lbl_p.exists():
        return new_lines, classes
    for ln in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
        sp = ln.strip().split()
        if len(sp) != 5:
            continue
        try:
            old_id = int(float(sp[0]))
            cx, cy, w, h = (float(v) for v in sp[1:])
        except ValueError:
            continue
        if old_id not in id_map:
            continue
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            continue
        nid = id_map[old_id]
        new_lines.append(f"{nid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        classes.append(nid)
    return new_lines, classes


def split_groups_811(items: list[tuple], rng: random.Random) -> dict[str, list[tuple]]:
    groups = defaultdict(list)
    for item in items:
        groups[item[2]].append(item)
    gids = list(groups.keys())
    rng.shuffle(gids)

    n_total = len(items)
    n_train = int(round(n_total * 0.8))
    n_val = int(round(n_total * 0.1))

    splits = {"train": [], "val": [], "test": []}
    for g in gids:
        if len(splits["train"]) < n_train:
            splits["train"].extend(groups[g])
        elif len(splits["val"]) < n_val:
            splits["val"].extend(groups[g])
        else:
            splits["test"].extend(groups[g])
    return splits


def main():
    rng = random.Random(SEED)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    samples = []  # (img_path, new_label_lines, group_id, stratum_cls)

    for img_dir, lbl_dir, id_map in SRC_LIST:
        if not img_dir.exists():
            print(f"[跳过不存在目录] {img_dir}")
            continue
        for img_p in sorted(img_dir.rglob("*")):
            if img_p.suffix.lower() not in exts:
                continue
            lbl_p = find_label_path(img_p, img_dir, lbl_dir)
            new_lines, classes = parse_valid_yolo_lines(lbl_p, id_map)
            # 分层键: 若包含 bicycle (1) 优先归入 1 层，确保对照类在 train/val/test 均匀分布
            if 1 in classes:
                stratum = 1
            elif 0 in classes:
                stratum = 0
            else:
                stratum = -1
            samples.append((img_p, new_lines, get_group_id(img_p.stem), stratum))

    if not samples:
        raise SystemExit("[error] 未找到任何有效图片，请先运行 download_scene_a.py")

    rng.shuffle(samples)
    if len(samples) > MAX_IMAGES:
        samples = samples[:MAX_IMAGES]

    # 按 stratum 分层、层内按 group_id 分组进行 8:1:1 切分
    by_stratum = defaultdict(list)
    for item in samples:
        by_stratum[item[3]].append(item)

    splits = {"train": [], "val": [], "test": []}
    for s_key in sorted(by_stratum.keys()):
        part = split_groups_811(by_stratum[s_key], rng)
        for k in splits:
            splits[k].extend(part[k])

    for k in splits:
        rng.shuffle(splits[k])

    # 写入前清空旧目录，防止残留旧切分文件
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    for split_name, items in splits.items():
        (OUT_DIR / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        img_dist = Counter()
        box_dist = Counter()
        for idx, (img_p, new_lines, _, stratum) in enumerate(items):
            dst_name = f"{split_name}_{idx:05d}{img_p.suffix.lower()}"
            shutil.copy2(img_p, OUT_DIR / "images" / split_name / dst_name)
            (OUT_DIR / "labels" / split_name / f"{Path(dst_name).stem}.txt").write_text(
                "\n".join(new_lines), encoding="utf-8"
            )
            img_dist[stratum] += 1
            for ln in new_lines:
                box_dist[int(ln.split()[0])] += 1
        print(
            f"[{split_name}] images={len(items)} | 分层图片分布 (0=纯ebike, 1=含bicycle, -1=难负样本): "
            f"{dict(sorted(img_dist.items()))} | 框数分布 (0=ebike, 1=bicycle): {dict(sorted(box_dist.items()))}"
        )
    print(f"完成! 总计切分图像: {sum(len(v) for v in splits.values())} -> {OUT_DIR}")


if __name__ == "__main__":
    main()
