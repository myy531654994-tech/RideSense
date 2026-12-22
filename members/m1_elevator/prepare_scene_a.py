# prepare_scene_a.py — 保存后根据你的原始数据集改 SRC_LIST 和 ID_MAP 即可运行
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

# ★ 配置区：按你解压后的实际路径与 data.yaml 类别编号修改
# 格式: (原始图片目录, 原始标签目录, {原始class_id: 新class_id})
# 新class_id 契约: 0 = ebike (电动自行车), 1 = bicycle (普通自行车)
SRC_LIST = [
    (Path("datasets/raw_scene_a/images"), Path("datasets/raw_scene_a/labels"), {0: 0, 1: 1}),
    # 如果有第 2 个数据集且 ID 相反，可再加一行:
    # (Path("datasets/raw_bike2/images"), Path("datasets/raw_bike2/labels"), {0: 1, 2: 0}),
]
OUT_DIR = Path("datasets/scene_a")
MAX_IMAGES = 1600   # 控制在 1500~1600 张，V100 训练 60 轮只要 ~15 分钟
SEED = 42


def get_group_id(stem: str) -> str:
    """尽量把同一视频抽帧 (如 cam01_vid02_0010.jpg) 分到同一组，防测试集泄露"""
    parts = stem.split("_")
    return "_".join(parts[:2]) if len(parts) >= 3 else stem


def main():
    rng = random.Random(SEED)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    samples = []  # (img_path, new_label_lines, group_id, primary_cls)

    for img_dir, lbl_dir, id_map in SRC_LIST:
        if not img_dir.exists():
            print(f"[跳过不存在目录] {img_dir}")
            continue
        for img_p in sorted(img_dir.rglob("*")):
            if img_p.suffix.lower() not in exts:
                continue
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            new_lines, classes = [], []
            if lbl_p.exists():
                for ln in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    sp = ln.strip().split()
                    if len(sp) != 5:
                        continue
                    old_id = int(float(sp[0]))
                    if old_id in id_map:
                        nid = id_map[old_id]
                        new_lines.append(f"{nid} {' '.join(sp[1:])}")
                        classes.append(nid)
            # 保留空标签负样本（占比会在后面控制）
            dom = Counter(classes).most_common(1)[0][0] if classes else -1
            samples.append((img_p, new_lines, get_group_id(img_p.stem), dom))

    rng.shuffle(samples)
    if len(samples) > MAX_IMAGES:
        samples = samples[:MAX_IMAGES]

    groups = defaultdict(list)
    for item in samples:
        groups[item[2]].append(item)
    gids = list(groups.keys())
    rng.shuffle(gids)

    n_total = len(samples)
    n_train, n_val = int(n_total * 0.8), int(n_total * 0.1)
    splits = {"train": [], "val": [], "test": []}
    for g in gids:
        if len(splits["train"]) < n_train:
            splits["train"].extend(groups[g])
        elif len(splits["val"]) < n_val:
            splits["val"].extend(groups[g])
        else:
            splits["test"].extend(groups[g])

    for split_name, items in splits.items():
        (OUT_DIR / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        dist = Counter()
        for idx, (img_p, new_lines, _, dom) in enumerate(items):
            dst_name = f"{split_name}_{idx:05d}{img_p.suffix.lower()}"
            shutil.copy2(img_p, OUT_DIR / "images" / split_name / dst_name)
            (OUT_DIR / "labels" / split_name / f"{Path(dst_name).stem}.txt").write_text(
                "\n".join(new_lines), encoding="utf-8"
            )
            dist[dom] += 1
        print(f"[{split_name}] images={len(items)} | 主类别分布 (-1=纯背景): {dict(sorted(dist.items()))}")


if __name__ == "__main__":
    main()
