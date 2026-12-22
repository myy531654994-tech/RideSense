# prepare_scene_c.py — 先看解压目录里的 data.yaml 确认原始类别 ID!
import random
import shutil
from collections import Counter
from pathlib import Path

# ★ 配置区：根据解压后的 data.yaml 修改原始路径和映射字典
# 目标契约: 0 = helmet (戴头盔), 1 = no_helmet (未戴头盔)
SRC_IMAGES = Path("datasets/raw_scene_c/images")
SRC_LABELS = Path("datasets/raw_scene_c/labels")
ID_MAP = {
    0: 0,  # 例: 原 0="With Helmet" -> 新 0="helmet"
    1: 1,  # 例: 原 1="Without Helmet" -> 新 1="no_helmet"
    # 其他未列出的旧 ID (如 2="number_plate", 3="motorbike") 会自动忽略
}
OUT_DIR = Path("datasets/scene_c")
MAX_IMAGES = 2000  # 精选 2000 张，既够精度又保证 3 组实验 1 小时多全跑完
SEED = 42


def main():
    rng = random.Random(SEED)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    valid = []

    for img_p in sorted(SRC_IMAGES.rglob("*")):
        if img_p.suffix.lower() not in exts:
            continue
        lbl_p = SRC_LABELS / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        new_lines, classes = [], []
        for ln in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            sp = ln.strip().split()
            if len(sp) != 5:
                continue
            old_id = int(float(sp[0]))
            if old_id in ID_MAP:
                nid = ID_MAP[old_id]
                new_lines.append(f"{nid} {' '.join(sp[1:])}")
                classes.append(nid)
        if new_lines:  # 只保留至少包含 1 个 helmet/no_helmet 的有效图
            valid.append((img_p, new_lines, classes))

    print(f"扫描到有效头盔图片共 {len(valid)} 张")
    rng.shuffle(valid)
    valid = valid[:MAX_IMAGES]

    n = len(valid)
    n_train, n_val = int(n * 0.8), int(n * 0.1)
    splits = {"train": valid[:n_train], "val": valid[n_train:n_train + n_val], "test": valid[n_train + n_val:]}

    for sname, items in splits.items():
        (OUT_DIR / "images" / sname).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / sname).mkdir(parents=True, exist_ok=True)
        box_cnt = Counter()
        for idx, (img_p, new_lines, classes) in enumerate(items):
            dst_name = f"{sname}_{idx:05d}{img_p.suffix.lower()}"
            shutil.copy2(img_p, OUT_DIR / "images" / sname / dst_name)
            (OUT_DIR / "labels" / sname / f"{Path(dst_name).stem}.txt").write_text(
                "\n".join(new_lines), encoding="utf-8"
            )
            box_cnt.update(classes)
        print(f"[{sname}] images={len(items)} | 目标框统计 (0=helmet, 1=no_helmet): {dict(sorted(box_cnt.items()))}")


if __name__ == "__main__":
    main()
