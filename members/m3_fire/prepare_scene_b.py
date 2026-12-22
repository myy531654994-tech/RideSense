# prepare_scene_b.py — 从 D-Fire 自动均衡抽样并生成 B1/B2 严格对照清单
import random
import shutil
from pathlib import Path

# ★ 配置区：根据你解压的 D-Fire 实际路径与 class ID 核对修改
SRC_IMAGES = Path("datasets/raw_dfire/images")
SRC_LABELS = Path("datasets/raw_dfire/labels")
# D-Fire 常见为 0=smoke, 1=fire -> 映射为我们的契约 0=fire, 1=smoke
ID_MAP = {1: 0, 0: 1}

OUT_DIR = Path("datasets/scene_b")
N_POS_TARGET = 1700   # 有火/有烟正样本总数（8:1:1 拆 train/val/test）
N_NEG_TRAIN = 340     # 仅加入 B2 训练集的纯背景负样本（约占 B2 训练集 20%）
N_NEG_EVAL = 80       # 单独留出做误报压测的纯背景负样本（绝不进训练集！）
SEED = 42


def main():
    rng = random.Random(SEED)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    pos_items, neg_items = [], []

    for img_p in sorted(SRC_IMAGES.rglob("*")):
        if img_p.suffix.lower() not in exts:
            continue
        lbl_p = SRC_LABELS / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        txt = lbl_p.read_text(encoding="utf-8", errors="ignore").strip()
        if not txt:
            neg_items.append(img_p)
            continue
        new_lines = []
        for ln in txt.splitlines():
            sp = ln.strip().split()
            if len(sp) == 5 and int(float(sp[0])) in ID_MAP:
                nid = ID_MAP[int(float(sp[0]))]
                new_lines.append(f"{nid} {' '.join(sp[1:])}")
        if new_lines:
            pos_items.append((img_p, new_lines))

    print(f"扫描完成: 正样本={len(pos_items)} | 纯背景负样本={len(neg_items)}")
    rng.shuffle(pos_items)
    rng.shuffle(neg_items)

    pos_items = pos_items[:N_POS_TARGET]
    n = len(pos_items)
    n_tr, n_va = int(n * 0.8), int(n * 0.1)
    splits = {"train": pos_items[:n_tr], "val": pos_items[n_tr:n_tr + n_va], "test": pos_items[n_tr + n_va:]}

    for sname, items in splits.items():
        (OUT_DIR / "images" / sname).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / sname).mkdir(parents=True, exist_ok=True)
        for idx, (img_p, lines) in enumerate(items):
            dst = OUT_DIR / "images" / sname / f"{sname}_{idx:05d}{img_p.suffix.lower()}"
            shutil.copy2(img_p, dst)
            (OUT_DIR / "labels" / sname / f"{dst.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    # 拷贝纯负样本（训练集额外文件夹 + 独立误报压测文件夹）
    neg_tr_dir_img = OUT_DIR / "images" / "train_neg_extra"
    neg_tr_dir_lbl = OUT_DIR / "labels" / "train_neg_extra"
    neg_tr_dir_img.mkdir(parents=True, exist_ok=True)
    neg_tr_dir_lbl.mkdir(parents=True, exist_ok=True)

    neg_eval_dir = Path("datasets/hard_neg_eval")
    neg_eval_dir.mkdir(parents=True, exist_ok=True)

    tr_negs = neg_items[:N_NEG_TRAIN]
    ev_negs = neg_items[N_NEG_TRAIN:N_NEG_TRAIN + N_NEG_EVAL]

    train_pos_paths = sorted(p.resolve().as_posix() for p in (OUT_DIR / "images" / "train").glob("*"))
    train_neg_paths = []
    for idx, img_p in enumerate(tr_negs):
        dst = neg_tr_dir_img / f"neg_{idx:04d}{img_p.suffix.lower()}"
        shutil.copy2(img_p, dst)
        (neg_tr_dir_lbl / f"{dst.stem}.txt").write_text("", encoding="utf-8")  # 空标签文件!
        train_neg_paths.append(dst.resolve().as_posix())

    for idx, img_p in enumerate(ev_negs):
        shutil.copy2(img_p, neg_eval_dir / f"hardneg_{idx:04d}{img_p.suffix.lower()}")

    # 写出给 B1 / B2 使用的两份 txt 索引
    (OUT_DIR / "train_noneg.txt").write_text("\n".join(train_pos_paths), encoding="utf-8")
    (OUT_DIR / "train_neg.txt").write_text("\n".join(train_pos_paths + train_neg_paths), encoding="utf-8")
    print(f"完成! B1 train={len(train_pos_paths)} | B2 train={len(train_pos_paths) + len(train_neg_paths)} | 独立负样本压测={len(ev_negs)}")


if __name__ == "__main__":
    main()
