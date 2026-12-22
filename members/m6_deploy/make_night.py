# make_night.py — 自动生成 N1/N2 训练索引与统一夜间低照度测试集
import random
import shutil
from pathlib import Path
import cv2
import numpy as np

# ★ 按解压后的实际目录修改
SRC_DIR = Path("datasets/scene_night")   # 内含 images/{train,val,test} 与 labels/{train,val,test}
SEED = 42


def darken(img_bgr, gamma=2.3, add_noise=True):
    """物理近似 Gamma 压暗 + 轻度传感器暗噪点（模拟夜间监控低照度）"""
    out = np.clip((img_bgr / 255.0) ** gamma * 255.0, 0, 255).astype(np.float32)
    if add_noise:
        noise = np.random.normal(0, 5.5, out.shape).astype(np.float32)
        out = np.clip(out + noise, 0, 255)
    return out.astype(np.uint8)


def main():
    rng = random.Random(SEED)
    np.random.seed(SEED)
    exts = {".jpg", ".jpeg", ".png"}

    # 1. N1 训练集清单 (纯原图)
    tr_imgs = [p for p in sorted((SRC_DIR / "images" / "train").glob("*")) if p.suffix.lower() in exts]
    n1_paths = [p.resolve().as_posix() for p in tr_imgs]

    # 2. 生成 30% 暗光图供 N2 训练使用
    extra_img_dir = SRC_DIR / "images" / "train_night_extra"
    extra_lbl_dir = SRC_DIR / "labels" / "train_night_extra"
    extra_img_dir.mkdir(parents=True, exist_ok=True)
    extra_lbl_dir.mkdir(parents=True, exist_ok=True)

    n2_extra_paths = []
    for p in rng.sample(tr_imgs, int(len(tr_imgs) * 0.30)):
        im = cv2.imread(str(p))
        if im is None:
            continue
        dark = darken(im, gamma=rng.uniform(2.0, 2.8), add_noise=True)
        dst = extra_img_dir / f"{p.stem}_night.jpg"
        cv2.imwrite(str(dst), dark)
        lbl = SRC_DIR / "labels" / "train" / f"{p.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, extra_lbl_dir / f"{dst.stem}.txt")
        n2_extra_paths.append(dst.resolve().as_posix())

    (SRC_DIR / "train_n1_day.txt").write_text("\n".join(n1_paths), encoding="utf-8")
    (SRC_DIR / "train_n2_mix.txt").write_text("\n".join(n1_paths + n2_extra_paths), encoding="utf-8")

    # 3. 把 test 集全部压暗一份形成统一夜间测试集 (供 N1 vs N2 公平对比)
    te_dark_img = SRC_DIR / "images" / "test_night"
    te_dark_lbl = SRC_DIR / "labels" / "test_night"
    te_dark_img.mkdir(parents=True, exist_ok=True)
    te_dark_lbl.mkdir(parents=True, exist_ok=True)
    te_cnt = 0
    for p in sorted((SRC_DIR / "images" / "test").glob("*")):
        if p.suffix.lower() not in exts:
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        cv2.imwrite(str(te_dark_img / f"{p.stem}.jpg"), darken(im, gamma=2.5, add_noise=True))
        lbl = SRC_DIR / "labels" / "test" / f"{p.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, te_dark_lbl / f"{p.stem}.txt")
        te_cnt += 1

    print(f"完成! N1 train={len(n1_paths)} | N2 train={len(n1_paths)+len(n2_extra_paths)} | 夜间测试集={te_cnt}")


if __name__ == "__main__":
    main()
