# crop_roi_init.py — 自动生成 ImageFolder 格式二分类集 datasets/roi_cls/{train,val}/{real_fire,fake_bg}
import random
import shutil
from pathlib import Path
import cv2

IMG_DIR = Path("datasets/raw_dfire/images")
LBL_DIR = Path("datasets/raw_dfire/labels")
EXTRA_FAKE_DIR = Path("datasets/extra_fake")  # 可选：放入晚霞/红灯/白雾图
OUT_DIR = Path("datasets/roi_cls")
MAX_PER_CLASS = 400  # 每类最多 400 张，总计 800 张，15 分钟训完两组对比
SEED = 42


def main():
    rng = random.Random(SEED)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    tmp_real = OUT_DIR / "_tmp_real"
    tmp_fake = OUT_DIR / "_tmp_fake"
    tmp_real.mkdir(parents=True, exist_ok=True)
    tmp_fake.mkdir(parents=True, exist_ok=True)

    real_cnt = fake_cnt = 0
    img_list = [p for p in sorted(IMG_DIR.rglob("*")) if p.suffix.lower() in exts]
    rng.shuffle(img_list)

    for img_p in img_list:
        if real_cnt >= MAX_PER_CLASS and fake_cnt >= MAX_PER_CLASS:
            break
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        h, w = im.shape[:2]
        lbl_p = LBL_DIR / f"{img_p.stem}.txt"
        lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()] if lbl_p.exists() else []

        if not lines and fake_cnt < MAX_PER_CLASS:
            # 纯背景无火图：随机裁一块 >= 128px 的区域做负样本
            cw, ch = min(max(w // 3, 128), w), min(max(h // 3, 128), h)
            x1 = rng.randint(0, max(w - cw, 0))
            y1 = rng.randint(0, max(h - ch, 0))
            cv2.imwrite(str(tmp_fake / f"bg_{fake_cnt:04d}.jpg"), im[y1:y1 + ch, x1:x1 + cw])
            fake_cnt += 1
        elif lines and real_cnt < MAX_PER_CLASS:
            sp = lines[0].split()
            if len(sp) != 5:
                continue
            _, cx, cy, bw, bh = map(float, sp)
            # 外扩 25% 上下文 (0.5 * 1.25 = 0.625)
            x1 = max(int((cx - bw * 0.625) * w), 0)
            y1 = max(int((cy - bh * 0.625) * h), 0)
            x2 = min(int((cx + bw * 0.625) * w), w)
            y2 = min(int((cy + bh * 0.625) * h), h)
            if x2 - x1 >= 24 and y2 - y1 >= 24:
                cv2.imwrite(str(tmp_real / f"real_{real_cnt:04d}.jpg"), im[y1:y2, x1:x2])
                real_cnt += 1

    # 额外并入高难干扰图（晚霞/红灯/白雾）
    if EXTRA_FAKE_DIR.exists():
        for p in sorted(EXTRA_FAKE_DIR.glob("*")):
            if p.suffix.lower() in exts:
                shutil.copy2(p, tmp_fake / f"hardfake_{p.name}")

    # 按 8:2 划分 train / val（ultralytics 分类任务标准目录结构）
    for cls_name, tmp_dir in [("real_fire", tmp_real), ("fake_bg", tmp_fake)]:
        files = sorted(tmp_dir.glob("*"))
        rng.shuffle(files)
        cut = int(len(files) * 0.8)
        for split, subset in [("train", files[:cut]), ("val", files[cut:])]:
            dst_dir = OUT_DIR / split / cls_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for f in subset:
                shutil.move(str(f), str(dst_dir / f.name))
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"[{cls_name}] total={len(files)} | train={cut} | val={len(files) - cut}")


if __name__ == "__main__":
    main()
