# make_night.py — 自动生成 N1/N2 训练索引与统一夜间低照度测试集
import json
import random
import shutil
from pathlib import Path
import cv2
import numpy as np

# ★ 按解压后的实际目录修改
SRC_DIR = Path("datasets/scene_night")   # 内含 images/{train,val,test} 与 labels/{train,val,test}
SEED = 42
MANIFEST_PATH = SRC_DIR / ".make_night_manifest.json"
MANIFEST_TMP_PATH = SRC_DIR / ".make_night_manifest.tmp"


def write_manifest(generated_files: list[str]):
    MANIFEST_TMP_PATH.write_text(
        json.dumps({"generated_files": generated_files}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    MANIFEST_TMP_PATH.replace(MANIFEST_PATH)


def clear_previous_outputs():
    """Remove only files recorded by an earlier run of this script."""
    if MANIFEST_TMP_PATH.exists():
        MANIFEST_TMP_PATH.unlink()
    output_dirs = [
        SRC_DIR / "images" / "train_night_extra",
        SRC_DIR / "labels" / "train_night_extra",
        SRC_DIR / "images" / "test_night",
        SRC_DIR / "labels" / "test_night",
    ]
    if not MANIFEST_PATH.exists():
        existing = [p for folder in output_dirs if folder.exists() for p in folder.iterdir() if p.is_file()]
        existing.extend(p for p in (SRC_DIR / "train_n1_day.txt", SRC_DIR / "train_n2_mix.txt") if p.is_file())
        if existing:
            raise RuntimeError(
                "夜间输出目录已有文件，但缺少生成清单，无法安全清理旧结果："
                + str(existing[0])
            )
        return

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    root = SRC_DIR.resolve()
    for relative_path in manifest.get("generated_files", []):
        target = (SRC_DIR / relative_path).resolve()
        if root not in target.parents:
            raise RuntimeError(f"生成清单包含越界路径：{relative_path}")
        if target.is_file():
            target.unlink()
    MANIFEST_PATH.unlink()


def validate_split_labels(split: str, exts: set[str]):
    image_dir = SRC_DIR / "images" / split
    label_dir = SRC_DIR / "labels" / split
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"数据集需包含 images/{split} 与 labels/{split}")
    images = [p for p in sorted(image_dir.glob("*")) if p.suffix.lower() in exts]
    missing = [p for p in images if not (label_dir / f"{p.stem}.txt").is_file()]
    if missing:
        examples = ", ".join(p.name for p in missing[:8])
        raise RuntimeError(
            f"{split} 有 {len(missing)} 张图片缺少 YOLO 标签文件；"
            f"请补空 .txt 表示有意的纯负样本，或补齐标注。示例：{examples}"
        )
    if not images:
        raise RuntimeError(f"{split} 没有可读取的图片：{image_dir}")
    return images


def darken(img_bgr, gamma=2.3, add_noise=True):
    """物理近似 Gamma 压暗 + 轻度传感器暗噪点（模拟夜间监控低照度）"""
    out = np.clip((img_bgr / 255.0) ** gamma * 255.0, 0, 255).astype(np.float32)
    if add_noise:
        noise = np.random.normal(0, 5.5, out.shape).astype(np.float32)
        out = np.clip(out + noise, 0, 255)
    return out.astype(np.uint8)


def main():
    exts = {".jpg", ".jpeg", ".png"}
    tr_imgs = validate_split_labels("train", exts)
    validate_split_labels("val", exts)
    test_images = validate_split_labels("test", exts)
    if (SRC_DIR / "images" / "test_real").exists() or (SRC_DIR / "labels" / "test_real").exists():
        validate_split_labels("test_real", exts)
    clear_previous_outputs()
    rng = random.Random(SEED)
    np.random.seed(SEED)
    sampled_train = rng.sample(tr_imgs, int(len(tr_imgs) * 0.30))

    planned_outputs = ["train_n1_day.txt", "train_n2_mix.txt"]
    for image_path in sampled_train:
        planned_outputs.extend([
            f"images/train_night_extra/{image_path.stem}_night.jpg",
            f"labels/train_night_extra/{image_path.stem}_night.txt",
        ])
    for image_path in test_images:
        planned_outputs.extend([
            f"images/test_night/{image_path.stem}.jpg",
            f"labels/test_night/{image_path.stem}.txt",
        ])
    # Persist all intended outputs before the first file is created. If the run
    # is interrupted, the next invocation can safely remove any partial files.
    write_manifest(planned_outputs)

    # 1. N1 训练集清单 (纯原图)
    n1_paths = [p.resolve().as_posix() for p in tr_imgs]

    # 2. 生成 30% 暗光图供 N2 训练使用
    extra_img_dir = SRC_DIR / "images" / "train_night_extra"
    extra_lbl_dir = SRC_DIR / "labels" / "train_night_extra"
    extra_img_dir.mkdir(parents=True, exist_ok=True)
    extra_lbl_dir.mkdir(parents=True, exist_ok=True)

    n2_extra_paths = []
    for p in sampled_train:
        im = cv2.imread(str(p))
        if im is None:
            continue
        dark = darken(im, gamma=rng.uniform(2.0, 2.8), add_noise=True)
        dst = extra_img_dir / f"{p.stem}_night.jpg"
        if not cv2.imwrite(str(dst), dark):
            raise RuntimeError(f"无法写入暗光训练图：{dst}")
        lbl = SRC_DIR / "labels" / "train" / f"{p.stem}.txt"
        dst_lbl = extra_lbl_dir / f"{dst.stem}.txt"
        shutil.copy2(lbl, dst_lbl)
        n2_extra_paths.append(dst.resolve().as_posix())

    n1_list = SRC_DIR / "train_n1_day.txt"
    n2_list = SRC_DIR / "train_n2_mix.txt"
    n1_list.write_text("\n".join(n1_paths), encoding="utf-8")
    n2_list.write_text("\n".join(n1_paths + n2_extra_paths), encoding="utf-8")

    # 3. 把 test 集全部压暗一份形成统一夜间测试集 (供 N1 vs N2 公平对比)
    te_dark_img = SRC_DIR / "images" / "test_night"
    te_dark_lbl = SRC_DIR / "labels" / "test_night"
    te_dark_img.mkdir(parents=True, exist_ok=True)
    te_dark_lbl.mkdir(parents=True, exist_ok=True)
    te_cnt = 0
    for p in test_images:
        im = cv2.imread(str(p))
        if im is None:
            continue
        dst = te_dark_img / f"{p.stem}.jpg"
        if not cv2.imwrite(str(dst), darken(im, gamma=2.5, add_noise=True)):
            raise RuntimeError(f"无法写入夜间测试图：{dst}")
        lbl = SRC_DIR / "labels" / "test" / f"{p.stem}.txt"
        dst_lbl = te_dark_lbl / f"{p.stem}.txt"
        shutil.copy2(lbl, dst_lbl)
        te_cnt += 1

    print(f"完成! N1 train={len(n1_paths)} | N2 train={len(n1_paths)+len(n2_extra_paths)} | 夜间测试集={te_cnt}")


if __name__ == "__main__":
    main()
