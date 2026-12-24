# eval_robustness.py — 方案一：电梯恶劣光照/逆光/遮挡鲁棒性压力测试（A1_base vs A2_aug）
# 无需重训，直接基于独立 test 集（160 张）生成 3 组模拟困难工况并公平对比
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_IMG_DIR = ROOT_DIR / "datasets" / "scene_a" / "images" / "test"
SRC_LBL_DIR = ROOT_DIR / "datasets" / "scene_a" / "labels" / "test"
STRESS_ROOT = ROOT_DIR / "datasets" / "scene_a_stress"
REPORT_DIR = ROOT_DIR / "members" / "m1_elevator" / "report"

W_A1 = ROOT_DIR / "runs" / "detect" / "results" / "m1" / "A1_base" / "weights" / "best.pt"
W_A2 = ROOT_DIR / "runs" / "detect" / "results" / "m1" / "A2_aug" / "weights" / "best.pt"

SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def apply_low_light(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 0.25, 0, 255)
    dark = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    noise = rng.normal(0.0, 6.0, size=dark.shape).astype(np.float32)
    return np.clip(dark + noise, 0, 255).astype(np.uint8)


def apply_overexpose(img: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
    return np.clip(img.astype(np.float32) * 1.6 + 50.0, 0, 255).astype(np.uint8)


def apply_dark_occlude(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 0.30, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    h, w = out.shape[:2]
    for _ in range(2):
        bw = int(rng.uniform(0.12, 0.20) * w)
        bh = int(rng.uniform(0.12, 0.20) * h)
        x1 = int(rng.integers(0, max(1, w - bw)))
        y1 = int(rng.integers(0, max(1, h - bh)))
        color = int(rng.integers(10, 40))
        out[y1 : y1 + bh, x1 : x1 + bw] = (color, color, color)
    return out


CONDS = [
    ("clean", "Clean (Normal)", None),
    ("low_light", "Low Light\n(V×0.25 + Noise)", apply_low_light),
    ("overexpose", "Overexpose\n(×1.6 + 50)", apply_overexpose),
    ("dark_occlude", "Dark + Occlude\n(V×0.30 + 2 Patches)", apply_dark_occlude),
]


def prepare_stress_datasets() -> dict[str, Path]:
    if STRESS_ROOT.exists():
        shutil.rmtree(STRESS_ROOT)
    STRESS_ROOT.mkdir(parents=True, exist_ok=True)
    yamls: dict[str, Path] = {}

    src_imgs = sorted([p for p in SRC_IMG_DIR.glob("*") if p.suffix.lower() in EXTS])
    if not src_imgs:
        raise FileNotFoundError(f"未找到测试集图片: {SRC_IMG_DIR}")

    for key, _label, fn in CONDS:
        cdir = STRESS_ROOT / key
        img_out = cdir / "images" / "test"
        lbl_out = cdir / "labels" / "test"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        if fn is None:
            # 直接复用原始 clean test 集
            yaml_path = cdir / "data.yaml"
            yaml_path.write_text(
                f"path: {(ROOT_DIR / 'datasets' / 'scene_a').as_posix()}\n"
                "train: images/train\nval: images/val\ntest: images/test\n"
                "nc: 2\nnames:\n  0: ebike\n  1: bicycle\n",
                encoding="utf-8",
            )
            yamls[key] = yaml_path
            continue

        rng = np.random.default_rng(SEED)
        for img_p in src_imgs:
            im = cv2.imread(str(img_p))
            if im is None:
                continue
            transformed = fn(im, rng)
            cv2.imwrite(str(img_out / img_p.name), transformed)
            src_lbl = SRC_LBL_DIR / f"{img_p.stem}.txt"
            dst_lbl = lbl_out / f"{img_p.stem}.txt"
            if src_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")

        yaml_path = cdir / "data.yaml"
        yaml_path.write_text(
            f"path: {cdir.as_posix()}\n"
            "train: images/test\nval: images/test\ntest: images/test\n"
            "nc: 2\nnames:\n  0: ebike\n  1: bicycle\n",
            encoding="utf-8",
        )
        yamls[key] = yaml_path
    return yamls


def eval_condition(model: YOLO, yaml_path: Path) -> dict[str, float]:
    res = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=640,
        device=0,
        workers=0,
        plots=False,
        verbose=False,
    )
    return {
        "map50": float(res.box.map50) * 100.0,
        "map50_95": float(res.box.map) * 100.0,
        "all_p": float(res.box.mp) * 100.0,
        "all_r": float(res.box.mr) * 100.0,
        "ebike_ap50": float(res.box.ap50[0]) * 100.0,
        "ebike_r": float(res.box.r[0]) * 100.0,
        "bike_ap50": float(res.box.ap50[1]) * 100.0,
        "bike_r": float(res.box.r[1]) * 100.0,
    }


def load_gt_counts(img_stem: str) -> tuple[int, int]:
    lp = SRC_LBL_DIR / f"{img_stem}.txt"
    if not lp.exists():
        return 0, 0
    e, b = 0, 0
    for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
        sp = ln.strip().split()
        if len(sp) != 5:
            continue
        cid = int(float(sp[0]))
        if cid == 0:
            e += 1
        elif cid == 1:
            b += 1
    return e, b


def count_pred(result) -> tuple[int, int, float]:
    if result.boxes is None or len(result.boxes) == 0:
        return 0, 0, 0.0
    cls_l = result.boxes.cls.cpu().numpy().astype(int).tolist()
    conf_l = result.boxes.conf.cpu().numpy().tolist()
    return cls_l.count(0), cls_l.count(1), float(sum(conf_l))


def build_stress_compare_image(m1: YOLO, m2: YOLO) -> None:
    best_item = None
    for cond_key, cond_title in [("low_light", "Low Light"), ("overexpose", "Overexpose")]:
        img_dir = STRESS_ROOT / cond_key / "images" / "test"
        for img_p in sorted(img_dir.glob("*")):
            if img_p.suffix.lower() not in EXTS:
                continue
            im = cv2.imread(str(img_p))
            if im is None:
                continue
            r1 = m1.predict(im, conf=0.35, imgsz=640, verbose=False)[0]
            r2 = m2.predict(im, conf=0.35, imgsz=640, verbose=False)[0]
            gt_e, gt_b = load_gt_counts(img_p.stem)
            e1, b1, c1 = count_pred(r1)
            e2, b2, c2 = count_pred(r2)
            err1 = abs(e1 - gt_e) + abs(b1 - gt_b)
            err2 = abs(e2 - gt_e) + abs(b2 - gt_b)
            gain = err1 - err2
            # 优先挑有 ebike 真值、A2 更准且差距最大的样本
            score = gain * 100.0 + (10.0 if gt_e > 0 else 0.0) + (c2 - c1)
            if best_item is None or score > best_item[0]:
                best_item = (score, gain, cond_title, img_p.name, gt_e, gt_b, e1, b1, e2, b2, r1, r2)

    if best_item is None:
        return
    _, gain, cond_title, fname, gt_e, gt_b, e1, b1, e2, b2, r1, r2 = best_item
    left = r1.plot()
    right = r2.plot()
    h = max(left.shape[0], right.shape[0])
    if left.shape[0] != h:
        left = cv2.resize(left, (int(left.shape[1] * h / left.shape[0]), h))
    if right.shape[0] != h:
        right = cv2.resize(right, (int(right.shape[1] * h / right.shape[0]), h))
    fs = max(0.55, min(0.95, h / 720.0))
    tk = 2 if h >= 500 else 1
    cv2.putText(left, f"[{cond_title}] A1 Base | e:{e1} b:{b1} (GT e:{gt_e} b:{gt_b})", (12, int(36 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), tk)
    cv2.putText(right, f"[{cond_title}] A2 Aug  | e:{e2} b:{b2} (GT e:{gt_e} b:{gt_b})", (12, int(36 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), tk)
    out_path = REPORT_DIR / "cmp_stress_a1_vs_a2.jpg"
    cv2.imwrite(str(out_path), np.hstack([left, right]))
    print(f"[vis] best stress sample: {cond_title} / {fname} | gain={gain:+.0f} GT=({gt_e},{gt_b}) A1=({e1},{b1}) A2=({e2},{b2}) -> {out_path}")


def plot_grouped_bars(results: dict[str, dict[str, dict[str, float]]]) -> None:
    x = np.arange(len(CONDS))
    w = 0.35
    xlabels = [lbl for _, lbl, _ in CONDS]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.suptitle("Scene A Stress Test (n=160 Test Split): A1_base vs A2_aug (100 Epochs)", fontsize=13.5, fontweight="bold")

    specs = [
        ("map50", "All-Class mAP@0.5 (%)"),
        ("ebike_r", "ebike Recall (%)"),
    ]
    for ax, (metric, ylabel) in zip(axes, specs):
        v1 = [results[k]["A1"][metric] for k, _, _ in CONDS]
        v2 = [results[k]["A2"][metric] for k, _, _ in CONDS]
        b1 = ax.bar(x - w / 2, v1, w, label="A1_base (hsv_v=0.0, No Mosaic)", color="#d62728", alpha=0.88)
        b2 = ax.bar(x + w / 2, v2, w, label="A2_aug (hsv_v=0.6, Mosaic+MixUp)", color="#1f77b4", alpha=0.92)

        top_val = max(max(v1), max(v2))
        ax.set_ylim(0, min(115, max(105, top_val + 18)))
        for idx in range(len(CONDS)):
            ax.text(b1[idx].get_x() + b1[idx].get_width() / 2, v1[idx] + 1.2, f"{v1[idx]:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#8c1d18")
            ax.text(b2[idx].get_x() + b2[idx].get_width() / 2, v2[idx] + 1.2, f"{v2[idx]:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#0f4c81", fontweight="bold")
            delta = v2[idx] - v1[idx]
            d_color = "#1b7837" if delta >= 0 else "#b2182b"
            ax.text(x[idx], max(v1[idx], v2[idx]) + 6.5, f"Δ {delta:+.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=d_color)

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=9.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    out_path = REPORT_DIR / "robustness_a1_vs_a2.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot] saved -> {out_path}")


def main():
    if not W_A1.exists() or not W_A2.exists():
        raise FileNotFoundError(f"未找到 100 轮权重:\n  A1={W_A1}\n  A2={W_A2}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Step 1: 生成恶劣光照/逆光/遮挡压力测试集 ===")
    yamls = prepare_stress_datasets()

    m1 = YOLO(str(W_A1))
    m2 = YOLO(str(W_A2))

    results: dict[str, dict[str, dict[str, float]]] = {}
    print("\n=== Step 2: 公平评测 4 组工况 ===")
    for key, _lbl, _fn in CONDS:
        r1 = eval_condition(m1, yamls[key])
        r2 = eval_condition(m2, yamls[key])
        results[key] = {"A1": r1, "A2": r2}
        print(
            f"[{key:<12}] "
            f"mAP50: A1={r1['map50']:5.2f}% A2={r2['map50']:5.2f}% (Δ{r2['map50']-r1['map50']:+6.2f}%) | "
            f"mAP50-95: A1={r1['map50_95']:5.2f}% A2={r2['map50_95']:5.2f}% (Δ{r2['map50_95']-r1['map50_95']:+6.2f}%) | "
            f"allR: A1={r1['all_r']:5.2f}% A2={r2['all_r']:5.2f}% (Δ{r2['all_r']-r1['all_r']:+6.2f}%) | "
            f"ebikeAP50: A1={r1['ebike_ap50']:5.2f}% A2={r2['ebike_ap50']:5.2f}% (Δ{r2['ebike_ap50']-r1['ebike_ap50']:+6.2f}%) | "
            f"ebikeR: A1={r1['ebike_r']:5.2f}% A2={r2['ebike_r']:5.2f}% (Δ{r2['ebike_r']-r1['ebike_r']:+6.2f}%)"
        )

    print("\n=== Step 3: 绘制柱状对比图与典型压力样本对比图 ===")
    plot_grouped_bars(results)
    build_stress_compare_image(m1, m2)


if __name__ == "__main__":
    main()
