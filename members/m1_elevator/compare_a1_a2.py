# compare_a1_a2.py — 扫描 test 集全部图片，优先挑选 A1 与 A2 差异显著的样本生成左右对比拼图
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[2]


def find_weights(run_name: str) -> Path:
    candidates = [
        ROOT_DIR / "runs" / "detect" / "results" / "m1" / run_name / "weights" / "best.pt",
        ROOT_DIR / "results" / "m1" / run_name / "weights" / "best.pt",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"未找到 {run_name} 的 best.pt，已检查: {candidates}")


def summarize_boxes(result) -> tuple[int, int, float]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return 0, 0, 0.0
    cls_list = boxes.cls.cpu().numpy().astype(int).tolist()
    conf_list = boxes.conf.cpu().numpy().tolist()
    return cls_list.count(0), cls_list.count(1), float(sum(conf_list))


def load_gt_counts(img_p: Path, lbl_dir: Path) -> tuple[int, int]:
    lp = lbl_dir / f"{img_p.stem}.txt"
    if not lp.exists():
        return 0, 0
    ebike, bicycle = 0, 0
    for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
        sp = ln.strip().split()
        if len(sp) != 5:
            continue
        cid = int(float(sp[0]))
        if cid == 0:
            ebike += 1
        elif cid == 1:
            bicycle += 1
    return ebike, bicycle


def main():
    w1 = find_weights("A1_base")
    w2 = find_weights("A2_aug")
    print(f"A1 weights: {w1}")
    print(f"A2 weights: {w2}")

    m1 = YOLO(str(w1))
    m2 = YOLO(str(w2))

    test_img_dir = ROOT_DIR / "datasets" / "scene_a" / "images" / "test"
    test_lbl_dir = ROOT_DIR / "datasets" / "scene_a" / "labels" / "test"
    out_dir = ROOT_DIR / "results" / "m1" / "compare_vis"
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    records = []

    for img_p in sorted(test_img_dir.glob("*")):
        if img_p.suffix.lower() not in exts:
            continue
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        r1 = m1.predict(im, conf=0.35, imgsz=640, verbose=False)[0]
        r2 = m2.predict(im, conf=0.35, imgsz=640, verbose=False)[0]

        gt_e, gt_b = load_gt_counts(img_p, test_lbl_dir)
        e1, b1, c1 = summarize_boxes(r1)
        e2, b2, c2 = summarize_boxes(r2)

        err1 = abs(e1 - gt_e) + abs(b1 - gt_b)
        err2 = abs(e2 - gt_e) + abs(b2 - gt_b)
        gain = err1 - err2  # 正值表示 A2 更接近标注真值
        diff = abs(e1 - e2) + abs(b1 - b2)
        conf_gain = c2 - c1
        score = gain * 100.0 + diff * 10.0 + conf_gain
        records.append((score, gain, diff, img_p, gt_e, gt_b, e1, b1, e2, b2, c1, c2, r1, r2))

    records.sort(key=lambda x: x[0], reverse=True)
    top_k = records[:20]

    for idx, (score, gain, diff, img_p, gt_e, gt_b, e1, b1, e2, b2, c1, c2, r1, r2) in enumerate(top_k, 1):
        left = r1.plot()
        right = r2.plot()
        h = max(left.shape[0], right.shape[0])
        if left.shape[0] != h:
            left = cv2.resize(left, (int(left.shape[1] * h / left.shape[0]), h))
        if right.shape[0] != h:
            right = cv2.resize(right, (int(right.shape[1] * h / right.shape[0]), h))
        font_scale = max(0.55, min(1.0, h / 720.0))
        thick = 2 if h >= 500 else 1
        cv2.putText(left, f"A1 Base | e:{e1} b:{b1} (GT e:{gt_e} b:{gt_b})", (12, int(34 * font_scale)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), thick)
        cv2.putText(right, f"A2 Aug  | e:{e2} b:{b2} (GT e:{gt_e} b:{gt_b})", (12, int(34 * font_scale)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thick)
        pair = np.hstack([left, right])
        out_name = f"cmp_{idx:02d}_{img_p.name}"
        cv2.imwrite(str(out_dir / out_name), pair)
        print(f"{out_name} | gain={gain:+.0f} diff={diff} | GT=({gt_e},{gt_b}) A1=({e1},{b1}) c={c1:.2f} | A2=({e2},{b2}) c={c2:.2f}")

    print(f"\n共生成 {len(top_k)} 张左右对比图 -> {out_dir}")


if __name__ == "__main__":
    main()
