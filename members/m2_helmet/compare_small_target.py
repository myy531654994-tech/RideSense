# compare_small_target.py — 自动按“多检出数量”排序生成 C1 vs C2 左右对比图
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

m1 = YOLO("results/m2/C1_s_640/weights/best.pt")
m2 = YOLO("results/m2/C2_s_960/weights/best.pt")
out_dir = Path("results/m2/compare_small")
out_dir.mkdir(parents=True, exist_ok=True)

records = []
for img_p in sorted(Path("datasets/scene_c/images/test").glob("*")):
    if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue
    im = cv2.imread(str(img_p))
    r1 = m1.predict(im, imgsz=640, conf=0.35, verbose=False)[0]
    r2 = m2.predict(im, imgsz=960, conf=0.35, verbose=False)[0]
    diff = len(r2.boxes) - len(r1.boxes)
    if diff > 0:
        records.append((diff, img_p.name, r1, r2))

records.sort(key=lambda x: x[0], reverse=True)
for diff, name, r1, r2 in records[:10]:
    left, right = r1.plot(), r2.plot()
    cv2.putText(left, f"C1 s@640 (det={len(r1.boxes)})", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.putText(right, f"C2 s@960 (det={len(r2.boxes)}, +{diff})", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.imwrite(str(out_dir / f"diff{diff}_{name}"), np.hstack([left, right]))
print(f"已筛出 {len(records[:10])} 张 C2 明显多检出小目标的对比图 -> {out_dir}")
