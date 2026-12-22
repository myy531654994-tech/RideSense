# compare_a1_a2.py — 在 test 集上挑 20 张拼出左 A1 右 A2 对比图
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

m1 = YOLO("results/m1/A1_base/weights/best.pt")
m2 = YOLO("results/m1/A2_aug/weights/best.pt")
out_dir = Path("results/m1/compare_vis")
out_dir.mkdir(parents=True, exist_ok=True)

for img_p in sorted(Path("datasets/scene_a/images/test").glob("*"))[:20]:
    if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue
    im = cv2.imread(str(img_p))
    left = m1.predict(im, conf=0.35, verbose=False)[0].plot()
    right = m2.predict(im, conf=0.35, verbose=False)[0].plot()
    cv2.putText(left, "A1 Baseline (No Aug)", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.putText(right, "A2 Mosaic+HSV Aug", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.imwrite(str(out_dir / f"cmp_{img_p.name}"), np.hstack([left, right]))
print("对比图已输出至:", out_dir)
