# eval_false_positive.py — 在 datasets/hard_neg_eval/ 上对比 B1 与 B2 谁更容易“瞎报警”
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

m1 = YOLO("results/m3/B1_no_neg/weights/best.pt")
m2 = YOLO("results/m3/B2_neg_hprotect/weights/best.pt")
eval_dir = Path("datasets/hard_neg_eval")
out_dir = Path("results/m3/fp_compare")
out_dir.mkdir(parents=True, exist_ok=True)

imgs = [p for p in sorted(eval_dir.glob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
fp1 = fp2 = saved = 0

for p in imgs:
    im = cv2.imread(str(p))
    r1 = m1.predict(im, conf=0.35, verbose=False)[0]
    r2 = m2.predict(im, conf=0.35, verbose=False)[0]
    b1_hit, b2_hit = len(r1.boxes) > 0, len(r2.boxes) > 0
    fp1 += int(b1_hit)
    fp2 += int(b2_hit)
    # 自动保存“B1 误报但 B2 没误报”的经典对比图
    if b1_hit and not b2_hit and saved < 10:
        left, right = r1.plot(), r2.plot()
        cv2.putText(left, "B1 No-Neg (FALSE ALARM!)", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(right, "B2 +Neg+HSV (CLEAN)", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imwrite(str(out_dir / f"fpfix_{p.name}"), np.hstack([left, right]))
        saved += 1

print(f"测试负样本总数: {len(imgs)}")
print(f"B1 误报图片数: {fp1} ({fp1/max(len(imgs),1)*100:.1f}%)")
print(f"B2 误报图片数: {fp2} ({fp2/max(len(imgs),1)*100:.1f}%)")
print(f"经典抑误报对比图已保存 {saved} 张 -> {out_dir}")
