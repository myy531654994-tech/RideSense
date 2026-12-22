# export_and_bench.py
# 用法 1 (单文件): python export_and_bench.py results/m5/V26n/weights/best.pt 640
# 用法 2 (批量目录): python export_and_bench.py weights/ 640
import sys
import time
from pathlib import Path
import numpy as np
from ultralytics import YOLO


def measure(model, imgsz: int, warmup: int = 20, iters: int = 100):
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(warmup):
        model.predict(dummy, imgsz=imgsz, verbose=False)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=imgsz, verbose=False)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return float(arr.mean()), float(np.percentile(arr, 95)), float(1000.0 / arr.mean())


def process_one(pt_path: Path, imgsz: int):
    print(f"\n========== {pt_path.name} (imgsz={imgsz}) ==========")
    pt_model = YOLO(str(pt_path))
    pt_mean, pt_p95, pt_fps = measure(pt_model, imgsz)
    pt_mb = pt_path.stat().st_size / (1024 ** 2)
    print(f"[PyTorch]   size={pt_mb:.2f}MB | mean={pt_mean:.2f}ms | p95={pt_p95:.2f}ms | FPS={pt_fps:.1f}")

    onnx_path = Path(pt_model.export(format="onnx", imgsz=imgsz, half=True, simplify=True, device=0))
    onnx_model = YOLO(str(onnx_path), task="detect")
    ox_mean, ox_p95, ox_fps = measure(onnx_model, imgsz)
    ox_mb = onnx_path.stat().st_size / (1024 ** 2)
    print(f"[ONNX FP16] size={ox_mb:.2f}MB | mean={ox_mean:.2f}ms | p95={ox_p95:.2f}ms | FPS={ox_fps:.1f}")
    print(f"[加速比]    体积缩减={(1 - ox_mb/pt_mb)*100:.1f}% | 速度提升={ox_fps/pt_fps:.2f}x")


if __name__ == "__main__":
    target = Path(sys.argv[1])
    imgsz = int(sys.argv[2]) if len(sys.argv) >= 3 else 640
    if target.is_dir():
        for p in sorted(target.glob("*.pt")):
            if "cls" in p.name or "pose" in p.name:
                continue  # 跳过分类和姿态权重
            process_one(p, imgsz)
    else:
        process_one(target, imgsz)
