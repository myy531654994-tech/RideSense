"""ONNX FP16 导出与 GPU 同卡测速工具（warmup=20 + 连续 100 帧）。

用法：
  1) 评测 5 代横评全部权重并交付 weights/bench_v26n_fp16.onnx:
     python members/m5_bench/export_and_bench.py --bench-all
  2) 同时测速全组 4 个生产交付权重（临时 ONNX 放在 results/m5/prod_onnx/，不污染 weights/）:
     python members/m5_bench/export_and_bench.py --bench-all --prod-weights
  3) 单文件导出测速:
     python members/m5_bench/export_and_bench.py results/m5/V26n/weights/best.pt 640
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent
REPORT_DIR = MODULE / "report"
RESULT_DIR = ROOT / "results" / "m5"
WEIGHTS_DIR = ROOT / "weights"

BENCH_MODELS = [
    ("yolov5su", "V5s"),
    ("yolov10s", "V10s"),
    ("yolo12s", "V12s"),
    ("yolo26n", "V26n"),
    ("yolo26s", "V26s"),
]

PROD_WEIGHTS = [
    ("elevator", "weights/scene_a_best.pt", 640),
    ("night", "weights/scene_night_best.pt", 640),
    ("fire", "weights/scene_b_best.pt", 640),
    ("riding", "weights/scene_c_best.pt", 960),
]

FIELDS = [
    "model", "tag", "params_m", "gflops",
    "map50", "map50_95", "precision", "recall",
    "ebike_ap50", "bicycle_ap50",
    "pt_mean_ms", "pt_p95_ms", "pytorch_fps",
    "onnx_mean_ms", "onnx_p95_ms", "onnx_fps",
    "pt_size_mb", "onnx_size_mb", "speedup",
    "train_min", "nms_free", "precision_mode", "onnx_provider",
    "hardware", "imgsz", "epochs", "batch", "dataset", "mode",
    "status", "weight_path", "onnx_path", "tested_at", "error",
]


def cuda_sync(device: str) -> None:
    if str(device).lower() != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def measure(model: YOLO, imgsz: int, device: str, warmup: int, iters: int) -> dict[str, float]:
    img = np.random.default_rng(42).integers(0, 256, (imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(warmup):
        model.predict(img, imgsz=imgsz, device=device, verbose=False)
    cuda_sync(device)
    times: list[float] = []
    for _ in range(iters):
        cuda_sync(device)
        t0 = time.perf_counter()
        model.predict(img, imgsz=imgsz, device=device, verbose=False)
        cuda_sync(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / max(mean_ms, 1e-9), 2),
    }


def export_onnx(pt_path: Path, imgsz: int, device: str, half: bool) -> Path:
    use_half = bool(half and str(device).lower() != "cpu" and torch.cuda.is_available())
    pt_model = YOLO(str(pt_path))
    try:
        out = pt_model.export(
            format="onnx", imgsz=imgsz, half=use_half, simplify=True, device=device
        )
    except Exception as exc:
        print(f"  [warn] simplify=True 失败 ({exc})，回退 simplify=False 重试...", flush=True)
        pt_model = YOLO(str(pt_path))
        out = pt_model.export(
            format="onnx", imgsz=imgsz, half=use_half, simplify=False, device=device
        )
    del pt_model
    gc.collect()
    cuda_sync(device)
    return Path(out)


def check_ort_active_provider(onnx_path: Path, device: str) -> str:
    want = ["CUDAExecutionProvider", "CPUExecutionProvider"] if str(device).lower() != "cpu" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=want)
    active = sess.get_providers()
    del sess
    return active[0] if active else "unknown"


def bench_one(pt_path: Path, imgsz: int, device: str, warmup: int, iters: int, half: bool,
              onnx_dest: Path | None = None) -> dict[str, Any]:
    pt_mb = round(pt_path.stat().st_size / (1024 ** 2), 3)
    pt_model = YOLO(str(pt_path))
    pt_stats = measure(pt_model, imgsz, device, warmup, iters)
    del pt_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    onnx_path = export_onnx(pt_path, imgsz, device, half)
    if onnx_dest is not None and onnx_dest.resolve() != onnx_path.resolve():
        onnx_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(onnx_path), str(onnx_dest))
        onnx_path = onnx_dest

    active_provider = check_ort_active_provider(onnx_path, device)
    onnx_model = YOLO(str(onnx_path), task="detect")
    ox_stats = measure(onnx_model, imgsz, device, warmup, iters)
    del onnx_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ox_mb = round(onnx_path.stat().st_size / (1024 ** 2), 3)
    speedup = round(ox_stats["fps"] / max(pt_stats["fps"], 1e-9), 3)
    prec_mode = "fp16" if (half and str(device).lower() != "cpu" and torch.cuda.is_available()) else "fp32"
    print(
        f"  [PT] {pt_mb:.2f}MB | {pt_stats['mean_ms']:.2f}ms (p95={pt_stats['p95_ms']:.2f}) | {pt_stats['fps']:.1f} FPS\n"
        f"  [ONNX {prec_mode.upper()} | {active_provider}] {ox_mb:.2f}MB | {ox_stats['mean_ms']:.2f}ms (p95={ox_stats['p95_ms']:.2f}) | {ox_stats['fps']:.1f} FPS | 加速 {speedup:.2f}x",
        flush=True,
    )
    return {
        "pt_size_mb": pt_mb,
        "onnx_size_mb": ox_mb,
        "pt_mean_ms": pt_stats["mean_ms"],
        "pt_p95_ms": pt_stats["p95_ms"],
        "pytorch_fps": pt_stats["fps"],
        "onnx_mean_ms": ox_stats["mean_ms"],
        "onnx_p95_ms": ox_stats["p95_ms"],
        "onnx_fps": ox_stats["fps"],
        "speedup": speedup,
        "precision_mode": prec_mode,
        "onnx_provider": active_provider,
        "onnx_path": onnx_path.resolve().as_posix(),
    }


def hw_name(device: str) -> str:
    if str(device).lower() != "cpu" and torch.cuda.is_available():
        return torch.cuda.get_device_name(int(str(device).split(",")[0]))
    return f"CPU · {platform.processor() or platform.machine()}"


def run_bench_all(imgsz: int, device: str, warmup: int, iters: int, half: bool) -> None:
    json_path = REPORT_DIR / "benchmark.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"缺少横评主表: {json_path}，请先运行 run_benchmark.py")
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    by_model = {r["model"]: r for r in rows}

    for model_name, tag in BENCH_MODELS:
        pt_path = RESULT_DIR / tag / "weights" / "best.pt"
        if not pt_path.is_file():
            print(f"[SKIP] {tag} 权重不存在: {pt_path}", flush=True)
            continue
        print(f"\n========== ONNX 测速 [{tag}] {model_name} (imgsz={imgsz}) ==========", flush=True)
        res = bench_one(pt_path, imgsz, device, warmup, iters, half)
        row = by_model.setdefault(model_name, {"model": model_name, "tag": tag})
        row.update(res)
        row["hardware"] = hw_name(device)
        row["tested_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

        if model_name == "yolo26n" and res["precision_mode"] == "fp16":
            dst = WEIGHTS_DIR / "bench_v26n_fp16.onnx"
            shutil.copy2(res["onnx_path"], dst)
            print(f"  [交付] 已更新 {dst} ({dst.stat().st_size / (1024 ** 2):.2f} MB)", flush=True)

        # 增量回写，防止中断丢失
        ordered = [by_model[m] for m, _ in BENCH_MODELS if m in by_model]
        ordered.extend(v for k, v in by_model.items() if k not in dict(BENCH_MODELS))
        json_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
        with (REPORT_DIR / "benchmark.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(ordered)


def run_prod_weights(device: str, warmup: int, iters: int, half: bool) -> None:
    temp_dir = RESULT_DIR / "prod_onnx"
    temp_dir.mkdir(parents=True, exist_ok=True)
    results = []
    hw = hw_name(device)
    for scene, rel, imgsz in PROD_WEIGHTS:
        pt_path = ROOT / rel
        if not pt_path.is_file():
            print(f"[SKIP] {scene}: {rel} 不存在", flush=True)
            continue
        print(f"\n========== 生产权重测速 [{scene}] {rel} (imgsz={imgsz}) ==========", flush=True)
        # 先复制临时 pt 到 results/m5/prod_onnx 导出，绝不往 weights/ 写临时 onnx
        tmp_pt = temp_dir / pt_path.name
        shutil.copy2(pt_path, tmp_pt)
        res = bench_one(tmp_pt, imgsz, device, warmup, iters, half)
        res.update({
            "scene": scene,
            "weight_file": rel,
            "imgsz": imgsz,
            "hardware": hw,
            "tested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        results.append(res)
        if tmp_pt.exists():
            tmp_pt.unlink()

    out_json = REPORT_DIR / "prod_weights_bench.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    prod_fields = [
        "scene", "weight_file", "imgsz", "pt_size_mb", "onnx_size_mb",
        "pt_mean_ms", "pt_p95_ms", "pytorch_fps",
        "onnx_mean_ms", "onnx_p95_ms", "onnx_fps",
        "speedup", "precision_mode", "onnx_provider", "hardware", "tested_at",
    ]
    with (REPORT_DIR / "prod_weights_bench.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=prod_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[prod_weights] 已保存 {len(results)} 条实测结果 -> {out_json}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", type=Path, help="单个 .pt 权重文件路径")
    parser.add_argument("imgsz", nargs="?", type=int, default=640)
    parser.add_argument("--bench-all", action="store_true", help="导出并测速 5 代横评全部模型")
    parser.add_argument("--prod-weights", action="store_true", help="测速全组 4 个生产交付权重")
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    print(f"[export_and_bench] ORT available providers: {ort.get_available_providers()}", flush=True)
    if args.bench_all:
        run_bench_all(args.imgsz, args.device, args.warmup, args.iters, args.half)
    if args.prod_weights:
        run_prod_weights(args.device, args.warmup, args.iters, args.half)
    if not args.bench_all and not args.prod_weights:
        if args.target is None:
            parser.error("请指定 .pt 路径，或使用 --bench-all / --prod-weights")
        res = bench_one(args.target, args.imgsz, args.device, args.warmup, args.iters, args.half)
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
