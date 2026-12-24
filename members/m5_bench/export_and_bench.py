"""Export one or more Ultralytics .pt weights to ONNX and benchmark both formats.

用法 1（单文件）: python members/m5_bench/export_and_bench.py results/m5/V26n/weights/best.pt 640
用法 2（批量）  : python members/m5_bench/export_and_bench.py weights/ 640
CPU 调试提示    : --device cpu --no-half
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "results" / "m5"
DEFAULT_WARMUP = 20
DEFAULT_ITERS = 100

# 与 run_benchmark.py 保持完全一致的字段集合
FIELDS = [
    "model", "tag", "params_m", "gflops", "map50", "map50_95",
    "pytorch_fps", "onnx_fps", "pt_mean_ms", "onnx_mean_ms",
    "pt_p95_ms", "onnx_p95_ms", "pt_size_mb", "onnx_size_mb", "speedup",
    "nms_free", "status", "weight_path", "onnx_path", "hardware",
    "tested_at", "imgsz", "epochs", "dataset", "mode", "precision", "error", "onnx_provider",
]
TAG_TO_MODEL = {
    "V5s": "yolov5su", "V10s": "yolov10s", "V12s": "yolo12s",
    "V26n": "yolo26n", "V26s": "yolo26s",
}


def sync(torch: Any, device: str) -> None:
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def measure(model: Any, imgsz: int, device: str, warmup: int, iters: int, torch: Any,
            is_onnx: bool = False) -> dict[str, float]:
    image = np.random.default_rng(42).integers(0, 256, (imgsz, imgsz, 3), dtype=np.uint8)
    kwargs: dict[str, Any] = {"imgsz": imgsz, "verbose": False}
    if not is_onnx:
        kwargs["device"] = device
    for _ in range(warmup):
        model.predict(image, **kwargs)
    times: list[float] = []
    for _ in range(iters):
        if not is_onnx:
            sync(torch, device)
        started = time.perf_counter()
        model.predict(image, **kwargs)
        if not is_onnx:
            sync(torch, device)
        times.append((time.perf_counter() - started) * 1000)
    values = np.asarray(times, dtype=np.float64)
    mean_ms = float(values.mean())
    return {
        "mean_ms": mean_ms,
        "p95_ms": float(np.percentile(values, 95)),
        "fps": 1000.0 / max(mean_ms, 1e-9),
    }


def infer_identity(path: Path) -> tuple[str, str]:
    """从权重路径推断 (model_name, tag)：results/m5/V26n/weights/best.pt -> (yolo26n, V26n)。"""
    if path.parent.name == "weights" and path.parents[1].name.startswith("V"):
        tag = path.parents[1].name
    else:
        tag = path.stem
    return TAG_TO_MODEL.get(tag, path.stem), tag


def find_weights(target: Path) -> list[Path]:
    if target.is_file():
        if target.suffix.lower() != ".pt":
            raise ValueError("Export input must be a .pt weight file.")
        return [target]
    return sorted(
        p for p in target.rglob("*.pt")
        if not any(tag in p.name.lower() for tag in ("cls", "pose", "obb"))
    )


def hardware(torch: Any, device: str) -> str:
    if device != "cpu" and torch.cuda.is_available():
        return torch.cuda.get_device_name(int(device.split(",")[0]))
    return f"CPU · {platform.processor() or platform.machine()}"


def ort_providers() -> str:
    try:
        import onnxruntime as ort
        return ",".join(ort.get_available_providers())
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {exc}"


def load_existing() -> dict[str, dict[str, Any]]:
    csv_path = REPORT_DIR / "benchmark.csv"
    merged: dict[str, dict[str, Any]] = {}
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            merged = {row["model"]: row for row in csv.DictReader(stream) if row.get("model")}
    return merged


def _same_condition(old: dict[str, Any], new: dict[str, Any]) -> bool:
    """只有输入尺寸、硬件、精度口径都一致时，才允许覆盖横评主表里的旧记录。"""
    def norm(v: Any) -> str:
        return str(v or "").strip().lower()
    return all(norm(old.get(k)) == norm(new.get(k)) for k in ("imgsz", "hardware", "precision"))


def append_accel_log(rows: list[dict[str, Any]]) -> Path:
    """记录每次加速测速的成绩（独立于同条件横评主表，供前端「加速测速」页展示最新结果）。"""
    log_path = REPORT_DIR / "accel_runs.json"
    history: list[dict[str, Any]] = []
    if log_path.is_file():
        try:
            loaded = json.loads(log_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except Exception:  # noqa: BLE001
            history = []
    history.extend(rows)
    history = history[-40:]
    log_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    return log_path


def save_report(rows: list[dict[str, Any]]) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORT_DIR / "benchmark.csv"
    merged = load_existing()
    appended: list[dict[str, Any]] = []
    for row in rows:
        old = merged.get(row["model"])
        # 同口径（同尺寸/同硬件/同精度）才更新横评主表；不同口径只写进加速测速记录，避免污染公平对比
        if old is None or _same_condition(old, row) or row.get("status") == "failed":
            merged[row["model"]] = row
        else:
            appended.append(row)
    ordered = list(merged.values())
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
    (REPORT_DIR / "benchmark.json").write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    # 全部加速测速记录（含不同口径）单独留档
    log_rows = []
    for row in rows:
        extra = {k: v for k, v in row.items() if k not in FIELDS or k in ("imgsz", "precision", "hardware", "onnx_provider", "tested_at", "weight_path", "onnx_path")}
        extra.setdefault("run_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        log_rows.append(extra)
    if log_rows:
        append_accel_log(log_rows)
    if appended:
        print(f"[存档] {len(appended)} 条不同口径的加速成绩已写入 results/m5/accel_runs.json（不覆盖同条件横评主表）", flush=True)
    return csv_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", type=Path, help="A .pt file or a directory searched recursively.")
    parser.add_argument("imgsz", nargs="?", type=int, default=640)
    parser.add_argument("--device", default="0", help="GPU device; use 'cpu' for non-FP16 CPU measurement.")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deliver-v26n", action="store_true",
                        help="将 V26n 导出的 ONNX 复制到 weights/bench_v26n_fp16.onnx")
    args = parser.parse_args()
    if args.warmup < 0 or args.iters < 1 or args.imgsz < 32:
        parser.error("imgsz must be >= 32, warmup >= 0 and iters >= 1")

    import torch
    from ultralytics import YOLO

    half = args.half
    if args.device == "cpu":
        if half:
            print("[提示] CPU 不支持 FP16 ONNX 推理，自动降级为 FP32（--no-half）。", flush=True)
        half = False
    elif not torch.cuda.is_available():
        raise RuntimeError("FP16 ONNX export requires a CUDA device. Use --device cpu --no-half for CPU testing.")
    else:
        torch.cuda.set_device(int(args.device.split(",")[0]))

    weights = find_weights(args.target.resolve())
    if not weights:
        raise FileNotFoundError(f"No detection .pt weights found under {args.target}")

    device_name = hardware(torch, args.device)
    providers = ort_providers()
    print(f"ORT providers: {providers}", flush=True)
    records: list[dict[str, Any]] = []

    for path in weights:
        print(f"\n========== {path.name} · {args.imgsz}px · {device_name} ==========", flush=True)
        try:
            model = YOLO(str(path))
            pt = measure(model, args.imgsz, args.device, args.warmup, args.iters, torch)
            export_kwargs: dict[str, Any] = {
                "format": "onnx", "imgsz": args.imgsz, "half": half,
                "simplify": True, "device": args.device,
            }
            onnx_path = Path(model.export(**export_kwargs))
            onnx_model = YOLO(str(onnx_path), task="detect")
            onnx = measure(onnx_model, args.imgsz, args.device, args.warmup, args.iters, torch, is_onnx=True)
            pt_mb = path.stat().st_size / 1024**2
            onnx_mb = onnx_path.stat().st_size / 1024**2
            rel_weight = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
            rel_onnx = onnx_path.relative_to(ROOT).as_posix() if onnx_path.is_relative_to(ROOT) else str(onnx_path)

            model_name, tag = infer_identity(path)
            old = load_existing().get(model_name, {})
            record = {
                **{k: old.get(k) for k in (
                    "params_m", "gflops", "map50", "map50_95", "nms_free", "epochs", "dataset"
                )},
                "model": model_name, "tag": tag,
                "pytorch_fps": round(pt["fps"], 4), "onnx_fps": round(onnx["fps"], 4),
                "pt_mean_ms": round(pt["mean_ms"], 4), "onnx_mean_ms": round(onnx["mean_ms"], 4),
                "pt_p95_ms": round(pt["p95_ms"], 4), "onnx_p95_ms": round(onnx["p95_ms"], 4),
                "pt_size_mb": round(pt_mb, 3), "onnx_size_mb": round(onnx_mb, 3),
                "speedup": round(onnx["fps"] / pt["fps"], 4),
                "weight_path": rel_weight, "onnx_path": rel_onnx,
                "hardware": device_name, "status": old.get("status") or "measured",
                "tested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "imgsz": args.imgsz,
                # mode 保留 run_benchmark 的横评口径（full / smoke）；仅做导出测速时记为 bench
                "mode": old.get("mode") if old.get("mode") in ("full", "smoke") else "bench",
                "precision": "fp16" if half else "fp32",
                "onnx_provider": providers,
            }
            records.append(record)
            print(f"[PyTorch]   {pt_mb:.2f} MB · mean {pt['mean_ms']:.2f} ms · p95 {pt['p95_ms']:.2f} ms · {pt['fps']:.1f} FPS",
                  flush=True)
            print(f"[ONNX {'FP16' if half else 'FP32'}] {onnx_mb:.2f} MB · mean {onnx['mean_ms']:.2f} ms · "
                  f"p95 {onnx['p95_ms']:.2f} ms · {onnx['fps']:.1f} FPS", flush=True)
            size_ratio = onnx_mb / max(pt_mb, 1e-9)
            print(f"[gain]      {onnx['fps'] / pt['fps']:.2f}x speed · size {size_ratio:.2f}x "
                  f"({'+' if size_ratio >= 1 else ''}{(size_ratio - 1) * 100:.1f}% vs .pt)", flush=True)

            if args.deliver_v26n and tag == "V26n":
                dst = ROOT / "weights" / ("bench_v26n_fp16.onnx" if half else "bench_v26n_fp32.onnx")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(onnx_path.read_bytes())
                record["delivered"] = True
                record["deliver_file"] = dst.relative_to(ROOT).as_posix()
                print(f"[deliver]   {dst}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[失败] {path}: {exc}", flush=True)
            model_name, tag = infer_identity(path)
            records.append({
                "model": model_name, "tag": tag,
                "status": "failed", "error": str(exc)[:500], "hardware": device_name,
                "weight_path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
                "mode": "bench", "precision": "fp16" if half else "fp32",
                "tested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })

    print(f"\nBenchmark summary saved to {save_report(records)}", flush=True)
    return 0 if all(r.get("status") != "failed" for r in records) else 2


if __name__ == "__main__":
    raise SystemExit(main())