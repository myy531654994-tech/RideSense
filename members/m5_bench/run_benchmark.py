"""Train and evaluate the five YOLO models on one fixed benchmark dataset.

所有 5 个模型共享同一份 bench_data.yaml、seed=42、imgsz 与 epochs；
默认配置严格对齐执行手册：epochs=50, imgsz=640, seed=42, device=0。
6GB 显存机器可按 README 提示显式传入更小的 --batch / --workers 0。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 必须在 import torch / ultralytics 之前设置：Tesla V100 (sm_70) 不支持 FlashAttention-2
os.environ.setdefault("TORCH_BACKENDS_CUDA_ENABLE_FLASH_SDP", "0")
os.environ.setdefault("ULTRALYTICS_FLASH_ATTN", "0")

ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent
sys.path.insert(0, str(MODULE))

REPORT_DIR = ROOT / "results" / "m5"

# (model_name, pretrained_file, tag, default_batch, nms_free)
MODELS = [
    ("yolov5su", "yolov5su.pt", "V5s", 32, False),
    ("yolov10s", "yolov10s.pt", "V10s", 32, True),
    ("yolo12s", "yolo12s.pt", "V12s", 16, False),
    ("yolo26n", "yolo26n.pt", "V26n", 32, "optional"),
    ("yolo26s", "yolo26s.pt", "V26s", 32, "optional"),
]
MODEL_NAMES = [m[0] for m in MODELS]

# 与 export_and_bench.py 共用同一套字段，避免两个脚本互相覆盖丢字段
FIELDS = [
    "model", "tag", "params_m", "gflops", "map50", "map50_95",
    "pytorch_fps", "onnx_fps", "pt_mean_ms", "onnx_mean_ms",
    "pt_p95_ms", "onnx_p95_ms", "pt_size_mb", "onnx_size_mb", "speedup",
    "nms_free", "status", "weight_path", "onnx_path", "hardware",
    "tested_at", "imgsz", "epochs", "dataset", "mode", "precision", "error", "onnx_provider",
]


def yaml_data(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required; install the requirements first.") from exc
    with path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    dataset_root = Path(data.get("path", "."))
    if not dataset_root.is_absolute():
        dataset_root = ROOT / dataset_root
    for key in ("train", "val", "test"):
        split = data.get(key)
        if not split:
            raise ValueError(f"Dataset config is missing '{key}'.")
        split_path = Path(split)
        if not split_path.is_absolute():
            split_path = dataset_root / split_path
        if not split_path.exists():
            raise FileNotFoundError(f"Dataset split '{key}' does not exist: {split_path}")
    names = data.get("names")
    if not names or (isinstance(names, list) and names == ["object"]):
        raise ValueError("Replace the template class names in bench_data.yaml with the dataset's real names.")
    return data


def hardware_name(torch: Any) -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"CPU · {platform.processor() or platform.machine()}"


def model_stats(yolo: Any) -> tuple[float | None, float | None]:
    """返回 (Params M, GFLOPs@640)。Ultralytics 8.4 的 info(verbose=False) 返回 None，
    需要 verbose=True 才能拿到 (layers, params, grads, GFLOPs) 元组。"""
    model = getattr(yolo, "model", None)
    if model is None:
        return None, None
    params = gflops = None
    try:
        info = model.info(detailed=False, verbose=True, imgsz=640)
    except Exception:  # noqa: BLE001
        info = None
    if isinstance(info, (list, tuple)) and len(info) >= 4:
        try:
            params = float(info[1]) / 1_000_000
            gflops = float(info[3])
        except (TypeError, ValueError):
            params = gflops = None
    if params is None:
        try:
            params = sum(p.numel() for p in model.parameters()) / 1_000_000
        except Exception:  # noqa: BLE001
            params = None
    return (round(params, 4) if params is not None else None,
            round(gflops, 4) if gflops is not None else None)


def metric(metrics: Any, *paths: str) -> float | None:
    current = metrics
    try:
        for key in paths:
            current = getattr(current, key)
        return round(float(current), 6)
    except (AttributeError, TypeError, ValueError):
        return None


def load_existing() -> dict[str, dict[str, Any]]:
    csv_path = REPORT_DIR / "benchmark.csv"
    existing: dict[str, dict[str, Any]] = {}
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            existing = {row["model"]: row for row in csv.DictReader(stream) if row.get("model")}
    return existing


def write_rows(rows: list[dict[str, Any]]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORT_DIR / "benchmark.csv"
    existing = load_existing()
    existing.update({row["model"]: row for row in rows})
    ordered = [existing[name] for name in MODEL_NAMES if name in existing]
    ordered.extend(row for name, row in existing.items() if name not in MODEL_NAMES)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
    (REPORT_DIR / "benchmark.json").write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(MODULE / "bench_data.yaml"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="All five models use this same device; default: GPU 0.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=None, help="覆盖每个模型的默认 batch（6GB 显存建议 8~16）")
    parser.add_argument("--models", default=None, help="逗号分隔的模型子集，默认 5 个全部")
    parser.add_argument("--skip-train", action="store_true", help="Evaluate existing best.pt weights only.")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    data_path = Path(args.data).resolve()
    yaml_data(data_path)

    # 判断口径：与手册默认配置（50 epochs / 640 / GPU）不一致时标为 smoke，避免和正式横评混淆
    is_gpu_device = args.device.lower() != "cpu"
    full_protocol = args.epochs == 50 and args.imgsz == 640 and is_gpu_device
    run_mode = "full" if full_protocol else "smoke"

    selected = MODELS
    if args.models:
        wanted = {x.strip().lower() for x in args.models.split(",") if x.strip()}
        selected = [m for m in MODELS if m[0] in wanted or m[2].lower() in wanted]
        if not selected:
            parser.error(f"--models 未匹配到任何模型，可选：{MODEL_NAMES}")

    import torch
    from ultralytics import YOLO

    if is_gpu_device and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use an NVIDIA GPU environment or explicitly pass --device cpu.")
    if is_gpu_device:
        torch.cuda.set_device(int(args.device.split(",")[0]))
    hardware = hardware_name(torch)
    print(f"Benchmark device: {hardware}; data={data_path}; epochs={args.epochs}; imgsz={args.imgsz}; "
          f"seed=42; mode={run_mode}", flush=True)
    rows: list[dict[str, Any]] = []

    for name, model_file, tag, default_batch, nms_free in selected:
        weight = REPORT_DIR / tag / "weights" / "best.pt"
        batch = args.batch if args.batch else default_batch
        print(f"\n[{tag}] {name} — {'test existing weights' if args.skip_train else 'train then test'}", flush=True)
        try:
            if name == "yolo12s":
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(True)
                torch.backends.cuda.enable_math_sdp(True)
            if not args.skip_train:
                model = YOLO(model_file)
                model.train(
                    data=str(data_path), epochs=args.epochs, imgsz=args.imgsz, batch=batch,
                    device=args.device, seed=42, workers=args.workers,
                    project=str(REPORT_DIR), name=tag, exist_ok=True, verbose=True,
                )
            if not weight.is_file():
                print(f"Skipped {name}: trained weight not found at {weight}", file=sys.stderr, flush=True)
                rows.append({"model": name, "tag": tag, "nms_free": nms_free, "status": "missing_weight",
                             "hardware": hardware, "imgsz": args.imgsz, "epochs": args.epochs,
                             "dataset": data_path.name, "mode": run_mode})
                continue
            model = YOLO(str(weight))
            params_m, gflops = model_stats(model)
            result = model.val(
                data=str(data_path), split="test", imgsz=args.imgsz, device=args.device,
                project=str(REPORT_DIR), name=f"eval_{tag}", exist_ok=True,
            )
            row = {
                "model": name, "tag": tag, "params_m": params_m, "gflops": gflops,
                "map50": metric(result, "box", "map50"), "map50_95": metric(result, "box", "map"),
                "nms_free": nms_free, "status": "evaluated",
                "weight_path": str(weight.relative_to(ROOT)).replace("\\", "/"),
                "hardware": hardware, "imgsz": args.imgsz, "epochs": args.epochs,
                "dataset": data_path.name, "mode": run_mode,
                "tested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            # 合并旧记录里的测速字段，避免重新评测时把已测的 FPS 清空
            old = load_existing().get(name, {})
            for key in ("pytorch_fps", "onnx_fps", "pt_mean_ms", "onnx_mean_ms", "pt_p95_ms",
                        "onnx_p95_ms", "pt_size_mb", "onnx_size_mb", "speedup", "onnx_path",
                        "precision", "onnx_provider"):
                if old.get(key) not in (None, "") and key not in row:
                    row[key] = old[key]
            rows.append(row)
            print(f"{name}: mAP50={row['map50']} mAP50-95={row['map50_95']} params={params_m}M GFLOPs={gflops}",
                  flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[{tag}] {name} 运行失败: {exc}", file=sys.stderr, flush=True)
            rows.append({"model": name, "tag": tag, "nms_free": nms_free, "status": "failed",
                         "error": str(exc)[:500], "hardware": hardware, "imgsz": args.imgsz,
                         "epochs": args.epochs, "dataset": data_path.name, "mode": run_mode})
        write_rows(rows)

    write_rows(rows)
    (REPORT_DIR / "run_meta.json").write_text(json.dumps({
        "device": args.device, "hardware": hardware, "epochs": args.epochs, "imgsz": args.imgsz,
        "workers": args.workers, "batch_override": args.batch, "seed": 42, "mode": run_mode,
        "data": str(data_path), "tested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = all(row.get("status") == "evaluated" for row in rows)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())