"""五代 YOLO 公平横向评测训练与测试集评估（控制变量 · GPU 640px）。

在完全相同的 datasets/scene_a（1,280 train / 160 val / 160 test）、seed=42、
imgsz=640、epochs=30、batch=12、amp=True 条件下，依次训练并评测：
  1. yolov5su (V5s)   — 经典 Anchor-Free 现代基准
  2. yolov10s (V10s)  — 端到端 NMS-Free 代表
  3. yolo12s  (V12s)  — Area Attention 代表（自动关闭 FlashAttention 回退 SDPA）
  4. yolo26n  (V26n)  — 极致轻量化边缘版
  5. yolo26s  (V26s)  — 高精度与速度平衡主力版

结果逐模型增量写入 members/m5_bench/report/benchmark.{json,csv}。
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 必须在 import torch / ultralytics 之前设置：兼容 Tesla V100 (Volta sm_70)
os.environ.setdefault("TORCH_BACKENDS_CUDA_ENABLE_FLASH_SDP", "0")
os.environ.setdefault("ULTRALYTICS_FLASH_ATTN", "0")

import torch

if hasattr(torch.backends.cuda, "enable_flash_sdp"):
    torch.backends.cuda.enable_flash_sdp(False)
if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
    torch.backends.cuda.enable_mem_efficient_sdp(True)
if hasattr(torch.backends.cuda, "enable_math_sdp"):
    torch.backends.cuda.enable_math_sdp(True)

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent
REPORT_DIR = MODULE / "report"
RESULT_DIR = ROOT / "results" / "m5"
PRETRAINED_DIR = RESULT_DIR / "pretrained"

# (model_name, pretrained_filename, tag, nms_free)
MODELS = [
    ("yolov5su", "yolov5su.pt", "V5s", "否"),
    ("yolov10s", "yolov10s.pt", "V10s", "是（端到端）"),
    ("yolo12s", "yolo12s.pt", "V12s", "否（Attention）"),
    ("yolo26n", "yolo26n.pt", "V26n", "可选"),
    ("yolo26s", "yolo26s.pt", "V26s", "可选"),
]
MODEL_NAMES = [m[0] for m in MODELS]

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


def hardware_name(device: str) -> str:
    if str(device).lower() != "cpu" and torch.cuda.is_available():
        return torch.cuda.get_device_name(int(str(device).split(",")[0]))
    return f"CPU · {platform.processor() or platform.machine()}"


def model_stats(yolo: YOLO, imgsz: int) -> tuple[float | None, float | None]:
    model = getattr(yolo, "model", None)
    if model is None:
        return None, None
    params = gflops = None
    try:
        info = model.info(detailed=False, verbose=False, imgsz=imgsz)
        if not (isinstance(info, (list, tuple)) and len(info) >= 4):
            info = model.info(detailed=False, verbose=True, imgsz=imgsz)
        if isinstance(info, (list, tuple)) and len(info) >= 4:
            params = float(info[1]) / 1_000_000
            gflops = float(info[3])
    except Exception:
        pass
    if params is None:
        try:
            params = sum(p.numel() for p in model.parameters()) / 1_000_000
        except Exception:
            pass
    return (
        round(params, 4) if params is not None else None,
        round(gflops, 4) if gflops is not None else None,
    )


def save_rows(rows_by_model: dict[str, dict[str, Any]]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ordered = [rows_by_model[m] for m in MODEL_NAMES if m in rows_by_model]
    ordered.extend(v for k, v in rows_by_model.items() if k not in MODEL_NAMES)
    csv_path = REPORT_DIR / "benchmark.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
    (REPORT_DIR / "benchmark.json").write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_existing() -> dict[str, dict[str, Any]]:
    json_path = REPORT_DIR / "benchmark.json"
    if not json_path.is_file():
        return {}
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        return {r["model"]: r for r in data if isinstance(r, dict) and r.get("model")}
    except Exception:
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(MODULE / "bench_data.yaml"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0")
    parser.add_argument("--models", default=None, help="逗号分隔的子集，例如 yolov5su,yolo26s")
    parser.add_argument("--skip-existing", action="store_true", help="跳过已完成且存在 best.pt 的模型")
    parser.add_argument("--eval-only", action="store_true", help="仅对已有 best.pt 做 test 集评测")
    args = parser.parse_args()

    data_path = Path(args.data).resolve()
    data_cfg = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    dataset_label = Path(data_cfg.get("path", "scene_a")).name
    hw = hardware_name(args.device)
    selected = (
        {m.strip() for m in args.models.split(",") if m.strip()}
        if args.models
        else set(MODEL_NAMES)
    )

    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    rows_by_model = load_existing()
    mode_tag = "gpu_full" if str(args.device).lower() != "cpu" else "cpu_smoke"

    print(f"[m5_bench] 硬件={hw} | 数据集={dataset_label} | imgsz={args.imgsz} | epochs={args.epochs} | batch={args.batch} | seed={args.seed}", flush=True)

    for model_name, weight_file, tag, nms_free in MODELS:
        if model_name not in selected:
            continue
        best_pt = RESULT_DIR / tag / "weights" / "best.pt"
        if args.skip_existing and best_pt.is_file() and rows_by_model.get(model_name, {}).get("status") == "evaluated":
            print(f"[SKIP] {model_name} ({tag}) 已评测且权重存在: {best_pt}", flush=True)
            continue

        print(f"\n========== [{tag}] {model_name} ==========", flush=True)
        row: dict[str, Any] = {
            "model": model_name,
            "tag": tag,
            "nms_free": nms_free,
            "hardware": hw,
            "imgsz": args.imgsz,
            "epochs": args.epochs,
            "batch": args.batch,
            "dataset": dataset_label,
            "mode": mode_tag,
            "tested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "failed",
            "error": "",
        }
        try:
            train_min = rows_by_model.get(model_name, {}).get("train_min")
            if not args.eval_only:
                pt_src = PRETRAINED_DIR / weight_file
                yolo = YOLO(str(pt_src))
                t0 = time.perf_counter()
                yolo.train(
                    data=str(data_path),
                    epochs=args.epochs,
                    imgsz=args.imgsz,
                    batch=args.batch,
                    device=args.device,
                    workers=args.workers,
                    seed=args.seed,
                    deterministic=True,
                    amp=True,
                    close_mosaic=10,
                    patience=args.epochs,
                    project=str(RESULT_DIR),
                    name=tag,
                    exist_ok=True,
                    verbose=False,
                )
                train_min = round((time.perf_counter() - t0) / 60.0, 2)
                del yolo
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if not best_pt.is_file():
                raise FileNotFoundError(f"未找到训练输出权重: {best_pt}")

            eval_yolo = YOLO(str(best_pt))
            params_m, gflops = model_stats(eval_yolo, 640)
            metrics = eval_yolo.val(
                data=str(data_path),
                split="test",
                imgsz=args.imgsz,
                batch=args.batch,
                workers=args.workers,
                device=args.device,
                plots=False,
                verbose=False,
            )

            box = metrics.box
            ap50_per_cls = list(getattr(box, "ap50", []))
            ebike_ap50 = round(float(ap50_per_cls[0]), 6) if len(ap50_per_cls) > 0 else None
            bicycle_ap50 = round(float(ap50_per_cls[1]), 6) if len(ap50_per_cls) > 1 else None

            row.update({
                "params_m": params_m,
                "gflops": gflops,
                "map50": round(float(box.map50), 6),
                "map50_95": round(float(box.map), 6),
                "precision": round(float(box.mp), 6),
                "recall": round(float(box.mr), 6),
                "ebike_ap50": ebike_ap50,
                "bicycle_ap50": bicycle_ap50,
                "pt_size_mb": round(best_pt.stat().st_size / (1024 ** 2), 3),
                "train_min": train_min,
                "status": "evaluated",
                "weight_path": best_pt.resolve().as_posix(),
            })
            print(
                f"[OK {tag}] Params={params_m}M | GFLOPs={gflops} | "
                f"mAP@0.5={row['map50']*100:.2f}% | mAP@0.5:0.95={row['map50_95']*100:.2f}% | "
                f"ebike_AP50={(ebike_ap50 or 0)*100:.2f}% | train={train_min} min",
                flush=True,
            )
            del eval_yolo
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[FAIL {tag}] {row['error']}", flush=True)
        finally:
            rows_by_model[model_name] = row
            save_rows(rows_by_model)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    ok_cnt = sum(1 for m in MODEL_NAMES if rows_by_model.get(m, {}).get("status") == "evaluated")
    print(f"\n[m5_bench] 完成：{ok_cnt}/{len(MODEL_NAMES)} 模型已评测 -> {REPORT_DIR / 'benchmark.json'}", flush=True)
    return 0 if ok_cnt == len(MODEL_NAMES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
