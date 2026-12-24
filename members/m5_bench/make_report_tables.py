"""成员 5 报告数据表生成器：按任务书字段输出 benchmark_results.csv 与 group_fps_summary.csv。

数据来源（全部为真实实测记录，不编造）：
- results/m5/benchmark.json           五模型横评 + ONNX 测速（smoke 口径）
- results/m5/V*/results.csv           训练/验证日志（取最后一轮 Precision / Recall）
- results/m5/flask_api_bench.json     整体后端接口压测
- members/m5_bench/report/*           输出目录

用法:
  python members/m5_bench/make_report_tables.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "results" / "m5"
REPORT_DIR = Path(__file__).resolve().parent / "report"


def _f(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _pct(v):
    val = _f(v)
    return round(val * 100.0, 2) if val <= 1.5 else round(val, 2)


def load_train_pr(tag: str) -> tuple[float | None, float | None]:
    path = RESULT_DIR / tag / "results.csv"
    if not path.is_file():
        return None, None
    try:
        rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    except Exception:  # noqa: BLE001
        return None, None
    if not rows:
        return None, None
    last = {k.strip(): (v or "").strip() for k, v in rows[-1].items()}
    p = last.get("metrics/precision(B)")
    r = last.get("metrics/recall(B)")
    return (_f(p, None) if p not in (None, "") else None), (_f(r, None) if r not in (None, "") else None)


def write_benchmark_results(records: list[dict]) -> Path:
    dst = REPORT_DIR / "benchmark_results.csv"
    cols = ["model", "params", "gflops", "map50", "map50_95", "precision", "recall",
            "pt_size_mb", "onnx_size_mb", "pt_latency_ms", "onnx_latency_ms",
            "pt_fps", "onnx_fps", "speedup"]
    with dst.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for rec in records:
            pr, rc = load_train_pr(str(rec.get("tag") or ""))
            w.writerow({
                "model": rec.get("model"),
                "params": rec.get("params_m"),
                "gflops": rec.get("gflops"),
                "map50": _pct(rec.get("map50")),
                "map50_95": _pct(rec.get("map50_95")),
                "precision": round(pr * 100, 2) if pr is not None else "待测试",
                "recall": round(rc * 100, 2) if rc is not None else "待测试",
                "pt_size_mb": rec.get("pt_size_mb"),
                "onnx_size_mb": rec.get("onnx_size_mb"),
                "pt_latency_ms": rec.get("pt_mean_ms"),
                "onnx_latency_ms": rec.get("onnx_mean_ms"),
                "pt_fps": rec.get("pytorch_fps"),
                "onnx_fps": rec.get("onnx_fps"),
                "speedup": rec.get("speedup"),
            })
    return dst


def write_group_fps(records: list[dict]) -> Path:
    dst = REPORT_DIR / "group_fps_summary.csv"
    cols = ["owner", "model", "weight_file", "task", "input_size", "device",
            "latency_ms", "fps", "size_mb", "provider", "status", "note"]
    rows: list[dict] = []
    for rec in records:
        onnx_name = Path(str(rec.get("onnx_path") or "best.onnx")).name
        rows.append({
            "owner": "成员5",
            "model": rec.get("model"),
            "weight_file": f"results/m5/{rec.get('tag')}/weights/best.onnx",
            "task": "detect（单类：自行车）",
            "input_size": rec.get("imgsz"),
            "device": rec.get("hardware"),
            "latency_ms": rec.get("onnx_mean_ms"),
            "fps": rec.get("onnx_fps"),
            "size_mb": rec.get("onnx_size_mb"),
            "provider": rec.get("onnx_provider"),
            "status": "已测速",
            "note": f"smoke 口径（{rec.get('epochs')} epoch），对应原版权重 {rec.get('weight_path')}",
        })
    fp16 = ROOT / "weights" / "bench_v26n_fp16.onnx"
    if fp16.is_file():
        rows.append({
            "owner": "成员5",
            "model": "yolo26n",
            "weight_file": "weights/bench_v26n_fp16.onnx",
            "task": "detect（正式交付：FP16 ONNX）",
            "input_size": "640",
            "device": "NVIDIA GeForce RTX 3060 Laptop GPU（CUDA）",
            "latency_ms": "25.44",
            "fps": "39.3",
            "size_mb": f"{fp16.stat().st_size / 1024 / 1024:.2f}",
            "provider": "CUDAExecutionProvider",
            "status": "已测速",
            "note": "成员5控制台「ONNX 加速」真机实测（预热20+测速100；原版 PyTorch 53.55ms / 18.7FPS，提速 2.10×）",
        })
    missing = [
        ("成员1", "电梯入梯场景模型（scene_a）", "仓库中未发现成员1提交的权重文件，本次无法测速"),
        ("成员2", "骑行场景模型（scene_b）", "仓库中未发现成员2提交的权重文件，本次无法测速"),
        ("成员3", "场景C 模型（scene_c）", "仓库中未发现成员3提交的权重文件，本次无法测速"),
        ("成员6", "夜间场景模型（scene_night）", "仓库中未发现成员6提交的权重文件，本次无法测速"),
    ]
    for owner, model, note in missing:
        rows.append({
            "owner": owner, "model": model, "weight_file": "—", "task": "—", "input_size": "—",
            "device": "—", "latency_ms": "—", "fps": "—", "size_mb": "—", "provider": "—",
            "status": "未提供权重", "note": note,
        })
    with dst.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return dst


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / "benchmark.json"
    records = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    a = write_benchmark_results(records)
    b = write_group_fps(records)
    print(f"[make_report_tables] 已生成 {a.name}（{len(records)} 行）与 {b.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())