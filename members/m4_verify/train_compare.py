"""训练并对比 M4_n / M4_s 二级复核分类器，回填实验表并拷贝最优权重。

对应手册 Step 3，用官方 Ultralytics CLI/API 即可，无需手写分类 yaml：

    python members/m4_verify/train_compare.py \
        --data datasets/roi_cls --epochs 30 --imgsz 224 --batch 64 --device 0

产物：
    results/m4/M4_cls_n/weights/best.pt
    results/m4/M4_cls_s/weights/best.pt
    results/m4/experiment_table.{md,csv}
    results/m4/metrics.json
    members/m4_verify/report/experiment_table.{md,csv}
    weights/stage2_cls_best.pt            （按 --select 规则自动复制）
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import statistics
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT_DIR / "datasets" / "roi_cls"
DEFAULT_PROJECT = ROOT_DIR / "results" / "m4"
DEFAULT_WEIGHTS = ROOT_DIR / "weights" / "stage2_cls_best.pt"
DEFAULT_REPORT_DIR = Path(__file__).resolve().parent / "report"
ACC_TARGET = 0.92
LATENCY_TARGET_MS = 5.0
DEFAULT_MODELS = "M4_n=yolo26n-cls.pt,M4_s=yolo26s-cls.pt"


def parse_model_specs(text: str) -> List[Tuple[str, str]]:
    specs: List[Tuple[str, str]] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit(f"模型规格应为 名称=权重，收到: {item}")
        name, model = item.split("=", 1)
        name, model = name.strip(), model.strip()
        if not name or not model:
            raise SystemExit(f"模型规格不完整: {item}")
        specs.append((name, model))
    if not specs:
        raise SystemExit("--models 不能为空，例如 M4_n=yolo26n-cls.pt,M4_s=yolo26s-cls.pt")
    return specs


def _metric(metrics: Any, *names: str) -> Optional[float]:
    for name in names:
        value = getattr(metrics, name, None)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    results_dict = getattr(metrics, "results_dict", None)
    if isinstance(results_dict, dict):
        for name in names:
            value = results_dict.get(name)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
    return None


def _params_m(model: Any) -> float:
    try:
        return sum(p.numel() for p in model.model.parameters()) / 1_000_000.0
    except Exception:
        return float("nan")


def _synchronize() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def benchmark_single(
    weight: Path,
    imgsz: int,
    device: str,
    runs: int = 50,
    warmup: int = 10,
) -> Dict[str, float]:
    """测单张 224 图片端到端 predict 耗时（含前后处理）。"""
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(str(weight))
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(max(0, warmup)):
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
    _synchronize()

    times_ms: List[float] = []
    for _ in range(max(1, runs)):
        _synchronize()
        start = time.perf_counter()
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
        _synchronize()
        times_ms.append((time.perf_counter() - start) * 1000.0)

    ordered = sorted(times_ms)
    p95 = ordered[min(len(ordered) - 1, int(round(len(ordered) * 0.95)) - 1)]
    return {
        "latency_ms_mean": round(statistics.fmean(times_ms), 3),
        "latency_ms_median": round(statistics.median(times_ms), 3),
        "latency_ms_p95": round(p95, 3),
        "runs": len(times_ms),
        "warmup": warmup,
    }


def _environment() -> Dict[str, Any]:
    env: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    try:
        import ultralytics

        env["ultralytics"] = ultralytics.__version__
    except Exception:
        env["ultralytics"] = "unknown"
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["gpu"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        )
    except Exception:
        env["torch"] = "unknown"
        env["cuda_available"] = False
        env["gpu"] = "unknown"
    return env


def train_one(
    name: str,
    model_name: str,
    data: Path,
    args: argparse.Namespace,
    project: Path,
) -> Dict[str, Any]:
    from ultralytics import YOLO

    record: Dict[str, Any] = {
        "name": name,
        "model": model_name,
        "status": "failed",
        "top1_acc": None,
        "top5_acc": None,
        "params_m": None,
        "latency_ms_mean": None,
        "latency_ms_median": None,
        "latency_ms_p95": None,
        "best_weight": "",
        "train_dir": "",
        "val_dir": "",
        "error": "",
    }
    print(f"\n===== [{name}] 训练 {model_name} =====")
    try:
        model = YOLO(model_name)
        model.train(
            data=str(data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            seed=args.seed,
            workers=args.workers,
            project=str(project),
            name=name,
            exist_ok=True,
            pretrained=True,
            plots=True,
        )
        trainer = getattr(model, "trainer", None)
        train_dir = Path(trainer.save_dir) if trainer is not None else project / name
        best = train_dir / "weights" / "best.pt"
        if not best.is_file():
            raise FileNotFoundError(f"训练结束但未找到 best.pt: {best}")

        # 在验证集上显式复核，避免只抄训练日志里的最后一个 epoch。
        val_model = YOLO(str(best))
        val_metrics = val_model.val(
            data=str(data),
            split="val",
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=str(project),
            name=f"{name}_val",
            exist_ok=True,
            plots=True,
        )
        top1 = _metric(val_metrics, "top1", "top1_acc", "metrics/accuracy_top1")
        top5 = _metric(val_metrics, "top5", "top5_acc", "metrics/accuracy_top5")
        if top1 is None:
            # Ultralytics 的 top1 是 0~1；若已有人乘了 100 则保持百分数。
            raise RuntimeError("未从 val 结果读取到 top1 指标")
        if top1 <= 1.0:
            top1 *= 100.0
        if top5 is not None and top5 <= 1.0:
            top5 *= 100.0

        bench = benchmark_single(
            best, args.imgsz, args.device, args.bench_runs, args.bench_warmup
        )
        val_dir = project / f"{name}_val"

        record.update(
            {
                "status": "ok",
                "top1_acc": round(top1, 2),
                "top5_acc": round(top5, 2) if top5 is not None else None,
                "params_m": round(_params_m(val_model), 3),
                "latency_ms_mean": bench["latency_ms_mean"],
                "latency_ms_median": bench["latency_ms_median"],
                "latency_ms_p95": bench["latency_ms_p95"],
                "best_weight": str(best),
                "train_dir": str(train_dir),
                "val_dir": str(val_dir),
            }
        )
        print(
            f"[{name}] Top-1={top1:.2f}% | 单图耗时={bench['latency_ms_mean']:.2f} ms"
        )
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
        print(f"[{name}] 失败: {record['error']}")
        print(record["traceback"])
    return record


def choose_record(
    records: Sequence[Dict[str, Any]], selection: str
) -> Tuple[Optional[Dict[str, Any]], str]:
    valid = [r for r in records if r.get("status") == "ok"]
    if not valid:
        return None, "没有可用的成功训练结果"
    if selection in ("n", "s", "M4_n", "M4_s"):
        wanted = "M4_n" if selection == "n" else "M4_s" if selection == "s" else selection
        for record in valid:
            if record["name"] == wanted:
                return record, f"按指定实验组选择 {wanted}"
        raise SystemExit(f"指定的实验组不存在或训练失败: {wanted}")

    eligible = [
        r
        for r in valid
        if r["top1_acc"] is not None
        and r["top1_acc"] >= ACC_TARGET * 100
        and r["latency_ms_mean"] is not None
        and r["latency_ms_mean"] < LATENCY_TARGET_MS
    ]
    pool = eligible or valid
    # 准确率优先，同分选更快。
    chosen = sorted(
        pool,
        key=lambda r: (
            -(r["top1_acc"] if r["top1_acc"] is not None else -1),
            r["latency_ms_mean"] if r["latency_ms_mean"] is not None else 1e9,
        ),
    )[0]
    if eligible:
        reason = (
            f"auto: 满足 Top-1>={ACC_TARGET * 100:.0f}% 且单图<{LATENCY_TARGET_MS:.0f}ms "
            "的候选中准确率最高"
        )
    else:
        reason = "auto: 无候选同时达标，退化选择准确率最高者，请在报告中说明"
    return chosen, reason


def write_tables(
    records: Sequence[Dict[str, Any]],
    out_dirs: Sequence[Path],
) -> None:
    headers = [
        "实验组",
        "分类骨干模型",
        "参数量(M)",
        "Top-1 Acc(%)",
        "单图耗时(ms)",
        "状态",
    ]
    rows = []
    for r in records:
        rows.append(
            [
                r.get("name", ""),
                r.get("model", ""),
                _fmt(r.get("params_m")),
                _fmt(r.get("top1_acc")),
                _fmt(r.get("latency_ms_mean")),
                "ok" if r.get("status") == "ok" else "failed",
            ]
        )
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        md = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        md += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
        (out_dir / "experiment_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        with (out_dir / "experiment_table.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            writer.writerows(rows)


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def copy_report_assets(
    records: Sequence[Dict[str, Any]], report_dir: Path
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    for record in records:
        name = record.get("name", "")
        for key, suffix in (("train_dir", ""), ("val_dir", "_val")):
            source_dir = Path(record.get(key, "") or "")
            if not source_dir.is_dir():
                continue
            for source_name, target_name in (
                ("results.csv", "results.csv"),
                ("results.png", "results.png"),
                ("results.svg", "results.svg"),
                ("confusion_matrix_normalized.png", "confusion_matrix.png"),
                ("confusion_matrix_normalized.svg", "confusion_matrix.svg"),
                ("confusion_matrix.png", "confusion_matrix.png"),
                ("confusion_matrix.svg", "confusion_matrix.svg"),
            ):
                source = source_dir / source_name
                if source.is_file():
                    shutil.copy2(
                        source, report_dir / f"{name}{suffix}_{target_name}"
                    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="训练 M4_n / M4_s 并自动回填对比表与最优权重"
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="0", help="0 或 cpu；多卡可传 0,1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default=str(DEFAULT_PROJECT))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--bench-runs", type=int, default=50)
    parser.add_argument("--bench-warmup", type=int, default=10)
    parser.add_argument(
        "--select",
        choices=["auto", "n", "s", "M4_n", "M4_s"],
        default="auto",
        help="默认 auto；固定部署 n 可传 --select n",
    )
    parser.add_argument(
        "--weights-out", default=str(DEFAULT_WEIGHTS), help="最终权重拷贝路径"
    )
    parser.add_argument(
        "--no-copy", action="store_true", help="只出表，不拷贝最终权重"
    )
    args = parser.parse_args(argv)

    data = Path(args.data).expanduser().resolve()
    if not data.is_dir():
        raise SystemExit(
            f"数据集不存在: {data}\n先运行 python members/m4_verify/crop_roi_init.py"
        )
    for cls_name in ("real_fire", "fake_bg"):
        if not (data / "train" / cls_name).is_dir() or not (data / "val" / cls_name).is_dir():
            raise SystemExit(f"ImageFolder 结构不完整，缺少 {cls_name}: {data}")

    project = Path(args.project).expanduser().resolve()
    report_dir = Path(args.report_dir).expanduser().resolve()
    specs = parse_model_specs(args.models)
    records = [
        train_one(name, model_name, data, args, project) for name, model_name in specs
    ]

    write_tables(records, [project, report_dir])
    copy_report_assets(records, report_dir)

    chosen, reason = choose_record(records, args.select)
    environment = _environment()
    payload = {
        "environment": environment,
        "selection": {
            "rule": reason,
            "chosen": chosen.get("name") if chosen else None,
            "targets": {
                "top1_acc_percent": ACC_TARGET * 100,
                "latency_ms": LATENCY_TARGET_MS,
            },
        },
        "records": records,
    }
    (project / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n===== 对比表 =====")
    print((project / "experiment_table.md").read_text(encoding="utf-8"))

    if chosen is None:
        print("没有成功训练的模型，未复制权重。")
        return 1
    if not args.no_copy:
        source = Path(chosen["best_weight"])
        target = Path(args.weights_out).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        print(f"[权重] {source} -> {target}")
    print(f"[选择] {chosen['name']} | {reason}")
    print(f"[环境] GPU={environment.get('gpu')} | torch={environment.get('torch')}")
    print(f"[报告] {project / 'metrics.json'}")
    print(f"[讲稿/PPT 用表] {report_dir / 'experiment_table.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
