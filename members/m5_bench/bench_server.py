"""成员 5 后端评测服务（Flask）+ 独立前端控制台托管。

启动：
  python members/m5_bench/bench_server.py            # 默认 http://127.0.0.1:5001
  python members/m5_bench/bench_server.py --port 5001 --overall-api http://127.0.0.1:5000

与整体项目（成员 6 的 server.py :5000）的关系：
  - 成员 5 只读写 members/m5_bench/、results/m5/、weights/bench_v26n_fp16.onnx；
  - 通过本服务的 /api/overall/* 代理接口检查并压测整体后端 /api/health 与 /api/detect；
  - 本服务与成员 6 服务端口分开（5001 vs 5000），可独立启动、互不阻塞。
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent
WEB_DIR = MODULE / "web"
REPORT_DIR = MODULE / "report"
RESULT_DIR = ROOT / "results" / "m5"
WEIGHTS_DIR = ROOT / "weights"
DATASET_DIR = ROOT / "datasets" / "bench_data"
BENCH_YAML = MODULE / "bench_data.yaml"

if str(MODULE) not in sys.path:
    sys.path.insert(0, str(MODULE))
from external_models import list_external_models, spec_by_id  # noqa: E402

CORE_MODELS = [
    {"model": "yolov5su", "tag": "V5s", "label": "YOLOv5s", "nms_free": "否", "batch": 32, "generation": "v5"},
    {"model": "yolov10s", "tag": "V10s", "label": "YOLOv10s", "nms_free": "是", "batch": 32, "generation": "v10"},
    {"model": "yolo12s", "tag": "V12s", "label": "YOLO12s", "nms_free": "否", "batch": 16, "generation": "v12"},
    {"model": "yolo26n", "tag": "V26n", "label": "YOLO26n", "nms_free": "可选", "batch": 32, "generation": "v26n"},
    {"model": "yolo26s", "tag": "V26s", "label": "YOLO26s", "nms_free": "可选", "batch": 32, "generation": "v26s"},
]
PROTOCOL = {
    "epochs": 50, "imgsz": 640, "seed": 42, "workers": 4,
    "data": "members/m5_bench/bench_data.yaml", "device": "0",
    "acceptance": {"models_expected": 5, "onnx_min_fps": 30, "warmup": 20, "iters": 100},
}

app = Flask(__name__, static_folder=None)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

TASKS: dict[str, dict[str, Any]] = {}
TASKS_LOCK = threading.Lock()
OVERALL_API = os.environ.get("RIDESENSE_API", "http://127.0.0.1:5000")


# ----------------------------------------------------------------------------
# 通用工具
# ----------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path, default: Any = None) -> Any:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default
    return default


def read_text(path: Path) -> str:
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return ""
    return ""


def as_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        out = float(value)
        if out != out:  # NaN
            return None
        return out
    except (TypeError, ValueError):
        return None


def pkg_version(name: str) -> str | None:
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception:  # noqa: BLE001
        return None


def runtime_info() -> dict[str, Any]:
    torch_ok, cuda_ok, device_name = False, False, None
    try:
        import torch  # type: ignore
        torch_ok = True
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            device_name = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    providers: list[str] = []
    try:
        import onnxruntime as ort  # type: ignore
        providers = list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        pass
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()}",
        "packages": {
            "ultralytics": pkg_version("ultralytics"),
            "torch": pkg_version("torch"),
            "onnx": pkg_version("onnx"),
            "onnxruntime": pkg_version("onnxruntime") or pkg_version("onnxruntime-gpu"),
            "flask": pkg_version("flask"),
            "matplotlib": pkg_version("matplotlib"),
        },
        "torch": {"installed": torch_ok, "cuda_available": cuda_ok, "device": device_name},
        "onnxruntime": {"providers": providers, "cuda": "CUDAExecutionProvider" in providers},
    }


def normalize_record(rec: dict[str, Any]) -> dict[str, Any]:
    out = dict(rec)
    pt_fps = as_float(rec.get("pytorch_fps"))
    onnx_fps = as_float(rec.get("onnx_fps"))
    out["pytorch_fps"] = pt_fps
    out["onnx_fps"] = onnx_fps
    pt_mean = as_float(rec.get("pt_mean_ms"))
    onnx_mean = as_float(rec.get("onnx_mean_ms"))
    out["pt_mean_ms"] = pt_mean if pt_mean is not None else (1000.0 / pt_fps if pt_fps else None)
    out["onnx_mean_ms"] = onnx_mean if onnx_mean is not None else (1000.0 / onnx_fps if onnx_fps else None)
    map50 = as_float(rec.get("map50"))
    map50_95 = as_float(rec.get("map50_95"))
    out["map50_pct"] = round(map50 * 100, 2) if map50 is not None and map50 <= 1.5 else map50
    out["map50_95_pct"] = round(map50_95 * 100, 2) if map50_95 is not None and map50_95 <= 1.5 else map50_95
    params = as_float(rec.get("params_m"))
    gflops = as_float(rec.get("gflops"))
    out["params_m"] = params
    out["gflops"] = gflops
    for key in ("pt_p95_ms", "onnx_p95_ms", "pt_size_mb", "onnx_size_mb", "speedup"):
        out[key] = as_float(rec.get(key))
    out["display_name"] = next((m["label"] for m in CORE_MODELS if m["model"] == rec.get("model")), rec.get("model"))
    return out


def dataset_live_stats() -> dict[str, Any]:
    stats_path = DATASET_DIR / "dataset_stats.json"
    saved = read_json(stats_path)
    if isinstance(saved, dict) and saved.get("splits"):
        return saved
    result: dict[str, Any] = {"splits": {}, "total_images": 0, "generated_at": None, "live": True}
    for split in ("train", "valid", "test"):
        img_dir = DATASET_DIR / split / "images"
        images = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")] if img_dir.is_dir() else []
        result["splits"][split] = {"images": len(images), "exists": img_dir.is_dir()}
        result["total_images"] += len(images)
    return result


def scan_weight_candidates() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if WEIGHTS_DIR.is_dir():
        for p in sorted(WEIGHTS_DIR.glob("*.pt")):
            model = next((m["model"] for m in CORE_MODELS if p.stem.startswith(m["model"])), p.stem)
            items.append({"path": p.relative_to(ROOT).as_posix(), "name": p.name, "model": model,
                          "size_mb": round(p.stat().st_size / 1024**2, 2),
                          "updated_at": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")})
    for core in CORE_MODELS:
        p = RESULT_DIR / core["tag"] / "weights" / "best.pt"
        if p.is_file():
            items.append({"path": p.relative_to(ROOT).as_posix(), "name": f"{core['tag']}/best.pt",
                          "model": core["model"], "tag": core["tag"],
                          "size_mb": round(p.stat().st_size / 1024**2, 2),
                          "updated_at": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")})
    # 去重（保持顺序）
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for it in items:
        if it["path"] not in seen:
            seen.add(it["path"])
            unique.append(it)
    return unique


# ----------------------------------------------------------------------------
# 静态前端
# ----------------------------------------------------------------------------
@app.get("/")
def index():
    if not (WEB_DIR / "index.html").is_file():
        return jsonify({"code": 404, "message": "members/m5_bench/web/index.html 不存在"}), 404
    return send_from_directory(str(WEB_DIR), "index.html")


@app.get("/css/<path:filename>")
def web_css(filename: str):
    return send_from_directory(str(WEB_DIR / "css"), filename)


@app.get("/js/<path:filename>")
def web_js(filename: str):
    return send_from_directory(str(WEB_DIR / "js"), filename)


@app.get("/assets/<path:filename>")
def web_assets(filename: str):
    return send_from_directory(str(WEB_DIR / "assets"), filename)


@app.get("/favicon.ico")
def favicon():
    return ("", 204)


# ----------------------------------------------------------------------------
# 基础状态
# ----------------------------------------------------------------------------
@app.get("/api/health")
def api_health():
    return jsonify({
        "code": 200,
        "status": "ok",
        "service": "members/m5_bench/bench_server.py",
        "version": "1.0.0",
        "time": now_iso(),
        "runtime": runtime_info(),
        "overall_api": OVERALL_API,
        "paths": {
            "root": str(ROOT),
            "module": "members/m5_bench",
            "results": "results/m5",
            "weights": "weights",
        },
    })


@app.get("/api/benchmark")
def api_benchmark():
    records_raw = read_json(RESULT_DIR / "benchmark.json", []) or []
    records = [normalize_record(r) for r in records_raw if isinstance(r, dict)]

    core_by_model = {r.get("model"): r for r in records if r.get("model")}
    core_view: list[dict[str, Any]] = []
    for meta in CORE_MODELS:
        rec = core_by_model.get(meta["model"])
        core_view.append({"meta": meta, "record": rec, "evaluated": bool(rec and rec.get("map50") is not None)})

    evaluated = [r for r in records if r.get("map50_pct") is not None]
    onnx_fps = [r["onnx_fps"] for r in records if r.get("onnx_fps") is not None]
    best_map = max(evaluated, key=lambda r: r["map50_pct"]) if evaluated else None
    best_onnx = max((r for r in records if r.get("onnx_fps") is not None), key=lambda r: r["onnx_fps"]) if onnx_fps else None
    best_balance = None
    if evaluated:
        # 综合指标：精度百分比 * log2(1 + FPS)，用于“精度-速度平衡”推荐
        def score(r: dict[str, Any]) -> float:
            fps = r.get("onnx_fps") or r.get("pytorch_fps") or 1.0
            return float(r["map50_pct"]) * (1.0 + float(np.log2(1.0 + max(fps, 0.0))))
        best_balance = max((r for r in evaluated if (r.get("onnx_fps") or r.get("pytorch_fps"))), key=score, default=None)

    hardware = sorted({str(r.get("hardware")) for r in records if r.get("hardware")})
    modes = sorted({str(r.get("mode")) for r in records if r.get("mode")})
    tested = [str(r.get("tested_at")) for r in records if r.get("tested_at")]
    benchmark_csv_exists = (RESULT_DIR / "benchmark.csv").is_file()
    pareto_exists = (RESULT_DIR / "pareto_yolo.png").is_file()

    return jsonify({
        "code": 200,
        "records": records,
        "core": core_view,
        "summary": {
            "total": len(records),
            "evaluated": len(evaluated),
            "core_expected": len(CORE_MODELS),
            "core_present": sum(1 for c in core_view if c["record"] is not None),
            "best_map_model": best_map.get("model") if best_map else None,
            "best_map_value": best_map.get("map50_pct") if best_map else None,
            "best_onnx_fps_model": best_onnx.get("model") if best_onnx else None,
            "best_onnx_fps": best_onnx.get("onnx_fps") if best_onnx else None,
            "max_onnx_fps": max(onnx_fps) if onnx_fps else None,
            "meets_30fps": bool(onnx_fps and max(onnx_fps) >= 30),
            "best_balance_model": best_balance.get("model") if best_balance else None,
            "hardware": hardware,
            "modes": modes,
            "updated_at": max(tested) if tested else None,
            "dataset": next((r.get("dataset") for r in records if r.get("dataset")), None),
            "imgsz": next((r.get("imgsz") for r in records if r.get("imgsz")), None),
            "epochs": next((r.get("epochs") for r in records if r.get("epochs")), None),
            "benchmark_csv_exists": benchmark_csv_exists,
            "pareto_exists": pareto_exists,
        },
        "generated_at": now_iso(),
    })


@app.get("/api/config")
def api_config():
    yaml_text = read_text(BENCH_YAML)
    parsed: dict[str, Any] = {}
    try:
        import yaml  # type: ignore
        parsed = yaml.safe_load(yaml_text) or {}
    except Exception:  # noqa: BLE001
        parsed = {"raw": yaml_text}
    return jsonify({
        "code": 200,
        "protocol": PROTOCOL,
        "models": CORE_MODELS,
        "bench_data_yaml": yaml_text,
        "bench_data": parsed,
        "dataset_stats": dataset_live_stats(),
        "commands": {
            "prepare_coco2017": "python members/m5_bench/prepare_dataset.py --source coco2017 --class-id 2",
            "prepare_roboflow": "python members/m5_bench/prepare_dataset.py --source roboflow --roboflow-workspace <ws> --roboflow-project <proj> --roboflow-version 1",
            "train": "python members/m5_bench/run_benchmark.py --epochs 50 --imgsz 640 --device 0 --seed 42",
            "train_v12_fallback": "python members/m5_bench/train_v12.py",
            "export_single": "python members/m5_bench/export_and_bench.py results/m5/V26n/weights/best.pt 640 --deliver-v26n",
            "export_group": "python members/m5_bench/export_and_bench.py weights/ 640",
            "pareto": "python members/m5_bench/plot_pareto.py",
            "bench_flask": "python members/m5_bench/bench_flask_api.py --scene elevator --iters 30",
            "launch_server": "python members/m5_bench/bench_server.py --port 5001",
            "launch_overall": "python members/m6_deploy/server.py",
        },
    })


@app.get("/api/weights")
def api_weights():
    try:
        external = list_external_models()
    except Exception:  # noqa: BLE001
        external = []
    return jsonify({"code": 200, "items": scan_weight_candidates(), "external": external, "generated_at": now_iso()})


@app.get("/api/tasks")
def api_tasks_list():
    with TASKS_LOCK:
        items = [{k: v for k, v in t.items() if k != "logs"} | {"log_count": len(t.get("logs", []))}
                 for t in TASKS.values()]
    items.sort(key=lambda x: x["created_at"], reverse=True)
    return jsonify({"code": 200, "items": items})


@app.get("/api/tasks/<task_id>")
def api_task_detail(task_id: str):
    with TASKS_LOCK:
        task = TASKS.get(task_id)
        if not task:
            return jsonify({"code": 404, "message": f"任务不存在: {task_id}"}), 404
        return jsonify({"code": 200, "task": task})


@app.post("/api/tasks/export-bench")
def api_task_export_bench():
    """异步运行 export_and_bench.py（核心 5 模型）或 external_bench.py（扩展模型库，target 形如 ext:ebike）。"""
    payload = request.get_json(silent=True) or {}
    target_raw = str(payload.get("target", "")).strip()
    if not target_raw:
        return jsonify({"code": 400, "message": "缺少 target（权重 .pt 或目录，如 weights/ 或 results/m5）"}), 400
    try:
        imgsz = int(payload.get("imgsz", 640))
        warmup = int(payload.get("warmup", 20))
        iters = int(payload.get("iters", 100))
    except (TypeError, ValueError):
        return jsonify({"code": 400, "message": "imgsz / warmup / iters 必须是整数"}), 400
    if not (32 <= imgsz <= 1280):
        return jsonify({"code": 400, "message": "imgsz 需在 32~1280 之间"}), 400
    if not (0 <= warmup <= 100):
        return jsonify({"code": 400, "message": "warmup 需在 0~100 之间"}), 400
    if not (1 <= iters <= 500):
        return jsonify({"code": 400, "message": "iters 需在 1~500 之间"}), 400

    device = str(payload.get("device", "0")).strip() or "0"
    if not re.fullmatch(r"(cpu|\d(,\d)*)", device):
        return jsonify({"code": 400, "message": "device 只能是 cpu 或 GPU 编号（如 0）"}), 400
    half = bool(payload.get("half", True)) and device != "cpu"
    deliver_v26n = bool(payload.get("deliver_v26n", False))

    external_spec: dict[str, Any] | None = None
    if target_raw.startswith("ext:"):
        try:
            external_spec = spec_by_id(target_raw)
        except KeyError as exc:
            return jsonify({"code": 400, "message": f"未知的扩展模型：{target_raw}（可选 ext:ebike / ext:five_in_one / ext:safety_helmet）"}), 400
        ready = next((it for it in list_external_models() if it["id"] == external_spec["id"]), None)
        if not ready or not ready.get("available"):
            return jsonify({"code": 400, "message": f"扩展模型「{external_spec['label']}」的权重文件尚未下载到本机，无法测速"}), 400

    if external_spec is not None:
        rel_target = f"ext:{external_spec['id']}"
        script_name = "external_bench.py"
        kind = "external-bench"
        task_label = external_spec["label"]
        cmd = [
            sys.executable, str(MODULE / script_name), rel_target, str(imgsz),
            "--device", device, "--warmup", str(warmup), "--iters", str(iters),
            "--half" if half else "--no-half",
        ]
    else:
        candidate = Path(target_raw)
        target_abs = candidate.resolve() if candidate.is_absolute() else (ROOT / candidate).resolve()
        try:
            target_abs.relative_to(ROOT.resolve())
        except ValueError:
            return jsonify({"code": 400, "message": "target 必须位于仓库根目录内"}), 400
        if not target_abs.exists():
            return jsonify({"code": 400, "message": f"target 不存在: {target_raw}"}), 400
        if target_abs.is_file() and target_abs.suffix.lower() != ".pt":
            return jsonify({"code": 400, "message": "target 文件必须是 .pt 权重（.onnx 是导出产物，不能再反向导出）"}), 400
        rel_target_preview = target_abs.relative_to(ROOT.resolve()).as_posix()
        if target_abs.is_dir():
            pts_found = [p for p in target_abs.rglob("*.pt")
                         if not any(tag in p.name.lower() for tag in ("cls", "pose", "obb"))]
            if not pts_found:
                avail = [it["path"] for it in scan_weight_candidates()[:5]]
                if avail:
                    tail = f"当前仓库可用的 .pt：{'、'.join(avail)}，或改用这些路径。"
                else:
                    tail = "当前仓库里还没有任何 .pt 权重（只有 .onnx 预览权重，.onnx 不能反向导出）。请把各模型的 best.pt 放进该目录，或先在 GPU 环境运行 python members/m5_bench/run_benchmark.py 生成。"
                return jsonify({
                    "code": 400,
                    "message": f"目录 {rel_target_preview} 下没有可导出的 .pt 权重。{tail}",
                }), 400
        rel_target = target_abs.relative_to(ROOT.resolve()).as_posix()
        script_name = "export_and_bench.py"
        kind = "export-bench"
        task_label = rel_target
        cmd = [
            sys.executable, str(MODULE / script_name), rel_target, str(imgsz),
            "--device", device, "--warmup", str(warmup), "--iters", str(iters),
            "--half" if half else "--no-half",
        ]
        if deliver_v26n:
            cmd.append("--deliver-v26n")

    task_id = uuid.uuid4().hex[:10]
    task: dict[str, Any] = {
        "id": task_id, "kind": kind, "status": "running",
        "command": cmd, "target": rel_target, "label": task_label, "imgsz": imgsz, "device": device,
        "half": half, "warmup": warmup, "iters": iters,
        "created_at": now_iso(), "started_at": now_iso(), "finished_at": None,
        "returncode": None, "logs": [], "error": None,
    }
    with TASKS_LOCK:
        TASKS[task_id] = task

    def runner() -> None:
        logs = task["logs"]
        try:
            proc = subprocess.Popen(
                cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, encoding="utf-8", errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                logs.append(line.rstrip("\n"))
                if len(logs) > 4000:
                    del logs[:1000]
            code = proc.wait()
            task["returncode"] = code
            task["status"] = "succeeded" if code == 0 else "failed"
            if code != 0:
                task["error"] = f"{script_name} 退出码 {code}"
        except Exception as exc:  # noqa: BLE001
            task["status"] = "failed"
            task["error"] = str(exc)
            logs.append(f"[server] 任务执行异常: {exc}")
        finally:
            task["finished_at"] = now_iso()
            with TASKS_LOCK:
                TASKS[task_id] = task

    thread = threading.Thread(target=runner, name=f"m5-task-{task_id}", daemon=True)
    thread.start()
    return jsonify({"code": 200, "task": {k: v for k, v in task.items() if k != "logs"}})


@app.get("/api/accel")
def api_accel_runs():
    """加速测速记录（独立于同条件横评主表，供「加速测速」页展示最新一次实测成绩）。"""
    runs = read_json(RESULT_DIR / "accel_runs.json", []) or []
    if not isinstance(runs, list):
        runs = []
    ok_runs = [r for r in runs if isinstance(r, dict) and r.get("status") != "failed" and r.get("onnx_fps") is not None]
    delivered = read_json(RESULT_DIR / "deliver_info.json", None)
    if not delivered:
        delivered = next((r for r in reversed(ok_runs) if r.get("delivered")), None)
    return jsonify({
        "code": 200,
        "latest": ok_runs[-1] if ok_runs else None,
        "runs": list(reversed(ok_runs[-10:])),
        "delivered": delivered,
        "generated_at": now_iso(),
    })


@app.get("/api/pareto.png")
def api_pareto_png():
    path = RESULT_DIR / "pareto_yolo.png"
    if not path.is_file():
        return jsonify({"code": 404, "message": "尚无帕累托图，请先运行 plot_pareto.py 或调用 /api/pareto/refresh"}), 404
    resp = send_from_directory(str(RESULT_DIR), "pareto_yolo.png", mimetype="image/png", max_age=0)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.post("/api/pareto/refresh")
def api_pareto_refresh():
    cmd = [sys.executable, str(MODULE / "plot_pareto.py")]
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001
        return jsonify({"code": 500, "ok": False, "message": f"重绘失败: {exc}"}), 500
    return jsonify({
        "code": 200 if proc.returncode == 0 else 500,
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-4000:],
        "exists": (RESULT_DIR / "pareto_yolo.png").is_file(),
        "timestamp": now_iso(),
    })


# ----------------------------------------------------------------------------
# 交付物 & 报告
# ----------------------------------------------------------------------------
@app.get("/api/deliverables")
def api_deliverables():
    checks: list[dict[str, Any]] = []

    def add(key: str, label: str, rel: str, required: bool, category: str) -> None:
        p = ROOT / rel
        exists = p.is_file()
        checks.append({
            "key": key, "label": label, "path": rel, "required": required, "category": category,
            "exists": exists,
            "size_kb": round(p.stat().st_size / 1024, 2) if exists else None,
            "updated_at": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds") if exists else None,
        })

    # 成员 5 手册明确的最终交付物
    add("weight_v26n_onnx", "YOLO26n FP16 ONNX 交付权重", "weights/bench_v26n_fp16.onnx", True, "交付物")
    add("weight_v26n_onnx_fp32", "YOLO26n CPU 预览版 FP32 ONNX（可选）", "weights/bench_v26n_fp32.onnx", False, "交付物")
    add("export_tool", "通用导出与测速工具 export_and_bench.py", "members/m5_bench/export_and_bench.py", True, "脚本")
    add("pareto_png", "五代 YOLO 帕累托对比图", "results/m5/pareto_yolo.png", True, "图表")
    add("benchmark_json", "横评汇总数据 benchmark.json", "results/m5/benchmark.json", True, "数据")
    add("benchmark_csv", "横评汇总表 benchmark.csv", "results/m5/benchmark.csv", True, "数据")
    # 辅助脚本与页面
    add("run_benchmark", "5 模型横评训练/评测脚本", "members/m5_bench/run_benchmark.py", True, "脚本")
    add("prepare_dataset", "基准数据集准备脚本", "members/m5_bench/prepare_dataset.py", True, "脚本")
    add("plot_pareto_py", "帕累托绘图脚本", "members/m5_bench/plot_pareto.py", True, "脚本")
    add("bench_flask_api", "Flask /api/detect 端到端压测脚本", "members/m5_bench/bench_flask_api.py", True, "脚本")
    add("bench_server", "成员5 后端评测服务", "members/m5_bench/bench_server.py", True, "前后端")
    add("web_index", "成员5 前端评测控制台", "members/m5_bench/web/index.html", True, "前后端")
    add("bench_yaml", "基准数据集配置文件", "members/m5_bench/bench_data.yaml", True, "数据")
    # 报告
    add("report_md", "成员5 实验与整合报告", "members/m5_bench/report/report.md", True, "报告")
    add("report_table", "五代 YOLO 横评汇总表（Markdown）", "members/m5_bench/report/benchmark_table.md", True, "报告")
    add("report_defense", "2 分钟答辩讲稿", "members/m5_bench/report/defense_script.md", True, "报告")
    add("report_integration", "与整体项目结合说明", "members/m5_bench/report/integration.md", True, "报告")
    # 全组批量 ONNX（Day 4 产物，存在则显示）
    for key, label, path in [
        ("group_a_onnx", "成员1 场景 A ONNX（可选）", "weights/scene_a_best.onnx"),
        ("group_night_onnx", "成员6 夜间场景 ONNX（可选）", "weights/scene_night_best.onnx"),
        ("group_b_onnx", "成员3 场景 B ONNX（可选）", "weights/scene_b_best.onnx"),
        ("group_c_onnx", "成员2 场景 C ONNX（可选）", "weights/scene_c_best.onnx"),
    ]:
        add(key, label, path, False, "全组权重")

    required = [c for c in checks if c["required"]]
    return jsonify({
        "code": 200,
        "items": checks,
        "summary": {
            "total": len(checks),
            "present": sum(1 for c in checks if c["exists"]),
            "required_total": len(required),
            "required_present": sum(1 for c in required if c["exists"]),
        },
        "generated_at": now_iso(),
    })


@app.get("/api/report")
def api_report():
    return jsonify({
        "code": 200,
        "report": read_text(REPORT_DIR / "report.md"),
        "table": read_text(REPORT_DIR / "benchmark_table.md"),
        "defense_script": read_text(REPORT_DIR / "defense_script.md"),
        "integration": read_text(REPORT_DIR / "integration.md"),
        "generated_at": now_iso(),
    })


# ----------------------------------------------------------------------------
# 与整体项目（成员 6 Flask :5000）联调：/api/health + /api/detect 端到端压测
# ----------------------------------------------------------------------------
def _overall_health(url: str) -> dict[str, Any]:
    base = url.rstrip("/")
    t0 = time.perf_counter()
    try:
        resp = requests.get(f"{base}/api/health", timeout=4)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code != 200:
            return {"online": False, "url": base, "latency_ms": latency,
                    "error": f"主系统当前返回异常（状态码 {resp.status_code}）",
                    "hint": "这是可选的联动检查：不影响横评对比、帕累托前沿、ONNX 加速测速与交付验收。", "health": None}
        return {"online": True, "url": base, "latency_ms": latency, "error": None, "hint": None, "health": resp.json()}
    except requests.exceptions.Timeout:
        return {"online": False, "url": base, "latency_ms": None,
                "error": "主系统 4 秒内没有响应",
                "hint": "这是可选的联动检查：不影响横评对比、帕累托前沿、ONNX 加速测速与交付验收。需要联动时请确认主系统已开启。",
                "health": None}
    except requests.exceptions.ConnectionError:
        return {"online": False, "url": base, "latency_ms": None,
                "error": "主系统当前未开启",
                "hint": "这是可选的联动检查：不影响横评对比、帕累托前沿、ONNX 加速测速与交付验收。需要联动时请先开启主系统。",
                "health": None}
    except Exception as exc:  # noqa: BLE001
        return {"online": False, "url": base, "latency_ms": None,
                "error": f"暂时无法连接主系统（{type(exc).__name__}）",
                "hint": "这是可选的联动检查：不影响横评对比、帕累托前沿、ONNX 加速测速与交付验收。", "health": None}


@app.get("/api/overall/health")
def api_overall_health():
    target = request.args.get("url") or OVERALL_API
    return jsonify({"code": 200, **overall_safe(target)})


def overall_safe(url: str) -> dict[str, Any]:
    res = _overall_health(url)
    return {"timestamp": now_iso(), **res}


def _test_image_bytes() -> tuple[bytes, str]:
    test_dir = DATASET_DIR / "test" / "images"
    if test_dir.is_dir():
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            hits = sorted(test_dir.glob(ext))
            if hits:
                return hits[0].read_bytes(), hits[0].name
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (640, 640), (232, 230, 224))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 600, 600], outline=(47, 125, 109), width=4)
    draw.ellipse([200, 200, 440, 440], fill=(201, 106, 63))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue(), "m5_synthetic_bench.jpg"


@app.post("/api/overall/bench")
def api_overall_bench():
    payload = request.get_json(silent=True) or {}
    scene = str(payload.get("scene", "elevator"))
    if scene not in ("elevator", "night", "fire", "riding"):
        return jsonify({"code": 400, "message": "scene 只能是 elevator/night/fire/riding"}), 400
    try:
        iters = int(payload.get("iters", 30))
        warmup = int(payload.get("warmup", 5))
        conf = float(payload.get("conf", 0.35))
    except (TypeError, ValueError):
        return jsonify({"code": 400, "message": "iters / warmup / conf 参数类型错误"}), 400
    if not (1 <= iters <= 200) or not (0 <= warmup <= 50):
        return jsonify({"code": 400, "message": "iters 需 1~200，warmup 需 0~50"}), 400
    if not (0.10 <= conf <= 0.90):
        return jsonify({"code": 400, "message": "conf 需在 0.10~0.90 之间"}), 400
    verify = bool(payload.get("verify", False))
    url = str(payload.get("url") or OVERALL_API).rstrip("/")

    health = _overall_health(url)
    if not health["online"]:
        msg = health["error"] + "。这项是可选联动测试，不影响横评对比、帕累托前沿、ONNX 加速测速与交付验收；想实测响应速度，请先开启主系统。"
        return jsonify({"code": 503, "message": msg, "health": health}), 503

    # 测试图片：优先接收前端上传的 base64，否则使用基准集样例 / 合成图
    raw_b64 = payload.get("image_base64")
    if isinstance(raw_b64, str) and raw_b64.strip():
        try:
            if "," in raw_b64:
                raw_b64 = raw_b64.split(",", 1)[1]
            raw = base64.b64decode(raw_b64)
            filename = "uploaded_bench.jpg"
        except Exception:  # noqa: BLE001
            return jsonify({"code": 400, "message": "image_base64 解码失败"}), 400
    else:
        raw, filename = _test_image_bytes()

    def post_once() -> tuple[float, dict[str, Any]]:
        t0 = time.perf_counter()
        resp = requests.post(
            f"{url}/api/detect",
            data={"scene": scene, "conf": str(conf), "verify": "true" if verify else "false"},
            files={"file": (filename, raw, "image/jpeg")},
            timeout=60,
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        return elapsed, resp.json()

    try:
        for _ in range(warmup):
            post_once()
        http_ms: list[float] = []
        infer_ms: list[float] = []
        sample: dict[str, Any] = {}
        for _ in range(iters):
            elapsed, data = post_once()
            http_ms.append(elapsed)
            infer_ms.append(float(data.get("inference_ms") or 0.0))
            sample = data
    except Exception as exc:  # noqa: BLE001
        return jsonify({"code": 502, "message": f"/api/detect 压测失败: {exc}"}), 502

    http_arr = np.asarray(http_ms, dtype=np.float64)
    infer_arr = np.asarray(infer_ms, dtype=np.float64)
    infer_mean = float(infer_arr.mean())
    scene_meta = (health.get("health") or {}).get("scenes", {}).get(scene, {})
    result = {
        "scene": scene, "url": f"{url}/api/detect", "image": filename,
        "iters": iters, "warmup": warmup, "conf": conf, "verify": verify,
        "health": health.get("health"), "scene_meta": scene_meta,
        "http_e2e_mean_ms": round(float(http_arr.mean()), 3),
        "http_e2e_p95_ms": round(float(np.percentile(http_arr, 95)), 3),
        "model_infer_mean_ms": round(infer_mean, 3) if infer_mean > 0 else 0.0,
        "model_infer_p95_ms": round(float(np.percentile(infer_arr, 95)), 3) if infer_mean > 0 else 0.0,
        "model_fps": round(1000.0 / infer_mean, 2) if infer_mean > 0 else 0.0,
        "http_fps": round(1000.0 / max(float(http_arr.mean()), 1e-9), 2),
        "first_response": {
            "code": sample.get("code"),
            "scene": sample.get("scene"),
            "model_file": sample.get("model_file"),
            "imgsz": sample.get("imgsz"),
            "inference_ms": sample.get("inference_ms"),
            "fps_estimate": sample.get("fps_estimate"),
            "detections_count": len(sample.get("detections") or []),
            "alerts_count": len(sample.get("alerts") or []),
            "mock_mode": sample.get("mock_mode"),
        },
        "tested_at": now_iso(),
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "flask_api_bench.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return jsonify({"code": 200, "result": result})


@app.get("/api/overall/bench")
def api_overall_bench_last():
    last = read_json(RESULT_DIR / "flask_api_bench.json")
    return jsonify({"code": 200, "result": last})


# ----------------------------------------------------------------------------
# 错误处理
# ----------------------------------------------------------------------------
@app.errorhandler(404)
def handle_404(err):  # noqa: ANN001
    if request.path.startswith("/api/"):
        return jsonify({"code": 404, "message": f"接口不存在: {request.path}"}), 404
    return jsonify({"code": 404, "message": "Not Found"}), 404


@app.errorhandler(500)
def handle_500(err):  # noqa: ANN001
    import traceback
    original = getattr(err, "original_exception", None) or err
    text = "".join(traceback.format_exception(type(original), original, original.__traceback__))
    try:
        sys.stderr.write(text + "\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass
    try:
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        with (RESULT_DIR / "server_errors.log").open("a", encoding="utf-8") as fh:
            fh.write(f"[{now_iso()}] {request.method} {request.path}\n{text}\n")
    except Exception:  # noqa: BLE001
        pass
    return jsonify({"code": 500, "message": "服务暂时不可用，请稍后重试"}), 500


def main() -> int:
    global OVERALL_API
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("M5_PORT", "5001")))
    parser.add_argument("--overall-api", default=OVERALL_API, help="整体成员6 Flask 服务地址，默认 http://127.0.0.1:5000")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    OVERALL_API = args.overall_api.rstrip("/")
    print(f"RideSense · 成员5 五代 YOLO 横评控制台: http://{args.host}:{args.port}", flush=True)
    print(f"整体项目后端（成员6）: {OVERALL_API}", flush=True)
    # 启动后在后台预热设备信息（首次导入 torch / onnxruntime 较慢，避免页面第一次打开时等待）
    threading.Thread(target=runtime_info, name="m5-warmup", daemon=True).start()
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())