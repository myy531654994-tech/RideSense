"""导出并测速 ModelScope 预训练模型（成员 5 扩展模型库）。

用法：
  python members/m5_bench/external_bench.py ext:ebike 640 --device 0 --warmup 20 --iters 100 --half
  python members/m5_bench/external_bench.py ext:safety_helmet 640 --device 0
  python members/m5_bench/external_bench.py ext:five_in_one 640 --device 0     # 官方自带 ONNX，直接测 ONNX 前向

结果追加到 results/m5/accel_runs.json（不写入同口径横评主表 benchmark.json）；
导出的 ONNX 归档在 weights/external/exports/<onnx_name>，可直接给整体系统调用。
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from external_models import (  # noqa: E402
    EXPORT_DIR,
    ROOT,
    append_accel_run,
    export_onnx,
    hardware_name,
    load_torch_model,
    make_ort_session,
    measure_onnx,
    measure_torch,
    model_hw,
    now_iso,
    spec_by_id,
)


def rel(p: Path | None) -> str | None:
    if p is None:
        return None
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", help="扩展模型标识，如 ext:ebike / ext:five_in_one / ext:safety_helmet")
    parser.add_argument("imgsz", nargs="?", type=int, default=640)
    parser.add_argument("--device", default="0", help="GPU 编号，或 cpu")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.iters < 1 or args.imgsz < 32:
        parser.error("imgsz must be >= 32, warmup >= 0 and iters >= 1")

    import torch

    spec = spec_by_id(args.target)
    sid = spec["id"]
    label = spec["label"]
    device = args.device
    if device != "cpu" and not torch.cuda.is_available():
        print("[提示] 当前设备没有可用显卡，已自动改用处理器测速（半精度关闭）。", flush=True)
        device = "cpu"
    half = bool(args.half)
    if device == "cpu" and half:
        print("[提示] CPU 不支持 FP16 ONNX 推理，自动降级为 FP32（--no-half）。", flush=True)
        half = False

    hw = hardware_name(torch, device)

    def _provider_zh(name: str) -> str:
        n = str(name or "").lower()
        if "tensorrt" in n:
            return "TensorRT 显卡加速"
        if "cuda" in n:
            return "CUDA 显卡加速"
        return "处理器"
    h, w = model_hw(spec, args.imgsz)
    print(f"\n========== {label} · {w}x{h}px · {hw} ==========", flush=True)
    if spec.get("input_hw"):
        print(f"[info] 该模型固定输入 {w}x{h}（宽×高），与界面里的输入尺寸无关。", flush=True)

    record: dict[str, Any] = {
        "model": spec["model"], "label": label, "tag": spec.get("short", sid),
        "model_key": sid, "external": True, "classes": spec["classes"], "desc": spec.get("desc", ""),
        "source": spec["repo"], "source_url": spec["url"], "source_note": spec.get("source_note", ""),
        "status": "measured", "hardware": hw, "imgsz": args.imgsz,
        "input_hw": [h, w], "warmup": args.warmup, "iters": args.iters,
        "precision": "fp16" if half else "fp32",
        "weight_path": rel(ROOT / spec["weight"]) if spec.get("weight") and (ROOT / spec["weight"]).is_file() else None,
        "tested_at": now_iso(), "run_at": now_iso(),
        "method": "纯前向推理（预热 + 连续测速取平均，不含前后处理）",
    }

    onnx_path = EXPORT_DIR / spec["onnx_name"]
    try:
        if spec["kind"] == "onnx":
            src = ROOT / spec["onnx_source"]
            if not src.is_file():
                raise FileNotFoundError(f"缺少官方 ONNX 文件：{rel(src)}")
            EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, onnx_path)
            record["onnx_size_mb"] = round(onnx_path.stat().st_size / 1024**2, 3)
            record["pt_size_mb"] = round((ROOT / spec["weight"]).stat().st_size / 1024**2, 3) if (ROOT / spec["weight"]).is_file() else None
            print("[info] 该模型官方只提供加速版（YOLOX-s），没有可直接运行的原版；本次直接测加速版的推理速度。", flush=True)
            t0 = time.perf_counter()
            session = make_ort_session(onnx_path, device)
            inp = session.get_inputs()[0]
            shape = tuple(int(d) for d in inp.shape)
            use_fp16 = "float16" in str(inp.type)
            onnx = measure_onnx(session, inp.name, shape, np.float16 if use_fp16 else np.float32, args.warmup, args.iters)
            record.update({
                "onnx_fps": round(onnx["fps"], 4), "onnx_mean_ms": round(onnx["mean_ms"], 4), "onnx_p95_ms": round(onnx["p95_ms"], 4),
                "onnx_provider": session.get_providers()[0], "onnx_path": rel(onnx_path),
                "precision": "fp16" if use_fp16 else "fp32", "onnx_shape": list(shape),
            })
            print(f"[ONNX {'FP16' if use_fp16 else 'FP32'}] {record['onnx_size_mb']:.2f} MB · mean {onnx['mean_ms']:.2f} ms · "
                  f"p95 {onnx['p95_ms']:.2f} ms · {onnx['fps']:.1f} FPS", flush=True)
            print(f"[info] 测速耗时 {time.perf_counter() - t0:.1f} 秒，加速版已生成并归档，可直接使用（{_provider_zh(session.get_providers()[0])}）。", flush=True)
        else:
            t0 = time.perf_counter()
            net = load_torch_model(sid)
            print(f"[info] 模型加载完成（{time.perf_counter() - t0:.1f} 秒），参数量 {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M。", flush=True)
            pt = measure_torch(net, (h, w), device, args.warmup, args.iters, torch)
            weight_file = ROOT / spec["weight"]
            pt_mb = weight_file.stat().st_size / 1024**2
            print(f"[PyTorch]   {pt_mb:.2f} MB · mean {pt['mean_ms']:.2f} ms · p95 {pt['p95_ms']:.2f} ms · {pt['fps']:.1f} FPS", flush=True)
            record.update({
                "pytorch_fps": round(pt["fps"], 4), "pt_mean_ms": round(pt["mean_ms"], 4), "pt_p95_ms": round(pt["p95_ms"], 4),
                "pt_size_mb": round(pt_mb, 3),
            })
            t1 = time.perf_counter()
            onnx_path, used_half = export_onnx(net, (h, w), onnx_path, half, torch)
            onnx_mb = onnx_path.stat().st_size / 1024**2
            print(f"[info] 加速版导出完成（{time.perf_counter() - t1:.1f} 秒），正在测速…", flush=True)
            session = make_ort_session(onnx_path, device)
            inp = session.get_inputs()[0]
            use_fp16 = "float16" in str(inp.type)
            onnx = measure_onnx(session, inp.name, tuple(int(d) for d in inp.shape), np.float16 if use_fp16 else np.float32, args.warmup, args.iters)
            record.update({
                "onnx_fps": round(onnx["fps"], 4), "onnx_mean_ms": round(onnx["mean_ms"], 4), "onnx_p95_ms": round(onnx["p95_ms"], 4),
                "onnx_size_mb": round(onnx_mb, 3), "onnx_provider": session.get_providers()[0],
                "onnx_path": rel(onnx_path), "precision": "fp16" if used_half else "fp32",
                "speedup": round(onnx["fps"] / max(pt["fps"], 1e-9), 4),
                "onnx_shape": [int(d) for d in inp.shape],
            })
            print(f"[ONNX {'FP16' if used_half else 'FP32'}] {onnx_mb:.2f} MB · mean {onnx['mean_ms']:.2f} ms · "
                  f"p95 {onnx['p95_ms']:.2f} ms · {onnx['fps']:.1f} FPS", flush=True)
            size_ratio = onnx_mb / max(pt_mb, 1e-9)
            print(f"[gain]      {onnx['fps'] / max(pt['fps'], 1e-9):.2f}x speed · size {size_ratio:.2f}x "
                  f"({'+' if size_ratio >= 1 else ''}{(size_ratio - 1) * 100:.1f}% vs .pt)", flush=True)
            print(f"[info] 使用{_provider_zh(session.get_providers()[0])}完成测速，加速版已归档保存。", flush=True)
            if half and not used_half:
                print("[提示] 半精度转换未成功，已保留标准精度（FP32）ONNX。", flush=True)
        append_accel_run(record)
        print("[info] 本次成绩已保存，页面会自动刷新。", flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[失败] {label}: {exc}", flush=True)
        record.update({"status": "failed", "error": str(exc)[:500]})
        try:
            append_accel_run(record)
        except Exception:  # noqa: BLE001
            pass
        return 2


if __name__ == "__main__":
    raise SystemExit(main())