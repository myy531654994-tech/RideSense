"""成员 5 环境自检：Python / PyTorch / CUDA / GPU / Ultralytics / ONNX / ONNX Runtime / Flask。

用法:
  python members/m5_bench/environment_check.py

会把结果写入 members/m5_bench/report/environment_check.md，并在终端打印摘要。
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = Path(__file__).resolve().parent / "report"


def _ver(pkg: str) -> str:
    try:
        mod = __import__(pkg)
    except Exception:  # noqa: BLE001
        return "未安装"
    return str(getattr(mod, "__version__", "已安装（无 __version__）"))


def collect() -> dict:
    info: dict = {
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "python_exe": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {
            "torch": _ver("torch"),
            "torchvision": _ver("torchvision"),
            "ultralytics": _ver("ultralytics"),
            "onnx": _ver("onnx"),
            "onnxruntime": _ver("onnxruntime"),
            "numpy": _ver("numpy"),
            "matplotlib": _ver("matplotlib"),
            "flask": _ver("flask"),
            "flask_cors": _ver("flask_cors"),
        },
    }
    try:
        import torch

        info["torch_cuda_build"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device_count"] = int(torch.cuda.device_count()) if info["cuda_available"] else 0
        devices = []
        if info["cuda_available"]:
            for i in range(info["cuda_device_count"]):
                p = torch.cuda.get_device_properties(i)
                devices.append({
                    "index": i,
                    "name": p.name,
                    "total_memory_gb": round(p.total_memory / 1024 ** 3, 2),
                    "compute_capability": f"{p.major}.{p.minor}",
                })
        info["gpu_devices"] = devices
    except Exception as exc:  # noqa: BLE001
        info["torch_error"] = f"{type(exc).__name__}: {exc}"

    try:
        import onnxruntime as ort

        info["ort_providers"] = list(ort.get_available_providers())
        info["ort_cuda_provider"] = "CUDAExecutionProvider" in info["ort_providers"]
    except Exception as exc:  # noqa: BLE001
        info["ort_error"] = f"{type(exc).__name__}: {exc}"
    return info


def render_markdown(info: dict) -> str:
    pkg = info["packages"]
    gpus = info.get("gpu_devices") or []
    lines = [
        "# 成员 5 环境检测报告",
        "",
        f"- 检测时间：{info['checked_at']}",
        f"- 操作系统：{info['platform']}（{info['machine']}）",
        f"- Python：{info['python']}",
        f"- 解释器：`{info['python_exe']}`",
        "",
        "## 关键依赖",
        "",
        "| 组件 | 版本 / 状态 |",
        "| --- | --- |",
        f"| PyTorch | {pkg['torch']}（CUDA 构建 {info.get('torch_cuda_build', '—')}） |",
        f"| torchvision | {pkg['torchvision']} |",
        f"| Ultralytics | {pkg['ultralytics']} |",
        f"| onnx | {pkg['onnx']} |",
        f"| onnxruntime | {pkg['onnxruntime']} |",
        f"| Flask / flask-cors | {pkg['flask']} / {pkg['flask_cors']} |",
        f"| numpy / matplotlib | {pkg['numpy']} / {pkg['matplotlib']} |",
        "",
        "## GPU 与推理后端",
        "",
        f"- CUDA 可用：{'是' if info.get('cuda_available') else '否'}（设备数 {info.get('cuda_device_count', 0)}）",
    ]
    for g in gpus:
        lines.append(
            f"- GPU {g['index']}：{g['name']}，显存 {g['total_memory_gb']} GB，Compute Capability {g['compute_capability']}"
        )
    if not gpus:
        lines.append("- GPU 列表：无可用 CUDA 设备（当前只能跑 CPU 推理）")
    if info.get("ort_providers"):
        lines.append(f"- ONNX Runtime 可用执行后端：{', '.join(info['ort_providers'])}")
        lines.append(
            "- CUDAExecutionProvider："
            + ("可用，GPU 上测 ONNX 会优先走 CUDA" if info.get("ort_cuda_provider") else "不可用，ONNX 测速会退回 CPU（脚本会在结果里标注 CPU）")
        )
    else:
        lines.append(f"- ONNX Runtime：检测失败（{info.get('ort_error', '未安装')}）")
    if info.get("torch_error"):
        lines.append(f"- PyTorch 检测失败：{info['torch_error']}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    info = collect()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md_path = REPORT_DIR / "environment_check.md"
    json_path = REPORT_DIR / "environment_check.json"
    md_path.write_text(render_markdown(info), encoding="utf-8")
    json_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(render_markdown(info))
    print(f"[environment_check] 已写入 {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())