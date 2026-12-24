"""压测整体项目成员 6 的 Flask /api/detect 端到端延迟与吞吐。

使用前先启动整体后端：
  python members/m6_deploy/server.py
然后运行：
  python members/m5_bench/bench_flask_api.py --scene elevator --iters 30
  python members/m5_bench/bench_flask_api.py --url http://127.0.0.1:5000 --scene night --image test.jpg
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URL = "http://127.0.0.1:5000"
OUTPUT_PATH = ROOT / "results" / "m5" / "flask_api_bench.json"


def make_test_image(imgsz: int = 640) -> bytes:
    """无本地图片时，用 PIL 合成一张真实 JPEG 用于 HTTP 压测。"""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (imgsz, imgsz), (232, 230, 224))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, imgsz - 40, imgsz - 40], outline=(47, 125, 109), width=4)
    draw.ellipse([imgsz // 3, imgsz // 3, imgsz * 2 // 3, imgsz * 2 // 3], fill=(201, 106, 63))
    draw.text((50, 50), "RideSense M5 API bench", fill=(34, 34, 34))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def load_image_bytes(path: str | None) -> tuple[bytes, str]:
    if path:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"测试图片不存在: {p}")
        return p.read_bytes(), p.name
    # 若没有指定图片，优先使用基准数据集 test 集里的第一张图片
    test_dir = ROOT / "datasets" / "bench_data" / "test" / "images"
    if test_dir.is_dir():
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            hits = sorted(test_dir.glob(ext))
            if hits:
                return hits[0].read_bytes(), hits[0].name
    return make_test_image(), "synthetic_bench.jpg"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=DEFAULT_URL, help="整体 Flask 服务地址，默认 http://127.0.0.1:5000")
    parser.add_argument("--scene", default="elevator", choices=["elevator", "night", "fire", "riding"])
    parser.add_argument("--image", default=None, help="测试图片路径；缺省时使用基准集样例或合成图")
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--verify", default="false", choices=["true", "false"])
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    base = args.url.rstrip("/")
    health_url = f"{base}/api/health"
    detect_url = f"{base}/api/detect"

    # 1) 健康检查：核验整体后端在线与场景 backend（期望 .onnx 时 == onnx）
    try:
        hres = requests.get(health_url, timeout=10)
        hres.raise_for_status()
        health = hres.json()
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 无法访问整体后端 {health_url}: {exc}", file=sys.stderr)
        print("请先启动 python members/m6_deploy/server.py 再运行本脚本。", file=sys.stderr)
        return 2
    scene_meta = (health.get("scenes") or {}).get(args.scene, {})
    print(f"[health] status={health.get('status')} mock_mode={health.get('mock_mode')} "
          f"scene={args.scene} backend={scene_meta.get('backend')} model={scene_meta.get('model_file')}", flush=True)

    raw, filename = load_image_bytes(args.image)
    print(f"[bench] {detect_url} scene={args.scene} image={filename} ({len(raw) / 1024:.1f} KB) "
          f"warmup={args.warmup} iters={args.iters}", flush=True)

    def post_once() -> tuple[float, dict]:
        t0 = time.perf_counter()
        resp = requests.post(
            detect_url,
            data={"scene": args.scene, "conf": str(args.conf), "verify": args.verify},
            files={"file": (filename, raw, "image/jpeg")},
            timeout=args.timeout,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        return elapsed_ms, resp.json()

    try:
        for _ in range(args.warmup):
            post_once()
        http_ms: list[float] = []
        infer_ms: list[float] = []
        sample: dict = {}
        for _ in range(args.iters):
            elapsed, data = post_once()
            http_ms.append(elapsed)
            infer_ms.append(float(data.get("inference_ms", 0.0)))
            sample = data
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] /api/detect 压测失败: {exc}", file=sys.stderr)
        return 2

    http_arr = np.asarray(http_ms, dtype=np.float64)
    infer_arr = np.asarray(infer_ms, dtype=np.float64)
    infer_mean = float(infer_arr.mean())
    result = {
        "scene": args.scene,
        "url": detect_url,
        "image": filename,
        "iters": args.iters,
        "warmup": args.warmup,
        "conf": args.conf,
        "verify": args.verify,
        "health": health,
        "scene_meta": scene_meta,
        "http_e2e_mean_ms": round(float(http_arr.mean()), 3),
        "http_e2e_p95_ms": round(float(np.percentile(http_arr, 95)), 3),
        "model_infer_mean_ms": round(infer_mean, 3) if infer_mean > 0 else 0.0,
        "model_infer_p95_ms": round(float(np.percentile(infer_arr, 95)), 3) if infer_mean > 0 else 0.0,
        "model_fps": round(1000.0 / infer_mean, 2) if infer_mean > 0 else 0.0,
        "http_fps": round(1000.0 / max(float(http_arr.mean()), 1e-9), 2),
        "first_response": sample,
        "tested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[{args.scene}] HTTP E2E mean={result['http_e2e_mean_ms']:.1f}ms p95={result['http_e2e_p95_ms']:.1f}ms "
        f"| Model infer mean={result['model_infer_mean_ms']:.1f}ms ({result['model_fps']:.1f} FPS) "
        f"| 结果已保存 -> {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())