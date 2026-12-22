# bench_flask_api.py — 压测 Flask /api/detect 端到端延迟与吞吐（先启动 server.py）
import sys
import time
import numpy as np
import requests

URL = "http://127.0.0.1:5000/api/detect"
SCENE = sys.argv[1] if len(sys.argv) >= 2 else "elevator"
IMG_PATH = sys.argv[2] if len(sys.argv) >= 3 else "test.jpg"
ITERS = 30

raw = open(IMG_PATH, "rb").read()
# 预热 5 次
for _ in range(5):
    requests.post(URL, data={"scene": SCENE, "conf": "0.35"}, files={"file": ("test.jpg", raw, "image/jpeg")}, timeout=30)

http_ms, infer_ms = [], []
for _ in range(ITERS):
    t0 = time.perf_counter()
    resp = requests.post(URL, data={"scene": SCENE, "conf": "0.35"}, files={"file": ("test.jpg", raw, "image/jpeg")}, timeout=30).json()
    http_ms.append((time.perf_counter() - t0) * 1000.0)
    infer_ms.append(resp.get("inference_ms", 0.0))

print(f"[{SCENE}] HTTP E2E mean={np.mean(http_ms):.1f}ms p95={np.percentile(http_ms, 95):.1f}ms | Model infer mean={np.mean(infer_ms):.1f}ms ({1000/np.mean(infer_ms):.1f} FPS)")
