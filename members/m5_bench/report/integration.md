# 成员 5 × 整体项目结合说明（ONNX 接管、联调与压测）

> 本文说明成员 5（`members/m5_bench/`）如何与整体项目（成员 6 的 `members/m6_deploy/server.py` Flask 后端 + 前端大屏）结合。
> 原则：**只改 `members/m5_bench/` 与 `weights/bench_v26n_*.onnx`，不改任何其他成员的源码、前端与配置模板**。

## 1. 结合点总览

```
                   ┌────────────────────────── 成员 5（本模块） ──────────────────────────┐
 基准集 bench_data ─┤ run_benchmark.py ──► results/m5/benchmark.{json,csv} ◄── export_and_bench.py
                   │                                             │                   │
                   │                       plot_pareto.py ◄─────┤                   ├─► weights/bench_v26n_fp16.onnx（GPU）
                   │                                             ▼                   │   weights/bench_v26n_fp32.onnx（CPU 预览）
                   │             bench_server.py (:5001) + web/ 六工作区控制台          │
                   └───────────────────────┬─────────────────────────────────────────┘
                                           │ GET /api/overall/health · POST /api/overall/bench（代理压测）
                                           ▼
                   ┌──────────────────── 成员 6（不改源码） ────────────────────┐
                   │ members/m6_deploy/server.py (:5000)                       │
                   │  GET  /api/health   → scenes.<s>.backend = pytorch / onnx  │
                   │  POST /api/detect   → 响应 JSON 结构不随 .pt/.onnx 改变     │
                   │  YOLO(wpath, task="detect") 自动识别 .pt 与 .onnx 后缀     │
                   └───────────────────────────────────────────────────────────┘
```

- **接口契约（成员 6 已内置，不需要我们改）**：`WEIGHT_PATHS` 中的路径改成 `.onnx` 后，服务用 `YOLO(str(abs_path), task="detect")` 加载，`/api/health` 的 `scenes.<scene>.backend` 返回 `"onnx"`；`/api/detect` 的请求参数与响应 JSON 字段完全不变。
- **成员 5 的产出**：规范命名的 ONNX 权重（交付权重 `weights/bench_v26n_fp16.onnx`；Day 4 全组权重批量导出 `weights/scene_a_best.onnx`、`weights/scene_night_best.onnx`、`weights/scene_b_best.onnx`、`weights/scene_c_best.onnx`）+ 压测工具 `bench_flask_api.py` + 独立控制台 `bench_server.py`（:5001）。
- **两个服务互不干扰**：成员 6 继续占用 `:5000`；成员 5 控制台占用 `:5001`，只通过 HTTP 访问 `:5000`，不 import 成员 6 的代码，也不写它的文件。

## 2. 当前联调状态（本机实测，如实记录）

### 2.1 `GET /api/health`（成员 6，:5000）

```bash
curl -s http://127.0.0.1:5000/api/health
```

实测返回（关键字段）：

```json
{
  "code": 200,
  "mock_mode": true,
  "status": "ok",
  "verify_enabled": true,
  "scenes": {
    "elevator": {"backend": "pytorch_mock", "imgsz": 640, "model_file": "yolo26n.pt"},
    "fire":     {"backend": "pytorch_mock", "imgsz": 640, "model_file": "yolo26n.pt"},
    "night":    {"backend": "pytorch_mock", "imgsz": 640, "model_file": "yolo26n.pt"},
    "riding":   {"backend": "pytorch_mock", "imgsz": 640, "model_file": "yolo26n.pt"}
  }
}
```

> 说明：成员 6 当前以 `USE_MOCK_WEIGHTS = True` 运行，4 个场景均为 `pytorch_mock`，加载的是仓库根目录的 `yolo26n.pt`。成员 5 前端「整体联调」工作区据此显示「非 ONNX 后端（mock/.pt）」，不冒充已加速。

### 2.2 `POST /api/detect` 端到端压测（成员 5 代理 / CLI 均可）

| 项目 | 实测值（`results/m5/flask_api_bench.json`） |
| :--- | :--- |
| 目标 | `http://127.0.0.1:5000/api/detect`，`scene=elevator`，`conf=0.35`，`verify=false` |
| 图片 | `synthetic_bench.jpg`（本机无样例图时脚本自动生成的 640 测试图，19.7 KB） |
| 方式 | warmup 5 帧 + 正式 30 次请求 |
| HTTP 端到端均值 / p95 | **469.09 ms / 567.39 ms** |
| 模型推理均值 / p95 | 438.58 ms / 531.03 ms（响应内 `inference_ms`） |
| 模型 FPS / HTTP 吞吐 | 2.28 FPS / 2.13 req/s |
| 后端 | `pytorch_mock`，`model=yolo26n.pt`，`imgsz=640`（**非 ONNX**） |
| 首次响应摘要 | `code=200`，检测框 2 个，告警 0 条，`mock_mode=true` |

> 说明：云主机此前 8 次快速验证为 HTTP 均值 89.15 ms；本机 2026-12-24 按任务书口径（预热 5 + 30 次）复测为 469.09 ms，原因是本机 mock 模式加载了官方 `yolo26n.pt` 做真实 PyTorch 推理，而云主机那次是纯占位快速响应。换成成员 5 的 ONNX 加速交付模型后，RTX 3060 真机实测 25.44 ms / 39.3 FPS。

两种触发方式（结果都会归档到 `results/m5/flask_api_bench.json`）：

```bash
# 方式 A：独立 CLI（成员 5 提供）
python members/m5_bench/bench_flask_api.py --url http://127.0.0.1:5000 --scene elevator \
  --iters 30 --warmup 5 --conf 0.35

# 方式 B：成员 5 控制台 → 「整体联调」→ 选择 scene/iters/warmup/conf → 开始端到端压测
#（本质是 POST http://127.0.0.1:5001/api/overall/bench，由 bench_server.py 代理转发并归档）
```

## 3. 零改代码切换到 ONNX 后端的验证步骤（待权重就绪）

前提：`USE_MOCK_WEIGHTS` 设为 `False`，且 `WEIGHT_PATHS` 指向的 `.onnx` 文件存在（成员 6 侧修改；或按下面第 3 步使用 `/tmp` 临时副本验证，不改其源码）。

1. **GPU 环境批量导出 ONNX**（V100/RTX 3060 上为 FP16；CPU 上自动降级 FP32）：

```bash
# 全组生产权重（成员 6 把 scene_*_best.pt 放到 weights/ 后执行）
python members/m5_bench/export_and_bench.py weights/ 640 --device 0 --warmup 20 --iters 100

# 若只想先验证成员 6 的接管链路，用单模型（本机 CPU 已生成 weights/bench_v26n_fp32.onnx）
python members/m5_bench/export_and_bench.py results/m5/V26n/weights/best.pt 640 --device cpu --no-half --warmup 20 --iters 100
```

2. **核对导出产物**：

- 交付权重：`weights/bench_v26n_fp16.onnx`（GPU FP16，手册要求）；本机 CPU 对应 `weights/bench_v26n_fp32.onnx`。
- 全组权重：`weights/scene_a_best.onnx`（elevator）、`weights/scene_night_best.onnx`、`weights/scene_b_best.onnx`（fire）、`weights/scene_c_best.onnx`（riding）。
- `results/m5/benchmark.json` 中对应模型行的 `onnx_path / onnx_fps / onnx_mean_ms / onnx_p95_ms / speedup / precision` 已回填。

3. **成员 6 侧切换与核验（由成员 6 执行，或本机用 `/tmp` 临时副本验证）**：

```bash
# 成员 6 修改 members/m6_deploy/server.py：USE_MOCK_WEIGHTS = False
# 并把对应场景的 WEIGHT_PATHS 改为 .onnx 路径，例如：
#   "elevator": "weights/scene_a_best.onnx"
python members/m6_deploy/server.py   # 重启 :5000
curl -s http://127.0.0.1:5000/api/health   # 预期 elevator.backend == "onnx"
```

4. **复测端到端压测并做前后对比**：

```bash
python members/m5_bench/bench_flask_api.py --scene elevator --iters 30 --warmup 5
```

对比 `flask_api_bench.json` 中 `pytorch` 与 `onnx` 两个后端的 `http_e2e_mean_ms`、`model_infer_mean_ms`、`http_fps`，得到「HTTP 端到端加速比 = PyTorch 端到端均值 / ONNX 端到端均值」，可作为答辩的端到端加速证据。同时检查响应 JSON 的 `code / detections / alerts / inference_ms` 等字段结构保持一致。

> 为什么现在不能直接宣称 ONNX 已接管：本机没有 `weights/scene_*_best.pt/.onnx`（其他成员尚未提交），成员 6 也处于 mock 模式；成员 5 不会去改成员 6 的源码把它强行切过去。

## 4. Day 4 全组权重批量导出流程（组长合并 PR 后）

```bash
git checkout main && git pull origin main
python members/m5_bench/export_and_bench.py weights/ 640 --device 0 --warmup 20 --iters 100
```

- `export_and_bench.py` 递归查找 `weights/` 下所有 `.pt`（排除 cls/pose/obb），逐个导出同名 `.onnx` 并测速；
- 每个权重独立 `try/except`，单个失败不影响其它；结果按 `model` 合并进 `results/m5/benchmark.json` 与 `benchmark.csv`（已有记录保留 mAP 等横评字段，仅回填测速字段）；
- 终端会打印可直接截进答辩 PPT 的「全组生产权重 PyTorch vs ONNX FPS 汇总表」，成员 5 控制台「横评对比」与「帕累托前沿」会自动纳入新行。

## 5. 启动与端口约定

| 服务 | 端口 | 启动命令 | 说明 |
| :--- | :---: | :--- | :--- |
| 成员 6 整体 Flask 后端 | 5000 | `python members/m6_deploy/server.py` | 业务接口 `/api/health`、`/api/detect` |
| 成员 5 评测控制台 + API | 5001 | `python members/m5_bench/bench_server.py --port 5001` | 静态前端 + 20+ 接口；环境变量 `RIDESENSE_API` 可改整体后端地址（默认 `http://127.0.0.1:5000`），`M5_PORT` 可改端口 |

控制台顶栏的「整体控制台 ↗」链接指向 `:5000`，方便在整体大屏与评测控制台之间切换。

## 6. 兼容与回退

- 成员 6 若仍是 `.pt` 或 mock 模式：成员 5 的 `/api/overall/health` 会如实显示 `pytorch_mock` / `pytorch` 与提示，不会报错；压测脚本同时记录实测的 `backend` 与 `model_file`，口径可追溯。
- 若 ONNX 导出失败或缺少 `ml_dtypes`：`export_and_bench.py` 会写入 `status=failed` 并在终端打印原因，退出码 2；不影响原有 `.pt` 与已有记录，修复依赖后重跑即可覆盖。
- 成员 5 的接口对参数做了白名单与越界校验（imgsz 32~1280、warmup 0~100、iters 1~500、scene 枚举、conf 0.1~0.9、权重路径限仓库内），不会因为前端误传参数把服务或仓库写坏。