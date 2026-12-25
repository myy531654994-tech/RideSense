# 五代 YOLO 横向评测与生产权重加速汇总表（成员 5）

> **统一实测口径**：NVIDIA GeForce RTX 3060 Laptop GPU（6 GB VRAM） · `datasets/scene_a`（train `1,280` / val `160` / test `160`，`203` 实例） · `imgsz=640` · `epochs=30` · `batch=12` · `seed=42` · `amp=True`  
> **测速口径**：`warmup=20` 帧 + 连续 `100` 帧，`CUDAExecutionProvider`（FP16 ONNX），前后均执行 `torch.cuda.synchronize()`  
> **原始数据**：[`benchmark.json`](benchmark.json) / [`benchmark.csv`](benchmark.csv) / [`prod_weights_bench.json`](prod_weights_bench.json) / [`prod_weights_bench.csv`](prod_weights_bench.csv)

---

## 一、五代 YOLO 同条件公平横评主表（`scene_a` 独立 `test` 集）

| 模型 | Tag | Params (M) | GFLOPs@640 | `mAP@0.5` | `mAP@0.5:0.95` | `Precision` | `Recall` | `ebike AP@0.5` | `bicycle AP@0.5` | PT 延迟 (ms) | PT FPS | ONNX FP16 (ms) | ONNX FP16 FPS | 加速比 | `.pt` (MB) | `.onnx` (MB) | NMS-Free | 训练耗时 | 帕累托前沿 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `yolov5su` | V5s | 9.123 | 24.04 | 92.47% | 68.89% | 92.08% | 85.94% | **94.28%** | 90.66% | **8.67** | **115.3** | **6.41** | **156.0** | 1.35× | 17.66 | 17.54 | 否 | 8.56 min | **★ 最快** |
| `yolov10s` | V10s | 8.068 | 24.89 | 89.78% | 67.49% | 90.79% | 83.05% | 92.12% | 87.43% | 9.50 | 105.2 | 7.62 | 131.3 | 1.25× | 15.76 | 13.95 | 是（端到端） | 11.00 min | 被支配 |
| `yolo12s` | V12s | 9.254 | 23.49 | 88.32% | 66.14% | 91.61% | 80.93% | 91.13% | 85.51% | 12.36 | 80.9 | 9.16 | 109.1 | 1.35× | 18.05 | 17.85 | 否（Attention） | 12.80 min | 被支配 |
| **`yolo26n`** | **V26n** | **2.534** | **6.03** | **93.52%** | **72.82%** | 92.84% | **89.01%** | 94.22% | **92.81%** | 10.76 | 93.0 | 7.17 | 139.4 | **1.50×** | **5.20** | **4.76** | 可选 | 10.47 min | **★ 最准** |
| **`yolo26s`** | **V26s** | 9.949 | 22.74 | 91.81% | 71.04% | **94.07%** | 86.49% | 93.49% | 90.12% | 10.87 | 92.0 | 8.15 | 122.7 | 1.33× | 19.37 | 18.26 | 可选 | 10.84 min | 主力推荐 |

> **关键观察**：
> - 所有 5 个模型的 ONNX FP16 推理均远超 `30 FPS` 实时线（**`109.1 ~ 156.0 FPS`**）。
> - **YOLO26 家族包揽 `mAP@0.5:0.95` 前两名**：`V26n (72.82%)` 与 `V26s (71.04%)` 均明显优于 `V5s (68.89%)`、`V10s (67.49%)`、`V12s (66.14%)`。
> - **`V26s` 精确率（Precision）全场第一（`94.07%`）**，误报控制最优。

---

## 二、全组 4 个生产交付权重 GPU 测速汇总表（PyTorch vs FP16 ONNX）

| 场景 | 交付权重 | `imgsz` | `.pt` (MB) | FP16 `.onnx` (MB) | PT 延迟 (ms) | PT FPS | ONNX FP16 (ms) | ONNX FP16 p95 (ms) | ONNX FP16 FPS | 加速比 | 达标 `≥30 FPS` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `elevator` | `weights/scene_a_best.pt` | `640` | 19.38 | 18.26 | 10.19 | 98.1 | 9.39 | 12.69 | **106.5** | **1.09×** | ✅ |
| `night` | `weights/scene_night_best.pt` | `640` | 19.37 | 18.26 | 12.70 | 78.7 | 12.22 | 14.18 | **81.8** | **1.04×** | ✅ |
| `fire` | `weights/scene_b_best.pt` | `640` | 19.35 | 18.26 | 12.62 | 79.3 | 12.27 | 14.31 | **81.5** | **1.03×** | ✅ |
| `riding` | `weights/scene_c_best.pt` | `960` | 19.38 | 18.36 | 23.98 | 41.7 | 19.41 | 20.10 | **51.5** | **1.24×** | ✅ |

> 注：本次重测速在 RTX 3060 Laptop 6 GB（`CUDAExecutionProvider`，`warmup=20`, `iters=100`）于待机低频状态（SM 初始 `210 MHz`）下完成，全部 4 个权重仍稳定远超 `30 FPS` 实时线；临时 `.onnx` 文件导出在 `results/m5/prod_onnx/` 并在收尾清理时移除，未污染 `weights/` 目录（`weights/` 仅保留手册要求的 `bench_v26n_fp16.onnx` `4.76 MB`）。

---

## 三、配套 300 DPI 可视化图表

| 图表文件 | 用途 |
| :--- | :--- |
| [`ppt_model_selection.png`](ppt_model_selection.png) | 宽屏双栏 PPT 专用图：左=五代 YOLO 帕累托前沿，右=`YOLO26n` vs `YOLO26s` 多维选型依据 |
| [`pareto_yolo.png`](pareto_yolo.png) / [`pareto.png`](pareto.png) | 五代 YOLO 帕累托前沿散点图（`mAP@0.5` × ONNX FP16 延迟 × 参数量） |
| [`map_comparison.png`](map_comparison.png) | `mAP@0.5` 与 `mAP@0.5:0.95` 柱状对比图 |
| [`fps_comparison.png`](fps_comparison.png) | PyTorch GPU vs ONNX FP16 GPU FPS 对比图（含 `30 FPS` 达标红线） |
| [`params_comparison.png`](params_comparison.png) | 参数量（M）与 `GFLOPs@640` 双轴对比图 |
