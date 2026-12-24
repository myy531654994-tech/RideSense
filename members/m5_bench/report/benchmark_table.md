# 五代 YOLO 横向评测汇总表（成员 5）

> 数据文件：`results/m5/benchmark.json` / `benchmark.csv`（本表由真实运行结果整理；前端「横评对比」页从同一份 JSON 实时渲染）
> 口径：**smoke 冒烟口径** · 硬件 CPU · x86_64 · imgsz 160 · epochs 1 · batch 4 · workers 0 · seed 42 · 数据集 `bench_data.yaml`（bicycle：train 119 / valid 15 / test 15，共 149 张 314 实例）

## 1. 主表：精度 × 规模 × 速度（全字段）

| 模型 | Tag | Params (M) | GFLOPs@640 | mAP@0.5 | mAP@0.5:0.95 | PyTorch mean (ms) | PyTorch p95 (ms) | PyTorch FPS | ONNX mean (ms) | ONNX p95 (ms) | ONNX FPS | 加速比 | .pt (MB) | .onnx (MB) | NMS-Free | ONNX 精度 | 状态 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| YOLOv5su | V5s | 9.1226 | 24.0406 | 0.005084 | 0.001624 | 25.6804 | 26.9016 | 38.9403 | 10.3733 | 11.5496 | 96.4012 | 2.4756 | 17.607 | 34.849 | 否 | fp32 | evaluated |
| YOLOv10s | V10s | 8.0671 | 24.8880 | 0.009006 | 0.002066 | 25.7328 | 27.5434 | 38.8609 | 10.0509 | 11.7935 | 99.4938 | 2.5603 | 15.705 | 27.642 | 是（端到端） | fp32 | evaluated |
| YOLO12s | V12s | 9.2535 | 23.4832 | 0.005028 | 0.000751 | 30.1979 | 32.0569 | 33.1149 | 11.8446 | 13.0759 | 84.4265 | 2.5495 | 18.001 | 35.387 | 否（Attention） | fp32 | evaluated |
| **YOLO26n** | V26n | **2.5339** | **6.0273** | **0.129680** | **0.031700** | **11.1979** | **12.0968** | **89.3025** | **4.4517** | **5.0998** | **224.6327** | 2.5154 | **5.151** | **9.245** | 可选 | fp32 | evaluated |
| YOLO26s | V26s | 9.9486 | 22.7396 | 0.086908 | 0.014487 | 26.4749 | 29.8369 | 37.7716 | 11.0295 | 13.7972 | 90.6657 | 2.4004 | 19.316 | 36.238 | 可选 | fp32 | evaluated |

> mAP 原始值为 0~1 小数，折合百分比：V5s 0.51% / V10s 0.90% / V12s 0.50% / **V26n 12.97%** / V26s 8.69%。

## 2. 汇总指标（前端总览六张指标卡同源）

| 指标 | 数值 |
| :--- | :--- |
| 参评模型 | 5 / 5 已评测（5 条记录） |
| 最高 mAP@0.5 | 12.97%（YOLO26n） |
| 最高 ONNX FPS | 224.63（YOLO26n） |
| 30 FPS 达标（冒烟口径 CPU@160px） | 达标（最高 224.6 FPS ≥ 30） |
| 最佳平衡推荐 | YOLO26n（mAP 12.97% · 224.6 FPS） |
| 基准集规模 | 149 张（train 119 · valid 15 · test 15） |
| 帕累托前沿点 | YOLO26n（1 个非支配点） |
| ONNX 平均加速比 | 约 2.50×（2.40× ~ 2.56×） |

## 3. 测速方法

- 预热 warmup = 20 帧，连续实测 iters = 100 帧，batch = 1，同一张图片、同一 imgsz、同一进程同一硬件。
- PyTorch 与 ONNX 都走 Ultralytics `model.predict(image, imgsz, verbose=False)` 完整管线（预处理 + 前向 + 后处理），每帧 `time.perf_counter()` 计时，取均值 / p95，FPS = 1000 / 均值 ms。
- ONNX 由 Ultralytics 导出（`simplify=True`，CPU 下 `half=False`），通过 `YOLO(onnx_path, task="detect")` 由 onnxruntime 1.32.0 的 CPUExecutionProvider 执行。
- ONNX 导出首次因缺少 `ml_dtypes` 失败，安装 0.7.0 后全部导出成功，并已清除失败时写入的垃圾记录（现表仅 5 条核心记录）。

## 4. 验收对照（手册 1.2 节）

| 验收项 | 手册建议线 | 本机结果（smoke/CPU） | 判定 |
| :--- | :--- | :--- | :---: |
| 5 模型同条件横评 100% 跑通出表 | 5/5 evaluated | 5/5 evaluated | ✅（冒烟口径） |
| ONNX 导出与测速 | FP16，warmup 20 + 100 帧，稳定 ≥ 30 FPS | FP32，warmup 20 + 100 帧，84.4 ~ 224.6 FPS（CPU@160px） | ⚠️ 正式/F16 待 GPU |
| 批量交付工具可直接复用 | `export_and_bench.py` | 单文件 / 目录递归 / 失败隔离 / 合并回填 / `--deliver-v26n` 均实跑通过 | ✅ |
| 帕累托图 | 高清可进 PPT | `results/m5/pareto_yolo.png`（180 dpi，真实数据） | ✅ |
| 全组生产权重 Day4 批量导出 | `export_and_bench.py weights/ 640` | 工具就绪；`weights/scene_*_best.pt` 待其他成员提交 | ⏳ 待权重 |

## 5. Day 4 全组权重批量导出（工具用法，预计输出表结构）

```bash
# GPU 环境（V100 / RTX 3060 等）—— 输出 FP16 ONNX 并回填 benchmark.json
python members/m5_bench/export_and_bench.py weights/ 640 --device 0 --warmup 20 --iters 100

# CPU 预览（输出 FP32）
python members/m5_bench/export_and_bench.py weights/ 640 --device cpu --no-half --warmup 20 --iters 100
```

导出后在本表末尾追加各场景权重行（`model` 取权重文件名、`tag` 取文件名，`status=measured`，`mode=bench`），前端表格与帕累托图自动纳入。