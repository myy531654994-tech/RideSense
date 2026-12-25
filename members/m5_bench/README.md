# 成员 5 · 五代 YOLO 公平横向评测与 FP16 ONNX 加速测速

> RideSense（驭见）· `members/m5_bench/`  
> 本模块已按 [docs/05](../../docs/05_成员5_多代YOLO横向评测与ONNX加速测速_执行手册.md) 彻底重构：废除原 CPU `160px` / `1 epoch` 冒烟版，改为在 **NVIDIA GeForce RTX 3060 Laptop GPU** 上使用 **`datasets/scene_a`（`imgsz=640`、`30 epochs`、`batch=12`、`seed=42`）** 公平训练并评测全部 5 代 YOLO，同时完成全组 4 个生产交付权重的 **GPU FP16 ONNX (`CUDAExecutionProvider`)** 实测。

## 目录结构

```text
members/m5_bench/
├── bench_data.yaml              # 统一复用 datasets/scene_a（1,280 / 160 / 160）
├── run_benchmark.py             # 5 代 YOLO 同条件 GPU 训练与独立 test 集评测
├── train_v12.py                 # Tesla V100 (sm_70) 禁用 FlashAttention 的 YOLO12s 入口
├── export_and_bench.py          # FP16 ONNX 导出 + CUDAExecutionProvider 测速（warmup 20 + 100 帧）
├── plot_pareto.py               # 生成 300 DPI 答辩级帕累托前沿与多维对比图
├── bench_flask_api.py           # 压测成员 6 Flask /api/detect 端到端耗时
├── README.md                    # 本说明
└── report/
    ├── benchmark.json / .csv          # 5 代 YOLO GPU 640px 实测原始数据
    ├── prod_weights_bench.json / .csv # 4 个生产权重 PyTorch vs FP16 ONNX 实测数据
    ├── benchmark_table.md             # 汇总对比表
    ├── benchmark_report.md            # 完整评测报告与 n/s 分级选型分析
    ├── defense_script.md              # 2 分钟答辩讲稿与评委问答
    ├── pareto_yolo.png / pareto.png   # 五代 YOLO 帕累托前沿图（300 DPI）
    ├── map_comparison.png             # mAP@0.5 与 mAP@0.5:0.95 对比图
    ├── fps_comparison.png             # PyTorch vs ONNX FP16 GPU FPS 对比图（含 30 FPS 线）
    ├── params_comparison.png          # 参数量（M）与 GFLOPs@640 对比图
    └── ppt_model_selection.png        # 宽屏双栏 PPT 专用图（左帕累托，右 26n vs 26s）
```

## 交付物

- **`weights/bench_v26n_fp16.onnx`（`4.76 MB`）**：`YOLO26n` @ `640px` FP16 ONNX（`CUDAExecutionProvider`，`139.4 FPS`，`1.50×` 加速）
- **`members/m5_bench/report/benchmark_table.md`**：5 代横评表 + 全组 4 个生产权重 FPS 汇总表
- **`members/m5_bench/report/ppt_model_selection.png`**：可直接贴入 PPT 第 6 页的宽屏双栏选型依据图

## 一键复现命令

```powershell
# 1) 5 代 YOLO 同条件公平训练与 test 集评测（预训练权重自动缓存于 results/m5/pretrained/）
python -B members/m5_bench/run_benchmark.py --epochs 30 --imgsz 640 --batch 12 --workers 2 --seed 42 --device 0

# 2) FP16 ONNX 导出 + GPU 同卡测速（同时测速全组 4 个生产权重并更新 weights/bench_v26n_fp16.onnx）
python -B members/m5_bench/export_and_bench.py --bench-all --prod-weights --device 0 --warmup 20 --iters 100

# 3) 生成全部 300 DPI 答辩图表
python -B members/m5_bench/plot_pareto.py
```

## 核心结论

- **帕累托前沿（非支配最优解）**：`YOLOv5s`（最快 `6.41 ms`，`92.47%`）与 `YOLO26n`（最准 `93.52%` / `72.82%`、`2.53M`）构成真实 GPU 帕累托前沿；`YOLOv10s`、`YOLO12s` 均被支配。
- **为什么主力检测选 `YOLO26s`**：同卡 `640px` ONNX FP16 仍高达 **`122.7 FPS`**（全组 4 个生产权重在待机低频下实测 `elevator 106.5 / night 81.8 / fire 81.5 / riding(960px) 51.5 FPS`，全部远超 `30 FPS` 实时线）；电梯横评精确率 **`94.07%`** 全场第一，`mAP@0.5:0.95`（`71.04%`）领先所有同量级 `s` 版模型；在复杂多目标与易误报业务场景（如项目 `m3` 消防明火实测：旧 `26n 49.40%` / `29/80` 误报 → 现役无泄漏 `B2_v3_s 26s 77.46%`、事件级召回 **`fire 90.43% / smoke 90.85%`**、`+verify_roi` 仅 **`1/80 = 1.2%`** 误报）容量优势显著。
- **分层用模**：4 个主力检测用 `YOLO26s` 保精度与低误报；二级复核分类（`26n-cls`, `3.04 MB`）、零样本双载（`26n-pose`, `7.51 MB`）及低算力边缘端交付（`bench_v26n_fp16.onnx`, `4.76 MB`）用 `YOLO26n` 控开销。
