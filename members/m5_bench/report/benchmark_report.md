# 成员 5 实验报告：多代 YOLO 横向评测与 ONNX 加速测速

> 对应任务书第十三阶段「实验报告」的 22 项必备内容。全部数据来自真实运行记录（`results/m5/`、`members/m5_bench/report/`），未实测项明确标注「待测试」。
> 统计口径：当前横评主表为 **Smoke 快速验证口径**（CPU · x86_64 · 输入 160px · 1 epoch），用于打通「训练 → 评估 → ONNX 导出 → 同卡测速 → 帕累托图」全链路；正式 GPU / 50 epoch / 640px 成绩见第 8、15 节说明。

## 1. 实验目的

在同一份公开基准数据集、同一套评测参数下横向比较五代 YOLO（YOLOv5s / v10s / v12s / v26n / v26s）的精度、速度与体积，验证 ONNX Runtime（含 FP16）相对 PyTorch 的加速收益，并将最优轻量模型（YOLO26n）接入整体 RideSense 系统，给出可复现的 Flask 接口与前后端联调证据。

## 2. 实验硬件环境

| 项目 | 本机实测 | 任务书目标 |
| :--- | :--- | :--- |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU，6 GB 显存，Compute Capability 8.6 | Tesla V100（CC 7.0）未提供，本机不具备 V100 |
| CPU | x86_64（Windows 11） | — |
| 横评口径设备 | CPU · x86_64（PyTorch 与 ONNX Runtime 同一 CPU 对比） | — |
| FP16 交付模型测速设备 | RTX 3060 Laptop GPU（CUDAExecutionProvider） | — |

## 3. 软件环境

由 `members/m5_bench/environment_check.py` 实测并写入 `report/environment_check.md`：

| 组件 | 版本 |
| :--- | :--- |
| Python | 3.10.0（conda 环境 `dl_310`） |
| PyTorch / torchvision | 2.7.1+cu128 / 0.22.1+cu128（CUDA 12.8，`torch.cuda.is_available()=True`） |
| Ultralytics | 8.4.248 |
| onnx / onnxruntime | 1.23.2 / 1.23.2 |
| ONNX Runtime 执行后端 | TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider（CUDA 可用） |
| Flask / flask-cors | 3.1.3 / 5.0.1 |
| numpy / matplotlib | 1.26.4 / 3.10.9 |

## 4. 数据集介绍

- 来源：COCO val2017，取类别 `bicycle`（COCO category id 2 → 重映射为 0），由 `members/m5_bench/prepare_dataset.py` 生成单类 YOLO 检测集，位于 `datasets/bench_data/`，配置 `members/m5_bench/bench_data.yaml`。
- 规模：149 张图片、149 份标注、314 个实例；划分 train 119（80%）/ valid 15（10%）/ test 15（10%）。
- 说明：149 张低于任务书建议的 800–1500 张，是时间受限下的可复现验证子集；`make_report_tables.py` / `check_dataset.py` 已提供一键统计。
- 数据集校验：`members/m5_bench/check_dataset.py` → `report/dataset_check.md`。本机只保留了统计文件（未拷贝图片），统计核对结果为 149 张全部有标注、无缺标；逐张图片解码与逐标签校验需在存有图片的机器上重跑该脚本（待补）。

## 5. 数据集类别

单类别目标检测：`nc: 1`，`names: ['bicycle']`（类别编号 0）。

## 6. 模型选择

| 模型 | 参数量 (M) | GFLOPs | 定位 |
| :--- | ---: | ---: | :--- |
| YOLOv5s（`yolov5su`） | 9.12 | 24.04 | 经典基线 |
| YOLOv10s（`yolov10s`） | 8.07 | 24.89 | NMS-free 端到端 |
| YOLO12s（`yolo12s`） | 9.25 | 23.48 | 注意力架构 |
| YOLO26n（`yolo26n`） | 2.53 | 6.03 | 轻量最新代，交付候选 |
| YOLO26s（`yolo26s`） | 9.95 | 22.74 | 同代更大规格 |

5 个模型均由 Ultralytics 8.4.248 实际拉取并训练，非同名冒充。

## 7. 训练参数

| 参数 | 横评协议（config） | 本次 Smoke 实跑 |
| :--- | :--- | :--- |
| epochs | 50 | 1（仅验证链路） |
| imgsz | 640 | 160（CPU 快速跑通） |
| device | 0（GPU） | cpu |
| seed / workers / batch | 42 / 4 / 32 | 42 / 0 / 4 |
| 数据 | bench_data.yaml（149 张） | 同左 |
| 断点恢复 | 支持（Ultralytics `resume`） | 训练日志位于 `results/m5/V*/` |

## 8. 各模型训练结果

五个模型均完成训练并在同一 test 划分上评估，记录于 `results/m5/benchmark.json` / `benchmark.csv`，任务书字段表见 `report/benchmark_results.csv`。

> **重要说明**：下表 mAP 为 1 epoch / 160px 快速验证成绩（仅证明流程跑通），不代表模型真实精度上限；Precision / Recall 取自各模型 `results/m5/V*/results.csv` 最后一轮训练期验证值（valid 集），因此三者口径不同，正式对比需在 GPU 上按 50 epoch / 640px 重跑补齐（待测试）。

| 模型 | mAP@0.5 (test) | mAP@0.5:0.95 (test) | Precision (valid, %) | Recall (valid, %) | 状态 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| YOLOv5s | 0.51% | 0.16% | 0.22 | 9.09 | 已评测（smoke） |
| YOLOv10s | 0.90% | 0.21% | 0.13 | 9.09 | 已评测（smoke） |
| YOLO12s | 0.50% | 0.08% | 0.13 | 2.27 | 已评测（smoke） |
| YOLO26n | 12.97% | 3.17% | 89.57 | 2.27 | 已评测（smoke） |
| YOLO26s | 8.69% | 1.45% | 2.73 | 4.54 | 已评测（smoke） |

## 9. mAP 对比

对比图：`report/map_comparison.png`（同测试集 mAP@0.5 柱状图）。Smoke 口径下 YOLO26n 最高（12.97%），YOLO26s 次之（8.69%），其余三个模型均 <1%——1 epoch、160px 下旧代模型尚未收敛，只作链路证据，不作正式精度结论。

## 10. Precision 和 Recall 对比

见第 8 节表格（`report/benchmark_results.csv` 的 `precision` / `recall` 列）。同样属于 1 epoch 训练期验证值，仅作记录；正式全量数值待 GPU 完整训练后更新（待测试）。

## 11. 参数量对比

对比图：`report/params_comparison.png`。YOLO26n 仅 2.53M，是其余模型（8.07–9.95M）的约 1/3；YOLO12s 最大（9.25M）。轻量性是 YOLO26n 成为交付候选的核心原因之一。

## 12. 模型大小对比

| 模型 | PyTorch `.pt` (MB) | ONNX FP32 (MB) | ONNX 体积变化 |
| :--- | ---: | ---: | ---: |
| YOLOv5s | 17.607 | 34.849 | +97.9% |
| YOLOv10s | 15.705 | 27.642 | +76.0% |
| YOLO12s | 18.001 | 35.387 | +96.6% |
| YOLO26n | 5.151 | 9.245 | +79.5% |
| YOLO26s | 19.316 | 36.238 | +87.6% |

平均 ONNX/PT 体积增加 87.5%（ONNX 保存了完整计算图常量）。正式交付模型采用 FP16 后体积回落到 **4.76 MB**（见第 15 节）。

## 13. PyTorch 推理速度

warmup 20 帧 + 连续 100 帧、batch=1、CPU · x86_64、160px（`report/fps_comparison.png` 灰色柱）：

| 模型 | 平均延迟 (ms) | P95 (ms) | FPS |
| :--- | ---: | ---: | ---: |
| YOLOv5s | 25.68 | 26.90 | 38.94 |
| YOLOv10s | 25.73 | — | 38.86 |
| YOLO12s | 30.20 | — | 33.11 |
| YOLO26n | 11.20 | — | 89.30 |
| YOLO26s | 26.47 | — | 37.77 |

## 14. ONNX 推理速度

同一测试条件下 ONNX Runtime（CPUExecutionProvider，fp32）实测（`report/fps_comparison.png` 绿色柱）：

| 模型 | 平均延迟 (ms) | P95 (ms) | FPS | 加速比 |
| :--- | ---: | ---: | ---: | ---: |
| YOLOv5s | 10.37 | 11.55 | 96.40 | 2.48× |
| YOLOv10s | 10.05 | — | 99.49 | 2.56× |
| YOLO12s | 11.84 | — | 84.43 | 2.55× |
| YOLO26n | 4.45 | — | 224.63 | 2.52× |
| YOLO26s | 11.03 | — | 90.67 | 2.40× |

## 15. FP16 加速结果

模型：YOLO26n（`results/m5/V26n/weights/best.pt`，5.15 MB）→ 交付文件 **`weights/bench_v26n_fp16.onnx`（4.76 MB）**，由成员 5 控制台「ONNX 加速」工作区在本机 RTX 3060 Laptop GPU 真机运行（warmup 20 + 测速 100，imgsz 640，CUDAExecutionProvider，FP16）：

| 指标 | 原版 PyTorch | ONNX FP16 | 收益 |
| :--- | ---: | ---: | ---: |
| 平均延迟 | 53.55 ms | 25.44 ms | 提速 2.10× |
| 帧率 | 18.7 FPS | 39.3 FPS | ≥30 FPS 达标 |
| 体积 | 5.15 MB | 4.76 MB | -7.6% |

上述为 GPU 640px 交付口径；与第 13/14 节 CPU 160px 横评口径不同，未写入 `benchmark.json` 以免污染同口径对比。

## 16. 帕累托图分析

- 图文件：`report/pareto.png`（同 `pareto_yolo.png`，另有前端交互版 SVG 气泡图）。
- 横轴 ONNX 推理延迟（越小越快）、纵轴 mAP@0.5（越高越准）、气泡大小=参数量。
- 结果：仅 **YOLO26n** 位于帕累托前沿（精度最高 12.97%、延迟最低 4.45 ms、参数 2.53M），是精度 × 速度 × 轻量的唯一非支配点；YOLO26s 精度次高但延迟 11.03 ms，被支配。

## 17. 全组模型 FPS 测试

`report/group_fps_summary.csv`（由 `make_report_tables.py` 扫描生成）：

- 已测速：成员 5 的 5 个横评 ONNX 模型（第 14 节）+ 正式交付 `weights/bench_v26n_fp16.onnx`（RTX 3060，25.44 ms / 39.3 FPS）。
- 未提供权重：成员 1（scene_a）/ 成员 2（scene_b）/ 成员 3（scene_c）/ 成员 6（scene_night）在仓库中未发现权重文件，记录为「未提供权重，无法测速」。待其提交后运行 `python members/m5_bench/export_and_bench.py weights/ 640` 即可自动补测（待测试）。

## 18. Flask 接口测试

- 整体接口（成员 6 `members/m6_deploy/server.py`，`USE_MOCK_WEIGHTS=True`、`yolo26n.pt`，本机 127.0.0.1:5000），`GET /api/health` = 200、`POST /api/detect`（scene=elevator，conf=0.35，**warmup 5 + 30 次正式请求**）：
  - HTTP 端到端均值 **469.09 ms**，P95 **567.39 ms**；
  - 模型内部 `inference_ms` 均值 **438.58 ms**，P95 **531.03 ms**；
  - 模型 FPS **2.28**，HTTP 吞吐 **2.13 req/s**（两者分开统计，见 `results/m5/flask_api_bench.json`）。
  - 提示：这是 mock `.pt` 推理而非 ONNX 后端；云主机先前 8 次快速验证为 89.15 ms。
- 成员 5 自身评测服务（`bench_server.py`，:5001）20+ 接口联调通过，页面 6 个工作区无控制台报错。

## 19. 前后端联调结果

- 前端：`members/m5_bench/web/index.html`，由 `bench_server.py` 托管于 `http://127.0.0.1:5001/`（前端页面 + API 同端口，无需单独启动）。
- 已实际验证：总览 / 横评对比 / 帕累托前沿 / ONNX 加速 / 系统联动 / 交付验收六个工作区正常渲染；点击「模型家族」卡片可跳转并高亮横评表对应行；交付验收 16/16 已生成；整体系统未启动时给出中文友好提示且不影响其它功能区。
- 整体系统前端（成员 6 `webui.py` / 5000 端口）与成员 5 评测模块互不侵入，仅通过 `/api/health`、`/api/detect` 联动。

## 20. 端到端性能测试

- 整机 HTTP 链路（上传图片 → Flask → 模型推理 → 返回 JSON → 前端渲染）见第 18 节：当前 2.13 req/s（mock `.pt`）。
- 实测中「一键导出并测速」链路（成员 5 控制台 → 导出 ONNX → 同卡测速 → 更新帕累托图）已用真实任务跑通（任务 `6320478ffc`），产出第 15 节 FP16 数据。
- 接入成员 5 交付 ONNX 模型后的整机端到端耗时待成员 6 切换 `WEIGHT_PATHS` 后复测（待测试）。

## 21. 遇到的问题及解决方案

| 问题 | 原因 | 解决 |
| :--- | :--- | :--- |
| 部分模型 1 epoch 精度接近 0 | smoke 口径 + 小数据子集 | 明确定位为链路验证；正式 50 epoch 需 GPU 完整训练 |
| ONNX 文件比 .pt 大 | ONNX 保存完整图与 FP32 权重 | 交付改用 FP16 导出（5.15 → 4.76 MB） |
| 点「模型家族」卡片无反应 | 卡片按钮未绑定联动逻辑 | 增加 `focusModelInTable()`：切页签、展开并滚动高亮对应行 |
| 无 `.pt` 时点导出报英文错误 | 目录不存在训练权重 | 后端 400 返回中文提示与可用权重列表；补齐 `V26n/best.pt` |
| 主系统未开时长串 WinError 报错 | 异常原样透出 | 后端区分超时/拒绝连接返回短中文提示，前端改为可选联动说明 |
| 界面文案开发味过重 | 直接暴露脚本名/命令/API 路径 | 全面改写为面向普通用户的中文界面（见 `web/`） |
| matplotlib 中文变方块 | 默认字体无中文字形 | `plot_pareto.py` 自动检测系统中文字体（Microsoft YaHei / SimHei 等） |
| 成员 6 首次启动慢 | 自动下载 `yolo26n.pt`（约 100 KB/s） | 等待下载完成后复测，30 次正式请求数据已稳定到 469 ms |

## 22. 最终结论

1. 五代 YOLO 横向评测链路已全部真实跑通（5/5 evaluated），ONNX 加速在同口径 CPU 下提速 **2.40–2.56×**。
2. **YOLO26n 是唯一帕累托前沿模型**：参数 2.53M、延迟最低、精度最高；FP16 ONNX 交付模型在 RTX 3060 上实测 **25.44 ms / 39.3 FPS**，达到 ≥30 FPS 目标（2.10× 提速，体积 4.76 MB）。
3. 当前横评主表为 Smoke 口径，正式 50 epoch / 640px / GPU（V100）成绩待补测；成员 1/2/3/6 权重尚未提供，全组模型测速对应行记为「未提供权重」。
4. 后端 Flask 评测服务、前后端联调与接口压测均已实测留档；所有脚本与报告均位于 `members/m5_bench/`，交付模型位于 `weights/bench_v26n_fp16.onnx`。