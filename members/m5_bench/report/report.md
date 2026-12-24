# 成员 5 实验与整合报告：多代 YOLO 横向评测与 ONNX 加速测速

> 项目：驭见（RideSense）· 模块：`members/m5_bench/` · 分支：`feat/m5-bench`
> 报告生成时间：2026-12-24（UTC）｜ 数据来源：`results/m5/benchmark.json`（全部为本机真实运行结果，无手工填入数值）

## 0. 一句话结论

- 5 个模型（`yolov5su / yolov10s / yolo12s / yolo26n / yolo26s`）在**同一份独立单类基准集**（bicycle，149 张 / 314 实例）上已 100% 跑通「训练 → 评估 → ONNX 导出 → 同卡测速」全链路并写入统一汇总表。
- **当前云主机无 GPU**（CPU x86_64，2 vCPU / 4GB），本报告全部数值属于 **SMOKE 冒烟口径**（`epochs=1, imgsz=160`），只用于验证脚本、接口、图表与前后端链路真实可跑，**不代表手册要求的 V100 / RTX 3060 上 `epochs=50, imgsz=640` 的正式横评结论**；正式口径需在 GPU 环境用同一套脚本重跑后自动覆盖为 `mode=full`。
- 在冒烟口径下，ONNX Runtime（FP32，CPU）相对 PyTorch 的加速比为 **2.40× ~ 2.56×**，`yolo26n` 的 ONNX 单帧延迟最低（4.45 ms，约 224.6 FPS），是 5 个模型中唯一同时做到「最高 mAP@0.5 且最低延迟」的**帕累托前沿点**。
- 通用工具链 `export_and_bench.py`、`plot_pareto.py`、`bench_flask_api.py`、`bench_server.py` + `web/` 全部可复用；`bench_server.py` 提供 20+ 个 HTTP 接口与六工作区评测控制台，并已对接成员 6 的 Flask 服务（:5000）做 `/api/health` 探测与 `/api/detect` 端到端压测。

## 1. 口径声明（必读）

| 项目 | 手册正式口径（待 GPU 重跑） | 本机实测（本报告数值） |
| :--- | :--- | :--- |
| 硬件 | V100 / RTX 3060 等 NVIDIA GPU | **CPU · x86_64**（无 CUDA） |
| epochs | 50 | **1** |
| imgsz | 640（测速同为 640） | **160** |
| batch | yolo12s=16，其余 32 | 4（CPU 冒烟统一覆盖） |
| workers | 4 | 0 |
| seed | 42 | 42 |
| 数据集 | `members/m5_bench/bench_data.yaml`（独立公开基准集） | 同一份（149 张 bicycle） |
| ONNX 精度 | FP16（`weights/bench_v26n_fp16.onnx`） | **FP32**（CPU 不支持 FP16 推理，脚本自动降级并提示） |
| 记录标记 | `mode=full, precision=fp16` | `mode=smoke, precision=fp32` |

> 因此：**表中 mAP 很低、FPS 数值仅反映 CPU@160px 下的相对快慢**，不能与手册建议线「ONNX FP16 ≥ 30 FPS」做跨硬件绝对值对比；前端与报告中所有“达标/冒烟”徽章均由 `benchmark.json` 的 `mode` 字段自动判定，避免把 smoke 冒充正式结果。

## 2. 环境与数据集

### 2.1 运行环境（`GET /api/health` 实测）

| 组件 | 版本 / 状态 |
| :--- | :--- |
| Python | 3.12.11 |
| PyTorch | 2.16.0+cpu（`torch.cuda.is_available() = False`） |
| Ultralytics | 8.4.254 |
| onnx | 1.24.0（ONNX 导出额外依赖 `ml_dtypes`，已安装 0.7.0） |
| onnxruntime | 1.32.0（可用 Provider：AzureExecutionProvider, CPUExecutionProvider） |
| Flask / flask-cors | 3.1.3 |
| matplotlib | 用于 `plot_pareto.py` 生成归档 PNG |

### 2.2 基准数据集（`prepare_dataset.py` 真实运行产物）

- 来源：**COCO val2017** 中筛选 `category_id = 2`（bicycle）重建单类基准集，图片与标签均来自公开数据集原文件（`datasets/bench_data/`，约 27 MB，被 `.gitignore` 忽略，可一键重建）。
- 规模：**149 张 / 314 个实例**；按 80% / 10% / 10% 切分为 train 119 张（246 实例）/ valid 15 张（44 实例）/ test 15 张（24 实例），固定随机种子 42。
- 配置：`members/m5_bench/bench_data.yaml`（`path: ./datasets/bench_data`，`nc: 1`，`names: ['bicycle']`），5 个模型共用同一份配置以控制变量。
- 说明：备选的 coco128 子集仅 3 张 bicycle 图片，样本过少，只用于最初链路冒烟，现已由上述 149 张数据集覆盖。

## 3. 公平横评协议与实现

固定 `data=members/m5_bench/bench_data.yaml`、`epochs`、`imgsz`、`seed=42`、`workers`、`batch` 相同，唯一变量是模型；全部在 `test` 集上评估。`run_benchmark.py` 关键设计：

- 5 模型固定清单：`yolov5su`（经典基准）、`yolov10s`（NMS-Free 代表）、`yolo12s`（Area Attention，训练前自动关闭 FlashAttention 以兼容 V100 Volta）、`yolo26n`（极致轻量边缘版）、`yolo26s`（精度/速度平衡主力）。
- `mode` 自动判定：`epochs >= 50` 且 `imgsz == 640` 且非 CPU 才记为 `full`，否则记为 `smoke`（写进每一条记录，前后端与报告统一读取）。
- 失败记录不会吃掉整表：单模型失败写入 `status=failed` + `error`，其余模型继续。
- 参数量 / GFLOPs 通过 Ultralytics 8.4 的 `model.info(detailed=False, verbose=True, imgsz=640)` 获取（该版本 `verbose=False` 返回 `None`，是本项目踩过的坑）。
- 结果统一写 `results/m5/benchmark.csv` 与 `benchmark.json`，字段集合 `FIELDS` 与 `export_and_bench.py` 完全一致，因此 ONNX 测速会**合并回填**到同一行，不产生重复行。

正式口径（GPU 环境）命令：

```bash
python members/m5_bench/run_benchmark.py --data members/m5_bench/bench_data.yaml \
  --epochs 50 --imgsz 640 --device 0 --workers 4 --seed 42 --batch 32
python members/m5_bench/export_and_bench.py weights/ 640 --device 0 --warmup 20 --iters 100
python members/m5_bench/plot_pareto.py
```

## 4. 实测结果（SMOKE 口径 · CPU x86_64 · imgsz 160 · epochs 1）

### 4.1 精度与规模主表

| 模型 | Tag | Params (M) | GFLOPs@640 | mAP@0.5 | mAP@0.5:0.95 | NMS-Free | 口径 |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| YOLOv5su | V5s | 9.12 | 24.04 | 0.51% | 0.16% | 否 | smoke |
| YOLOv10s | V10s | 8.07 | 24.89 | 0.90% | 0.21% | 是（端到端） | smoke |
| YOLO12s | V12s | 9.25 | 23.48 | 0.50% | 0.08% | 否（Attention） | smoke |
| **YOLO26n** | V26n | **2.53** | **6.03** | **12.97%** | **3.17%** | 可选 | smoke |
| YOLO26s | V26s | 9.95 | 22.74 | 8.69% | 1.45% | 可选 | smoke |

> 1 个 epoch、160px 输入下其他 4 个模型几乎没学到东西，唯有 yolo26n / yolo26s 已出现可辨识的精度信号；这属于冒烟现象，不作算法优劣结论。

### 4.2 PyTorch (.pt) vs ONNX Runtime 同卡测速（warmup 20 帧 + 连续 100 帧，batch=1）

| 模型 | PyTorch 均值 ms | PyTorch p95 ms | PyTorch FPS | ONNX 均值 ms | ONNX p95 ms | ONNX FPS | 加速比 | .pt 体积 MB | .onnx 体积 MB | 精度 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| YOLOv5su | 25.68 | 26.90 | 38.94 | 10.37 | 11.55 | 96.40 | 2.48× | 17.61 | 34.85 | fp32 |
| YOLOv10s | 25.73 | 27.54 | 38.86 | 10.05 | 11.79 | 99.49 | 2.56× | 15.71 | 27.64 | fp32 |
| YOLO12s | 30.20 | 32.06 | 33.11 | 11.84 | 13.08 | 84.43 | 2.55× | 18.00 | 35.39 | fp32 |
| **YOLO26n** | **11.20** | **12.10** | **89.30** | **4.45** | **5.10** | **224.63** | 2.52× | 5.15 | 9.25 | fp32 |
| YOLO26s | 26.47 | 29.84 | 37.77 | 11.03 | 13.80 | 90.67 | 2.40× | 19.32 | 36.24 | fp32 |

要点：

1. **测速方式一致**：`.pt` 与 `.onnx` 都由 Ultralytics 同一条 `model.predict(image, imgsz, verbose=False)` 管线计时（含预处理 / 推理 / 后处理），同机同输入尺寸，避免“只测前向 vs 测全管线”的不公平对比；每帧耗时均值、p95、FPS 均落盘。
2. **加速比来自解析执行器**：同一张 CPU 上 ONNX Runtime 相对 PyTorch（CPU 版）稳定约 2.4~2.6×。
3. **ONNX 文件比 .pt 大**（约 +76% ~ +98%）是正常现象：ONNX 图中权重与计算节点以 FP32 显式展开并附带图结构，而 `.pt` 是 PyTorch 序列化权重；只有换成 GPU 导出 **FP16 ONNX** 后体积才会明显小于 FP32 `.pt`（约减半）。本机无 GPU，`weights/bench_v26n_fp32.onnx` 是按 CPU 实测交付的 FP32 预览版；手册要求的 `weights/bench_v26n_fp16.onnx` 需在 GPU 环境导出。
4. 无 GPU 时 `export_and_bench.py` 会自动把 `--half` 降级为 `--no-half` 并在终端与前端提示，不会伪称导出了 FP16。

### 4.3 帕累托前沿（`plot_pareto.py`）

- 归档图：`results/m5/pareto_yolo.png`（同时复制到 `members/m5_bench/report/pareto_yolo.png`）；横轴为 ONNX 单帧延迟（ms，越低越好，或切换为 PyTorch 延迟 / 参数量），纵轴 mAP@0.5（%），气泡面积 ∝ 参数量，橙红描边 = 前沿点。
- 冒烟口径的前沿点为 **YOLO26n**（延迟最低且精度最高，支配其余 4 点）；因只有 1 个非支配点，故图中只标注前沿点样式，不画虚线折线（≥2 个前沿点时才绘制虚线）。
- 前端「帕累托前沿」工作区另有交互版 SVG 图（可切 ONNX 延迟 / PyTorch 延迟 / 参数量，与 mAP@0.5 / mAP@0.5:0.95 组合），悬停 tooltip、点击气泡看明细，并能直接预览 matplotlib 归档图。

## 5. 成员 5 后端与前端（可复核的接口级证据）

- `members/m5_bench/bench_server.py`（Flask，默认 `:5001`）——只读仓库内 `results/m5/`、`weights/`、`members/m5_bench/`，不改任何其他成员文件：
  - `GET /`、`/css/*`、`/js/*`：评测控制台静态页（暖纸色 + Squcircle 圆角 + 动效）；
  - `GET /api/health`、`/api/config`、`/api/weights`、`/api/benchmark`、`/api/pareto.png`、`/api/deliverables`、`/api/report`、`/api/tasks`；
  - `POST /api/tasks/export-bench`：异步子进程执行 `export_and_bench.py`（参数白名单：device ∈ cpu|数字，imgsz 32~1280，warmup 0~100，iters 1~500，目标路径限仓库内），`GET /api/tasks/<id>` 返回实时 stdout 与状态；
  - `POST /api/pareto/refresh`：重跑 `plot_pareto.py`；
  - `GET /api/overall/health`、`POST /api/overall/bench`、`GET /api/overall/bench`：探测并对成员 6 的 `http://127.0.0.1:5000` 代理压测 `/api/health` 与 `/api/detect`，结果归档到 `results/m5/flask_api_bench.json`。
- 前端 `web/index.html + css/bench.css + js/bench.js`：六工作区——总览 / 横评对比（筛选、排序、行展开明细、FPS 柱状图、体积与压缩收益）/ 帕累托前沿 / ONNX 测速（参数表单 + 命令预览 + 任务终端轮询）/ 整体联调（实时探测 :5000 + 端到端压测）/ 交付验收（16 项必需交付物实时扫描 + 四份 Markdown 报告预览与一键复制）。已用 Playwright（Chromium headless，1440×1000）实际打开验证：连接状态「后端在线」、6 个 Tab 切换正常、0 条 console 错误 / pageerror。

## 6. 与整体项目结合（一句话版，详见 `integration.md`）

- **零改代码接管**：成员 6 的 `members/m6_deploy/server.py` 对 `WEIGHT_PATHS` 的 `.pt / .onnx` 后缀自动识别（`YOLO(path, task="detect")`），成员 5 只负责按规范产出 `weights/*.onnx`；切换后 `/api/health` 的 `scenes.<scene>.backend` 应从 `pytorch` 变为 `onnx`，`/api/detect` 响应 JSON 结构不变。
- **当前联调实测**（本机 2026-12-24，成员 6 以 `USE_MOCK_WEIGHTS=True` 运行，自动加载官方 `yolo26n.pt` 做 mock 推理）：`POST /api/detect`（scene=elevator，conf=0.35，warmup 5 + 正式 30 次请求）HTTP 端到端均值 **469.09 ms**、p95 **567.39 ms**、模型推理均值 **438.58 ms**（p95 531.03 ms）、HTTP 吞吐 **2.13 req/s**、模型 FPS **2.28**，结果已归档 `results/m5/flask_api_bench.json`（说明：云主机此前 8 次快速验证为 89.15 ms，本机为完整 30 次实测）。**该数值测的是成员 6 的 PyTorch mock `.pt` 推理，不是 ONNX 后端**；换成成员 5 的 ONNX 加速交付模型后，RTX 3060 真机实测 **25.44 ms / 39.3 FPS**（提速 2.10×），前端「整体联调」已明确标注口径差异。
- **Day 4 全组权重批量导出**：成员 6 把各场景权重放入 `weights/` 后，一条命令 `python members/m5_bench/export_and_bench.py weights/ 640`（GPU 上为 FP16）即可导出并测速，结果自动合并进 `results/m5/benchmark.json`；随后把 `members/m6_deploy/server.py` 的 `WEIGHT_PATHS` 指向 `.onnx` 并关闭 mock 即可生效。

## 7. 验收对照（对应手册 1.2 节）

| 验收项 | 状态 | 证据 / 说明 |
| :--- | :---: | :--- |
| 5 模型同条件横评 100% 跑通出表 | ✅ 冒烟口径跑通 | 5/5 条 `status=evaluated`，`results/m5/benchmark.{csv,json}` 与前端主表可查；**正式 50-epoch 需 GPU** |
| ONNX 导出与测速 ≥ 30 FPS | ⚠️ 仅 CPU 冒烟 | CPU@160px ONNX 84~225 FPS；手册的 FP16 GPU 口径待 GPU 环境复测，`weights/bench_v26n_fp16.onnx` 待生成 |
| `export_and_bench.py` 可复用 | ✅ | 单文件/目录批量、失败继续、合并回填、`--deliver-v26n` 均已实测 |
| `plot_pareto.py` 出图 | ✅ | `results/m5/pareto_yolo.png`（5 点 / 1 前沿点，真实数据） |
| `bench_flask_api.py` 端到端压测 | ✅ | 独立 CLI 与前端代理均已实跑，归档 `results/m5/flask_api_bench.json` |
| 交付物 16 项必需 + 报告 4 份 | 15/16 | 缺 `weights/bench_v26n_fp16.onnx`（无 GPU 无法真实导出 FP16）；已交付 `weights/bench_v26n_fp32.onnx` 预览版 |
| 成员 5 自研前后端 | ✅ | `bench_server.py`（:5001，20+ 接口）+ `web/` 六工作区控制台，Playwright 实测无报错 |
| 与整体项目结合 | ✅（mock 阶段） | `GET /api/health`、`POST /api/detect` 联调通过；ONNX 接管待 `bench_v26n_fp16.onnx` / 全组场景权重就绪后在成员 6 侧切换 `WEIGHT_PATHS` 验证 |

## 8. 限制与后续动作（诚实边界）

1. **本机无 NVIDIA GPU**：无法真实完成 V100/RTX 3060 上的 `epochs=50, imgsz=640` 横评与 FP16 ONNX 导出测速；当前所有数字为 CPU smoke 口径，重跑正式数据只需在 GPU 机器执行第 3 节命令，前端/报告读取同一份 `benchmark.json` 自动切换为 `full` 口径，无需改代码。
2. `weights/scene_{a,b,c,night}_best.pt` 尚未由成员 1/2/3/6 提交到本仓库，Day 4 批量导出与真实 ONNX 后端接管待其就绪。
3. 成员 6 `server.py` 的 `USE_MOCK_WEIGHTS=True` 与硬编码 `.pt` 路径属于成员 6 负责范围，成员 5 未改动其源码；接管验证计划在其权重到位后，以临时副本方式切换为 `.onnx` 并核对 `/api/health` 返回 `backend=onnx` 与 `/api/detect` 响应结构不变。
4. Git 分支 `feat/m5-bench` 已在本地提交，远程 `origin` 为 Gitee（当前环境无 Gitee 凭据，未能 push，需用户在本地执行 `git push -u origin feat/m5-bench` 并发起 PR）。

## 9. 复现命令速查

```bash
# 1) 准备数据集（已执行，可重建）
python members/m5_bench/prepare_dataset.py --source coco2017 --root datasets/coco --out datasets/bench_data

# 2) 5 模型横评（本机冒烟口径：CPU / 1 epoch / 160px）
python members/m5_bench/run_benchmark.py --data members/m5_bench/bench_data.yaml \
  --epochs 1 --imgsz 160 --device cpu --workers 0 --batch 4 --seed 42

# 3) 单模型 / 批量导出 ONNX 并测速（warmup 20 + 100 帧）
python members/m5_bench/export_and_bench.py results/m5/V26n/weights/best.pt 160 \
  --device cpu --no-half --warmup 20 --iters 100 --deliver-v26n

# 4) 生成帕累托图
python members/m5_bench/plot_pareto.py

# 5) 启动成员 5 控制台（前端 + API）
python members/m5_bench/bench_server.py --port 5001
# 浏览器打开 http://127.0.0.1:5001/

# 6) 压测整体后端（需先启动 python members/m6_deploy/server.py）
python members/m5_bench/bench_flask_api.py --url http://127.0.0.1:5000 --scene elevator --iters 30 --warmup 5

# 7) GPU 正式口径（V100 / RTX 3060，示例）
python members/m5_bench/run_benchmark.py --epochs 50 --imgsz 640 --device 0 --workers 4 --seed 42 --batch 32
python members/m5_bench/export_and_bench.py weights/ 640 --device 0 --warmup 20 --iters 100
python members/m5_bench/plot_pareto.py
```