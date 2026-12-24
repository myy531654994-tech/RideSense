# 成员 5 · 多代 YOLO 横向评测与 ONNX 加速测速

> RideSense（驭见）· `members/m5_bench/`
> 负责范围：5 代 YOLO 公平横评（`yolov5su` / `yolov10s` / `yolo12s` / `yolo26n` / `yolo26s`）、ONNX 导出与同卡测速、帕累托前沿图、全组权重批量 FPS 汇总表、与成员 6 Flask 后端的端到端联调。
> 只修改 `members/m5_bench/` + `weights/bench_v26n_fp16.onnx`，不改动其他成员目录。

---

## 1. 目录结构

```
members/m5_bench/
├── prepare_dataset.py     # 基准数据集准备：roboflow / zip / dir / coco2017 / coco128
├── run_benchmark.py       # 5 模型同条件训练 + test 集评测 → results/m5/benchmark.{json,csv}
├── train_v12.py           # V100 关闭 FlashAttention 的 YOLO12s 独立训练入口
├── export_and_bench.py    # 通用导出 + 测速（单文件或目录批量），warmup 20 + iters 100
├── plot_pareto.py         # 读取 benchmark.json 真实数据绘制帕累托前沿（空态占位）
├── bench_flask_api.py     # 压测成员6 /api/detect：HTTP 端到端 vs 模型 inference_ms
├── bench_server.py        # 成员5 后端服务（Flask :5001）+ 托管前端控制台
├── bench_data.yaml        # 基准数据集配置（由 prepare_dataset.py 生成）
├── requirements.txt       # 成员5 依赖
├── web/                   # 成员5 独立前端控制台（暖纸色 + Squircle 圆角，零 CDN 依赖）
│   ├── index.html
│   ├── css/bench.css
│   └── js/bench.js
└── report/                # 报告、汇总表、答辩讲稿、帕累托 PNG
```

运行期产物（`.gitignore` 已忽略数据集/训练产物）：

```
datasets/bench_data/{train,valid,test}/{images,labels}
results/m5/benchmark.json / benchmark.csv / run_meta.json
results/m5/pareto_yolo.png
results/m5/V5s|V10s|V12s|V26n|V26s/weights/best.pt
results/m5/flask_api_bench.json
weights/bench_v26n_fp16.onnx     ← 手册要求的最终交付权重（GPU FP16 导出）
```

---

## 2. 快速开始

所有命令在**仓库根目录**执行。

```bash
pip install -r members/m5_bench/requirements.txt

# ① 准备独立基准集（无 Roboflow Key 时用 COCO val2017 筛选 bicycle 重建，固定 seed=42 切 8:1:1）
python members/m5_bench/prepare_dataset.py --source coco2017 --class-id 2
# 有 Roboflow 导出的 YOLOv8 数据集 zip 时：
# python members/m5_bench/prepare_dataset.py --source zip --zip path/to/dataset.zip

# ② 5 模型公平横评（GPU 正式口径：epochs=50 / imgsz=640 / seed=42 / workers=4）
python members/m5_bench/run_benchmark.py --epochs 50 --imgsz 640 --device 0 --seed 42
# 6GB 显存机器可加 --batch 8 或 16；V100 跑 yolo12s 可改用：
# python members/m5_bench/train_v12.py --epochs 50 --device 0

# ③ ONNX 导出 + 同卡测速（V26n 交付权重自动复制为 weights/bench_v26n_fp16.onnx）
python members/m5_bench/export_and_bench.py results/m5/V26n/weights/best.pt 640 --device 0 --deliver-v26n
# Day 4 全组权重批量导出测速：
python members/m5_bench/export_and_bench.py weights/ 640 --device 0

# ④ 帕累托图（同时写入 results/m5 与 report/）
python members/m5_bench/plot_pareto.py

# ⑤ 前后端：成员5 控制台（:5001）+ 成员6 整体后端（:5000）
python members/m6_deploy/server.py                  # 终端 A
python members/m5_bench/bench_server.py --port 5001 # 终端 B → 浏览器打开 http://127.0.0.1:5001
python members/m5_bench/bench_flask_api.py --scene elevator --iters 30   # 或直接在控制台「整体联调」页压测
```

> **CPU 冒烟**（无 GPU 环境验证全链路，脚本会自动把口径标成 `smoke`，不会冒充正式数据）：
> `python members/m5_bench/run_benchmark.py --epochs 1 --imgsz 160 --device cpu --workers 0 --batch 4`
> `python members/m5_bench/export_and_bench.py results/m5/V26s/weights/best.pt 160 --device cpu --no-half --warmup 5 --iters 20`

---

## 3. 成员5 后端 API（`bench_server.py`，默认 :5001）

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| GET | `/` `/css/*` `/js/*` | 成员5 前端控制台静态资源 |
| GET | `/api/health` | 服务状态 + Python 包版本 + CUDA / ONNXRuntime providers |
| GET | `/api/benchmark` | 归一化后的 `benchmark.json`：`records` / `core`（5 模型映射）/ `summary`（最高 mAP、最高 ONNX FPS、30FPS 达标、最佳平衡、口径、硬件） |
| GET | `/api/config` | 固定协议（epochs/imgsz/seed/workers）、`bench_data.yaml` 原文、数据集实时统计、可复制命令清单 |
| GET | `/api/weights` | 扫描 `weights/*.pt` 与 `results/m5/*/weights/best.pt` 候选项 |
| GET | `/api/tasks`、`/api/tasks/<id>` | 异步任务元信息 / 完整日志 |
| POST | `/api/tasks/export-bench` | 校验白名单参数后异步执行 `export_and_bench.py`，实时回传日志；完成后写回 `benchmark.json/csv` |
| GET | `/api/pareto.png?t=`、POST `/api/pareto/refresh` | 读取 / 重新运行 `plot_pareto.py` 重绘帕累托图 |
| GET | `/api/deliverables` | 交付物清单：存在性、大小、更新时间、必需/可选统计 |
| GET | `/api/report` | 返回 `report/{report,benchmark_table,defense_script,integration}.md` |
| GET | `/api/overall/health` | 代理探测成员6 `http://127.0.0.1:5000/api/health` |
| POST/GET | `/api/overall/bench` | 代理压测成员6 `/api/detect`（同时记录模型推理性耗时与 HTTP 端到端耗时），写入 `results/m5/flask_api_bench.json` |

说明：`device` 仅接受 `cpu` 或 GPU 编号（如 `0`）；`target` 必须位于仓库根目录内；`imgsz∈[32,1280]`、`warmup∈[0,100]`、`iters∈[1,500]`；CPU 设备自动关闭 `--half`。

---

## 4. 成员5 前端控制台（`web/`）

- **视觉**：暖纸色主题（`--bg:#f4f1ea`、`--card:#fffdf9`、`--accent:#2f7d6d`、`--accent2:#c96a3f`），Squircle 圆角体系（卡片 24px / 按钮 16px / 输入 14px / 模块 28px），零 CDN、离线可用。
- **动效**：顶部滚动进度条、毛玻璃粘性顶栏、Tab 指示器弹簧滑动、卡片 hover 上浮 + 指针聚光、按压缩放回弹 + 跟手波纹、数字滚动、复制反馈、骨架/空态、滚动渐显、折叠行展开、颜色/口径切换、深浅主题圆形扩散（View Transitions API + 降级）、`prefers-reduced-motion` 降级、三档响应式。
- **六个工作区**：
  1. **总览**：协议/`bench_data.yaml`/数据集切分、5 模型速览（点行跳转并展开）、Step 1~6 真实落盘流水线与复制命令。
  2. **横评对比**：筛选（全部/已评测/待评测）、排序（mAP / ONNX FPS / 参数量 / 加速比）、行展开明细、PyTorch vs ONNX FPS 双柱 SVG、体积与压缩收益。
  3. **帕累托前沿**：交互 SVG（X 轴 ONNX 延迟 / PyTorch 延迟 / 参数量，Y 轴 mAP@0.5 / mAP@0.5:0.95 可切），气泡面积=√Params，前沿虚线 + 前沿列表 + 悬停 tooltip + 点击明细 + 重绘 PNG。
  4. **ONNX 测速**：选权重/手填路径、imgsz/device/warmup/iters/half/交付开关、命令预览、环境能力卡、实时任务终端与历史任务。
  5. **整体联调**：探测 `/api/health`（展示 4 场景 backend，ONNX 接管标记）、HTTP 端到端压测表单与结果卡、三步零冲突整合说明。
  6. **交付验收**：进度就是底色（必需交付物占比）、3 条验收目标状态、交付物网格（存在/待补/可选 + 复制路径）、报告/汇总表/讲稿/整合说明 Markdown 阅读与复制。

---

## 5. 与整体项目结合（不改成员 6 代码）

1. **批量导出**：`python members/m5_bench/export_and_bench.py weights/ 640 --device 0 --deliver-v26n`
   把 `weights/*.pt` 逐个导出同名 `.onnx`（GPU 下自动 FP16），并追加写入 `benchmark.json/csv`。
2. **零改代码接管**：成员 6 的 `members/m6_deploy/server.py` 已按后缀自动识别 `.pt/.onnx`（`YOLO(path, task="detect")`）。把 `WEIGHT_PATHS` 里的对应场景改为 `.onnx` 后 `/api/health` 中 `scenes.<scene>.backend` 变为 `"onnx"`，`/api/detect` 响应 JSON 结构不变，`frontend/` 大屏无需改动。
3. **端到端验收**：成员 5 控制台「整体联调」或 `bench_flask_api.py` 压测 `/api/detect`，归档 `results/m5/flask_api_bench.json`。

---

## 6. 口径与诚实声明（重要）

`benchmark.json` 的 `mode` 字段严格区分三类口径：

| mode | 含义 | 判定规则 |
| :--- | :--- | :--- |
| `full` | 手册正式横评 | `epochs == 50 且 imgsz == 640 且 device != cpu` |
| `smoke` | 冒烟/非正式训练评测 | 任一条件不满足 |
| `bench` | 仅有 ONNX 导出测速、无横评训练记录 | `export_and_bench.py` 在无旧记录时的默认值 |

- `precision` 字段记录导出精度：`fp16`（GPU + `--half`）或 `fp32`（CPU 自动降级 / `--no-half`）。
- 当前分支提交的实验数据若为 `smoke` 口径（无 GPU 环境），**不能**作为 V100 正式横评结果写入答辩；在 GPU 环境重跑 `run_benchmark.py --epochs 50 --imgsz 640 --device 0` 与 `export_and_bench.py ... --device 0` 后，页面/图表/报告自动切换为正式数据。
- `weights/bench_v26n_fp16.onnx` 只在 GPU FP16 导出成功时生成；CPU 环境会生成 `weights/bench_v26n_fp32.onnx` 并在交付清单中如实显示 `bench_v26n_fp16.onnx` 待补。

---

## 7. 故障排查

| 现象 | 处理 |
| :--- | :--- |
| `CUDA is unavailable` | 使用 GPU 机器，或显式加 `--device cpu --no-half` 做冒烟 |
| V100 跑 `yolo12s` 报 FlashAttention | 使用 `train_v12.py`，或在命令前加 `TORCH_BACKENDS_CUDA_ENABLE_FLASH_SDP=0 ULTRALYTICS_FLASH_ATTN=0` |
| 端口冲突 | `bench_server.py --port 5001 --overall-api http://127.0.0.1:5000`，成员5 与成员6 端口分离（5001 / 5000） |
| `/api/overall/*` 返回 503 | 先在另一终端启动 `python members/m6_deploy/server.py` |
| 控制台报“后端离线” | 在仓库根目录运行 `python members/m5_bench/bench_server.py --port 5001` |