# 成员 4 技术报告：二级误报复核分类与零样本双载判定

> 项目：驭见（RideSense）电动自行车全场景安全智能监测系统  
> 分支：`feat/m4-verify`  
> 交付：`verify.py` + `crop_roi_init.py` + `train_compare.py` + `weights/stage2_cls_best.pt`

## 1. 任务与结果摘要

单阶段目标检测存在两个盲区：夕阳、车尾红灯等原因产生的 fire/smoke 误报，以及仅凭矩形框难以区分
“两人同乘”和“车旁路人”。成员 4 的目标是在不改一级模型的前提下提供两个按需插件：

1. 对 `fire` 场景 ROI 做二分类复核，过滤假火；
2. 对 `elevator`/`night` 的 `ebike` 框做零样本姿态人数判定，人数 `>=2` 时由 Flask 追加 P2 告警。

本次交付已经在本地 CPU 上完成以下实测：

- 二分类验证集：`M4_n` Top-1 **94.38%**，超过 92% 目标；`M4_s` Top-1 93.75%；
- 最终部署权重选择 `M4_n`（1.53M 参数）；CPU 端到端单张图片 `predict` 平均 20.48 ms；
- 真火测试图：`verify_roi = (True, 0.820)`；夕阳测试图：`(False, 0.000)`；与现役无泄漏 `B2_v3_s` 联合将 80 张纯负样本误报由 `3/80 (3.8%)` 降至 **`1/80 (1.2%)`**；
- 双人骑行测试图：`count_riders = 2`；
- 骑行头盔空间过滤：`filter_riding_no_helmet()` 在 `demo_riding_ped_filter.jpg` 精准过滤步行路人（`raw=2 → kept=1`）；
- **35 条**接口/几何/空间过滤/训练逻辑单测全部通过。

> **重要口径**：本机没有可用 CUDA GPU，以上耗时是 **CPU** 数据，不是 V100 数据。手册要求的
> “单图 `<5 ms` @ V100”本次没有 V100 实测条件，因此不填写虚构值；同一模型的训练验证日志中，
> CPU 纯推理耗时约为 5.2 ms/张。拿到 V100 后请用同一命令复测，并在答辩材料中替换 CPU 耗时口径。

## 2. 数据构建

### 2.1 来源与规模

本次从公开 D-Fire（Kaggle `sayedgamal99/smoke-fire-detection-yolo`）测试集中取出：

- 450 张有标注正样本：208 张含 fire 标注、242 张含 smoke 标注；
- 450 张空标签纯背景负样本；
- 正样本按真值框外扩 25% 上下文裁剪，得到 400 张 `real_fire`；
- 负样本随机裁剪得到 400 张 `fake_bg`；
- 按类别独立按 8:2 划分：train 320+320，val 80+80。

本次没有把 `extra_fake` 高难负样本并入训练；`sunset.jpg` 仅作为独立界面测试图。数据来源、
裁剪框坐标和 split 归属保存在 `datasets/roi_cls/data_manifest.csv`。

D-Fire 测试集是 900 张子集，验证集每类 80 张，因此 Top-1 存在抽样波动。该结果不是完整的
21k 张 D-Fire 官方测试集成绩，报告和 PPT 中应如实称为“D-Fire 子集验证集结果”。

### 2.2 裁剪脚本

`crop_roi_init.py` 支持：

- 真值框外扩 25% 上下文；
- 纯背景随机裁剪；
- 额外高难负样本整图并入；
- 8:2 分划分与来源清单；
- 默认只把“存在且为空的标签文件”视为纯背景，避免标签路径没对上时误标负类；确实没有负样本
  标签的数据源可加 `--allow-unlabeled-negative`。

## 3. 分类器训练与对比

### 3.1 训练设置

| 项目 | 设置 |
| :--- | :--- |
| 骨干 | `yolo26n-cls.pt` / `yolo26s-cls.pt`（ImageNet 预训练） |
| epoch | 30 |
| 输入 | 224×224 |
| batch | 64 |
| 优化器 | Ultralytics 自动选择 AdamW，lr ≈ 0.001667 |
| 训练/验证 | 640 / 160 张 |
| 环境 | Intel i7-1260P，torch 2.15.0+cpu，Ultralytics 8.4.253 |

### 3.2 实测对比表

| 实验组 | 分类骨干 | 参数量(M) | Top-1 Acc | CPU 端到端单图耗时 | 选择 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **M4_n** | `yolo26n-cls.pt` | 1.53 | **94.38%** | **20.48 ms** | **最终部署** |
| **M4_s** | `yolo26s-cls.pt` | 5.45 | 93.75% | 19.14 ms | 精度-耗时对照 |

`M4_n` 与 `M4_s` 在同一台 CPU、同一数据切分、同一 `seed=42` 下训练。`M4_s` 的 CPU 端到端均值
略低，但差异很小；`M4_n` 准确率更高、参数更少，因此按本次实验目标选择 `M4_n`。

`M4_n` 的 160 张验证图中 151 张正确。其混淆矩阵为：`fake_bg` 正确 76、被误判为 `real_fire`
4；`real_fire` 正确 75、被误判为 `fake_bg` 5。整体 Top-1 为 151/160 = 94.375%。

![M4_n 训练曲线](assets/M4_n_results.svg)

![M4_n 混淆矩阵](assets/M4_n_confusion_matrix.svg)

### 3.3 为什么最终没有按 CPU 耗时淘汰

`train_compare.py` 的设计是：优先选择 `Top-1 >= 92%` 且单图 `<5 ms` 的候选；若没有候选同时
达标，则退化为选准确率最高者，并在日志中明确说明。本次两个候选的 CPU 端到端耗时都超过 5 ms，
因此最终按准确率选择了 `M4_n`，没有伪造 V100 耗时。

## 4. `verify.py` 关键实现

### 4.1 火情/烟雾 ROI 复核

`verify_roi(crop_bgr, thresh=0.5)`：

- 读取 `probs.data`，按类别名语义计算 `real_fire` 概率，不依赖类别目录顺序；
- 支持 `fake_bg` / `real_fire` 的任意顺序；
- 模型缺失、空输入或推理异常时返回 `(True, 1.0)`，即 fail-open，宁可保留一级告警也不静默漏火；
- 模型按需加载，不在 `import` 时占用显存。

实测：真火图 `fire.jpg` 返回 `(True, 0.820)`；夕阳图 `sunset.jpg` 返回 `(False, 0.000)`。

![真火复核通过](screenshots/fire_pass.jpg)

![夕阳被复核拦截](screenshots/sunset_rejected.jpg)

### 4.2 零样本双载

`count_riders(ebike_xyxy, img_bgr, kpt_conf=0.3)`：

1. 以 `ebike` 框为基准，向上外扩 0.85 倍车高、左右各外扩 0.15 倍车宽；
2. 用 `yolo26n-pose.pt` 在 `imgsz=960` 下预测人物与 COCO 17 关键点；
3. 每人优先取可见髋部（11/12）锚点，髋不可见时退化到肩部（5/6）；
4. 锚点须落在车宽及骑乘高度带内；
5. 增加下半身一致性约束；
6. 增加站立姿态过滤：髋部相对车框偏高、且完整可见双腿接近伸直（膝角 ≥150°）时剔除；
7. 若初始 ROI 计数不足 2，用原图再预测一次并取较大值，解决前后排乘员重叠时紧裁剪漏掉后排的问题。

双人图 `double_ebike.jpg`（车框 `[0,298,500,852]`）最终 `riders_count=2`，截图为：

![双载检测结果](screenshots/double_ride.jpg)

### 4.3 骑行头盔空间关联过滤（`filter_riding_no_helmet`）

针对道路场景“步行路人未戴头盔被误判为骑行违规”的痛点，新增 `filter_riding_no_helmet(head_xyxy, vehicle_boxes)`：将两轮车框向上外扩 `0.85 × 车高`、左右 `0.15 × 车宽`、向下 `0.05 × 车高` 作为有效骑行区，仅保留中心点落在骑行区内的 `no_helmet` 框（「有车才判头盔」）。

### 4.4 延迟加载与线程安全

分类器与 Pose 模型都在首次调用时加载；两个模型各有锁。`get_status()` 可供 Flask 健康检查查看
权重/加载状态，但不触发下载。Pose 权重优先从 `weights/yolo26n-pose.pt` 或仓库根目录读取。

## 5. Flask 集成契约

| 调用条件 | 触发函数 | 对 JSON 的影响 |
| :--- | :--- | :--- |
| `fire` + `verify=true` | `verify_roi(crop, 0.5)` | 检测项写入 `verified`、`verify_score`；假火框及其 P0 告警被过滤（联合 `B2_v3_s` 误报 `3/80 → 1/80`） |
| `elevator`/`night` + `verify=true` | `count_riders(ebike, image)` | `ebike` 项写入 `riders_count`；`>=2` 追加 P2 `double_riding` |
| `riding` + `verify=true` | `filter_riding_no_helmet(head, veh_boxes)` | 写入 `verified=True`、`on_vehicle=True`、`vehicle_bbox`；过滤步行路人 |
| 任意场景 + `verify=false` | 不调用 | 保持一级检测 JSON 不变 |

签名固定为：

```python
verify_roi(crop_bgr, thresh: float = 0.5) -> tuple[bool, float]
count_riders(ebike_xyxy: list[float], img_bgr, kpt_conf: float = 0.3) -> int
filter_riding_no_helmet(head_xyxy, vehicle_boxes) -> tuple[bool, list[float] | None]
```

## 6. 验证记录

- **35 条单测全部通过**：函数签名、阈值、类别顺序、fail-open、单/双载、车外路人、下半身一致性、
  站立姿态、全图回退、骑行头盔空间关联过滤（`RidingHelmetFilterTest` 6 条）、非法输入、训练选择逻辑、标签解析等。
- 真火/夕阳测试见 4.1；
- 双人骑行测试见 4.2；
- 额外用 `test_imgs/passerby_ebike.jpg`（站立在车旁的人）测试 4 个车框：3 个返回 0 人，
  1 个仍误计 1 人，说明启发式几何不能保证对所有路人重叠场景 100% 正确，这是当前方法的已知边界。

## 7. 验收对照

| 指标 | 目标 | 实测/状态 |
| :--- | :---: | :--- |
| 分类 Top-1 Acc | ≥92% | **94.38%**（D-Fire 子集验证集） |
| 单图耗时 | <5 ms @ V100 | 本机 CPU 端到端均值 20.48 ms；V100 未实测 |
| 接口签名 | 100% 一致 | 通过 |
| `verify` 拦截夕阳 | 应过滤 | 通过（real_score 0.0） |
| 双载 | 返回人数、>=2 告警 | 测试图返回 2 |
| 单元测试 | 通过 | **35/35** |

## 8. 已知局限

1. 所有分类器耗时来自 CPU，不能替代 V100 验收；Top-1 来自 900 张子集，不是完整 D-Fire benchmark；
2. 训练没有使用额外 sunset/红灯/白雾高难负样本；当前 `sunset.jpg` 是独立测试，不是训练样本；
3. `count_riders` 是单帧几何启发式，严重遮挡、乘客后仰、紧车框等情况可能漏检；车旁路人过滤也不可能
   对所有场景成立；
4. 没有 V100 上的 TensorRT/FP16 实测，不应在 PPT 中写“已实测 5ms”。

## 9. 复现

```bash
# 数据
python members/m4_verify/crop_roi_init.py

# 训练与对比
python members/m4_verify/train_compare.py \
  --data datasets/roi_cls \
  --models M4_n=weights/yolo26n-cls.pt,M4_s=weights/yolo26s-cls.pt \
  --epochs 30 --imgsz 224 --batch 64 --device cpu --workers 4 --seed 42

# 单测
python -m unittest discover -s members/m4_verify/tests -v

# 自测/截图
python members/m4_verify/verify.py test_imgs/double_ebike.jpg --bbox 0,298,500,852
python members/m4_verify/make_demo.py \
  --fire-image test_imgs/fire.jpg \
  --ride-image test_imgs/double_ebike.jpg --ride-bbox 0,298,500,852 \
  --output-dir results/m4
```

最终交付：`weights/stage2_cls_best.pt`、`members/m4_verify/verify.py`、本报告与
`report/screenshots/` 截图、`report/experiment_table.md`。
