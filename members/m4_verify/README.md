# 成员 4 · 二级误报复核分类与零样本双载判定

> 对应总纲第 4 节与成员 4 执行手册（Step 1~6）。本目录只改 `members/m4_verify/`，
> 最终权重只交 `weights/stage2_cls_best.pt`。

## 当前交付状态

- [x] 数据构建：D-Fire 平衡子集（450 张正样本 + 450 张纯背景）→ 400 `real_fire` + 400 `fake_bg`，
      按 8:2 划分为 320/80 与 320/80。
- [x] 训练对比：`M4_n` 与 `M4_s` 均在相同 CPU 环境完成 30 epoch。
- [x] 实测结果：`M4_n` Top-1 **94.38%**（1.53M 参数），`M4_s` Top-1 **93.75%**（5.45M 参数）。
- [x] 最终权重：选择 `M4_n`，已复制为 [stage2_cls_best.pt](../../weights/stage2_cls_best.pt)。
- [x] `verify.py` 完整契约、Pose 960 分辨率、原图回退、站立姿态过滤及 `filter_riding_no_helmet()` 空间关联过滤均已实现。
- [x] **35 条**接口/几何/空间过滤/训练选择逻辑单测全部通过。
- [x] 真实测试：真火 `0.82`、夕阳 `0.00`、双人骑行人数 `2`；与 `B2_v3_s` 联合将 80 张无泄漏纯负样本误报由 `3/80 (3.8%)` 降至 **`1/80 (1.2%)`**；截图与结果已写入 `report/`。

> **环境说明**：本次训练在本机 **CPU（Intel i7-1260P，torch 2.15.0+cpu）** 上完成，没有使用
> 云 GPU。Top-1 为验证集实测值；`M4_n` 单张图片端到端 `predict` 平均耗时 **20.48 ms**（CPU）。
> 手册中的 `< 5 ms @ V100` 目标本次**没有 V100 实测数据**，不填写虚构数字；训练日志中的
> 纯推理耗时约为 5.2 ms/张（CPU）。在有 V100 的环境请用同一命令复测。

## 目录

```text
members/m4_verify/
├── __init__.py
├── verify.py              # Flask 直接 import 的契约模块
├── crop_roi_init.py       # Step 2 数据构建
├── train_compare.py       # Step 3 训练 + 对比 + 拷贝权重
├── make_demo.py           # Step 5 答辩截图
├── README.md
├── report/
│   ├── M4_report.md
│   ├── m4_speech.md
│   ├── experiment_table.md / .csv
│   ├── metrics.json
│   ├── verification_results.json
│   ├── assets/            # 训练曲线、混淆矩阵
│   └── screenshots/       # 真火、夕阳拦截、双载截图
└── tests/
    ├── test_verify.py
    ├── test_train_compare.py
    └── fixtures/
```

## 1. 数据（Step 2）

将 D-Fire（或 `Smoke-Fire-Detection-YOLO`）按以下结构放置：

```text
datasets/raw_dfire/
├── images/                # 支持 images/train、images/test 嵌套
│   └── *.jpg
└── labels/                # 与 images 同构的 .txt，纯背景为空文件
    └── *.txt
```

可选高难负样本：晚霞、车尾红灯、红色霓虹、白雾蒸汽放到 `datasets/extra_fake/`。

```bash
python members/m4_verify/crop_roi_init.py
# 若有额外高难负样本：
python members/m4_verify/crop_roi_init.py --extra-fake datasets/extra_fake
```

本次实际构建时，从 D-Fire 测试集取 450 张正样本（208 张 fire 标注 + 242 张 smoke 标注）和
450 张空标签负样本，生成 400 + 400 个 ROI；没有把额外高难负样本并入训练。

```text
datasets/roi_cls/
├── train/real_fire/  train/fake_bg/
├── val/real_fire/    val/fake_bg/
├── data_manifest.csv      # 每张图的来源、裁剪坐标、归属
└── summary.json
```

默认只有“存在且为空”的标签文件才视为纯背景。若数据源确实不给负样本 `.txt`，加
`--allow-unlabeled-negative`；否则容易把标签路径没对上的有火图误放进负类。

## 2. 训练与对比（Step 3）

本机实测命令：

```bash
python members/m4_verify/train_compare.py \
  --data datasets/roi_cls \
  --models M4_n=weights/yolo26n-cls.pt,M4_s=weights/yolo26s-cls.pt \
  --epochs 30 --imgsz 224 --batch 64 --device cpu --workers 4 --seed 42 \
  --project results/m4 --select auto
```

> Windows / DSH 沙箱下若出现 `PermissionError: [WinError 5]`（多进程管道被禁止），
> 需要在允许本地多进程的普通终端中运行；仅设置 `--workers 0` 仍可能被 Ultralytics
> 内部图像校验线程的 Pool 触发。

实测对比：

| 实验组 | 分类骨干 | 参数量(M) | Top-1 Acc(%) | CPU 端到端单图(ms) | 选择 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **M4_n** | `yolo26n-cls.pt` | 1.53 | **94.38** | 20.48 | **最终部署** |
| **M4_s** | `yolo26s-cls.pt` | 5.45 | 93.75 | 19.14 | 精度-耗时对照 |

选择规则：达到 `Top-1 >= 92%` 且 `< 5ms` 的候选中选准确率最高者；本次所有候选的 CPU 端到端
耗时都超过 5ms，因此脚本按规则退化为“选准确率最高者”，最终为 `M4_n`。CPU 上 s 的端到端均值
略低，但差距小且不具统计意义，不能作为 GPU 实时性结论；准确率目标本次已满足。

输出：`results/m4/M4_n/weights/best.pt`、`M4_s` 同类文件、`metrics.json`、对比表与报告资产。
报告里已经包含实测数据，不再使用“待实测”。

## 3. Flask 契约（Step 4）

```python
from members.m4_verify.verify import verify_roi, count_riders, filter_riding_no_helmet
```

- `verify_roi(crop_bgr, thresh=0.5) -> (is_real, real_score)`
  - 兼容 `real_fire` / `fake_bg` 的任意类别顺序，按概率计算 `real_fire` 分数。
  - 模型缺失、推理异常或空输入时 **fail-open 返回 `(True, 1.0)`**，避免静默漏掉真实火情。
- `count_riders(ebike_xyxy, img_bgr, kpt_conf=0.3) -> int`
  - 车框向上外扩 85% 覆盖头肩；优先髋部、遮挡时用肩部锚点。
  - 使用 `imgsz=960` 进行 Pose 推理；若裁剪 ROI 计数不足 2，自动用全图再复核一次。
  - 加入“高髋部 + 双腿伸直”的站立姿态过滤，减少车旁路人误计。
  - 通过环境变量 `RIDESENSE_POSE_IMGSZ` 可覆盖输入分辨率（默认 960）。
- `filter_riding_no_helmet(head_xyxy, vehicle_boxes) -> (on_vehicle, matched_vehicle)`
  - 将两轮车框向上外扩 `0.85 × 车高`、左右 `0.15 × 车宽`、向下 `0.05 × 车高` 构造有效骑行区，仅保留中心点落在骑行区内的 `no_helmet` 框（「有车才判头盔」），直接剔除步行路人误报。
- 两个模型都延迟加载；`get_status()` / `get_verify_status()` 可返回权重/加载状态，不触发下载。

Flask 调用规则：

| 场景 + 参数 | 触发 | 结果 |
| :--- | :--- | :--- |
| `fire` + `verify=true` | `verify_roi` | 写入 `verified`、`verify_score`；`False` 时过滤该框与 P0 告警（与 `B2_v3_s` 联合误报降至 `1/80 = 1.2%`） |
| `elevator` / `night` + `verify=true` | `count_riders` | `ebike` 框写入 `riders_count`；`>=2` 追加 P2 `double_riding` |
| `riding` + `verify=true` | `filter_riding_no_helmet` | 写入 `verified=True`、`on_vehicle=True`、`vehicle_bbox`；非骑行区步行路人直接过滤 |
| 任意场景 + `verify=false` | 不调用 | 保持一级检测 JSON 不变 |

`ROOT_DIR = Path(__file__).resolve().parents[2]` 锚定仓库根目录，不依赖当前工作目录。
**不要修改函数名、参数顺序和默认值。**

## 4. 自测与截图（Step 5）

```bash
# 35 条单测（不依赖真实权重）
python -m unittest discover -s members/m4_verify/tests -v

# 单图自测
python members/m4_verify/verify.py test_imgs/fire.jpg
python members/m4_verify/verify.py test_imgs/sunset.jpg
python members/m4_verify/verify.py test_imgs/double_ebike.jpg --bbox 0,298,500,852

# 重新生成答辩截图
python members/m4_verify/make_demo.py \
  --fire-image test_imgs/fire.jpg \
  --ride-image test_imgs/double_ebike.jpg --ride-bbox 0,298,500,852 \
  --output-dir results/m4
python members/m4_verify/make_demo.py \
  --fire-image test_imgs/sunset.jpg --output-dir results/m4
```

本次实测：

| 测试 | 结果 |
| :--- | :--- |
| `test_imgs/fire.jpg` | `verify_roi = (True, 0.820)` |
| `test_imgs/sunset.jpg` | `verify_roi = (False, 0.000)` |
| `test_imgs/double_ebike.jpg` | `count_riders = 2` |

> 站立路人探测中，抽样 4 个车框有 3 个判为 0 人，1 个仍误计 1 人；`count_riders` 是单帧几何
> 启发式，不应承诺对任意遮挡、路人重叠情况 100% 准确。

实际接入 Flask 时，建议从一级检测结果复制 `fire` / `ebike` 框，保证与线上输入一致。
截图见 [report/screenshots](report/screenshots)，指标见
[report/verification_results.json](report/verification_results.json)。

## 5. 交付与合并

```bash
git add members/m4_verify/ weights/stage2_cls_best.pt
git commit -m "feat(m4): stage2 ROI classifier, verify module, real metrics"
git push -u origin feat/m4-verify
```

不要把 `datasets/`、`results/`、训练中间权重、其他成员的官方预训练权重推上 Gitee。
最终成员 4 权重只有 `weights/stage2_cls_best.pt`；本交付包同时附带官方
`weights/yolo26n-pose.pt`，供离线运行双载演示。如果组内已有该官方权重，不必重复提交。

## 6. 常见问题

- **第一次跑 pose 卡住**：Ultralytics 正在下载 `yolo26n-pose.pt`，提前下载并放到
  `weights/yolo26n-pose.pt`。
- **Top-1 波动**：本数据集训练/验证来自 D-Fire 测试集的 900 张子集，验证样本每类 80 张，指标有抽样
  波动；正式对比应固定同一批 val。
- **双载漏检**：检查成员 6/1 提供的一级 `ebike` 框是否只框到车轮；车框过窄时 Pose ROI 可能切掉乘客。
  当前代码保留了车旁路人的启发式过滤，但严重遮挡仍可能漏检。
- **Windows 训练报错**：给 `train_compare.py` 传 `--workers 0`；若仍因 Ultralytics 内部 Pool 报
  `WinError 5`，请使用允许本地多进程的普通终端执行。
- **无 GPU**：`--device cpu` 可完成流程与对比，但耗时数字必须与 V100 指标分开表述。
