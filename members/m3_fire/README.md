# RideSense · 成员 3 工作区（场景 B：明火 / 烟雾消防预警 + 负样本抑误报）

本目录是「驭见 RideSense 电动自行车全场景安全智能监测系统」中**成员 3**的完整交付物。
范围只覆盖场景 B：**楼道 / 充电棚明火与烟雾检测**，核心命题不是「能不能检出火」，
而是**「怎么不被晚霞、车灯、白墙骗到报警」**——用一组干净对照实验量化：负样本混训 + 物理色相保护能把误报压低多少。

---

## 1. 交付清单

| 类型 | 文件 | 说明 |
| :--- | :--- | :--- |
| 最优权重 | `weights/scene_b_best.pt` | `0: fire / 1: smoke`，供 Flask 以 `scene=fire` 挂载 |
| 实验脚本 | `members/m3_fire/prepare_scene_b.py` | 从 D-Fire 均衡抽样，一次生成 B1/B2 严格对照数据集 |
| 配置 | `members/m3_fire/scene_b_noneg.yaml` / `scene_b_neg.yaml` | B1（无负样本）/ B2（含负样本），val/test 完全一致 |
| 训练 | `members/m3_fire/train_b1_b2.py` | 一键跑两组训练（唯一差异见下） |
| 评测 | `members/m3_fire/eval_test.py` | test 集 mAP@0.5、逐类召回（`box.r` + `ap_class_index` 取逐类值） |
| 误报压测 | `members/m3_fire/eval_false_positive.py` | 纯背景负样本集上统计「误报张数」，自动出对比拼图 |
| 体检 | `members/m3_fire/check_dataset.py` | 分片统计 / 类别 ID 校验 / 抽样可视化 |
| 出图 | `members/m3_fire/plot_compare.py`、`confusion_png.py`、`ai_neg_board.py` | 收敛曲线、混淆矩阵 PNG、AI 对抗负样本看板 |
| 推理 | `members/m3_fire/infer_fire.py` | 单图/批量推理，输出与 `/api/detect` 同构 JSON |
| 汇报 | `members/m3_fire/report/` | **项目汇报.md**、PPT 素材与讲稿、全部图表 |

## 2. 对照实验设计（唯一变量）

| 组别 | 训练集 | 增强 | 目的 |
| :--- | :--- | :--- | :--- |
| **B1** | `train_noneg.txt`（仅正样本） | ultralytics 默认（`hsv_h=0.015`） | 基线：只看过「有火/有烟」的图 |
| **B2** | `train_neg.txt`（正样本 + 约 20% 空标签纯背景负样本） | `hsv_h=0.003 hsv_s=0.4 hsv_v=0.4 close_mosaic=10` | 让模型学会「没有火」长什么样；`hsv_h=0.003` 防止火焰被色相抖动成绿/紫假色 |

`val` / `test` 两个 yaml 完全一致、样本逐张相同，因此 mAP 与召回率的差异只来自训练策略。

## 3. 复现步骤（仓库根目录执行）

```powershell
# 0) 环境（本机 CVenv：Python 3.10 + torch 2.7.0+cu118 + ultralytics 8.4.251）
pip install -r requirements.txt

# 1) 数据：D-Fire 子集（HF 镜像 parquet 直读，免解压几万张小图）
python members/m3_fire/prepare_scene_b.py --parquet datasets/raw_dfire/train-0000*.parquet --id-map "1:0,0:1"

# 2) 体检：类别 ID、分片数量、抽样可视化
python members/m3_fire/check_dataset.py

# 3) 训练 B1 / B2（4GB 显存安全档：yolo26n + batch 12 + 640 + cache ram，实测 16~21 min/组）
python members/m3_fire/train_b1_b2.py --epochs 25 --batch 12 --imgsz 640 --workers 4

# 4) 评测 + 误报压测
python members/m3_fire/eval_test.py --weights results/m3/B1_no_neg/weights/best.pt --tag B1
python members/m3_fire/eval_test.py --weights results/m3/B2_neg_hprotect/weights/best.pt --tag B2
python members/m3_fire/eval_false_positive.py --conf 0.35

# 5) 出图（报告 / PPT 素材）
python members/m3_fire/plot_compare.py
python members/m3_fire/confusion_png.py --weights results/m3/B1_no_neg/weights/best.pt --tag B1
python members/m3_fire/confusion_png.py --weights results/m3/B2_neg_hprotect/weights/best.pt --tag B2
python members/m3_fire/ai_neg_board.py

# 6) 交付最优权重 + 单图自测
copy results\m3\B2_neg_hprotect\weights\best.pt weights\scene_b_best.pt
python members/m3_fire/infer_fire.py --source datasets/scene_b/images/test/test_00002.jpg --conf 0.35
```

## 3.5 实测结果（完整汇报见 `members/m3_fire/report/项目汇报.md`）

数据：D-Fire 子集，train 960 正样本（含 549 fire / 1094 smoke 实例）+ 300 负样本，val/test 各 120 张，逐张不重叠。
训练：`yolo26n`、25 epoch、batch 12、imgsz 640、GTX 1650 4GB（两组分别 15.8 / 20.8 min）。

| 组别 | test mAP@0.5 | test mAP@0.5:0.95 | P | R | fire R | smoke R |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 无负样本 | **0.670** | **0.374** | 0.762 | 0.549 | 0.359 | 0.739 |
| B2 负样本+色相保护 | 0.629 | 0.364 | 0.730 | 0.549 | 0.375 | 0.723 |

**核心结论（纯负样本误报压测，84 张全无火无烟）**

| conf | B1 误报 | B2 误报 |
| :--- | ---: | ---: |
| 0.25 | 13（15.5%） | 2（2.4%） |
| 0.35 | 13（15.5%） | 2（2.4%） |
| 0.50 | 5（6.0%） | 1（1.2%） |

误报率 **15.5% → 2.4%（相对 -84.6%）**，mAP 仅波动 0.04。B1 的误报在 0.25→0.35 阈值区间数量不变，
证明它是稳定的高置信误判、只能靠负样本数据侧压制，不是阈值问题。

**已知未达标项**：`fire Recall` 实测 0.36–0.38，远低于手册要求的 90%。原因是 fire 样本仅 549 实例 + 25 epoch，
曲线到末轮仍单调上行（欠拟合）。改进路径：扩 fire 数据至 1500+ 实例、60–100 epoch、`yolo26s`、
fire 重复采样、部署 conf 降到 0.25–0.30 换召回 + 成员 4 二级复核兜误报。

## 4. 目录结构

```
RideSense/
├── docs/                                    # 总纲 + 成员3手册（随仓库归档）
├── members/m3_fire/
│   ├── prepare_scene_b.py                   # 数据抽样：parquet / images+labels 双源
│   ├── scene_b_noneg.yaml / scene_b_neg.yaml
│   ├── train_b1_b2.py                       # 一键跑 B1/B2
│   ├── eval_test.py                         # test 集评测 → results/m3/eval/*.json
│   ├── eval_false_positive.py               # 纯负样本误报压测
│   ├── check_dataset.py                     # 数据集体检
│   └── report/                              # 实验表、曲线、混淆矩阵、讲稿
├── weights/scene_b_best.pt                  # 交付权重（0:fire, 1:smoke）
├── datasets/                                # 数据（.gitignore 忽略，不推仓库）
│   ├── raw_dfire/                           # D-Fire 原始分片
│   ├── scene_b/                             # 抽样后的 YOLO 数据集
│   └── hard_neg_eval/                       # 独立误报压测负样本
└── results/m3/                              # 训练与评测输出（.gitignore 忽略）
```

## 5. 与全组 Flask 接口的对接契约（只描述本场景）

- 挂载权重：`weights/scene_b_best.pt`（或同名 `.onnx`）
- 类别映射：`{0: ("fire","P0"), 1: ("smoke","P0")}`
- 推理尺寸：`imgsz=640`，默认 `conf=0.35`
- `verify=true` 时，成员 4 的 `verify_roi()` 对每个框外扩 25% 后二次复核，剔除假火/假烟

`curl` 自测：

```bash
curl -X POST http://127.0.0.1:5000/api/detect \
  -F "scene=fire" -F "conf=0.35" -F "verify=true" -F "return_image=false" -F "file=@fire_test.jpg"
```

## 6. 已知边界

- 夜间纯黑环境下烟雾纹理弱，召回会掉；夜间专版由成员 6 的 `scene_night_best.pt` 兜底。
- 极远距离（目标 < 20px）与暴雨/浓烟遮挡不保证检出，属数据集覆盖不足。
- 本仓库只含成员 3 的场景 B 代码；其余成员目录由各自分支合并进来。
