# RideSense 成员 4 交付说明

> 本包**只覆盖成员 4**：二级误报复核分类器 + 零样本双载判定。按用户最后确认的范围整理，
> 不包含成员 1/2/3/5/6 的代码和模型。

## 1. 最终结果

- 数据：D-Fire 测试集 450 正样本（208 fire + 242 smoke）+ 450 纯背景负样本 → 400 + 400 ROI；
  train 320+320，val 80+80。
- 训练：`M4_n` 与 `M4_s` 在同一 CPU 上完成 30 epoch。
- 准确率：`M4_n` Top-1 **94.38%**，`M4_s` Top-1 **93.75%**。
- 最终权重：`M4_n` → `weights/stage2_cls_best.pt`。
- 耗时：本机 CPU 端到端单图 20.48 ms，CPU 纯推理约 5.2 ms；**V100 <5 ms 尚未实测**。
- 双载：`count_riders` 使用 `yolo26n-pose.pt`（960 输入）+ 原图回退 + 站立姿态过滤。
- 自测：真火 0.82、夕阳 0.00、双人图人数 2；29 条单元测试通过。

## 2. 文件清单

```text
README_M4_DELIVERY.md                    # 本文件
ridesense/
├── members/m4_verify/                   # 成员 4 代码、测试、报告
│   ├── verify.py                        # Flask 对外契约
│   ├── crop_roi_init.py                 # ROI 数据集构建
│   ├── train_compare.py                 # n/s 训练对比与选型
│   ├── make_demo.py                     # 截图生成
│   ├── report/
│   │   ├── M4_report.md                 # 技术报告
│   │   ├── m4_speech.md                 # 2 分钟讲稿
│   │   ├── experiment_table.md/.csv     # 实测对比表
│   │   ├── verification_results.json     # 本次自测原始记录
│   │   ├── assets/                      # 训练曲线、混淆矩阵
│   │   └── screenshots/                 # 真火、夕阳、双载截图
│   └── tests/                           # 29 条单测
├── weights/
│   ├── stage2_cls_best.pt               # 最终 M4_n 权重（必须交付）
│   └── yolo26n-pose.pt                  # 官方 Pose 依赖（离线演示用）
└── test_imgs/                           # 真火/夕阳/双载/路人测试图
```

`yolo26n-pose.pt` 是官方预训练依赖，不是成员 4 训练的模型；组内如果已有同文件，不必重复提交。

## 3. 验收/使用

在仓库根目录执行：

```bash
python -m unittest discover -s members/m4_verify/tests -v

python members/m4_verify/verify.py test_imgs/fire.jpg
python members/m4_verify/verify.py test_imgs/sunset.jpg
python members/m4_verify/verify.py test_imgs/double_ebike.jpg --bbox 0,298,500,852

python members/m4_verify/make_demo.py \
  --fire-image test_imgs/fire.jpg \
  --ride-image test_imgs/double_ebike.jpg --ride-bbox 0,298,500,852 \
  --output-dir results/m4
```

Flask 侧固定调用：

```python
from members.m4_verify.verify import verify_roi, count_riders
```

## 4. 合并到 Gitee

```bash
git add members/m4_verify/ weights/stage2_cls_best.pt
git commit -m "feat(m4): stage2 ROI classifier, verify module, real metrics"
```

`yolo26n-pose.pt` 属于共享官方依赖，是否随分支提交由组内根据实际环境决定；不影响成员 4
权重本身的提交。不要提交 `datasets/`、`results/`、训练中间权重。

## 5. 必须保留的边界说明

1. 本次没有 V100 环境，`<5ms @ V100` 没有实测数据；CPU 数据不能写成 V100 成绩。
2. 分类准确率来自 900 张 D-Fire 子集的 80/类验证集，不是完整 21k D-Fire 测试集。
3. 训练未并入额外高难负样本；`sunset.jpg` 是独立复核测试图。
4. 完整 Flask 主工程联调、全组 PPT/彩排不在本包内。
5. 双载是单帧启发式几何：双人图能正确计 2，但车旁路人过滤在 4 个抽查车框中仍有 1 个误计 1 人，
   严重遮挡场景仍可能漏检。

以上内容与 `members/m4_verify/report/M4_report.md` 一致，答辩或交付时按该说明表述即可。
