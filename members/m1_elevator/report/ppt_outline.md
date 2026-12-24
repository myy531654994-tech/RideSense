# 驭见（RideSense）30 分钟答辩 PPT 逐页框架（18 页）

> **统筹维护**：成员 1（组长）  
> **状态说明**：成员 1（P1~P6）100 轮真实实验数据与图表已回填；成员 2~6 实验表与素材预留待填占位，请各成员于 **Day 5** 前回填。

---

## 一、PPT 逐页大纲与时间分配（合计 30 分钟）

| 页码 | 页面标题 | 主讲人 | 时长 | 核心内容与图表资产 | 回填状态 |
| :---: | :--- | :---: | :---: | :--- | :---: |
| **P1** | 封面：驭见（RideSense）— 电动自行车全场景安全智能监测系统 | 成员 1 | 0.5 min | 项目名、团队 6 人名单与角色分工、演示日期 | ✅ 就绪 |
| **P2** | 项目背景与三大落地痛点 | 成员 1 | 1.5 min | 电梯入梯火灾 / 楼道车棚明火 / 骑行未戴头盔与双载痛点表（零硬件改造方案价值） | ✅ 就绪 |
| **P3** | 总体系统架构图（Gradio → Flask → 4 场景模型 + 二级复核） | 成员 1 | 1.5 min | 总纲 Mermaid 架构图、单份显存加载、`USE_MOCK_WEIGHTS` 解耦与 RESTful API 契约 | ✅ 就绪 |
| **P4** | 6 类统一标签契约、公开数据集与算力可行性 | 成员 1 | 1.5 min | 统一标签总表 + 6 人独立数据集来源 + GPU 实时性预算（实测成员 1 `yolo26s` 仅 `9.2 ms/张`） | ✅ 就绪 |
| **P5** | **场景 A：电梯入梯违停检测（数据与增强对照设计）** | 成员 1 | 1.0 min | `electric-bicycle-entering-elevator`（CC BY 4.0，1,600 张，含 573 张 `bicycle` 与 100 张婴儿车/轮椅难负样本），8:1:1 分层切分，`train_scene_a.py` 100 轮 A1 vs A2 公平对照 | ✅ 就绪 |
| **P6** | **场景 A：A1 vs A2（100 轮）实测结果与压力测试** | 成员 1 | 1.0 min | 常规 `test`：`mAP@0.5: 92.22% → 92.38%`、`ebike P = 98.4%`、`bicycle→ebike 误判 = 0`；**恶劣工况压测**：暗光 **`+23.13%`**、强逆光过曝 **`+20.97%`**（A2 仍达 `92.03%`）、暗光+遮挡 `ebike R` **`+21.87%`**；贴图：`robustness_a1_vs_a2.png`、`cmp_stress_a1_vs_a2.jpg`、`results.png`、`confusion_matrix.png`、`BoxPR_curve.png` | ✅ 就绪 |
| **P7** | **场景 C：骑行头盔小目标检测（数据与分辨率实验设计）** | 成员 2 | 1.0 min | 道路视角过滤工地安全帽，对比 `C1(s@640)` vs `C2(s@960)` vs `C3(m@640)` | ⏳ 待成员 2 |
| **P8** | **场景 C：高分辨率消融结果与远景对比拼图** | 成员 2 | 1.0 min | 填入 `mAP@0.5`、`no_helmet Recall` 对比表 + 远景放大对比图 | ⏳ 待成员 2 |
| **P9** | **场景 B：明火烟雾消防检测（负样本抑误报设计）** | 成员 3 | 1.0 min | D-Fire `0/1` 重映射 + `B1`（无负样本） vs `B2`（+20% 纯负样本 + `hsv_h=0.003` 保色相） | ⏳ 待成员 3 |
| **P10** | **场景 B：负样本误报对比表与混淆矩阵** | 成员 3 | 1.0 min | 填入 `fire Recall`、误报张数下降对比 + 混淆矩阵 | ⏳ 待成员 3 |
| **P11** | **二级复核分类与零样本双载判定（模块设计）** | 成员 4 | 1.0 min | `yolo26n-cls` vs `yolo26s-cls` 滤误报 + 零样本 `yolo26n-pose` 计数 `double_riding` | ⏳ 待成员 4 |
| **P12** | **二级复核精度/耗时实测与拦截示例** | 成员 4 | 1.0 min | 填入 `Top-1 Acc`、单图 `< 5 ms` + `verify=false/true` 前后对比 | ⏳ 待成员 4 |
| **P13** | **多代 YOLO 公平横评（5 代选型实验）** | 成员 5 | 1.2 min | `yolov5su` / `yolov10s` / `yolo12s` / `yolo26n` / `yolo26s` 同条件横评表 | ⏳ 待成员 5 |
| **P14** | **帕累托前沿图与 FP16 ONNX 加速测速** | 成员 5 | 1.3 min | 帕累托散点图 + Flask API 压测 QPS/延迟 + FP16 ONNX 实测 `≥ 30 FPS` | ⏳ 待成员 5 |
| **P15** | **夜间暗光专版训练（N1 vs N2 泛化实验）** | 成员 6 | 1.0 min | 纯亮图 `N1` vs +30% 暗光压暗/噪点增强 `N2`、`test_night` 公平对比 | ⏳ 待成员 6 |
| **P16** | **夜间微调前后指标与可视化对比** | 成员 6 | 1.0 min | 填入夜间 `mAP@0.5` 提升值 + 暗光场景左右对比图 | ⏳ 待成员 6 |
| **P17** | **现场实景演示：`curl` Flask API + Gradio 4 场景切换** | 成员 6 | 8.0 min | ① `/api/health` 与 `/api/detect` JSON；② `verify=false/true` 拦截对比；③ 3 段 1080P 离线兜底带框视频 | ⏳ 待成员 6 |
| **P18** | 总结、边界局限与未来展望 | 成员 1 | 3.5 min | 总结 6 项量化成果；诚实分析密集遮挡召回（如 `test` 集 `ebike Recall 87.07%`）、暴雨/超远小目标局限及 60 vs 100 轮收敛发现；展望全量扩增、飞线/独立电池扩展、Docker 与 RTSP 多路接入 | ⏳ Day 6 定稿 |

---

## 二、Day 4 全组 30 分钟合体核验清单（Gitee 6 分支零冲突）

- [ ] `feat/m1-elevator` → `members/m1_elevator/` + `weights/scene_a_best.pt`（本地已就绪，**19.38 MB**，待确认推送）
- [ ] `feat/m2-helmet` → `members/m2_helmet/` + `weights/scene_c_best.pt`
- [ ] `feat/m3-fire` → `members/m3_fire/` + `weights/scene_b_best.pt`
- [ ] `feat/m4-verify` → `members/m4_verify/` + `weights/stage2_cls_best.pt`
- [ ] `feat/m5-bench` → `members/m5_bench/` + `weights/bench_v26n_fp16.onnx`
- [ ] `feat/m6-deploy` → `members/m6_deploy/` + `weights/scene_night_best.pt`
- [ ] 合并 `main` 后将 `members/m6_deploy/server.py` 中 `USE_MOCK_WEIGHTS` 改为 `False`，跑通 `/api/health` 与 4 场景实测。

---

## 三、成员 1 实验数据速查卡（100 轮正式版，直接复制贴入 PPT）

- **数据集**：`electric-bicycle-entering-elevator`（CC BY 4.0，1,600 张，8:1:1）
- **A1 Baseline (100 ep)**：`test mAP@0.5 = 92.22%` | `mAP@0.5:0.95 = 72.71%` | `all R = 85.57%` | `ebike AP@0.5 = 91.98%` | `ebike R = 85.24%` | `bicycle AP@0.5 = 92.46%`
- **A2 Aug (100 ep, 交付)**：`test mAP@0.5 = 92.38%` (`+0.16%`) | `mAP@0.5:0.95 = 73.13%` (`+0.42%`) | `all R = 90.15%` (`+4.58%`) | `ebike P = 98.4%` (`+3.1%`) | `ebike R = 87.07%` (`+1.83%`) | `bicycle R = 93.22%` (`+7.32%`)
- **恶劣光照/逆光/遮挡压力测试（n=160）**：
  - `low_light (V×0.25 + 噪点)`：`mAP@0.5: 60.39% → 83.52% (+23.13%)` | `ebike R: 52.08% → 62.82% (+10.73%)`
  - `overexpose (×1.6+50)`：`mAP@0.5: 71.06% → 92.03% (+20.97%)` | `ebike R: 80.31% → 86.30% (+5.99%)`
  - `dark_occlude (V×0.30 + 2遮挡)`：`mAP@0.5: 70.32% → 89.11% (+18.80%)` | `ebike R: 59.47% → 81.34% (+21.87%)`
- **60 ep vs 100 ep 对比**：60 轮 `test mAP@0.5 = 92.74%` / `mAP@0.5:0.95 = 73.73%`；100 轮 `ebike P` 升至 `98.4%`、`bicycle AP@0.5` 升至 `92.52%`
- **混淆矩阵（`conf=0.35`）**：59 个真实 `bicycle` **0 个误判为 `ebike`**，背景误报为 `ebike` 仅 6 个
- **推理速度**：RTX 3060 Laptop 6GB 实测 **`7.2~9.2 ms/张`**（> 100 FPS 纯模型推理）
