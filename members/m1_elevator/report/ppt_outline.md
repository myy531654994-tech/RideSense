# 驭见（RideSense）30 分钟答辩 PPT 逐页框架（18 页）

> **统筹维护**：成员 1（组长）  
> **状态说明**：全组 6 位成员（P1~P18）实测数据、图表与交付权重已全部回填定稿，均通过 RTX 3060 真实模式验收。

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
| **P7** | **场景 C：骑行头盔小目标检测（数据与三组消融设计）** | 成员 2 | 1.0 min | 道路视角过滤工地安全帽，对比 `C1(s@640)` vs `C3(m@640)` vs `C2(s@960_allweather)`；完整原标保留 + DeBoniz 近景 + 夜间合成构建 `C4_allweather_plus`（`2,663` 张） | ✅ 就绪 |
| **P8** | **场景 C：分辨率消融与全天候实测结果** | 成员 2 | 1.0 min | `scene_c_v2` 消融：`s@960 (90.91%, 14.43 ms)` > `m@640 (90.22%, 17.20 ms)` > `s@640 (88.66%)`；现役 `C4_allweather_plus` 完整 191 张白天 **`88.32%`** / 夜间增强 **`85.17%`**（`+11.73%` vs 旧暗图）；贴图：`members/m2_helmet/report/cmp_riding_night.jpg` | ✅ 就绪 |
| **P9** | **场景 B：明火烟雾消防检测（5 分片无泄漏重训与负样本抑误报）** | 成员 3 | 1.0 min | D-Fire 5 分片按 MD5 + 16×16 指纹严格去泄漏（剔除旧集 `23` 张泄漏负样本）；`B1_v3_s` vs `B2_v3_s`（`+19.5%` 负样本 + `hsv_h=0.003` 保色相，75 ep） | ✅ 就绪 |
| **P10** | **场景 B：事件级达标与二级复核联动误报压测** | 成员 3 | 1.0 min | 框级 `mAP@0.5 = 77.46%`、事件级召回 **`fire 90.43% / smoke 90.85%`**（`@0.35`）；80 无泄漏纯负 `21/80 → 3/80 (-85.7%) → +verify_roi 1/80 (1.2%, -95.2%)`；贴图：`results_B2_v3.svg`、`BoxPR_curve_B2_v3.svg`、`confusion_matrix_B2_v3.svg` | ✅ 就绪 |
| **P11** | **二级复核分类、零样本双载与空间关联过滤设计** | 成员 4 | 1.0 min | `yolo26n-cls` vs `yolo26s-cls` 滤误报 + 零样本 `yolo26n-pose` 计数 `double_riding` + `filter_riding_no_helmet()`（`0.85 × 车高`「有车才判头盔」） | ✅ 就绪 |
| **P12** | **二级复核精度/耗时实测与拦截示例** | 成员 4 | 1.0 min | `M4_n` `Top-1 Acc = 94.38%`（`1.53M`, CPU `20.48 ms`）；`sunset.jpg → (False, 0.000)`；联合 `B2_v3_s` 误报降至 **`1/80 (1.2%)`**；**`35/35` 单测通过**；贴图：`sunset_rejected.jpg`、`double_ride.jpg` | ✅ 就绪 |
| **P13** | **多代 YOLO 公平横评（RTX 3060 `640px` 5 代选型）** | 成员 5 | 1.2 min | `datasets/scene_a` 30 轮同条件：`YOLOv5s (92.47%, 6.41 ms)`、`YOLOv10s (89.78%, 7.62 ms)`、`YOLO12s (88.32%, 9.16 ms)`、`YOLO26n (93.52%, 7.17 ms)`、`YOLO26s (91.81%, P=94.07% 第一, 8.15 ms)` | ✅ 就绪 |
| **P14** | **帕累托前沿图与 FP16 ONNX 加速测速** | 成员 5 | 1.3 min | 贴图：`ppt_model_selection.png`、`pareto_yolo.png`、`fps_comparison.png`；`bench_v26n_fp16.onnx` **`139.4 FPS (1.50×)`**；4 生产权重低频待机实测 `elevator 106.5 / night 81.8 / fire 81.5 / riding 51.5 FPS`（全员远超 `30 FPS`） | ✅ 就绪 |
| **P15** | **夜间暗光专版训练（N1 vs N2 域对齐实验）** | 成员 6 | 1.0 min | 揭示普通版强行加增强反降 `-10.58%` 陷阱；训推对齐 `N2_night_v2` + Adaptive Gamma & LAB CLAHE（`1~2 ms`），并扩展 `is_low_light()` 至 `riding` | ✅ 就绪 |
| **P16** | **夜间微调前后指标与可视化对比** | 成员 6 | 1.0 min | `test_night mAP@0.5: 79.51% → 89.87% (+10.36%)`、`ebike AP50 = 90.80%`、`ebike R +13.20%`；贴图：`cmp_night_vs_day_01.jpg` | ✅ 就绪 |
| **P17** | **现场实景演示：Flask 双端口 HTTP/HTTPS + 控制台 4 场景** | 成员 6 | 8.0 min | ① `python server.py`（HTTP `:5000` + 自动自签名 HTTPS `:5443` 支持局域网摄像头，前端「切换 HTTPS 开镜头」+「拍照检测」）；② `verify=false/true` 拦截与路人过滤；③ 4 段 `demo_*.mp4`（含真实电梯入梯监控） | ✅ 就绪 |
| **P18** | 总结、边界局限与未来展望 | 成员 1 | 3.5 min | 总结 6 项达标量化成果；诚实区分框级 vs 事件级召回及待机低频/CPU 口径；展望全量扩增、飞线/独立电池扩展、Nginx 正式证书与 RTSP 多路并发 | ✅ 就绪 |

---

## 二、全组 6 分支合体与上线核验清单（已全部完成）

- [x] `feat/m1-elevator` → `members/m1_elevator/` + `weights/scene_a_best.pt`（**19.38 MB**）
- [x] `feat/m2-helmet` → `members/m2_helmet/` + `weights/scene_c_best.pt`（**19.38 MB**，`C4_allweather_plus`）
- [x] `feat/m3-fire` → `members/m3_fire/` + `weights/scene_b_best.pt`（**19.35 MB**，`B2_v3_s` 无泄漏）
- [x] `feat/m4-verify` → `members/m4_verify/` + `weights/stage2_cls_best.pt`（**3.04 MB**）+ `weights/yolo26n-pose.pt`（**7.51 MB**）
- [x] `feat/m5-bench` → `members/m5_bench/` + `weights/bench_v26n_fp16.onnx`（**4.76 MB**）
- [x] `feat/m6-deploy` → `members/m6_deploy/` + `weights/scene_night_best.pt`（**19.37 MB**）
- [x] 合并与启动验证：`RIDESENSE_MODE=auto` 自动加载 4 场景真实权重，`python server.py` 默认启动 HTTP `:5000` + 自动自签名 HTTPS `:5443`（`/api/health` 返回 `https_port=5443`、`verify_capabilities` 全 `True`）。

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
