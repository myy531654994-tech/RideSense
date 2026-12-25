# 场景 Night（夜间低照度专版）N1 vs N2 对比实验与系统部署报告

> **负责人**：成员 6（夜间暗光专版训练 & Flask + 独立前端总集成）  
> **交付权重**：`weights/scene_night_best.pt`（`19.37 MB`，`task=detect`，`{0: 'ebike', 1: 'bicycle'}`）  
> **推理增强模块**：`members/m6_deploy/night_enhance.py`（Adaptive Gamma + LAB `L` 通道 CLAHE 局部对比度增强）  
> **对接 Flask 路由**：`POST /api/detect`（`scene=night`, `imgsz=640`, `0: ebike -> P1`, `1: bicycle -> INFO`，支持 `return_enhanced=true`）

---

## 一、实验环境与真实感暗光数据构建

| 项目 | 配置 |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3060 Laptop GPU（6 GB VRAM） |
| **运行环境** | Conda `ridesense`（Python `3.11.18`）/ `torch 2.16.0+cu134` / `ultralytics 8.4.253` |
| **增广脚本** | `members/m6_deploy/make_night.py`（随机 Gamma `1.9~3.1` + 色温偏移 + 50% 局部路灯眩光晕 + 传感器暗噪点 + 25% 轻度模糊） |

基于 `datasets/scene_a/` 构建 `datasets/scene_night/`：
- **N1 训练集**：`1,280` 张白天原图；
- **N2 训练集**（`train_n2_mix.txt`）：`1,920` 张（`1,280` 原图 + `50%` = `640` 张真实感暗光图，其中 `519` 张同步施加 Adaptive Gamma + LAB CLAHE 对比度增强以对齐推理链路）；
- **验证集**（`val`）：`160` 张；
- **真实感夜间测试集**（`test_night`）：`160` 张（`203` 目标，原始未预增强，公平评测推理侧增强 + 模型组合）。

---

## 二、普通版 vs 旧夜间版 vs 组合方案（`N2_night_v2` + 对比度增强）实测对比

**训练参数（`N2_night_v2`）**：从 `weights/scene_a_best.pt` 出发低学习率微调（`lr0=0.002`, `cos_lr=True`, `epochs=35`, `batch=16`, `hsv_v=0.6`, `hsv_s=0.6`, `mixup=0.10`, `close_mosaic=10`）。

### 2.1 真实感夜间测试集 `test_night`（160 张 / 203 目标）
| 方案 | `mAP@0.5` | `mAP@0.5:0.95` | `ebike AP@0.5` | `ebike Recall` | `ebike 检出数 (≥0.35)` | **`ebike 平均置信度`** | **`全部平均置信度`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **(A) 普通版 `scene_a_best`（原图）** | `0.7951` | `0.5508` | `0.7753` | `0.7361` | `129` | `0.7785` | `0.7703` |
| **(A+) 普通版 `scene_a_best`（强行加增强）** | `0.6893` | `0.4609` | — | — | — | — | — |
| **(B) 旧夜间版（原图）** | `0.9007` | `0.6708` | `0.8823` | `0.7741` | `131` | `0.7883` | `0.7913` |
| **(B+) 旧夜间版（强行加增强）** | `0.7067` | `0.4881` | — | — | — | — | — |
| **(C0) 新 `N2_night_v2`（原图）** | **`0.9020`** | `0.6689` | `0.9050` | `0.8403` | — | — | — |
| **(C) 新 `N2_night_v2 + 自适应对比度增强`** | **`0.8987`** | **`0.6821`** | **`0.9080`** | **`0.8681`** | **`137`** | **`0.8194`** | **`0.8234`** |

**相对普通版 `(A)` 提升**：`mAP@0.5 +10.36%`、`mAP@0.5:0.95 +13.13%`、`ebike AP@0.5 +13.27%`、`ebike Recall +13.20%`、`ebike 平均置信度 +4.09%`、`ebike` 多检出 `+8` 辆。  
**相对旧夜间版 `(B)` 提升**：`ebike AP@0.5 +2.57%`、`ebike Recall +9.40%`、`ebike 平均置信度 +3.11%`；在同样输入增强图时领先 `+19.20% mAP@0.5`。

### 2.2 未见过的 `low_light` 压力测试集（`conf >= 0.35`）
| 方案 | `ebike` 检出数 | **`ebike` 平均置信度** | 总检出数 | **`全部平均置信度`** |
| :--- | :---: | :---: | :---: | :---: |
| **(A) 普通版 `scene_a_best`（原图）** | `127` | `0.7615` | `193` | `0.7617` |
| **(B) 旧夜间版（原图）** | `113` | `0.7904` | `187` | `0.7829` |
| **(C) 新 `N2_night_v2 + 自适应对比度增强`** | **`134`**（`+7` vs A, `+21` vs B） | **`0.8182`**（`+5.67%` vs A） | **`204`** | **`0.8036`** |

---

## 三、可视化与 Flask/前端部署

- **归档图表（本目录）**：`results.svg`、`BoxPR_curve.svg`、`confusion_matrix.svg`、`cmp_night_vs_day_01.jpg` ~ `03.jpg`（左：普通版原始暗图；右：夜间专版 + Adaptive Gamma/CLAHE 对比度增强）。
- **低照度检测复用至骑行头盔（`scene=riding`）**：在 `night_enhance.py` 新增 `is_low_light(img_bgr, l_threshold=85.0)`；`scene=riding` 自动识别暗光并执行 Adaptive Gamma + LAB CLAHE 增强，同时将 `verify=true` 时的辅助两轮车检测器切换为夜间 `scene_night_best.pt`，并回传 `night_enhanced=true` 供前端自动显示增强图与 OSD 标记。
- **前后端 A/B 对比体验**：在 `frontend/index.html` 上传夜间图后，切到「电梯入梯」显示**原始暗图 + 普通版框**；切到「夜间低照度」自动请求 `return_enhanced=true` 并显示**对比度增强画面 + 夜间专版框**（OSD 标注 `低照度对比度增强`），可直接肉眼对比画面清晰度与置信度差异。
- **根目录一键启动与局域网访问**：根目录 `server.py` 委托启动本模块服务，默认监听 `0.0.0.0:5000`，默认放行私网段与局域网 CORS 来源，启动时自动打印本机和局域网访问地址。
- **局域网 HTTPS 实时摄像头与拍照兜底**：由于现代浏览器限制仅在 `localhost` 或 **HTTPS** 下允许调用 `getUserMedia` 摄像头，`server.py` 启动时自动通过 OpenSSL（临时 `-config` 模式，兼容 Windows Conda 环境）生成含 `localhost`、`127.0.0.1` 及本机局域网 IP SAN 的自签名证书（存放于 `.gitignore` 已忽略的 `certs/`），后台同步监听 **`0.0.0.0:5443`（HTTPS）**；`/api/health` 返回 `https_port`，可通过 `RIDESENSE_HTTPS`、`RIDESENSE_HTTPS_PORT`、`RIDESENSE_SSL_CERT` / `RIDESENSE_SSL_KEY` 配置。前端在 HTTP 局域网访问「摄像头」时自动显示 **「切换 HTTPS 开镜头」** 一键跳转按钮，并提供 **「拍照检测」**（`capture="environment"`）作为 HTTP 下的手机/平板原生相机兜底。
