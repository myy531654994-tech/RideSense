<div align="center">

<h1>RideSense（驭见）</h1>

<p><strong>基于 YOLO26 与二级复核机制的电动自行车全场景安全智能监测系统</strong></p>
<p>Elevator E-Bike · Low-Light Enhancement · Fire &amp; Smoke Anti-FP · Helmet Spatial Filter · Flask LAN Console</p>

<p>
  <a href="https://gitee.com/my531654994/ridesense"><img src="https://gitee.com/my531654994/ridesense/badge/star.svg?theme=dark" alt="Gitee Stars"></a>
  <a href="https://gitee.com/my531654994/ridesense"><img src="https://gitee.com/my531654994/ridesense/badge/fork.svg?theme=dark" alt="Gitee Forks"></a>
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.x">
  <img src="https://img.shields.io/badge/Ultralytics-YOLO26-111F68" alt="Ultralytics YOLO26">
  <img src="https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white" alt="Flask 3.1">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</p>

<p>
  <a href="#-文档与实验报告">文档索引</a> ·
  <a href="#-快速开始">快速开始</a> ·
  <a href="#-模型库与性能基准">模型基准</a> ·
  <a href="#-公开数据集与获取地址">数据集地址</a> ·
  <a href="#-核心机制">核心机制</a> ·
  <a href="#-统一接口与-4-场景标签契约">API 契约</a> ·
  <a href="#-演示素材一览">演示素材</a> ·
  <a href="#-并行分工与仓库结构">目录与分工</a>
</p>

<p>
  <img src="docs/assets/ridesense_hero.jpg" width="95%" alt="RideSense 四场景真实推理效果总览">
</p>

<p><sub>真实训练权重端到端推理输出：左上 电梯入梯违停对照（<code>ebike P1</code> / <code>bicycle INFO</code>）｜右上 夜间自适应对比度增强｜左下 明火烟雾二级复核（<code>[V] P0</code>）｜右下 骑行头盔两轮车空间关联过滤（<code>[RIDER] P2</code>）</sub></p>

</div>

---

**RideSense（驭见）** 是面向住宅小区电梯轿厢、充电棚、园区道路与夜间暗光监控的电动自行车全场景安全监测系统。项目采用**零改 YOLO 底层源码 + 100% 公开 YOLO 格式数据集 + Mock 占位解耦**架构，将 4 大检测场景、二级误报复核与零样本双载判定统一收敛到单份显存的 Flask RESTful API，开箱即用支持**局域网多端访问**与独立工业视觉监测控制台（`frontend/`）。

- **4 大生产场景**：电梯入梯违停（`elevator`）、夜间低照度专版（`night`）、明火烟雾消防（`fire`）、骑行头盔小目标（`riding`）。
- **低误报工程闭环**：无泄漏负样本混训 + 色相保护（80 张纯负样本 `3/80 (3.8%)`，叠加 `verify_roi` 二级复核降至 **`1/80 (1.2%)`**）、两轮车 `0.85 × 车高` 空间关联过滤（“有车才判头盔”）。
- **夜间增强 A/B 可视化**：`Adaptive Gamma + LAB CLAHE` 自适应局部对比度增强（约 `1~2 ms`），前端一键对比普通版暗图与夜间增强版。
- **开箱即用部署**：根目录 `python server.py` 默认双端口监听 HTTP `0.0.0.0:5000` + 自动自签名 HTTPS `0.0.0.0:5443`，放行局域网私网段访问与实时摄像头调用（前端内置「切换 HTTPS 开镜头」与「拍照检测」兜底）；所有交付权重均小于 `20 MB`，随仓库即取即跑。

---

## <div align="center">📖 文档与实验报告</div>

<details open>
<summary><b>项目总纲与 6 位成员执行手册（<code>docs/</code>）</b></summary>

| 文档 | 内容说明 |
| :--- | :--- |
| [00_项目整体需求与架构设计总纲_极简7天并行版.md](docs/00_项目整体需求与架构设计总纲_极简7天并行版.md) | 总体需求、接口契约、分支协作规范与验收口径 |
| [01_成员1_电梯入梯违停检测与项目统筹_执行手册.md](docs/01_成员1_电梯入梯违停检测与项目统筹_执行手册.md) | 场景 A 数据清洗、`A1 vs A2` 增强对照与项目统筹 |
| [02_成员2_骑行头盔小目标检测与高分辨率对照_执行手册.md](docs/02_成员2_骑行头盔小目标检测与高分辨率对照_执行手册.md) | 场景 C 小目标检测、`640 vs 960` 高分辨率实验 |
| [03_成员3_明火烟雾消防检测与负样本抑误报_执行手册.md](docs/03_成员3_明火烟雾消防检测与负样本抑误报_执行手册.md) | 场景 B D-Fire 负样本混训与色相保护策略 |
| [04_成员4_二级误报复核分类与零样本双载判定_执行手册.md](docs/04_成员4_二级误报复核分类与零样本双载判定_执行手册.md) | `verify_roi()` 二级复核、`count_riders()` 零样本双载 |
| [05_成员5_多代YOLO横向评测与ONNX加速测速_执行手册.md](docs/05_成员5_多代YOLO横向评测与ONNX加速测速_执行手册.md) | 5 代 YOLO 同口径横评、ONNX 导出与帕累托图 |
| [06_成员6_夜间暗光专版训练与Flask_Gradio部署_执行手册.md](docs/06_成员6_夜间暗光专版训练与Flask_Gradio部署_执行手册.md) | 夜间暗光专版、Flask API、独立前端与 Gradio 部署 |

</details>

<details>
<summary><b>各模块实测报告与演示素材清单</b></summary>

- **场景 A（电梯入梯）**：[A1_A2_experiment_report.md](members/m1_elevator/report/A1_A2_experiment_report.md)
- **场景 C（骑行头盔）**：[C2_experiment_report.md](members/m2_helmet/report/C2_experiment_report.md)
- **场景 B（明火烟雾）**：[项目汇报.md](members/m3_fire/report/项目汇报.md) · [m3_fire/README.md](members/m3_fire/README.md)
- **二级复核与双载**：[M4_report.md](members/m4_verify/report/M4_report.md) · [experiment_table.md](members/m4_verify/report/experiment_table.md)
- **多代横评与 ONNX**：[benchmark_table.md](members/m5_bench/report/benchmark_table.md) · [benchmark_report.md](members/m5_bench/report/benchmark_report.md)
- **夜间专版与部署**：[N1_N2_night_report.md](members/m6_deploy/report/N1_N2_night_report.md)
- **演示图与视频指南**：[test_imgs/README.md](test_imgs/README.md)

</details>

---

## <div align="center">🚀 快速开始</div>

<details open>
<summary><b>安装环境（Install）</b></summary>

克隆仓库并准备 **Python >= 3.11** 与 **PyTorch GPU** 环境（二选一）：

```bash
git clone https://gitee.com/my531654994/ridesense.git
cd ridesense
```

**方式 A：本地 NVIDIA GPU（Windows / Linux，推荐 Conda）**

```bash
# 1. 按本机 nvidia-smi 支持的 CUDA 版本先安装 GPU 版 PyTorch（以 cu124 为例）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. 安装项目统一依赖（避免 pip 自动覆盖成 CPU 版 torch）
pip install -r requirements.txt

# 3. 校验 CUDA 与显卡型号
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

**方式 B：百度飞桨 AI Studio（Tesla V100，请选择 PyTorch GPU 镜像）**

```bash
pip install -r requirements.txt

# Tesla V100 (Volta sm_70) 运行 YOLO12s 时需禁用 FlashAttention-2，回退 SDPA
export TORCH_BACKENDS_CUDA_ENABLE_FLASH_SDP=0
export ULTRALYTICS_FLASH_ATTN=0
```

</details>

<details open>
<summary><b>一键启动监测控制台与局域网访问（Launch WebUI &amp; LAN Server）</b></summary>

```powershell
# 默认 auto 模式：weights/ 下 4 个场景权重齐全时自动加载真实模型，缺失时回退 Mock 模式
python server.py
# （兼容原入口：python members/m6_deploy/server.py）
```

启动后服务默认监听 **`0.0.0.0:5000`（HTTP）** 并在后台自动启动 **`0.0.0.0:5443`（HTTPS）**，自动打印本机与局域网访问地址，允许私网段（`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`、IPv6 `fc00::/7` / `fe80::/10`）设备直接打开浏览器访问监测控制台。

- **局域网调用摄像头（HTTPS 自签名）**：现代浏览器仅允许在 `localhost` 或 **HTTPS** 下调用 `getUserMedia` 实时摄像头。`server.py` 启动时会自动通过 OpenSSL 生成包含本机局域网 IP SAN 的自签名证书（保存于已忽略的 `certs/`）：
  - 其他设备直接访问 **`https://<本机局域网IP>:5443`**（若从 `:5000` 打开，切到「摄像头」后点击 **「切换 HTTPS 开镜头」** 即可一键跳转）；
  - 首次打开浏览器提示隐私警告时，点 **「高级 → 继续前往」** 一次即可正常授权摄像头；也可直接点击 **「拍照检测」** 拉起手机/平板原生相机（HTTP 下也可用）；
  - 可选环境变量：`RIDESENSE_HTTPS=0`（关闭 HTTPS）、`RIDESENSE_HTTPS_PORT=5443`、`RIDESENSE_SSL_CERT` / `RIDESENSE_SSL_KEY`（指定已有证书）。若局域网其他设备打不开 `5443`，请用管理员 PowerShell 放行入站端口：

```powershell
New-NetFirewallRule -DisplayName "RideSense HTTPS 5443" -Direction Inbound -Protocol TCP -LocalPort 5443 -Action Allow
```

- **收紧访问范围**（可选，仅允许本机或指定 IP）：

```powershell
$env:RIDESENSE_MODE = "real"
$env:RIDESENSE_HOST = "127.0.0.1"
$env:RIDESENSE_ALLOWED_CLIENTS = "127.0.0.1,::1,192.168.1.25"
$env:RIDESENSE_CORS_ORIGINS = "http://192.168.1.25:8080"
python server.py
```

- **前后端分离运行**（可选）：

```bash
python -m http.server 8080 -d frontend
# 远端后端地址：http://127.0.0.1:8080/?api=http://<后端IP>:5000
# 也可直接双击 frontend/index.html 点击右上角「离线样例」免后端预览界面
```

- **Gradio 调试前端**（可选，端口 `7860`，纯 HTTP 调 Flask）：

```bash
python members/m6_deploy/webui.py
```

</details>

<details>
<summary><b>REST API 推理调用示例（Inference）</b></summary>

**`curl` 单图推理（夜间增强 + 增强图回传）**：

```bash
curl -X POST "http://127.0.0.1:5000/api/detect" \
  -F "file=@test_imgs/demo_night_ab_01.jpg" \
  -F "scene=night" \
  -F "conf=0.35" \
  -F "verify=false" \
  -F "return_image=true" \
  -F "return_enhanced=true"
```

**Python `requests` 单图与视频推理**：

```python
import requests

BASE = "http://127.0.0.1:5000"

# 1. 明火烟雾检测 + 二级分类复核（P0）
with open("test_imgs/demo_fire_smoke.jpg", "rb") as f:
    r = requests.post(
        f"{BASE}/api/detect",
        files={"file": f},
        data={"scene": "fire", "conf": "0.35", "verify": "true"},
        timeout=30,
    )
print(r.json()["alerts"])

# 2. 电梯入梯视频逐帧检测（返回可直接在浏览器播放的 H.264 视频 URL）
with open("demo_videos/demo_elevator.mp4", "rb") as f:
    rv = requests.post(
        f"{BASE}/api/detect/video",
        files={"file": f},
        data={"scene": "elevator", "conf": "0.35", "verify": "false"},
        timeout=120,
    )
print(rv.json()["output_video_url"], "avg_fps:", rv.json()["avg_fps"])
```

</details>

---

## <div align="center">📊 模型库与性能基准</div>

以下权重均已就绪于 [`weights/`](weights/) 目录（单个文件 `< 20 MB`，**克隆即可运行**），指标均来自独立 `test` / `test_night` 实测（硬件：NVIDIA RTX 3060 Laptop GPU 6 GB，除表注外）：

| 权重文件 | 场景 / 用途 | `imgsz` | 体积 | 核心实测指标 | 关键工程特性 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| [`scene_a_best.pt`](weights/scene_a_best.pt) | 电梯入梯违停（`A2_aug`, 100 ep） | `640` | `19.38 MB` | `mAP@0.5` **`92.38%`** · `ebike P` **`98.4%`** · `9.2 ms` | `bicycle → ebike` 误报 **`0`**；逆光 `mAP@0.5` 维持 `92.03%` |
| [`scene_night_best.pt`](weights/scene_night_best.pt) | 夜间低照度专版（`N2_night_v2`, 35 ep） | `640` | `19.37 MB` | `test_night mAP@0.5` **`89.87%`** · `ebike` 均值置信 **`0.8194`** | 配合 Adaptive Gamma + CLAHE，比普通版 **`+10.36% mAP@0.5`** |
| [`scene_b_best.pt`](weights/scene_b_best.pt) | 明火烟雾消防（`B2_v3_s`, 75 ep） | `640` | `19.35 MB` | 框级 `mAP@0.5` **`77.46%`** · 事件级召回 **`fire 90.43% / smoke 90.85%`**（`@0.35`） | 5 分片 D-Fire 无泄漏重训 + `19.5%` 负样本；80 张纯负样本 **`3/80`** → `+verify_roi` **`1/80 (1.2%)`** |
| [`scene_c_best.pt`](weights/scene_c_best.pt) | 骑行头盔全天候小目标（`C4_allweather_plus`） | `960` | `19.38 MB` | 白天 `mAP@0.5` **`88.32%`** · `no_helmet AP50` **`77.28%`** · 夜间+增强 **`85.17%`**（`+11.73%` vs 旧暗图） | 自动低照度增强（`L<85`）+ 空间关联过滤 + 消融实证（`s@960 > m@640 > s@640`）；ONNX FP16 `51.5 FPS` |
| [`stage2_cls_best.pt`](weights/stage2_cls_best.pt) | 明火二级误报复核（`yolo26n-cls`） | `224` | `3.04 MB` | `Top-1 Acc` **`94.38%`** · `20.48 ms` | 拦截晚霞、车灯、红霓虹等疑似火焰误报 |
| [`yolo26n-pose.pt`](weights/yolo26n-pose.pt) | 零样本双载判定（关键点骨架） | `640` | `7.51 MB` | 零训练开箱即用 | 统计车框内有效骑乘人体关键点，`≥2` 人触发 **P2** `double_riding` |
| [`bench_v26n_fp16.onnx`](weights/bench_v26n_fp16.onnx) | ONNX FP16 轻量边缘交付权重（`640px`） | `640` | `4.76 MB` | **`139.4 FPS`**（`7.17 ms` · `1.50×` 加速） | RTX 3060 `CUDAExecutionProvider` 实测；极低算力边缘端首选 |

> **指标口径说明**：场景 B 区分框级（`mAP@0.5 = 77.46%`、`fire R = 67.32%`）与告警级事件召回（`conf=0.35`：`fire 90.43%`、`smoke 90.85%`），并剔除了旧数据集中混入的 `23` 张泄漏负样本，确保 `80` 张纯负样本实测可信；场景 C 生产权重在未删极小头的完整 191 张道路监控测试集上达到 **`88.32%`**（清晰头部 `scene_c_v2` 消融集 `C2_s_960_allweather` 达 `90.91%`），`no_helmet` 事件级图召回 `@0.25 = 84.88%`。详见对应成员实验报告。

### 夜间低照度组合方案 A/B 对照（`test_night`，160 张 / 203 目标）

<div align="center">
  <img src="members/m6_deploy/report/cmp_night_vs_day_01.jpg" width="90%" alt="普通版原始暗图与夜间增强专版检测效果对比">
  <p><sub>左：普通版 <code>scene_a_best.pt</code> 原始暗图（漏检 <code>det=0</code>）　｜　右：<code>scene_night_best.pt</code> + Adaptive Gamma &amp; CLAHE（检出 <code>2</code> 辆 <code>ebike</code>，最高置信 <code>0.77</code>）</sub></p>
</div>

| 评测方案 | `mAP@0.5` | `mAP@0.5:0.95` | `ebike AP@0.5` | `ebike Recall` | `ebike` 平均置信度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **(A) 普通版 `scene_a_best`（原图）** | `0.7951` | `0.5508` | `0.7753` | `0.7361` | `0.7785` |
| **(B) 旧夜间版（原图）** | `0.9007` | `0.6708` | `0.8823` | `0.7741` | `0.7883` |
| **(C) 新 `N2_night_v2` + 自适应对比度增强** | **`0.8987`** | **`0.6821`** | **`0.9080`** | **`0.8681`** | **`0.8194`** |

### 骑行头盔夜间全天候增强（`scene_c` `test_night_enh`，191 张 / 1,315 目标）

<div align="center">
  <img src="members/m2_helmet/report/cmp_riding_night.jpg" width="90%" alt="头盔检测旧版暗图与新版全天候自动增强对比">
  <p><sub>左：<code>C3_allweather_s960</code> 原始暗图（检出 <code>det=8</code>）　｜　右：现役 <code>C4_allweather_plus</code> + 自动低照度增强（检出 <code>det=10</code>，含远景骑行者）</sub></p>
</div>

---

## <div align="center">🧠 核心机制</div>

<details>
<summary><b>二级误报复核与空间关联过滤（Stage-2 Verification）</b></summary>

当请求携带 `verify=true` 时，Flask 后端按场景自动联动 [`members/m4_verify/verify.py`](members/m4_verify/verify.py)（权重仅从本地 `weights/` 延迟加载，缺失时返回 `503`）：

1. **消防明火二级复核（`fire` → `verify_roi`）**：对一级 `fire` / `smoke` 检测框外扩 **`25%`** 上下文裁剪 ROI，交由 `stage2_cls_best.pt` 复核真假火情，拦截晚霞、红色尾灯与蒸汽干扰。
2. **双载违规零样本判定（`elevator` / `night` → `count_riders`）**：对 `ebike` 目标框调用 `yolo26n-pose.pt` 识别骨架关键点，人数 **`≥ 2`** 追加 **P2** `double_riding` 告警。
3. **「有车才判头盔」空间关联过滤（`riding` → `filter_riding_no_helmet`）**：复用 `scene_c` 的内部 `two_wheeler` 类与 `scene_a` 车框，向上外扩 **`0.85 × 车高`**（左右 `0.15 × 车宽`、向下 `0.05 × 车高`）构成有效骑行区，仅保留中心点落在骑行区内的 `no_helmet` 框，过滤步行路人；`two_wheeler` 不泄漏至 API 输出。

<div align="center">
  <img src="members/m4_verify/report/screenshots/sunset_rejected.jpg" width="46%" alt="晚霞误报拦截示例">
  &nbsp;
  <img src="members/m4_verify/report/screenshots/double_ride.jpg" width="46%" alt="双载判定示例">
  <p><sub>左：<code>verify_roi()</code> 拦截晚霞强红光误报　｜　右：<code>count_riders()</code> 零样本双载判定触发 P2 告警</sub></p>
</div>

</details>

<details>
<summary><b>五代 YOLO 公平横评与帕累托前沿（<code>members/m5_bench</code> · RTX 3060 <code>640px</code>）</b></summary>

<div align="center">
  <img src="members/m5_bench/report/ppt_model_selection.png" width="96%" alt="五代 YOLO 帕累托前沿与 YOLO26n vs YOLO26s 分级选型依据">
</div>

同条件实测（RTX 3060 Laptop 6 GB · `datasets/scene_a` `1,280 / 160 / 160` · `imgsz=640` · `30 epochs` · `batch=12` · `seed=42` · ONNX FP16 `CUDAExecutionProvider`）：

| 模型 | Params (M) | `mAP@0.5` | `mAP@0.5:0.95` | `Precision` | ONNX FP16 (ms) | ONNX FP16 FPS | 加速比 | 帕累托前沿 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolov5su` (`V5s`) | `9.12` | `92.47%` | `68.89%` | `92.08%` | **`6.41`** | **`156.0`** | `1.35×` | ★ 最快 |
| `yolov10s` (`V10s`) | `8.07` | `89.78%` | `67.49%` | `90.79%` | `7.62` | `131.3` | `1.25×` | 被支配 |
| `yolo12s` (`V12s`) | `9.25` | `88.32%` | `66.14%` | `91.61%` | `9.16` | `109.1` | `1.35×` | 被支配 |
| **`yolo26n` (`V26n`)** | **`2.53`** | **`93.52%`** | **`72.82%`** | `92.84%` | `7.17` | `139.4` | **`1.50×`** | ★ 最准 |
| **`yolo26s` (`V26s`)** | `9.95` | `91.81%` | `71.04%` | **`94.07%`** | `8.15` | `122.7` | `1.33×` | 主力推荐 |

全组 4 个生产交付权重（`YOLO26s`）GPU FP16 ONNX 实测（RTX 3060 Laptop 6 GB，`CUDAExecutionProvider`）：**`elevator` `106.5 FPS`** · **`night` `81.8 FPS`** · **`fire` `81.5 FPS`** · **`riding (960px)` `51.5 FPS`**，全部显著超过 `30 FPS` 实时线。完整报告与图表见 [benchmark_report.md](members/m5_bench/report/benchmark_report.md) 与 [benchmark_table.md](members/m5_bench/report/benchmark_table.md)。

</details>

---

## <div align="center">📦 公开数据集与获取地址</div>

**远端仓库不存放原始数据集与训练中间产物**（已由 `.gitignore` 排除 `datasets/`、`results/`、`runs/`）。克隆仓库后可直接使用 [`weights/`](weights/) 下 `< 20 MB` 的交付权重运行推理；如需从零重新训练，请按以下公开地址获取数据集并运行对应脚本重建：

| 适用场景 / 模块 | 公开数据源地址 | 本地构建 / 切分脚本 |
| :--- | :--- | :--- |
| **场景 A（电梯入梯）**<br>场景 Night / M5 五代横评 | Ultralytics Platform [`kingfisher-panther/electric-bicycle-entering-elevator`](https://platform.ultralytics.com/kingfisher-panther/datasets/electric-bicycle-entering-elevator)（CC-BY-4.0） | `python members/m1_elevator/download_scene_a.py` → `python members/m1_elevator/prepare_scene_a.py`；夜间集：`python members/m6_deploy/make_night.py` |
| **场景 B（明火烟雾消防）**<br>M4 二级复核 ROI | D-Fire Parquet：HuggingFace [`badsaarow/d-fire`](https://huggingface.co/datasets/badsaarow/d-fire)（国内镜像 [`hf-mirror.com/datasets/badsaarow/d-fire`](https://hf-mirror.com/datasets/badsaarow/d-fire)，取 `train-00004~00008-of-00009.parquet`）；原源 Kaggle [`sayedgamal99/smoke-fire-detection-yolo`](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo) / GitHub [`gaiasd/DFireDataset`](https://github.com/gaiasd/DFireDataset) | `python members/m3_fire/prepare_scene_b_v3.py`；二级复核 ROI 裁剪：`python members/m4_verify/crop_roi_init.py` |
| **场景 C（骑行头盔全天候）** | 基础集 `helmetdataset`（`helmet / without_helmet / two_wheeler` 三类 2,000 张 VOC/YOLO 公开集，可在 [Roboflow Universe](https://universe.roboflow.com/) / [Kaggle](https://www.kaggle.com/) 获取）+ 近景清晰骑行者补强 HuggingFace [`DeBoniz/helmet-detection-dataset`](https://huggingface.co/datasets/DeBoniz/helmet-detection-dataset)（国内镜像 [`hf-mirror.com/datasets/DeBoniz/helmet-detection-dataset`](https://hf-mirror.com/datasets/DeBoniz/helmet-detection-dataset)） | VOC 转 YOLO [`members/m2_helmet/dataYOLO.py`](members/m2_helmet/dataYOLO.py) / 切分 [`members/m2_helmet/prepare_scene_c.py`](members/m2_helmet/prepare_scene_c.py)；夜间合成复用 `members/m6_deploy/make_night.py` |

---

## <div align="center">🔌 统一接口与 4 场景标签契约</div>

**默认服务地址**：`http://127.0.0.1:5000`（局域网访问请替换为启动日志打印的本机局域网 IP）。

| 路由 | 方法 | 核心入参 | 说明 |
| :--- | :---: | :--- | :--- |
| `/` | `GET` | 无 | 托管 `frontend/index.html` 监测控制台（并由 `/css/*`、`/js/*` 提供静态资源） |
| `/api/health` | `GET` | 无 | 返回 `mock_mode`、`https_port`、`verify_enabled`、`verify_capabilities` 与各场景权重状态 |
| `/api/detect` | `POST` | `file`（或 JSON `image_base64`）, `scene`, `conf`, `verify`, `return_image`, `return_enhanced` | 单图推理，返回统一 `detections[]` 与 `alerts[]` |
| `/api/detect/video` | `POST` | `file` (MP4), `scene`, `conf`, `verify` | 视频逐帧推理并返回 H.264 `output_video_url` 与 `avg_fps`（默认保留 24 h） |
| `/api/videos/<filename>` | `GET` | 文件名 | 流式返回 `demo_videos/` 下生成的分析视频供浏览器原生播放 |

| 场景名 (`scene`) | 挂载权重 | 类别映射 (`id -> name / level`) | 默认 `imgsz` | 附加能力 |
| :---: | :--- | :--- | :---: | :--- |
| `elevator` | `weights/scene_a_best.pt` | `0: ebike (P1)` / `1: bicycle (INFO)` | `640` | `verify=true` 触发 `count_riders` 双载判定 |
| `night` | `weights/scene_night_best.pt` | `0: ebike (P1)` / `1: bicycle (INFO)` | `640` | 自动对比度增强；`return_enhanced=true` 回传增强图；支持双载判定 |
| `fire` | `weights/scene_b_best.pt` | `0: fire (P0)` / `1: smoke (P0)` | `640` | `verify=true` 触发 `verify_roi` 二级复核（外扩 `25%`） |
| `riding` | `weights/scene_c_best.pt` | `0: helmet (INFO)` / `1: no_helmet (P2)` | `960` | 全天候白天+夜间；低照度（`L<85`）自动对比度增强并切用夜间辅助车框；`verify=true` 触发 `0.85 × 车高` 空间关联过滤 |

> **运行模式与安全边界**：`RIDESENSE_MODE=auto|real|mock`（默认 `auto`）；`conf` 严格校验在 `0.10 ~ 0.90`（`python -O` 下亦生效）；复核权重仅读本地 `weights/`，缺失时 `verify=true` 返回 `503`；未获准客户端返回 `403`。

<details>
<summary><b><code>POST /api/detect</code> 返回 JSON 示例</b></summary>

```json
{
  "code": 200,
  "message": "success",
  "mock_mode": false,
  "scene": "riding",
  "model_file": "weights/scene_c_best.pt",
  "imgsz": 960,
  "inference_ms": 22.4,
  "fps_estimate": 44.6,
  "detections": [
    {
      "class_id": 1,
      "class_name": "no_helmet",
      "confidence": 0.745,
      "bbox_xyxy": [128.2, 407.9, 180.5, 468.4],
      "level": "P2",
      "verified": true,
      "on_vehicle": true,
      "vehicle_bbox": [98.0, 442.1, 214.5, 578.0]
    }
  ],
  "alerts": [
    {
      "level": "P2",
      "type": "no_helmet_detected",
      "confidence": 0.745,
      "description": "检测到骑行者未佩戴安全头盔（已关联两轮车骑行区）"
    }
  ]
}
```

</details>

---

## <div align="center">🎬 演示素材一览</div>

配套浏览器原生可播的 H.264（`avc1`）演示视频位于 [`demo_videos/`](demo_videos/)（`1280×720`、`15 FPS`），精选静态演示图（含电梯入梯实拍、暗光 A/B、晚霞对抗与路人过滤）清单见 [test_imgs/README.md](test_imgs/README.md)：

| 视频文件 | 推荐场景 | 二级复核 | 内容看点 |
| :--- | :---: | :---: | :--- |
| [`demo_elevator.mp4`](demo_videos/demo_elevator.mp4) | `elevator` | 关闭 | 5 段真实电梯轿厢监控画面（`3栋右电梯` / `89号楼电梯2` / `88号楼电梯2` / `2栋1单元电梯左`），含电动车推门入梯与普通自行车对照（`150` 帧 / `10.0 s`） |
| [`demo_night.mp4`](demo_videos/demo_night.mp4) | `night` | 关闭 | 4 段低照度暗光画面；分析后输出视频自动带 Adaptive Gamma + CLAHE 增强 |
| [`demo_fire.mp4`](demo_videos/demo_fire.mp4) | `fire` | **开启** | 4 段明火 + 浓烟画面，带 `verify_roi` 二级复核确认与 **P0** 告警 |
| [`demo_riding.mp4`](demo_videos/demo_riding.mp4) | `riding` | **开启** | 4 段道路头盔/路人混合画面，带两轮车空间关联过滤与 **P2** 告警 |

---

## <div align="center">👥 并行分工与仓库结构</div>

每位成员仅修改自己的 `members/mX_*/` 工作目录与对应 `weights/` 交付权重，合并到 `main` 零冲突：

| 成员 | Gitee 分支 | 专属目录 | 交付权重 | 核心职责 |
| :---: | :--- | :--- | :--- | :--- |
| **成员 1** | `feat/m1-elevator` | `members/m1_elevator/` | `weights/scene_a_best.pt` | 项目统筹 & 电梯入梯违停（`A1` vs `A2`） |
| **成员 2** | `feat/m2-helmet` | `members/m2_helmet/` | `weights/scene_c_best.pt` | 骑行头盔小目标检测（`s@640` vs `s@960`） |
| **成员 3** | `feat/m3-fire` | `members/m3_fire/` | `weights/scene_b_best.pt` | 明火烟雾检测（负样本混训 + 色相保护） |
| **成员 4** | `feat/m4-verify` | `members/m4_verify/` | `stage2_cls_best.pt` + `yolo26n-pose.pt` | 二级误报复核 & 零样本双载判定 & 空间关联过滤 |
| **成员 5** | `feat/m5-bench` | `members/m5_bench/` | `bench_v26n_fp16.onnx` | 5 代 YOLO 横评、ONNX 加速测速与帕累托图 |
| **成员 6** | `feat/m6-deploy` | `members/m6_deploy/` | `weights/scene_night_best.pt` | 夜间暗光专版、自适应增强、Flask API & 前端集成 |

<details>
<summary><b>展开查看完整仓库目录树</b></summary>

```text
ridesense/
├── README.md                       # 本项目首页说明
├── LICENSE                         # MIT 开源协议
├── server.py                       # 根目录一键启动入口（委托 members/m6_deploy/server.py）
├── requirements.txt                # 全组统一依赖
├── .gitignore                      # 忽略 datasets/、results/、runs/、certs/、last.pt、临时视频等
├── docs/                           # 7 份项目总纲与个人执行手册 + README 展示资源
│   └── assets/ridesense_hero.jpg
├── frontend/                       # 独立监测控制台前端（支持离线样例与 ?api= 远端连接）
│   ├── index.html
│   ├── css/dashboard.css
│   └── js/app.js
├── members/
│   ├── m1_elevator/                # 成员 1：电梯入梯违停（场景 A）
│   ├── m2_helmet/                  # 成员 2：骑行头盔小目标（场景 C）
│   ├── m3_fire/                    # 成员 3：明火烟雾消防（场景 B）
│   ├── m4_verify/                  # 成员 4：verify_roi / count_riders / filter_riding_no_helmet
│   ├── m5_bench/                   # 成员 5：5 代横评与 ONNX 批量导出测速
│   └── m6_deploy/                  # 成员 6：night_enhance.py / make_night.py / server.py / webui.py
├── weights/                        # 全部生产交付权重（单个 < 20 MB，随 Git 管理）
├── demo_videos/                    # 4 段 H.264 演示视频（运行时 out_* 已忽略）
├── test_imgs/                      # 精选静态演示图与使用说明
└── datasets/                       # 本地数据集目录（.gitignore 已忽略，严禁推送）
```

</details>

---

## <div align="center">💻 实测环境与开源协议</div>

| 组件 | 实测配置 |
| :--- | :--- |
| **本地训练 / 联调 GPU** | NVIDIA GeForce RTX 3060 Laptop GPU（6 GB VRAM） |
| **云端推荐算力** | 百度飞桨 AI Studio Tesla V100（16 / 32 GB，`sm_70`） |
| **软件栈** | Python `3.11.18` · PyTorch `2.16.0+cu134` · Ultralytics `8.4.253` · Flask `3.1.3` · `onnxruntime-gpu 1.32.0` |
| **开源数据集致谢** | [`kingfisher-panther/electric-bicycle-entering-elevator`](https://platform.ultralytics.com/kingfisher-panther/datasets/electric-bicycle-entering-elevator)（CC-BY-4.0）· D-Fire（[`badsaarow/d-fire`](https://huggingface.co/datasets/badsaarow/d-fire) / [`sayedgamal99/smoke-fire-detection-yolo`](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo) / [`gaiasd/DFireDataset`](https://github.com/gaiasd/DFireDataset)）· `helmetdataset` · [`DeBoniz/helmet-detection-dataset`](https://huggingface.co/datasets/DeBoniz/helmet-detection-dataset) |
| **核心依赖致谢** | [Ultralytics](https://github.com/ultralytics/ultralytics) · [PyTorch](https://pytorch.org/) · [Flask](https://flask.palletsprojects.com/) · [OpenCV](https://opencv.org/) · [ONNX Runtime](https://onnxruntime.ai/) |

本项目基于 **[MIT License](LICENSE)** 开源。如果 RideSense 对你的课程设计或项目部署有帮助，欢迎点亮右上角 **Star ⭐**！
