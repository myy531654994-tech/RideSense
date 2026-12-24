# 驭见（RideSense）— 电动自行车全场景安全智能监测系统（极简 7 天 6 人并行版）

> **核心策略**：零改 YOLO 底层源码 + 100% 现成 YOLO 格式公开数据集 + Mock 占位解耦 + 独立监测控制台前端（`frontend/`）与可选 Gradio 均通过 HTTP 调用 Flask RESTful API（单份显存加载）。  
> **算力环境**：本地 NVIDIA GPU（有独显优先）或百度飞桨 AI Studio **Tesla V100（16GB / 32GB，Volta 架构 `sm_70`）**

---

## 一、仓库目录结构

```text
ridesense/                          # 仓库根目录
├── README.md                       # 项目说明与一键启动命令
├── requirements.txt                # 全组统一依赖
├── .gitignore                      # 忽略 datasets/、results/、runs/、last.pt 等大文件
├── docs/                           # 全套 7 份项目总纲与个人执行手册
│   ├── 00_项目整体需求与架构设计总纲_极简7天并行版.md
│   ├── 01_成员1_电梯入梯违停检测与项目统筹_执行手册.md
│   ├── 02_成员2_骑行头盔小目标检测与高分辨率对照_执行手册.md
│   ├── 03_成员3_明火烟雾消防检测与负样本抑误报_执行手册.md
│   ├── 04_成员4_二级误报复核分类与零样本双载判定_执行手册.md
│   ├── 05_成员5_多代YOLO横向评测与ONNX加速测速_执行手册.md
│   └── 06_成员6_夜间暗光专版训练与Flask_Gradio部署_执行手册.md
├── frontend/                       # 独立监测控制台前端（零依赖/可脱离 Flask 单独运行）
│   ├── index.html                  # 主页面（支持双击加载离线样例预览）
│   ├── css/
│   │   └── dashboard.css           # 浅色工业视觉监测工作台样式
│   └── js/
│       └── app.js                  # 交互逻辑（自动适配同源 :5000 与 ?api= 独立部署）
├── members/
│   ├── __init__.py
│   ├── m1_elevator/                # 成员 1（feat/m1-elevator）
│   │   ├── scene_a.yaml
│   │   ├── prepare_scene_a.py
│   │   ├── compare_a1_a2.py
│   │   └── report/
│   ├── m2_helmet/                  # 成员 2（feat/m2-helmet）
│   │   ├── scene_c.yaml
│   │   ├── prepare_scene_c.py
│   │   ├── compare_small_target.py
│   │   └── report/
│   ├── m3_fire/                    # 成员 3（feat/m3-fire）
│   │   ├── scene_b_noneg.yaml
│   │   ├── scene_b_neg.yaml
│   │   ├── prepare_scene_b.py
│   │   ├── eval_false_positive.py
│   │   └── report/
│   ├── m4_verify/                  # 成员 4（feat/m4-verify）
│   │   ├── __init__.py
│   │   ├── verify.py               # 契约函数: verify_roi(), count_riders()（延迟加载）
│   │   ├── crop_roi_init.py
│   │   └── report/
│   ├── m5_bench/                   # 成员 5（feat/m5-bench）
│   │   ├── bench_data.yaml
│   │   ├── train_v12.py            # V100 Volta 架构禁用 FlashAttention 回退 SDPA
│   │   ├── export_and_bench.py
│   │   ├── plot_pareto.py
│   │   ├── bench_flask_api.py
│   │   └── report/
│   └── m6_deploy/                  # 成员 6（feat/m6-deploy）
│       ├── scene_night_n1.yaml
│       ├── scene_night_n2.yaml
│       ├── scene_night_real.yaml   # 独立真实夜间测试集
│       ├── make_night.py
│       ├── server.py               # Flask RESTful JSON 服务（同时托管 frontend/，:5000）
│       ├── webui.py                # Gradio 交互前端（可选，:7860）
│       └── report/
├── weights/                        # 各成员最终最优权重（均 < 100MB，随 Git 管理）
├── datasets/                       # ★ 本地数据集目录（已在 .gitignore 中忽略，严禁推送）
└── demo_videos/                    # 演示用短视频（运行时临时 in_*/out_* 已忽略）
```

---

## 二、6 人并行分支与交付物分工

每位成员只改自己的 `members/mX_*/` 文件夹 + 自己的 1 个根目录 `weights/` 交付权重，合并到 `main` 时零代码冲突：

| 成员 | Gitee 分支名 | 专属工作目录 | `weights/` 交付权重 | 核心实验 / 职责 |
| :---: | :--- | :--- | :--- | :--- |
| **成员 1** | `feat/m1-elevator` | `members/m1_elevator/` | `weights/scene_a_best.pt` | 组长统筹 & 电梯入梯违停检测（`A1` vs `A2` 增强对照） |
| **成员 2** | `feat/m2-helmet` | `members/m2_helmet/` | `weights/scene_c_best.pt` | 骑行头盔小目标检测（`C1 s@640` / `C2 s@960` / `C3 m@640`） |
| **成员 3** | `feat/m3-fire` | `members/m3_fire/` | `weights/scene_b_best.pt` | 明火烟雾消防检测（`B1` 无负样本 vs `B2` +20% 负样本保色相） |
| **成员 4** | `feat/m4-verify` | `members/m4_verify/` | `weights/stage2_cls_best.pt` + `weights/yolo26n-pose.pt` | 二级误报复核分类（`yolo26n/s-cls`）+ 零样本双载判定（`yolo26n-pose`） |
| **成员 5** | `feat/m5-bench` | `members/m5_bench/` | `weights/bench_v26n_fp16.onnx` | 5 代 YOLO 横评、FP16 ONNX 导出测速与帕累托图 |
| **成员 6** | `feat/m6-deploy` | `members/m6_deploy/` | `weights/scene_night_best.pt` | 夜间暗光专版（`N1` vs `N2`）+ Flask API、独立前端控制台（`frontend/`）与可选 Gradio 部署 |

---

## 三、快速开始

### 3.1 克隆仓库

```bash
git clone https://gitee.com/my531654994/ridesense.git
cd ridesense
```

### 3.2 安装环境（二选一）

**环境 A：百度飞桨 AI Studio（Tesla V100，务必选择 PyTorch GPU 镜像）**

```bash
# 镜像已预装 CUDA 版 torch，直接安装其余依赖即可
pip install -r requirements.txt

# 跑 YOLO12s 时必须设置（Tesla V100 Volta sm_70 不支持 FlashAttention-2，回退 SDPA）
export TORCH_BACKENDS_CUDA_ENABLE_FLASH_SDP=0
export ULTRALYTICS_FLASH_ATTN=0
```

**环境 B：本地有 NVIDIA GPU（Windows / Linux）**

```bash
# 1. 先按本机 nvidia-smi 支持的 CUDA 版本安装 GPU 版 PyTorch（如 cu121 / cu124）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. 再安装其余依赖（避免自动拉成 CPU 版 torch）
pip install -r requirements.txt

# 3. 校验 GPU 可用（必须输出 True 与显卡型号）
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

> **本地跑参 & 实验规范提示**
> - **显存适配**：6GB~8GB 显存（如 RTX 3060/4060 笔记本）可调小 `batch`（`640` 用 `8~16`，`960` 用 `4~8`），或直接使用 `batch=-1` 让 Ultralytics 自动适配。
> - **Windows 多进程**：如遇 DataLoader 多进程报错，将训练命令中的 `workers=4` 改为 `workers=0` 或 `2`。
> - **非 NVIDIA 显卡**：Mac（M 系列）/ AMD 独显 / 核显设备建议直接使用飞桨 V100。
> - **对照与测速口径**：每组对照实验（`A1/A2`、`B1/B2`、`C1/C2/C3`、`N1/N2`）须在同一张显卡上完成；成员 5 的 5 代 YOLO 横评与全组 FPS 测速须统一在同一块 GPU 上评测，并在实验表/PPT 中注明实测硬件型号。

### 3.3 启动服务

**方式一：一键启动（Flask 同时托管 `frontend/` 监测控制台，推荐）**

```powershell
# 离线 Mock 联调：不加载模型；接口明确返回 mock_mode=true。
$env:RIDESENSE_MODE = "mock"
# 真实推理时改成 $env:RIDESENSE_MODE = "real"；四个场景权重必须齐全。
# 启动后打开 http://127.0.0.1:5000 进入监测控制台。
python members/m6_deploy/server.py
```

服务默认只监听本机 `127.0.0.1`，API 仅接受本机请求。只有确实需要另一台电脑访问时，才显式开放局域网访问：设置 `RIDESENSE_HOST=0.0.0.0`，并把客户端 IP 加入 `RIDESENSE_ALLOWED_CLIENTS`、把前端页面来源加入 `RIDESENSE_CORS_ORIGINS`。CORS 只约束浏览器来源，客户端 IP 白名单负责拒绝未授权的 API 请求。

```powershell
$env:RIDESENSE_HOST = "0.0.0.0"
$env:RIDESENSE_ALLOWED_CLIENTS = "127.0.0.1,::1,192.168.1.25"
$env:RIDESENSE_CORS_ORIGINS = "http://192.168.1.25:8080"
python members/m6_deploy/server.py
```

**方式二：前后端完全分离运行**

```bash
# 另起静态服务托管独立 frontend/（访问 http://127.0.0.1:8080，默认跨域请求 :5000）
python -m http.server 8080 -d frontend
# 若后端在远端服务器，打开：http://127.0.0.1:8080/?api=http://<后端IP>:5000
# 仅预览界面时，也可直接双击 frontend/index.html 并点击右上角「离线样例」
```

**（可选）Gradio 调试前端**

```bash
python members/m6_deploy/webui.py   # 默认端口 7860，纯 HTTP 调 Flask
```

---

## 四、Flask 统一接口与 4 场景标签映射

**服务地址**：`http://127.0.0.1:5000`

| 路由 | 方法 | 核心入参 | 说明 |
| :--- | :---: | :--- | :--- |
| `/` | `GET` | 无 | 托管 `frontend/index.html` 监测控制台（并由 `/css/*`、`/js/*` 提供静态资源） |
| `/api/health` | `GET` | 无 | 健康检查，返回 `mock_mode`、`verify_enabled`、`verify_capabilities` 及各场景权重与后端类型；未获准客户端返回 `403` |
| `/api/detect` | `POST` | `file`（或 JSON `image_base64`）, `scene`, `conf`, `verify`, `return_image` | 单图推理，返回统一 `detections[]` 与 `alerts[]` |
| `/api/detect/video` | `POST` | `file` (MP4), `scene`, `conf`, `verify` | 视频逐帧推理并返回 `output_video_path`、`output_video_url` 与平均 FPS |
| `/api/videos/<filename>` | `GET` | 文件名 | 流式返回 `demo_videos/` 下生成的输出视频供浏览器播放 |

真实推理以 `RIDESENSE_MODE=real` 启动，要求四个场景权重全部存在；离线接口联调使用 `RIDESENSE_MODE=mock`，不加载模型并明确标记模拟结果。复核模型只从本地 `weights/` 读取，缺失时 `verify=true` 返回 `503`，不会自动下载。视频上传临时文件在请求结束时删除；成功输出默认保留 24 小时，并在后续视频请求时清理过期文件，可用 `RIDESENSE_VIDEO_RETENTION_HOURS` 调整。

| Flask 场景名 | 挂载权重 | 类别映射 (`id -> name / level`) | 默认 `imgsz` | 附加能力 |
| :---: | :--- | :--- | :---: | :--- |
| `elevator` | `weights/scene_a_best.pt` | `0: ebike (P1)` / `1: bicycle (INFO)` | `640` | `verify=true` 时触发 `count_riders` 双载判定 |
| `night` | `weights/scene_night_best.pt` | `0: ebike (P1)` / `1: bicycle (INFO)` | `640` | `verify=true` 时触发 `count_riders` 双载判定 |
| `fire` | `weights/scene_b_best.pt` | `0: fire (P0)` / `1: smoke (P0)` | `640` | `verify=true` 时触发 `verify_roi` 二级复核抑误报 |
| `riding` | `weights/scene_c_best.pt` | `0: helmet (INFO)` / `1: no_helmet (P2)` | `960` | 远景小目标高分辨率检测 |

---

## 五、项目文档索引（`docs/`）

1. [00_项目整体需求与架构设计总纲_极简7天并行版.md](docs/00_项目整体需求与架构设计总纲_极简7天并行版.md)
2. [01_成员1_电梯入梯违停检测与项目统筹_执行手册.md](docs/01_成员1_电梯入梯违停检测与项目统筹_执行手册.md)
3. [02_成员2_骑行头盔小目标检测与高分辨率对照_执行手册.md](docs/02_成员2_骑行头盔小目标检测与高分辨率对照_执行手册.md)
4. [03_成员3_明火烟雾消防检测与负样本抑误报_执行手册.md](docs/03_成员3_明火烟雾消防检测与负样本抑误报_执行手册.md)
5. [04_成员4_二级误报复核分类与零样本双载判定_执行手册.md](docs/04_成员4_二级误报复核分类与零样本双载判定_执行手册.md)
6. [05_成员5_多代YOLO横向评测与ONNX加速测速_执行手册.md](docs/05_成员5_多代YOLO横向评测与ONNX加速测速_执行手册.md)
7. [06_成员6_夜间暗光专版训练与Flask_Gradio部署_执行手册.md](docs/06_成员6_夜间暗光专版训练与Flask_Gradio部署_执行手册.md)
