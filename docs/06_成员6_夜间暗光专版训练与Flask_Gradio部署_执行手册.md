# 驭见（RideSense）· 成员 6 详细执行手册：夜间暗光专版训练与 Flask + 独立控制台部署（极简 7 天零阻塞版）

> **你的角色**：夜间低照度专版模型训练负责人 + `Flask (JSON API)`、独立 Web 监测控制台（`frontend/`）与可选 `Gradio (WebUI)` 系统总集成及答辩演示负责人  
> **核心理念**：**Day 1 立刻独立开工，完全不用等任何人！**  
> - **训练解耦**：自己下 ~800~1,000 张电动车图 + 脚本生成暗光图，直接从官方 `yolo26s.pt` 起步跑 `N1 vs N2`；  
> - **部署解耦**：`server.py` 通过 `RIDESENSE_MODE=mock|real` 切换模式，Mock 不加载模型，真实模式要求四个场景权重齐全；独立前端保留明确标记的离线样例。
> **最终交货**：`weights/scene_night_best.pt` + `frontend/` + `server.py` + 可选 `webui.py` + N1/N2 夜间对比图 + 3 段 1080P 离线演示视频兜底。

---

## 一、定位、零等待说明与 7 天个人节奏

### 1.1 量化验收目标
| 维度 | 指标项 | 达标建议线 |
| :--- | :--- | :--- |
| **模型训练** | `N2（+30% 暗光图）` vs `N1（纯亮图）` 在夜间测试集 `mAP@0.5` | **明显正提升（一般 `+5% ~ +15%`）** |
| **Flask API** | `/api/health` 与 `/api/detect` 响应符合标准 JSON | `curl` 实测 200 OK，单图耗时正常 |
| **独立 Web 控制台 (`frontend/`)** | 图片/视频/摄像头切换 4 场景流畅演示（支持离线样例） | 浏览器直开 `:5000` 或独立 `:8080` 均可运行 |
| **可选 Gradio WebUI** | 图片 + 视频双 Tab 切换 4 场景调试 | 1080P 演示视频无报错、显示真实 FPS |

### 1.2 个人 7 天节奏表
| 天数 | 今日任务 | 当天产出 |
| :---: | :--- | :--- |
| **Day 1** | 搭 GPU 环境 + 下 ~800~1,000 张电动车图 + 用 **`RIDESENSE_MODE=mock` 跑通 `server.py` 与 `frontend/`!** | 控制台 Demo 跑通截图 |
| **Day 2** | 跑 `make_night.py` 生成暗光训练集与夜间测试集 + 跑 `N1` vs `N2`（约 30 分钟） | `weights/scene_night_best.pt` |
| **Day 3** | 跑夜间测试集评测出对比图 + 校园实拍 3 段 1080P 演示视频（入梯/头盔/夜间） | 暗光对比表 + 3 段素材视频 |
| **Day 4** | **30 分钟联调日**：收齐全组权重放 `weights/`，用 `RIDESENSE_MODE=real` 启动并联调！ | 全系统端到端真实运行 |
| **Day 5~6** | 把 3 段 1080P 视频跑出带框结果视频存盘兜底 + 写 2 分钟讲稿 | 演示录屏 + PPT P15~P18 |
| **Day 7** | 现场预热模型并完成答辩演示（断网也有离线视频兜底） | 圆满交付 |

---

## 二、Step 1：拉取 Gitee 仓库 + 建个人分支 + 配 V100 环境

> **你的 Gitee 分支**：`feat/m6-deploy`  
> **你的专属文件夹**：`members/m6_deploy/`（放 `server.py`、`webui.py`、`make_night.py` 与 YAML）

```bash
# 拉取已初始化仓库（frontend/ 与 members/m6_deploy/ 初始代码已预置）
git clone https://gitee.com/my531654994/ridesense.git
cd ridesense
git checkout -b feat/m6-deploy

mkdir -p members/m6_deploy/report datasets/raw_night datasets/scene_night results/m6 demo_videos

# 安装依赖（二选一）
# 环境 A：飞桨 AI Studio V100（务必选 PyTorch GPU 镜像）
pip install -r requirements.txt
# 环境 B：本地有 NVIDIA GPU（先装 CUDA 版 PyTorch）
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# pip install -r requirements.txt

python -c "import torch, flask, gradio, requests, ultralytics; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| Gradio:', gradio.__version__, '| Ultralytics:', ultralytics.__version__)"
```
> 之后的命令均在**仓库根目录 `ridesense/`** 下执行。本地 6GB~8GB 显存可调小 `batch` 或用 `batch=-1`，Windows 多进程报错将 `workers` 改为 `0/2`；**N1 与 N2 须在同一张 GPU 上完成**。

---

## 三、Step 2：独立暗光对比训练（N1 纯亮图 vs N2 +30% 暗光图）

### 3.1 获取原料（约 800~1,000 张现成 YOLO 格式电动车图，不等成员 1！）
- 打开 **Roboflow Universe** 搜索 `electric bicycle` 或 `ebike`，导出一份 `YOLOv8` 格式小数据集（~800~1,000 张，类别若有多余按自己需要保留 `0: ebike, 1: bicycle`）；
- **真实夜间测试集**：另拍约 **100~200 张**校园夜间图，覆盖路灯、楼道、车库等光照条件；按视频或拍摄地点分组，整组留作测试，不能把相邻帧拆进训练集。按 YOLO 格式放入 `datasets/scene_night/images/test_real/` 和 `labels/test_real/`，只用于最终真实夜间评测。
- `train`、`val`、`test` 中每张图片都要有同名 YOLO `.txt`；有意作为纯负样本的图像创建空 `.txt`。当 `test_real` 目录存在时也会检查其标签。`make_night.py` 遇到缺失标签会报出数量与文件名示例并停止，避免将漏标图片当作背景；生成前会原子写入清单，意外中断后再次运行可清理已生成的部分文件并继续。

### 3.2 一键生成暗光训练增广图 + 独立夜间测试集脚本（`make_night.py`）
脚本自动把 `train` 的 30% 随机生成 **Gamma 压暗 + 轻度夜间噪点** 版本（`train_night.txt`），同时把 **`test` 集全部压暗一份成 `test_night`**（确保 `N1` 和 `N2` 在同一份夜间低照度测试集上公平决胜负！）：

```python
# make_night.py — 自动生成 N1/N2 训练索引与统一夜间低照度测试集
import random
import shutil
from pathlib import Path
import cv2
import numpy as np

# ★ 按解压后的实际目录修改
SRC_DIR = Path("datasets/scene_night")   # 内含 images/{train,val,test} 与 labels/{train,val,test}
SEED = 42


def darken(img_bgr, gamma=2.3, add_noise=True):
    """物理近似 Gamma 压暗 + 轻度传感器暗噪点（模拟夜间监控低照度）"""
    out = np.clip((img_bgr / 255.0) ** gamma * 255.0, 0, 255).astype(np.float32)
    if add_noise:
        noise = np.random.normal(0, 5.5, out.shape).astype(np.float32)
        out = np.clip(out + noise, 0, 255)
    return out.astype(np.uint8)


def main():
    rng = random.Random(SEED)
    np.random.seed(SEED)
    exts = {".jpg", ".jpeg", ".png"}

    # 1. N1 训练集清单 (纯原图)
    tr_imgs = [p for p in sorted((SRC_DIR / "images" / "train").glob("*")) if p.suffix.lower() in exts]
    n1_paths = [p.resolve().as_posix() for p in tr_imgs]

    # 2. 生成 30% 暗光图供 N2 训练使用
    extra_img_dir = SRC_DIR / "images" / "train_night_extra"
    extra_lbl_dir = SRC_DIR / "labels" / "train_night_extra"
    extra_img_dir.mkdir(parents=True, exist_ok=True)
    extra_lbl_dir.mkdir(parents=True, exist_ok=True)

    n2_extra_paths = []
    for p in rng.sample(tr_imgs, int(len(tr_imgs) * 0.30)):
        im = cv2.imread(str(p))
        if im is None:
            continue
        dark = darken(im, gamma=rng.uniform(2.0, 2.8), add_noise=True)
        dst = extra_img_dir / f"{p.stem}_night.jpg"
        cv2.imwrite(str(dst), dark)
        lbl = SRC_DIR / "labels" / "train" / f"{p.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, extra_lbl_dir / f"{dst.stem}.txt")
        n2_extra_paths.append(dst.resolve().as_posix())

    (SRC_DIR / "train_n1_day.txt").write_text("\n".join(n1_paths), encoding="utf-8")
    (SRC_DIR / "train_n2_mix.txt").write_text("\n".join(n1_paths + n2_extra_paths), encoding="utf-8")

    # 3. 把 test 集全部压暗一份形成统一夜间测试集 (供 N1 vs N2 公平对比)
    te_dark_img = SRC_DIR / "images" / "test_night"
    te_dark_lbl = SRC_DIR / "labels" / "test_night"
    te_dark_img.mkdir(parents=True, exist_ok=True)
    te_dark_lbl.mkdir(parents=True, exist_ok=True)
    te_cnt = 0
    for p in sorted((SRC_DIR / "images" / "test").glob("*")):
        if p.suffix.lower() not in exts:
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        cv2.imwrite(str(te_dark_img / f"{p.stem}.jpg"), darken(im, gamma=2.5, add_noise=True))
        lbl = SRC_DIR / "labels" / "test" / f"{p.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, te_dark_lbl / f"{p.stem}.txt")
        te_cnt += 1

    print(f"完成! N1 train={len(n1_paths)} | N2 train={len(n1_paths)+len(n2_extra_paths)} | 夜间测试集={te_cnt}")


if __name__ == "__main__":
    main()
```

### 3.3 配置文件与 `N1` vs `N2` 训练命令
```bash
cat <<'EOF' > members/m6_deploy/scene_night_n1.yaml
path: ./datasets/scene_night
train: train_n1_day.txt
val: images/val
test: images/test_night
nc: 2
names: {0: ebike, 1: bicycle}
EOF

cat <<'EOF' > members/m6_deploy/scene_night_n2.yaml
path: ./datasets/scene_night
train: train_n2_mix.txt
val: images/val
test: images/test_night
nc: 2
names: {0: ebike, 1: bicycle}
EOF

# 运行对比训练（独立从官方 yolo26s.pt 起步，两组合计 ~25-35 分钟）
yolo detect train model=yolo26s.pt data=members/m6_deploy/scene_night_n1.yaml epochs=50 imgsz=640 batch=32 device=0 seed=42 project=results/m6 name=N1_day_only
yolo detect train model=yolo26s.pt data=members/m6_deploy/scene_night_n2.yaml epochs=50 imgsz=640 batch=32 device=0 seed=42 project=results/m6 name=N2_night_mix

# 统一在夜间测试集 test_night 上决胜负!
yolo detect val model=results/m6/N1_day_only/weights/best.pt  data=members/m6_deploy/scene_night_n2.yaml split=test imgsz=640 device=0 project=results/m6 name=eval_N1_night
yolo detect val model=results/m6/N2_night_mix/weights/best.pt data=members/m6_deploy/scene_night_n2.yaml split=test imgsz=640 device=0 project=results/m6 name=eval_N2_night

# 再在独立真实夜间测试集上评测（与合成压暗结果分开汇报）
yolo detect val model=results/m6/N1_day_only/weights/best.pt  data=members/m6_deploy/scene_night_real.yaml split=test imgsz=640 device=0 project=results/m6 name=eval_N1_real_night
yolo detect val model=results/m6/N2_night_mix/weights/best.pt data=members/m6_deploy/scene_night_real.yaml split=test imgsz=640 device=0 project=results/m6 name=eval_N2_real_night

cp results/m6/N2_night_mix/weights/best.pt weights/scene_night_best.pt
```

### 夜间对比回填表
| 实验组 | 训练集构成 | 白天 `val` `mAP@0.5` | 合成 `test_night` `mAP@0.5` | **真实 `test_real` `mAP@0.5` / Recall** |
| :---: | :--- | :---: | :---: | :---: |
| **N1** | 纯白天原图（`scene_a_best.pt` 参考） | `0.9491` | `0.8163` | _待采集实拍_ |
| **N2** | 白天原图 + **30% 暗光压暗/噪点图**（`15` 轮微调） | `0.953` | **`0.9354` (+11.91%)** | _待采集实拍_ |

---

## 四、Step 3：Flask 整合接口契约与部署模式

> **架构升级**：全组所有检测、二级复核、ONNX 加速和夜间专版模型**全部收口到 Flask `server.py`（默认端口 `5000`）**；独立前端控制台 `frontend/`（默认由 Flask `:5000` 托管，也可脱离 Flask 单独跑在 `:8080`）和可选 `webui.py`（Gradio `:7860`）均通过 HTTP 调用 Flask 接口，真正做到**前后端解耦 + 单份显存加载**！  
> **零等待开发**：用 `RIDESENSE_MODE=mock` 离线跑通接口；收齐权重后用 `RIDESENSE_MODE=real` 启动真实推理。Mock 模式不加载模型并返回空检测结果，响应明确标记 `mock_mode=true`。

### 4.1 全组统一 Flask 路由总表（与成员 1~5 手册完全一致）

| 路由 | 方法 | 核心入参 | 返回关键字段 |
| :--- | :---: | :--- | :--- |
| `/` | `GET` | 无 | 托管 `frontend/index.html` 浅色工业视觉监测控制台 |
| `/css/<filename>` | `GET` | 文件名 | 返回 `frontend/css/` 静态样式文件 |
| `/js/<filename>` | `GET` | 文件名 | 返回 `frontend/js/` 静态脚本文件 |
| `/api/health` | `GET` | 无 | `code`, `status`, `mock_mode`, `verify_enabled`, `verify_capabilities`, `scenes`（每场景含 `model_file`, `backend`, `imgsz`） |
| `/api/detect` | `POST` | `file`（或 JSON `image_base64`）, `scene` (`elevator`/`night`/`fire`/`riding`), `conf`, `verify`, `return_image` | `code`, `message`, `mock_mode`, `scene`, `model_file`, `imgsz`, `inference_ms`, `fps_estimate`, `detections[]`, `alerts[]`, 可选 `annotated_image_base64` |
| `/api/detect/video` | `POST` | `file` (MP4), `scene`, `conf`, `verify` | `alerts_count` 为全量告警计数，`alerts[]` 最多返回 30 条明细；上传临时文件请求结束即删除，成功输出默认保留 24 小时并在后续视频请求时清理 |
| `/api/videos/<filename>` | `GET` | 文件名 | 流式返回 `demo_videos/` 下生成的输出视频供浏览器播放（支持 `conditional=True`） |

**错误码约定**：`200` 成功 / `400` 参数或文件错误 / `403` 客户端 IP 未获准 / `500` 推理引擎异常 / `503` 请求的复核能力缺少本地权重。

**你的专属场景 JSON 示例（`scene=night`）**：
```json
{
  "code": 200,
  "message": "success",
  "mock_mode": false,
  "scene": "night",
  "model_file": "weights/scene_night_best.pt",
  "imgsz": 640,
  "inference_ms": 8.9,
  "fps_estimate": 112.4,
  "detections": [
    {"class_id": 0, "class_name": "ebike", "confidence": 0.874, "bbox_xyxy": [210.4, 315.0, 560.8, 690.2], "level": "P1"}
  ],
  "alerts": [
    {"level": "P1", "type": "ebike_detected", "confidence": 0.874, "description": "检测到电动自行车（夜间低照度专版）"}
  ]
}
```

### 4.2 Flask 服务模式与复核资产

实现源码以 [`members/m6_deploy/server.py`](../members/m6_deploy/server.py) 为准，避免文档内复制的旧代码与仓库实现分叉。

```powershell
# 默认 auto 模式：四个场景权重齐全时自动启用真实推理，缺失时回退 Mock
python members/m6_deploy/server.py

# 离线 Mock 联调：不加载模型，响应标记 mock_mode=true
$env:RIDESENSE_MODE = "mock"
python members/m6_deploy/server.py

# 严格真实推理：四个场景权重必须全部存在，否则服务启动时报出缺失路径
$env:RIDESENSE_MODE = "real"
python members/m6_deploy/server.py
```

`GET /api/health` 返回 `verify_capabilities`，分别说明消防分类复核（`fire`）、双载姿态复核（`double_riding`）和骑行头盔两轮车空间关联过滤（`riding_helmet`）是否可用。成员4复核模型只从本地 `weights/` 加载：`weights/stage2_cls_best.pt` 与 `weights/yolo26n-pose.pt`；骑行空间关联过滤复用 `weights/scene_a_best.pt` 与 `scene_c` 内置 `two_wheeler` 框（向上外扩 `0.85 × 车高`，过滤步行路人）。资产缺失时服务仍可启动，但对应场景调用 `verify=true` 会返回 HTTP `503`，不会联网下载或静默跳过复核。

消防复核裁剪框按规范四周外扩 25% 上下文，过滤后的框和被剔除的步行路人 `no_helmet` 框也会从单图标注图和视频输出画面中移除，保证画面与 JSON 告警一致。视频导出在 Windows 下优先使用 `cv2.CAP_MSMF` 输出浏览器原生可播的 H.264（`avc1`），依次回退 `avc1`/`H264`、WebM（`VP80`）与 `mp4v`。输出视频保留小时数可通过 `RIDESENSE_VIDEO_RETENTION_HOURS` 调整，默认 24 小时。

服务默认只监听 `127.0.0.1`，API 默认只接受本机请求。只有确实需要异机前端访问时，才将 `RIDESENSE_HOST` 设为 `0.0.0.0`，并通过 `RIDESENSE_ALLOWED_CLIENTS` 配置获准的前端电脑 IP、通过 `RIDESENSE_CORS_ORIGINS` 配置精确页面来源。CORS 是浏览器来源限制，客户端 IP 白名单才会拒绝其他 API 请求。

```powershell
$env:RIDESENSE_HOST = "0.0.0.0"
$env:RIDESENSE_ALLOWED_CLIENTS = "127.0.0.1,::1,192.168.1.25"
$env:RIDESENSE_CORS_ORIGINS = "http://192.168.1.25:8080"
python members/m6_deploy/server.py
```

### 自测 Flask 接口（新开终端运行）
```bash
curl http://127.0.0.1:5000/api/health
curl -X POST http://127.0.0.1:5000/api/detect -F "scene=fire" -F "conf=0.35" -F "verify=true" -F "file=@test.jpg"
curl -X POST http://127.0.0.1:5000/api/detect/video -F "scene=elevator" -F "conf=0.35" -F "file=@demo_elevator.mp4"
```

---

## 五、Step 4：独立 Web 监测控制台（`frontend/`，主推）与可选 `webui.py`（Gradio）

### 5.1 独立 Web 监测控制台（`frontend/`，零依赖 / 零外链 CDN）

仓库根目录已提供**浅色工业视觉监测工作台**，无须 Node.js/npm 构建，断网环境下亦可正常显示：

- **`frontend/index.html`**：主页面（顶栏 4 场景切换 + 左主区监控画布与 4 格指标条 + 右侧 `检测结果` / `告警记录` / `接口报文` 三 Tab 检查面板）
- **`frontend/css/dashboard.css`**：浅灰工作区 + 纯白细边框面板 + 哑光深灰监控画布（高对比适合亮投影答辩）
- **`frontend/js/app.js`**：交互逻辑，内置智能 `API_BASE` 解析（同源 `:5000` 走相对路径；独立 `:8080` 或 `file://` 自动请求 `http://127.0.0.1:5000`；支持 `?api=http://<后端IP>:5000` 指定远端服务）

**核心功能**：
- 支持 **图片（点击 / 拖拽 / `Ctrl+V` 粘贴截图）**、**视频（上传 MP4 后播放 `output_video_url`）**、**实时摄像头（逐帧调 `/api/detect` 并叠加前端框）** 三种接入模式；
- 支持 `conf` 阈值、`verify` 二级复核/双载开关、**前端绘框 vs 后端原图** 切换、告警筛选/导出 JSON、以及内置按需加载的 **「离线样例」** 预览（明确标记样例，非真实模型推理）。

**启动方式**：
- 方式一（一键托管）：`python members/m6_deploy/server.py` → 打开 `http://127.0.0.1:5000`
- 方式二（完全分离）：`python -m http.server 8080 -d frontend` → 打开 `http://127.0.0.1:8080`（可附 `?api=http://<后端IP>:5000`）

### 5.2 可选 `webui.py`（Gradio 调试前端，纯 HTTP 调 Flask）

> 如需保留 Gradio 界面进行调试对照，**先启动 `python members/m6_deploy/server.py`，再启动 `python members/m6_deploy/webui.py`！** `webui.py` 不重复加载第二份模型显存，直接通过 `requests` 请求 `http://127.0.0.1:5000/api/detect` 与 `/api/detect/video`。

```python
# webui.py — 启动: 先运行 python server.py，再运行 python webui.py (访问 http://localhost:7860)
import base64
import cv2
import gradio as gr
import numpy as np
import requests

FLASK_BASE = "http://127.0.0.1:5000"


def run_image(img_rgb, scene, conf, verify):
    if img_rgb is None:
        return None, {"code": 400, "message": "请先上传图片"}
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return None, {"code": 400, "message": "图片编码失败"}

    try:
        resp = requests.post(
            f"{FLASK_BASE}/api/detect",
            data={"scene": scene, "conf": str(conf), "verify": str(verify).lower(), "return_image": "true"},
            files={"file": ("upload.jpg", buf.tobytes(), "image/jpeg")},
            timeout=60,
        ).json()
    except Exception as exc:
        return None, {"code": 500, "message": f"无法连接 Flask 服务 ({FLASK_BASE}): {exc}"}

    out_img = None
    if resp.get("annotated_image_base64"):
        b64 = resp["annotated_image_base64"].split(",", 1)[-1]
        arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        out_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        out_img = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        resp = {k: v for k, v in resp.items() if k != "annotated_image_base64"}  # 避免 UI 刷屏长 base64
    return out_img, resp


def run_video(video_path, scene, conf, verify):
    if not video_path:
        return None, "请先上传视频"
    try:
        with open(video_path, "rb") as f:
            resp = requests.post(
                f"{FLASK_BASE}/api/detect/video",
                data={"scene": scene, "conf": str(conf), "verify": str(verify).lower()},
                files={"file": ("video.mp4", f, "video/mp4")},
                timeout=300,
            ).json()
    except Exception as exc:
        return None, f"调用 Flask 视频接口失败: {exc}"

    if resp.get("code") != 200:
        return None, str(resp)
    stat = (
        f"场景: {resp['scene']} | 模型: {resp['model_file']} | "
        f"总帧数: {resp['total_frames']} | 平均推理 FPS: {resp['avg_fps']} | 告警命中: {resp['alerts_count']} 条"
    )
    return resp.get("output_video_path"), stat


with gr.Blocks(title="驭见（RideSense）电动自行车全场景安全智能监测系统") as demo:
    gr.Markdown("## 驭见（RideSense）电动自行车全场景安全智能监测系统（Gradio 前端 → Flask RESTful JSON 后端）")

    with gr.Tab("1. 图片检测"):
        with gr.Row():
            in_img = gr.Image(type="numpy", label="上传待测图片")
            out_img = gr.Image(type="numpy", label="检测结果")
        with gr.Row():
            dd_scene = gr.Dropdown(["elevator", "night", "fire", "riding"], value="elevator", label="场景切换")
            sl_conf = gr.Slider(0.10, 0.90, value=0.35, step=0.05, label="置信度阈值")
            chk_verify = gr.Checkbox(value=False, label="开启二级复核/双载 (verify=true)")
            btn_img = gr.Button("调用 Flask 检测", variant="primary")
        out_json = gr.JSON(label="Flask 标准 JSON 响应报文")
        btn_img.click(run_image, [in_img, dd_scene, sl_conf, chk_verify], [out_img, out_json])

    with gr.Tab("2. 1080P 视频检测"):
        with gr.Row():
            in_vid = gr.Video(label="上传测试视频 (MP4)")
            out_vid = gr.Video(label="带标注输出视频")
        with gr.Row():
            v_scene = gr.Dropdown(["elevator", "night", "fire", "riding"], value="elevator", label="场景切换")
            v_conf = gr.Slider(0.10, 0.90, value=0.35, step=0.05, label="置信度阈值")
            v_verify = gr.Checkbox(value=False, label="开启二级复核")
            btn_vid = gr.Button("调用 Flask 分析视频", variant="primary")
        out_stat = gr.Textbox(label="吞吐统计")
        btn_vid.click(run_video, [in_vid, v_scene, v_conf, v_verify], [out_vid, out_stat])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
```

---

## 六、Step 5：Day 4 半小时合体切换流程 & 演示防翻车清单

### 6.1 推送你的 Gitee 分支 + Day 4 合体与最终电脑一键拉取运行
1. **推送你的开发分支**：
```bash
cp results/m6/N2_night_mix/results.png members/m6_deploy/report/ 2>/dev/null || true
git add members/m6_deploy/ weights/scene_night_best.pt
git commit -m "feat(m6): add night model, flask server and gradio webui"
git push -u origin feat/m6-deploy
```
2. **Day 4 组长把 6 个分支 PR 全合并入 `main` 后**，在 **最终演示电脑** 上直接拉取开跑：
```bash
git clone https://gitee.com/my531654994/ridesense.git
cd ridesense
pip install -r requirements.txt
# 在当前终端设置 RIDESENSE_MODE=real（Windows PowerShell：$env:RIDESENSE_MODE = "real"），无需改源码
```
3. 按 `成员 2` 的实际交付分辨率核对 `SCENE_IMGSZ["riding"]`（交 `C2` 留 `960`，交 `C1/C3` 改 `640`）；若 `成员 5` 导出了 `.onnx`，直接把 `WEIGHT_PATHS` 对应后缀改为 `.onnx`；
4. **启动方式**：
   - 主推一键启动：运行 `python members/m6_deploy/server.py`（5000 端口），浏览器直接打开 `http://127.0.0.1:5000` 使用独立 Web 监测控制台（`frontend/`）；
   - 如需前后端完全分离：另开终端运行 `python -m http.server 8080 -d frontend`（访问 `http://127.0.0.1:8080`，支持 `?api=http://<后端IP>:5000`）；
   - （可选）Gradio 调试台：另开终端运行 `python members/m6_deploy/webui.py`（7860 端口）。

### 6.2 3 段 1080P 校园实拍演示视频建议（各 15~20 秒）
1. `demo_elevator.mp4`：推电动车走进教学楼/宿舍门厅（最好带 1 辆普通自行车做对照，展示精准区分）；
2. `demo_riding.mp4`：校门口/主干道抓拍骑行者（有戴头盔和未戴头盔更好）；
3. `demo_night.mp4`：晚上路灯下或楼道暗光拍电动车经过。

### 6.3 答辩现场防翻车检查清单
- [ ] **离线视频兜底**：提前用 `webui.py` 把 3 段视频跑出带框结果 `demo_out_*.mp4` 存进 U 盘/PPT 里，万一教室断网或 AI Studio 超时回收直接播！
- [ ] **提前 5 分钟预热**：上台前先在 4 个场景各点 1 次“开始检测”，把 CUDA Kernel 预热好，防止评委看第一张图卡顿。
- [ ] **注意 Gradio 视频无法在浏览器播放？** `mp4v` 编码在部分 Chrome 版本只显示黑框；如遇此问题，命令行补一行转 H.264 即可播放：`ffmpeg -i demo_out_elevator.mp4 -vcodec libx264 demo_out_elevator_h264.mp4`。

---

## 七、2 分钟答辩讲稿模板
> “我负责**夜间暗光专版模型训练**以及**Flask API 与独立前端控制台系统集成演示**。监控在夜间低照度下对比度骤降，纯白天训练的模型极易漏检。我在独立电动车数据上通过 Gamma 压暗和传感器噪点模拟构建了 30% 暗光训练集和统一夜间测试集，实测 N2 混合模型在夜间测试集 `mAP@0.5` 较纯白天 N1 提升了 **+X%**。工程侧我采用了前后端解耦设计，通过 Mock 占位机制实现了全组并行开发，最终将 4 大检测场景与成员 4 的二级复核模块统一整合为标准 Flask RESTful JSON 接口与零依赖 Web 监测控制台（同时兼容可选 Gradio 调试台），接下来为大家现场演示接口返回与 1080P 视频检测效果。”
