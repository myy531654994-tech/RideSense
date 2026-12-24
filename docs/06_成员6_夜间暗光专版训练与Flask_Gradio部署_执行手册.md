# 驭见（RideSense）· 成员 6 详细执行手册：夜间暗光专版训练与 Flask + 独立控制台部署（极简 7 天零阻塞版）

> **你的角色**：夜间低照度专版模型训练负责人 + `Flask (JSON API)`、独立 Web 监测控制台（`frontend/`）与可选 `Gradio (WebUI)` 系统总集成及答辩演示负责人  
> **核心理念**：**Day 1 立刻独立开工，完全不用等任何人！**  
> - **训练解耦**：自己下 ~800~1,000 张电动车图 + 脚本生成暗光图，直接从官方 `yolo26s.pt` 起步跑 `N1 vs N2`；  
> - **部署解耦**：`server.py` 与 `frontend/` 内置 **`USE_MOCK_WEIGHTS = True`** 开关及「离线样例」预览，Day 1 当天用 `yolo26n.pt` 占位就把接口、JSON、视频流和前端控制台全部跑通测好；Day 4 大家权重放进 `weights/` 后**改一行 `False` 10 分钟合体！**  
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
| **Day 1** | 搭 GPU 环境 + 下 ~800~1,000 张电动车图 + 用 **`USE_MOCK_WEIGHTS=True` 跑通 `server.py` 与 `frontend/`!** | 控制台 Demo 跑通截图 |
| **Day 2** | 跑 `make_night.py` 生成暗光训练集与夜间测试集 + 跑 `N1` vs `N2`（约 30 分钟） | `weights/scene_night_best.pt` |
| **Day 3** | 跑夜间测试集评测出对比图 + 校园实拍 3 段 1080P 演示视频（入梯/头盔/夜间） | 暗光对比表 + 3 段素材视频 |
| **Day 4** | **30 分钟联调日**：收齐全组权重放 `weights/`，把 `USE_MOCK_WEIGHTS` 改为 **`False`** 测通！ | 全系统端到端真实运行 |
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
- *(加分推荐)*：手机在校园**晚上/楼道/地下车库**随手拍 20~30 张真实暗光电动车图（哪怕不参与训练，用来做真实夜间演示对比也极其震撼！）。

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

cp results/m6/N2_night_mix/weights/best.pt weights/scene_night_best.pt
```

### 夜间对比回填表
| 实验组 | 训练集构成 | 白天 `val` `mAP@0.5` | **夜间 `test_night` `mAP@0.5`** | 夜间 `Recall` |
| :---: | :--- | :---: | :---: | :---: |
| **N1** | 纯白天原图 | _待填_ | _待填_ | _待填_ |
| **N2** | 白天原图 + **30% 暗光压暗/噪点图** | _待填（保持接近）_ | _待填（大幅涨点）_ | _待填_ |

---

## 四、Step 3：Flask 整合接口总规范 & 完整 `server.py`

> **架构升级**：全组所有检测、二级复核、ONNX 加速和夜间专版模型**全部收口到 Flask `server.py`（默认端口 `5000`）**；独立前端控制台 `frontend/`（默认由 Flask `:5000` 托管，也可脱离 Flask 单独跑在 `:8080`）和可选 `webui.py`（Gradio `:7860`）均通过 HTTP 调用 Flask 接口，真正做到**前后端解耦 + 单份显存加载**！  
> **零等待开发**：保持 `USE_MOCK_WEIGHTS = True`，Day 1 启动就能跑通接口测 `curl`；Day 4 收齐权重后把 **`USE_MOCK_WEIGHTS` 改成 `False`** 即刻切换为全组真实权重！

### 4.1 全组统一 Flask 路由总表（与成员 1~5 手册完全一致）

| 路由 | 方法 | 核心入参 | 返回关键字段 |
| :--- | :---: | :--- | :--- |
| `/` | `GET` | 无 | 托管 `frontend/index.html` 浅色工业视觉监测控制台 |
| `/css/<filename>` | `GET` | 文件名 | 返回 `frontend/css/` 静态样式文件 |
| `/js/<filename>` | `GET` | 文件名 | 返回 `frontend/js/` 静态脚本文件 |
| `/api/health` | `GET` | 无 | `code`, `status`, `mock_mode`, `verify_enabled`, `scenes`（每场景含 `model_file`, `backend`, `imgsz`） |
| `/api/detect` | `POST` | `file`（或 JSON `image_base64`）, `scene` (`elevator`/`night`/`fire`/`riding`), `conf`, `verify`, `return_image` | `code`, `message`, `mock_mode`, `scene`, `model_file`, `imgsz`, `inference_ms`, `fps_estimate`, `detections[]`, `alerts[]`, 可选 `annotated_image_base64` |
| `/api/detect/video` | `POST` | `file` (MP4), `scene`, `conf`, `verify` | `code`, `message`, `scene`, `model_file`, `total_frames`, `avg_inference_ms`, `avg_fps`, `alerts_count`, `alerts[]`, `output_video_path`, `output_video_url` |
| `/api/videos/<filename>` | `GET` | 文件名 | 流式返回 `demo_videos/` 下生成的输出视频供浏览器播放（支持 `conditional=True`） |

**错误码约定**：`200` 成功 / `400` 参数或文件错误 / `500` 推理引擎异常。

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

### 4.2 完整 `members/m6_deploy/server.py`（`ROOT_DIR` 锚定，支持 `git clone` 直接运行！）

```python
# members/m6_deploy/server.py — 启动: python members/m6_deploy/server.py (默认端口 5000)
import base64
import sys
import threading
import time
import uuid
from pathlib import Path
import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from ultralytics import YOLO

# ★ 锚定 Gitee 仓库根目录，不管在哪个子目录启动都不会报路径错！
ROOT_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = ROOT_DIR / "frontend"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# ★ 并行开发开关: Day 1~3 保持 True 占位开发; Day 4 合并 main 后改成 False
USE_MOCK_WEIGHTS = True

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 限制上传 100MB

# 自动支持 .pt 或成员 5 导出的 .onnx，替换路径即可零改业务代码加速！
WEIGHT_PATHS = {
    "elevator": "weights/scene_a_best.pt",      # 成员1: 0=ebike, 1=bicycle
    "night":    "weights/scene_night_best.pt",  # 成员6: 0=ebike, 1=bicycle
    "fire":     "weights/scene_b_best.pt",      # 成员3: 0=fire, 1=smoke
    "riding":   "weights/scene_c_best.pt",      # 成员2: 0=helmet, 1=no_helmet
}
SCENE_IMGSZ = {"elevator": 640, "night": 640, "fire": 640, "riding": 960}
CLASS_MAP = {
    "elevator": {0: ("ebike", "P1"), 1: ("bicycle", "INFO")},
    "night":    {0: ("ebike", "P1"), 1: ("bicycle", "INFO")},
    "fire":     {0: ("fire", "P0"),  1: ("smoke", "P0")},
    "riding":   {0: ("helmet", "INFO"), 1: ("no_helmet", "P2")},
}
ALERT_DESC = {
    "ebike": "检测到电动自行车违规进入电梯/楼道区域",
    "fire": "检测到明火核心区域",
    "smoke": "检测到疑似烟雾扩散",
    "no_helmet": "检测到骑行者未佩戴安全头盔",
}

CUDA_LOCK = threading.Lock()  # 防止并发 HTTP 请求触发 CUDA 上下文冲突


def load_models():
    loaded, meta = {}, {}
    for scene, rel_path in WEIGHT_PATHS.items():
        abs_path = ROOT_DIR / rel_path
        if not USE_MOCK_WEIGHTS and abs_path.exists():
            is_onnx = rel_path.lower().endswith(".onnx")
            loaded[scene] = YOLO(str(abs_path), task="detect") if is_onnx else YOLO(str(abs_path))
            meta[scene] = {"model_file": rel_path, "backend": "onnx" if is_onnx else "pytorch", "imgsz": SCENE_IMGSZ.get(scene, 640)}
            print(f"[已加载真实权重] {scene} -> {abs_path} ({meta[scene]['backend']})")
        else:
            loaded[scene] = YOLO("yolo26n.pt")
            meta[scene] = {"model_file": "yolo26n.pt", "backend": "pytorch_mock", "imgsz": 640}
            print(f"[Mock 占位模式]   {scene} -> yolo26n.pt")
    return loaded, meta


MODELS, MODEL_META = load_models()

# 自动挂载成员 4 的 members/m4_verify/verify.py（未合并时自动降级，绝不报错阻塞）
try:
    from members.m4_verify.verify import verify_roi, count_riders
    HAS_VERIFY = True
except ImportError:
    HAS_VERIFY = False


def decode_image_from_request():
    """同时支持 multipart/form-data (file) 和 application/json (image_base64)"""
    if "file" in request.files:
        raw = request.files["file"].read()
    elif request.is_json and request.json.get("image_base64"):
        b64 = request.json["image_base64"]
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        raw = base64.b64decode(b64)
    else:
        return None
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)


def run_frame_inference(img_bgr, scene: str, conf: float, enable_verify: bool):
    imgsz = MODEL_META[scene]["imgsz"]
    with CUDA_LOCK:
        t0 = time.perf_counter()
        res = MODELS[scene].predict(img_bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000.0

    detections, alerts = [], []
    h_img, w_img = img_bgr.shape[:2]
    for box in res.boxes:
        cid = int(box.cls[0])
        score = round(float(box.conf[0]), 3)
        xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        cname, level = (res.names[cid], "INFO") if USE_MOCK_WEIGHTS else CLASS_MAP[scene].get(cid, (str(cid), "INFO"))
        item = {"class_id": cid, "class_name": cname, "confidence": score, "bbox_xyxy": xyxy, "level": level}

        if enable_verify and HAS_VERIFY and not USE_MOCK_WEIGHTS:
            if scene == "fire":
                x1, y1 = max(int(xyxy[0]), 0), max(int(xyxy[1]), 0)
                x2, y2 = min(int(xyxy[2]), w_img), min(int(xyxy[3]), h_img)
                is_real, vscore = verify_roi(img_bgr[y1:y2, x1:x2])
                item["verified"], item["verify_score"] = is_real, vscore
                if not is_real:
                    continue  # 拦截误报!
            elif scene in ("elevator", "night") and cname == "ebike":
                rc = count_riders(xyxy, img_bgr)
                item["riders_count"] = rc
                if rc >= 2:
                    alerts.append({
                        "level": "P2",
                        "type": "double_riding",
                        "confidence": score,
                        "description": f"检测到电动自行车违规双载（{rc} 人）",
                    })

        detections.append(item)
        if level in ("P0", "P1", "P2"):
            desc = ALERT_DESC.get(cname, f"检测到 {cname}")
            if item.get("verified"):
                desc += "（经二级复核确认）"
            alerts.append({"level": level, "type": f"{cname}_detected", "confidence": score, "description": desc})
    return res, detections, alerts, ms, imgsz


def _create_video_writer(out_path: Path, fps_in: float, size: tuple[int, int]):
    """优先尝试浏览器原生兼容的 H.264 编码，不可用时回退到 mp4v。"""
    for fourcc_str in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*fourcc_str), fps_in, size)
        if writer.isOpened():
            return writer
        writer.release()
    return cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, size)


@app.get("/")
def dashboard():
    return send_from_directory(str(FRONTEND_DIR), "index.html")


@app.get("/css/<path:filename>")
def frontend_css(filename: str):
    return send_from_directory(str(FRONTEND_DIR / "css"), filename)


@app.get("/js/<path:filename>")
def frontend_js(filename: str):
    return send_from_directory(str(FRONTEND_DIR / "js"), filename)


@app.get("/api/videos/<path:filename>")
def serve_video(filename: str):
    return send_from_directory(str(ROOT_DIR / "demo_videos"), filename, conditional=True)


@app.get("/api/health")
def health():
    return jsonify({
        "code": 200,
        "status": "ok",
        "mock_mode": USE_MOCK_WEIGHTS,
        "verify_enabled": HAS_VERIFY,
        "scenes": MODEL_META,
    })


@app.post("/api/detect")
def detect():
    params = request.get_json(silent=True) or request.form
    scene = params.get("scene", "elevator")
    if scene not in MODELS:
        return jsonify({"code": 400, "message": f"非法场景 {scene}，可选 {list(MODELS.keys())}"}), 400
    try:
        conf = float(params.get("conf", 0.35))
        assert 0.10 <= conf <= 0.90
    except Exception:
        return jsonify({"code": 400, "message": "conf 必须在 0.10~0.90 之间"}), 400

    enable_verify = str(params.get("verify", "false")).lower() == "true"
    return_image = str(params.get("return_image", "false")).lower() == "true"

    try:
        img = decode_image_from_request()
        if img is None:
            return jsonify({"code": 400, "message": "图片缺失或解码失败"}), 400
        res, detections, alerts, ms, imgsz = run_frame_inference(img, scene, conf, enable_verify)
        resp = {
            "code": 200,
            "message": "success",
            "mock_mode": USE_MOCK_WEIGHTS,
            "scene": scene,
            "model_file": MODEL_META[scene]["model_file"],
            "imgsz": imgsz,
            "inference_ms": round(ms, 2),
            "fps_estimate": round(1000.0 / max(ms, 0.1), 1),
            "detections": detections,
            "alerts": alerts,
        }
        if return_image:
            plotted_bgr = res.plot()
            ok, buf = cv2.imencode(".jpg", plotted_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok:
                resp["annotated_image_base64"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
        return jsonify(resp)
    except Exception as exc:
        return jsonify({"code": 500, "message": f"推理服务异常: {exc}"}), 500


@app.post("/api/detect/video")
def detect_video():
    scene = request.form.get("scene", "elevator")
    conf = float(request.form.get("conf", 0.35))
    enable_verify = request.form.get("verify", "false").lower() == "true"
    if scene not in MODELS or "file" not in request.files:
        return jsonify({"code": 400, "message": "参数错误或缺少视频 file"}), 400

    try:
        job_id = uuid.uuid4().hex[:8]
        vid_dir = ROOT_DIR / "demo_videos"
        vid_dir.mkdir(exist_ok=True)
        in_path = vid_dir / f"in_{job_id}.mp4"
        out_path = vid_dir / f"out_{scene}_{job_id}.mp4"
        request.files["file"].save(str(in_path))

        cap = cv2.VideoCapture(str(in_path))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = _create_video_writer(out_path, fps_in, (w, h))

        frames, total_ms, all_alerts = 0, 0.0, []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res, _, alerts, ms, _ = run_frame_inference(frame, scene, conf, enable_verify)
            total_ms += ms
            writer.write(res.plot())
            for a in alerts[:2]:
                all_alerts.append({"frame": frames, **a})
            frames += 1
        cap.release()
        writer.release()

        avg_ms = total_ms / max(frames, 1)
        return jsonify({
            "code": 200,
            "message": "success",
            "scene": scene,
            "model_file": MODEL_META[scene]["model_file"],
            "total_frames": frames,
            "avg_inference_ms": round(avg_ms, 2),
            "avg_fps": round(1000.0 / max(avg_ms, 0.1), 1),
            "alerts_count": len(all_alerts),
            "alerts": all_alerts[:30],  # 仅返前 30 条示例防报文过大
            "output_video_path": out_path.resolve().as_posix(),
            "output_video_url": f"/api/videos/{out_path.name}",
        })
    except Exception as exc:
        return jsonify({"code": 500, "message": f"视频推理异常: {exc}"}), 500


if __name__ == "__main__":
    print("RideSense 安防指挥大屏: http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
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
# 仅需把 members/m6_deploy/server.py 中的 USE_MOCK_WEIGHTS 改为 False（建议直接提交到 main）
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
