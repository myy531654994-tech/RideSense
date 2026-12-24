# members/m6_deploy/server.py — 启动: python members/m6_deploy/server.py (默认端口 5000)
import base64
import binascii
import os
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

# mock 模式不加载模型，适合离线开发和接口联调；真实模式通过环境变量显式启用。
RUN_MODE = os.environ.get("RIDESENSE_MODE", "mock").strip().lower()
if RUN_MODE not in {"mock", "real"}:
    raise RuntimeError("RIDESENSE_MODE 只能是 'mock' 或 'real'")
MOCK_MODE = RUN_MODE == "mock"

app = Flask(__name__)
DEFAULT_CORS_ORIGINS = {
    "http://127.0.0.1:5000",
    "http://localhost:5000",
    "http://127.0.0.1:8080",
    "http://localhost:8080",
}
CORS_ORIGINS = {
    origin.strip()
    for origin in os.environ.get("RIDESENSE_CORS_ORIGINS", ",".join(sorted(DEFAULT_CORS_ORIGINS))).split(",")
    if origin.strip()
}
ALLOWED_CLIENTS = {
    address.strip()
    for address in os.environ.get("RIDESENSE_ALLOWED_CLIENTS", "127.0.0.1,::1").split(",")
    if address.strip()
}
SERVER_HOST = os.environ.get("RIDESENSE_HOST", "127.0.0.1").strip()
SERVER_PORT = int(os.environ.get("RIDESENSE_PORT", "5000"))
VIDEO_RETENTION_HOURS = float(os.environ.get("RIDESENSE_VIDEO_RETENTION_HOURS", "24"))
if VIDEO_RETENTION_HOURS <= 0:
    raise RuntimeError("RIDESENSE_VIDEO_RETENTION_HOURS 必须大于 0")
CORS(app, resources={r"/api/*": {"origins": sorted(CORS_ORIGINS)}})
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 限制上传 100MB


@app.before_request
def restrict_api_clients():
    if request.path.startswith("/api/") and request.remote_addr not in ALLOWED_CLIENTS:
        return jsonify({"code": 403, "message": "此客户端地址未获准访问 API"}), 403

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
    if MOCK_MODE:
        for scene in WEIGHT_PATHS:
            meta[scene] = {
                "model_file": "mock (no model loaded)",
                "backend": "mock",
                "imgsz": SCENE_IMGSZ.get(scene, 640),
            }
        print("[Mock 模式] 未加载模型；API 返回明确标记的空检测结果")
        return loaded, meta

    missing = [rel for rel in WEIGHT_PATHS.values() if not (ROOT_DIR / rel).is_file()]
    if missing:
        missing_text = ", ".join(missing)
        raise RuntimeError(
            "真实模式缺少必需场景权重，已停止启动：" + missing_text
            + "。补齐权重后重启，或设置 RIDESENSE_MODE=mock 进行离线联调。"
        )

    for scene, rel_path in WEIGHT_PATHS.items():
        abs_path = ROOT_DIR / rel_path
        is_onnx = rel_path.lower().endswith(".onnx")
        loaded[scene] = YOLO(str(abs_path), task="detect") if is_onnx else YOLO(str(abs_path))
        meta[scene] = {"model_file": rel_path, "backend": "onnx" if is_onnx else "pytorch", "imgsz": SCENE_IMGSZ.get(scene, 640)}
        print(f"[已加载真实权重] {scene} -> {abs_path} ({meta[scene]['backend']})")
    return loaded, meta


MODELS, MODEL_META = load_models()

# 挂载成员 4 的复核模块；资产可用性由 /api/health 明确报告。
try:
    from members.m4_verify.verify import count_riders, get_verify_status, verify_roi
    HAS_VERIFY_MODULE = True
except ImportError:
    HAS_VERIFY_MODULE = False


def verification_status():
    if not HAS_VERIFY_MODULE:
        return {"module_available": False, "fire": False, "double_riding": False}
    assets = get_verify_status()
    return {
        "module_available": True,
        "fire": bool(assets["classifier_available"]),
        "double_riding": bool(assets["pose_available"]),
    }


def verification_unavailable_message(scene: str):
    if MOCK_MODE and scene in ("fire", "elevator", "night"):
        return "当前为 Mock 模式，不执行二级复核；设置 RIDESENSE_MODE=real 后重启再试"
    status = verification_status()
    if scene == "fire" and not status["fire"]:
        return "消防二级复核不可用：缺少成员4模块或 weights/stage2_cls_best.pt"
    if scene in ("elevator", "night") and not status["double_riding"]:
        return "双载复核不可用：缺少成员4模块或 weights/yolo26n-pose.pt"
    return None


def decode_image_from_request():
    """同时支持 multipart/form-data (file) 和 application/json (image_base64)"""
    try:
        if "file" in request.files:
            raw = request.files["file"].read()
        elif request.is_json:
            payload = request.get_json(silent=True) or {}
            b64 = payload.get("image_base64")
            if not b64:
                return None
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            raw = base64.b64decode(b64, validate=True)
        else:
            return None
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (binascii.Error, ValueError, TypeError):
        return None


def run_frame_inference(img_bgr, scene: str, conf: float, enable_verify: bool):
    imgsz = MODEL_META[scene]["imgsz"]
    if MOCK_MODE:
        return [], [], 0.0, imgsz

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
        cname, level = CLASS_MAP[scene].get(cid, (str(cid), "INFO"))
        item = {"class_id": cid, "class_name": cname, "confidence": score, "bbox_xyxy": xyxy, "level": level}

        if enable_verify:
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
    return detections, alerts, ms, imgsz


def render_detections(img_bgr, detections):
    """Draw only detections that survived optional verification."""
    rendered = img_bgr.copy()
    level_colors = {"P0": (25, 35, 225), "P1": (20, 120, 245), "P2": (0, 165, 220)}
    for item in detections:
        x1, y1, x2, y2 = [int(round(value)) for value in item["bbox_xyxy"]]
        color = level_colors.get(item["level"], (50, 170, 90))
        label = f"{item['class_name']} {item['confidence']:.2f}"
        cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 2)
        text_y = max(y1 - 8, 20)
        cv2.putText(rendered, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return rendered


def cleanup_video_artifacts(video_dir: Path):
    """Remove stale uploads and outputs without touching source demo videos."""
    now = time.time()
    retention_seconds = VIDEO_RETENTION_HOURS * 3600
    for pattern, max_age in (("in_*.mp4", 3600), ("out_*.mp4", retention_seconds)):
        cutoff = now - max_age
        for path in video_dir.glob(pattern):
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()
            except FileNotFoundError:
                pass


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
    verify_status = verification_status()
    return jsonify({
        "code": 200,
        "status": "ok",
        "mock_mode": MOCK_MODE,
        "verify_enabled": not MOCK_MODE and (verify_status["fire"] or verify_status["double_riding"]),
        "verify_capabilities": verify_status,
        "scenes": MODEL_META,
    })


@app.post("/api/detect")
def detect():
    params = request.get_json(silent=True) or request.form
    scene = params.get("scene", "elevator")
    if scene not in WEIGHT_PATHS:
        return jsonify({"code": 400, "message": f"非法场景 {scene}，可选 {list(WEIGHT_PATHS.keys())}"}), 400
    try:
        conf = float(params.get("conf", 0.35))
        assert 0.10 <= conf <= 0.90
    except Exception:
        return jsonify({"code": 400, "message": "conf 必须在 0.10~0.90 之间"}), 400

    enable_verify = str(params.get("verify", "false")).lower() == "true"
    return_image = str(params.get("return_image", "false")).lower() == "true"

    if enable_verify:
        unavailable = verification_unavailable_message(scene)
        if unavailable:
            return jsonify({"code": 503, "message": unavailable}), 503

    try:
        img = decode_image_from_request()
        if img is None:
            return jsonify({"code": 400, "message": "图片缺失或解码失败"}), 400
        detections, alerts, ms, imgsz = run_frame_inference(img, scene, conf, enable_verify)
        resp = {
            "code": 200,
            "message": "mock inference; model was not loaded" if MOCK_MODE else "success",
            "mock_mode": MOCK_MODE,
            "scene": scene,
            "model_file": MODEL_META[scene]["model_file"],
            "imgsz": imgsz,
            "inference_ms": round(ms, 2),
            "fps_estimate": None if MOCK_MODE else round(1000.0 / max(ms, 0.1), 1),
            "detections": detections,
            "alerts": alerts,
        }
        if return_image:
            plotted_bgr = render_detections(img, detections)
            ok, buf = cv2.imencode(".jpg", plotted_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok:
                resp["annotated_image_base64"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
        return jsonify(resp)
    except Exception as exc:
        return jsonify({"code": 500, "message": f"推理服务异常: {exc}"}), 500


@app.post("/api/detect/video")
def detect_video():
    scene = request.form.get("scene", "elevator")
    try:
        conf = float(request.form.get("conf", 0.35))
        if not 0.10 <= conf <= 0.90:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"code": 400, "message": "conf 必须在 0.10~0.90 之间"}), 400
    enable_verify = request.form.get("verify", "false").lower() == "true"
    if scene not in WEIGHT_PATHS or "file" not in request.files:
        return jsonify({"code": 400, "message": "参数错误或缺少视频 file"}), 400
    if enable_verify:
        unavailable = verification_unavailable_message(scene)
        if unavailable:
            return jsonify({"code": 503, "message": unavailable}), 503

    in_path = None
    out_path = None
    cap = None
    writer = None
    keep_output = False
    try:
        job_id = uuid.uuid4().hex[:8]
        vid_dir = ROOT_DIR / "demo_videos"
        vid_dir.mkdir(exist_ok=True)
        cleanup_video_artifacts(vid_dir)
        in_path = vid_dir / f"in_{job_id}.mp4"
        out_path = vid_dir / f"out_{scene}_{job_id}.mp4"
        request.files["file"].save(str(in_path))

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            cap.release()
            return jsonify({"code": 400, "message": "无法读取视频文件"}), 400
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w <= 0 or h <= 0:
            cap.release()
            return jsonify({"code": 400, "message": "视频尺寸无效或文件为空"}), 400
        if not np.isfinite(fps_in) or fps_in <= 0:
            fps_in = 25.0
        writer = _create_video_writer(out_path, fps_in, (w, h))
        if not writer.isOpened():
            cap.release()
            writer.release()
            return jsonify({"code": 500, "message": "无法创建视频输出文件"}), 500

        frames, total_ms, alert_count, alert_details = 0, 0.0, 0, []
        started_at = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            detections, alerts, ms, _ = run_frame_inference(frame, scene, conf, enable_verify)
            total_ms += ms
            writer.write(render_detections(frame, detections))
            alert_count += len(alerts)
            if len(alert_details) < 30:
                remaining = 30 - len(alert_details)
                alert_details.extend({"frame": frames, **alert} for alert in alerts[:remaining])
            frames += 1

        if frames == 0:
            return jsonify({"code": 400, "message": "视频中没有可读取的视频帧"}), 400

        avg_ms = total_ms / max(frames, 1)
        elapsed_s = max(time.perf_counter() - started_at, 1e-6)
        keep_output = True
        return jsonify({
            "code": 200,
            "message": "mock video passthrough; model was not loaded" if MOCK_MODE else "success",
            "scene": scene,
            "model_file": MODEL_META[scene]["model_file"],
            "mock_mode": MOCK_MODE,
            "total_frames": frames,
            "avg_inference_ms": round(avg_ms, 2),
            "avg_fps": round(frames / elapsed_s, 1),
            "alerts_count": alert_count,
            "alerts": alert_details,
            "output_video_path": out_path.resolve().as_posix(),
            "output_video_url": f"/api/videos/{out_path.name}",
        })
    except Exception as exc:
        return jsonify({"code": 500, "message": f"视频推理异常: {exc}"}), 500
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        for temporary_path in (in_path, None if keep_output else out_path):
            if temporary_path is not None and temporary_path.is_file():
                try:
                    temporary_path.unlink()
                except OSError:
                    app.logger.exception("无法清理视频临时文件: %s", temporary_path)


if __name__ == "__main__":
    print("RideSense 安防指挥大屏: http://127.0.0.1:5000")
    app.run(host=SERVER_HOST, port=SERVER_PORT, debug=False, threaded=True)
