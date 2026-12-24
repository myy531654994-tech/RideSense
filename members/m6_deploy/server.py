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
