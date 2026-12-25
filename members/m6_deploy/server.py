# members/m6_deploy/server.py — 启动: python members/m6_deploy/server.py (默认端口 5000)
import base64
import binascii
import ipaddress
import os
import re
import shutil
import socket
import subprocess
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
from werkzeug.serving import make_server

# ★ 锚定 Gitee 仓库根目录，不管在哪个子目录启动都不会报路径错！
ROOT_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = ROOT_DIR / "frontend"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# auto 模式：四个场景权重齐全时自动启用真实推理，缺失时回退 Mock 模式；
# 也可显式设置 RIDESENSE_MODE=real 或 RIDESENSE_MODE=mock。
RUN_MODE = os.environ.get("RIDESENSE_MODE", "auto").strip().lower()
if RUN_MODE not in {"auto", "mock", "real"}:
    raise RuntimeError("RIDESENSE_MODE 只能是 'auto'、'mock' 或 'real'")
MOCK_MODE = RUN_MODE == "mock"

app = Flask(__name__)
DEFAULT_LAN_CLIENTS = (
    "127.0.0.1,::1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,"
    "100.64.0.0/10,198.18.0.0/15,169.254.0.0/16,fc00::/7,fe80::/10"
)
DEFAULT_CORS_REGEX = re.compile(
    r"^https?://("
    r"localhost|127\.0\.0\.1|"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|"
    r"100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}|"
    r"198\.1[89]\.\d{1,3}\.\d{1,3}|"
    r"169\.254\.\d{1,3}\.\d{1,3}"
    r")(:\d+)?$"
)


def _parse_allowed_clients(raw: str):
    allow_all = False
    networks = []
    exact = set()
    for token in (raw or "").split(","):
        item = token.strip().lower()
        if not item:
            continue
        if item == "*":
            allow_all = True
            continue
        if item == "lan":
            for sub in DEFAULT_LAN_CLIENTS.split(","):
                networks.append(ipaddress.ip_network(sub, strict=False))
            continue
        try:
            if "/" in item:
                networks.append(ipaddress.ip_network(item, strict=False))
            else:
                networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            exact.add(item)
    return allow_all, tuple(networks), exact


def is_client_allowed(remote_addr: str | None) -> bool:
    if ALLOW_ALL_CLIENTS:
        return True
    if not remote_addr:
        return False
    addr_str = remote_addr.strip().lower()
    if addr_str in ALLOWED_EXACT_CLIENTS:
        return True
    try:
        ip = ipaddress.ip_address(addr_str)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip in net for net in ALLOWED_NETWORKS if ip.version == net.version)


def get_lan_ips() -> list[str]:
    candidates: list[str] = []

    def _add(addr: str | None) -> None:
        if not addr or addr.startswith("127.") or addr in candidates:
            return
        candidates.append(addr)

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            _add(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            _add(info[4][0])
    except OSError:
        pass

    tun_net = ipaddress.ip_network("198.18.0.0/15")
    cgnat_net = ipaddress.ip_network("100.64.0.0/10")
    link_local_net = ipaddress.ip_network("169.254.0.0/16")
    rfc1918_nets = (
        ipaddress.ip_network("10.0.0.0/8"),
        ipaddress.ip_network("172.16.0.0/12"),
        ipaddress.ip_network("192.168.0.0/16"),
    )

    private_ips: list[str] = []
    cgnat_ips: list[str] = []
    other_ips: list[str] = []
    for addr in candidates:
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if ip.is_loopback or ip in link_local_net or ip in tun_net:
            continue
        if any(ip in net for net in rfc1918_nets):
            private_ips.append(addr)
        elif ip in cgnat_net:
            cgnat_ips.append(addr)
        else:
            other_ips.append(addr)

    preferred = private_ips + cgnat_ips + other_ips
    return preferred if preferred else candidates


def find_openssl_bin() -> str | None:
    found = shutil.which("openssl")
    if found:
        return found
    for cand in (
        Path(sys.prefix) / "Library" / "bin" / "openssl.exe",
        Path(sys.executable).parent / "Library" / "bin" / "openssl.exe",
        Path(sys.prefix) / "bin" / "openssl",
    ):
        if cand.is_file():
            return str(cand)
    return None


def ensure_self_signed_cert(cert_dir: Path, lan_ips: list[str]) -> tuple[Path, Path] | None:
    if SSL_CERT_ENV and SSL_KEY_ENV:
        c_path, k_path = Path(SSL_CERT_ENV), Path(SSL_KEY_ENV)
        if c_path.is_file() and k_path.is_file():
            return c_path, k_path
        print(f"[HTTPS 提示] 指定的证书或私钥不存在: {c_path} / {k_path}")
        return None

    san_ips = sorted({"127.0.0.1", *[ip for ip in lan_ips if ip]})
    san_marker = ",".join(san_ips)
    cert_path = cert_dir / "ridesense.crt"
    key_path = cert_dir / "ridesense.key"
    marker_path = cert_dir / "san_ips.txt"

    if (
        cert_path.is_file()
        and key_path.is_file()
        and marker_path.is_file()
        and marker_path.read_text(encoding="utf-8").strip() == san_marker
    ):
        return cert_path, key_path

    openssl_bin = find_openssl_bin()
    if not openssl_bin:
        print("[HTTPS 提示] 未找到 openssl，跳过局域网 HTTPS（可手动配置 RIDESENSE_SSL_CERT/KEY）")
        return None

    cert_dir.mkdir(parents=True, exist_ok=True)
    cnf_path = cert_dir / "openssl_lan.cnf"
    alt_lines = ["DNS.1 = localhost"] + [
        f"IP.{idx} = {ip}" for idx, ip in enumerate(san_ips, start=1)
    ]
    cnf_text = "\n".join([
        "[req]",
        "default_bits = 2048",
        "prompt = no",
        "default_md = sha256",
        "distinguished_name = dn",
        "x509_extensions = v3_ext",
        "",
        "[dn]",
        "CN = RideSense LAN",
        "",
        "[v3_ext]",
        "basicConstraints = critical,CA:FALSE",
        "keyUsage = critical,digitalSignature,keyEncipherment",
        "extendedKeyUsage = serverAuth",
        "subjectAltName = @alt_names",
        "",
        "[alt_names]",
        *alt_lines,
        "",
    ])
    cnf_path.write_text(cnf_text, encoding="utf-8")
    cmd = [
        openssl_bin,
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-sha256",
        "-days",
        "365",
        "-config",
        str(cnf_path),
        "-extensions",
        "v3_ext",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except Exception as exc:
        print(f"[HTTPS 提示] 调用 openssl 生成证书失败: {exc}")
        return None
    finally:
        if cnf_path.is_file():
            try:
                cnf_path.unlink()
            except OSError:
                pass

    if proc.returncode != 0 or not cert_path.is_file() or not key_path.is_file():
        err_msg = (proc.stderr or proc.stdout or "").strip()
        print(f"[HTTPS 提示] 自签名证书生成失败（code={proc.returncode}）: {err_msg}")
        return None

    marker_path.write_text(san_marker + "\n", encoding="utf-8")
    return cert_path, key_path


def print_startup_banner(https_port: int | None = None):
    lan_ips = get_lan_ips() if SERVER_HOST in {"0.0.0.0", "::", ""} else []
    print(f"RideSense 安防指挥大屏 (本机访问): http://127.0.0.1:{SERVER_PORT}")
    if SERVER_HOST in {"0.0.0.0", "::", ""}:
        for ip in lan_ips:
            print(f"RideSense 安防指挥大屏 (局域网访问): http://{ip}:{SERVER_PORT}")
        if not lan_ips:
            print(f"RideSense 安防指挥大屏 (局域网访问): http://<本机局域网IP>:{SERVER_PORT}")
    elif SERVER_HOST not in {"127.0.0.1", "localhost", "::1"}:
        print(f"RideSense 安防指挥大屏 (指定地址): http://{SERVER_HOST}:{SERVER_PORT}")

    effective_https = ACTIVE_HTTPS_PORT if https_port is None else https_port
    if effective_https:
        print(f"RideSense 本机 HTTPS (支持摄像头): https://127.0.0.1:{effective_https}")
        for ip in lan_ips:
            print(f"RideSense 局域网 HTTPS (支持摄像头): https://{ip}:{effective_https}")
        print("提示：其他设备首次打开 HTTPS 时，请点浏览器「高级 → 继续前往」即可调用摄像头。")


RAW_CORS_ORIGINS = os.environ.get("RIDESENSE_CORS_ORIGINS", "").strip()
CORS_ORIGINS = (
    [origin.strip() for origin in RAW_CORS_ORIGINS.split(",") if origin.strip()]
    if RAW_CORS_ORIGINS
    else DEFAULT_CORS_REGEX
)
RAW_ALLOWED_CLIENTS = os.environ.get("RIDESENSE_ALLOWED_CLIENTS", DEFAULT_LAN_CLIENTS)
ALLOW_ALL_CLIENTS, ALLOWED_NETWORKS, ALLOWED_EXACT_CLIENTS = _parse_allowed_clients(RAW_ALLOWED_CLIENTS)
SERVER_HOST = os.environ.get("RIDESENSE_HOST", "0.0.0.0").strip()
SERVER_PORT = int(os.environ.get("RIDESENSE_PORT", "5000"))
HTTPS_MODE = os.environ.get("RIDESENSE_HTTPS", "auto").strip().lower()
HTTPS_PORT = int(os.environ.get("RIDESENSE_HTTPS_PORT", "5443"))
SSL_CERT_ENV = os.environ.get("RIDESENSE_SSL_CERT", "").strip()
SSL_KEY_ENV = os.environ.get("RIDESENSE_SSL_KEY", "").strip()
ACTIVE_HTTPS_PORT: int | None = None
VIDEO_RETENTION_HOURS = float(os.environ.get("RIDESENSE_VIDEO_RETENTION_HOURS", "24"))
if VIDEO_RETENTION_HOURS <= 0:
    raise RuntimeError("RIDESENSE_VIDEO_RETENTION_HOURS 必须大于 0")
CORS(app, resources={r"/api/*": {"origins": CORS_ORIGINS}})
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 限制上传 100MB


@app.before_request
def restrict_api_clients():
    if request.path.startswith("/api/") and not is_client_allowed(request.remote_addr):
        app.logger.warning("拒绝未授权客户端访问 %s: remote_addr=%s", request.path, request.remote_addr)
        return jsonify({
            "code": 403,
            "client_ip": request.remote_addr,
            "message": f"此客户端地址 ({request.remote_addr}) 未获准访问 API（如需放行校园网/全部设备请设置 RIDESENSE_ALLOWED_CLIENTS=*）",
        }), 403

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
TWO_WHEELER_NAMES = {"two_wheeler", "bicycle", "ebike", "motorcycle", "motorbike"}

CUDA_LOCK = threading.Lock()  # 防止并发 HTTP 请求触发 CUDA 上下文冲突


def load_models():
    global MOCK_MODE
    loaded, meta = {}, {}
    missing = [rel for rel in WEIGHT_PATHS.values() if not (ROOT_DIR / rel).is_file()]
    if RUN_MODE == "auto" and missing:
        MOCK_MODE = True
        print("[Auto 模式] 缺少部分场景权重，已回退 Mock 模式：" + ", ".join(missing))
    elif RUN_MODE == "auto" and not missing:
        MOCK_MODE = False

    if MOCK_MODE:
        for scene in WEIGHT_PATHS:
            meta[scene] = {
                "model_file": "mock (no model loaded)",
                "backend": "mock",
                "imgsz": SCENE_IMGSZ.get(scene, 640),
            }
        print("[Mock 模式] 未加载模型；API 返回明确标记的空检测结果")
        return loaded, meta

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

try:
    from members.m6_deploy.night_enhance import enhance_night_image, is_low_light
except ImportError:
    def is_low_light(img_bgr, l_threshold: float = 85.0):
        return False

    def enhance_night_image(img_bgr):
        return img_bgr, False


# 挂载成员 4 的复核模块；资产可用性由 /api/health 明确报告。
try:
    from members.m4_verify.verify import (
        count_riders,
        filter_riding_no_helmet,
        get_verify_status,
        verify_roi,
    )
    HAS_VERIFY_MODULE = True
except ImportError:
    HAS_VERIFY_MODULE = False


def verification_status():
    if not HAS_VERIFY_MODULE:
        return {
            "module_available": False,
            "fire": False,
            "double_riding": False,
            "riding_helmet": False,
        }
    assets = get_verify_status()
    return {
        "module_available": True,
        "fire": bool(assets["classifier_available"]),
        "double_riding": bool(assets["pose_available"]),
        "riding_helmet": bool((ROOT_DIR / WEIGHT_PATHS["elevator"]).is_file()),
    }


def verification_unavailable_message(scene: str):
    if MOCK_MODE and scene in ("fire", "elevator", "night", "riding"):
        return "当前为 Mock 模式，不执行二级复核；设置 RIDESENSE_MODE=real 后重启再试"
    status = verification_status()
    if scene == "fire" and not status["fire"]:
        return "消防二级复核不可用：缺少成员4模块或 weights/stage2_cls_best.pt"
    if scene in ("elevator", "night") and not status["double_riding"]:
        return "双载复核不可用：缺少成员4模块或 weights/yolo26n-pose.pt"
    if scene == "riding" and not status["riding_helmet"]:
        return "骑行头盔空间关联复核不可用：缺少成员4模块或 weights/scene_a_best.pt"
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
        return [], [], 0.0, imgsz, img_bgr, False

    infer_conf = min(conf, 0.25) if (scene == "riding" and enable_verify) else conf
    vehicle_boxes = []
    night_enhanced = False
    work_bgr = img_bgr
    t0 = time.perf_counter()
    if scene == "night":
        work_bgr, night_enhanced = enhance_night_image(img_bgr)
    elif scene == "riding" and is_low_light(img_bgr):
        work_bgr, night_enhanced = enhance_night_image(img_bgr)
    with CUDA_LOCK:
        res = MODELS[scene].predict(work_bgr, imgsz=imgsz, conf=infer_conf, verbose=False)[0]
        if scene == "riding" and enable_verify:
            model_names = getattr(res, "names", None) or getattr(MODELS[scene], "names", {}) or {}
            for vbox in res.boxes:
                vcid = int(vbox.cls[0])
                vscore = float(vbox.conf[0])
                vname = str(model_names.get(vcid, "")).strip().lower()
                if vname in TWO_WHEELER_NAMES and vscore >= infer_conf:
                    vehicle_boxes.append([float(v) for v in vbox.xyxy[0].tolist()])
            aux_scene = "night" if (night_enhanced and "night" in MODELS) else "elevator"
            if aux_scene in MODELS:
                elev_res = MODELS[aux_scene].predict(
                    work_bgr,
                    imgsz=MODEL_META[aux_scene]["imgsz"],
                    conf=infer_conf,
                    verbose=False,
                )[0]
                for vbox in elev_res.boxes:
                    if int(vbox.cls[0]) in (0, 1):
                        vehicle_boxes.append([float(v) for v in vbox.xyxy[0].tolist()])
        ms = (time.perf_counter() - t0) * 1000.0

    detections, alerts = [], []
    h_img, w_img = work_bgr.shape[:2]
    for box in res.boxes:
        cid = int(box.cls[0])
        raw_score = float(box.conf[0])
        if raw_score < conf:
            continue
        if cid not in CLASS_MAP[scene]:
            continue  # 严格按契约映射输出类别（过滤如 riding 模型的第 3 类 two_wheeler）
        score = round(raw_score, 3)
        xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        cname, level = CLASS_MAP[scene][cid]
        item = {"class_id": cid, "class_name": cname, "confidence": score, "bbox_xyxy": xyxy, "level": level}

        if enable_verify:
            if scene == "fire":
                bw = max(xyxy[2] - xyxy[0], 1.0)
                bh = max(xyxy[3] - xyxy[1], 1.0)
                x1 = max(int(xyxy[0] - 0.25 * bw), 0)
                y1 = max(int(xyxy[1] - 0.25 * bh), 0)
                x2 = min(int(xyxy[2] + 0.25 * bw), w_img)
                y2 = min(int(xyxy[3] + 0.25 * bh), h_img)
                is_real, vscore = verify_roi(work_bgr[y1:y2, x1:x2])
                item["verified"], item["verify_score"] = is_real, vscore
                if not is_real:
                    continue  # 拦截误报!
            elif scene in ("elevator", "night") and cname == "ebike":
                rc = count_riders(xyxy, work_bgr)
                item["riders_count"] = rc
                if rc >= 2:
                    alerts.append({
                        "level": "P2",
                        "type": "double_riding",
                        "confidence": score,
                        "description": f"检测到电动自行车违规双载（{rc} 人）",
                    })
            elif scene == "riding" and cname == "no_helmet":
                on_vehicle, matched_vehicle = filter_riding_no_helmet(xyxy, vehicle_boxes)
                if not on_vehicle:
                    continue  # 空间关联过滤：步行路人直接剔除
                item["verified"] = True
                item["on_vehicle"] = True
                item["vehicle_bbox"] = matched_vehicle

        detections.append(item)
        if level in ("P0", "P1", "P2"):
            if scene == "night" and cname == "ebike":
                desc = "检测到电动自行车（夜间低照度专版）"
            elif scene == "riding" and cname == "no_helmet" and item.get("on_vehicle"):
                desc = "检测到骑行者未佩戴安全头盔（已关联两轮车骑行区）"
            elif scene == "fire" and item.get("verified"):
                desc = ALERT_DESC.get(cname, f"检测到 {cname}") + "（经二级复核确认）"
            else:
                desc = ALERT_DESC.get(cname, f"检测到 {cname}")
            alerts.append({"level": level, "type": f"{cname}_detected", "confidence": score, "description": desc})
    return detections, alerts, ms, imgsz, work_bgr, night_enhanced


def render_detections(img_bgr, detections):
    """Draw only detections that survived optional verification."""
    rendered = img_bgr.copy()
    level_colors = {"P0": (25, 35, 225), "P1": (20, 120, 245), "P2": (0, 165, 220)}
    h_img, w_img = rendered.shape[:2]
    for item in detections:
        x1, y1, x2, y2 = [int(round(value)) for value in item["bbox_xyxy"]]
        color = level_colors.get(item["level"], (50, 170, 90))
        label = f"{item['class_name']} {item['confidence']:.2f}"
        if item.get("on_vehicle"):
            label += " [RIDER]"
        elif item.get("verified"):
            label += " [V]"
        rc = item.get("riders_count")
        if isinstance(rc, int) and rc >= 2:
            label += f" ({rc}p)"

        cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 2)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale, thickness = 0.55, 2
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        tx = max(0, min(x1, max(0, w_img - tw - 8)))
        ty_top = y1 - th - baseline - 6
        if ty_top < 0:
            ty_top = max(0, min(y1, h_img - th - baseline - 6))
        cv2.rectangle(rendered, (tx, ty_top), (tx + tw + 8, ty_top + th + baseline + 6), color, -1)
        cv2.putText(rendered, label, (tx + 4, ty_top + th + 3), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return rendered


def cleanup_video_artifacts(video_dir: Path):
    """Remove stale uploads and outputs without touching source demo videos."""
    now = time.time()
    retention_seconds = VIDEO_RETENTION_HOURS * 3600
    for pattern, max_age in (("in_*.mp4", 3600), ("out_*.mp4", retention_seconds), ("out_*.webm", retention_seconds)):
        cutoff = now - max_age
        for path in video_dir.glob(pattern):
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()
            except FileNotFoundError:
                pass


def _create_video_writer(out_path: Path, fps_in: float, size: tuple[int, int]):
    """优先使用浏览器原生兼容的 H.264（Windows 优先 MSMF），再回退 WebM(VP80) 和 mp4v。"""
    candidates = []
    if os.name == "nt" and hasattr(cv2, "CAP_MSMF"):
        candidates.append((out_path, cv2.CAP_MSMF, "avc1"))
    candidates.extend([
        (out_path, None, "avc1"),
        (out_path, None, "H264"),
        (out_path.with_suffix(".webm"), None, "VP80"),
        (out_path, None, "mp4v"),
    ])

    for cand_path, api_pref, fourcc_str in candidates:
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = (
            cv2.VideoWriter(str(cand_path), api_pref, fourcc, fps_in, size)
            if api_pref is not None
            else cv2.VideoWriter(str(cand_path), fourcc, fps_in, size)
        )
        if writer.isOpened():
            return writer, cand_path
        writer.release()
        if cand_path != out_path and cand_path.is_file():
            try:
                if cand_path.stat().st_size == 0:
                    cand_path.unlink()
            except OSError:
                pass
    return cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, size), out_path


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
        "https_port": ACTIVE_HTTPS_PORT,
        "verify_enabled": not MOCK_MODE and (
            verify_status["fire"]
            or verify_status["double_riding"]
            or verify_status["riding_helmet"]
        ),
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
        if not (0.10 <= conf <= 0.90):
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"code": 400, "message": "conf 必须在 0.10~0.90 之间"}), 400

    enable_verify = str(params.get("verify", "false")).lower() == "true"
    return_image = str(params.get("return_image", "false")).lower() == "true"
    return_enhanced = str(params.get("return_enhanced", "false")).lower() == "true"

    if enable_verify:
        unavailable = verification_unavailable_message(scene)
        if unavailable:
            return jsonify({"code": 503, "message": unavailable}), 503

    try:
        img = decode_image_from_request()
        if img is None:
            return jsonify({"code": 400, "message": "图片缺失或解码失败"}), 400
        detections, alerts, ms, imgsz, work_bgr, night_enhanced = run_frame_inference(img, scene, conf, enable_verify)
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
        if night_enhanced:
            resp["night_enhanced"] = True
            if return_enhanced:
                ok_enh, buf_enh = cv2.imencode(".jpg", work_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if ok_enh:
                    resp["enhanced_image_base64"] = "data:image/jpeg;base64," + base64.b64encode(buf_enh).decode()
        if return_image:
            plotted_bgr = render_detections(work_bgr, detections)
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
        writer, out_path = _create_video_writer(out_path, fps_in, (w, h))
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
            detections, alerts, ms, _, work_bgr, _ = run_frame_inference(frame, scene, conf, enable_verify)
            total_ms += ms
            writer.write(render_detections(work_bgr, detections))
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


def start_https_background():
    global ACTIVE_HTTPS_PORT
    if HTTPS_MODE in {"0", "false", "no", "off"}:
        ACTIVE_HTTPS_PORT = None
        return None
    certs = ensure_self_signed_cert(ROOT_DIR / "certs", get_lan_ips())
    if not certs:
        ACTIVE_HTTPS_PORT = None
        return None
    cert_path, key_path = certs
    try:
        srv = make_server(
            SERVER_HOST,
            HTTPS_PORT,
            app,
            threaded=True,
            ssl_context=(str(cert_path), str(key_path)),
        )
    except OSError as exc:
        ACTIVE_HTTPS_PORT = None
        print(f"[HTTPS 提示] 无法监听 {SERVER_HOST}:{HTTPS_PORT}（可能端口被占用）: {exc}")
        return None

    ACTIVE_HTTPS_PORT = HTTPS_PORT
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, thread


def run_server():
    start_https_background()
    print_startup_banner()
    app.run(host=SERVER_HOST, port=SERVER_PORT, debug=False, threaded=True)


if __name__ == "__main__":
    run_server()
