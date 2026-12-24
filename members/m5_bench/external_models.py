"""ModelScope 预训练检测模型（成员 5 的「扩展模型库」）。

三个模型都来自 ModelScope 开源仓库，权重放在 weights/external/<id>/ 下（不纳入 git）：
  - ebike         IoT-Edge/EBike_Detection             YOLOv5 自定义版，1 类：ebike（电动车）
  - five_in_one   IoT-Edge/Five_In_One_Detection       YOLOX-s（MMDetection），5 类：person/pet/vehicle/package/fire
                                                       官方已随仓库提供 ONNX（384×640），直接测 ONNX 端到端前向
  - safety_helmet iic/cv_tinynas_object-detection_damoyolo_safety-helmet
                                                       DAMO-YOLO-S（TinyNAS），2 类：safety hat / no safety hat

提供：模型清单、PyTorch 加载、ONNX 导出（可选 FP16）、PyTorch / ONNX Runtime 前向测速。
测速口径与 export_and_bench.py 的 ONNX 部分一致：预热 warmup 次 + 连续 iters 次取平均 / p95；
区别是外部模型只测纯前向（不含前后处理），结果单独记录，不写入同口径横评主表 benchmark.json。
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DIR = ROOT / "weights" / "external"
EXPORT_DIR = EXTERNAL_DIR / "exports"
RESULT_DIR = ROOT / "results" / "m5"
ACCEL_LOG = RESULT_DIR / "accel_runs.json"

EXTERNAL_MODELS: list[dict[str, Any]] = [
    {
        "id": "ebike",
        "model": "ebike_yolov5s",
        "label": "电动车检测（YOLOv5s）",
        "short": "电动车",
        "kind": "torch",
        "loader": "yolov5_custom",
        "repo": "IoT-Edge/EBike_Detection",
        "url": "https://www.modelscope.cn/models/IoT-Edge/EBike_Detection",
        "desc": "在监控画面里识别电动自行车，给出位置与置信度",
        "classes": ["电动车"],
        "weight": "weights/external/ebike/pytorch_model.pt",
        "default_imgsz": 640,
        "onnx_name": "ebike_yolov5s.onnx",
        "source_note": "ModelScope IoT-Edge/EBike_Detection（YOLOv5s 自定义结构，1 类）",
    },
    {
        "id": "five_in_one",
        "model": "five_in_one_yoloxs",
        "label": "五合一检测（YOLOX-s）",
        "short": "五合一",
        "kind": "onnx",
        "loader": "onnx_official",
        "repo": "IoT-Edge/Five_In_One_Detection",
        "url": "https://www.modelscope.cn/models/IoT-Edge/Five_In_One_Detection",
        "desc": "一张图同时检测行人、宠物、车辆、包裹和火焰五类目标",
        "classes": ["行人", "宠物", "车辆", "包裹", "火焰"],
        "weight": "weights/external/five_in_one/pytorch_model.pt",
        "onnx_source": "weights/external/five_in_one/model_sim.onnx",
        "default_imgsz": 640,
        "input_hw": [384, 640],
        "onnx_name": "five_in_one_yoloxs.onnx",
        "source_note": "ModelScope IoT-Edge/Five_In_One_Detection（YOLOX-s，5 类，官方自带 ONNX 输入 384×640）",
    },
    {
        "id": "safety_helmet",
        "model": "safety_helmet_damoyolo",
        "label": "安全帽检测（DAMO-YOLO-S）",
        "short": "安全帽",
        "kind": "torch",
        "loader": "damoyolo",
        "repo": "iic/cv_tinynas_object-detection_damoyolo_safety-helmet",
        "url": "https://www.modelscope.cn/models/iic/cv_tinynas_object-detection_damoyolo_safety-helmet",
        "desc": "识别画面中的人员是否佩戴安全帽，区分「已戴安全帽」与「未戴安全帽」",
        "classes": ["已戴安全帽", "未戴安全帽"],
        "weight": "weights/external/safety_helmet/damoyolo_tinynasL25_S_safetyhelmet.pt",
        "default_imgsz": 640,
        "onnx_name": "safety_helmet_damoyolo_s.onnx",
        "source_note": "ModelScope iic 安全帽检测（DAMO-YOLO-S TinyNAS，2 类；官方 mAP@0.5 0.935）",
    },
]
EXTERNAL_BY_ID = {m["id"]: m for m in EXTERNAL_MODELS}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def spec_by_id(model_id: str) -> dict[str, Any]:
    key = str(model_id or "").strip()
    if key.startswith("ext:"):
        key = key[4:]
    if key not in EXTERNAL_BY_ID:
        raise KeyError(f"未知的外部模型: {model_id}")
    return EXTERNAL_BY_ID[key]


def list_external_models() -> list[dict[str, Any]]:
    """给 /api/weights 用：带上文件是否就位、可用的 ONNX 路径与大小。"""
    out: list[dict[str, Any]] = []
    for spec in EXTERNAL_MODELS:
        item = {k: v for k, v in spec.items() if k not in ("loader",)}
        weight = ROOT / spec["weight"] if spec.get("weight") else None
        onnx_src = ROOT / spec["onnx_source"] if spec.get("onnx_source") else None
        exported = EXPORT_DIR / spec["onnx_name"]
        weight_ok = bool(weight and weight.is_file())
        onnx_ok = exported.is_file() or bool(onnx_src and onnx_src.is_file())
        onnx_path = exported if exported.is_file() else (onnx_src if onnx_src and onnx_src.is_file() else None)
        item["weight_exists"] = weight_ok
        item["weight_size_mb"] = round(weight.stat().st_size / 1024**2, 2) if weight_ok else None
        item["available"] = weight_ok or onnx_ok
        item["onnx_ready"] = onnx_ok
        item["onnx_path"] = onnx_path.relative_to(ROOT).as_posix() if onnx_path else None
        item["onnx_size_mb"] = round(onnx_path.stat().st_size / 1024**2, 2) if onnx_path else None
        out.append(item)
    return out


# ----------------------------------------------------------------------------
# PyTorch 模型加载（EBike：YOLOv5 自定义结构；安全帽：modelscope 内置 DAMO-YOLO）
# ----------------------------------------------------------------------------
def _stub_modelscope_models_pkg() -> None:
    """绕过 modelscope.models.__init__（它在本机会因 transformers 版本检查失败）；
    只注册命名空间包，让 tinynas_detection 子模块可以正常导入。"""
    import modelscope

    if "modelscope.models" in sys.modules:
        return
    pkg = types.ModuleType("modelscope.models")
    pkg.__path__ = [str(Path(modelscope.__file__).parent / "models")]  # type: ignore[attr-defined]
    sys.modules["modelscope.models"] = pkg


def _load_ebike(spec: dict[str, Any]) -> Any:
    import torch

    eb_dir = EXTERNAL_DIR / "ebike"
    if str(eb_dir) not in sys.path:
        sys.path.insert(0, str(eb_dir))
    import models.yolo  # type: ignore  # noqa: F401  (unpickle 需要 models.yolo.Model)

    ckpt = torch.load(ROOT / spec["weight"], map_location="cpu", weights_only=False)
    net = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    net = (net.module if hasattr(net, "module") else net).float()
    net = net.fuse().eval()

    class EBikeWrapper(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: Any) -> Any:
            y = self.inner(x)
            return y[0] if isinstance(y, (tuple, list)) else y

    return EBikeWrapper(net).eval()


def _load_damoyolo(spec: dict[str, Any]) -> Any:
    import importlib.util

    import torch

    _stub_modelscope_models_pkg()
    from easydict import EasyDict

    model_dir = EXTERNAL_DIR / "safety_helmet"
    cfg_path = model_dir / "damoyolo.py"
    cfg_spec = importlib.util.spec_from_file_location("_m5_damoyolo_cfg", str(cfg_path))
    assert cfg_spec and cfg_spec.loader
    cfg_mod = importlib.util.module_from_spec(cfg_spec)
    cfg_spec.loader.exec_module(cfg_mod)
    cfg = EasyDict({k: v for k, v in vars(cfg_mod).items() if not k.startswith("__")})
    cfg.model.backbone.structure_file = str(model_dir / cfg.model.backbone.structure_file)

    from modelscope.models.cv.tinynas_detection.damo.base_models.backbones import build_backbone
    from modelscope.models.cv.tinynas_detection.damo.base_models.heads import build_head
    from modelscope.models.cv.tinynas_detection.damo.base_models.necks import build_neck

    backbone = build_backbone(cfg.model.backbone)
    neck = build_neck(cfg.model.neck)
    head = build_head(cfg.model.head)
    head.nms = False
    num_classes = int(cfg.model.head.num_classes)

    class DamoYoloNet(torch.nn.Module):
        def __init__(self, b: Any, n: Any, h: Any, nc: int) -> None:
            super().__init__()
            self.backbone, self.neck, self.head, self.nc = b, n, h, nc

        def forward(self, x: Any) -> Any:
            feats = self.backbone(x)
            feats = self.neck(feats)
            cls_scores, bbox_preds = self.head(feats)
            return torch.cat([bbox_preds, cls_scores[..., : self.nc]], dim=-1)

    net = DamoYoloNet(backbone, neck, head, num_classes)
    ckpt = torch.load(ROOT / spec["weight"], map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    state = {k.replace("module.", ""): v for k, v in state.items()}
    net.load_state_dict(state, strict=True)
    return net.eval()


def load_torch_model(model_id: str) -> Any:
    spec = spec_by_id(model_id)
    if spec["loader"] == "yolov5_custom":
        return _load_ebike(spec)
    if spec["loader"] == "damoyolo":
        return _load_damoyolo(spec)
    raise ValueError(f"模型 {model_id} 没有可加载的 PyTorch 权重（官方仅提供 ONNX）")


def model_hw(spec: dict[str, Any], imgsz: int) -> tuple[int, int]:
    if spec.get("input_hw"):
        h, w = spec["input_hw"]
        return int(h), int(w)
    return int(imgsz), int(imgsz)


# ----------------------------------------------------------------------------
# 测速与导出
# ----------------------------------------------------------------------------
def _sync(torch: Any, device: str) -> None:
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_torch(net: Any, hw: tuple[int, int], device: str, warmup: int, iters: int, torch: Any) -> dict[str, float]:
    h, w = hw
    x = torch.randn(1, 3, h, w, device=("cuda:" + device.split(",")[0] if device != "cpu" else "cpu"))
    net = net.to(x.device).eval()
    times: list[float] = []
    with torch.no_grad():
        for _ in range(max(1, warmup)):
            net(x)
        _sync(torch, device)
        for _ in range(iters):
            _sync(torch, device)
            t0 = time.perf_counter()
            net(x)
            _sync(torch, device)
            times.append((time.perf_counter() - t0) * 1000)
    arr = np.asarray(times, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {"mean_ms": mean_ms, "p95_ms": float(np.percentile(arr, 95)), "fps": 1000.0 / max(mean_ms, 1e-9)}


def _flush_cached_tensors(net: Any, device: Any) -> None:
    """部分模型（如 DAMO-YOLO 的 ZeroHead.mlvl_priors）会在 forward 里把普通张量属性缓存到当前设备，
    net.cpu() 不会搬它们；导出前统一挪到目标设备，避免设备不一致。"""
    import torch

    target = torch.device(device)
    for m in net.modules():
        for k, v in list(vars(m).items()):
            try:
                if isinstance(v, torch.Tensor):
                    setattr(m, k, v.to(target))
                elif isinstance(v, list) and any(isinstance(item, torch.Tensor) for item in v):
                    setattr(m, k, [item.to(target) if isinstance(item, torch.Tensor) else item for item in v])
            except Exception:  # noqa: BLE001
                pass


def _slim_inplace(path: Path, out: Path) -> bool:
    try:
        import onnxslim

        onnxslim.slim(str(path), str(out))
        return out.is_file() and out.stat().st_size > 0
    except Exception:  # noqa: BLE001 — 简化失败不影响导出
        return False


def _fp16_valid(path: Path) -> bool:
    """转换后的 FP16 模型必须能被 ONNX 官方校验并通过 ONNX Runtime 加载才算成功
    （部分含 Resize 上采样的结构转换后类型不匹配，此时回退到标准精度 FP32）。"""
    import onnx
    import onnxruntime as ort

    try:
        onnx.checker.check_model(str(path))
        ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return True
    except Exception:  # noqa: BLE001
        return False


def export_onnx(net: Any, hw: tuple[int, int], out_path: Path, half: bool, torch: Any, opset: int = 17) -> tuple[Path, bool]:
    """导出 ONNX；half=True 时再用 onnxconverter-common 转 FP16。返回 (路径, 是否真为 FP16)。"""
    import onnx

    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = hw
    raw = out_path.with_suffix(".raw.fp32.tmp.onnx")
    slim = out_path.with_suffix(".slim.tmp.onnx")
    fp16_tmp = out_path.with_suffix(".fp16.tmp.onnx")
    x = torch.randn(1, 3, h, w)
    net = net.cpu().eval()
    _flush_cached_tensors(net, "cpu")
    with torch.no_grad():
        torch.onnx.export(
            net, x, str(raw), opset_version=opset, do_constant_folding=True,
            input_names=["images"], output_names=["output"],
        )
    used_half = False
    if half:
        m32 = onnx.load(str(raw))
        for converter in ("onnxconverter_common", "onnxruntime"):
            try:
                if converter == "onnxconverter_common":
                    from onnxconverter_common import float16 as fp16_mod

                    m16 = fp16_mod.convert_float_to_float16(m32, keep_io_types=False)
                else:
                    from onnxruntime.transformers import float16 as ort_fp16

                    m16 = ort_fp16.convert_float_to_float16(m32, keep_io_types=False)
                onnx.save(m16, str(fp16_tmp))
                if _fp16_valid(fp16_tmp):
                    used_half = True
                    break
            except Exception:  # noqa: BLE001 — 换下一个转换器
                continue
        if used_half:
            slimmed_fp16 = out_path.with_suffix(".fp16slim.tmp.onnx")
            if _slim_inplace(fp16_tmp, slimmed_fp16) and _fp16_valid(slimmed_fp16):
                shutil.move(str(slimmed_fp16), str(out_path))
            else:
                shutil.move(str(fp16_tmp), str(out_path))
            slimmed_fp16.unlink(missing_ok=True)
        fp16_tmp.unlink(missing_ok=True)
    if not used_half:
        if _slim_inplace(raw, slim):
            shutil.move(str(slim), str(out_path))
        else:
            shutil.move(str(raw), str(out_path))
    raw.unlink(missing_ok=True)
    slim.unlink(missing_ok=True)
    return out_path, used_half


def make_ort_session(onnx_path: Path, device: str) -> Any:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if device != "cpu":
        providers: list[Any] = [("CUDAExecutionProvider", {"device_id": int(device.split(",")[0])}), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)


def measure_onnx(session: Any, input_name: str, shape: tuple[int, ...], dtype: Any, warmup: int, iters: int) -> dict[str, float]:
    x = np.random.default_rng(42).standard_normal(shape).astype(dtype)
    for _ in range(max(1, warmup)):
        session.run(None, {input_name: x})
    times: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        session.run(None, {input_name: x})
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.asarray(times, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {"mean_ms": mean_ms, "p95_ms": float(np.percentile(arr, 95)), "fps": 1000.0 / max(mean_ms, 1e-9)}


# ----------------------------------------------------------------------------
# 加速测速记录
# ----------------------------------------------------------------------------
def read_accel_runs() -> list[dict[str, Any]]:
    if not ACCEL_LOG.is_file():
        return []
    try:
        data = json.loads(ACCEL_LOG.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:  # noqa: BLE001
        return []


def append_accel_run(record: dict[str, Any], keep: int = 40) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    runs = read_accel_runs()
    runs.append(record)
    runs = runs[-keep:]
    ACCEL_LOG.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")


def hardware_name(torch: Any, device: str) -> str:
    if device != "cpu" and torch.cuda.is_available():
        return torch.cuda.get_device_name(int(device.split(",")[0]))
    import platform

    return f"CPU · {platform.processor() or platform.machine()}"