# -*- coding: utf-8 -*-
"""成员 3 · 本地推理小工具（不依赖 Flask，用于单图/批量自查与答辩截图）。

输出结构与全组 `/api/detect` 的 JSON 契约保持一致：
    detections[] = {class_id, class_name, confidence, bbox_xyxy, level}
    alerts[]     = {level, type, confidence, description}

用法：
    python members/m3_fire/infer_fire.py --source demo.jpg
    python members/m3_fire/infer_fire.py --source some_dir --conf 0.3 --verify
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

ROOT_DIR = Path(__file__).resolve().parents[2]
NAMES = {0: ("fire", "P0"), 1: ("smoke", "P0")}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_alerts(dets: list[dict]) -> list[dict]:
    out = []
    for d in dets:
        is_fire = d["class_name"] == "fire"
        out.append(
            {
                "level": "P0",
                "type": "fire_detected" if is_fire else "smoke_detected",
                "confidence": d["confidence"],
                "description": ("检测到明火核心区域" if is_fire else "检测到烟雾扩散区域")
                + ("（经二级复核确认）" if d.get("verified") else ""),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT_DIR / "weights/scene_b_best.pt"))
    ap.add_argument("--source", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--verify", action="store_true", help="调用成员4的 verify_roi 二次复核")
    ap.add_argument("--out-dir", default=str(ROOT_DIR / "results/m3/infer"))
    args = ap.parse_args()

    from ultralytics import YOLO

    src = Path(args.source)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"[ERR] {src} 下没有图片")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    verify_fn = None
    if args.verify:
        try:
            from members.m4_verify.verify import verify_roi  # 组内合并后可用的二级复核

            verify_fn = verify_roi
        except Exception:
            print("[WARN] 未找到 members.m4_verify.verify，跳过二级复核")

    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        res = model.predict(img, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        h, w = img.shape[:2]
        dets = []
        for b in res.boxes:
            cid = int(b.cls.item())
            if cid not in NAMES:
                continue
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            det = {
                "class_id": cid,
                "class_name": NAMES[cid][0],
                "confidence": round(float(b.conf.item()), 3),
                "bbox_xyxy": [round(v, 1) for v in (x1, y1, x2, y2)],
                "level": NAMES[cid][1],
            }
            if verify_fn is not None:
                pad = 0.25
                cw, ch = x2 - x1, y2 - y1
                crop = img[
                    max(0, int(y1 - pad * ch)) : min(h, int(y2 + pad * ch)),
                    max(0, int(x1 - pad * cw)) : min(w, int(x2 + pad * cw)),
                ]
                ok, score = verify_fn(crop)
                det["verified"] = bool(ok)
                det["verify_score"] = round(float(score), 4)
                if not ok:
                    continue
            dets.append(det)

        payload = {
            "code": 200,
            "message": "success",
            "scene": "fire",
            "model_file": str(Path(args.weights).relative_to(ROOT_DIR)) if Path(args.weights).is_absolute() else args.weights,
            "imgsz": args.imgsz,
            "source": str(p),
            "image_size": [w, h],
            "detections": dets,
            "alerts": build_alerts(dets),
        }
        out_img = out_dir / f"{p.stem}_pred.jpg"
        cv2.imwrite(str(out_img), res.plot())
        out_json = out_dir / f"{p.stem}_pred.json"
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{p.name}: {len(dets)} obj -> {out_img.name} / {out_json.name}")


if __name__ == "__main__":
    main()
