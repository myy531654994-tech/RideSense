# members/m4_verify/verify.py — 成员 4 独立交付模块（供 members/m6_deploy/server.py 导入）
from pathlib import Path
from typing import Tuple, List
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[2]
CLS_WEIGHT = ROOT_DIR / "weights" / "stage2_cls_best.pt"
POSE_WEIGHT = ROOT_DIR / "weights" / "yolo26n-pose.pt"
_cls_model = None
_pose_model = None


def get_verify_status():
    """Return local asset availability without downloading or loading models."""
    return {
        "classifier_available": CLS_WEIGHT.is_file(),
        "pose_available": POSE_WEIGHT.is_file(),
    }


def _get_cls_model():
    """Load the classifier lazily, using only a locally provisioned weight."""
    global _cls_model
    if not CLS_WEIGHT.is_file():
        raise FileNotFoundError(f"缺少复核分类权重：{CLS_WEIGHT}")
    if _cls_model is None:
        _cls_model = YOLO(str(CLS_WEIGHT))
    return _cls_model


def _get_pose_model():
    """Load the pose model lazily without triggering an online download."""
    global _pose_model
    if not POSE_WEIGHT.is_file():
        raise FileNotFoundError(f"缺少双载姿态权重：{POSE_WEIGHT}")
    if _pose_model is None:
        _pose_model = YOLO(str(POSE_WEIGHT))
    return _pose_model


def verify_roi(crop_bgr, thresh: float = 0.5) -> Tuple[bool, float]:
    """
    二级 ROI 复核：过滤夕阳、红灯、白雾等一级误报框。
    参数:
        crop_bgr: OpenCV BGR 格式裁剪小图
        thresh:   认定为真实目标的最低概率阈值
    返回:
        (is_real: bool, real_score: float)
    """
    cls_model = _get_cls_model()
    if crop_bgr is None or crop_bgr.size == 0:
        raise ValueError("复核 ROI 为空，无法判断火情")

    res = cls_model.predict(crop_bgr, imgsz=224, verbose=False)[0]
    probs = res.probs
    top_name = str(res.names[int(probs.top1)]).lower()
    top_conf = float(probs.top1conf)

    # 兼容二分类文件夹名 fake_bg / real_fire
    if "fake" in top_name:
        real_score = 1.0 - top_conf
        return real_score >= thresh, round(real_score, 3)
    return top_conf >= thresh, round(top_conf, 3)


def count_riders(ebike_xyxy: List[float], img_bgr, kpt_conf: float = 0.3) -> int:
    """
    零样本姿态判定骑行人数（排除站立在车旁的路人）。
    参数:
        ebike_xyxy: 一级检出的电瓶车框 [x1, y1, x2, y2]
        img_bgr:    完整原图 (BGR)
        kpt_conf:   关键点最低置信度
    返回:
        有效骑行人数 (>=2 可判定为违规双载)
    """
    if img_bgr is None or img_bgr.size == 0:
        return 0
    ex1, ey1, ex2, ey2 = [float(v) for v in ebike_xyxy]
    ew, eh = max(ex2 - ex1, 1.0), max(ey2 - ey1, 1.0)
    h_img, w_img = img_bgr.shape[:2]

    # 向上外扩 0.85 * eh 覆盖骑行者躯干和头部
    rx1, ry1 = max(int(ex1 - 0.15 * ew), 0), max(int(ey1 - 0.85 * eh), 0)
    rx2, ry2 = min(int(ex2 + 0.15 * ew), w_img), min(int(ey2 + 0.05 * eh), h_img)
    roi = img_bgr[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return 0

    pose_model = _get_pose_model()
    res = pose_model.predict(roi, conf=0.30, verbose=False)[0]
    if res.keypoints is None or res.keypoints.data is None:
        return 0

    riders = 0
    for kpts in res.keypoints.data.tolist():  # shape: [17, 3] -> (x, y, conf)
        # 优先使用双髋 (COCO 索引 11, 12)，遮挡时退化用双肩 (5, 6)
        hip_xs = [kpts[i][0] + rx1 for i in (11, 12) if kpts[i][2] >= kpt_conf]
        shd_xs = [kpts[i][0] + rx1 for i in (5, 6) if kpts[i][2] >= kpt_conf]
        anchor_xs = hip_xs if hip_xs else shd_xs
        if not anchor_xs:
            continue
        cx = sum(anchor_xs) / len(anchor_xs)
        if (ex1 - 0.10 * ew) <= cx <= (ex2 + 0.10 * ew):
            riders += 1
    return riders


if __name__ == "__main__":
    import sys, cv2
    if len(sys.argv) < 2:
        print("用法: python verify.py <测试图片路径>")
        sys.exit(0)
    im = cv2.imread(sys.argv[1])
    ok, sc = verify_roi(im)
    cnt = count_riders([0, im.shape[0] * 0.35, im.shape[1], im.shape[0]], im)
    print(f"[verify_roi] is_real={ok}, real_score={sc}")
    print(f"[count_riders (示意全图下半框)] riders_count={cnt}")
