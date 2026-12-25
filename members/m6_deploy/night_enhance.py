"""夜间低照度自适应对比度增强（Adaptive Gamma + LAB CLAHE）。

设计目标：
- 在不拉爆局部路灯/车灯高光的前提下平滑抬升暗部亮度；
- 在 LAB 亮度通道 L 上做局部 CLAHE 增强，保留原有色彩信息；
- 单帧耗时约 1~2 ms，可直接嵌入 Flask 推理链路。
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def is_low_light(img_bgr: np.ndarray, l_threshold: float = 85.0) -> bool:
    """判断 BGR 图像是否处于低照度场景（LAB 亮度通道 L 均值低于阈值）。"""
    if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
        return False
    l_ch = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    return float(l_ch.mean()) < l_threshold


def enhance_night_image(img_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """对夜间低照度 BGR 图像执行自适应 Gamma 提亮与 LAB CLAHE 局部对比度增强。

    Returns
    -------
    (enhanced_bgr, applied)
        输入为空时原样返回 ``(img_bgr, False)``；正常增强后返回 ``(enhanced_bgr, True)``。
    """
    if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
        return img_bgr, False

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    mean_l = float(l_ch.mean())

    work = img_bgr
    if mean_l < 115.0:
        safe_l = max(mean_l, 15.0)
        gamma = float(np.clip(math.log(120.0 / 255.0) / math.log(safe_l / 255.0), 0.45, 0.95))
        lut = np.array(
            [min(255, int(round(((i / 255.0) ** gamma) * 255.0))) for i in range(256)],
            dtype=np.uint8,
        )
        work = cv2.LUT(img_bgr, lut)
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)

    if mean_l < 85.0:
        clip_limit = 2.6
    elif mean_l < 130.0:
        clip_limit = 2.0
    else:
        clip_limit = 1.4

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enh, a_ch, b_ch = cv2.split(lab)
    l_enh = clahe.apply(l_enh)
    enhanced = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return enhanced, True
