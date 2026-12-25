"""成员 4：二级误报复核分类与零样本双载判定。

对外契约（成员 6 的 Flask 服务依赖以下函数）::

    from members.m4_verify.verify import verify_roi, count_riders, filter_riding_no_helmet

- ``verify_roi(crop_bgr, thresh=0.5) -> (is_real, real_score)``
- ``count_riders(ebike_xyxy, img_bgr, kpt_conf=0.3) -> int``
- ``filter_riding_no_helmet(head_xyxy, vehicle_boxes, ...) -> (is_rider, matched_vehicle_xyxy)``

本文件保持轻量导入，不在这里加载模型，避免 Flask 启动时占显存。
"""

from members.m4_verify.verify import count_riders, filter_riding_no_helmet, verify_roi

__all__ = [
    "verify",
    "verify_roi",
    "count_riders",
    "filter_riding_no_helmet",
    "crop_roi_init",
    "train_compare",
    "make_demo",
]
__version__ = "1.0.0"
