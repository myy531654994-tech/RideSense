import cv2
import numpy as np
import random
from config import Config
def simulate_night_image(img: np.ndarray) -> np.ndarray:
    """
    50% 概率模拟夜晚效果，返回图片
    :param img: BGR 格式原图（cv2读取）
    :return: 处理后图片，50% 返回原图，50% 返回夜晚模拟图
    """
    # 50% 不处理，直接返回原图
    if random.random() < 0.5:
        return img.copy()

    # 模拟夜间：降低亮度 + 轻微色偏，保留物体轮廓，适合头盔检测
    out = img.astype(np.float32)
    # 亮度衰减
    out = out * 0.35
    # 轻微偏蓝，夜晚色调
    out[:, :, 0] *= 1.15
    out[:, :, 1] *= 0.95
    out[:, :, 2] *= 0.85

    # 加少量高斯噪声，模拟暗光噪点
    noise = np.random.normal(0, 7, out.shape)
    out += noise

    # 限制范围 0~255
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out
if __name__ == "__main__":
    config = Config()
    img = cv2.imread(f"{config.data}/0001.jpg")
    night_img = simulate_night_image(img)
    cv2.imshow("res", night_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()