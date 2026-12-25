import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

# data_sni.py 和本文件同目录，直接复用里面的夜间模拟函数
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from data_sni import simulate_night_image  # noqa: E402

# ---- 实验参数（只在这里改，640 / 960 对比就改这一行）----
# 全部写成相对本文件的路径，源码里不出现任何盘符或绝对路径
IMGSZ_NOW = 640          # 当前实验的输入尺寸；做对比时改成 960
IMGSZ_LIST = (640, 960)  # 计划对比的尺寸列表
DATA_YAML = str(BASE / "scene_c.yaml")                 # 数据配置：同目录
WEIGHTS_NAME = "yolo26s.pt"   # 换成 yolov8s.pt 就能回到旧实验，只改这一行
WEIGHTS = str(BASE / ".." / ".." / WEIGHTS_NAME)       # 预训练权重：仓库根
RUN_TAG = Path(WEIGHTS_NAME).stem                       # 产物目录名里带上模型名（yolo26s）
PROJECT_DIR = str(BASE / ".." / ".." / "results" / "m2")  # 训练产物：仓库 results/m2


class VocLabelYOLODataset(YOLODataset):
    """直接吃 VOC 的 ImageSets/Main/*.txt（纯 id 列表），并映射到 labels_all 标签。

    1) 图片清单：yaml 里的 train/val 直接指向 ImageSets/Main/train.txt、test.txt。
       这些文件里只有 "0001" 这种纯 id，没有扩展名，官方 get_img_files 会按后缀把它
       们全过滤掉，所以这里接管解析：id + 数据集根 + JPEGImages/<id>.jpg。
       数据集根由 txt 自己的位置倒推（.../helmetdataset/ImageSets/Main/train.txt），
       整条链路不写死任何绝对路径，也不额外生成清单文件。
    2) 标签路径：官方只做 /images/ → /labels/ 的替换，VOC 目录名对不上，这里显式拼。
    """

    def get_img_files(self, img_path):
        if isinstance(img_path, (str, Path)):
            p = Path(img_path)
            if p.is_file() and p.suffix.lower() == ".txt":
                ids = [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
                if ids and all(not Path(i).suffix for i in ids):   # 纯 id 列表才走这里
                    root = p.parents[2]                            # ImageSets/Main/x.txt -> 数据集根
                    return [str(root / "JPEGImages" / f"{i}.jpg") for i in ids]
        return super().get_img_files(img_path)

    def get_label_files(self):
        if any(f"{os.sep}JPEGImages{os.sep}" in str(p) for p in self.im_files):
            self.label_files = [
                str(Path(p).with_suffix(".txt")).replace(
                    f"{os.sep}JPEGImages{os.sep}", f"{os.sep}labels_all{os.sep}"
                )
                for p in self.im_files
            ]
            return self.label_files
        return super().get_label_files()

    def _load_or_scan_cache(self, cache_path, cache_hash):
        # 标签缓存改放系统临时目录，避免往你的数据集目录里塞 labels_all.cache
        tmp = Path(tempfile.gettempdir()) / f"ridesense_labels_{cache_hash[:10]}.cache"
        return super()._load_or_scan_cache(tmp, cache_hash)


@contextmanager
def voc_label_patch():
    """临时把 ultralytics 内部用的 YOLODataset 换成上面的子类。

    build_yolo_dataset 里是直接引用模块全局的 YOLODataset，所以在建数据集的瞬间
    替换掉它，退出时还原，不必改动第三方库文件。
    """
    import ultralytics.data.build as build_mod

    original = build_mod.YOLODataset
    build_mod.YOLODataset = VocLabelYOLODataset
    try:
        yield
    finally:
        build_mod.YOLODataset = original


class NightAugTrainer(DetectionTrainer):
    """官方训练器 + 每张图过一遍 data_sni.simulate_night_image + VOC 标签路径修正。

    为什么不用 model.train(custom_aug=...)：
        ultralytics 的 train() 参数会拿 cfg/default.yaml 逐项校验，没有 custom_aug
        这个键，直接抛 SyntaxError: 'custom_aug' is not a valid YOLO argument。

    为什么不用往 dataset.transforms 里插变换：
        训练末段 dataset.close_mosaic() 会重建整条变换链，插进去的变换会被静默丢掉。

    为什么放在 preprocess_batch：
        进到这一步时图片已经被 LetterBox 压到 imgsz（640 或 960），所以夜间模拟是在
        “压缩后的图”上做的，既省算力，又保证两组实验的增强口径一致。只有训练走这里，
        验证集天然不受影响。
    """

    def build_dataset(self, img_path, mode="train", batch=None):
        with voc_label_patch():
            return super().build_dataset(img_path, mode, batch)

    def preprocess_batch(self, batch):
        img = batch["img"]
        # 进 super() 之前：CPU 上的 uint8 tensor，值域 0~255，通道顺序 BGR
        # （ultralytics 默认 bgr=0.0 不做通道交换，和 cv2 读进来的顺序一致）
        if isinstance(img, torch.Tensor) and img.dtype == torch.uint8:
            imgs = img.permute(0, 2, 3, 1).numpy()  # (B, H, W, C)
            for i in range(imgs.shape[0]):
                # 每张图都进一遍，50% 概率变夜晚图由函数内部决定
                imgs[i] = simulate_night_image(imgs[i])
            batch["img"] = torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2)
        return super().preprocess_batch(batch)


class VocLabelValidator(DetectionValidator):
    """验证器同样需要 VOC 标签路径修正（val 是独立进程，不共享训练器的数据类）。"""

    def build_dataset(self, img_path, mode="val", batch=None):
        with voc_label_patch():
            return super().build_dataset(img_path, mode, batch)


def build_model():
    """加载预训练权重，顺带把「版本太低 / 权重文件不存在」这两种常见坑提前说清楚。"""
    import ultralytics

    if not os.path.isfile(WEIGHTS):
        raise FileNotFoundError(f"找不到预训练权重：{WEIGHTS}")

    # yolo26 系列权重由 ultralytics 8.3.2 之后引入，太老的版本会报 Unknown model。
    def _ver(t):
        return tuple(int(x) for x in t.split(".") if x.isdigit())

    if Path(WEIGHTS_NAME).stem.startswith("yolo26") and _ver(ultralytics.__version__) < (8, 3, 2):
        raise RuntimeError(
            f"当前 ultralytics 版本 {ultralytics.__version__} 读不了 yolo26 权重，"
            "请先 pip install -U ultralytics（>=8.3.2）"
        )
    return YOLO(WEIGHTS)


def train_model(img_size: int, batch_size: int = 4):
    """
    :param img_size: 模型输入图片尺寸，例如 640
    :param batch_size: 批大小，960 显存吃紧就调小（如 2）
    """
    model = build_model()

    results = model.train(
        data=DATA_YAML,
        epochs=80,
        imgsz=img_size,
        batch=batch_size,
        project=PROJECT_DIR,  # 绝对路径，结果不受工作目录影响
        name=f"{RUN_TAG}_nightaug_imgsz_{img_size}",
        device=0,       # 没有GPU改成 device="cpu"
        workers=2,      # Windows 下多进程有问题就改 0
        trainer=NightAugTrainer,
    )
    # model.train() 返回的是 metrics，拿不到 save_dir；直接把 model 返回出去
    # 产物目录从 model.trainer.save_dir 取
    return model


def val_model(img_size: int, weight_path: str):
    """验证函数，验证集不要开启夜晚增强，自带val进度"""
    print(f"\n===== 开始验证，权重：{weight_path} =====")
    model = YOLO(weight_path)
    metrics = model.val(
        data=DATA_YAML,
        imgsz=img_size,   # 验证尺寸和训练保持一致，640/960 可比
        validator=VocLabelValidator,
        verbose=True      # 打开详细输出，包含验证进度、各类指标
    )
    # 打印关键指标
    print("\n===== 验证结果汇总 =====")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.p:.4f}")
    print(f"Recall: {metrics.box.r:.4f}")
    return metrics


def run_one(img_size: int, batch_size: int = 4):
    """跑一组 训练 + 验证，返回验证指标，便于 640 / 960 对比。"""
    model = train_model(img_size=img_size, batch_size=batch_size)
    best_weight = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best_weight.is_file():   # 训练中断/没存权重时别直接抛一大堆 traceback
        raise FileNotFoundError(f"训练没有产出 best.pt，去 save_dir 看一下：{best_weight}")
    return val_model(img_size, weight_path=str(best_weight))


if __name__ == "__main__":
    # 当前只跑 640。960 对比时把下面两行换成 run_one(960, batch_size=2)
    # 或者直接 for sz, bs in ((640, 4), (960, 2)): run_one(sz, bs)
    run_one(IMGSZ_NOW, batch_size=8)
