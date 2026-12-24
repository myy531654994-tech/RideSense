"""YOLO12s 专用训练入口：在 Tesla V100 (Volta sm_70) 上强制回退标准 SDPA。

手册：若 yolo12s.pt 在 V100 仍提示 SDPA/FlashAttention 异常，用本脚本启动。
用法: python members/m5_bench/train_v12.py
"""

import os

os.environ.setdefault("TORCH_BACKENDS_CUDA_ENABLE_FLASH_SDP", "0")
os.environ.setdefault("ULTRALYTICS_FLASH_ATTN", "0")

import torch

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]


if __name__ == "__main__":
    YOLO("yolo12s.pt").train(
        data=str(ROOT / "members" / "m5_bench" / "bench_data.yaml"),
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        seed=42,
        workers=4,
        project=str(ROOT / "results" / "m5"),
        name="V12s",
    )