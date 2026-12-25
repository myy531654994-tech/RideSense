"""V100 Volta (sm_70) 兼容入口：禁用 FlashAttention-2，回退 SDPA 训练 YOLO12s。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ["TORCH_BACKENDS_CUDA_ENABLE_FLASH_SDP"] = "0"
os.environ["ULTRALYTICS_FLASH_ATTN"] = "0"

import torch

if hasattr(torch.backends.cuda, "enable_flash_sdp"):
    torch.backends.cuda.enable_flash_sdp(False)
if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
    torch.backends.cuda.enable_mem_efficient_sdp(True)
if hasattr(torch.backends.cuda, "enable_math_sdp"):
    torch.backends.cuda.enable_math_sdp(True)

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(MODULE / "bench_data.yaml"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="V12s")
    args = parser.parse_args()

    pretrained = ROOT / "results" / "m5" / "pretrained" / "yolo12s.pt"
    pretrained.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(pretrained))
    model.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        amp=True,
        close_mosaic=10,
        patience=args.epochs,
        project=str(ROOT / "results" / "m5"),
        name=args.name,
        exist_ok=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
