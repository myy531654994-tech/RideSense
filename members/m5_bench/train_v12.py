import torch

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

from ultralytics import YOLO

if __name__ == "__main__":
    YOLO("yolo12s.pt").train(
        data="members/m5_bench/bench_data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        seed=42,
        project="results/m5",
        name="V12s",
    )
