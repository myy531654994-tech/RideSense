# 成员 5 环境检测报告

- 检测时间：2026-12-24T01:13:05-08:00
- 操作系统：Windows-10-10.0.26300-SP0（AMD64）
- Python：3.10.0
- 解释器：`C:\Users\23784\anaconda3\envs\dl_310\python.exe`

## 关键依赖

| 组件 | 版本 / 状态 |
| --- | --- |
| PyTorch | 2.7.1+cu128（CUDA 构建 12.8） |
| torchvision | 0.22.1+cu128 |
| Ultralytics | 8.4.248 |
| onnx | 1.23.2 |
| onnxruntime | 1.23.2 |
| Flask / flask-cors | 3.1.3 / 5.0.1 |
| numpy / matplotlib | 1.26.4 / 3.10.9 |

## GPU 与推理后端

- CUDA 可用：是（设备数 1）
- GPU 0：NVIDIA GeForce RTX 3060 Laptop GPU，显存 6.0 GB，Compute Capability 8.6
- ONNX Runtime 可用执行后端：TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider
- CUDAExecutionProvider：可用，GPU 上测 ONNX 会优先走 CUDA
