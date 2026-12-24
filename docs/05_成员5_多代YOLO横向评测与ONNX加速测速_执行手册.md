# 驭见（RideSense）· 成员 5 详细执行手册：多代 YOLO 横向评测与 ONNX 加速测速（极简 7 天零阻塞版）

> **你的角色**：模型选型横向 Benchmark 评测官 + FP16 ONNX 导出加速与 V100 帧率压测负责人  
> **核心理念**：**Day 1 立刻独立开工，完全不用等成员 1 切分数据！** 自己 1 分钟从 Roboflow 导一份 ~1,000 张现成 YOLO 格式公开数据集当独立基准集，用官方原生 CLI 公平跑完 **5 个模型横评**，再备好一键批量转 ONNX 测速工具。  
> **最终交货**：`weights/bench_v26n_fp16.onnx` + `export_and_bench.py` + 5 代 YOLO 帕累托对比图 + 全组权重 FPS 汇总表。

---

## 一、定位、零等待说明与 7 天个人节奏

### 1.1 你负责攻克答辩最核心的评分点
课程实战要求文件明确把 **“模型轻量化与精度平衡”** 和 **“AI Studio V100 推理速度 > 30FPS”** 列为答辩核心考点！你产出的 **5 代 YOLO 对比表 + 帕累托前沿散点图 + FP16 ONNX 加速对比**，就是全组最硬核的“选型依据与可行性证明”。

### 1.2 量化验收目标
| 指标项 | 达标建议线 | 说明 |
| :--- | :---: | :--- |
| 5 模型同条件横评 | **100% 跑通出表** | `yolov5su`, `yolov10s`, `yolo12s`, `yolo26n`, `yolo26s` |
| ONNX FP16 导出与测速 | **稳定 `≥ 30 FPS`** | Warmup 20 帧 + 连续 100 帧实测 |
| 批量交付工具 | **`export_and_bench.py` 可直接复用** | Day 4 一键给全组权重导 ONNX 测速 |

### 1.3 个人 7 天节奏表
| 天数 | 今日任务 | 当天产出 |
| :---: | :--- | :--- |
| **Day 1** | 搭 GPU 环境（V100 须关 FlashAttention）+ 下 ~1,000 张现成基准集 | `members/m5_bench/bench_data.yaml` + 验证环境 |
| **Day 2** | 依次跑完 5 个官方模型的公平对比训练（合计约 60~90 分钟） | 5 组权重与评估指标 |
| **Day 3** | 写好 `export_and_bench.py` 与 `plot_pareto.py` 出高清帕累托图 | 基准表 + 帕累托散点图 |
| **Day 4** | **30 分钟联调日**：一键批量导出成员 1/2/3/6 的 `.pt` 为 FP16 ONNX 并测速 | 全组生产 FPS 实测表 |
| **Day 5~6** | 写 2 分钟讲稿，发图和表给成员 1 填 PPT P13~P14 | PPT 页面定稿 |
| **Day 7** | 参与全组彩排与答辩 | 圆满交付 |

---

## 二、Step 1：拉取 Gitee 仓库 + 建个人分支 + 配 V100 环境（含 `YOLO12` 必看排错！）

> **你的 Gitee 分支**：`feat/m5-bench`  
> **你的专属文件夹**：`members/m5_bench/`（只改这里 + `weights/bench_v26n_fp16.onnx`，合并零冲突！）

```bash
# 拉取已初始化仓库（members/m5_bench/ 初始脚本、train_v12.py 与 YAML 已预置）
git clone https://gitee.com/my531654994/ridesense.git
cd ridesense
git checkout -b feat/m5-bench

mkdir -p members/m5_bench/report datasets/bench_data results/m5

# 安装依赖（二选一）
# 环境 A：飞桨 AI Studio V100（务必选 PyTorch GPU 镜像）
pip install -r requirements.txt
# 环境 B：本地有 NVIDIA GPU（先装 CUDA 版 PyTorch）
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# pip install -r requirements.txt

# ★ 极其关键！Tesla V100 (Volta sm_70) / RTX 20 系不支持 FlashAttention-2 (需 Ampere sm_80+)
# 在上述显卡跑 YOLO12 前必须加上下面两行（RTX 30/40 系原生支持）
export TORCH_BACKENDS_CUDA_ENABLE_FLASH_SDP=0
export ULTRALYTICS_FLASH_ATTN=0

python -c "import torch, ultralytics; print('CUDA:', torch.cuda.is_available(), '| CC:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'CPU', '| Ultralytics:', ultralytics.__version__)"
```
预期 `CC: (7, 0)` 即 Tesla V100 Volta 架构。> 之后的命令均在**仓库根目录 `ridesense/`** 下执行。**重要口径：5 个模型横评与 Day 4 全组权重 FPS 测速必须全部固定在同一张 GPU 上完成，并在汇总表与 PPT 中注明实测硬件型号。**

---

## 三、Step 2：准备独立基准数据集（1 分钟搞定，不等任何人）

1. 打开 **Roboflow Universe**：https://universe.roboflow.com/
2. 搜索 `electric bicycle`、`bicycle detection` 或 `helmet detection`，挑一个**已经切好 `train / valid / test`、图片总数在 800~1,500 张左右**的小数据集；
3. 点击 **Download Dataset** → 格式选 **`YOLOv8`** → 解压到 `datasets/bench_data/`；
4. 检查解压目录里自带的 `data.yaml`，确认 `train/val/test` 路径正确（另存为 `members/m5_bench/bench_data.yaml`，把 `path:` 改成 `./datasets/bench_data` 即可直接开跑！）。

```yaml
# members/m5_bench/bench_data.yaml 示例（类别数和名字直接沿用你下载包里的 data.yaml）
path: ./datasets/bench_data
train: train/images
val: valid/images
test: test/images

nc: 2
names: ['bicycle', 'ebike']
```

> **提示**：你的核心任务是**在同一份干净数据集上公平横向比较 5 代 YOLO 架构的“精度-参数量-速度”**，只要 5 个模型用的是同一份 `bench_data.yaml`、`seed=42`、`epochs=50`，实验就 100% 科学严谨！

---

## 四、Step 3：5 模型公平横向训练命令（控制变量）

全部固定 `data=members/m5_bench/bench_data.yaml`, `epochs=50`, `imgsz=640`, `device=0`, `seed=42`, `workers=4`：

```bash
# 1. YOLOv5s (ultralytics 现代兼容版 yolov5su.pt, 经典基准，预计 ~10-12 分钟)
yolo detect train model=yolov5su.pt data=members/m5_bench/bench_data.yaml epochs=50 imgsz=640 batch=32 device=0 seed=42 workers=4 project=results/m5 name=V5s

# 2. YOLOv10s (NMS-Free 代表，预计 ~12-15 分钟)
yolo detect train model=yolov10s.pt data=members/m5_bench/bench_data.yaml epochs=50 imgsz=640 batch=32 device=0 seed=42 workers=4 project=results/m5 name=V10s

# 3. YOLO12s (Area Attention 代表 — 务必带环境变量禁用 FlashAttention!)
TORCH_BACKENDS_CUDA_ENABLE_FLASH_SDP=0 ULTRALYTICS_FLASH_ATTN=0 \
yolo detect train model=yolo12s.pt data=members/m5_bench/bench_data.yaml epochs=50 imgsz=640 batch=16 device=0 seed=42 workers=4 project=results/m5 name=V12s

# 4. YOLO26n (极致轻量化边缘版，预计 ~8-10 分钟)
yolo detect train model=yolo26n.pt data=members/m5_bench/bench_data.yaml epochs=50 imgsz=640 batch=32 device=0 seed=42 workers=4 project=results/m5 name=V26n

# 5. YOLO26s (高精度与速度平衡主力，预计 ~12-15 分钟)
yolo detect train model=yolo26s.pt data=members/m5_bench/bench_data.yaml epochs=50 imgsz=640 batch=32 device=0 seed=42 workers=4 project=results/m5 name=V26s
```

> 若 `yolo12s.pt` 仍提示 SDPA/FlashAttention 异常，新建 `members/m5_bench/train_v12.py` 在最顶部强行关闭：
> ```python
> import torch
> torch.backends.cuda.enable_flash_sdp(False)
> torch.backends.cuda.enable_mem_efficient_sdp(True)
> torch.backends.cuda.enable_math_sdp(True)
> from ultralytics import YOLO
> YOLO("yolo12s.pt").train(data="members/m5_bench/bench_data.yaml", epochs=50, imgsz=640, batch=16, device=0, seed=42, project="results/m5", name="V12s")
> ```

### 统一在 `test` 集上评测获取公平指标
```bash
for tag in V5s V10s V12s V26n V26s; do
  yolo detect val model=results/m5/${tag}/weights/best.pt data=members/m5_bench/bench_data.yaml split=test imgsz=640 device=0 project=results/m5 name=eval_${tag}
done
```

---

## 五、Step 4：通用导出与测速工具（`export_and_bench.py`）

这个脚本既能测你自己 5 个模型的 PyTorch vs FP16 ONNX 速度，也能在 **Day 4 直接批量扫 `weights/*.pt` 给全组 4 位成员的最终权重一键导出并出 FPS 表！**

```python
# export_and_bench.py
# 用法 1 (单文件): python export_and_bench.py results/m5/V26n/weights/best.pt 640
# 用法 2 (批量目录): python export_and_bench.py weights/ 640
import sys
import time
from pathlib import Path
import numpy as np
from ultralytics import YOLO


def measure(model, imgsz: int, warmup: int = 20, iters: int = 100):
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(warmup):
        model.predict(dummy, imgsz=imgsz, verbose=False)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=imgsz, verbose=False)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return float(arr.mean()), float(np.percentile(arr, 95)), float(1000.0 / arr.mean())


def process_one(pt_path: Path, imgsz: int):
    print(f"\n========== {pt_path.name} (imgsz={imgsz}) ==========")
    pt_model = YOLO(str(pt_path))
    pt_mean, pt_p95, pt_fps = measure(pt_model, imgsz)
    pt_mb = pt_path.stat().st_size / (1024 ** 2)
    print(f"[PyTorch]   size={pt_mb:.2f}MB | mean={pt_mean:.2f}ms | p95={pt_p95:.2f}ms | FPS={pt_fps:.1f}")

    onnx_path = Path(pt_model.export(format="onnx", imgsz=imgsz, half=True, simplify=True, device=0))
    onnx_model = YOLO(str(onnx_path), task="detect")
    ox_mean, ox_p95, ox_fps = measure(onnx_model, imgsz)
    ox_mb = onnx_path.stat().st_size / (1024 ** 2)
    print(f"[ONNX FP16] size={ox_mb:.2f}MB | mean={ox_mean:.2f}ms | p95={ox_p95:.2f}ms | FPS={ox_fps:.1f}")
    print(f"[加速比]    体积缩减={(1 - ox_mb/pt_mb)*100:.1f}% | 速度提升={ox_fps/pt_fps:.2f}x")


if __name__ == "__main__":
    target = Path(sys.argv[1])
    imgsz = int(sys.argv[2]) if len(sys.argv) >= 3 else 640
    if target.is_dir():
        for p in sorted(target.glob("*.pt")):
            if "cls" in p.name or "pose" in p.name:
                continue  # 跳过分类和姿态权重
            process_one(p, imgsz)
    else:
        process_one(target, imgsz)
```

拷贝轻量化基准 ONNX 到交付路径：
```bash
python members/m5_bench/export_and_bench.py results/m5/V26n/weights/best.pt 640
cp results/m5/V26n/weights/best.onnx weights/bench_v26n_fp16.onnx
```

---

## 六、Step 5：横评汇总表 & 一键绘帕累托前沿散点图（`plot_pareto.py`）

### 6.1 5 代 YOLO 横向评测结果回填表
| 模型名称 | Params (M) | GFLOPs | `mAP@0.5` | `mAP@0.5:0.95` | PyTorch FPS | ONNX FP16 FPS | 是否 NMS-Free |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolov5su` | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | 否 |
| `yolov10s` | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | 是 |
| `yolo12s` | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | 否 |
| `yolo26n` | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | 可选 |
| `yolo26s` | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | _待填_ | 可选 |

*(Params 与 GFLOPs 在训练开始时终端会自动打印 `summary: ... layers, ... parameters, ... GFLOPs`)*

### 6.2 一键生成答辩王牌图（`plot_pareto.py`）
把实测数据填进 `DATA` 列表后运行，直接生成 `results/m5/pareto_yolo.png`：

```python
# plot_pareto.py — 精度 vs 延迟 vs 参数量（气泡大小）帕累托散点图
import matplotlib.pyplot as plt

# ★ 把你的真实实测值填进来: (模型名, 单帧延迟ms, mAP50百分比, 参数量M)
DATA = [
    ("YOLOv5s",  6.2, 85.4, 9.1),
    ("YOLOv10s", 5.8, 86.1, 8.0),
    ("YOLO12s",  9.5, 87.2, 9.3),
    ("YOLO26n",  3.1, 84.5, 2.6),
    ("YOLO26s",  5.2, 88.0, 9.5),
]

fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
for name, lat, map50, params in DATA:
    ax.scatter(lat, map50, s=params * 45, alpha=0.75, edgecolors="k", linewidths=1.0)
    ax.annotate(f"{name}\n({params}M)", (lat, map50), textcoords="offset points", xytext=(8, 4), fontsize=9)

ax.set_xlabel("V100 Inference Latency (ms)  ← 越靠左越快", fontsize=11)
ax.set_ylabel("mAP@0.5 (%)  ↑ 越靠上越准", fontsize=11)
ax.set_title("5-Model Fair Benchmark: Accuracy vs Latency vs Params", fontsize=13)
ax.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("results/m5/pareto_yolo.png")
print("帕累托图已保存 -> results/m5/pareto_yolo.png")
```

---

## 七、Step 6：Day 4 批量交付、ONNX 接入 Flask 与端到端接口压测

### 7.1 推送你的 Gitee 分支 + Day 4 拉取 `main` 批量导出测速
```bash
# 1. 提交你的个人目录与轻量化 ONNX 权重（脚本放 members/m5_bench/）
cp results/m5/pareto_yolo.png members/m5_bench/report/ 2>/dev/null || true
git add members/m5_bench/ weights/bench_v26n_fp16.onnx
git commit -m "feat(m5): add 5-model benchmark scripts, pareto plot and v26n onnx"
git push -u origin feat/m5-bench

# 2. Day 4 组长合并 6 个 PR 后，拉取最新 main 一键批量导出全组权重并测速
git checkout main && git pull origin main
python members/m5_bench/export_and_bench.py weights/ 640
```
把打印的**全组生产权重 PyTorch vs ONNX FP16 FPS 汇总表**直接截进答辩 PPT！

### 7.2 你的 Flask 整合接口规范（ONNX 零改代码替换 + HTTP 端到端压测）

成员 6 的 `server.py` 已内置自动后缀识别：当 `WEIGHT_PATHS` 中的权重文件从 `.pt` 改为你导出的 `.onnx` 时，Flask 会自动调用 `YOLO(wpath, task="detect")` 加载 ONNXRuntime 引擎，**响应 JSON 格式完全不变**，仅需通过以下 2 个接口字段核验是否加速生效：

1. **`GET http://127.0.0.1:5000/api/health`** 核验后端类型（预期返回 `"backend": "onnx"`）：
```json
{
  "code": 200,
  "status": "ok",
  "mock_mode": false,
  "verify_enabled": true,
  "scenes": {
    "elevator": {"model_file": "weights/scene_a_best.onnx", "backend": "onnx", "imgsz": 640},
    "night":    {"model_file": "weights/scene_night_best.pt", "backend": "pytorch", "imgsz": 640},
    "fire":     {"model_file": "weights/scene_b_best.pt", "backend": "pytorch", "imgsz": 640},
    "riding":   {"model_file": "weights/scene_c_best.pt", "backend": "pytorch", "imgsz": 960}
  }
}
```

2. **`POST http://127.0.0.1:5000/api/detect`** 端到端 HTTP 压测脚本（`bench_flask_api.py`）：
   同时测出**纯模型推理耗时**（响应里的 `inference_ms`）和**含网络+解码+JSON 序列化的端到端 HTTP 耗时**，答辩极其加分！
```python
# bench_flask_api.py — 压测 Flask /api/detect 端到端延迟与吞吐（先启动 server.py）
import sys
import time
import numpy as np
import requests

URL = "http://127.0.0.1:5000/api/detect"
SCENE = sys.argv[1] if len(sys.argv) >= 2 else "elevator"
IMG_PATH = sys.argv[2] if len(sys.argv) >= 3 else "test.jpg"
ITERS = 30

raw = open(IMG_PATH, "rb").read()
# 预热 5 次
for _ in range(5):
    requests.post(URL, data={"scene": SCENE, "conf": "0.35"}, files={"file": ("test.jpg", raw, "image/jpeg")}, timeout=30)

http_ms, infer_ms = [], []
for _ in range(ITERS):
    t0 = time.perf_counter()
    resp = requests.post(URL, data={"scene": SCENE, "conf": "0.35"}, files={"file": ("test.jpg", raw, "image/jpeg")}, timeout=30).json()
    http_ms.append((time.perf_counter() - t0) * 1000.0)
    infer_ms.append(resp.get("inference_ms", 0.0))

print(f"[{SCENE}] HTTP E2E mean={np.mean(http_ms):.1f}ms p95={np.percentile(http_ms, 95):.1f}ms | Model infer mean={np.mean(infer_ms):.1f}ms ({1000/np.mean(infer_ms):.1f} FPS)")
```

### 7.3 FAQ 排错
1. **导出 ONNX 报 `half=True is only compatible with GPU export`？**  
   说明当前命令没加 `device=0`，或者跑在 CPU 机器上。在 V100 上加上 `device=0`；若在 CPU 笔记本测试，把 `half=True` 改成 `half=False`。
2. **`onnxruntime-gpu` 提示退回 CPU 执行（速度变慢）？**  
   检查 `pip install onnxruntime-gpu` 版本是否匹配 CUDA，或在测速时运行 `python -c "import onnxruntime as ort; print(ort.get_available_providers())"` 看是否包含 `'CUDAExecutionProvider'`。
3. **老师问“为什么 `yolo26n` 比 `yolo26s` 掉了一点点精度，还是很有价值？”**  
   参考回答：“在云端 V100 上我们有充足算力选 `yolo26s` 追求高精度，但如果未来部署到社区物业的 Jetson Nano 或无 GPU 工控机边缘端，`yolo26n` 参数量仅约 `s` 版的 1/3，配合 FP16 ONNX 提速明显，非常适合算力受限场景。”

### 2 分钟答辩讲稿模板
> “我负责**多代 YOLO 公平横向评测与 FP16 ONNX 加速压测**。在独立公开基准集上，我们严格锁定 `imgsz=640、epochs=50、seed=42`，横评了 `yolov5su`、`yolov10s`、`yolo12s`、`yolo26n`、`yolo26s` 五个模型（其中针对 V100 Volta 架构不支持 FlashAttention-2 的限制，我们对 `yolo12s` 回退到了标准 SDPA 注意力）。通过帕累托前沿分析可见，`yolo26s` 在精度与速度间取得最佳平衡，而 `yolo26n` 展现出极佳的边缘轻量化潜力。随后我编写了 `export_and_bench.py` 对全组生产权重一键导出 FP16 ONNX，模型体积缩减约 **X%**，端到端吞吐达到 **Y FPS**，远超 1080P 30FPS 实时性红线。”
