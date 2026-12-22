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
