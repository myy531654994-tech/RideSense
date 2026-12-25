# -*- coding: utf-8 -*-
"""Generate 8 publication-grade Chinese visualization charts for RideSense PPT & Report."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

# Global style
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#F8FAFC"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["grid.color"] = "#E2E8F0"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.linewidth"] = 0.7

NAVY = "#0F172A"
BLUE = "#2563EB"
TEAL = "#0D9488"
CYAN = "#0284C7"
ORANGE = "#EA580C"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#64748B"
LIGHT_SLATE = "#94A3B8"
PURPLE = "#7C3AED"
GREEN = "#16A34A"

OUT_DIR = Path(__file__).resolve().parents[1] / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)


def chart_01_why_yolo26():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: 5-gen YOLO RTX 3060 GPU 640px 30ep benchmark
    models = ["YOLOv5su", "YOLOv10s", "YOLO12s", "YOLO26n\n(轻量前沿)", "YOLO26s\n(主力推荐)"]
    pt_ms = [8.67, 9.50, 12.36, 10.76, 10.87]
    onnx_ms = [6.41, 7.62, 9.16, 7.17, 8.15]
    params = [9.12, 8.07, 9.25, 2.53, 9.95]
    speedup = [1.35, 1.25, 1.35, 1.50, 1.33]

    x = np.arange(len(models))
    w = 0.34
    ax1.bar(x - w / 2, pt_ms, w, label="PyTorch GPU 延迟 (ms)", color="#94A3B8", zorder=3)
    b2 = ax1.bar(x + w / 2, onnx_ms, w, label="ONNX FP16 GPU 延迟 (ms)", color=TEAL, zorder=3)
    b2[3].set_color(BLUE)
    b2[4].set_color("#1D4ED8")

    for i, (p, o, sp, pm) in enumerate(zip(pt_ms, onnx_ms, speedup, params)):
        ax1.text(i - w / 2, p + 0.25, f"{p:.2f}", ha="center", va="bottom", fontsize=8.0, color="#475569")
        ax1.text(i + w / 2, o + 0.25, f"{o:.2f}\n({sp:.2f}×)", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color=BLUE if i in (3, 4) else TEAL)
        ax1.text(i, -1.9, f"{pm:.2f}M", ha="center", va="top", fontsize=8.0, color=NAVY,
                 bbox=dict(boxstyle="round,pad=0.18", fc="#E2E8F0", ec="none"))

    style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("单帧推理延迟 (ms，越低越快)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 16.5)
    ax1.set_title("五代 YOLO 同卡延迟与 ONNX FP16 加速比\n(RTX 3060 · 640px · 30 ep · datasets/scene_a)", fontsize=11.2, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
    ax1.annotate("帕累托最准\n2.53M · 7.17ms\n139.4 FPS · 93.52%",
                 xy=(3 + w / 2, 8.95), xytext=(2.55, 13.05),
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.4),
                 fontsize=7.7, fontweight="bold", color=BLUE,
                 bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec=BLUE, lw=0.9))

    # Right: 4 prod weights + bench_v26n_fp16 ONNX FP16 FPS
    w_labels = [
        "riding 骑行头盔\n(960px · 18.4 MB)",
        "fire 明火烟雾\n(640px · 18.3 MB)",
        "night 夜间专版\n(640px · 18.3 MB)",
        "elevator 电梯入梯\n(640px · 18.3 MB)",
        "bench_v26n 边缘版\n(640px · 4.76 MB)",
    ]
    fps_vals = [51.5, 81.5, 81.8, 106.5, 139.4]
    bar_cols = [TEAL, ORANGE, PURPLE, BLUE, GREEN]
    y = np.arange(len(w_labels))
    bars = ax2.barh(y, fps_vals, height=0.56, color=bar_cols, zorder=3)
    ax2.axvline(30.0, color=RED, linestyle="--", lw=1.6, zorder=4)
    ax2.text(30.0, 4.48, "30 FPS 实时线", color=RED, fontsize=8.0, fontweight="bold",
             va="bottom", ha="center",
             bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=RED, lw=0.6))

    for b, fv in zip(bars, fps_vals):
        ax2.text(fv + 2.5, b.get_y() + b.get_height() / 2, f"{fv:.1f} FPS",
                 va="center", ha="left", fontsize=9.2, fontweight="bold", color=NAVY)

    style_ax(ax2, grid_axis="x")
    ax2.set_yticks(y)
    ax2.set_yticklabels(w_labels, fontsize=9.0, fontweight="bold")
    ax2.set_xlim(0, 168)
    ax2.set_xlabel("FP16 ONNX 推理帧率 (FPS，越高越快 · RTX 3060 CUDAExecutionProvider)", fontsize=9.3, fontweight="bold", color=NAVY)
    ax2.set_title("全组生产权重 & 边缘版 FP16 ONNX 实测帧率\n(warmup=20 + 连续 100 帧 · 注: 生产权重于待机低频 210MHz 起步测得)", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)

    fig.suptitle("为什么选择 YOLO26？— RTX 3060 640px 五代公平横评与 ONNX FP16 实证", fontsize=13.8, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(OUT_DIR / "01_why_yolo26_benchmark.png", dpi=300)
    plt.close(fig)


def chart_02_all_models_overview():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.38, 1]})
    fig.patch.set_facecolor("white")

    names = [
        "场景 A · 电梯入梯\n(scene_a_best.pt)",
        "场景 Night · 夜间专版\n(scene_night_best.pt)",
        "场景 C · 骑行头盔全天候\n(scene_c_best.pt)",
        "场景 B · 明火烟雾无泄漏\n(scene_b_best.pt)",
        "二级复核分类器\n(stage2_cls_best.pt)",
    ]
    scores = [92.38, 89.87, 88.32, 77.46, 94.38]
    metric_lbls = [
        "mAP@0.5: 92.38% (ebike P 98.4%)",
        "test_night mAP@0.5: 89.87% (+10.36%)",
        "白天 88.32% · 夜增 85.17%",
        "框级 77.46% · 事件召回 90.4%/90.9%",
        "Top-1 Acc: 94.38% (D-Fire 子集)",
    ]
    colors = [BLUE, PURPLE, TEAL, ORANGE, GREEN]

    y = np.arange(len(names))[::-1]
    bars = ax1.barh(y, scores, height=0.56, color=colors, zorder=3)
    for bar, lbl in zip(bars, metric_lbls):
        w = bar.get_width()
        ax1.text(w + 1.0, bar.get_y() + bar.get_height() / 2, lbl,
                 va="center", ha="left", fontsize=8.6, fontweight="bold", color=NAVY)

    style_ax(ax1, grid_axis="x")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.1, fontweight="bold")
    ax1.set_xlim(0, 138)
    ax1.set_xlabel("核心评测精度指标 (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("各生产交付权重核心精度总览（全部达标）", fontsize=11.4, fontweight="bold", color=NAVY, pad=10)

    # Right: Model weight sizes (< 20 MB constraint)
    w_names = ["scene_a_best.pt", "scene_c_best.pt", "scene_night_best.pt", "scene_b_best.pt",
               "yolo26n-pose.pt", "bench_v26n_fp16.onnx", "stage2_cls_best.pt"]
    sizes = [19.38, 19.38, 19.37, 19.35, 7.51, 4.76, 3.04]
    w_colors = [BLUE, TEAL, PURPLE, ORANGE, CYAN, GREEN, "#059669"]
    y2 = np.arange(len(w_names))[::-1]
    bars2 = ax2.barh(y2, sizes, height=0.58, color=w_colors, zorder=3)
    ax2.axvline(20.0, color=RED, linestyle="--", lw=1.4, zorder=4)
    ax2.text(20.3, 6.2, "20 MB 轻量红线", color=RED, fontsize=8.5, fontweight="bold")
    for bar, sz in zip(bars2, sizes):
        if sz >= 18.0:
            ax2.text(sz - 0.5, bar.get_y() + bar.get_height() / 2, f"{sz:.2f} MB",
                     va="center", ha="right", fontsize=8.6, fontweight="bold", color="white")
        else:
            ax2.text(sz + 0.4, bar.get_y() + bar.get_height() / 2, f"{sz:.2f} MB",
                     va="center", ha="left", fontsize=8.8, fontweight="bold", color=NAVY)

    style_ax(ax2, grid_axis="x")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(w_names, fontsize=8.8, fontweight="bold")
    ax2.set_xlim(0, 26.5)
    ax2.set_xlabel("权重文件体积 (MB，全员 < 20 MB)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("全组 7 份交付权重轻量化体积对比", fontsize=11.4, fontweight="bold", color=NAVY, pad=10)

    fig.suptitle("RideSense（驭见）生产模型库精度与轻量化全景（柒思妙想战队）", fontsize=13.8, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(OUT_DIR / "02_all_models_overview.png", dpi=300)
    plt.close(fig)


def chart_03_scene_a_stress():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300)
    fig.patch.set_facecolor("white")

    conds = ["正常光照\n(Clean)", "低照度暗光\n(V×0.25+噪点)", "门开强逆光过曝\n(×1.6+50)", "暗光+局部遮挡\n(V×0.30+2遮挡)"]
    a1_map = [92.22, 60.39, 71.06, 70.32]
    a2_map = [92.38, 83.52, 92.03, 89.11]
    a1_rec = [85.24, 52.08, 80.31, 59.47]
    a2_rec = [87.07, 62.82, 86.30, 81.34]

    x = np.arange(len(conds))
    w = 0.35

    for ax, v1, v2, ylabel, title in [
        (ax1, a1_map, a2_map, "All-Class mAP@0.5 (%)", "全类别 mAP@0.5 鲁棒性对比"),
        (ax2, a1_rec, a2_rec, "ebike Recall (%)", "电动自行车 (ebike) 召回率对比"),
    ]:
        ax.bar(x - w / 2, v1, w, label="A1_base (无 Mosaic/亮度增强)", color="#EF4444", alpha=0.88, zorder=3)
        ax.bar(x + w / 2, v2, w, label="A2_aug (Mosaic+MixUp+hsv_v=0.6)", color=BLUE, zorder=3)
        for i, (y1, y2) in enumerate(zip(v1, v2)):
            delta = y2 - y1
            ax.text(i - w / 2, y1 + 1.0, f"{y1:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#B91C1C")
            ax.text(i + w / 2, y2 + 1.0, f"{y2:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=BLUE)
            ax.text(i, max(y1, y2) + 5.8, f"Δ +{delta:.1f}%", ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color=GREEN,
                    bbox=dict(boxstyle="round,pad=0.2", fc="#DCFCE7", ec="none"))
        style_ax(ax)
        ax.set_xticks(x)
        ax.set_xticklabels(conds, fontsize=9, fontweight="bold")
        ax.set_ylim(0, 109)
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold", color=NAVY)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
        ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    fig.suptitle("场景 A（电梯入梯违停）：A1 裸跑 vs A2 增强 4 工况压力测试 (100 Epochs, n=160)",
                 fontsize=13.5, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(OUT_DIR / "03_scene_a_stress_test.png", dpi=300)
    plt.close(fig)


def chart_04_scene_b_fire():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: Leak-free 80 pure-negative FP rate @ conf=0.35
    stages = [
        "一期 26n\n(无负/欠拟合)",
        "B1_v3_s\n(无负样本, 45ep)",
        "B2_v3_s\n(+19.5%负, 75ep)",
        "B2_v3_s +\nverify_roi 复核",
    ]
    fp_rates = [36.2, 26.2, 3.8, 1.2]
    fp_tags = ["29/80", "21/80", "3/80\n(-85.7%)", "1/80\n(-95.2%)"]
    bar_cols = [RED, AMBER, TEAL, GREEN]

    x = np.arange(len(stages))
    bars = ax1.bar(x, fp_rates, width=0.52, color=bar_cols, zorder=3)
    for b, fr, tg, col in zip(bars, fp_rates, fp_tags, bar_cols):
        ax1.text(b.get_x() + b.get_width() / 2, fr + 0.9, f"{fr:.1f}%\n{tg}",
                 ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=col)

    style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, 46)
    ax1.set_ylabel("80 张无泄漏纯负样本误报率 (%, conf=0.35)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_title("严格去泄漏纯负样本误报压测（已剔除 23 张旧泄漏图）", fontsize=11.0, fontweight="bold", color=NAVY, pad=10)

    # Right: Phase 1 (yolo26n 25ep) vs Phase 3 B2_v3_s (yolo26s 75ep)
    m_lbls = ["框级\nmAP@0.5", "fire\nAP@0.5", "smoke\nAP@0.5", "事件级\nfire R@0.35", "事件级\nsmoke R@0.35"]
    p1_vals = [49.40, 34.20, 64.59, 0.0, 0.0]
    p3_vals = [77.46, 72.08, 82.84, 90.43, 90.85]

    x2 = np.arange(len(m_lbls))
    w2 = 0.35
    ax2.bar(x2[:3] - w2 / 2, p1_vals[:3], w2, label="一期旧权重 (yolo26n, 25 ep)", color="#94A3B8", zorder=3)
    ax2.bar(x2[:3] + w2 / 2, p3_vals[:3], w2, label="现役 B2_v3_s (yolo26s, 75 ep, 无泄漏)", color=ORANGE, zorder=3)
    ax2.bar(x2[3:], p3_vals[3:], 0.44, label="事件级告警召回达标线 (≥90% / ≥85%)", color=GREEN, zorder=3)

    for i in range(3):
        v1, v2 = p1_vals[i], p3_vals[i]
        ax2.text(i - w2 / 2, v1 + 1.2, f"{v1:.1f}", ha="center", va="bottom", fontsize=8.2, color="#475569")
        ax2.text(i + w2 / 2, v2 + 1.2, f"{v2:.1f}\n(+{v2 - v1:.1f})", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color=ORANGE)
    for i in range(3, 5):
        v2 = p3_vals[i]
        ax2.text(i, v2 + 1.2, f"{v2:.2f}%\n达标", ha="center", va="bottom",
                 fontsize=8.4, fontweight="bold", color=GREEN)

    ax2.axhline(90.0, color=GREEN, linestyle="--", lw=1.1, alpha=0.7, zorder=2)
    style_ax(ax2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_lbls, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("独立 test 集指标 (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("场景 B 无泄漏三期跃升（5 分片 D-Fire, test 360 张）", fontsize=11.0, fontweight="bold", color=NAVY, pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.1)

    fig.suptitle("场景 B（明火烟雾消防）：5 分片无泄漏重训、事件级达标与二级复核抑误报", fontsize=13.5, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(OUT_DIR / "04_scene_b_fire_upgrade.png", dpi=300)
    plt.close(fig)


def chart_05_scene_c_helmet():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.patch.set_facecolor("white")

    # Left: scene_c_v2 3-way controlled ablation
    ab_names = ["C1_s_640\n(8.09ms · 19.4MB)", "C3_m_640\n(17.20ms · 42.0MB)", "C2_s_960\n(14.43ms · 19.4MB)"]
    ab_map50 = [88.66, 90.22, 90.91]
    ab_nh = [78.33, 83.68, 85.54]
    xa = np.arange(len(ab_names))
    wa = 0.34
    ax1.bar(xa - wa / 2, ab_map50, wa, label="mAP@0.5 (%)", color=BLUE, zorder=3)
    ax1.bar(xa + wa / 2, ab_nh, wa, label="no_helmet AP@0.5 (%)", color=TEAL, zorder=3)
    for i, (m, n) in enumerate(zip(ab_map50, ab_nh)):
        ax1.text(i - wa / 2, m + 0.8, f"{m:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=BLUE)
        ax1.text(i + wa / 2, n + 0.8, f"{n:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEAL)

    style_ax(ax1)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(ab_names, fontsize=8.6, fontweight="bold")
    ax1.set_ylim(68, 97)
    ax1.set_ylabel("scene_c_v2 清晰头口径 (%)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_title("三组消融：提分辨率 (s@960) 全面优于放大骨干 (m@640)", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    # Right: Production C4_allweather_plus on intact 191-img road CCTV
    metrics = ["白天\nmAP@0.5", "helmet\nAP@0.5", "no_helmet\nAP@0.5", "two_wheeler\nAP@0.5", "夜间暗图\nmAP@0.5", "夜间+增强\nmAP@0.5"]
    vals = [88.32, 91.20, 77.28, 96.48, 73.44, 85.17]
    cols = [BLUE, GREEN, ORANGE, CYAN, "#94A3B8", PURPLE]
    x2 = np.arange(len(metrics))
    bars = ax2.bar(x2, vals, width=0.56, color=cols, zorder=3)
    for i, (b, v) in enumerate(zip(bars, vals)):
        lbl = f"{v:.2f}%" if i != 5 else f"{v:.2f}%\n(+11.73%)"
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, lbl,
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY if i != 5 else PURPLE)
    ax2.axhline(86.0, color=ORANGE, linestyle="--", lw=1.2, zorder=2)
    ax2.text(4.0, 86.7, "86% 验收线", ha="center", color=ORANGE, fontsize=8.2, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", fc="#FFF7ED", ec="none"))

    style_ax(ax2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, fontsize=8.5, fontweight="bold")
    ax2.set_ylim(58, 104)
    ax2.set_ylabel("完整 191 张 test 集指标 (%)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_title("现役 C4_allweather_plus 全天候实测（完整未删框 + 夜增）", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)

    fig.suptitle("场景 C（骑行头盔全天候小目标）：三组消融与现役 C4_allweather_plus 实测",
                 fontsize=13.4, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(OUT_DIR / "05_scene_c_helmet_ablation.png", dpi=300)
    plt.close(fig)


def chart_06_scene_night():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.1), dpi=300, gridspec_kw={"width_ratios": [1.3, 1]})
    fig.patch.set_facecolor("white")

    # Left: 6 schemes on test_night mAP@0.5 & mAP@50-95
    schemes = [
        "(A) 普通版\n原图",
        "(A+) 普通版\n强加增强",
        "(B) 旧夜间版\n原图",
        "(B+) 旧夜间版\n强加增强",
        "(C0) 新N2_v2\n原图",
        "(C) 新N2_v2\n+自适应增强",
    ]
    map50 = [79.51, 68.93, 90.07, 70.67, 90.20, 89.87]
    map5095 = [55.08, 46.09, 67.08, 48.81, 66.89, 68.21]

    x = np.arange(len(schemes))
    w = 0.35
    b1 = ax1.bar(x - w / 2, map50, w, label="mAP@0.5 (%)", color=PURPLE, zorder=3)
    b2 = ax1.bar(x + w / 2, map5095, w, label="mAP@0.5:0.95 (%)", color="#A78BFA", zorder=3)
    b1[1].set_color(RED)
    b1[3].set_color(ORANGE)
    b1[5].set_color(BLUE)

    for i, (v1, v2) in enumerate(zip(map50, map5095)):
        ax1.text(i - w / 2, v1 + 1.0, f"{v1:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)
        ax1.text(i + w / 2, v2 + 1.0, f"{v2:.1f}", ha="center", va="bottom", fontsize=8.0, color="#475569")

    ax1.annotate("域失配陷阱！\n普通版强加增强暴跌 -10.6%",
                 xy=(1 - w / 2, 68.93), xytext=(0.4, 96.0),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.4),
                 fontsize=8.3, fontweight="bold", color=RED,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=RED))

    style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(schemes, fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("test_night 指标 (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("6 组方案域对齐消融（160 张真实感暗光图）", fontsize=11.2, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    # Right: Key ebike metrics (A vs B vs C)
    k_metrics = ["ebike AP@0.5", "ebike Recall", "ebike 均值置信"]
    va = [77.53, 73.61, 77.85]
    vb = [88.23, 77.41, 78.83]
    vc = [90.80, 86.81, 81.94]

    x2 = np.arange(len(k_metrics))
    w2 = 0.25
    ax2.bar(x2 - w2, va, w2, label="(A) 普通版原图", color="#94A3B8", zorder=3)
    ax2.bar(x2, vb, w2, label="(B) 旧夜间版原图", color="#A78BFA", zorder=3)
    ax2.bar(x2 + w2, vc, w2, label="(C) N2_v2 + 自适应增强", color=BLUE, zorder=3)

    for i in range(len(k_metrics)):
        ax2.text(i - w2, va[i] + 0.8, f"{va[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color="#475569")
        ax2.text(i, vb[i] + 0.8, f"{vb[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color=PURPLE)
        ax2.text(i + w2, vc[i] + 0.8, f"{vc[i]:.1f}\n(+{vc[i]-va[i]:.1f})", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color=BLUE)

    style_ax(ax2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(k_metrics, fontsize=9.2, fontweight="bold")
    ax2.set_ylim(50, 102)
    ax2.set_ylabel("百分比 (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("ebike 核心检出指标全面跃升", fontsize=11.2, fontweight="bold", color=NAVY, pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)

    fig.suptitle("场景 Night（夜间低照度）：训推对齐增强策略 (Adaptive Gamma + LAB CLAHE) 消融实证",
                 fontsize=13.2, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(OUT_DIR / "06_scene_night_ablation.png", dpi=300)
    plt.close(fig)


def chart_07_stage2_verify():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.15, 1]})
    fig.patch.set_facecolor("white")

    # Left: M4_n vs M4_s comparison
    cats = ["Top-1 准确率 (%)", "参数量 (M, ×10缩放展示)"]
    # Better: show Top-1 Acc bar + annotation for Params & CPU latency
    models = ["M4_n (yolo26n-cls)\n★ 最终部署", "M4_s (yolo26s-cls)\n对照模型"]
    acc = [94.38, 93.75]
    params = [1.53, 5.45]
    lat = [20.48, 19.14]

    x = np.arange(len(models))
    bars = ax1.bar(x, acc, width=0.45, color=[GREEN, "#94A3B8"], zorder=3)
    ax1.axhline(92.0, color=ORANGE, linestyle="--", lw=1.4, zorder=4)
    ax1.text(1.38, 92.25, "目标线 92%", ha="right", color=ORANGE, fontsize=9, fontweight="bold")

    for i, (a, p, l) in enumerate(zip(acc, params, lat)):
        ax1.text(i, a + 0.35, f"Top-1: {a:.2f}%\n参数量: {p:.2f}M\nCPU端到端: {l:.2f}ms",
                 ha="center", va="bottom", fontsize=9, fontweight="bold",
                 color=GREEN if i == 0 else "#475569",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDF4" if i == 0 else "#F1F5F9", ec="none"))

    style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax1.set_ylim(85, 100.5)
    ax1.set_ylabel("D-Fire 子集验证集 Top-1 Acc (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("二级复核分类器选型：M4_n 以 1/3.5 参数量胜出", fontsize=11.2, fontweight="bold", color=NAVY, pad=10)

    # Right: Confusion matrix for M4_n (160 val images)
    cm = np.array([[76, 4], [5, 75]])
    im = ax2.imshow(cm, cmap="Blues", vmin=0, vmax=85)
    labels = ["fake_bg\n(假火/背景)", "real_fire\n(真火/烟雾)"]
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax2.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("预测类别 (Predicted)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_ylabel("真实类别 (Ground Truth)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("M4_n 验证集混淆矩阵 (151/160 = 94.38%)", fontsize=11.2, fontweight="bold", color=NAVY, pad=10)

    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            pct = val / cm[r].sum() * 100
            txt_color = "white" if val > 45 else NAVY
            ax2.text(c, r, f"{val}\n({pct:.1f}%)", ha="center", va="center",
                     fontsize=12, fontweight="bold", color=txt_color)

    fig.suptitle("二级误报复核模块（成员 4）：轻量分类器选型与验证集表现", fontsize=13.5, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(OUT_DIR / "07_stage2_verify_cls.png", dpi=300)
    plt.close(fig)


def chart_08_architecture():
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec, tc="white", sub_c="#E2E8F0"):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                              facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=3)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=10, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=8.2, color=sub_c, zorder=4)

    def arrow(x1, y1, x2, y2, color=SLATE):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, shrinkA=2, shrinkB=2), zorder=2)

    # Layer 1: Clients
    box(2, 34, 18, 13, "工业视觉控制台", "frontend/ (:5000 / :8080)\n图片 / 视频 / 局域网实时监控", "#1E293B", "#0F172A")
    box(2, 16, 18, 12, "Gradio / API 调用", "webui.py (:7860) / curl\n梯控与安防大屏 REST 接入", "#334155", "#1E293B")

    # Layer 2: Flask Hub
    box(25, 22, 19, 20, "Flask 统一推理网关", "server.py (HTTP :5000 + HTTPS :5443)\n单份显存 · 自动自签名支持局域网摄像头\n私网白名单 · .pt/.onnx 自动切换", BLUE, "#1D4ED8")

    arrow(20.6, 40.5, 24.4, 35, BLUE)
    arrow(20.6, 22, 24.4, 28, BLUE)

    # Layer 3: 4 Scene Models
    scenes = [
        (49, 43, "elevator 电梯入梯", "scene_a_best.pt (640)\nebike P1 / bicycle INFO", "#0284C7", "#0369A1"),
        (49, 31, "night 夜间低照度", "Adaptive Gamma+CLAHE\nscene_night_best.pt (640)", PURPLE, "#6D28D9"),
        (49, 19, "fire 明火烟雾消防", "scene_b_best.pt (640 · B2_v3_s)\nfire P0 / smoke P0", ORANGE, "#C2410C"),
        (49, 7,  "riding 骑行头盔", "scene_c_best.pt (960 · 低照度增强)\nhelmet INFO / no_helmet P2", TEAL, "#0F766E"),
    ]
    for sx, sy, st, ss, sfc, sec in scenes:
        box(sx, sy, 21, 9.5, st, ss, sfc, sec)
        arrow(44.6, 32, sx - 0.6, sy + 4.75, sfc)

    # Layer 4: Stage-2 Verification & Alerts
    box(75, 36, 23, 13, "姿态双载判定 (verify=true)", "yolo26n-pose (960px 零样本)\nebike 骑乘人数 ≥2 → 追加 P2", "#ECFDF5", GREEN, tc=NAVY, sub_c="#334155")
    box(75, 20.5, 23, 12, "明火二级复核 (verify=true)", "stage2_cls_best.pt (Top-1 94.4%)\n80 无泄漏纯负压降至 1/80 (1.2%)", "#FFF7ED", ORANGE, tc=NAVY, sub_c="#334155")
    box(75, 5.5, 23, 11.5, "空间关联过滤 (verify=true)", "0.85×车高 有效骑行区过滤\n「有车才判头盔」剔除步行路人", "#F0FDFA", TEAL, tc=NAVY, sub_c="#334155")

    arrow(70.6, 47.5, 74.4, 44, GREEN)
    arrow(70.6, 35.5, 74.4, 40, GREEN)
    arrow(70.6, 23.5, 74.4, 26.5, ORANGE)
    arrow(70.6, 11.5, 74.4, 11.5, TEAL)

    # Bottom banner: Alert Levels
    banner = FancyBboxPatch((2, 0.8), 96, 3.2, boxstyle="round,pad=0.3,rounding_size=0.8",
                            facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=1.0, zorder=2)
    ax.add_patch(banner)
    ax.text(50, 2.4, "统一告警分级契约：  P0 紧急火情（fire / smoke）   |   P1 高危入梯（ebike）   |   P2 骑行违规（no_helmet / double_riding）   |   INFO 对照记录（bicycle / helmet）",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY, zorder=4)

    ax.text(50, 54.0, "RideSense（驭见）端到端系统总体架构与二级复核闭环", ha="center", va="center",
            fontsize=14, fontweight="bold", color=NAVY)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "08_system_architecture_pipeline.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    chart_01_why_yolo26()
    chart_02_all_models_overview()
    chart_03_scene_a_stress()
    chart_04_scene_b_fire()
    chart_05_scene_c_helmet()
    chart_06_scene_night()
    chart_07_stage2_verify()
    chart_08_architecture()
    print("All 8 charts generated in:", OUT_DIR)
