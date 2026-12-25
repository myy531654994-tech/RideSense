"""读取 members/m5_bench/report/benchmark.json 绘制答辩级 300 DPI 中文图表。

输出（全部位于 members/m5_bench/report/）：
  - pareto_yolo.png / pareto.png : 五代 YOLO 帕累托前沿散点图（精度 × 延迟 × 参数量）
  - map_comparison.png           : 五代 YOLO mAP@0.5 / mAP@0.5:0.95 对比柱状图
  - fps_comparison.png           : PyTorch vs ONNX FP16 GPU FPS 对比图（含 30 FPS 达标线）
  - params_comparison.png        : 参数量（M）与 GFLOPs@640 对比图
  - ppt_model_selection.png      : 宽屏双栏 PPT 专用图（左：帕累托前沿；右：YOLO26s 胜 YOLOv5s & 胜 YOLO26n 多维选型依据）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


def setup_font() -> None:
    candidates = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
        "WenQuanYi Micro Hei", "PingFang SC", "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [name for name in candidates if name in available]
    if chosen:
        plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


setup_font()

MODULE = Path(__file__).resolve().parent
REPORT_DIR = MODULE / "report"

DISPLAY = {
    "yolov5su": "YOLOv5s",
    "yolov10s": "YOLOv10s",
    "yolo12s": "YOLO12s",
    "yolo26n": "YOLO26n",
    "yolo26s": "YOLO26s",
}
COLOR_MAP = {
    "yolov5su": "#64748b",
    "yolov10s": "#d97706",
    "yolo12s": "#7c3aed",
    "yolo26n": "#0d9488",
    "yolo26s": "#2563eb",
}


def load_records() -> list[dict[str, Any]]:
    path = REPORT_DIR / "benchmark.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [r for r in data if r.get("status") == "evaluated"]


def pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """延迟越低、mAP@0.5 越高越好；返回全部非支配前沿点（按延迟升序）。"""
    ordered = sorted(points, key=lambda p: (p["latency"], -p["map50"]))
    front: list[dict[str, Any]] = []
    best_map = -1.0
    for p in ordered:
        if p["map50"] > best_map + 1e-6:
            front.append(p)
            best_map = p["map50"]
    return front


def prepare_points(records: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    pts = []
    for r in records:
        lat = r.get("onnx_mean_ms") if metric == "onnx" else r.get("pt_mean_ms")
        fps = r.get("onnx_fps") if metric == "onnx" else r.get("pytorch_fps")
        if lat is None or r.get("map50") is None:
            continue
        pts.append({
            "raw": r["model"],
            "name": DISPLAY.get(r["model"], r["model"]),
            "latency": float(lat),
            "fps": float(fps) if fps else 1000.0 / float(lat),
            "map50": float(r["map50"]) * 100.0,
            "map50_95": float(r.get("map50_95") or 0) * 100.0,
            "prec_pct": float(r.get("precision") or 0) * 100.0,
            "recall_pct": float(r.get("recall") or 0) * 100.0,
            "ebike_ap50": float(r.get("ebike_ap50") or 0) * 100.0,
            "params": float(r.get("params_m") or 0),
            "gflops": float(r.get("gflops") or 0),
            "pt_fps": float(r.get("pytorch_fps") or 0),
            "onnx_fps": float(r.get("onnx_fps") or 0),
            "speedup": float(r.get("speedup") or 0),
            "hardware": r.get("hardware", ""),
            "epochs": r.get("epochs", ""),
            "imgsz": r.get("imgsz", 640),
            "precision": str(r.get("precision_mode") or "fp16").upper(),
        })
    return pts


def style_axes(ax: Any, grid_axis: str = "both") -> None:
    ax.set_facecolor("#ffffff")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.45, color="#cbd5e1")
    ax.tick_params(colors="#334155", labelsize=10)


def draw_pareto_on_ax(ax: Any, pts: list[dict[str, Any]], title: str, show_subtitle: str = "") -> None:
    front = pareto_frontier(pts)
    front_set = {p["raw"] for p in front}

    # 30 FPS 实时参考线 (33.3 ms) — 仅当横轴接近时才画，避免拉宽 X 轴
    xs = [p["latency"] for p in pts]
    ys = [p["map50"] for p in pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_pad = max((x_max - x_min) * 0.24, 1.2)
    y_pad = max((y_max - y_min) * 0.35, 1.8)
    ax.set_xlim(max(0.0, x_min - x_pad), x_max + x_pad)
    ax.set_ylim(max(0.0, y_min - y_pad), min(100.0, y_max + y_pad))

    # 帕累托前沿阶梯/折线
    if len(front) >= 2:
        fx = [p["latency"] for p in front]
        fy = [p["map50"] for p in front]
        ax.plot(fx, fy, linestyle="--", linewidth=2.0, color="#2563eb", alpha=0.75, zorder=2,
                label="帕累托前沿（非支配最优解）")

    # 气泡大小映射到参数量，避免过大遮挡
    for p in pts:
        is_front = p["raw"] in front_set
        color = COLOR_MAP.get(p["raw"], "#475569")
        size = 110 + p["params"] * 38
        ax.scatter(
            p["latency"], p["map50"],
            s=size,
            color=color,
            alpha=0.92 if is_front else 0.58,
            edgecolors="#0f172a" if is_front else "#475569",
            linewidths=2.0 if is_front else 1.0,
            zorder=4 if is_front else 3,
        )

    # 智能错位标注（避免任何文字重叠）
    placed: list[tuple[float, float]] = []
    # 按 (map50, latency) 排序
    sorted_pts = sorted(pts, key=lambda p: (p["latency"], p["map50"]))
    offsets_pool = [
        (0, 22, "center", "bottom"),
        (0, -24, "center", "top"),
        (18, 16, "left", "bottom"),
        (-18, 16, "right", "bottom"),
        (18, -18, "left", "top"),
        (-18, -18, "right", "top"),
    ]
    x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
    y_span = ax.get_ylim()[1] - ax.get_ylim()[0]
    for p in sorted_pts:
        role = ""
        if p["raw"] == "yolo26n":
            role = " [前沿 · 精度最高]"
        elif p["raw"] == "yolov5su":
            role = " [前沿 · 延迟最低]"
        elif p["raw"] == "yolo26s":
            role = " [主力推荐 · P第一]"
        txt = f"{p['name']}{role}\n{p['map50']:.2f}% · {p['latency']:.2f}ms ({p['params']:.1f}M)"
        if p["raw"] == "yolo26s":
            txt = f"{p['name']}{role}\n{p['map50']:.2f}% · {p['latency']:.2f}ms | 50-95:{p['map50_95']:.1f}%"

        manual_offsets = {
            "yolov5su": (16, -24, "left", "top"),
            "yolo26n": (18, 16, "left", "bottom"),
            "yolo26s": (10, 18, "center", "bottom"),
            "yolov10s": (14, -22, "left", "top"),
            "yolo12s": (-16, -22, "right", "top"),
        }
        dx, dy, ha, va = manual_offsets.get(p["raw"], offsets_pool[0])
        is_star = p["raw"] in ("yolo26n", "yolo26s")
        ax.annotate(
            txt,
            (p["latency"], p["map50"]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha, va=va,
            fontsize=9.0 if is_star else 8.4,
            fontweight="bold" if is_star else "normal",
            color="#0f172a" if is_star else "#334155",
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor="#eff6ff" if p["raw"] == "yolo26s" else ("#f0fdfa" if p["raw"] == "yolo26n" else "#f8fafc"),
                edgecolor=COLOR_MAP.get(p["raw"], "#94a3b8"),
                linewidth=1.1 if is_star else 0.7,
                alpha=0.92,
            ),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8),
            zorder=5,
        )

    ax.set_xlabel("ONNX FP16 单帧推理延迟（ms）  ← 越靠左越快", fontsize=10.5, fontweight="bold", color="#1e293b", labelpad=8)
    ax.set_ylabel("测试集 mAP@0.5（%）  ↑ 越靠上越准", fontsize=10.5, fontweight="bold", color="#1e293b", labelpad=8)
    full_title = title + (f"\n{show_subtitle}" if show_subtitle else "")
    ax.set_title(full_title, fontsize=11.6, fontweight="bold", color="#0f172a", pad=14)
    style_axes(ax)
    if len(front) >= 2:
        ax.legend(loc="lower left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9)
    ax.text(
        0.02, 0.96, "气泡面积 ∝ 参数量（M） · 黑色粗描边 = 帕累托前沿",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=8.2, color="#475569",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#e2e8f0", alpha=0.9),
    )


def save_fig(fig: Any, paths: list[Path]) -> None:
    for p in paths:
        fig.savefig(p, dpi=300, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def draw_map_bar(pts: list[dict[str, Any]], subtitle: str) -> None:
    names = [p["name"] for p in pts]
    m50 = [p["map50"] for p in pts]
    m95 = [p["map50_95"] for p in pts]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=300)
    b1 = ax.bar(x - w / 2, m50, w, label="mAP@0.5（常规检测精度）", color="#2563eb", edgecolor="#1d4ed8", linewidth=0.5)
    b2 = ax.bar(x + w / 2, m95, w, label="mAP@0.5:0.95（严苛定位精度）", color="#0d9488", edgecolor="#0f766e", linewidth=0.5)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("精度（%）  ↑ 越高越好", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, min(110, max(m50) + 14))
    ax.set_title(f"五代 YOLO 同条件测试集精度对比\n{subtitle}", fontsize=11.8, fontweight="bold", pad=28)
    style_axes(ax, grid_axis="y")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=9.2)
    save_fig(fig, [REPORT_DIR / "map_comparison.png"])


def draw_fps_bar(pts: list[dict[str, Any]], subtitle: str) -> None:
    names = [p["name"] for p in pts]
    pt_fps = [p["pt_fps"] for p in pts]
    ox_fps = [p["onnx_fps"] for p in pts]
    speedups = [p["speedup"] for p in pts]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.8, 5.3), dpi=300)
    b1 = ax.bar(x - w / 2, pt_fps, w, label="PyTorch GPU (.pt)", color="#94a3b8")
    b2 = ax.bar(x + w / 2, ox_fps, w, label="ONNX FP16 GPU (.onnx)", color="#2563eb")
    for b in b1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.2, color="#475569")
    for b, sp in zip(b2, speedups):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}\n({sp:.2f}×)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1d4ed8")
    ax.axhline(30, color="#dc2626", linestyle="--", linewidth=1.6, zorder=4, label="实时达标线 30 FPS")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("推理帧率 FPS（frame/s）  ↑ 越高越快", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(max(ox_fps), max(pt_fps), 40) * 1.18)
    ax.set_title(f"五代 YOLO 同卡推理速度对比（PyTorch vs ONNX FP16）\n{subtitle}", fontsize=11.8, fontweight="bold", pad=28)
    style_axes(ax, grid_axis="y")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize=9.0)
    save_fig(fig, [REPORT_DIR / "fps_comparison.png"])


def draw_params_bar(pts: list[dict[str, Any]], subtitle: str) -> None:
    names = [p["name"] for p in pts]
    params = [p["params"] for p in pts]
    flops = [p["gflops"] for p in pts]
    x = np.arange(len(names))
    w = 0.36
    fig, ax1 = plt.subplots(figsize=(9.6, 5.1), dpi=300)
    ax2 = ax1.twinx()
    b1 = ax1.bar(x - w / 2, params, w, label="参数量 Params (M)", color="#2563eb", alpha=0.9)
    b2 = ax2.bar(x + w / 2, flops, w, label="计算量 GFLOPs@640", color="#0d9488", alpha=0.88)
    for b in b1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.2, f"{h:.2f}M", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1e3a8a")
    for b in b2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#115e59")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("参数量（M） ↓ 越小越轻", fontsize=10.5, fontweight="bold", color="#1e3a8a")
    ax2.set_ylabel("计算量（GFLOPs@640） ↓ 越小越省算力", fontsize=10.5, fontweight="bold", color="#115e59")
    ax1.set_ylim(0, max(params) * 1.25)
    ax2.set_ylim(0, max(flops) * 1.25)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.38, color="#cbd5e1")
    ax1.set_title(f"五代 YOLO 模型规模与计算量对比\n{subtitle}", fontsize=11.8, fontweight="bold", pad=28)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=9.0)
    save_fig(fig, [REPORT_DIR / "params_comparison.png"])


def draw_ppt_dual_panel(pts: list[dict[str, Any]], subtitle: str) -> None:
    """宽屏双栏 PPT 专用图：左=五代 YOLO 帕累托前沿；右=YOLO26s 胜 YOLOv5s（左区）与胜 YOLO26n（右区）选型实证。"""
    by_raw = {p["raw"]: p for p in pts}
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.6, 6.0), dpi=300, gridspec_kw={"width_ratios": [1.10, 1.12]})
    fig.patch.set_facecolor("#ffffff")

    short_sub = f"{pts[0]['hardware']} · {pts[0]['imgsz']}px · {pts[0]['epochs']} ep · ONNX {pts[0]['precision']}"
    draw_pareto_on_ax(axL, pts, "（左）五代 YOLO 帕累托前沿：精度 vs 延迟", short_sub)

    p_v5 = by_raw.get("yolov5su")
    p_n = by_raw.get("yolo26n")
    p_s = by_raw.get("yolo26s")
    if p_v5 and p_n and p_s:
        cats = [
            "电梯横评\nmAP@50-95",
            "电梯横评\nPrecision",
            "电梯横评\nRecall",
            "明火实测\nmAP@0.5*",
            "明火负样本\n不误报率*",
        ]
        # 左区 (x=0,1,2)：同口径 scene_a 30ep 三柱对比（v5s / 26n / 26s）
        x_left = np.array([0.0, 1.0, 2.0])
        w3 = 0.25
        v5_left = [p_v5["map50_95"], p_v5["prec_pct"], p_v5["recall_pct"]]
        n_left = [p_n["map50_95"], p_n["prec_pct"], p_n["recall_pct"]]
        s_left = [p_s["map50_95"], p_s["prec_pct"], p_s["recall_pct"]]

        # 右区 (x=3,4)：复杂明火实测两柱对比（旧 26n 25ep vs 现役 B2_v3_s 26s 75ep + verify_roi）
        x_right = np.array([3.0, 4.0])
        w2 = 0.30
        n_right = [49.40, 63.75]
        s_right = [77.46, 98.75]

        bv5 = axR.bar(x_left - w3, v5_left, w3,
                      label=f"YOLOv5s ({p_v5['gflops']:.1f}G · {p_v5['onnx_fps']:.0f} FPS)",
                      color="#64748b", alpha=0.90)
        bn_l = axR.bar(x_left, n_left, w3,
                       label=f"YOLO26n ({p_n['gflops']:.1f}G · {p_n['onnx_fps']:.0f} FPS)",
                       color="#0d9488", alpha=0.90)
        bs_l = axR.bar(x_left + w3, s_left, w3,
                       label=f"YOLO26s ({p_s['gflops']:.1f}G · {p_s['onnx_fps']:.0f} FPS)",
                       color="#2563eb", alpha=0.95)

        bn_r = axR.bar(x_right - w2 / 2, n_right, w2, color="#0d9488", alpha=0.90)
        bs_r = axR.bar(x_right + w2 / 2, s_right, w2, color="#2563eb", alpha=0.95)

        # 左区标注（单行紧凑防碰撞，26s 显示相对 YOLOv5s 增量）
        for b in bv5:
            h = b.get_height()
            axR.text(b.get_x() + b.get_width() / 2 - 0.015, h + 1.4, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.0, color="#475569", fontweight="bold")
        for b in bn_l:
            h = b.get_height()
            axR.text(b.get_x() + b.get_width() / 2 - 0.02, h + 1.4, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.0, color="#0f766e", fontweight="bold")
        for b, vv5, vs in zip(bs_l, v5_left, s_left):
            h = b.get_height()
            diff = vs - vv5
            sign = "+" if diff >= 0 else ""
            axR.text(b.get_x() + b.get_width() / 2 + 0.045, h + 1.4, f"{h:.1f}%\n({sign}{diff:.1f})",
                     ha="center", va="bottom", fontsize=6.9, color="#1d4ed8", fontweight="bold")

        # 右区标注（26s 显示相对 26n 增量）
        for b in bn_r:
            h = b.get_height()
            axR.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=7.5, color="#0f766e", fontweight="bold")
        for b, vn, vs in zip(bs_r, n_right, s_right):
            h = b.get_height()
            diff = vs - vn
            sign = "+" if diff >= 0 else ""
            axR.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.1f}%\n({sign}{diff:.1f})",
                     ha="center", va="bottom", fontsize=7.4, color="#1d4ed8", fontweight="bold")

        # 分区虚线与顶部胶囊标签
        axR.axvline(2.5, color="#cbd5e1", linestyle=":", linewidth=1.3, zorder=1)
        axR.text(1.0, 114.5, "同口径电梯横评：26s 三项全面胜 v5s",
                 ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1e3a8a",
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=0.9))
        axR.text(3.5, 114.5, "复杂明火：26s 胜 26n",
                 ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0f766e",
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#f0fdfa", edgecolor="#5eead4", linewidth=0.9))

        axR.set_xticks(np.arange(len(cats)))
        axR.set_xticklabels(cats, fontsize=8.8, fontweight="bold")
        axR.set_ylim(0, 124)
        axR.set_ylabel("指标百分比（%）  ↑ 越高越好", fontsize=10.5, fontweight="bold", color="#1e293b")
        axR.set_title("（右）为什么主力检测选 YOLO26s？\n定位/P/R 全面胜 YOLOv5s，复杂明火显著胜 YOLO26n", fontsize=11.4, fontweight="bold", color="#0f172a", pad=28)
        style_axes(axR, grid_axis="y")
        axR.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False, fontsize=8.2, columnspacing=1.0)
        axR.text(
            0.0, -0.17,
            "* 前3项括号为 YOLO26s 相对 YOLOv5s 增量（左图已示 mAP@0.5）；后2项为 m3 明火实测：旧 26n 25轮 vs 现役 B2_v3_s 26s 75轮（+verify_roi 误报 29/80→1/80）。",
            transform=axR.transAxes, ha="left", va="top", fontsize=7.2, color="#64748b",
        )

    plt.tight_layout(w_pad=3.0)
    save_fig(fig, [REPORT_DIR / "ppt_model_selection.png"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=["onnx", "pytorch"], default="onnx")
    args = parser.parse_args()

    records = load_records()
    pts = prepare_points(records, args.metric)
    if not pts:
        raise RuntimeError("benchmark.json 中无有效 evaluated 记录，请先运行 run_benchmark.py 和 export_and_bench.py")

    hw = pts[0]["hardware"]
    ep = pts[0]["epochs"]
    sz = pts[0]["imgsz"]
    prec = pts[0]["precision"]
    subtitle = f"{hw} · imgsz={sz} · {ep} epochs · scene_a test (160 张) · ONNX {prec}"

    fig, ax = plt.subplots(figsize=(10.2, 5.9), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    draw_pareto_on_ax(ax, pts, "五代 YOLO 帕累托前沿：识别精度 × 推理延迟 × 参数量", subtitle)
    save_fig(fig, [REPORT_DIR / "pareto_yolo.png", REPORT_DIR / "pareto.png"])

    draw_map_bar(pts, subtitle)
    draw_fps_bar(pts, subtitle)
    draw_params_bar(pts, subtitle)
    draw_ppt_dual_panel(pts, subtitle)

    print(f"[plot_pareto] 已生成 5 张 300 DPI 图表到 {REPORT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
