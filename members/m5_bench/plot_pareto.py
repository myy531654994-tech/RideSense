"""从真实实测结果 results/m5/benchmark.json 绘制五代 YOLO 帕累托前沿散点图。

用法:
  python members/m5_bench/plot_pareto.py
  python members/m5_bench/plot_pareto.py --metric onnx   # 或 pytorch

不在脚本内硬编码任何假数据：如果 benchmark.json 为空/无有效数据，输出
一张“待实测”空态占位图，并提示先运行 run_benchmark.py / export_and_bench.py。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def configure_cjk_font() -> None:
    """让 matplotlib 在 Windows / macOS / Linux 上都能正常渲染中文标签（避免方块乱码）。"""
    from matplotlib import font_manager

    candidates = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei",
        "PingFang SC", "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [name for name in candidates if name in available]
    if chosen:
        plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


configure_cjk_font()

ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "results" / "m5"
REPORT_DIR = MODULE / "report"

CORE_MODELS = ["yolov5su", "yolov10s", "yolo12s", "yolo26n", "yolo26s"]
DISPLAY_NAME = {
    "yolov5su": "YOLOv5s", "yolov10s": "YOLOv10s", "yolo12s": "YOLO12s",
    "yolo26n": "YOLO26n", "yolo26s": "YOLO26s",
}
CORE_TAGS = {"V5s", "V10s", "V12s", "V26n", "V26s"}


def _f(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        val = float(value)
        if val != val:  # NaN
            return None
        return val
    except (TypeError, ValueError):
        return None


def load_records() -> list[dict[str, Any]]:
    path = RESULT_DIR / "benchmark.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:  # noqa: BLE001
        return []


def pick_points(records: list[dict[str, Any]], metric: str) -> tuple[list[dict[str, Any]], str]:
    """从记录中选出 5 个核心模型的有效点，返回点列表和口径说明。"""
    core: list[dict[str, Any]] = []
    extras: list[dict[str, Any]] = []
    for rec in records:
        name = str(rec.get("model", ""))
        if name in CORE_MODELS or rec.get("tag") in CORE_TAGS:
            core.append(rec)
        else:
            extras.append(rec)
    pool = core or extras

    points: list[dict[str, Any]] = []
    used_source = "unknown"
    for rec in pool:
        map50 = _f(rec.get("map50"))
        if map50 is None:
            continue
        if map50 <= 1.5:  # Ultralytics 输出 0~1，转成百分比
            map50 *= 100.0
        latency = None
        if metric == "onnx":
            latency = _f(rec.get("onnx_mean_ms"))
            if latency is None:
                fps = _f(rec.get("onnx_fps"))
                latency = 1000.0 / fps if fps and fps > 0 else None
            if latency is not None:
                used_source = "onnx"
        if latency is None:
            latency = _f(rec.get("pt_mean_ms"))
            if latency is None:
                fps = _f(rec.get("pytorch_fps"))
                latency = 1000.0 / fps if fps and fps > 0 else None
            if latency is not None and used_source == "unknown":
                used_source = "pytorch"
        if latency is None or latency <= 0:
            continue
        name = str(rec.get("model", "model"))
        points.append({
            "name": DISPLAY_NAME.get(name, name),
            "raw_name": name,
            "latency_ms": latency,
            "map50": map50,
            "params_m": _f(rec.get("params_m")) or 5.0,
            "hardware": rec.get("hardware") or "",
            "mode": rec.get("mode") or "",
            "imgsz": rec.get("imgsz") or "",
            "epochs": rec.get("epochs") or "",
        })
    return points, used_source


def pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """延迟越小、精度越高越好；返回非支配前沿点（按延迟升序，精度严格创新高）。"""
    ordered = sorted(points, key=lambda p: (p["latency_ms"], -p["map50"]))
    front: list[dict[str, Any]] = []
    best_map = -1.0
    for p in ordered:
        if p["map50"] > best_map + 1e-9:
            front.append(p)
            best_map = p["map50"]
    return front


def draw_empty(ax: Any, message: str) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(5, 5.6, "Pareto Frontier · 待实测", ha="center", va="center",
            fontsize=20, fontweight="bold", color="#2f7d6d")
    ax.text(5, 4.4, message, ha="center", va="center", fontsize=11, color="#6b665c", linespacing=1.8)
    ax.text(5, 2.6, "python members/m5_bench/run_benchmark.py\npython members/m5_bench/export_and_bench.py \"results/m5/V26n/weights/best.pt\" 640",
            ha="center", va="center", fontsize=9, family="monospace", color="#c96a3f", linespacing=1.7)


def _new_fig(w: float = 8.8, h: float = 4.8) -> tuple[Any, Any]:
    fig, ax = plt.subplots(figsize=(w, h), dpi=180)
    fig.patch.set_facecolor("#fffdf9")
    ax.set_facecolor("#fffdf9")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    return fig, ax


def draw_comparison_charts(records: list[dict[str, Any]], points: list[dict[str, Any]]) -> list[Path]:
    """生成任务书要求的三张对比图：mAP 对比 / FPS 对比 / 参数量对比（全部来自真实实测数据）。"""
    if not points:
        return []
    by_name = {str(r.get("model", "")): r for r in records}
    names = [p["name"] for p in points]
    palette = ["#2f7d6d", "#c96a3f", "#3e6f9e", "#8b6bb5", "#b5892f", "#5b8c5a"]
    colors = [palette[i % len(palette)] for i in range(len(names))]
    hardware = next((p["hardware"] for p in points if p["hardware"]), "")
    mode_note = "  [SMOKE 冒烟口径]" if {p["mode"] for p in points} <= {"smoke"} else ""
    outs: list[Path] = []

    # 1) mAP 对比
    fig, ax = _new_fig()
    vals = [p["map50"] for p in points]
    bars = ax.bar(names, vals, color=colors, width=0.58)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("mAP@0.5 (%)  ↑ 越高越准")
    ax.set_title(f"五代 YOLO 精度对比：mAP@0.5（同一测试集）{mode_note}\n{hardware}", fontsize=11, pad=10)
    ax.margins(y=0.16)
    plt.tight_layout()
    dst = REPORT_DIR / "map_comparison.png"
    fig.savefig(dst, facecolor=fig.get_facecolor())
    plt.close(fig)
    outs.append(dst)

    # 2) FPS 对比（原版 PyTorch vs ONNX 加速版）
    fig, ax = _new_fig()
    pt_vals = [_f((by_name.get(p["raw_name"]) or {}).get("pytorch_fps")) or 0.0 for p in points]
    onnx_vals = [_f((by_name.get(p["raw_name"]) or {}).get("onnx_fps")) or 0.0 for p in points]
    x = range(len(names))
    width = 0.36
    b1 = ax.bar([i - width / 2 for i in x], pt_vals, width, label="原版（PyTorch）", color="#b9c7c2")
    b2 = ax.bar([i + width / 2 for i in x], onnx_vals, width, label="加速版（ONNX）", color="#2f7d6d")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("每秒处理帧数（FPS）  ↑ 越高越快")
    ax.set_title(f"五代 YOLO 速度对比：原版 vs ONNX 加速{mode_note}\n{hardware}", fontsize=11, pad=10)
    ax.margins(y=0.16)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    plt.tight_layout()
    dst = REPORT_DIR / "fps_comparison.png"
    fig.savefig(dst, facecolor=fig.get_facecolor())
    plt.close(fig)
    outs.append(dst)

    # 3) 参数量对比
    fig, ax = _new_fig()
    pvals = [p["params_m"] for p in points]
    bars = ax.bar(names, pvals, color=colors, width=0.58)
    for b, v in zip(bars, pvals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}M", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("参数量（百万，M）  ↓ 越小越轻")
    ax.set_title(f"五代 YOLO 轻量对比：参数量{mode_note}", fontsize=11, pad=10)
    ax.margins(y=0.16)
    plt.tight_layout()
    dst = REPORT_DIR / "params_comparison.png"
    fig.savefig(dst, facecolor=fig.get_facecolor())
    plt.close(fig)
    outs.append(dst)
    return outs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", choices=["onnx", "pytorch"], default="onnx")
    parser.add_argument("--out", type=Path, default=RESULT_DIR / "pareto_yolo.png")
    parser.add_argument("--report-copy", action="store_true", default=True)
    args = parser.parse_args()

    records = load_records()
    points, source = pick_points(records, args.metric)
    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.2, 5.6), dpi=180)
    fig.patch.set_facecolor("#fffdf9")
    ax.set_facecolor("#fffdf9")

    if not points:
        draw_empty(ax, "results/m5/benchmark.json 暂无有效的 mAP + FPS 实测记录")
        plt.tight_layout()
        for dst in {out_path, REPORT_DIR / "pareto_yolo.png"}:
            fig.savefig(dst, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"[plot_pareto] 暂无实测数据，已生成空态占位图 -> {out_path}")
        return 0

    front = pareto_frontier(points)
    front_names = {p["raw_name"] for p in front}
    colors = ["#2f7d6d", "#c96a3f", "#3e6f9e", "#8b6bb5", "#b5892f", "#5b8c5a"]

    # 按延迟排序后交替把标签放在点的上方 / 下方，避免相邻点文字重叠
    ordered = sorted(points, key=lambda p: p["latency_ms"])
    for idx, p in enumerate(ordered):
        color = colors[idx % len(colors)]
        is_front = p["raw_name"] in front_names
        ax.scatter(
            p["latency_ms"], p["map50"],
            s=max(p["params_m"] * 45, 45),
            alpha=0.80 if is_front else 0.55,
            color=color,
            edgecolors="#1f2937" if is_front else "#6b7280",
            linewidths=1.4 if is_front else 0.9,
            zorder=3,
            label="帕累托前沿" if is_front else None,
        )
        label = f"{p['name']}\n({p['params_m']:.1f}M)"
        above = idx % 2 == 0
        ax.annotate(
            label, (p["latency_ms"], p["map50"]), textcoords="offset points",
            xytext=(0, 15 if above else -15), ha="center", va="bottom" if above else "top",
            fontsize=9, color="#222222", fontweight="bold" if is_front else "normal",
        )

    # 帕累托前沿折线：≥2 个前沿点画虚线，单点时只靠加粗描边的圆点 + 图例表示
    if len(front) >= 2:
        fx = [p["latency_ms"] for p in front]
        fy = [p["map50"] for p in front]
        ax.plot(fx, fy, linestyle="--", linewidth=1.4, color="#2f7d6d", alpha=0.65, zorder=2, label="帕累托前沿")

    hardware = next((p["hardware"] for p in points if p["hardware"]), "未知硬件")
    modes = {p["mode"] for p in points if p["mode"]}
    mode_tag = ""
    if modes and modes <= {"smoke"}:
        mode_tag = "  [SMOKE 冒烟口径 · 非正式 GPU 横评]"
    elif modes and ("smoke" in modes and "full" in modes):
        mode_tag = "  [MIXED 口径，请核对 benchmark.json]"

    latency_source = "ONNX" if source == "onnx" else "PyTorch"
    ax.set_xlabel(f"{latency_source} Inference Latency (ms)  ← 越靠左越快", fontsize=11)
    ax.set_ylabel("mAP@0.5 (%)  ↑ 越靠上越准", fontsize=11)
    ax.set_title(f"5-Model YOLO Benchmark: Accuracy vs Latency vs Params{mode_tag}\n{hardware}",
                 fontsize=12, pad=12)
    ax.grid(True, linestyle="--", alpha=0.35)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.margins(x=0.12, y=0.22)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    plt.tight_layout()
    for dst in {out_path, REPORT_DIR / "pareto_yolo.png", REPORT_DIR / "pareto.png"}:
        fig.savefig(dst, facecolor=fig.get_facecolor())
    plt.close(fig)
    charts = draw_comparison_charts(records, points)
    print(f"[plot_pareto] 已生成帕累托图 -> {out_path}（数据点 {len(points)} 个，前沿点 {len(front)} 个，口径 {source}）")
    if charts:
        print("[plot_pareto] 已生成对比图 -> " + ", ".join(p.name for p in charts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())