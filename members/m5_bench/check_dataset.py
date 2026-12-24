"""成员 5 基准数据集检查：图片与标签一一对应、类别编号合法、坐标规范、损坏图片检查。

用法:
  python members/m5_bench/check_dataset.py
  python members/m5_bench/check_dataset.py --root datasets/bench_data --yaml members/m5_bench/bench_data.yaml

说明：
- 默认读取项目根目录 datasets/bench_data，标准的 YOLO 目录结构为
  images/{train,valid,test} 与 labels/{train,valid,test}。
- 如果本机只保留了统计文件 dataset_stats.json 而没有拷贝图片，脚本会进入
  “统计文件校验”模式并如实说明，不会编造通过结论。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent
REPORT_DIR = MODULE / "report"
SPLITS = ("train", "valid", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_yaml_basic(path: Path) -> dict:
    """不依赖 PyYAML 的极简解析：只读 path / nc / names。"""
    out: dict = {"path": "", "nc": None, "names": []}
    if not path.is_file():
        return out
    names: list[str] = []
    in_names = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.startswith("path:"):
            out["path"] = line.split(":", 1)[1].strip().strip("'\"")
        elif line.startswith("nc:"):
            try:
                out["nc"] = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif line.startswith("names:"):
            rest = line.split(":", 1)[1].strip()
            in_names = True
            if rest.startswith("[") and rest.endswith("]"):
                names = [s.strip().strip("'\"") for s in rest[1:-1].split(",") if s.strip()]
                in_names = False
        elif in_names and line.strip().startswith("-"):
            names.append(line.strip()[1:].strip().strip("'\""))
    out["names"] = names
    if out["nc"] is None and names:
        out["nc"] = len(names)
    return out


def check_images(root: Path, nc: int | None) -> tuple[dict, list[str]]:
    stats: dict = {"splits": {}, "issues": []}
    issues: list[str] = []
    try:
        from PIL import Image
    except Exception:  # noqa: BLE001
        Image = None  # type: ignore[assignment]
        issues.append("未安装 Pillow，跳过损坏图片解码检查")

    for split in SPLITS:
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        sp = {"images": 0, "labels": 0, "instances": 0, "empty_labels": 0,
              "missing_label": 0, "missing_image": 0, "bad_label": 0, "corrupt_image": 0,
              "out_of_range_class": 0}
        imgs = {p.stem: p for p in img_dir.glob("*") if p.suffix.lower() in IMG_EXTS} if img_dir.is_dir() else {}
        lbls = {p.stem: p for p in lbl_dir.glob("*.txt")} if lbl_dir.is_dir() else {}
        sp["images"] = len(imgs)
        sp["labels"] = len(lbls)
        for stem, img in imgs.items():
            if stem not in lbls:
                sp["missing_label"] += 1
                continue
            lines = [ln.strip() for ln in lbls[stem].read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            if not lines:
                sp["empty_labels"] += 1
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    sp["bad_label"] += 1
                    continue
                try:
                    cid = int(float(parts[0]))
                    coords = [float(v) for v in parts[1:]]
                except ValueError:
                    sp["bad_label"] += 1
                    continue
                if cid < 0 or (nc is not None and cid >= nc):
                    sp["out_of_range_class"] += 1
                if any(c < 0 or c > 1 for c in coords) or coords[2] <= 0 or coords[3] <= 0:
                    sp["bad_label"] += 1
                sp["instances"] += 1
            if Image is not None:
                try:
                    with Image.open(img) as im:
                        im.verify()
                except Exception:  # noqa: BLE001
                    sp["corrupt_image"] += 1
        for stem in lbls:
            if stem not in imgs:
                sp["missing_image"] += 1
        stats["splits"][split] = sp
        for key in ("missing_label", "missing_image", "bad_label", "corrupt_image", "out_of_range_class"):
            if sp[key]:
                issues.append(f"{split}: {key} = {sp[key]}")
    stats["issues"] = issues
    return stats, issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT / "datasets" / "bench_data")
    parser.add_argument("--yaml", type=Path, default=MODULE / "bench_data.yaml")
    args = parser.parse_args()
    root = args.root.resolve()
    yaml_info = read_yaml_basic(args.yaml.resolve())

    images_present = any((root / "images" / s).is_dir() and any((root / "images" / s).iterdir()) for s in SPLITS)
    lines = ["# 基准数据集检查报告", "",
             f"- 检查时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
             f"- 数据集目录：`{root}`",
             f"- 配置文件：`{args.yaml}`",
             f"- 配置类别数：{yaml_info['nc']}，类别名：{yaml_info['names'] or '（未解析到）'}", ""]

    if images_present:
        stats, issues = check_images(root, yaml_info["nc"])
        lines += ["## 分划统计", "", "| 分划 | 图片 | 标签 | 实例数 | 缺标签 | 缺图片 | 坏标签 | 损坏图片 | 越界类别 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for split, sp in stats["splits"].items():
            lines.append(f"| {split} | {sp['images']} | {sp['labels']} | {sp['instances']} | {sp['missing_label']} | "
                         f"{sp['missing_image']} | {sp['bad_label']} | {sp['corrupt_image']} | {sp['out_of_range_class']} |")
        passed = not issues
        lines += ["", f"## 结论", "", "通过：图片与标签一一对应、类别编号合法、坐标合法、图片可正常解码。" if passed
                  else "未通过：" + "；".join(issues)]
        code = 0 if passed else 1
        summary = {"mode": "full", "passed": passed, "stats": stats}
    else:
        stats_file = root / "dataset_stats.json"
        summary: dict = {"mode": "stats_only", "passed": None}
        lines += ["## 结论", "",
                  "本机目录中没有拷贝图片（只保留了统计文件 dataset_stats.json），因此本次只做统计校验，",
                  "没有做逐张图片解码与逐标签检查。完整校验请在保存有数据集图片的机器上运行本脚本。", ""]
        if stats_file.is_file():
            data = json.loads(stats_file.read_text(encoding="utf-8"))
            splits = data.get("splits") or {}
            lines += ["## 统计文件核对", "", "| 分划 | 图片 | 标注图片 | 实例数 |", "| --- | --- | --- | --- |"]
            for split in SPLITS:
                sp = splits.get(split) or {}
                lines.append(f"| {split} | {sp.get('images', 0)} | {sp.get('labeled_images', 0)} | {sp.get('instances', 0)} |")
            lines += ["", f"- 合计：图片 {data.get('total_images', 0)} 张、标注图片 {data.get('total_labeled_images', 0)} 张、实例 {data.get('total_instances', 0)} 个",
                      f"- 来源：{data.get('source', '—')}",
                      f"- 生成时间：{data.get('generated_at', '—')}",
                      f"- 图片与标注一一对应：{'是' if data.get('total_images') == data.get('total_labeled_images') else '否（存在未标注图片）'}"]
            ok = data.get("total_images") == data.get("total_labeled_images") and data.get("total_images", 0) > 0
            summary.update({"passed": bool(ok), "stats": data})
        else:
            lines.append("未找到 dataset_stats.json，数据集尚未准备。")
            summary["passed"] = False
        code = 0 if summary.get("passed") else 1

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "dataset_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REPORT_DIR / "dataset_check.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))
    print(f"[check_dataset] 已写入 {REPORT_DIR / 'dataset_check.md'}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())