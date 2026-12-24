"""下载成员 5「扩展模型库」的三个 ModelScope 预训练检测模型到 weights/external/。

权重体积较大（合计约 290 MB），不纳入 Git；换机器或重新克隆后运行本脚本即可恢复：

  python members/m5_bench/fetch_external_models.py            # 下载全部三个模型
  python members/m5_bench/fetch_external_models.py ebike      # 只下载电动车检测
  python members/m5_bench/fetch_external_models.py --force    # 忽略已存在的文件，强制重新下载

下载完成后可在成员 5 控制台「③ 加速测速」的模型下拉里直接选择「扩展模型库」里的模型，
运行测速（等价于 python members/m5_bench/external_bench.py ext:<id> 640 --device 0）。
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "weights" / "external"
BASE = "https://www.modelscope.cn/models/{repo}/resolve/master/{path}"

# 每个扩展模型需要的最小文件集合（repo 路径 + 仓库内相对路径）
MANIFEST: dict[str, dict] = {
    "ebike": {
        "repo": "IoT-Edge/EBike_Detection",
        "title": "电动车检测（YOLOv5s）",
        "files": [
            "pytorch_model.pt",
            "torch_utils.py",
            "yolov5_deps.py",
            "cfg/model0922.yaml",
            "models/__init__.py",
            "models/common.py",
            "models/experimental.py",
            "models/yolo.py",
            "models/crowdgathered/model0922.yaml",
        ],
    },
    "five_in_one": {
        "repo": "IoT-Edge/Five_In_One_Detection",
        "title": "五合一检测（YOLOX-s）",
        "files": [
            "model_sim.onnx",      # 官方自带 ONNX（输入固定 384×640），测速直接用这一份
            "configuration.json",
            "mmcv_config.py",
        ],
    },
    "safety_helmet": {
        "repo": "iic/cv_tinynas_object-detection_damoyolo_safety-helmet",
        "title": "安全帽检测（DAMO-YOLO-S）",
        "files": [
            "damoyolo_tinynasL25_S_safetyhelmet.pt",
            "damoyolo.py",
            "tinynas_L25_k1kx.txt",
            "label_map.pkl",
            "configuration.json",
        ],
    },
}


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "RideSense-m5-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total:
                pct = done / total * 100
                print(f"\r    {dst.name}: {done / 1048576:.1f}/{total / 1048576:.1f} MB ({pct:.0f}%)", end="", flush=True)
    print()
    tmp.replace(dst)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="只下载指定模型：ebike / five_in_one / safety_helmet（留空=全部）")
    parser.add_argument("--force", action="store_true", help="已存在的文件也重新下载")
    args = parser.parse_args()
    ids = args.models or list(MANIFEST)
    unknown = [i for i in ids if i not in MANIFEST]
    if unknown:
        print(f"[错误] 未知的模型标识：{', '.join(unknown)}；可选：{', '.join(MANIFEST)}")
        return 2
    failed: list[str] = []
    for mid in ids:
        spec = MANIFEST[mid]
        print(f"\n== {spec['title']}（{spec['repo']}） ==")
        for rel in spec["files"]:
            dst = DEST / mid / rel
            if dst.is_file() and dst.stat().st_size > 0 and not args.force:
                print(f"  已存在，跳过：{mid}/{rel}")
                continue
            url = BASE.format(repo=spec["repo"], path=rel)
            try:
                print(f"  下载 {mid}/{rel}")
                download(url, dst)
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{mid}/{rel}: {exc}")
                print(f"  [失败] {mid}/{rel}: {exc}")
    print(f"\n完成：目标目录 {DEST}")
    if failed:
        print("以下文件下载失败，请检查网络后重试（或加 --force 重新覆盖）：")
        for f in failed:
            print("  -", f)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())