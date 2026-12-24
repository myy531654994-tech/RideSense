# train_scene_a.py — 场景 A（电梯入梯违停检测）A1/A2 一键训练与 test 集评测脚本（默认 100 轮）
# 用法示例（在仓库根目录 ridesense/ 下执行）:
#   python members/m1_elevator/train_scene_a.py                # 顺序训练 A1 + A2 (100 epochs) 并评测 test 集
#   python members/m1_elevator/train_scene_a.py --exp a2       # 仅训练 A2_aug
#   python members/m1_elevator/train_scene_a.py --batch 32     # V100 16GB/32GB 可改 batch=32
#   python members/m1_elevator/train_scene_a.py --export-best  # 自动将更优 best.pt 复制到 weights/scene_a_best.pt
import argparse
import os
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT_DIR / "yolo26s.pt"
DATA_YAML = ROOT_DIR / "members" / "m1_elevator" / "scene_a.yaml"
EXPORT_PATH = ROOT_DIR / "weights" / "scene_a_best.pt"
PROJECT = "results/m1"

# 两组严格公平对照实验（除数据增强外其余超参完全一致）
EXPERIMENTS = {
    "a1": {
        "name": "A1_base",
        "desc": "裸跑基线对照组（关闭 Mosaic / MixUp / 亮度扰动）",
        "aug": {
            "mosaic": 0.0,
            "mixup": 0.0,
            "hsv_v": 0.0,
        },
    },
    "a2": {
        "name": "A2_aug",
        "desc": "增强优化实验组（Mosaic + MixUp + 强 HSV 亮度抖动，最后 10 轮关 Mosaic）",
        "aug": {
            "mosaic": 1.0,
            "mixup": 0.15,
            "hsv_h": 0.015,
            "hsv_s": 0.6,
            "hsv_v": 0.6,
            "close_mosaic": 10,
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RideSense 场景 A (A1 vs A2) 模型训练与评测脚本")
    parser.add_argument("--exp", choices=["all", "a1", "a2"], default="all", help="选择运行实验: all / a1 / a2 (默认 all)")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL), help=f"预训练权重路径 (默认 {DEFAULT_MODEL})")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮次 (默认 100)")
    parser.add_argument("--imgsz", type=int, default=640, help="输入分辨率 (默认 640)")
    parser.add_argument("--batch", type=int, default=16, help="批大小 (6GB 显存建议 16，V100 16GB/32GB 可改 32)")
    parser.add_argument("--device", type=str, default="0", help="GPU 设备号或 cpu (默认 0)")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader 进程数 (Windows 建议 2，异常可改 0)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子 (默认 42)")
    parser.add_argument("--skip-val", action="store_true", help="跳过训练完成后的独立 test 集评测")
    parser.add_argument("--export-best", action="store_true", help="评测后自动将 test mAP@0.5 更高的权重复制到 weights/scene_a_best.pt")
    return parser.parse_args()


def resolve_model_path(model_arg: str) -> str:
    p = Path(model_arg)
    if p.is_absolute() or p.exists():
        return str(p.resolve()) if p.exists() else model_arg
    for cand in (ROOT_DIR / p, ROOT_DIR / "weights" / p):
        if cand.exists():
            return str(cand.resolve())
    return model_arg


def resolve_best_weight(model: YOLO, run_name: str) -> Path:
    trainer = getattr(model, "trainer", None)
    if trainer is not None:
        best_attr = getattr(trainer, "best", None)
        if best_attr and Path(best_attr).exists():
            return Path(best_attr)
        save_dir = getattr(trainer, "save_dir", None)
        if save_dir:
            cand = Path(save_dir) / "weights" / "best.pt"
            if cand.exists():
                return cand
    for cand in (
        ROOT_DIR / "runs" / "detect" / PROJECT / run_name / "weights" / "best.pt",
        ROOT_DIR / PROJECT / run_name / "weights" / "best.pt",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"未找到 {run_name} 训练产出的 best.pt")


def train_one(key: str, args: argparse.Namespace) -> Path:
    cfg = EXPERIMENTS[key]
    run_name = cfg["name"]
    print(f"\n{'=' * 68}")
    print(f"[{run_name}] {cfg['desc']}")
    print(f"model={args.model} | epochs={args.epochs} | imgsz={args.imgsz} | batch={args.batch} | device={args.device}")
    print(f"aug={cfg['aug']}")
    print(f"{'=' * 68}\n", flush=True)

    model = YOLO(args.model)
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
        workers=args.workers,
        project=PROJECT,
        name=run_name,
        exist_ok=True,
        **cfg["aug"],
    )
    best_pt = resolve_best_weight(model, run_name)
    print(f"[{run_name}] 训练完成，最佳权重: {best_pt}", flush=True)
    return best_pt


def eval_on_test(key: str, best_pt: Path, args: argparse.Namespace) -> dict:
    run_name = EXPERIMENTS[key]["name"]
    eval_name = f"eval_{run_name.split('_')[0]}_test"
    print(f"\n[{eval_name}] 在独立 test 集评测 {best_pt} ...", flush=True)

    model = YOLO(str(best_pt))
    res = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=args.imgsz,
        device=args.device,
        plots=True,
        project=PROJECT,
        name=eval_name,
        exist_ok=True,
    )

    metrics = {
        "key": key,
        "name": run_name,
        "best_pt": best_pt,
        "map50": float(res.box.map50),
        "map50_95": float(res.box.map),
        "mp": float(res.box.mp),
        "mr": float(res.box.mr),
        "ebike_ap50": float(res.box.ap50[0]) if len(res.box.ap50) > 0 else 0.0,
        "ebike_r": float(res.box.r[0]) if len(res.box.r) > 0 else 0.0,
        "bicycle_ap50": float(res.box.ap50[1]) if len(res.box.ap50) > 1 else 0.0,
        "bicycle_r": float(res.box.r[1]) if len(res.box.r) > 1 else 0.0,
    }
    return metrics


def main():
    args = parse_args()
    os.chdir(ROOT_DIR)
    args.model = resolve_model_path(args.model)
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"未找到数据集配置文件: {DATA_YAML}")

    keys = ["a1", "a2"] if args.exp == "all" else [args.exp]
    trained: dict[str, Path] = {}
    eval_results: list[dict] = []

    for k in keys:
        best_pt = train_one(k, args)
        trained[k] = best_pt

    if not args.skip_val:
        for k in keys:
            eval_results.append(eval_on_test(k, trained[k], args))

        print(f"\n{'=' * 96}")
        print(f"{'实验组':<10}{'mAP@0.5':>10}{'mAP@50-95':>12}{'all P':>9}{'all R':>9}{'ebike AP50':>12}{'ebike R':>10}{'bike AP50':>11}{'bike R':>9}")
        print("-" * 96)
        for m in eval_results:
            print(
                f"{m['name']:<10}"
                f"{m['map50'] * 100:>9.2f}%"
                f"{m['map50_95'] * 100:>11.2f}%"
                f"{m['mp'] * 100:>8.2f}%"
                f"{m['mr'] * 100:>8.2f}%"
                f"{m['ebike_ap50'] * 100:>11.2f}%"
                f"{m['ebike_r'] * 100:>9.2f}%"
                f"{m['bicycle_ap50'] * 100:>10.2f}%"
                f"{m['bicycle_r'] * 100:>8.2f}%"
            )
        print(f"{'=' * 96}")

        if args.export_best and eval_results:
            # 优先按 mAP@0.5 选最优，并列时按 mAP@0.5:0.95 决出
            winner = max(eval_results, key=lambda x: (round(x["map50"], 6), x["map50_95"]))
            EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(winner["best_pt"], EXPORT_PATH)
            size_mb = EXPORT_PATH.stat().st_size / (1024 * 1024)
            print(f"[export] 已导出最优权重 {winner['name']} -> {EXPORT_PATH} ({size_mb:.2f} MB)")
    elif args.export_best:
        print("[warn] 已指定 --skip-val，跳过自动选优导出；请手动复制对应 best.pt 到 weights/scene_a_best.pt")


if __name__ == "__main__":
    main()
