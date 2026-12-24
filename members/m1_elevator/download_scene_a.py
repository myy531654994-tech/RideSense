# download_scene_a.py — 通过官方 ultralytics_platform SDK 免登录拉取 CC BY 4.0 真实电梯监控数据集
# 数据源: kingfisher-panther/electric-bicycle-entering-elevator (8,193 张, 5 类)
# 原始类别: 0=Baby-carriage, 1=Electric-bicycle, 2=bicycle, 3=person, 4=wheelchair
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from ultralytics_platform import Platform

OWNER = "kingfisher-panther"
DATASET = "electric-bicycle-entering-elevator"
ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "datasets" / "raw_scene_a"
IMG_DIR = RAW_DIR / "images"
LBL_DIR = RAW_DIR / "labels"

TARGET_TOTAL = 1600
TARGET_HARD_NEG = 100
PAGE_LIMIT = 100
MAX_WORKERS = 12


def safe_stem(name: str, img_id: str) -> str:
    base = Path(str(name or "img")).stem
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_") or "img"
    return f"{base}_{img_id[:6]}"


def clamp_yolo_bbox(bbox: list[float]) -> tuple[float, float, float, float] | None:
    if not bbox or len(bbox) != 4:
        return None
    cx, cy, w, h = (float(v) for v in bbox)
    x1 = max(0.0, min(1.0, cx - w / 2.0))
    y1 = max(0.0, min(1.0, cy - h / 2.0))
    x2 = max(0.0, min(1.0, cx + w / 2.0))
    y2 = max(0.0, min(1.0, cy + h / 2.0))
    nw = x2 - x1
    nh = y2 - y1
    if nw <= 1e-4 or nh <= 1e-4:
        return None
    ncx = (x1 + x2) / 2.0
    ncy = (y1 + y2) / 2.0
    return ncx, ncy, nw, nh


def fetch_pages(platform: Platform, class_ids: str, max_items: int | None = None, sort: str | None = None) -> list[dict]:
    collected = []
    cursor = None
    seen_cursors = set()
    page = 0
    while True:
        page += 1
        kwargs = {
            "limit": PAGE_LIMIT,
            "class_ids": class_ids,
            "include_image_urls": "true",
            "include_labels": "true",
        }
        if cursor:
            kwargs["cursor"] = cursor
        if sort:
            kwargs["sort"] = sort

        resp = None
        for attempt in range(4):
            try:
                resp = platform.datasets.images(OWNER, DATASET, **kwargs)
                break
            except Exception as exc:
                wait = 2 * (attempt + 1)
                print(f"[warn] fetch class_ids={class_ids} page={page} attempt={attempt+1} err={exc}; retry in {wait}s", flush=True)
                time.sleep(wait)
        if resp is None:
            print(f"[error] failed to fetch class_ids={class_ids} page={page}", flush=True)
            break

        imgs = resp.get("images") or []
        if not imgs:
            break
        collected.extend(imgs)
        print(f"[meta] class_ids={class_ids} sort={sort or 'default'} page={page}: +{len(imgs)} (total={len(collected)})", flush=True)

        if max_items is not None and len(collected) >= max_items:
            break
        next_cursor = resp.get("nextCursor")
        if not resp.get("hasMore") or not next_cursor or next_cursor in seen_cursors:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor
    return collected


def download_one(item: dict) -> tuple[bool, str, list[int]]:
    img_id = str(item.get("id", ""))
    ext = str(item.get("ext") or "jpg").lstrip(".").lower()
    if ext not in {"jpg", "jpeg", "png", "bmp", "webp"}:
        ext = "jpg"
    stem = safe_stem(item.get("name", "img"), img_id)
    img_path = IMG_DIR / f"{stem}.{ext}"
    lbl_path = LBL_DIR / f"{stem}.txt"

    label_lines = []
    cls_ids = []
    for lb in item.get("labels") or []:
        cid = lb.get("classId")
        box = clamp_yolo_bbox(lb.get("bbox"))
        if cid is None or box is None:
            continue
        cid = int(cid)
        label_lines.append(f"{cid} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
        cls_ids.append(cid)

    lbl_path.write_text("\n".join(label_lines), encoding="utf-8")

    if img_path.exists() and img_path.stat().st_size > 1024:
        return True, "cached", cls_ids

    url = item.get("imageUrl")
    if not url:
        return False, "missing_url", cls_ids

    for attempt in range(4):
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "RideSense/1.0"})
            if r.status_code == 200 and len(r.content) > 1024:
                img_path.write_bytes(r.content)
                return True, "downloaded", cls_ids
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    if lbl_path.exists():
        lbl_path.unlink(missing_ok=True)
    return False, "download_failed", cls_ids


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    LBL_DIR.mkdir(parents=True, exist_ok=True)

    platform = Platform()
    selected: dict[str, dict] = {}

    # 1. 全部 bicycle 样本 (原始 classId=2, 约 573 张)
    print("=== Step 1: 拉取全部 bicycle (class_ids=2) ===", flush=True)
    bicycle_items = fetch_pages(platform, class_ids="2")
    for it in bicycle_items:
        iid = str(it.get("id", ""))
        if iid and iid not in selected:
            selected[iid] = it
    print(f"[selected] after bicycle: {len(selected)}", flush=True)

    # 2. 电梯难负样本: 婴儿车 (0) 与轮椅 (4)，排除同时含 Electric-bicycle (1) 或 bicycle (2) 的图片
    print("=== Step 2: 拉取难负样本 Baby-carriage/wheelchair (class_ids=0,4) ===", flush=True)
    hard_items = fetch_pages(platform, class_ids="0,4", max_items=300)
    hard_added = 0
    for it in hard_items:
        iid = str(it.get("id", ""))
        if not iid or iid in selected:
            continue
        cids = {int(lb["classId"]) for lb in (it.get("labels") or []) if lb.get("classId") is not None}
        if 1 in cids or 2 in cids:
            continue
        selected[iid] = it
        hard_added += 1
        if hard_added >= TARGET_HARD_NEG:
            break
    print(f"[selected] hard_neg added={hard_added}, total={len(selected)}", flush=True)

    # 3. 跨全库均匀采样 Electric-bicycle (原始 classId=1) 补足至 TARGET_TOTAL
    need_ebike = max(0, TARGET_TOTAL - len(selected))
    print(f"=== Step 3: 跨全库 offset 采样 Electric-bicycle (class_ids=1, need={need_ebike}) ===", flush=True)
    ebike_added = 0
    total_ebike_est = 7136
    # 按均匀步长取多批 100 张，确保覆盖不同视频/时间段而非连续帧
    offsets = list(range(0, total_ebike_est, max(100, total_ebike_est // 14)))
    for off in offsets:
        if len(selected) >= TARGET_TOTAL:
            break
        resp = None
        for attempt in range(4):
            try:
                resp = platform.datasets.images(
                    OWNER,
                    DATASET,
                    limit=PAGE_LIMIT,
                    offset=off,
                    class_ids="1",
                    include_image_urls="true",
                    include_labels="true",
                )
                break
            except Exception as exc:
                wait = 2 * (attempt + 1)
                print(f"[warn] fetch ebike offset={off} attempt={attempt+1} err={exc}; retry in {wait}s", flush=True)
                time.sleep(wait)
        if not resp:
            continue
        imgs = resp.get("images") or []
        added_here = 0
        for it in imgs:
            iid = str(it.get("id", ""))
            if not iid or iid in selected:
                continue
            selected[iid] = it
            ebike_added += 1
            added_here += 1
            if len(selected) >= TARGET_TOTAL:
                break
        print(f"[meta] ebike offset={off}: got={len(imgs)} added={added_here} (total_selected={len(selected)})", flush=True)
    print(f"[selected] ebike added={ebike_added}, total={len(selected)}", flush=True)

    items = list(selected.values())
    print(f"=== Step 4: 并发下载 {len(items)} 张原图 (workers={MAX_WORKERS}) ===", flush=True)

    ok_dl = 0
    ok_cached = 0
    failed = 0
    box_counter = Counter()
    img_cls_counter = Counter()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(download_one, it) for it in items]
        for idx, fut in enumerate(as_completed(futs), 1):
            ok, status, cids = fut.result()
            if ok:
                if status == "cached":
                    ok_cached += 1
                else:
                    ok_dl += 1
                box_counter.update(cids)
                for c in set(cids):
                    img_cls_counter[c] += 1
            else:
                failed += 1
            if idx % 200 == 0 or idx == len(items):
                print(f"[progress] {idx}/{len(items)} | downloaded={ok_dl} cached={ok_cached} failed={failed}", flush=True)

    print("\n=== 下载汇总 ===")
    print(f"总计成功: {ok_dl + ok_cached} (新下载={ok_dl}, 缓存={ok_cached}) | 失败={failed}")
    print(f"原始类别框数: {dict(sorted(box_counter.items()))}")
    print(f"原始类别包含图片数: {dict(sorted(img_cls_counter.items()))}")
    print("输出目录:", RAW_DIR)


if __name__ == "__main__":
    main()
