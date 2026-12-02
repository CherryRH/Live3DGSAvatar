#!/usr/bin/env python
"""生成区域掩码 `datasets/<对象>/region_masks.npz`（接缝行号）。

只写**一个新文件**：不动 `render_inputs.npz`、不动 `images/`、不改 alpha。
这样"要不要分区训练"是一个可以随时开关的实验变量，而不是一次性数据手术。

流程：

1. 按 `render_inputs.npz` 的 `names` 顺序读图（保证与 mesh 逐帧对齐）；
2. 用 `data/garment.py` 的人像解析模型取衣服掩码；
3. 只保留每帧的"逐列衣服最高行 + 衣服像素数"（流式，不占内存）；
4. `RegionMasks.build` 做稳健化（中位行约束 + 列平滑）并写 npz。

用法::

    python scripts/make_region_masks.py --subject user1
    python scripts/make_region_masks.py --subject user1 --force --band-px 24
    # 已有标签图时跳过分割模型（可复现/离线）
    python scripts/make_region_masks.py --subject user1 --labels-dir tmp/user1_labels

产物::

    datasets/<对象>/region_masks.npz   rows[N,W] valid[N] band_px outside meta

之后训练加 `--regions`（或 configs/regions.yaml 里 `regions.enabled: true`）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="生成训练用的区域掩码（领口接缝）")
    p.add_argument("--subject", default=None, help="对象名（默认取配置）")
    p.add_argument("--data-dir", type=Path, default=None,
                   help="数据集目录（默认按配置解析 datasets/<对象>）")
    p.add_argument("--out", type=Path, default=None,
                   help="输出路径（默认 <数据集>/region_masks.npz）")
    p.add_argument("--model", type=Path,
                   default=REPO_ROOT / "data/matting/clothes_seg",
                   help="人像解析权重目录")
    p.add_argument("--labels-dir", type=Path, default=None,
                   help="预计算标签图目录（<name>.npy，int32 标签）；给了就不跑模型")
    p.add_argument("--device", default="cuda", help="分割模型推理设备")
    p.add_argument("--band-px", type=float, default=None,
                   help="过渡带宽度（默认取 configs/regions.yaml）")
    p.add_argument("--outside", choices=("top", "ignore"), default=None,
                   help="接缝折线 x 范围外的列怎么处理（默认取配置）")
    p.add_argument("--smooth-px", type=int, default=None,
                   help="沿列平滑窗口（默认取配置）")
    p.add_argument("--max-dev-frac", type=float, default=None,
                   help="单列行号相对中位行的最大偏离比例（分割错误容忍）")
    p.add_argument("--min-cloth-px", type=int, default=None,
                   help="一帧衣服像素少于该值判为无躯干")
    p.add_argument("--limit", type=int, default=0,
                   help="只处理前 N 帧（调试用；0=全部）")
    p.add_argument("--force", action="store_true", help="覆盖已存在的输出")
    p.add_argument("--dry-run", action="store_true", help="不推理，只校验路径与帧数")
    return p.parse_args(argv)


def _image_paths(images_dir: Path, names: list[str]) -> list[Path]:
    paths = []
    for n in names:
        p = images_dir / f"{n}.png"
        if not p.is_file():
            p = images_dir / n
        paths.append(p)
    return paths


def _load_labels(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 2:
        raise ValueError(f"{path} 的标签应为 [H,W]，实际 {arr.shape}")
    return arr.astype(np.int32)


def main(argv=None) -> int:
    args = parse_args(argv)
    from live3dgsavatar.config import load_config, resolve_data_dir
    from live3dgsavatar.data.garment import GarmentSegmenter, clothes_mask
    from live3dgsavatar.data.region_masks import RegionMasks, rows_from_tops

    cfg = load_config()
    rcfg = cfg.get("regions", {}) or {}
    subject = args.subject or str(cfg.get("subject") or "").strip()
    if args.data_dir is not None:
        data_dir = Path(args.data_dir).expanduser()
    elif subject:
        # `resolve_data_dir` 从配置里读 subject；不 set 会报"还没有选择数据集"
        cfg.set("subject", subject)
        data_dir = Path(resolve_data_dir(cfg))
    else:
        raise SystemExit("[error] 需要 --subject 或 --data-dir")

    band_px = (float(rcfg.get("band_px", 20.0))
               if args.band_px is None else float(args.band_px))
    outside = (str(rcfg.get("outside", "top"))
               if args.outside is None else str(args.outside))
    smooth_px = int(args.smooth_px if args.smooth_px is not None else 9)
    max_dev_frac = float(args.max_dev_frac
                         if args.max_dev_frac is not None else 0.18)
    min_cloth_px = int(args.min_cloth_px
                       if args.min_cloth_px is not None else 64)

    manifest = data_dir / "render_inputs.npz"
    if not manifest.is_file():
        raise SystemExit(f"[error] 找不到 {manifest}")
    with np.load(manifest, allow_pickle=True) as d:
        names = [str(n) for n in d["names"]] if "names" in d.files else [
            f"{i:05d}" for i in range(int(d["mesh"].shape[0]))]
    images_dir = data_dir / "images"
    out = Path(args.out) if args.out else data_dir / "region_masks.npz"
    print(f"数据集 : {data_dir}")
    print(f"帧数   : {len(names)}")
    print(f"输出   : {out}")
    if out.exists() and not args.force:
        raise SystemExit(f"[error] {out} 已存在；确认重跑请加 --force")
    if args.dry_run:
        print("  [dry-run] 只校验路径，未推理")
        return 0

    n = len(names) if int(args.limit) <= 0 else min(int(args.limit), len(names))
    segmenter = None
    if args.labels_dir is None:
        print(f"  分割权重: {args.model}（device={args.device}）")
        segmenter = GarmentSegmenter.load(args.model, device=args.device)

    paths = _image_paths(images_dir, names[:n])
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"[error] 缺少图像（前 3 个）：{missing[:3]}")

    t0 = time.time()
    tops = None
    counts = np.zeros(n, dtype=np.int64)
    height = width = -1
    for i, path in enumerate(paths):
        if args.labels_dir is not None:
            lab = _load_labels(Path(args.labels_dir) / f"{names[i]}.npy")
            mask = clothes_mask(lab)
        else:
            from PIL import Image
            mask = segmenter.clothes(Image.open(path))
        if mask.ndim != 2:
            raise SystemExit(f"[error] {path} 的衣服掩码应为二维")
        if tops is None:
            height, width = int(mask.shape[0]), int(mask.shape[1])
            tops = np.full((n, width), -1, dtype=np.int16)
            print(f"  分辨率  : {width}×{height}")
        elif (mask.shape[0], mask.shape[1]) != (height, width):
            raise SystemExit(
                f"[error] 分辨率不一致：{path} 是 {mask.shape[1]}×{mask.shape[0]}，"
                f"首帧是 {width}×{height}")
        has = mask.any(axis=0)
        if bool(has.any()):
            tops[i] = np.where(has, mask.argmax(axis=0), -1).astype(np.int16)
        counts[i] = int(mask.sum())
        if (i + 1) % 200 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n}  ({time.time() - t0:.1f}s)", flush=True)

    rows, valid = rows_from_tops(tops, counts, height=height,
                                 smooth_px=smooth_px,
                                 max_dev_frac=max_dev_frac,
                                 min_cloth_px=min_cloth_px)
    masks = RegionMasks.from_rows(
        rows, valid=valid, band_px=band_px, outside=outside,
        meta={
            "version": "region_masks_v1",
            "source": "labels_dir" if args.labels_dir else "clothes_seg",
            "data_dir": str(data_dir),
            "model": str(args.model) if args.labels_dir is None else None,
            "smooth_px": int(smooth_px),
            "max_dev_frac": float(max_dev_frac),
            "min_cloth_px": int(min_cloth_px),
            "seam_height_px": float(np.median(rows[valid])) if valid.any() else None,
            "frames": int(n),
        })
    masks.save(out)
    med = masks.seam_row_median()
    print(f"完成：{out}")
    print(f"  有效帧 {int(valid.sum())}/{n}（{masks.valid_ratio * 100:.1f}%）")
    if med is not None:
        print(f"  中位接缝行 {med:.1f} px（图像高 {height}）")
    print("  训练加 `--regions` 即可启用（不动原数据）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
