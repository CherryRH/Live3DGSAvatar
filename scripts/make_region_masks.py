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
    python scripts/make_region_masks.py --subject user1 --force
    # 已有标签图时跳过分割模型（可复现/离线）
    python scripts/make_region_masks.py --subject user1 --labels-dir tmp/user1_labels
    # 只要老的"每列接缝行号"（不带几何 support）
    python scripts/make_region_masks.py --subject user1 --no-geometric

产物::

    datasets/<对象>/region_masks.npz
        support[N,H,W] bool   几何依托的头区掩码（**优先使用**）
        rows[N,W] valid[N]    接缝行号（诊断 / 回退）
        band_px outside meta

support = 接缝上方 ∩ ¬衣服 ∩ (头网格投影轮廓 ∪ 头发)，逐帧二值。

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
    p.add_argument("--no-geometric", dest="geometric", action="store_false",
                   default=True,
                   help="不生成几何 support，只写每列接缝行号（旧行为）")
    p.add_argument("--dilate-px", type=int, default=None,
                   help="头网格轮廓外扩半径（默认见 region_support）")
    p.add_argument("--alpha-feather", action="store_true",
                   help="额外写一份羽化的 alpha 权重（默认不写：二值目标在"
                        "单次渲染下更稳，羽化会让 2D 合成的覆盖率塌到 ~0.5）")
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
    from live3dgsavatar.data.garment import (GarmentSegmenter, clothes_mask,
                                             hair_mask)
    from live3dgsavatar.data.region_masks import RegionMasks, rows_from_tops
    from live3dgsavatar.data.region_support import head_support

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

    # 掩码生成只关心 FLAME 网格；别让"合并模型"的复合拓扑混进来
    cfg.set("work_name", "")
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

    scene = None
    if args.geometric:
        from live3dgsavatar.data.scene import load_scene
        scene = load_scene(cfg, frames=-1, device="cpu")
        print(f"  几何    : FLAME {scene.frames[0]['mesh'].shape[0]} 顶点 / "
              f"{scene.faces.shape[0]} 面（逐帧投影轮廓）")
    dilate_px = (int(args.dilate_px) if args.dilate_px is not None
                 else int(__import__("live3dgsavatar.data.region_support",
                                     fromlist=["SUPPORT_DILATE_PX"])
                          .SUPPORT_DILATE_PX))

    t0 = time.time()
    tops = None
    counts = np.zeros(n, dtype=np.int64)
    height = width = -1
    support = None
    for i, path in enumerate(paths):
        if args.labels_dir is not None:
            lab = _load_labels(Path(args.labels_dir) / f"{names[i]}.npy")
            mask = clothes_mask(lab)
            hair = hair_mask(lab)
        else:
            from PIL import Image
            lab = segmenter.predict(Image.open(path))
            mask = clothes_mask(lab)
            hair = hair_mask(lab)
        if mask.ndim != 2:
            raise SystemExit(f"[error] {path} 的衣服掩码应为二维")
        if tops is None:
            height, width = int(mask.shape[0]), int(mask.shape[1])
            tops = np.full((n, width), -1, dtype=np.int16)
            if scene is not None:
                support = np.zeros((n, height, width), dtype=bool)
            print(f"  分辨率  : {width}×{height}")
        elif (mask.shape[0], mask.shape[1]) != (height, width):
            raise SystemExit(
                f"[error] 分辨率不一致：{path} 是 {mask.shape[1]}×{mask.shape[0]}，"
                f"首帧是 {width}×{height}")
        has = mask.any(axis=0)
        if bool(has.any()):
            tops[i] = np.where(has, mask.argmax(axis=0), -1).astype(np.int16)
        counts[i] = int(mask.sum())
        if support is not None:
            # 该帧自己的接缝行（与整批 rows_from_tops 逐帧同解，无跨帧耦合）
            rows_i, ok_i = rows_from_tops(
                tops[i:i + 1], counts[i:i + 1], height=height,
                smooth_px=smooth_px, max_dev_frac=max_dev_frac,
                min_cloth_px=min_cloth_px)
            verts = scene.frames[i]["mesh"].detach().cpu().numpy()
            support[i] = head_support(
                verts, scene.faces.detach().cpu().numpy(),
                scene.K.detach().cpu().numpy(), scene.R.detach().cpu().numpy(),
                scene.T.detach().cpu().numpy(), width, height,
                rows=rows_i[0] if bool(ok_i[0]) else None,
                cloth=mask, hair=hair, dilate_px=dilate_px)
        if (i + 1) % 200 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n}  ({time.time() - t0:.1f}s)", flush=True)

    rows, valid = rows_from_tops(tops, counts, height=height,
                                 smooth_px=smooth_px,
                                 max_dev_frac=max_dev_frac,
                                 min_cloth_px=min_cloth_px)
    meta = {
        "version": "region_masks_v2" if support is not None else "region_masks_v1",
        "source": "labels_dir" if args.labels_dir else "clothes_seg",
        "data_dir": str(data_dir),
        "model": str(args.model) if args.labels_dir is None else None,
        "smooth_px": int(smooth_px),
        "max_dev_frac": float(max_dev_frac),
        "min_cloth_px": int(min_cloth_px),
        "seam_height_px": float(np.median(rows[valid])) if valid.any() else None,
        "frames": int(n),
        "geometric": bool(support is not None),
        "dilate_px": int(dilate_px) if support is not None else None,
        "support_ratio": float(support.mean()) if support is not None else None,
    }
    if support is not None:
        masks = RegionMasks.from_support(
            support, rows, valid=valid, band_px=band_px, outside=outside,
            meta=meta)
        if args.alpha_feather:
            from live3dgsavatar.data.region_support import feather_support
            weight = np.stack([feather_support(s, band_px) for s in support])
            masks = RegionMasks(
                rows=masks.rows, valid=masks.valid, band_px=masks.band_px,
                outside=masks.outside, meta={**masks.meta, "alpha_feather": True},
                support=masks.support,
                weight=np.round(weight * 255).astype(np.uint8))
    else:
        masks = RegionMasks.from_rows(
            rows, valid=valid, band_px=band_px, outside=outside, meta=meta)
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
