#!/usr/bin/env python
"""一次生成数据集里的所有逐帧 mask，并写一份清单。

数据侧只认三样东西（见 `live3dgsavatar/data/masks.py` 的说明）：

| 文件 | 内容 | 谁用 |
|---|---|---|
| `surface_masks.npz` | 每帧 FLAME 可见表面（未外扩） | `kind=surface` 的底 |
| `region_masks.npz` | 头 / 颈带 / 躯干的行权重 | 分区损失、分区指标 |
| `repair/masks/*.png` | 修复图 alpha | 修复图监督（另外生成） |

外扩半径（`--mask-dilate`）是**模型侧**策略，存在模型目录的 `mask.json` 里，
所以这份 mask 只生成一次、全项目复用。

用法::

    python scripts/make_masks.py --data-dir datasets/user1
    python scripts/make_masks.py --data-dir datasets/user1 --regions --force
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="生成数据集的逐帧 mask（统一入口）")
    p.add_argument("--data-dir", type=Path, default=None,
                   help="数据集目录（默认 datasets/<subject>）")
    p.add_argument("--subject", default=None)
    p.add_argument("--size", type=int, default=256,
                   help="surface mask 的光栅化分辨率（默认 256，再上采样）")
    p.add_argument("--regions", action="store_true",
                   help="顺带生成 region_masks.npz（领口接缝）")
    p.add_argument("--force", action="store_true", help="覆盖已有文件")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from live3dgsavatar.config import load_config, resolve_data_dir
    from live3dgsavatar.data.masks import (SURFACE_MASKS_FILE,
                                           build_surface_masks)

    cfg = load_config()
    if args.data_dir is None:
        if args.subject:
            cfg.set("subject", args.subject)
        data_dir = Path(resolve_data_dir(cfg))
    else:
        data_dir = Path(args.data_dir).expanduser()
    if not (data_dir / "render_inputs.npz").is_file():
        raise SystemExit(f"[error] 不是数据集目录：{data_dir}")

    manifest: dict = {"version": 1, "dataset": data_dir.name, "masks": {}}

    surface = build_surface_masks(data_dir, size=args.size, force=args.force)
    from live3dgsavatar.data.masks import FrameMasks, MaskSpec
    masks = FrameMasks(surface, MaskSpec(dilate=0))
    manifest["masks"]["surface"] = {
        "file": surface.name, "frames": len(masks),
        "size": [int(masks.height), int(masks.width)],
        "note": "FLAME 可见表面；外扩半径由模型的 mask.json 决定"}

    region_path = data_dir / "region_masks.npz"
    if args.regions or not region_path.is_file():
        print("[masks] 生成 region_masks.npz …", flush=True)
        cmd = [sys.executable, str(REPO_ROOT / "scripts" / "make_region_masks.py"),
               "--data-dir", str(data_dir)]
        if args.force:
            cmd.append("--force")
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"[warn] region_masks 生成失败（exit {rc}）：分区损失/指标会不可用",
                  file=sys.stderr)
    if region_path.is_file():
        manifest["masks"]["regions"] = {
            "file": region_path.name,
            "note": "头/颈带/躯干行权重（configs/regions.yaml 控制）"}

    repair_dir = data_dir / "repair" / "masks"
    if repair_dir.is_dir():
        manifest["masks"]["repair"] = {
            "dir": "repair/masks",
            "frames": len(list(repair_dir.glob("*.png"))),
            "note": "修复图 alpha，由 scripts/make_repairs.py 生成"}

    path = data_dir / "masks.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    print(f"[masks] 完成：{path}")
    for name, item in manifest["masks"].items():
        print(f"  {name:8s} {item.get('file') or item.get('dir')}")
    assert surface.name == SURFACE_MASKS_FILE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
