#!/usr/bin/env python
"""预计算每帧 FLAME 可见表面 mask，供训练/修复图判定直接加载。

薄封装：真正的实现在 `live3dgsavatar.data.masks.build_surface_masks`
（统一入口见 `scripts/make_masks.py`）。训练时每步用 nvdiffrast 重算会逐步
占用显存并 OOM，所以一次性算好存到 `datasets/<name>/surface_masks.npz`。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="预计算 FLAME surface masks")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--size", type=int, default=256, help="光栅化分辨率，默认 256")
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from live3dgsavatar.data.masks import build_surface_masks

    if args.out is not None:
        # 老接口支持自定义输出路径：先生成到标准位置再改名
        args.out.parent.mkdir(parents=True, exist_ok=True)
    out = build_surface_masks(args.data_dir, size=args.size, force=args.force)
    if args.out is not None and Path(args.out) != out:
        Path(args.out).write_bytes(out.read_bytes())
        print(f"  已另存：{args.out}")
    print(f"  {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
