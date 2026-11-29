#!/usr/bin/env python
"""对已有 RGBA 数据集做**只改 RGB、不改 alpha**的边缘清理。

用途：数据集 alpha 已经是对的（发丝软边、衣服/皮肤范围都没问题），但
`0.02 <= alpha < 1` 的 RGB 还是采集背景色（BiRefNet 旧输出）。直接重跑
matting 会改 alpha；这里只把软边/硬边内侧的 RGB 换成最近的不透明前景色，
alpha 原样保留。

这正是 `scripts/matte_birefnet.py` 和 `scripts/prepare_video.py` 内部用的
同一个 `clean_edge_rgb()`，保证“新数据集”和“修旧数据集”是同一套逻辑。

用法::

    python scripts/clean_dataset_edges.py \
        --images datasets/user1/images --out tmp/user1_images_clean --workers 8

产物目录里的文件名与输入一一对应。确认后可以用它替换 datasets/<name>/images。
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="只清理 RGBA 数据集的边缘 RGB")
    p.add_argument("--images", type=Path, required=True,
                   help="现有 RGBA 目录，例如 datasets/user1/images")
    p.add_argument("--out", type=Path, required=True,
                   help="输出目录（不能与 --images 相同）")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--alpha-lo", type=float, default=0.02)
    p.add_argument("--opaque", type=float, default=0.98)
    p.add_argument("--core-iters", type=int, default=2)
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def _one(task: tuple) -> str:
    src, dst, lo, opaque, core = task
    from live3dgsavatar.data.rgba import clean_edge_rgb

    arr = np.asarray(Image.open(src).convert("RGBA"))
    out = clean_edge_rgb(arr, alpha_lo=lo, opaque=opaque,
                         core_iters=core)
    Image.fromarray(out).save(dst)
    return Path(dst).name


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    src, dst = Path(args.images), Path(args.out)
    if not src.is_dir():
        raise SystemExit(f"[error] 图像目录不存在：{src}")
    if src.resolve() == dst.resolve():
        raise SystemExit("[error] --out 不能与 --images 相同；先写临时目录再替换")
    if dst.exists() and any(dst.glob("*.png")) and not args.force:
        raise SystemExit(f"[error] 输出已有 PNG：{dst}（加 --force）")
    dst.mkdir(parents=True, exist_ok=True)
    if args.force:
        for p in dst.glob("*.png"):
            p.unlink()
    files = sorted(src.glob("*.png"))
    if not files:
        raise SystemExit(f"[error] 没有 PNG：{src}")
    tasks = [(str(p), str(dst / p.name), float(args.alpha_lo),
              float(args.opaque), int(args.core_iters)) for p in files]
    print(f"边缘 RGB 清理：{len(tasks)} 帧，{max(1, args.workers)} 进程",
          flush=True)
    workers = max(1, int(args.workers))
    if workers == 1:
        for k, task in enumerate(tasks, 1):
            _one(task)
            if k % 200 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for k, _ in enumerate(ex.map(_one, tasks, chunksize=16), 1):
                if k % 200 == 0 or k == len(tasks):
                    print(f"  {k}/{len(tasks)}", flush=True)
    print(f"完成：{dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
