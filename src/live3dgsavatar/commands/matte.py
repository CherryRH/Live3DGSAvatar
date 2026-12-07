"""BiRefNet 抠图命令：CLI 解析。"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BiRefNet-portrait 批量抠图")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path,
                   default=Path("data/matting/birefnet_portrait"))
    p.add_argument("--clothes-model", type=Path,
                   default=Path("data/matting/clothes_seg"))
    p.add_argument("--keep-clothes", action="store_true",
                   help="保留衣服（默认去掉 T 恤/外套等衣物，保留脸/发/露出的皮肤）")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from ..data.build.matte import run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
