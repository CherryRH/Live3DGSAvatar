"""数据集构建命令：CLI 解析。

两种来源：`--video`（视频 → 裁图/抠图 → RDF → 烘焙）或 `--from`
（已跟踪目录）。默认值在 `configs/dataset.yaml`。
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="构建标准数据集")
    p.add_argument("source_dir", nargs="?", default=None,
                   help="已跟踪目录（等价 --from）")
    p.add_argument("--from", dest="source", default=None,
                   help="含 images/ 与 render_inputs.npz 的目录")
    p.add_argument("--video", type=Path, default=None,
                   help="从视频直接构建（需要 GPU 抠图与 RDF 环境）")
    p.add_argument("--name", default=None, help="数据集名（datasets/<name>）")
    p.add_argument("--out", type=Path, default=None,
                   help="直接指定输出目录（优先于 --name）")
    p.add_argument("--images", type=Path, default=None,
                   help="图像目录（目录入口用；默认 <来源>/images）")
    p.add_argument("--fps", type=float, default=None)
    p.add_argument("--limit", type=int, default=None, help="最多多少帧；0 全部")
    p.add_argument("--stride", type=int, default=None, help="抽帧步长")
    p.add_argument("--size", type=int, default=None, help="输出方形边长")
    p.add_argument("--head-factor", type=float, default=None)
    p.add_argument("--top-margin", type=float, default=None)
    p.add_argument("--no-matte", action="store_true",
                   help="输入帧已经是抠好的 RGBA（带 alpha）：跳过 BiRefNet，"
                        "直接作为 images/；不自动检测时用它强制")
    clothes = p.add_mutually_exclusive_group()
    clothes.add_argument("--keep-clothes", action="store_true", default=None,
                         help="保留上衣（默认；覆盖配置）")
    clothes.add_argument("--remove-clothes", action="store_true", default=None,
                         help="显式去上衣（SegFormer；效果不稳定，默认不做）")
    p.add_argument("--keep-images", action="store_true", default=None,
                   help="图像用复制而不是移动")
    p.add_argument("--keep-stage", action="store_true", default=None,
                   help="保留 output/build/<name> 中间目录")
    p.add_argument("--rdf-env", default=None,
                   help="RDF 跟踪的 conda 环境（默认 realdenseface）")
    p.add_argument("--no-assets", action="store_true",
                   help="不自动补全 surface/head mask 与图像缓存")
    p.add_argument("--force", action="store_true", default=None)
    args = p.parse_args(argv)
    if args.source is None:
        args.source = args.source_dir
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from ..pipeline.build_dataset import run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
