"""视频预处理命令：CLI 解析。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="视频抽帧、稳定裁头、去背景")
    p.add_argument("--video", type=Path, required=True,
                   help="视频文件，或只含一个视频的目录")
    p.add_argument("--out", type=Path, required=True, help="输出目录")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--limit", type=int, default=0, help="最多处理多少帧；0 全部")
    p.add_argument("--stride", type=int, default=1, help="抽帧后每 N 帧取一帧")
    p.add_argument("--size", type=int, default=512, help="输出方形边长")
    p.add_argument("--head-factor", type=float, default=None,
                   help="手动覆盖：方形裁剪边长 / 头宽（默认自适应头肩构图，"
                        "不填写时用脸框+肩宽估计；仅在特殊视频上覆盖）")
    p.add_argument("--top-margin", type=float, default=None,
                   help="手动覆盖：头顶到裁剪上边的距离占裁剪边长比例；"
                        "默认自适应，按脸高留空间")
    p.add_argument("--stat-stride", type=int, default=10,
                   help="每隔多少帧估一次人像 bbox（其余线性插值）")
    p.add_argument("--matte-model", default="u2net")
    p.add_argument("--matte-erode", type=int, default=1,
                   help="抠图掩码内缩像素；默认 1，优先保留耳朵/发际")
    p.add_argument("--matte-band", type=int, default=8,
                   help="只在轮廓外带清理背景高亮")
    p.add_argument("--matte-bright", type=int, default=185,
                   help="边缘带内 RGB 最小值高于此值视为背景高亮")
    p.add_argument("--matte-upper", type=float, default=0.72,
                   help="只在该高度比例以上清理高亮边缘，避免削白衣")
    p.add_argument("--matte-feather", type=float, default=0.6)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                   help="并行裁图/抠图进程数")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-images", action="store_true",
                   help="只生成裁好的 input/；images/ 交给后续 matting 模型")
    p.add_argument("--keep-raw", action="store_true")
    return p.parse_args(argv)



def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from ..data.build.video import run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
