"""区域掩码命令：CLI 解析。"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..config import repo_root


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="生成训练用的区域掩码（领口接缝）")
    p.add_argument("--subject", default=None, help="对象名（默认取配置）")
    p.add_argument("--data-dir", type=Path, default=None,
                   help="数据集目录（默认按配置解析 datasets/<对象>）")
    p.add_argument("--out", type=Path, default=None,
                   help="输出路径（默认 <数据集>/region_masks.npz）")
    p.add_argument("--model", type=Path,
                   default=repo_root() / "data/matting/clothes_seg",
                   help="人像解析权重目录")
    p.add_argument("--labels-dir", type=Path, default=None,
                   help="预计算标签图目录（<name>.npy，int32 标签）；给了就不跑模型")
    p.add_argument("--device", default="cuda", help="分割模型推理设备")
    p.add_argument("--band-px", type=float, default=None,
                   help="过渡带宽度（默认 20 px）")
    p.add_argument("--outside", choices=("top", "ignore"), default=None,
                   help="接缝折线 x 范围外的列怎么处理（默认 top）")
    p.add_argument("--smooth-px", type=int, default=None,
                   help="沿列平滑窗口（默认 9 px）")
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



def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from ..data.build.regions import run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
