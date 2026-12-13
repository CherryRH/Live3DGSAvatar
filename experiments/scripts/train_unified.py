#!/usr/bin/env python
"""统一模型训练入口：**一个**高斯集同时覆盖头和上半身。

从合并模型出发（`models/<对象>/<work>/` 里带 `static_mesh.npz` 的那个），
在复合拓扑上继续训：躯干段按归属冻结几何/形变基，只学颜色/不透明度。

用法::

    conda activate live3dgs
    python scripts/train_unified.py --subject <对象> --work-name unified \\
        --init-ply models/<对象>/unified/model.ply --regions

**与 `scripts/train.py` 的分工**：那边是分层路线（纯头层 / 独立躯干层），
这边是统一路线。两者共用 `src/live3dgsavatar/` 里的库（数据源、渲染、目标
函数、训练循环、存档与报告）；本脚本只解析命令行并转交给
`unified.pipeline.run`，编排逻辑在 `src/live3dgsavatar/unified/pipeline.py`。

不支持（会明确报错）：`--layer`、`--stage hard_surface`、`--repair-dir`、
`--mask surface`。原因见 `docs/UNIFIED.md`。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

import live3dgsavatar  # noqa: F401
from experiments import args as args_parser  # noqa: E402
from experiments.unified import pipeline  # noqa: E402

DESCRIPTION = "训练统一模型（一个高斯集：头 + 上半身）"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = args_parser.build_parser(DESCRIPTION)
    g = p.add_argument_group("统一模型")
    g.add_argument("--static-mesh", type=Path, default=None,
                   help="静态子网格 npz；默认取 work 目录里的 static_mesh.npz")
    g.add_argument("--no-freeze-static", action="store_true",
                   help="不冻结躯干段几何与形变基（A/B 基线，默认冻结）")
    g.add_argument("--freeze-head", action="store_true",
                   help="E1：整块冻结 avatar 初始化的头（几何/颜色/不透明度/基）")
    g.add_argument("--loss-domain", choices=("full", "inside", "outside"),
                   default=None,
                   help="训练损失的像素域；outside=只训 surface 外（E1）")
    g.add_argument("--free-static-geometry", action="store_true",
                   help="躯干段的几何（xyz/scaling/rotation）可继续学；"
                        "形变基仍冻结（静态几何不能跟头动）")
    g.add_argument("--no-ownership", action="store_true",
                   help="不用渲染导出的逐像素归属（退回数据侧区域掩码，实验口径）")
    g.add_argument("--ownership-scale", type=float, default=None,
                   help="归属图分辨率比例（默认 0.5；1=全分辨率）")
    g.add_argument("--region-coefs", type=float, nargs=3, default=None,
                   metavar=("HEAD", "COLLAR", "TORSO"),
                   help="区域损失系数（默认取配置：1 0 1；collar 恒 0）")
    g.add_argument("--no-densify", action="store_true",
                   help="关掉配额加密（默认取配置，当前关）")
    g.add_argument("--densify-shares", type=float, nargs=2, default=None,
                   metavar=("HEAD", "TORSO"),
                   help="目标容量占比；缺省按两块归一化损失自动定")
    g.add_argument("--offset-cap-mm", type=float, default=None,
                   help="每步把切空间偏移拉回该半径（毫米）；0=不限制（默认）")
    g.add_argument("--densify-alpha", type=float, default=None,
                   help="自动配额的指数（share ∝ loss^alpha，默认 1）")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from live3dgsavatar.config import load_config
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.apply import apply_recipe, load_recipe

    cfg = load_config()
    if args.recipe:
        apply_recipe(cfg, load_recipe(args.recipe))
    if not bool(cfg.get("train.pipeline.enabled", True)):
        raise SystemExit(
            "[error] train.pipeline.enabled=false：训练入口已关闭（configs/train.yaml）")
    return pipeline.run(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
