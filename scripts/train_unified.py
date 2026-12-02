#!/usr/bin/env python
"""统一模型训练入口：**一个**高斯集同时覆盖头和上半身。

从合并模型出发（`models/<对象>/<work>/` 里带 `static_mesh.npz` 的那个），
在复合拓扑上继续训：躯干段按归属冻结几何，只学颜色/不透明度。

用法::

    conda activate live3dgs
    python scripts/train_unified.py --subject <对象> --work-name unified \\
        --init-ply models/<对象>/unified/model.ply --regions

**与 `scripts/train.py` 的分工**：那边是分层路线（纯头层 / 独立躯干层），
这边是统一路线。两者共用 `src/live3dgsavatar/` 里的库（数据源、渲染、目标
函数、训练循环、存档与报告）；本脚本只解析命令行并转交给
`unified.pipeline.run`，编排逻辑在 `src/live3dgsavatar/unified/pipeline.py`。

不支持（会明确报错）：`--layer`、`--stage hard_surface`、`--repair-dir`、
`--densify`。新视角监督强制关闭 —— 它按 FLAME 表面判定溢出，会把躯干当成
溢出。原因见 `docs/UNIFIED.md`。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: F401
from live3dgsavatar.pipeline import args as args_parser  # noqa: E402
from live3dgsavatar.unified import pipeline  # noqa: E402

DESCRIPTION = "训练统一模型（一个高斯集：头 + 上半身）"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = args_parser.build_parser(DESCRIPTION)
    g = p.add_argument_group("统一模型")
    g.add_argument("--static-mesh", type=Path, default=None,
                   help="静态子网格 npz；默认取 work 目录里的 static_mesh.npz")
    g.add_argument("--no-freeze-static", action="store_true",
                   help="不冻结躯干段几何与形变基（A/B 基线，默认冻结）")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from live3dgsavatar.config import load_config

    cfg = load_config()
    if not bool(cfg.get("train.pipeline.enabled", True)):
        raise SystemExit(
            "[error] train.pipeline.enabled=false：训练入口已关闭（configs/train.yaml）")
    return pipeline.run(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
