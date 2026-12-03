#!/usr/bin/env python
"""生长路线训练入口：**从纯头模型长出躯干**（一个模型，一次渲染）。

用法::

    conda activate live3dgs
    python scripts/train_growth.py --subject user1 --work-name growth \\
        --init-ply models/user1/base/model.ply \\
        --model-config models/user1/base/config.yaml --regions

与另外两个入口的分工：

- `scripts/train.py`：纯头层（FLAME + 牙齿），视角是**头转**；
- `scripts/train_unified.py`：一个集合 = 头 + 静态躯干（复合拓扑，躯干来自资产）；
- 本入口：一个集合 = 头 + **生出来的**躯干（自由高斯，不属于任何面）。

不支持（会明确报错）：`--layer`、`--stage hard_surface`、`--repair-dir`。
新视角监督关闭：它按 FLAME 表面判"溢出"，会把生出来的躯干判成溢出。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: F401
from live3dgsavatar.pipeline import args as args_parser  # noqa: E402
from live3dgsavatar.growth import pipeline  # noqa: E402

DESCRIPTION = "训练生长模型（纯头 + 从颈根长出来的躯干）"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = args_parser.build_parser(DESCRIPTION)
    g = p.add_argument_group("生长模型")
    g.add_argument("--ring-step-mm", type=float, default=None,
                   help="相邻两环的垂直间距（毫米，默认取配置 8）")
    g.add_argument("--ring-spacing-mm", type=float, default=None,
                   help="环上采样间距（毫米，默认 10）")
    g.add_argument("--ring-margin-mm", type=float, default=None,
                   help="相对 GT 轮廓内缩（毫米，默认 4）")
    g.add_argument("--max-rings", type=int, default=None,
                   help="最多铺多少环（默认 64）")
    g.add_argument("--birth-opacity", type=float, default=None,
                   help="出生高斯的初始不透明度（概率，默认 0.7）")
    g.add_argument("--free-head", action="store_true",
                   help="允许头部继续学（默认整块冻结：头已收敛，再训会漂）")
    g.add_argument("--anchor-mm", type=float, default=None,
                   help="生出来的行允许漂移的半径（毫米，默认 10；0=不限）")
    g.add_argument("--scale-cap-mm", type=float, default=None,
                   help="切向尺度上限（毫米；0=不限）。卡住大高斯，逼出更多小高斯")
    g.add_argument("--scale-cap-normal-mm", type=float, default=None,
                   help="法向尺度上限（毫米；0=不限）")
    g.add_argument("--scale-cap-scope", choices=("all", "neck", "born"),
                   default=None,
                   help="尺度上限作用范围：all=全部 / neck=头层颈部+生出来的行（默认）/ born=只生出来的行")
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
