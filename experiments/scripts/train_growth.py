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
sys.path.insert(0, str(REPO_ROOT))

import live3dgsavatar  # noqa: F401
from experiments import args as args_parser  # noqa: E402
from experiments.growth import pipeline  # noqa: E402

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
    # `--scale-cap-mm` / `--scale-cap-normal-mm` 在共享参数里（纯头层也用），
    # 这里只多一个"作用范围"。
    g.add_argument("--scale-cap-scope", choices=("all", "neck", "born"),
                   default=None,
                   help="尺度上限作用范围：all=全部 / neck=头层颈部+生出来的行（默认）/ born=只生出来的行")
    g.add_argument("--head-residual", action="store_true",
                   help="E6：冻结原头层，在颈根/头顶追加头绑定残差行")
    g.add_argument("--residual-neck-mm", type=float, default=None,
                   help="颈根残差带半高（毫米，默认 40）")
    g.add_argument("--residual-top-quantile", type=float, default=None,
                   help="头顶/发区按 world y 的分位阈值（默认 0.75）")
    g.add_argument("--residual-back-quantile", type=float, default=None,
                   help="头顶/发区只取 z 的后半分位（默认 0.5，去掉前脸）")
    g.add_argument("--residual-max-abs-x-mm", type=float, default=None,
                   help="颈根残差只取 |x| 不超过该值的父行（0=不限）")
    g.add_argument("--residual-rows", type=int, default=None,
                   help="最多追加多少头绑定残差行（默认 8000）")
    g.add_argument("--residual-scale", type=float, default=None,
                   help="残差子行相对父行的尺度倍率（默认 0.5）")
    g.add_argument("--residual-opacity", type=float, default=None,
                   help="残差子行相对父行的不透明度倍率（默认 0.7）")
    g.add_argument("--residual-jitter", type=float, default=None,
                   help="残差子行沿父尺度的偏移倍率（默认 0.8）")
    g.add_argument("--residual-novel-view", action="store_true",
                   help="E6 显式开启新视角 spill（默认关；配合 --nv-* 使用）")
    g.add_argument("--residual-scale-cap-mm", type=float, default=None,
                   help="E6 残差行切向尺度硬上限（毫米，默认 0=不限）")
    g.add_argument("--residual-normal-cap-mm", type=float, default=None,
                   help="E6 残差行法向尺度硬上限（毫米，默认 0=不限）")
    g.add_argument("--residual-basis-gain", type=float, default=None,
                   help="E6 出生时继承父行基的比例（0=不继承，1=复制，默认 1）")
    g.add_argument("--residual-energy", type=float, default=None,
                   help="E6 残差基能量权重（0=关）")
    g.add_argument("--residual-energy-start", type=int, default=None,
                   help="E6 从第几步开始残差基能量")
    g.add_argument("--residual-scale-energy", type=float, default=None,
                   help="E6 残差行 scale×opacity 软能量权重（0=关）")
    g.add_argument("--residual-scale-energy-mm", type=float, default=None,
                   help="E6 scale 软能量阈值（毫米，默认 6）")
    g.add_argument("--residual-outer-densify", action="store_true",
                   help="E6 只对已有外侧残差行追加更小残差行")
    g.add_argument("--residual-outer-min-x-mm", type=float, default=None,
                   help="外侧残差行 |x| 阈值（毫米，默认 80）")
    g.add_argument("--residual-outer-children", type=int, default=None,
                   help="每个外侧父行追加几个子行（默认 3）")
    g.add_argument("--residual-outer-scale", type=float, default=None,
                   help="外侧子行相对父行的尺度（默认 0.25）")
    g.add_argument("--residual-outer-opacity", type=float, default=None,
                   help="外侧子行相对父行的不透明度（默认 0.7）")
    g.add_argument("--residual-outer-jitter", type=float, default=None,
                   help="外侧子行沿父尺度的偏移（默认 0.6）")
    g.add_argument("--residual-outer-max-rows", type=int, default=None,
                   help="外侧追加行上限（默认 4000）")
    g.add_argument("--residual-shoulder", action="store_true",
                   help="E13：追加独立肩部组（共享颈根刚体参考系）")
    g.add_argument("--residual-shoulder-opacity", type=float, default=None,
                   help="独立肩部初始不透明度（默认 0.7）")
    g.add_argument("--residual-shoulder-local", action="store_true",
                   help="E13：放开肩部局部几何/基（默认冻结几何）")
    g.add_argument("--residual-shoulder-adaptive", action="store_true",
                   help="E16：从参考帧躯干前景/轮廓自适应补独立种子")
    g.add_argument("--residual-shoulder-stride", type=int, default=None,
                   help="自适应种子的网格步长（像素，默认 6）")
    g.add_argument("--residual-shoulder-max-rows", type=int, default=None,
                   help="自适应种子上限（默认 6000）")
    g.add_argument("--residual-torso-mlp", action="store_true",
                   help="E18：给 root-follow 躯干加独立小 MLP")
    g.add_argument("--residual-torso-hidden", type=int, default=None,
                   help="torso MLP 隐藏层宽度（默认 32）")
    g.add_argument("--residual-torso-lr", type=float, default=None,
                   help="torso MLP 学习率（默认 1e-3）")
    g.add_argument("--residual-torso-pose", action="store_true",
                   help="torso MLP 额外吃 root rotation/translation（等价 input=full）")
    g.add_argument("--residual-torso-input", choices=("full", "pose", "blend"),
                   default=None, help="torso MLP 输入：full=D+9 / pose=9 / blend=D")
    g.add_argument("--residual-torso-depth", type=int, default=None,
                   help="torso MLP 隐藏层数（默认 1）")
    g.add_argument("--residual-torso-scale", action="store_true",
                   help="放开 torso 行 scaling（逐行静态尺度）")
    g.add_argument("--residual-torso-rotation-basis", action="store_true",
                   help="启用 torso rotation_b 基（MLP 输出旋转残差）")
    g.add_argument("--residual-torso-color-basis", action="store_true",
                   help="启用 torso color_b 基（MLP 输出颜色残差）")
    g.add_argument("--residual-shoulder-densify", action="store_true",
                   help="E26：出生时对 root 组边缘行做局部 densify")
    g.add_argument("--residual-shoulder-densify-count", type=int, default=None,
                   help="边缘 densify 行数上限（默认 2000）")
    g.add_argument("--residual-shoulder-gravity", type=float, default=None,
                   help="root 组局部引力平滑强度（默认 0）")
    g.add_argument("--residual-shoulder-gravity-iters", type=int, default=None,
                   help="局部引力迭代次数（默认 2）")
    # 通用几何正则覆盖（只作用于 E6 的残差行；参数源仍是 configs/）
    g.add_argument("--geo-scale-soft", type=float, default=None,
                   help="E6：切向尺度过大的软惩罚权重（0=关）")
    g.add_argument("--geo-scale-soft-mm", type=float, default=None,
                   help="E6：scale_soft 的切向阈值（毫米）")
    g.add_argument("--geo-scale-smooth", type=float, default=None,
                   help="E6：UV 邻域 log-scale 平滑权重")
    g.add_argument("--geo-offset-smooth", type=float, default=None,
                   help="E6：UV 邻域 offset 平滑权重")
    g.add_argument("--geo-normal-smooth", type=float, default=None,
                   help="E6：UV 邻域法向平滑权重")
    g.add_argument("--geo-color-smooth", type=float, default=None,
                   help="E6：UV 邻域颜色平滑权重")
    g.add_argument("--geo-basis-l2", type=float, default=None,
                   help="E6：残差行形变基 L2 权重")
    g.add_argument("--geo-normal-align", type=float, default=None,
                   help="E6：法向对齐 FLAME 面法线的权重")
    g.add_argument("--geo-skin-mm", type=float, default=None,
                   help="E6：只正则离 FLAME 表面该距离内的高斯（毫米）")
    g.add_argument("--geo-start", type=int, default=None,
                   help="E6：从第几步开始几何正则")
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
