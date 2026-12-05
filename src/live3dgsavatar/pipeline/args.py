"""训练命令行参数 —— **唯一实现**。

`scripts/train.py`（纯头层 / 躯干层）与 `scripts/train_unified.py`（统一模型）
共用这一份开关；统一模型专属的策略参数由它自己的入口追加。

约定：这里每个 `--xxx` 的默认值都是 `None`（或该开关的"未指定"哨兵），
真正的取值顺序（命令行 > 环境变量 > YAML > 兜底）在
`live3dgsavatar.pipeline.settings.build_settings`。**不要**在这里写默认数值，
否则就会出现第二处默认值。
"""

from __future__ import annotations

import argparse
from pathlib import Path

DESCRIPTION = "训练一个约简高斯 blendshape 头像"


def build_parser(description: str = DESCRIPTION) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--subject", default=None, help="对象名（默认取配置）")
    p.add_argument("--recipe", default=None,
                   help="训练配方名：读 configs/train_<recipe>.yaml（参数唯一来源）")
    p.add_argument("--work-name", default=None, help="版本名（默认取配置）")
    p.add_argument("--iterations", type=int, default=None, help="覆盖训练步数")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--blend-start", type=int, default=None,
                   help="第几步开始启用形变基（默认取 config，当前 0）")
    p.add_argument("--mask-weight", type=float, default=None,
                   help="背景在损失里的权重；1 表示与前景同权（默认）")
    p.add_argument("--ssim-weight", type=float, default=None,
                   help="SSIM 项权重（默认取 config，当前 0.1）")
    p.add_argument("--lpips-weight", type=float, default=None,
                   help="LPIPS 项权重（默认 0；建议 >=20000 步再开 0.01–0.03）")
    p.add_argument("--lpips-from", type=int, default=None,
                   help="第几步开始启用 LPIPS（默认取配置）")
    p.add_argument("--random-bg", action="store_true",
                   help="每批随机背景色（RGBAvatar 的 random_bg_color）")
    p.add_argument("--train-split", choices=("train", "all"), default=None,
                   help="训练帧来源：train=前 70%%（默认）；all=全数据集"
                        "（仅用于对齐后训练口径的诊断，会让留出集指标虚高）")
    p.add_argument("--test-ratio", type=float, default=None,
                   help="验证集比例（0.3 表示末尾 30%%，默认 0.3）")
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--patience", type=int, default=None,
                   help="验证连续多少次无提升就停（次数 × eval-every 步）")
    p.add_argument("--min-delta", type=float, default=None,
                   help="认为'有提升'的最小 dB 幅度")
    p.add_argument("--prefetch-workers", type=int, default=None,
                   help="后台预取线程数；0 表示不预取")
    p.add_argument("--early-metric",
                   choices=("psnr", "psnr_surface", "score"),
                   default=None,
                   help="早停指标；psnr=mask 内 PSNR，psnr_surface=FLAME 表面内 PSNR"
                        "（几何初始化阶段默认）")
    p.add_argument("--eval-frames", type=int, default=None,
                   help="验证只用其中 N 帧（等间隔抽样）；缺省用全部留出集")
    p.add_argument("--early-stop-after", type=int, default=None,
                   help="第几步之后允许早停；几何初始化默认 200，其余默认 blend_start+1000")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model-config", type=Path, default=None,
                   help="模型结构配置（默认：模型目录里的 config.yaml，"
                        "没有就用仓库模板 configs/model.yaml）")
    p.add_argument("--stage", choices=("base", "hard_surface"), default=None,
                   help="训练阶段标签：base 保持旧流程；hard_surface 从 UV/FLAME "
                        "初始化，先拟合几何表面（可选工具，主流程不用）")
    p.add_argument("--surface-spill-weight", type=float, default=None,
                   help="几何初始化：FLAME 表面外半透明溢出的权重（默认取配置）")
    p.add_argument("--surface-margin", type=int, default=None,
                   help="几何初始化：surface_spill 的边界余量像素")
    p.add_argument("--surface-every", type=int, default=None,
                   help="几何初始化：每多少步计算一次表面 alpha 约束；默认取配置")
    p.add_argument("--surface-point-weight", type=float, default=None,
                   help="几何初始化：高斯中心到 FLAME 表面的距离权重")
    p.add_argument("--surface-normal-weight", type=float, default=None,
                   help="几何初始化：最短轴与面法线对齐权重")
    p.add_argument("--surface-scale-weight", type=float, default=None,
                   help="几何初始化：法向尺度压短权重")
    p.add_argument("--surface-size-weight", type=float, default=None,
                   help="几何初始化：切向尺度上限权重")
    p.add_argument("--surface-iso-weight", type=float, default=None,
                   help="几何初始化：切向两轴等长（小圆片）权重")
    p.add_argument("--surface-max-scale", type=float, default=None,
                   help="几何初始化：切向尺度上限（米）")
    p.add_argument("--surface-outside-weight", type=float, default=None,
                   help="几何初始化：FLAME 表面外 alpha 归零权重")
    p.add_argument("--alpha-weight", type=float, default=None,
                   help="alpha 直接监督权重：向 GT 前景 mask 回归（0=关）")
    p.add_argument("--surface-bg-weight", type=float, default=None,
                   help="几何初始化：FLAME 表面内、原图无数据区域的 alpha 归零权重")
    p.add_argument("--repair-dir", type=Path, default=None,
                   help="几何初始化：额外混入的 SyncFix 修复图目录")
    p.add_argument("--repair-schedule", default=None,
                   choices=("none", "linear", "cosine", "ratio"),
                   help="修复图退火：linear/cosine 衰减权重；ratio 后期减半（2/8→1/8）")
    p.add_argument("--repair-final-weight", type=float, default=None,
                   help="退火结束时的修复图样本权重（默认见配置）")
    p.add_argument("--repair-per-batch", type=int, default=None,
                   help="每个 batch 的修复图数量；缺省为 batch/2")
    p.add_argument("--repair-alpha-weight", type=float, default=None,
                   help="修复帧的 alpha 监督权重（默认 1；目标为几何有效区）")
    p.add_argument("--mask", choices=("full", "surface"), default=None,
                   help="损失/指标的 mask 口径：surface（默认）= 只在 FLAME 网格"
                        "投影范围内（外扩 --mask-dilate 像素）算，网格外不看；"
                        "full = 全图前景。复合拓扑（统一模型/生长路线）只接受 full")
    p.add_argument("--mask-dilate", type=int, default=None,
                   help="surface mask 外扩像素（默认取配置 train.pipeline.mask.dilate）")
    p.add_argument("--mask-out", type=float, default=None,
                   help="mask 外 alpha 压到 0 的权重（默认取配置；防漂浮高斯）")
    # 旧名字，保留给已有脚本与肌肉记忆；与 --mask 同义
    p.add_argument("--territory", choices=("off", "surface"), default=None,
                   help=argparse.SUPPRESS)
    p.add_argument("--territory-dilate", type=int, default=None,
                   help=argparse.SUPPRESS)
    p.add_argument("--scale-cap-mm", type=float, default=None,
                   help="切向尺度上限（毫米；0=不限）。卡住大高斯，逼出更多小高斯")
    p.add_argument("--scale-cap-normal-mm", type=float, default=None,
                   help="法向尺度上限（毫米；0=不限）")
    p.add_argument("--angle-weight", type=float, default=0.0,
                   help="训练帧按 |yaw| 加权的尺度：20 = 每 20° 权重翻倍；0=均匀")
    p.add_argument("--freeze-xyz", action="store_true",
                   help="冻结 xyz / xyz_b（只训练外观与形状参数）")
    p.add_argument("--densify", action="store_true",
                   help="统一集合加密：全部高斯漂移，高残差处统一 split/prune")
    p.add_argument("--densify-every", type=int, default=None)
    p.add_argument("--densify-count", type=int, default=None)
    p.add_argument("--densify-max", type=int, default=None)
    p.add_argument("--densify-prune-opacity", type=float, default=None)
    p.add_argument("--densify-split-mode", choices=("copy", "subdivide"),
                   default=None,
                   help="copy=父不动+追加副本（偏软）；subdivide=父换成两个子高斯")
    p.add_argument("--densify-split-jitter", type=float, default=None,
                   help="分裂副本沿自身尺度的随机位移倍数（1σ；0=原地复制）")
    p.add_argument("--hard-xyz-lr", type=float, default=None,
                   help="分层全量阶段的 xyz 小学习率；缺省沿用默认")
    p.add_argument("--hard-offset-cap", type=float, default=None,
                   help="几何初始化：切空间偏移上限（米）；每步后投影，防止长训练缓慢外漂")
    p.add_argument("--resume-hard", action="store_true",
                   help="hard_surface 阶段允许 --init-ply 热启动（带几何约束的 refine）")
    p.add_argument("--init-ply", type=Path, default=None,
                   help="从已有 PLY warm start（默认从 UV 绑定新建）")

    p.add_argument("--lr-scale", type=float, default=1.0,
                   help="所有参数组学习率乘该系数（warm start 微调用，默认 1）")
    # 训练结果**总是**写到 models/<对象>/<work-name>（覆盖同名版本），
    # 不再有"先占位再 force"的流程；--force 仅为老脚本兼容保留，无实际作用。
    p.add_argument("--force", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--nv-every", type=int, default=None,
                   help="每 N 步做一次新视角几何监督；0 关闭（默认取配置）")
    p.add_argument("--nv-hole-weight", type=float, default=None,
                   help="新视角 supported 面上的 alpha 孔洞权重（默认 0）")
    p.add_argument("--nv-spill-weight", type=float, default=None,
                   help="新视角表面外半透明溢出权重（默认 0）")
    p.add_argument("--nv-spill-margin", type=int, default=None,
                   help="FLAME 表面外扩多少像素后仍允许（给头发留余量）")
    p.add_argument("--nv-alpha-min", type=float, default=None,
                   help="溢出惩罚的 alpha 下限（默认 0.05）")
    p.add_argument("--nv-alpha-max", type=float, default=None,
                   help="溢出惩罚的 alpha 上限（默认 0.6；实色头发不罚）")
    p.add_argument("--nv-min-px", type=int, default=None,
                   help="面至少多少真实前景像素才算 supported")
    p.add_argument("--nv-frames", type=int, default=None,
                   help="统计逐面支持时抽多少帧真实图（默认 80）")
    p.add_argument("--nv-yaws", type=float, nargs="+", default=None,
                   help="新视角的 yaw 候选（默认 ±10/20/30/40）")
    p.add_argument("--layer", choices=("all", "head"), default=None,
                   help="纯头层的两种口径：all=单模型（默认，无姿态驱动）/ "
                        "head=FLAME 头（可用 RDF 头转驱动 + 本层区域 alpha）。"
                        "头与上半身合一的训练走 scripts/train_unified.py")
    p.add_argument("--regions", dest="regions", action="store_true",
                   default=None,
                   help="启用头/颈带/躯干区域化训练（读 datasets/<对象>/region_masks.npz）")
    p.add_argument("--no-regions", dest="regions", action="store_false",
                   help="关闭区域化训练（覆盖 configs/regions.yaml）")
    p.add_argument("--region-masks", type=Path, default=None,
                   help="区域掩码路径（默认 <数据集>/region_masks.npz）")
    p.add_argument("--region-band-px", type=float, default=None,
                   help="接缝过渡带宽度（像素；默认取 configs/regions.yaml）")

    p.add_argument("--no-spill", action="store_true",
                   help="关闭新视角 spill（原版无几何监督基线）")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--promote-name", default=None,
                   help=argparse.SUPPRESS)   # 旧名字：已等价于 --work-name
    p.add_argument("--dry-run", action="store_true",
                   help="不需要 GPU：检查数据与配置，打印将要做的事")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)
