"""头/躯干**分层渲染 + 加权合成**：全项目唯一的合成实现。

为什么单独一个模块
------------------
此前"两张图拼起来"至少有三份实现：`core/ownership.py` 的 `render_owned`、
`train.py` 里 `--body` 的 `domain_head/domain_torso` 分支、以及评测脚本里
"头区 mask" 的近似。三份的 alpha 处理方式不同（union / 加权 / 硬 mask），
于是同一个模型在不同入口看起来不一样。

本模块只做一件事，并且把它做对：

    C = C_head · w_head + C_torso · w_torso
    A = clamp(A_head · w_head + A_torso · w_torso, 0, 1)
    color = C + background · (1 − A)

其中 `C_*` 必须是**预乘颜色**（即渲染时用零背景）。用零背景渲染是契约：
否则背景会被算进每一层的颜色里，两次合成后背景被重复叠加。
`render_layered` 负责满足这个契约，调用方不该绕开它。

⚠️ 为什么必须 clamp：`weights` 在过渡带里两层都覆盖到接近观测 alpha 的值，
加权和会 >1；不夹紧会在带内出现一圈"发亮"的环。

⚠️ 为什么不是 head-over-torso：过渡带里 head 的 alpha 本来就在下降，
直接 over 会露出底下的躯干、并把带内压暗一圈。加权混合让带内始终是
"两个完整渲染的过渡"，颜色连续。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..regions import RegionWeights
from ..types import GaussianSet, RenderOutput

if TYPE_CHECKING:  # pragma: no cover
    from ..camera import Camera
    from .rasterizer import SimpleRasterizer

__all__ = ["CompositeResult", "composite_layers", "render_layered"]


@dataclass
class CompositeResult:
    """分层渲染的完整结果（`out` 是可直接拿去算损失的合成图）。

    Attributes:
        out: 合成后的 `RenderOutput`（已叠背景）
        head / torso: 各层的**预乘**渲染（零背景），供分层损失使用
        weights: 使用的区域权重
    """

    out: RenderOutput
    head: RenderOutput
    torso: RenderOutput
    weights: RegionWeights


def _as_bg(background, batch: int, device, dtype) -> torch.Tensor:
    """背景色统一成 `[B,3,1,1]`。"""
    if background is None:
        return torch.zeros(batch, 3, 1, 1, device=device, dtype=dtype)
    bg = torch.as_tensor(background, device=device, dtype=dtype)
    if bg.ndim == 1:
        return bg.view(1, 3, 1, 1).expand(batch, -1, -1, -1)
    if bg.ndim == 2:
        return bg[:, :, None, None]
    if bg.ndim == 3:
        return bg[..., None, None]
    if bg.ndim == 4:
        return bg
    raise ValueError(f"背景色形状无法识别：{tuple(bg.shape)}")


def composite_layers(head: RenderOutput, torso: RenderOutput,
                     weights: RegionWeights, *,
                     background=None,
                     clamp_alpha: bool = True) -> RenderOutput:
    """把两层**预乘**渲染按区域权重合成。

    Args:
        head / torso: 用零背景渲染出来的层（`color` 即预乘前景色）
        weights: `RegionWeights`；只用 `head` 与 `torso` 两个权重
            （`collar` 的份额已按 1:1 摊到两者，见 `core.regions`）
        background: 背景色 `[3]` / `[B,3]` / `[B,3,1,1]`；`None` = 黑
        clamp_alpha: 是否把合成 alpha 夹到 `[0,1]`（默认开，见模块 docstring）

    Returns:
        合成后的 `RenderOutput`（`est_*`/`radii` 置空：分层模式下它们的
        语义需要回填，由 `render_layered` 负责）。
    """
    if head.color.shape != torso.color.shape:
        raise ValueError(
            f"两层的 color 形状必须一致，实际 {tuple(head.color.shape)} vs "
            f"{tuple(torso.color.shape)}")
    w = weights
    if w.batch_size != int(head.color.shape[0]):
        raise ValueError(
            f"权重 batch {w.batch_size} 与渲染 batch {head.color.shape[0]} 不一致")
    if (w.height, w.width) != (int(head.color.shape[2]), int(head.color.shape[3])):
        raise ValueError(
            f"权重分辨率 {(w.height, w.width)} 与渲染 "
            f"{(int(head.color.shape[2]), int(head.color.shape[3]))} 不一致")

    # 三个权重是互补的（head+collar+torso=1），但合成只有两层。
    # 必须把 collar 的份额**对半摊回**两层，否则带内 head+torso<1，
    # 合成 alpha 会塌出一个暗环（这正是"用 over 会变暗"的同一个坑）。
    #   head' = head + collar/2 = w（原始 head 软权重）
    #   torso' = torso + collar/2 = 1 − w
    total = (w.head + w.collar + w.torso).clamp_min(1e-6)
    half = 0.5 * w.collar
    wh = ((w.head + half) / total).to(head.color.dtype)
    wt = ((w.torso + half) / total).to(head.color.dtype)
    color = head.color * wh + torso.color * wt
    alpha = head.alpha * wh + torso.alpha * wt
    if clamp_alpha:
        alpha = alpha.clamp(0.0, 1.0)
    bg = _as_bg(background, int(alpha.shape[0]), alpha.device, alpha.dtype)
    color = color + bg * (1.0 - alpha)
    return RenderOutput(color=color, alpha=alpha)


def render_layered(
    gaussians: GaussianSet,
    head_mask: torch.Tensor,
    rasterizer: "SimpleRasterizer",
    camera: "Camera",
    background,
    weights: RegionWeights,
    *,
    build_graph: bool = False,
    target_image: torch.Tensor | None = None,
    exclude: torch.Tensor | None = None,
) -> CompositeResult:
    """把一套高斯按 `head_mask` 拆成两层，分别渲染再合成。

    Args:
        gaussians: 已变形到世界空间的高斯
        head_mask: `[N]` bool；True 归头层，False 归躯干层
        rasterizer / camera / background: 同 `render_gaussians`
        weights: 区域权重（决定每个像素用哪一层）
        build_graph: 是否保留计算图
        target_image: 训练态传入时回填 `est_color`/`est_weight`（供加密等使用）
        exclude: `[N]` bool，为 True 的高斯不参与渲染（如逐高斯静态淡出）

    Returns:
        `CompositeResult`
    """
    from .pipeline import render_gaussians

    if head_mask.ndim != 1:
        raise ValueError(f"head_mask 应为 [N]，实际 {tuple(head_mask.shape)}")
    if int(head_mask.shape[0]) != gaussians.num_gaussians:
        raise ValueError(
            f"head_mask 长度 {head_mask.shape[0]} 与高斯数 "
            f"{gaussians.num_gaussians} 不一致")
    head_mask = head_mask.to(gaussians.device, torch.bool)
    torso_mask = ~head_mask
    if exclude is not None:
        keep = ~exclude.to(gaussians.device, torch.bool)
        head_mask = head_mask & keep
        torso_mask = torso_mask & keep

    n = gaussians.num_gaussians
    b = gaussians.batch_size
    zeros = torch.zeros(b, 3, 1, 1, device=gaussians.device,
                        dtype=gaussians.color.dtype)

    def _subset(mask: torch.Tensor) -> GaussianSet:
        return GaussianSet(
            xyz=gaussians.xyz[:, mask],
            rotation=gaussians.rotation[:, mask],
            scaling=gaussians.scaling[:, mask],
            opacity=gaussians.opacity[:, mask],
            color=gaussians.color[:, mask],
            space=gaussians.space,
        )

    ctx = torch.enable_grad() if build_graph else torch.no_grad()
    with ctx:
        out_head = render_gaussians(_subset(head_mask), rasterizer, camera,
                                    zeros, target_image=target_image,
                                    build_graph=build_graph)
        out_torso = render_gaussians(_subset(torso_mask), rasterizer, camera,
                                     zeros, target_image=target_image,
                                     build_graph=build_graph)
        out = composite_layers(out_head, out_torso, weights,
                               background=background)

    # est_color/est_weight 按原始高斯顺序回填，保证加密/诊断仍可用
    if target_image is not None and out_head.est_color is not None:
        est_color = out_head.est_color.new_zeros(b, n, 3)
        est_weight = out_head.est_weight.new_zeros(b, n)
        radii = out_head.radii.new_zeros(b, n)
        if bool(head_mask.any()):
            est_color[:, head_mask] = out_head.est_color
            est_weight[:, head_mask] = out_head.est_weight
            radii[:, head_mask] = out_head.radii
        if bool(torso_mask.any()):
            est_color[:, torso_mask] = out_torso.est_color
            est_weight[:, torso_mask] = out_torso.est_weight
            radii[:, torso_mask] = out_torso.radii
        out.est_color, out.est_weight, out.radii = est_color, est_weight, radii
    return CompositeResult(out=out, head=out_head, torso=out_torso,
                           weights=weights)
