"""训练、验证、评测共用的**唯一**前向入口。

之前三者各写一遍：训练走 `deform → clamp → frontface → render_gaussians`，
验证直接 `render_frame` —— 早停选的模型和训练时的模型不是同一个。把"怎么
构造高斯、要不要裁尺度、要不要剔背面"收成一个 `ForwardOptions`，调用方只
声明意图。

用法::

    opts = ForwardOptions(build_graph=True, frontface=True,
                          clamp_max_scale=0.002)
    res = forward_avatar(avatar, rasterizer, mesh, weight, camera, bg,
                         options=opts, target_image=target)
    res.out.color / res.out.alpha / res.gaussians
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from ..core.avatar import GaussianAvatar
    from ..core.render import RenderOutput, SimpleRasterizer
    from ..core.types import Camera, Mesh


@dataclass(frozen=True)
class ForwardOptions:
    """前向的行为开关（训练与验证必须用同一份）。

    Attributes:
        build_graph: 是否保留计算图（训练 True，验证/评测 False）。
        frontface: 是否剔除背面高斯（几何初始化/排查时可用）。
        update_front_only: 是否只保留朝向相机的高斯：前向时把背面 opacity
            置 0，并阻断背面行梯度（训练半头壳用）。
        soft_front_only: 软 front-only：前面和垂直方向权重 1，从垂直开始
            平滑降到反向 0；权重只缩放 opacity/梯度，不回传几何。
        clamp_max_scale: 切向尺度硬上限（米）；``None`` 表示不裁。
        rows: 可选 ``[N]`` bool；只把这些行送进光栅化（用于单独监督一部分
            高斯，例如只渲躯干）。``None`` 表示全部。
    """

    build_graph: bool = False
    frontface: bool = False
    update_front_only: bool = False
    soft_front_only: bool = False
    clamp_max_scale: float | None = None
    rows: object | None = None


@dataclass
class ForwardResult:
    """一次前向的结果：渲染输出 +（可选）中间高斯。

    `gaussians` 只在需要几何约束时非空——走快速路径
    （`render_frame`）时没有中间高斯可拿。
    """

    out: "RenderOutput"
    gaussians: object | None = None


def forward_avatar(avatar: "GaussianAvatar", rasterizer: "SimpleRasterizer",
                   mesh: "Mesh", weight, camera: "Camera", background,
                   *, options: ForwardOptions | None = None,
                   target_image=None) -> ForwardResult:
    """按 `options` 跑一次前向；训练/验证/评测都从这里走。"""
    from ..core.render import render_frame, render_gaussians
    from ..core.render.frontface import frontface_gaussians

    opts = options or ForwardOptions()
    if opts.soft_front_only and (opts.frontface or opts.update_front_only):
        raise ValueError(
            "soft_front_only 不能与 frontface/update_front_only 同时启用")
    if (opts.frontface or opts.update_front_only
            or opts.soft_front_only
            or opts.clamp_max_scale is not None
            or opts.rows is not None):
        from ..core.types import GaussianSet

        gs = avatar.deform(mesh, weight)
        if opts.clamp_max_scale is not None:
            gs.scaling = gs.scaling.clamp(max=float(opts.clamp_max_scale))
        if opts.frontface or opts.update_front_only:
            gs = frontface_gaussians(gs, camera, mesh, avatar.binding_face_id)
        if opts.update_front_only:
            from ..core.render.frontface import (detach_back_gaussians,
                                                 frontface_mask)
            front = frontface_mask(gs, camera, mesh, avatar.binding_face_id)
            gs = detach_back_gaussians(gs, front)
        if opts.soft_front_only:
            from ..core.render.frontface import soft_frontface_gaussians

            gs = soft_frontface_gaussians(
                gs, camera, mesh, avatar.binding_face_id)
        if opts.rows is not None:
            rows = opts.rows.to(gs.xyz.device).bool()
            if int(rows.numel()) != int(gs.num_gaussians):
                raise ValueError(
                    f"ForwardOptions.rows 长度 {int(rows.numel())} 与高斯数 "
                    f"{int(gs.num_gaussians)} 不一致")
            gs = GaussianSet(
                xyz=gs.xyz[:, rows], rotation=gs.rotation[:, rows],
                scaling=gs.scaling[:, rows], opacity=gs.opacity[:, rows],
                color=gs.color[:, rows], space=gs.space)
        out = render_gaussians(gs, rasterizer, camera, background,
                               target_image=target_image,
                               build_graph=opts.build_graph)
        return ForwardResult(out, gs)
    out = render_frame(avatar, rasterizer, mesh, weight, camera, background,
                       target_image=target_image,
                       build_graph=opts.build_graph)
    return ForwardResult(out, None)
