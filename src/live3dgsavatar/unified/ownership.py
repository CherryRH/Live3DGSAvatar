"""逐像素归属：从**渲染结果**反推"这块像素是谁画的"，不读任何掩码。

做法是再光栅化一遍，把每个高斯的所属域当颜色画出来：

    own(x) = Σ_i α_i(x)·label_i / Σ_i α_i(x),   label_i = 1 ⇔ i 属于躯干

`own ∈ [0,1]` 是"这个像素由躯干贡献的比例"。头/躯干交界处两边各画一半，
所以它**天然是软的** —— 不需要 20px 过渡带，也不需要接缝行号。

代价：多一次光栅化。归属是平滑量，默认在半分辨率上算再双线性放大，
单步耗时约 +25%。归属不参与求导（`no_grad`），它只决定损失的归一化分母。

铁律：归属**只**决定损失权重与分裂配额，永不禁止任何高斯画任何像素。
"""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F

from live3dgsavatar.core.color import SH_C0
from live3dgsavatar.core.regions import RegionWeights
from live3dgsavatar.core.types import Camera, Mesh

#: 归属图的最小 alpha；低于它的像素没有"谁"可言
_EPS = 1e-6


def scaled_camera(camera: Camera, scale: float) -> Camera:
    """按比例缩小分辨率与内参（归属图不需要全分辨率）。"""
    if scale >= 1.0:
        return camera
    if scale <= 0.0:
        raise ValueError(f"scale 必须为正，实际 {scale}")
    return Camera(
        K=camera.K * torch.tensor([scale, scale, 1.0], device=camera.K.device,
                                  dtype=camera.K.dtype).view(1, 3, 1),
        w2c=camera.w2c,
        width=max(1, int(round(camera.width * scale))),
        height=max(1, int(round(camera.height * scale))),
        znear=camera.znear, zfar=camera.zfar)


def label_colors(labels: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """`[N]` 标签 → `[B,N,1,3]` 的 SH 直流系数（只有第 0 通道带标签）。

    光栅化器把直流系数映射成颜色是 `rgb = SH_C0·dc + 0.5`（参照实现的约定），
    所以这里先取反：喂 `(label-0.5)/SH_C0` 才能在 alpha 加权混完后
    直接得到 `rgb = Σα·label / Σα`，即归属概率。
    """
    n = int(labels.numel())
    if tuple(like.shape[1:2]) != (n,):
        raise ValueError(
            f"标签数 {n} 与高斯数 {int(like.shape[1])} 不一致")
    out = torch.zeros_like(like)
    out[..., 0] = ((labels.to(like.dtype) - 0.5) / SH_C0).view(1, n, 1)
    return out


def ownership_map(avatar, rasterizer, mesh: Mesh, weight, camera: Camera,
                  labels: torch.Tensor, *, scale: float = 0.5,
                  render=None) -> torch.Tensor:
    """渲染一张"躯干归属概率"图，`[B,1,H,W]`，值域 `[0,1]`。

    Args:
        avatar: 高斯模型（`deform` 出与训练同一份几何）
        rasterizer: 光栅化器
        mesh / weight: 本步的网格与驱动参数
        camera: 本步相机（全分辨率）
        labels: `[N]` 0/1，1 = 躯干（`static_rows` 的结果）
        scale: 归属图分辨率比例（<1 时先降采样再放大）
        render: 渲染函数（测试注入）；缺省 `core.render.render_gaussians`

    Returns:
        `[B,1,H,W]` 浮点张量；alpha 为 0 的像素记 0（背景，随后被前景 mask 排除）
    """
    if render is None:
        from live3dgsavatar.core.render import render_gaussians as render

    cam = scaled_camera(camera, scale)
    bg = torch.zeros(int(mesh.verts.shape[0]), 3, 1, 1, device=mesh.verts.device,
                     dtype=mesh.verts.dtype)
    with torch.no_grad():
        gs = avatar.deform(mesh, weight)
        painted = replace(gs, color=label_colors(labels, gs.color))
        out = render(painted, rasterizer, cam, bg)
        own = out.color[:, :1] / out.alpha.clamp_min(_EPS)
    own = own.clamp(0.0, 1.0)
    if cam.width != camera.width or cam.height != camera.height:
        own = F.interpolate(own, size=(camera.height, camera.width),
                            mode="bilinear", align_corners=False)
    return own


def region_weights(ownership: torch.Tensor, *,
                   dtype: torch.dtype | None = None) -> RegionWeights:
    """归属概率 → `RegionWeights`（head / collar / torso 三块，和为 1）。

    没有单独的"颈带"：交界处 `own≈0.5`，两块各拿一半，这就是过渡带。
    """
    w = ownership if dtype is None else ownership.to(dtype)
    torso = w.clamp(0.0, 1.0)
    head = 1.0 - torso
    collar = torch.zeros_like(torso)
    return RegionWeights(head=head, collar=collar, torso=torso)
