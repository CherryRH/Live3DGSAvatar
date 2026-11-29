"""头/躯干的屏幕空间归属（Gaussian ownership）。

两套高斯分别渲染，再用颈根环投到图像的**位置**做软归属合成：

    head 权重 = sigmoid((neck_row - y) / band)
    rgb      = head_rgb * w + torso_rgb * (1 - w)
    alpha    = head_a * w + torso_a * (1 - w)

归属是按**像素**的，不依赖 head-bound 高斯的静止 y/尺度；因此即使一个
head-bound 高斯投影到衣服上，只要它在颈线以下，也不会写进衣服。
颈线位置来自当前帧的焊接网格颈根环，头转时跟着走。
"""

from __future__ import annotations

import torch

from .types import GaussianSet, Mesh, RenderOutput


def neck_rows(mesh_verts: torch.Tensor, welded, camera) -> torch.Tensor:
    """当前 welded mesh 的颈根环中心投到图像的行号 `[B]`。"""
    ring = torch.as_tensor(welded.head_ring, device=mesh_verts.device)
    c = mesh_verts[:, ring].mean(1)
    b = int(c.shape[0])
    w2c = (camera.w2c if camera.w2c.shape[0] == b
           else camera.w2c[:1].expand(b, -1, -1))
    K = (camera.K if camera.K.shape[0] == b
         else camera.K[:1].expand(b, -1, -1))
    x = torch.einsum("bij,bj->bi", w2c[:, :3, :3], c) + w2c[:, :3, 3]
    uv = torch.einsum("bij,bj->bi", K, x)
    z = x[:, 2].clamp_min(1e-6)
    return (uv[:, 1] / z).round().long()


def ownership_weight(rows: torch.Tensor, height: int, band: float = 10.0
                     ) -> torch.Tensor:
    """`[B,1,H,1]` 的 head 权重；颈线处 0.5，往上→1，往下→0。"""
    yy = torch.arange(height, device=rows.device).view(1, 1, height, 1).float()
    x = (rows.view(-1, 1, 1, 1).float() - yy) / max(float(band), 1e-6)
    return torch.sigmoid(x * 2.0)


def render_owned(gaussians: GaussianSet, head_bound: torch.Tensor,
                 mesh_verts: torch.Tensor, welded, camera,
                 background: torch.Tensor, rasterizer, *,
                 band: float = 10.0) -> RenderOutput:
    """head/torso 分开光栅化，再按颈线像素归属合成。"""
    from .render import render_gaussians

    head = gaussians.subset(head_bound) if hasattr(gaussians, "subset") else None
    if head is None:
        head = GaussianSet(xyz=gaussians.xyz[:, head_bound],
                           rotation=gaussians.rotation[:, head_bound],
                           scaling=gaussians.scaling[:, head_bound],
                           opacity=gaussians.opacity[:, head_bound],
                           color=gaussians.color[:, head_bound],
                           space=gaussians.space)
    torso = GaussianSet(xyz=gaussians.xyz[:, ~head_bound],
                        rotation=gaussians.rotation[:, ~head_bound],
                        scaling=gaussians.scaling[:, ~head_bound],
                        opacity=gaussians.opacity[:, ~head_bound],
                        color=gaussians.color[:, ~head_bound],
                        space=gaussians.space)
    bg = background
    if bg.ndim == 1:
        bg = bg.view(1, 3, 1, 1).expand(int(gaussians.xyz.shape[0]), -1, -1, -1)
    elif bg.ndim == 2:
        bg = bg[:, :, None, None]
    elif bg.ndim == 3:
        bg = bg[..., None, None]
    zeros = torch.zeros_like(bg)
    oh = render_gaussians(head, rasterizer, camera, zeros, build_graph=True)
    ot = render_gaussians(torso, rasterizer, camera, zeros, build_graph=True)
    rows = neck_rows(mesh_verts, welded, camera)
    w = ownership_weight(rows, int(oh.alpha.shape[-2]), band=band)
    # 两个 domain 的 alpha 用 union（而不是加权平均）：领口带一侧覆盖不足时
    # 不会把 alpha 拉低出现洞；颜色按 union 权重归一化。
    ah = oh.alpha * w
    at = ot.alpha * (1.0 - w)
    # alpha 用两个 domain 的 union（不因归属权重而减半/出洞）；
    # 颜色用归属权重归一化。
    a = 1.0 - (1.0 - oh.alpha) * (1.0 - ot.alpha)
    color = ((oh.color * ah + ot.color * at)
             / (ah + at).clamp_min(1e-6) + bg * (1.0 - a))
    return RenderOutput(color=color, alpha=a)
