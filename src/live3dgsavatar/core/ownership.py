"""头/躯干的屏幕空间归属合成（**deprecated 包装**）。

历史实现：两套高斯分别渲染，再用颈根环投影的行号做 sigmoid 归属。
现在统一到 `core.regions` + `core.render.composite`：

- 接缝的几何/羽化由 `core.regions.polyline_rows` / `weights_from_rows` 定义；
- 合成公式（加权混合 + alpha 夹紧 + 背景只叠一次）由
  `core.render.composite.composite_layers` 定义。

保留本模块只是为了 `--ownership` 这条历史路径还能跑；**新代码请直接用
`render_layered`**（它会正确处理预乘颜色与 clamp）。这里不再实现公式本身。

⚠️ 注意：`neck_rows` 用的是 `welded.head_ring` 的**当前帧投影**，头转时它会
跟着动。这不是我们要的"躯干空间固定接缝"，只在 weld 统一网格的旧实验里
成立。新管线用 `region_masks` 里存的、用躯干变换投出来的折线。
"""

from __future__ import annotations

import torch

from .regions import weights_from_rows
from .render.composite import composite_layers
from .types import GaussianSet, RenderOutput

__all__ = ["neck_rows", "ownership_weight", "render_owned"]


def neck_rows(mesh_verts: torch.Tensor, welded, camera) -> torch.Tensor:
    """当前 welded mesh 的颈根环中心投到图像的行号 `[B]`。"""
    ring = torch.as_tensor(welded.head_ring, device=mesh_verts.device)
    c = mesh_verts[:, ring].mean(1)
    b = int(c.shape[0])
    w2c = (camera.w2c if camera.w2c.shape[0] == b
           else camera.w2c[:1].expand(b, -1, -1))
    k = (camera.K if camera.K.shape[0] == b
         else camera.K[:1].expand(b, -1, -1))
    x = torch.einsum("bij,bj->bi", w2c[:, :3, :3], c) + w2c[:, :3, 3]
    uv = torch.einsum("bij,bj->bi", k, x)
    z = x[:, 2].clamp_min(1e-6)
    return (uv[:, 1] / z).round().long()


def ownership_weight(rows: torch.Tensor, height: int, band: float = 10.0
                     ) -> torch.Tensor:
    """`[B,1,H,1]` 的 head 权重；颈线处 0.5，往上→1，往下→0。

    保留这个薄封装是为了历史调用的 `[B,1,H,1]` 形状（只沿高度变化）。
    新代码用 `core.regions.weights_from_rows` 拿完整的三区域权重。
    """
    row2d = rows.view(-1, 1).expand(-1, 1)
    w = weights_from_rows(row2d, height, 1, band_px=float(band) * 2.0)
    return w.head[:, :, :, :1]


def render_owned(gaussians: GaussianSet, head_bound: torch.Tensor,
                 mesh_verts: torch.Tensor, welded, camera,
                 background: torch.Tensor, rasterizer, *,
                 band: float = 10.0) -> RenderOutput:
    """head/torso 分开光栅化，再按颈线像素归属合成（历史接口）。

    组合了 `composite_layers`，不再自己写合成公式。
    """
    from .render import render_gaussians

    head_mask = head_bound.to(gaussians.device, torch.bool)
    b = gaussians.batch_size
    zeros = torch.zeros(b, 3, 1, 1, device=gaussians.device,
                        dtype=gaussians.color.dtype)

    def _subset(mask: torch.Tensor) -> GaussianSet:
        return GaussianSet(
            xyz=gaussians.xyz[:, mask], rotation=gaussians.rotation[:, mask],
            scaling=gaussians.scaling[:, mask], opacity=gaussians.opacity[:, mask],
            color=gaussians.color[:, mask], space=gaussians.space)

    oh = render_gaussians(_subset(head_mask), rasterizer, camera, zeros,
                          build_graph=True)
    ot = render_gaussians(_subset(~head_mask), rasterizer, camera, zeros,
                          build_graph=True)
    rows = neck_rows(mesh_verts, welded, camera)
    h, w = int(oh.alpha.shape[-2]), int(oh.alpha.shape[-1])
    weights = weights_from_rows(rows.view(-1, 1).float(), h, w,
                                band_px=float(band) * 2.0)
    return composite_layers(oh, ot, weights, background=background)
