"""轮廓尖刺：用形态学开运算量化/抑制实心局部凸起。

不用 GT：只看渲染 alpha。对 alpha 做灰度形态学开运算（先腐蚀再膨胀），
比结构元窄的凸起会被消掉；残留部分再只统计实心 alpha，得到"实心尖刺
占轮廓面积的比例"。同一函数既做训练损失也做无参考评测。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["silhouette_spike_pct"]


def _as_bchw(alpha: torch.Tensor) -> torch.Tensor:
    if alpha.ndim == 2:
        return alpha[None, None]
    if alpha.ndim == 3:
        return alpha.unsqueeze(1)
    if alpha.ndim == 4:
        return alpha[:, :1]
    raise ValueError(f"alpha 应为 2D/3D/4D，实际 {tuple(alpha.shape)}")


def silhouette_spike_pct(alpha: torch.Tensor, *, radius: int = 4,
                         solid: float = 0.9,
                         silhouette: float = 0.5,
                         region: torch.Tensor | None = None) -> torch.Tensor:
    """实心尖刺比例（百分数），对每个 batch 返回一个标量。

    Args:
        alpha: 2D `[H,W]`、3D `[B,H,W]` 或 4D `[B,1,H,W]` 的渲染不透明度。
        radius: 形态学结构元半径；小于约两倍半径的局部凸起会被记为尖刺。
        solid: 只统计 alpha 高于此值的"实心"像素；半透明溢出交给 spill。
        silhouette: 分母轮廓面积阈值。
        region: 可选区域权重；训练时只罚 FLAME 表面外的实心尖刺，避免
            把鼻子/耳廓等真实轮廓也算成尖刺。

    Returns:
        `[B]` 的张量，单位是百分数（轮廓面积的百分比）。
    """
    if int(radius) < 1:
        raise ValueError(f"radius 必须 >= 1，实际 {radius}")
    x = _as_bchw(alpha).to(torch.float32)
    k = 2 * int(radius) + 1
    # 灰度开运算：erosion = -max_pool(-x)，dilation = max_pool(...)
    eroded = -F.max_pool2d(-x, kernel_size=k, stride=1, padding=int(radius))
    opened = F.max_pool2d(eroded, kernel_size=k, stride=1,
                          padding=int(radius))
    residual = (x - opened).clamp_min(0.0)
    solid_mask = (x > float(solid)).to(x.dtype)
    if region is not None:
        mask = _as_bchw(region).to(x.dtype)
        solid_mask = solid_mask * mask
    area = (x > float(silhouette)).sum(dim=(1, 2, 3)).clamp_min(1)
    spike = (residual * solid_mask).sum(dim=(1, 2, 3)) / area
    return spike * 100.0
