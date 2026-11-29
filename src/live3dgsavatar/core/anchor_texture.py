"""Anchor-guided torso texture：共享 UV texture + 可微采样。

- torso 高斯保留自己的 UV（从 binding face/bary 得到，归一化到 torso chart）；
- 所有 torso 高斯共享一张 `[3,R,R]` texture，用 `grid_sample` 可微采样；
- head 高斯仍用 per-gaussian color；torso 颜色完全由 texture 决定；
- texture 作为 `nn.Parameter` 参与训练，随模型 sidecar 保存。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .avatar import rgb2sh0
from .types import GaussianSet


class TorsoTexAvatar(nn.Module):
    def __init__(self, avatar, texture: torch.Tensor, uv_torso: torch.Tensor,
                 head_bound: torch.Tensor) -> None:
        super().__init__()
        self.avatar = avatar
        self.tex = nn.Parameter(texture.detach().clone())
        self.register_buffer("uv_torso", uv_torso.detach().clone().float())
        self.register_buffer("head_bound", head_bound.detach().clone().bool())

    def __getattr__(self, name):
        # 先让 nn.Module 处理自己的 Parameter/Buffer/submodule；找不到再代理给 avatar。
        try:
            return super().__getattr__(name)
        except AttributeError:
            pass
        try:
            avatar = super().__getattr__("avatar")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(avatar, name)

    def deform(self, mesh, weight):
        gs = self.avatar.deform(mesh, weight)
        coords = self.uv_torso.view(1, -1, 1, 2) * 2.0 - 1.0
        sample = F.grid_sample(self.tex, coords,
                               mode="bilinear", padding_mode="border",
                               align_corners=True)
        rgb = sample[0, :, :, 0].transpose(0, 1)           # [Nt,3]
        color = gs.color.clone()
        color[:, ~self.head_bound] = rgb2sh0(rgb)[:, None, :]
        return GaussianSet(xyz=gs.xyz, rotation=gs.rotation,
                           scaling=gs.scaling, opacity=gs.opacity,
                           color=color, space=gs.space)
