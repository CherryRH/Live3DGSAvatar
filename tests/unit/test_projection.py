"""投影取色：前景像素取色，背景/不可见点走中位色兜底。"""

from __future__ import annotations

import torch

from live3dgsavatar.core.projection import project_image_colors


def test_project_image_colors_uses_foreground_and_median_fallback() -> None:
    image = torch.zeros(3, 4, 4)
    image[:, 0, 0] = torch.tensor([1.0, 0.0, 0.0])
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[0, 0] = True
    K = torch.eye(3)
    w2c = torch.eye(4)
    xyz = torch.tensor([[0.1, 0.1, 1.0],     # → 像素 (0,0)，可见
                        [2.0, 2.0, 1.0]])    # → 像素 (2,2)，背景
    colors = project_image_colors(xyz, K=K, w2c=w2c, image=image, mask=mask)
    assert torch.allclose(colors[0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(colors[1], torch.tensor([1.0, 0.0, 0.0]))  # 中位色兜底
