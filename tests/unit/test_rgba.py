"""RGBA 合成 / 边缘 RGB 清理的单元测试（无 GPU）。"""
from __future__ import annotations

import numpy as np

from live3dgsavatar.data.rgba import (clean_edge_rgb, composite_rgba,
                                      composite_rgba_uint8)


def _rgba(h=5, w=5):
    arr = np.zeros((h, w, 4), np.uint8)
    arr[..., :3] = 200            # 采集背景色
    return arr


def test_composite_uses_soft_alpha_not_hard_mask() -> None:
    arr = _rgba()
    arr[2, 2] = [200, 200, 200, 128]   # alpha≈0.502
    rgb, mask = composite_rgba(arr, (0, 0, 0))
    # 软边必须真的乘 alpha，而不是 alpha>127 直接拿直通 RGB
    assert np.isclose(rgb[2, 2, 0], (200 / 255) * (128 / 255))
    assert mask[2, 2]
    assert not mask[0, 0]
    assert np.allclose(rgb[0, 0], 0)


def test_composite_uint8_and_background() -> None:
    arr = _rgba(2, 2)
    arr[0, 0] = [10, 20, 30, 255]
    rgb, mask = composite_rgba_uint8(arr, (1, 1, 1))
    assert tuple(rgb[0, 0]) == (10, 20, 30)
    assert tuple(rgb[1, 1]) == (255, 255, 255)
    assert bool(mask[0, 0]) and not bool(mask[1, 1])


def test_clean_edge_rgb_fills_soft_ring_and_keeps_alpha() -> None:
    arr = _rgba()
    arr[..., 3] = 0
    arr[1:4, 1:4, 3] = 255
    arr[1:4, 1:4, :3] = [20, 20, 20]  # 内部深色头发
    # 软边：外圈 alpha=128，RGB 仍是背景 200
    arr[0:2, 0:2, 3] = 128
    arr[0:2, 0:2, :3] = [200, 200, 200]
    alpha_before = arr[..., 3].copy()
    out = clean_edge_rgb(arr, core_iters=1)
    assert np.array_equal(out[..., 3], alpha_before)
    # 软边被最近的不透明前景色覆盖，alpha 不变
    assert int(out[0, 0, 0]) < 200
    assert int(out[0, 0, 3]) == 128
    # alpha 极低的像素 RGB 必须为 0
    arr2 = _rgba(3, 3)
    arr2[..., 3] = 0
    arr2[1, 1, 3] = 255
    out2 = clean_edge_rgb(arr2)
    assert tuple(out2[0, 0, :3]) == (0, 0, 0)
