"""逐像素归属（渲染导出）的离线测试。

不需要 GPU/光栅化器：相机缩放、标签编码、除法语义、RegionWeights 构造都
用假张量验证；真机一致性写在 `tmp/check_ownership.py`（一次性诊断）。
"""

from __future__ import annotations

import pytest
import torch

from live3dgsavatar.core.color import SH_C0
from live3dgsavatar.core.regions import RegionWeights
from live3dgsavatar.core.types import (Camera, GaussianSet, Mesh,
                                       RenderOutput)
from live3dgsavatar.unified.ownership import (label_colors, ownership_map,
                                              region_weights, scaled_camera)


def _gaussians(n: int = 3) -> GaussianSet:
    return GaussianSet(
        xyz=torch.zeros(1, n, 3),
        rotation=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, n, 1),
        scaling=torch.full((1, n, 3), 0.01),
        opacity=torch.ones(1, n, 1),
        color=torch.zeros(1, n, 1, 3),
        space="world")


def _camera() -> Camera:
    K = torch.tensor([[500.0, 0.0, 256.0], [0.0, 500.0, 256.0],
                      [0.0, 0.0, 1.0]])
    return Camera(K=K, w2c=torch.eye(4), width=512, height=512)


def test_scaled_camera_halves_intrinsics_and_size() -> None:
    cam = scaled_camera(_camera(), 0.5)
    assert (cam.width, cam.height) == (256, 256)
    assert float(cam.K[0, 0, 0]) == pytest.approx(250.0)
    assert float(cam.K[0, 0, 2]) == pytest.approx(128.0)
    # 齐次行不变
    assert cam.K[0, 2].tolist() == [0.0, 0.0, 1.0]
    # 1.0 原样返回；非法比例报错
    assert scaled_camera(cam, 1.0) is cam
    with pytest.raises(ValueError):
        scaled_camera(cam, 0.0)


def test_label_colors_pre_inverts_sh_encoding() -> None:
    """光栅化器输出 `SH_C0·dc+0.5`，所以 dc 要先取反才能得到 0/1 标签。"""
    labels = torch.tensor([0.0, 1.0, 1.0])
    like = torch.zeros(2, 3, 1, 3)
    dc = label_colors(labels, like)
    assert dc.shape == (2, 3, 1, 3)
    rendered = dc[..., 0] * SH_C0 + 0.5
    assert torch.allclose(rendered[0, :, 0], labels)
    # 其余通道恒为 0 → 渲染出来是 0.5，读第 0 通道时无所谓
    assert float(dc[..., 1:].abs().sum()) == 0.0


def test_label_colors_rejects_mismatched_counts() -> None:
    with pytest.raises(ValueError, match="标签数"):
        label_colors(torch.zeros(4), torch.zeros(1, 3, 1, 3))


def test_ownership_map_divides_by_alpha_and_upsamples() -> None:
    """own = Σα·label / Σα，且在低分辨率渲染后放大回原尺寸。"""
    labels = torch.tensor([0.0, 1.0, 1.0])
    mesh = Mesh(verts=torch.zeros(1, 3, 3), faces=torch.zeros(0, 3, dtype=torch.long),
                uvs=torch.zeros(1, 2), uv_faces=torch.zeros(0, 3, dtype=torch.long))

    class _Avatar:
        def deform(self, mesh, weight=None):
            return _gaussians()

    seen = {}

    def fake_render(painted, rasterizer, cam, bg):
        seen["dc"] = painted.color.clone()
        seen["size"] = (cam.height, cam.width)
        # 64x64 归属图：左半全头（label 0）、右半全躯干（label 1），alpha 全 1
        own_half = torch.zeros(1, 3, 64, 64)
        own_half[:, :, :, 32:] = 1.0
        alpha = torch.ones(1, 1, 64, 64)
        return RenderOutput(color=own_half, alpha=alpha)

    out = ownership_map(_Avatar(), object(), mesh, None, _camera(), labels,
                        scale=0.5, render=fake_render)
    assert seen["size"] == (256, 256)
    assert tuple(out.shape) == (1, 1, 512, 512)
    # 直流系数确实是 (label-0.5)/SH_C0
    assert float(seen["dc"][0, 1, 0, 0]) == pytest.approx((1.0 - 0.5) / SH_C0)
    assert float(out.min()) == pytest.approx(0.0, abs=1e-3)
    assert float(out.max()) == pytest.approx(1.0, abs=1e-3)
    assert float(out[:, :, :, :100].mean()) == pytest.approx(0.0, abs=1e-3)
    assert float(out[:, :, :, 400:].mean()) == pytest.approx(1.0, abs=1e-3)


def test_ownership_map_handles_empty_pixels() -> None:
    """alpha=0 的像素记 0（背景），不产生 NaN。"""
    labels = torch.tensor([1.0])
    mesh = Mesh(verts=torch.zeros(1, 3, 3), faces=torch.zeros(0, 3, dtype=torch.long),
                uvs=torch.zeros(1, 2), uv_faces=torch.zeros(0, 3, dtype=torch.long))

    class _Avatar:
        def deform(self, mesh, weight=None):
            return _gaussians(1)

    def fake_render(painted, rasterizer, cam, bg):
        return RenderOutput(color=torch.zeros(1, 3, 4, 4),
                            alpha=torch.zeros(1, 1, 4, 4))

    out = ownership_map(_Avatar(), object(), mesh, None, _camera(), labels,
                        scale=0.5, render=fake_render)
    assert torch.isfinite(out).all()
    assert float(out.abs().sum()) == 0.0


def test_region_weights_split_head_and_torso() -> None:
    own = torch.tensor([[[[0.0, 0.25], [0.75, 1.0]]]])
    w = region_weights(own)
    assert isinstance(w, RegionWeights)
    assert torch.allclose(w.torso, own)
    assert torch.allclose(w.head, 1.0 - own)
    assert float(w.collar.abs().sum()) == 0.0
    # 三者相加恒为 1（区域损失各块按这个分母归一化）
    assert torch.allclose(w.head + w.collar + w.torso, torch.ones_like(own))


def test_region_weights_clamps_out_of_range() -> None:
    own = torch.tensor([[[[-0.2, 1.3]]]])
    w = region_weights(own)
    assert float(w.torso.min()) >= 0.0 and float(w.torso.max()) <= 1.0
    assert torch.allclose(w.head + w.torso, torch.ones_like(w.torso))
