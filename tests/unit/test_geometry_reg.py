"""UV 颜色扩散：只更新与已观测集连通的未观测 texel。"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from live3dgsavatar.core.avatar import rgb2sh0, sh0_to_rgb
from live3dgsavatar.training.geometry_reg import (GeometryRegularizer,
                                                  GeometrySpec)


def _linear_avatar() -> tuple[SimpleNamespace, torch.Tensor, torch.Tensor]:
    """3 个 texel 排在一条线上；只给两端观测颜色。"""
    color = torch.zeros(3, 1, 3)
    color[0, 0] = rgb2sh0(torch.tensor([1.0, 0.0, 0.0]))
    color[1, 0] = rgb2sh0(torch.tensor([0.0, 0.0, 1.0]))
    color[2, 0] = rgb2sh0(torch.tensor([0.0, 0.0, 1.0]))
    avatar = SimpleNamespace(
        num_gaussians=3,
        color=nn.Parameter(color),
        xyz=nn.Parameter(torch.tensor([[0.0, 0.0, 0.0],
                                       [0.0, 0.0, 0.0],
                                       [0.0, 0.0, 0.002]])),
        scaling=nn.Parameter(torch.log(torch.tensor(
            [[0.001, 0.001, 0.001], [0.001, 0.001, 0.001],
             [0.003, 0.003, 0.003]]))),
        opacity=nn.Parameter(torch.tensor([[0.0], [5.0], [2.0]])),
        binding_face_id=torch.arange(3, dtype=torch.long),
        binding_face_bary=torch.tensor([[1.0, 0.0, 0.0]] * 3),
    )
    # 每个高斯用一个退化三角形绑定到自己的 UV 点。
    points = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    uvs = points.repeat_interleave(3, dim=0)
    uv_faces = torch.arange(9, dtype=torch.long).reshape(3, 3)
    return avatar, uvs, uv_faces


def test_uv_diffusion_fills_unseen_from_seen_boundary():
    avatar, uvs, uv_faces = _linear_avatar()
    spec = GeometrySpec(enabled=True, neighbors=2, uv_diffuse=1.0,
                        uv_diffuse_start=1000, uv_diffuse_steps=1,
                        uv_diffuse_every=500)
    reg = GeometryRegularizer(spec, avatar, uvs, uv_faces,
                              seen=torch.tensor([True, False, True]))
    changed = reg.maybe_diffuse(avatar, 1000)
    assert changed == 1
    rgb = sh0_to_rgb(avatar.color.detach()[:, 0, :])
    # 中间 texel 变成两端（红/蓝）的平均；两端不动。
    assert torch.allclose(rgb[0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(rgb[2], torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)
    assert torch.allclose(rgb[1], torch.tensor([0.5, 0.0, 0.5]), atol=1e-6)


def test_diffusion_updates_position_scale_opacity_but_not_visible_rows():
    """未观测区域同时扩散 xyz/log-scale/opacity；已观测行固定不动。"""
    avatar, uvs, uv_faces = _linear_avatar()
    before = {name: getattr(avatar, name).detach().clone()
              for name in ("xyz", "scaling", "opacity")}
    spec = GeometrySpec(
        enabled=True, neighbors=2,
        uv_diffuse_position=1.0, uv_diffuse_scale=1.0,
        uv_diffuse_opacity=1.0,
        uv_diffuse_start=1000, uv_diffuse_steps=1, uv_diffuse_every=500)
    reg = GeometryRegularizer(spec, avatar, uvs, uv_faces,
                              seen=torch.tensor([True, False, True]))
    assert reg.maybe_diffuse(avatar, 1000) == 1
    # 中间的未观测行变成两端平均；两端（seen）不变。
    assert torch.allclose(avatar.xyz.detach()[1],
                          (before["xyz"][0] + before["xyz"][2]) / 2)
    assert torch.allclose(avatar.scaling.detach()[1],
                          (before["scaling"][0] + before["scaling"][2]) / 2)
    assert torch.allclose(avatar.opacity.detach()[1],
                          (before["opacity"][0] + before["opacity"][2]) / 2)
    for name in ("xyz", "scaling", "opacity"):
        value = getattr(avatar, name).detach()
        assert torch.allclose(value[0], before[name][0])
        assert torch.allclose(value[2], before[name][2])


def _two_cluster_avatar():
    """两个相距很远的 texel 对；neighbors=1 时形成两个连通分量。"""
    points = torch.tensor([[0.0, 0.0], [1.0, 0.0],
                           [100.0, 0.0], [101.0, 0.0]])
    color = torch.zeros(4, 1, 3)
    color[:, 0] = rgb2sh0(torch.tensor([0.0, 0.0, 1.0]))
    avatar = SimpleNamespace(
        num_gaussians=4,
        color=nn.Parameter(color),
        binding_face_id=torch.arange(4, dtype=torch.long),
        binding_face_bary=torch.tensor([[1.0, 0.0, 0.0]] * 4),
    )
    uvs = points.repeat_interleave(3, dim=0)
    uv_faces = torch.arange(12, dtype=torch.long).reshape(4, 3)
    return avatar, uvs, uv_faces


def _color_avatar():
    """3 个高斯 + 可反传的颜色/最小世界空间帧，用来测颜色项梯度。"""
    color = torch.zeros(3, 1, 3)
    color[0, 0] = rgb2sh0(torch.tensor([1.0, 0.0, 0.0]))
    color[1, 0] = rgb2sh0(torch.tensor([0.0, 0.0, 1.0]))
    color[2, 0] = rgb2sh0(torch.tensor([0.0, 1.0, 0.0]))

    def deform(mesh, weight):
        return SimpleNamespace(
            space="world",
            xyz=torch.zeros(1, 3, 3),
            rotation=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, 3, 1),
            scaling=torch.full((1, 3, 3), 0.001))

    avatar = SimpleNamespace(
        num_gaussians=3,
        color=nn.Parameter(color),
        binding_face_id=torch.arange(3, dtype=torch.long),
        binding_face_bary=torch.tensor([[1.0, 0.0, 0.0]] * 3),
        deform=deform)
    points = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    uvs = points.repeat_interleave(3, dim=0)
    uv_faces = torch.arange(9, dtype=torch.long).reshape(3, 3)
    verts = torch.tensor([
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
        [[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [4.0, 1.0, 0.0]],
    ]).reshape(1, 9, 3)
    mesh = SimpleNamespace(
        verts=verts, faces=torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8]]))
    return avatar, uvs, uv_faces, mesh


def test_color_smooth_participates_in_gradient():
    """颜色平滑不能 detach 预测侧；这里守“真的反传到 color”。"""
    avatar, uvs, uv_faces, mesh = _color_avatar()
    spec = GeometrySpec(enabled=True, neighbors=2, color_smooth=1.0)
    reg = GeometryRegularizer(spec, avatar, uvs, uv_faces)
    total, parts = reg(avatar, mesh, None, 0)
    assert total.requires_grad
    assert parts["color_smooth"] > 0
    total.backward()
    assert avatar.color.grad is not None
    assert float(avatar.color.grad.abs().sum()) > 0


def test_color_smooth_applies_even_when_all_rows_are_seen():
    """颜色平滑是全局邻域项，不是“只补 unseen 边界”。"""
    avatar, uvs, uv_faces, mesh = _color_avatar()
    spec = GeometrySpec(enabled=True, neighbors=2, color_smooth=1.0)
    reg = GeometryRegularizer(spec, avatar, uvs, uv_faces,
                              seen=torch.ones(3, dtype=torch.bool))
    total, parts = reg(avatar, mesh, None, 0)
    assert total.requires_grad
    assert parts["color_smooth"] > 0


def test_unseen_color_participates_in_gradient():
    """未观测颜色拉向已知均值；梯度落到未观测侧，已观测均值作固定参照。"""
    avatar, uvs, uv_faces, mesh = _color_avatar()
    seen = torch.tensor([True, False, True])
    spec = GeometrySpec(enabled=True, neighbors=2, unseen_color=1.0)
    reg = GeometryRegularizer(spec, avatar, uvs, uv_faces, seen=seen)
    total, parts = reg(avatar, mesh, None, 0)
    assert total.requires_grad
    assert parts["unseen_color"] > 0
    total.backward()
    grad = avatar.color.grad
    assert grad is not None
    assert float(grad[~seen].abs().sum()) > 0
    assert float(grad[seen].abs().sum()) == 0


def test_basis_energy_penalizes_color_residual():
    """残差能量包含 color_b；只靠旧的 xyz_b/rotation_b L2 会漏掉颜色闪烁源。"""
    avatar, uvs, uv_faces, mesh = _color_avatar()
    avatar.opacity = nn.Parameter(torch.zeros(3, 1))
    avatar.scaling = nn.Parameter(torch.log(torch.full((3, 3), 0.001)))
    avatar.xyz_b = nn.Parameter(torch.zeros(2, 3, 3))
    avatar.rotation_b = nn.Parameter(torch.zeros(2, 3, 4))
    avatar.color_b = nn.Parameter(torch.zeros(2, 3, 1, 3))
    with torch.no_grad():
        avatar.color_b[0, 0, 0, 0] = 0.5
    spec = GeometrySpec(enabled=True, neighbors=2, basis_energy=1.0,
                        basis_energy_color=1.0)
    reg = GeometryRegularizer(spec, avatar, uvs, uv_faces)
    total, parts = reg(avatar, mesh, None, 0)
    assert total.requires_grad
    assert parts["basis_energy"] > 0
    total.backward()
    assert avatar.color_b.grad is not None
    assert float(avatar.color_b.grad.abs().sum()) > 0


def test_uv_diffusion_respects_schedule_and_disconnected_components():
    spec = GeometrySpec(enabled=True, neighbors=1, uv_diffuse=1.0,
                        uv_diffuse_start=1000, uv_diffuse_steps=1,
                        uv_diffuse_every=500)

    avatar, uvs, uv_faces = _linear_avatar()
    reg = GeometryRegularizer(spec, avatar, uvs, uv_faces,
                              seen=torch.tensor([True, False, True]))
    assert reg.maybe_diffuse(avatar, 999) == 0
    assert reg.maybe_diffuse(avatar, 1001) == 0

    # 第二对 texel 与已观测集不连通：没有边界颜色可扩散，保持原样。
    avatar, uvs, uv_faces = _two_cluster_avatar()
    reg = GeometryRegularizer(spec, avatar, uvs, uv_faces,
                              seen=torch.tensor([True, True, False, False]))
    assert reg.maybe_diffuse(avatar, 1000) == 0
    rgb = sh0_to_rgb(avatar.color.detach()[:, 0, :])
    assert torch.allclose(rgb, torch.tensor([[0.0, 0.0, 1.0]] * 4),
                          atol=1e-6)


def test_uv_diffusion_can_smooth_pose_color_residual():
    avatar, uvs, uv_faces = _linear_avatar()
    avatar.color_b = nn.Parameter(torch.zeros(2, 3, 1, 3))
    avatar.color_b.data[0, :, 0] = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    spec = GeometrySpec(enabled=True, neighbors=2, uv_diffuse=1.0,
                        uv_diffuse_start=1000, uv_diffuse_steps=1,
                        uv_diffuse_every=500, uv_diffuse_residual=True)
    reg = GeometryRegularizer(spec, avatar, uvs, uv_faces,
                              seen=torch.tensor([True, False, True]))
    assert reg.maybe_diffuse(avatar, 1000) == 1
    rgb = avatar.color_b.detach()[:, :, 0, :]
    assert torch.allclose(rgb[0, 0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(rgb[0, 2], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(rgb[0, 1], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(rgb[0, 0], rgb[0, 1])


def test_uv_diffusion_respects_row_scope():
    """rows=False 的 texel 不能被扩散改色（unified 的 H 冻结）。"""
    avatar, uvs, uv_faces = _linear_avatar()
    spec = GeometrySpec(enabled=True, neighbors=2, uv_diffuse=1.0,
                        uv_diffuse_start=1000, uv_diffuse_steps=1,
                        uv_diffuse_every=500)
    reg = GeometryRegularizer(
        spec, avatar, uvs, uv_faces,
        seen=torch.tensor([True, True, False]),
        rows=torch.tensor([True, True, False]))
    before = avatar.color.detach().clone()
    assert reg.maybe_diffuse(avatar, 1000) == 0
    assert torch.allclose(avatar.color.detach(), before)


def test_offset_smooth_normal_and_tangent_split_are_independent() -> None:
    from live3dgsavatar.training.geometry_reg import split_offset

    offset = torch.tensor([[[1.0, 2.0, 3.0]]])
    normals = torch.tensor([[[0.0, 0.0, 1.0]]])
    normal, tangent = split_offset(offset, normals)
    assert torch.allclose(normal, torch.tensor([[[0.0, 0.0, 3.0]]]))
    assert torch.allclose(tangent, torch.tensor([[[1.0, 2.0, 0.0]]]))


def test_offset_smooth_normal_tangent_spec_fields() -> None:
    spec = GeometrySpec(enabled=True, offset_smooth_normal=0.001)
    assert spec.active
    assert "offset_smooth_normal=0.001" in spec.describe()
    spec2 = GeometrySpec(enabled=True, offset_smooth_tangent=0.002)
    assert spec2.active
    assert "offset_smooth_tangent=0.002" in spec2.describe()
