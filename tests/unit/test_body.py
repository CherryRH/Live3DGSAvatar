"""躯干层：几何采样/参数化的离线单测（不需要 GPU、不需要数据集）。

早期体层的问题都在这里钉住：

1. `torso.obj` 是**四边形**，只取前 3 个顶点会漏掉半个面；
2. 尺度必须是 log 空间（线性 + lr=0.025 会几十步涨到亚米级）；
3. 朝向要贴面法线（否则是各向同性球，糊）；
4. 位置相对锚点有上限（否则漂到躯干外、把脸挡住）。
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from live3dgsavatar.config import Config
from types import SimpleNamespace

from live3dgsavatar.core.body import (
    BodyConfig,
    BodyLayer,
    LayeredAvatar,
    build_body_layer,
    normals_to_quaternions,
    project_image_colors,
    sample_surface,
)
from live3dgsavatar.core.types import GaussianSet
from live3dgsavatar.data.torso import load_torso, triangulate_polygons


# ------------------------------------------------------------------ 网格 --


def test_quad_is_fan_triangulated_and_keeps_area() -> None:
    quad = [[0, 1, 2, 3]]
    tris = triangulate_polygons(quad)
    assert tris.shape == (2, 3)
    # 两个三角形都用到四边形四个顶点（旧实现只取 0,1,2，顶点 3 永远不出现）
    assert {int(v) for v in tris.reshape(-1)} == {0, 1, 2, 3}


def test_triangles_pass_through_unchanged() -> None:
    tris = triangulate_polygons([[0, 1, 2], [2, 1, 3]])
    assert tris.tolist() == [[0, 1, 2], [2, 1, 3]]


def test_load_torso_triangulates_quads(tmp_path: Path) -> None:
    (tmp_path / "torso.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        "f 1 2 3 4\n", encoding="utf-8")
    (tmp_path / "torso_meta.json").write_text(
        json.dumps({"neck_ring_indices": [0, 1], "frame": 7}),
        encoding="utf-8")
    torso = load_torso(tmp_path)
    assert torso.tris.shape == (2, 3)
    assert torso.ring_index == [0, 1]
    assert torso.base_frame == 7


# ------------------------------------------------------------------ 采样 --


def _plane():
    verts = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                          [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    tris = torch.tensor([[0, 1, 2], [0, 2, 3]])
    return verts, tris


def test_sample_surface_density_matches_area() -> None:
    verts, tris = _plane()                       # 面积 1 m²
    xyz, normals = sample_surface(verts, tris, spacing=0.1,
                                  max_gaussians=100_000)
    # 面积/间距² = 100；分层采样略多（行数取整），给 ±30% 容差
    assert 70 <= int(xyz.shape[0]) <= 130, xyz.shape
    assert xyz.shape[1] == 3 and normals.shape == xyz.shape
    # 点都在 z=0 平面上、法线朝 +z
    assert torch.allclose(xyz[:, 2], torch.zeros_like(xyz[:, 2]), atol=1e-6)
    assert torch.allclose(normals[:, 2], torch.ones_like(normals[:, 2]), atol=1e-5)


def test_sample_surface_respects_cap_by_coarsening() -> None:
    verts, tris = _plane()
    xyz, _ = sample_surface(verts, tris, spacing=0.01, max_gaussians=800)
    # 放大 spacing 后应接近上限，而不是把尾部面丢掉
    assert 500 <= int(xyz.shape[0]) <= 1000, xyz.shape


def test_disk_rotation_maps_local_z_to_normal() -> None:
    normals = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0],
                            [1.0, 0.0, 0.0]])
    q = normals_to_quaternions(normals)
    assert torch.allclose(q.norm(dim=-1), torch.ones(3), atol=1e-5)
    # 四元数 → 旋转矩阵，第三列（局部 z 的像）应等于法线
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    cols_z = torch.stack([r02, r12, r22], dim=-1)
    assert torch.allclose(cols_z, normals, atol=1e-5)


# ------------------------------------------------------------------ 层 --


def _ring(n: int = 8) -> torch.Tensor:
    ang = torch.arange(n, dtype=torch.float32) * (2 * torch.pi / n)
    return torch.stack([0.1 * torch.cos(ang), torch.zeros(n),
                        0.1 * torch.sin(ang)], dim=-1)


def _dense_layer(num_basis: int = 0) -> BodyLayer:
    ring = _ring()
    anchors = torch.rand(6, 3) * 0.2
    n = anchors.shape[0]
    return BodyLayer(
        anchor=anchors,
        scaling=torch.full((n, 3), 0.002),
        rotation=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1),
        opacity=torch.full((n, 1), 0.5),
        color=torch.zeros(n, 1, 3),
        ring_index=torch.arange(ring.shape[0]),
        base_ring=ring,
        config=BodyConfig(color_init="neutral"),
        num_basis=num_basis,
    )


def test_body_layer_translate_follows_body_only() -> None:
    layer = _dense_layer()
    mesh = _ring().unsqueeze(0)                  # base 帧
    base = layer.gaussians(mesh)
    moved = _ring() + torch.tensor([0.05, 0.0, 0.0])
    out = layer.gaussians(moved.unsqueeze(0))
    delta = out.xyz - base.xyz
    assert torch.allclose(delta, torch.tensor([0.05, 0.0, 0.0]).expand_as(delta),
                          atol=1e-5)


def test_body_layer_kabsch_rotates_gaussians() -> None:
    layer = _dense_layer()
    mesh = _ring().unsqueeze(0)
    # 绕 y 轴 90°：x → -z, z → x
    rot = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    turned = (_ring() @ rot.T).unsqueeze(0)
    base = layer.gaussians(mesh)
    out = layer.gaussians(turned)
    # 位置与旋转后的锚点一致（在锚点均值的坐标系里）
    assert torch.allclose(out.xyz - out.xyz.mean(1, keepdim=True),
                          (base.xyz - base.xyz.mean(1, keepdim=True)) @ rot.T,
                          atol=1e-4)


def test_body_layer_scaling_is_log_space_and_capped() -> None:
    layer = _dense_layer()
    assert torch.allclose(layer.scaling.exp(), torch.full((6, 3), 0.002), atol=1e-6)
    with torch.no_grad():
        layer.scaling.fill_(10.0)               # exp(10) 远超上限
    gs = layer.gaussians(_ring().unsqueeze(0))
    assert float(gs.scaling.max()) <= float(layer.config.max_scale) + 1e-6


def test_body_layer_offset_is_clamped_to_anchor() -> None:
    layer = _dense_layer()
    with torch.no_grad():
        layer.xyz.fill_(1.0)                    # 1 m，远超 max_offset
    gs = layer.gaussians(_ring().unsqueeze(0))
    offsets = (gs.xyz[0] - layer.anchor).norm(dim=-1)
    assert float(offsets.max()) <= float(layer.config.max_offset) + 1e-5


def test_body_layer_opacity_init_matches_head() -> None:
    layer = _dense_layer()
    gs = layer.gaussians(_ring().unsqueeze(0))
    assert torch.allclose(gs.opacity, torch.full_like(gs.opacity, 0.5), atol=1e-6)


def test_body_layer_basis_moves_with_weights() -> None:
    layer = _dense_layer(num_basis=2)
    mesh = _ring().unsqueeze(0)
    zero = layer.gaussians(mesh, weights=torch.zeros(1, 2))
    base = layer.gaussians(mesh)
    assert torch.allclose(zero.xyz, base.xyz, atol=1e-6)
    with torch.no_grad():
        layer.xyz_b[0].fill_(0.01)               # 第 0 个基：整体 +1 cm
    moved = layer.gaussians(mesh, weights=torch.tensor([[1.0, 0.0]]))
    delta = moved.xyz - base.xyz
    assert torch.allclose(delta, torch.full_like(delta, 0.01), atol=1e-5)


def test_body_layer_rejects_weights_without_basis() -> None:
    layer = _dense_layer(num_basis=0)
    try:
        layer.gaussians(_ring().unsqueeze(0), weights=torch.zeros(1, 2))
    except ValueError as exc:
        assert "blendshape" in str(exc)
    else:                                        # pragma: no cover
        raise AssertionError("无基却传权重应当报错")


def test_body_layer_save_load_roundtrip(tmp_path: Path) -> None:
    layer = _dense_layer(num_basis=2)
    with torch.no_grad():
        layer.xyz_b[1].fill_(0.005)
    with torch.no_grad():
        layer.color.fill_(0.3)
    path = tmp_path / "body.npz"
    layer.save_npz(path)
    loaded = BodyLayer.load_npz(path, layer.config)
    assert loaded.num_basis == 2
    for key in ("xyz", "scaling", "rotation", "opacity", "color",
                "xyz_b", "rotation_b", "color_b"):
        assert torch.allclose(getattr(layer, key).detach(),
                              getattr(loaded, key).detach(), atol=1e-6), key


# ------------------------------------------------------------------ 颜色 --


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


# ------------------------------------------------------------------ 配置 --


def test_body_config_reads_train_pipeline_section() -> None:
    cfg = Config({"train": {"pipeline": {"body": {
        "spacing": 0.004, "follow": "translate", "max_gaussians": 1234,
        "warmup_steps": 10, "lr_scale": 2.0, "color_init": "neutral",
        "head_cut_margin": 0.02, "blend_basis": False}}}})
    bc = BodyConfig.from_config(cfg)
    assert bc.spacing == 0.004
    assert bc.follow == "translate"
    assert bc.max_gaussians == 1234
    assert bc.warmup_steps == 10
    assert bc.lr_scale == 2.0
    assert bc.color_init == "neutral"
    assert bc.head_cut_margin == 0.02
    assert bc.blend_basis is False          # bool 不能被当成 float


def test_body_config_rejects_unknown_follow() -> None:
    try:
        BodyConfig(follow="orbit")
    except ValueError as exc:
        assert "follow" in str(exc)
    else:                                        # pragma: no cover
        raise AssertionError("非法 follow 应当报错")


# ------------------------------------------------------------------ 分层 --


class _StubHead:
    """只有两个高斯的假头层：y=0 在颈线上、y=-0.1 在颈线下。"""

    def __init__(self) -> None:
        self.config = SimpleNamespace(use_weight_proj=False)
        self.num_basis = 2
        self.weight_module = torch.nn.Identity()
        self.num_gaussians = 2

    def deform(self, mesh, weight):
        b = int(mesh.verts.shape[0])
        xyz = torch.tensor([[0.0, 0.0, 0.0], [0.0, -0.1, 0.0]]).expand(b, -1, -1)
        n = xyz.shape[1]
        return GaussianSet(
            xyz=xyz,
            rotation=torch.tensor([1.0, 0, 0, 0]).expand(b, n, 4),
            scaling=torch.full((b, n, 3), 0.001),
            opacity=torch.ones(b, n, 1),
            color=torch.zeros(b, n, 1, 3),
            space="world")


def test_layered_avatar_cuts_head_below_neck_line() -> None:
    body = _dense_layer()                     # 颈根环中心 y=0
    body.config = BodyConfig(color_init="neutral", head_cut_margin=0.05)
    layered = LayeredAvatar(_StubHead(), body)
    gs = layered.deform(SimpleNamespace(verts=_ring().unsqueeze(0)), None)
    # 头层前两个高斯：y=0 保留、y=-0.1 被切掉；体层不受影响
    assert float(gs.opacity[0, 0]) > 0.99
    assert float(gs.opacity[0, 1]) == 0.0
