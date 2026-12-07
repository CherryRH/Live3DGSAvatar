"""观察视角的旋转语义（`tracking/view_turn.py`）。

两套拓扑对同一组 yaw/pitch 的解释不同：纯头是**头转**（绕颈关节），复合拓扑
（带静态躯干）是**整体旋转**（相机绕整模型中心转）。判据只有拓扑，且 GUI、
渲染测试、新视角监督三处必须一致。
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from live3dgsavatar.core.camera import orbit_w2c
from live3dgsavatar.tracking.view_turn import (BODY, HEAD, head_turn_enabled,
                                              is_body_rotation, orbit_camera,
                                              rotation_scope)


def _scene(w=64, h=64, *, static=None, k=100.0):
    K = torch.tensor([[k, 0.0, w / 2], [0.0, k, h / 2], [0.0, 0.0, 1.0]])
    scene = SimpleNamespace(K=K, width=w, height=h)
    scene.static = static
    return scene


def _w2c():
    """相机在 +z 处看原点。"""
    m = torch.eye(4)
    m[2, 3] = 2.0
    return m


def _project(verts: torch.Tensor, w2c: torch.Tensor, K: torch.Tensor):
    c = verts @ w2c[:3, :3].T + w2c[:3, 3]
    z = c[:, 2].clamp_min(1e-6)
    return (c[:, :2] / z[:, None]) @ K[:2, :2].T + K[:2, 2]


def test_scope_follows_topology_only() -> None:
    assert rotation_scope(_scene()) == HEAD
    # 复合拓扑：GUI/showcase 相机绕模型转（看 3D 质量）→ BODY
    static = SimpleNamespace(num_faces=2)
    assert rotation_scope(_scene(static=static)) == BODY
    assert not is_body_rotation(_scene())
    assert is_body_rotation(_scene(static=static))
    # 自由躯干/生长模型才整体旋转
    scene = _scene()
    scene.body_rotation = True
    assert rotation_scope(scene) == BODY
    assert is_body_rotation(scene)


def test_head_turn_enabled_for_static_torso() -> None:
    """渲染管线：纯头/静态躯干都走头转；GUI/showcase 另用 is_body_rotation。"""
    driver = object()
    assert head_turn_enabled(_scene(), driver) is True
    assert head_turn_enabled(_scene(static=SimpleNamespace(num_faces=2)),
                             driver) is True
    assert head_turn_enabled(_scene(), None) is False


def test_static_torso_gui_vs_render_semantics() -> None:
    """静态躯干：GUI/showcase 相机绕转；渲染管线头/颈骨骼转。"""
    skinned = SimpleNamespace(num_faces=2,
                              skin_weights=torch.zeros(8))
    scene = _scene(static=skinned)
    assert rotation_scope(scene) == BODY
    assert is_body_rotation(scene) is True
    assert head_turn_enabled(scene, object()) is True


def test_orbit_camera_is_identity_at_zero() -> None:
    scene = _scene()
    verts = torch.randn(16, 3) * 0.05
    base = _w2c()
    cam = orbit_camera(scene, verts, base, 0.0, 0.0, device="cpu")
    assert torch.allclose(cam.w2c[0].cpu(), base, atol=1e-6)
    assert (cam.width, cam.height) == (64, 64)


def test_orbit_camera_keeps_model_center_fixed() -> None:
    """绕质心转：质心的投影位置不动（头心/整模型心都一样）。"""
    scene = _scene()
    verts = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]])
    base = _w2c()
    center = verts.mean(dim=0)
    before = _project(center[None], base, scene.K)[0]
    for yaw, pitch in ((30.0, 0.0), (-45.0, 0.0), (0.0, 20.0), (25.0, -15.0)):
        cam = orbit_camera(scene, verts, base, yaw, pitch, device="cpu")
        after = _project(center[None], cam.w2c[0].cpu(), scene.K)[0]
        assert torch.allclose(before, after, atol=1e-4), (yaw, pitch)


def test_orbit_camera_center_is_whole_model() -> None:
    """复合拓扑的 `verts` 已含静态段 → 转轴是整模型中心，不是头心。"""
    scene = _scene()
    head = torch.tensor([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]])
    torso = torch.tensor([[0.0, -0.3, 0.0], [0.0, -0.35, 0.0]])
    full = torch.cat([head, torso])
    base = _w2c()
    cam_full = orbit_camera(scene, full, base, 40.0, 0.0, device="cpu")
    cam_head = orbit_camera(scene, head, base, 40.0, 0.0, device="cpu")
    assert not torch.allclose(cam_full.w2c, cam_head.w2c, atol=1e-4)
    # 整模型质心在旋转前后投影不变
    center = full.mean(dim=0)
    a = _project(center[None], base, scene.K)[0]
    b = _project(center[None], cam_full.w2c[0].cpu(), scene.K)[0]
    assert torch.allclose(a, b, atol=1e-4)


def test_orbit_camera_accepts_batched_verts() -> None:
    scene = _scene()
    verts = torch.randn(1, 8, 3) * 0.05
    a = orbit_camera(scene, verts, _w2c(), 20.0, 5.0, device="cpu")
    b = orbit_camera(scene, verts[0], _w2c(), 20.0, 5.0, device="cpu")
    assert torch.allclose(a.w2c, b.w2c)


def test_orbit_matches_shared_helper() -> None:
    """相机路径与 `core.camera.orbit_w2c` 同一实现（避免两份公式）。"""
    scene = _scene()
    verts = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.2, 0.0]])
    base = _w2c()
    cam = orbit_camera(scene, verts, base, 35.0, -10.0, device="cpu")
    expect = orbit_w2c(base, verts.mean(dim=0), 35.0, -10.0)
    assert torch.allclose(cam.w2c[0].cpu(), expect, atol=1e-6)
