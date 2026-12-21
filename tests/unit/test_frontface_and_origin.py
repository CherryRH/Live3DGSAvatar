"""回环监听/Origin/截图名 与 `frontface` 的未绑定行处理。

前三条是安全边界（"本地单用户工具"的假设必须由代码守住），
最后一条是"负索引静默取到最后一个三角面"的回归。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: E402, F401


# ------------------------------------------------------------ 安全边界 --

def test_capture_stem_only_accepts_a_plain_filename() -> None:
    from live3dgsavatar.app.server import capture_stem

    assert capture_stem("shot-01") == "shot-01"
    assert capture_stem("../../etc/passwd") == "passwd"   # 取 basename
    assert capture_stem("/tmp/x") == "x"
    assert capture_stem("a b") is None                    # 空格/非法字符
    assert capture_stem(".") is None and capture_stem("..") is None
    assert capture_stem("x" * 65) is None                 # 长度上限


class _FakeWS:
    def __init__(self, origin: str | None) -> None:
        self.headers = {} if origin is None else {"origin": origin}


class _FakeCfg:
    def __init__(self, host: str = "localhost") -> None:
        self._host = host

    def get(self, key, default=None):
        return {"app.host": self._host}.get(key, default)


def test_origin_allowed_only_for_loopback() -> None:
    from live3dgsavatar.app.server import _origin_allowed

    cfg = _FakeCfg()
    assert _origin_allowed(_FakeWS(None), cfg), "非浏览器客户端不带 Origin"
    assert _origin_allowed(_FakeWS("http://localhost:8000"), cfg)
    assert _origin_allowed(_FakeWS("http://127.0.0.1:8000"), cfg)
    # 跨站页面：必须拒绝（否则任何网页都能驱动头像/写截图）
    assert not _origin_allowed(_FakeWS("http://evil.example.com"), cfg)
    # 显式配置成局域网地址时才放行同名 origin
    assert _origin_allowed(_FakeWS("http://192.168.1.9:8000"),
                           _FakeCfg("192.168.1.9"))


# ------------------------------------------------- frontface 的哨兵值 --

def test_frontface_does_not_use_last_face_for_unbound_rows() -> None:
    """`face_id = -1` 的未绑定行不能借用"最后一个三角面"的法线。"""
    from live3dgsavatar.core.render.frontface import frontface_gaussians
    from live3dgsavatar.core.types import Camera, GaussianSet, Mesh

    # 两个三角面：0 号法线 +z，1 号法线 -z（朝向相反）
    verts = torch.tensor([[
        [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0],      # tri 0 → +z
        [-1.0, -1.0, 1.0], [0.0, 1.0, 1.0], [1.0, -1.0, 1.0],      # tri 1 → -z
    ]])
    faces = torch.tensor([[0, 1, 2], [3, 4, 5]])
    uvs = torch.zeros(6, 2)
    mesh = Mesh(verts=verts, faces=faces, uvs=uvs, uv_faces=faces)

    n = 2
    # 薄轴 = z 的圆片，朝 +z；放在相机前方（w2c=I 时相机朝 -z 看）
    gaussians = GaussianSet(
        xyz=torch.tensor([[[0.0, 0.0, -2.0], [0.0, 0.0, -2.0]]]),
        rotation=torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
        scaling=torch.tensor([[[0.01, 0.01, 0.0001], [0.01, 0.01, 0.0001]]]),
        opacity=torch.ones(1, n, 1),
        color=torch.zeros(1, n, 1, 3),
        space="world")
    K = torch.tensor([[[50.0, 0.0, 4.0], [0.0, 50.0, 4.0], [0.0, 0.0, 1.0]]])
    camera = Camera(K=K, w2c=torch.eye(4)[None], width=8, height=8)

    out = frontface_gaussians(gaussians, camera, mesh,
                              face_id=torch.tensor([-1, -1]))
    # 两行都应保留（fallback 用旋转最扁轴 = +z，正对相机）
    assert torch.allclose(out.opacity, gaussians.opacity), (
        "未绑定行被 -1 索引到了最后一个面（法线 -z），整组被剔除")


def test_front_only_gradient_mask_keeps_values_but_filters_back() -> None:
    """新开关：全部高斯仍参与数值渲染，但背向相机的行不接收梯度。"""
    from live3dgsavatar.core.render.frontface import (
        detach_back_gaussians, frontface_mask)
    from live3dgsavatar.core.types import Camera, GaussianSet, Mesh

    verts = torch.tensor([[
        [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0],      # tri 0 → +z
        [-1.0, -1.0, 1.0], [0.0, 1.0, 1.0], [1.0, -1.0, 1.0],      # tri 1 → -z
    ]])
    faces = torch.tensor([[0, 1, 2], [3, 4, 5]])
    mesh = Mesh(verts=verts, faces=faces, uvs=torch.zeros(6, 2),
                uv_faces=faces)
    K = torch.tensor([[[50.0, 0.0, 4.0], [0.0, 50.0, 4.0], [0.0, 0.0, 1.0]]])
    camera = Camera(K=K, w2c=torch.eye(4)[None], width=8, height=8)
    xyz = torch.tensor([[[0.0, 0.0, -2.0], [0.0, 0.0, -2.0]]],
                       requires_grad=True)
    gaussians = GaussianSet(
        xyz=xyz,
        rotation=torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
        scaling=torch.tensor([[[0.01, 0.01, 0.0001], [0.01, 0.01, 0.0001]]]),
        opacity=torch.ones(1, 2, 1),
        color=torch.zeros(1, 2, 1, 3),
        space="world")

    front = frontface_mask(gaussians, camera, mesh, torch.tensor([0, 1]))
    assert front.tolist() == [[True, False]]
    out = detach_back_gaussians(gaussians, front)
    assert torch.allclose(out.xyz, xyz)
    out.xyz.sum().backward()
    assert xyz.grad is not None
    assert float(xyz.grad[0, 0].abs().sum()) > 0
    assert float(xyz.grad[0, 1].abs().sum()) == 0


def test_forward_avatar_update_front_only_zeroes_back_opacity() -> None:
    """训练半头壳：update_front_only 必须是前向 frontface，而不只是 detach。"""
    from live3dgsavatar.core.types import (Camera, GaussianSet, Mesh,
                                          RenderOutput)
    from live3dgsavatar.training.forward import ForwardOptions, forward_avatar

    verts = torch.tensor([[
        [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0],
        [-1.0, -1.0, 1.0], [0.0, 1.0, 1.0], [1.0, -1.0, 1.0],
    ]])
    faces = torch.tensor([[0, 1, 2], [3, 4, 5]])
    mesh = Mesh(verts=verts, faces=faces, uvs=torch.zeros(6, 2),
                uv_faces=faces)
    K = torch.tensor([[[50.0, 0.0, 4.0], [0.0, 50.0, 4.0], [0.0, 0.0, 1.0]]])
    camera = Camera(K=K, w2c=torch.eye(4)[None], width=8, height=8)
    gs = GaussianSet(
        xyz=torch.tensor([[[0.0, 0.0, -2.0], [0.0, 0.0, -2.0]]]),
        rotation=torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
        scaling=torch.tensor([[[0.01, 0.01, 0.0001], [0.01, 0.01, 0.0001]]]),
        opacity=torch.ones(1, 2, 1), color=torch.zeros(1, 2, 1, 3),
        space="world")

    class _Avatar:
        binding_face_id = torch.tensor([0, 1])

        def deform(self, mesh, blend_weight=None, use_cuda_kernel=False):
            return gs

    captured = []

    class _Rasterizer:
        def render(self, gaussians, camera, bg_color, target_image=None):
            captured.append(gaussians)
            return RenderOutput(color=torch.zeros(1, 3, 8, 8),
                                alpha=torch.ones(1, 1, 8, 8))

    forward_avatar(_Avatar(), _Rasterizer(), mesh, None, camera,
                   torch.zeros(3),
                   options=ForwardOptions(build_graph=True,
                                          update_front_only=True))
    assert captured
    assert float(captured[0].opacity[0, 0].item()) == 1.0
    assert float(captured[0].opacity[0, 1].item()) == 0.0


def test_soft_frontface_weights_side_and_back_by_angle() -> None:
    """软 front-only：前面/垂直=1，120°=0.5，反向=0，且权重作用到梯度。"""
    from live3dgsavatar.core.render.frontface import (
        frontface_mask, frontface_weight_mask, soft_frontface_gaussians)
    from live3dgsavatar.core.types import Camera, GaussianSet, Mesh

    verts = torch.tensor([[
        [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0],          # +z
        [0.0, -1.0, -2.0], [0.0, 1.0, -2.0], [0.0, 0.0, -1.0],         # +x
        [-1.0, -1.0, 1.0], [0.0, 1.0, 1.0], [1.0, -1.0, 1.0],          # -z
        [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.8660254],       # cos=-0.5
    ]])
    faces = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
    mesh = Mesh(verts=verts, faces=faces, uvs=torch.zeros(12, 2),
                uv_faces=faces)
    K = torch.tensor([[[50.0, 0.0, 4.0], [0.0, 50.0, 4.0], [0.0, 0.0, 1.0]]])
    camera = Camera(K=K, w2c=torch.eye(4)[None], width=8, height=8)
    xyz = torch.tensor([[[0.0, 0.0, -2.0]] * 4])
    opacity = torch.ones(1, 4, 1)
    gaussians = GaussianSet(
        xyz=xyz,
        rotation=torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 4]),
        scaling=torch.tensor([[[0.01, 0.01, 0.0001]] * 4]),
        opacity=opacity.clone().requires_grad_(True),
        color=torch.zeros(1, 4, 1, 3),
        space="world")

    weights = frontface_weight_mask(gaussians, camera, mesh,
                                    torch.tensor([0, 1, 2, 3]))
    assert torch.allclose(
        weights, torch.tensor([[1.0, 1.0, 0.0, 0.5]]), atol=1e-6)
    assert frontface_mask(gaussians, camera, mesh,
                          torch.tensor([0, 1, 2, 3])).tolist() == [
                              [True, False, False, False]]

    out = soft_frontface_gaussians(gaussians, camera, mesh,
                                   torch.tensor([0, 1, 2, 3]))
    assert torch.allclose(opacity, torch.ones_like(opacity))
    assert torch.allclose(
        out.opacity, torch.tensor([[[1.0], [1.0], [0.0], [0.5]]]))
    out.opacity.sum().backward()
    assert torch.allclose(
        gaussians.opacity.grad,
        torch.tensor([[[1.0], [1.0], [0.0], [0.5]]]))


def test_forward_avatar_soft_front_keeps_side_but_freezes_back() -> None:
    """软 front-only 在 forward_avatar 中生效：侧面仍参与，反向冻结。"""
    from live3dgsavatar.core.types import (Camera, GaussianSet, Mesh,
                                          RenderOutput)
    from live3dgsavatar.training.forward import ForwardOptions, forward_avatar

    verts = torch.tensor([[
        [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0],      # +z
        [-1.0, -1.0, 1.0], [0.0, 1.0, 1.0], [1.0, -1.0, 1.0],      # -z
        [0.0, -1.0, -2.0], [0.0, 1.0, -2.0], [0.0, 0.0, -1.0],     # +x
    ]])
    faces = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    mesh = Mesh(verts=verts, faces=faces, uvs=torch.zeros(9, 2),
                uv_faces=faces)
    K = torch.tensor([[[50.0, 0.0, 4.0], [0.0, 50.0, 4.0], [0.0, 0.0, 1.0]]])
    camera = Camera(K=K, w2c=torch.eye(4)[None], width=8, height=8)
    gs = GaussianSet(
        xyz=torch.tensor([[[0.0, 0.0, -2.0]] * 3]),
        rotation=torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 3]),
        scaling=torch.tensor([[[0.01, 0.01, 0.0001]] * 3]),
        opacity=torch.ones(1, 3, 1), color=torch.zeros(1, 3, 1, 3),
        space="world")

    class _Avatar:
        binding_face_id = torch.tensor([0, 1, 2])

        def deform(self, mesh, blend_weight=None, use_cuda_kernel=False):
            return gs

    captured = []

    class _Rasterizer:
        def render(self, gaussians, camera, bg_color, target_image=None):
            captured.append(gaussians)
            return RenderOutput(color=torch.zeros(1, 3, 8, 8),
                                alpha=torch.ones(1, 1, 8, 8))

    forward_avatar(_Avatar(), _Rasterizer(), mesh, None, camera,
                   torch.zeros(3), options=ForwardOptions(
                       build_graph=True, soft_front_only=True))
    assert captured
    assert torch.allclose(
        captured[0].opacity.flatten(), torch.tensor([1.0, 0.0, 1.0]))
