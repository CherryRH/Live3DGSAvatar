"""生长路线：颈根环、逐环铺面、"自由高斯"（`detached`）的绑定与存档。

三个不变量：

1. 自由高斯的 `xyz` 是**世界坐标**，形变后逐帧不变（它不属于任何三角面）；
2. 绑定高斯的形变结果**不受**自由行存在的影响（老模型逐位不变）；
3. 出生/毕业都不破坏 PLY 往返（`face_id = -1` 就是"自由"哨兵）。
"""

from __future__ import annotations

import numpy as np
import torch

from live3dgsavatar.core.avatar import AvatarConfig, GaussianAvatar, inverse_sigmoid, rgb2sh0
from live3dgsavatar.core.deform.bind import Binding, MeshBinder
from live3dgsavatar.core.io import load_ply, save_ply
from live3dgsavatar.core.io.ply import read_embedded_config
from live3dgsavatar.core.types import GaussianSet, Mesh
from live3dgsavatar.growth.pipeline import PositionAnchor
from live3dgsavatar.training.param_mask import ParamSnapshot, ScaleCap
from live3dgsavatar.growth.ring import (boundary_loops, build_surface,
                                        neck_ring)
from live3dgsavatar.growth.residual import (ResidualBasisEnergy,
                                             head_residual_parents)


# --------------------------------------------------------------- 合成网格 --
def _tube(rings: int = 4, n: int = 12, radius: float = 0.05,
          z0: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """开口圆管（上下各一个边界环），高度 0.2 m，轴线沿 y。"""
    ang = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    ys = np.linspace(0.1, -0.1, rings)
    verts = []
    for y in ys:
        verts += [[radius * np.sin(a) + 0.0, y, radius * np.cos(a) + z0]
                  for a in ang]
    faces = []
    for r in range(rings - 1):
        for k in range(n):
            a = r * n + k
            b = r * n + (k + 1) % n
            faces += [[a, b, b + n], [a, b + n, a + n]]
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _camera(w: int = 64, h: int = 64, f: float = 100.0):
    """与数据集同约定：世界 y 向下（行号随 -y 增大），深度 = z。"""
    K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])
    return K, np.diag([1.0, -1.0, 1.0]), np.zeros(3)


# ------------------------------------------------------------------ 颈根环 --
def test_boundary_loops_finds_both_ends() -> None:
    v, f = _tube()
    loops = boundary_loops(f)
    assert len(loops) == 2, [len(lp) for lp in loops]
    assert all(len(lp) == 12 for lp in loops)


def test_neck_ring_is_lowest_loop_and_ordered() -> None:
    v, f = _tube()
    idx = neck_ring(v, f)
    assert len(idx) == 12
    assert float(v[idx, 1].mean()) < 0.0                     # 取的是下环
    ang = np.arctan2(v[idx, 2] - v[idx, 2].mean(), v[idx, 0] - v[idx, 0].mean())
    assert np.all(np.diff(ang) > 0), "环序必须按方位角单调（否则环之间会扭转）"


# -------------------------------------------------------------------- 铺面 --
def _mask(width_px: int = 20, rows=(42, 52), w: int = 64, h: int = 64):
    m = np.zeros((h, w), dtype=bool)
    c = w // 2
    m[rows[0]:rows[1], c - width_px // 2:c + width_px // 2] = True
    return m


def test_build_surface_follows_image_and_stops() -> None:
    v, f = _tube()
    K, R, T = _camera()
    ring = v[neck_ring(v, f)]
    image = np.full((64, 64, 3), 0.5)
    mask = _mask()
    surf = build_surface(ring, K=K, R=R, T=T, mask=mask, image=image,
                         step=0.006, spacing=0.02, margin=0.0, max_rings=40)
    assert surf.count > 0 and surf.rings >= 2
    assert np.isfinite(surf.xyz).all() and np.isfinite(surf.rotation).all()
    # 每个采样都投在画面里，且**只往下走**（y 单调不增）
    uv, z = _project_np(surf.xyz, K, R, T)
    assert (z > 0).all()
    assert (uv[:, 0] >= 0).all() and (uv[:, 0] < 64).all()
    assert (uv[:, 1] >= 0).all() and (uv[:, 1] < 64).all()
    assert surf.xyz[:, 1].max() <= ring[:, 1].min() + 1e-6
    # 四元数归一 + 尺度为正
    assert np.allclose(np.linalg.norm(surf.rotation, axis=1), 1.0, atol=1e-6)
    assert (surf.scaling > 0).all()
    # GT 前景到 row 52 就没了 → 生长必须在它之前停（不是靠 max_rings 兜住）
    assert 2 <= surf.rings <= 20, surf.rings
    assert surf.xyz[:, 1].min() > ring[:, 1].min() - 0.12


def test_build_surface_needs_foreground() -> None:
    v, f = _tube()
    K, R, T = _camera()
    ring = v[neck_ring(v, f)]
    empty = np.zeros((64, 64), dtype=bool)
    try:
        build_surface(ring, K=K, R=R, T=T, mask=empty,
                      image=np.zeros((64, 64, 3)), step=0.002)
    except RuntimeError as exc:
        assert "生长失败" in str(exc)
    else:
        raise AssertionError("全空掩码应当拒绝，而不是生出一堆没用的高斯")


def _project_np(pts, K, R, T):
    cam = pts @ R.T + T
    z = cam[:, 2]
    uv = cam @ K.T
    return uv[:, :2] / z[:, None], z


# ------------------------------------------------------------------- 锚 --
def test_position_anchor_clamps_only_born_rows() -> None:
    origin = torch.zeros(3, 3)
    mask = torch.tensor([True, False, True])
    anchor = PositionAnchor(0.01, mask, origin)
    avatar = type("A", (), {})()
    avatar.xyz = torch.nn.Parameter(
        torch.tensor([[0.02, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    anchor(avatar)
    assert abs(float(avatar.xyz.data[0, 0]) - 0.01) < 1e-6    # 被拉回
    assert abs(float(avatar.xyz.data[1, 0]) - 0.5) < 1e-6     # 头不动
    assert anchor.clipped == 1


# ------------------------------------------------- 自由行的绑定与存档 --
def _tiny_avatar(face_ids=(0, 0, -1)) -> GaussianAvatar:
    cfg = AvatarConfig(tex_size=64, num_basis_in=4, num_basis_blend=2,
                       mlp_hidden=(), use_weight_proj=False)
    fid = torch.tensor(face_ids, dtype=torch.long)
    bary = torch.zeros(len(face_ids), 3)
    bary[:, 2] = 1.0
    binding = Binding(face_id=fid, face_bary=bary,
                      valid_mask=torch.ones(len(face_ids), dtype=torch.bool),
                      detached=fid < 0)
    return GaussianAvatar(cfg, binding)


def _tri_mesh() -> Mesh:
    verts = torch.tensor([[[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.0, 0.1, 1.0]]])
    faces = torch.tensor([[0, 1, 2]])
    uvs = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    return Mesh(verts=verts, faces=faces, uvs=uvs, uv_faces=faces.clone())


def test_detached_rows_are_frame_invariant() -> None:
    av = _tiny_avatar()
    with torch.no_grad():
        av.xyz.copy_(torch.tensor([[0.001, 0.0, 0.0], [0.0, 0.002, 0.0],
                                   [0.3, -0.4, 0.5]]))
    mesh = _tri_mesh()
    # 两帧：顶点整体平移 → 绑定行跟着动，自由行不动
    out1 = av.deform(mesh, None)
    mesh2 = Mesh(verts=mesh.verts + torch.tensor([0.0, 0.05, 0.0]),
                 faces=mesh.faces, uvs=mesh.uvs, uv_faces=mesh.uv_faces)
    out2 = av.deform(mesh2, None)
    assert torch.allclose(out1.xyz[0, 2], out2.xyz[0, 2]), "自由行不该跟帧动"
    assert torch.allclose(out1.xyz[0, 2], torch.tensor([0.3, -0.4, 0.5]))
    assert not torch.allclose(out1.xyz[0, 0], out2.xyz[0, 0])


def test_append_free_and_detach_roundtrip(tmp_path) -> None:
    av = _tiny_avatar(face_ids=(0, 0))
    before = av.deform(_tri_mesh(), None).xyz.clone()

    m = 2
    xyz = torch.tensor([[0.2, -0.3, 0.4], [0.25, -0.32, 0.42]])
    av.append_free(xyz, rgb2sh0(torch.full((m, 1, 3), 0.5)),
                   torch.full((m, 3), 0.002),
                   torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(m, 1),
                   torch.full((m, 1), inverse_sigmoid(0.5)))
    assert av.num_detached == 2
    assert set(av.binding_face_id.tolist()) == {0, -1}
    out = av.deform(_tri_mesh(), None)
    assert torch.allclose(out.xyz[0, :2], before)            # 老行逐位不变

    # 毕业：把一行绑定高斯就地转成自由行
    world = av.deform(_tri_mesh(), None).xyz.clone()
    mask = torch.tensor([True, False, False, False])
    assert av.detach_rows(mask, world[0]) == 1
    assert int(av.binding_detached.sum()) == 3
    assert int(av.binding_face_id[0]) == -1
    assert float(av.xyz_b[:, 0].detach().abs().max()) == 0.0

    path = tmp_path / "free.ply"
    save_ply(av, path)
    back = load_ply(path, config=read_embedded_config(path), device="cpu")
    assert back.num_gaussians == av.num_gaussians
    assert int(back.num_detached) == 3
    assert torch.allclose(back.xyz.data[2:], xyz)


# ------------------------------------------------------------- 尺度上限 --
def test_scale_cap_clamps_tangent_and_normal() -> None:
    avatar = type("A", (), {})()
    avatar.scaling = torch.nn.Parameter(
        torch.log(torch.tensor([[0.010, 0.010, 0.002],     # 10 mm / 2 mm
                                [0.001, 0.001, 0.0005]])))  # 已在限内
    cap = ScaleCap(0.003, 0.0008)
    cap(avatar)
    s = avatar.scaling.data.exp()
    assert torch.allclose(s[0], torch.tensor([0.003, 0.003, 0.0008]), atol=1e-9)
    assert torch.allclose(s[1], torch.tensor([0.001, 0.001, 0.0005]), atol=1e-9)
    assert cap.clipped == 1


def test_scale_cap_respects_mask() -> None:
    avatar = type("A", (), {})()
    avatar.scaling = torch.nn.Parameter(
        torch.log(torch.tensor([[0.010, 0.010, 0.002], [0.010, 0.010, 0.002]])))
    cap = ScaleCap(0.003, 0.0008, torch.tensor([False, True]))
    cap(avatar)
    s = avatar.scaling.data.exp()
    assert abs(float(s[0, 0]) - 0.010) < 1e-9          # 掩码外的行不动
    assert abs(float(s[1, 0]) - 0.003) < 1e-9


# ------------------------------------------------- 硬冻结（含 Adam 动量） --
def test_param_snapshot_survives_adam_momentum() -> None:
    """只清梯度不够：动量会把参数继续推。快照必须把它按回去。"""
    avatar = type("A", (), {})()
    avatar.scaling = torch.nn.Parameter(torch.tensor([[1.0, 2.0, 3.0],
                                                      [4.0, 5.0, 6.0]]))
    freeze = torch.tensor([True, False])
    snap = ParamSnapshot(avatar, freeze, ("scaling",))
    opt = torch.optim.Adam([avatar.scaling], lr=0.1)
    # 第一步有梯度（动量残余的来处）
    avatar.scaling.grad = torch.ones_like(avatar.scaling)
    opt.step()
    before = avatar.scaling.data.clone()
    # 之后梯度清零，但动量仍在推
    for _ in range(5):
        avatar.scaling.grad = torch.zeros_like(avatar.scaling)
        opt.step()
        snap()
    assert torch.allclose(avatar.scaling.data[0], torch.tensor([1.0, 2.0, 3.0]))
    assert not torch.allclose(avatar.scaling.data[1], before[1])


# ------------------------------------------------------- 头绑定残差行 --
def test_head_residual_parents_selects_neck_and_top() -> None:
    world = np.zeros((10, 3), dtype=np.float64)
    world[:, 1] = np.linspace(-0.2, 0.25, 10)
    valid = np.ones(10, dtype=bool)
    idx = head_residual_parents(world, valid, neck_y=0.0, neck_mm=30.0,
                                top_quantile=0.8, max_rows=100)
    assert idx.tolist() == sorted(idx.tolist())
    selected = set(idx.tolist())
    # 颈根带：-0.03..0.03；头顶 20%：y >= 0.16
    assert 4 in selected
    assert 8 in selected and 9 in selected
    assert 0 not in selected and 3 not in selected and 5 not in selected
    assert head_residual_parents(world, valid, neck_y=0.0, neck_mm=30.0,
                                 top_quantile=0.8, max_rows=3,
                                 seed=0).size == 3


def test_head_residual_parents_respects_valid_and_invalid_args() -> None:
    world = np.zeros((6, 3), dtype=np.float64)
    world[:, 1] = np.arange(6) * 0.1
    valid = np.array([False, True, True, True, False, True])
    idx = head_residual_parents(world, valid, neck_y=0.0, neck_mm=1000.0,
                                top_quantile=1.0, max_rows=100)
    assert idx.tolist() == [1, 2, 3, 5]
    try:
        head_residual_parents(world, np.ones(5, bool), neck_y=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("valid 长度不匹配应当报错")


def test_head_residual_parents_back_quantile_removes_front_face() -> None:
    world = np.zeros((6, 3), dtype=np.float64)
    world[:, 1] = 1.0
    world[:, 2] = np.arange(6, dtype=np.float64)
    valid = np.ones(6, dtype=bool)
    idx = head_residual_parents(world, valid, neck_y=0.0,
                                neck_mm=0.0, top_quantile=1.0,
                                back_quantile=0.5, max_rows=100)
    # z 中位数 2.5 → 只保留 z <= 2.5 的前/后侧？这里 z 越小越靠后。
    assert idx.tolist() == [0, 1, 2]


def test_residual_basis_energy_only_selected_rows() -> None:
    class A:
        pass
    a = A()
    a.num_gaussians = 2
    a.xyz_b = torch.zeros(1, 2, 3)
    a.rotation_b = torch.zeros(1, 2, 4)
    a.color_b = torch.zeros(1, 2, 1, 3)
    a.opacity = torch.zeros(2, 1)
    a.scaling = torch.log(torch.full((2, 3), 0.002))
    rows = torch.tensor([False, True])
    energy = ResidualBasisEnergy(rows, weight=1.0)
    a.xyz_b[0, 1] = 0.01
    loss, parts = energy(a, None, None, 0)
    assert float(loss) > 0 and parts["res_xyz"] > 0
    a.xyz_b[0, 1] = 0.0
    loss0, parts0 = energy(a, None, None, 0)
    assert float(loss0) == 0.0 and parts0["res_xyz"] == 0.0
    a.xyz_b[0, 0] = 0.5                       # 非残差行不应进入
    loss1, _ = energy(a, None, None, 0)
    assert float(loss1) == 0.0
