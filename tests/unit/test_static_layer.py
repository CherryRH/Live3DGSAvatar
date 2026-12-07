"""静态子网格 + 两层合并：偏移、清零、容量、存取。不需要 GPU。"""

from __future__ import annotations

import numpy as np
import torch

from live3dgsavatar.core.avatar import AvatarConfig, GaussianAvatar
from live3dgsavatar.core.deform.bind import Binding
from live3dgsavatar.data.layer_merge import merge_avatar_pair
from live3dgsavatar.data.static_layer import (STATIC_MESH_NAME, StaticLayer,
                                              resolve_static_mesh)


def _layer(verts=8, faces=6) -> StaticLayer:
    v = np.stack([np.arange(verts, dtype=np.float32),
                  np.arange(verts, dtype=np.float32) * 2,
                  np.arange(verts, dtype=np.float32) * 3], axis=1)
    f = (np.arange((faces // 2) * 3, dtype=np.int32) % verts).reshape(-1, 3)
    uvs = np.zeros((verts, 2), np.float32)
    return StaticLayer(verts=v, faces=f, uvs=uvs, uv_faces=f.copy())


def test_static_layer_roundtrip(tmp_path) -> None:
    layer = _layer()
    path = layer.save(tmp_path / STATIC_MESH_NAME)
    back = StaticLayer.load(path)
    assert np.array_equal(layer.verts, back.verts)
    assert np.array_equal(layer.faces, back.faces)
    assert np.array_equal(layer.uv_faces, back.uv_faces)


def test_rig_is_opt_in(tmp_path) -> None:
    """`torso_rig.npz` 默认不启用：训练侧本来就不应用 rig。"""
    layer = _layer(verts=6)
    path = layer.save(tmp_path / STATIC_MESH_NAME)
    np.savez(tmp_path / "torso_rig.npz",
             names=np.array(["spine", "chest", "neck"]),
             joints=np.zeros((3, 3), np.float32),
             parents=np.array([-1, 0, 1]),
             weights=np.tile(np.array([1.0, 0.0, 0.0], np.float32), (6, 1)))
    assert StaticLayer.load(path).rig is None
    assert StaticLayer.load(path, use_rig=True).rig is not None


def test_static_layer_rejects_bad_faces() -> None:
    v = np.zeros((4, 3), np.float32)
    uvs = np.zeros((4, 2), np.float32)
    bad = np.array([[0, 1, 99]], np.int32)
    try:
        StaticLayer(verts=v, faces=bad, uvs=uvs, uv_faces=bad.copy())
    except ValueError:
        return
    raise AssertionError("越界的面索引应报错")


def test_append_to_offsets_vertices_and_uvs() -> None:
    layer = _layer(verts=8, faces=6)
    n_flame_v, n_flame_f, n_flame_uv = 5, 4, 7
    frames = [{"mesh": torch.zeros(n_flame_v, 3), "blend_weight": torch.zeros(3)}]
    faces = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4], [0, 2, 4]])
    uvs = torch.zeros(n_flame_uv, 2)
    uv_faces = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4], [0, 2, 4]])

    faces2, uvs2, uv_faces2 = layer.append_to(frames, faces, uvs, uv_faces)

    assert int(frames[0]["mesh"].shape[0]) == n_flame_v + layer.num_verts
    assert int(faces2.shape[0]) == n_flame_f + layer.num_faces
    # FLAME 段原样保留
    assert torch.equal(faces2[:n_flame_f], faces)
    # 躯干段 = 原索引 + FLAME 顶点数
    assert torch.equal(faces2[n_flame_f:],
                       torch.from_numpy(layer.faces).long() + n_flame_v)
    # UV 面的偏移用的是 **UV 顶点数**，不是几何顶点数
    assert int(uvs2.shape[0]) == n_flame_uv + int(layer.uvs.shape[0])
    assert torch.equal(uv_faces2[n_flame_f:],
                       torch.from_numpy(layer.uv_faces).long() + n_flame_uv)


def test_static_layer_applies_per_frame_pose(tmp_path) -> None:
    layer = _layer(verts=4, faces=6)
    poses = np.stack([np.eye(4, dtype=np.float32),
                      np.array([[1, 0, 0, 0.1],
                                [0, 1, 0, -0.2],
                                [0, 0, 1, 0.3],
                                [0, 0, 0, 1]], np.float32)])
    posed = StaticLayer(verts=layer.verts, faces=layer.faces,
                        uvs=layer.uvs, uv_faces=layer.uv_faces, poses=poses)
    assert np.allclose(posed.vertices_for(0), layer.verts)
    assert np.allclose(posed.vertices_for(1), layer.verts + [0.1, -0.2, 0.3])

    # 按帧 index 拼接到复合拓扑
    frames = [{"mesh": torch.zeros(2, 3), "blend_weight": torch.zeros(3),
               "index": 1}]
    faces = torch.tensor([[0, 1, 2]])
    uvs = torch.zeros(3, 2)
    uvf = torch.tensor([[0, 1, 2]])
    posed.append_to(frames, faces, uvs, uvf)
    tail = frames[0]["mesh"][2:].numpy()
    assert np.allclose(tail, posed.vertices_for(1))

    # 落盘时 pose 与 static_mesh 同目录，load 自动读取
    posed.save(tmp_path / STATIC_MESH_NAME)
    np.savez(tmp_path / "torso_pose.npz", matrices=poses)
    back = StaticLayer.load(tmp_path / STATIC_MESH_NAME)
    assert back.poses is not None and back.poses.shape == (2, 4, 4)
    assert np.allclose(back.vertices_for(1), posed.vertices_for(1))


def test_resolve_static_mesh_only_when_present(tmp_path) -> None:
    assert resolve_static_mesh(None) is None
    assert resolve_static_mesh(tmp_path) is None
    _layer().save(tmp_path / STATIC_MESH_NAME)
    assert resolve_static_mesh(tmp_path) == tmp_path / STATIC_MESH_NAME


# ------------------------------------------------------------------ 合并 --

def _avatar(n: int, n_faces: int, tex_size: int) -> GaussianAvatar:
    binding = Binding(
        face_id=torch.zeros(n, dtype=torch.long),
        face_bary=torch.tensor([[1.0, 0.0, 0.0]]).repeat(n, 1),
        valid_mask=torch.ones(n, dtype=torch.bool))
    return GaussianAvatar(AvatarConfig(tex_size=tex_size), binding)


def test_merge_offsets_torso_faces_and_zeroes_basis() -> None:
    head = _avatar(6, 4, tex_size=8)
    torso = _avatar(5, 3, tex_size=8)
    with torch.no_grad():
        head.xyz.normal_()
        torso.xyz.normal_()
        torso.xyz_b.fill_(0.5)          # 躯干层的基必须被清零
        head.xyz_b.fill_(0.25)          # 头层的基必须保留

    merged = merge_avatar_pair(head, torso, n_flame_faces=100)

    assert int(merged.xyz.shape[0]) == 11
    assert torch.allclose(merged.xyz[:6], head.xyz)
    assert torch.allclose(merged.xyz[6:], torso.xyz)
    # 躯干层 face_id 后移 FLAME 面数；头层不动
    assert torch.equal(merged.binding_face_id[:6], head.binding_face_id)
    assert torch.equal(merged.binding_face_id[6:],
                       torso.binding_face_id + 100)
    assert bool((merged.xyz_b[:, 6:] == 0).all())
    assert torch.allclose(merged.xyz_b[:, :6], head.xyz_b)
    assert int(merged.config.tex_size) >= 4


def test_merge_rejects_tex_size_too_small() -> None:
    head = _avatar(6, 4, tex_size=8)
    torso = _avatar(5, 3, tex_size=8)
    try:
        merge_avatar_pair(head, torso, n_flame_faces=100, tex_size=2)
    except ValueError:
        return
    raise AssertionError("容量不足应报错")


def test_merge_rejects_mismatched_basis() -> None:
    head = _avatar(6, 4, tex_size=8)
    torso = _avatar(5, 3, tex_size=8)
    torso.config = AvatarConfig(tex_size=8, num_basis_blend=10)
    try:
        merge_avatar_pair(head, torso, n_flame_faces=100)
    except ValueError:
        return
    raise AssertionError("基维度不一致应报错")


# ------------------------------------------------------------ 蒙皮带 --

def _skinned_layer() -> StaticLayer:
    """2 圈 × 4 列的小管子：ring0 权重 1，ring1 权重 0。"""
    n, rings = 4, 1
    verts = []
    for r in range(rings + 1):
        for i in range(n):
            ang = 2.0 * np.pi * i / n
            verts.append([0.1 * np.cos(ang), -0.02 * r, 0.1 * np.sin(ang)])
    v = np.asarray(verts, np.float32)
    faces = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
                     np.int32)
    return StaticLayer(verts=v, faces=faces, uvs=np.zeros((len(v), 2),
                                                          np.float32),
                       uv_faces=faces.copy(),
                       skin_weights=np.array([1.0, 1.0, 1.0, 1.0,
                                              0.0, 0.0, 0.0, 0.0],
                                             np.float32),
                       skin_head_indices=np.arange(4, dtype=np.int64),
                       skin_ref=v[:4].copy())


def test_skin_moves_top_ring_and_keeps_bottom() -> None:
    layer = _skinned_layer()
    head = layer.verts[:4].copy()
    head[:, 0] += 0.05
    out = layer.vertices_for(None, head=head)
    assert np.allclose(out[:4], head)
    assert np.allclose(out[4:], layer.verts[4:])
    # batch 形式
    out_b = layer.vertices_for(None, head=np.stack([head, head]))
    assert out_b.shape == (2, 8, 3)
    assert np.allclose(out_b[0], out)


def test_skin_roundtrip(tmp_path) -> None:
    layer = _skinned_layer()
    path = layer.save(tmp_path / STATIC_MESH_NAME)
    back = StaticLayer.load(path)
    assert back.skinned
    assert np.allclose(back.skin_weights, layer.skin_weights)
    assert np.array_equal(back.skin_head_indices, layer.skin_head_indices)
    assert np.allclose(back.skin_ref, layer.skin_ref)


def test_skin_append_to_offsets_faces() -> None:
    layer = _skinned_layer()
    frames = [{"mesh": torch.zeros(5, 3), "blend_weight": torch.zeros(3)}]
    faces = torch.tensor([[0, 1, 2]])
    uvs = torch.zeros(3, 2)
    uvf = torch.tensor([[0, 1, 2]])
    faces2, uvs2, uv_faces2 = layer.append_to(frames, faces, uvs, uvf)
    assert int(frames[0]["mesh"].shape[0]) == 5 + layer.num_verts
    assert torch.equal(faces2[1:],
                       torch.from_numpy(layer.faces).long() + 5)
    assert int(uvs2.shape[0]) == 3 + int(layer.uvs.shape[0])


def test_skin_and_weld_are_exclusive() -> None:
    layer = _skinned_layer()
    try:
        StaticLayer(verts=layer.verts, faces=layer.faces, uvs=layer.uvs,
                    uv_faces=layer.uv_faces, weld_count=4,
                    weld_indices=np.arange(4),
                    skin_weights=layer.skin_weights,
                    skin_head_indices=layer.skin_head_indices,
                    skin_ref=layer.skin_ref)
    except ValueError:
        return
    raise AssertionError("skin 与 weld 同时启用应报错")
