"""独立肩部高斯：独立出生 + 单一颈根刚体参考系。

和 E6 的区别：不再从颈根父行 split，也不继承父行的局部 TBN/残差基。
所有肩部行共享**一个**颈根面 TBN（只提供基础跟随），位置/尺度/颜色来自
参考帧的独立表面；局部 deformation 先冻结，后续再小幅放开。
"""

from __future__ import annotations

import numpy as np
import torch

from live3dgsavatar.core.avatar import inverse_sigmoid, rgb2sh0
from live3dgsavatar.core.deform.bind import (matrix_to_quaternion,
                                             quaternion_multiply)
from live3dgsavatar.core.deform.tbn import compute_face_tbn

__all__ = ["choose_root_face", "root_frame", "append_shoulder_rows"]


def choose_root_face(verts: np.ndarray, faces: np.ndarray,
                     ring_idx: np.ndarray) -> tuple[int, np.ndarray]:
    """选颈根环前方、靠近环中心的一个面作为共享参考系。"""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    ring = np.asarray(ring_idx, dtype=np.int64)
    front_v = int(ring[int(np.argmax(v[ring, 2]))])
    cand = np.flatnonzero((f == front_v).any(axis=1))
    if cand.size == 0:
        raise RuntimeError("颈根环前方顶点没有邻接面，无法建立参考系")
    centroids = v[f[cand]].mean(axis=1)
    dist = np.linalg.norm(centroids - v[front_v], axis=1)
    face_id = int(cand[int(np.argmin(dist))])
    bary = np.full((3,), 1.0 / 3.0, dtype=np.float32)
    return face_id, bary


def root_frame(verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray,
               uv_faces: np.ndarray, face_id: int, bary: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
    """返回参考帧下该面的世界 anchor 与 TBN（列为基）。"""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    uvs_arr = np.asarray(uvs, dtype=np.float64)
    uv_faces_arr = np.asarray(uv_faces, dtype=np.int64)
    tri = torch.from_numpy(v[f[face_id]][None, None]).float()   # [1,1,3,3]
    # scene.uv_faces 是 UV 顶点下标；真正的坐标要从 scene.uvs 取。
    uvt = torch.from_numpy(uvs_arr[uv_faces_arr[face_id]][None]).float()
    R = compute_face_tbn(tri, uvt, mode="reference")[0, 0]      # [3,3]
    anchor = (v[f[face_id]] * np.asarray(bary, dtype=np.float64)[:, None]).sum(0)
    return anchor, R.cpu().numpy()


def append_shoulder_rows(avatar, surface, *, face_id: int, bary: np.ndarray,
                         anchor: np.ndarray, R: np.ndarray,
                         opacity: float) -> int:
    """把独立表面 append 成共享颈根 TBN 的绑定行。"""
    n0 = int(avatar.num_gaussians)
    world = torch.from_numpy(np.asarray(surface.xyz, dtype=np.float32))
    color = rgb2sh0(torch.from_numpy(np.asarray(surface.color,
                                                  dtype=np.float32))).unsqueeze(1)
    scaling = torch.from_numpy(np.asarray(surface.scaling, dtype=np.float32))
    world_rot = torch.from_numpy(np.asarray(surface.rotation, dtype=np.float32))
    opacity_t = torch.full((int(world.shape[0]), 1), inverse_sigmoid(float(opacity)))
    avatar.append_free(world, color, scaling, world_rot, opacity_t)

    dev = avatar.xyz.device
    Rt = torch.from_numpy(np.asarray(R, dtype=np.float32)).to(dev)
    anchor_t = torch.from_numpy(np.asarray(anchor, dtype=np.float32)).to(dev)
    world_dev = world.to(dev)
    # world = R @ tangent + anchor  →  tangent = R^{-1} (world - anchor)
    local = torch.linalg.solve(Rt, (world_dev - anchor_t).T).T
    qR = matrix_to_quaternion(Rt[None])[0]
    qR_inv = torch.stack([qR[0], -qR[1], -qR[2], -qR[3]])
    q_local = quaternion_multiply(qR_inv[None], world_rot.to(dev))
    q_local = q_local / q_local.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    with torch.no_grad():
        avatar.binding_face_id[n0:] = int(face_id)
        avatar.binding_face_bary[n0:] = torch.from_numpy(
            np.asarray(bary, dtype=np.float32)).to(dev)
        avatar.binding_detached[n0:] = False
        avatar.xyz.data[n0:] = local
        avatar.rotation.data[n0:] = q_local
        avatar.xyz_b.data[:, n0:] = 0.0
        avatar.rotation_b.data[:, n0:] = 0.0
        avatar.color_b.data[:, n0:] = 0.0
    avatar._binder_cache = None
    return n0
