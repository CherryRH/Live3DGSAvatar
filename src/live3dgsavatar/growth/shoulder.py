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


def append_shoulder_rows(avatar, surface, *, root_ids, root_rest,
                         opacity: float) -> int:
    """把独立表面 append 成 detached 行，再用一个全局 T_root 跟随。"""
    n0 = int(avatar.num_gaussians)
    world = torch.from_numpy(np.asarray(surface.xyz, dtype=np.float32))
    color = rgb2sh0(torch.from_numpy(np.asarray(surface.color,
                                                  dtype=np.float32))).unsqueeze(1)
    scaling = torch.from_numpy(np.asarray(surface.scaling, dtype=np.float32))
    world_rot = torch.from_numpy(np.asarray(surface.rotation, dtype=np.float32))
    opacity_t = torch.full((int(world.shape[0]), 1), inverse_sigmoid(float(opacity)))
    avatar.append_free(world, color, scaling, world_rot, opacity_t)

    rows = torch.zeros(avatar.num_gaussians, dtype=torch.bool)
    rows[n0:] = True
    avatar.set_root_follow(
        rows, world, world_rot,
        torch.from_numpy(np.asarray(root_ids, dtype=np.int64)),
        torch.from_numpy(np.asarray(root_rest, dtype=np.float32)))
    return n0
