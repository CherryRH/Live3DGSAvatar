"""前表面高斯门控。

RGBAvatar/3DGS 的高斯没有天然背面剔除；背面高斯可能在正面视角下
贡献颜色，到了大角度就变成“正面很好、侧面破洞/糊”。这里用高斯的
最短轴和相机方向做点积，只保留朝向
相机的高斯不透明度。

除了硬 frontface，还提供软 front-only：前面和垂直方向权重为 1，
从垂直方向开始平滑降到相反方向为 0。权重对梯度也生效，因此侧面/背面
高斯仍能收到按角度衰减的更新信号。
"""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F

from ..types import Camera, GaussianSet

__all__ = ["frontface_weight_mask", "soft_frontface_gaussians",
           "frontface_mask", "frontface_gaussians", "detach_back_gaussians"]


def _quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(dim=-1)
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    return torch.stack([
        torch.stack([ww + xx - yy - zz, 2 * (xy - wz), 2 * (xz + wy)], -1),
        torch.stack([2 * (xy + wz), ww - xx + yy - zz, 2 * (yz - wx)], -1),
        torch.stack([2 * (xz - wy), 2 * (yz + wx), ww - xx - yy + zz], -1),
    ], dim=-2)


def _oriented_normals(gaussians: GaussianSet, mesh=None,
                      face_id=None) -> torch.Tensor:
    """每个高斯的朝向向量；绑定行用面法线，未绑定行用最扁轴。"""
    if mesh is not None and face_id is not None:
        # `face_id = -1` 是"未绑定/自由行"的哨兵值。负索引会被 PyTorch 当成
        # 从末尾取，静默用**最后一个三角面**的法线剔掉整组行（肩壳会整块消失）。
        # 这些行没有面法线，只能退回"按旋转最扁轴"的判断。
        valid = face_id >= 0
        safe = torch.where(valid, face_id, torch.zeros_like(face_id))
        tri = mesh.verts[:, mesh.faces[safe]]          # [B,N,3,3]
        fn = torch.cross(tri[:, :, 1] - tri[:, :, 0],
                         tri[:, :, 2] - tri[:, :, 0], dim=-1)
        geometric = F.normalize(fn, dim=-1)            # [B,N,3]
        rot = _quat_to_matrix(gaussians.rotation)      # [B,N,3,3]
        scale = gaussians.scaling
        onehot = F.one_hot(scale.argmin(dim=-1), 3).to(scale.dtype)
        fallback = (rot * onehot[..., None, :]).sum(-1)
        keep = valid.reshape(-1, 1) if valid.ndim == 2 else valid.reshape(1, -1, 1)
        return torch.where(keep, geometric, fallback)
    rot = _quat_to_matrix(gaussians.rotation)      # [B,N,3,3]
    scale = gaussians.scaling
    onehot = F.one_hot(scale.argmin(dim=-1), 3).to(scale.dtype)
    return (rot * onehot[..., None, :]).sum(-1)  # [B,N,3]


def _front_cos(gaussians: GaussianSet, camera: Camera, mesh=None,
               face_id=None) -> torch.Tensor:
    """法线与"高斯→相机"方向的余弦；+1 为正面，0 为垂直，-1 为反向。"""
    if gaussians.space != "world":
        raise ValueError("frontface_mask 需要世界空间高斯")
    normal = _oriented_normals(gaussians, mesh, face_id)
    view = camera.position.to(normal.device, normal.dtype)[:, None, :] - gaussians.xyz
    view = F.normalize(view, dim=-1, eps=1e-8)
    return (normal * view).sum(-1)


def frontface_mask(gaussians: GaussianSet, camera: Camera,
                   mesh=None, face_id=None) -> torch.Tensor:
    """哪些高斯朝向相机；`[B,N]` bool。绑定行用面法线，未绑定行用最扁轴。"""
    return _front_cos(gaussians, camera, mesh, face_id) > 0


def frontface_weight_mask(gaussians: GaussianSet, camera: Camera,
                          mesh=None, face_id=None) -> torch.Tensor:
    """按朝向的软权重；正面和垂直=1，从垂直平滑降到反向=0。

    权重只用于把梯度按方向衰减，不引入额外的几何目标：调用方应 detach。
    """
    cos = _front_cos(gaussians, camera, mesh, face_id)
    t = (-cos).clamp(min=0.0, max=1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return 1.0 - smooth


def soft_frontface_gaussians(gaussians: GaussianSet, camera: Camera,
                             mesh=None, face_id=None) -> GaussianSet:
    """按方向软门控 opacity；梯度也随权重衰减，但权重本身不回传。"""
    weight = frontface_weight_mask(gaussians, camera, mesh, face_id).detach()
    return replace(gaussians, opacity=gaussians.opacity * weight[..., None])


def detach_back_gaussians(gaussians: GaussianSet,
                          front: torch.Tensor) -> GaussianSet:
    """让 `front=False` 的高斯照常渲染，但其梯度贡献为 0。

    与 `frontface_gaussians`（渲染时把背面 opacity 置 0）不同：这里不改任何
    数值，只把背面字段 detach，用于"全量渲染、只更新前表面"的训练对照。
    """
    if front.shape != gaussians.xyz.shape[:2]:
        raise ValueError(
            f"front 形状应为 {tuple(gaussians.xyz.shape[:2])}，"
            f"实际 {tuple(front.shape)}")

    def masked(value: torch.Tensor) -> torch.Tensor:
        m = front
        while m.ndim < value.ndim:
            m = m.unsqueeze(-1)
        return torch.where(m, value, value.detach())

    return replace(
        gaussians,
        xyz=masked(gaussians.xyz),
        rotation=masked(gaussians.rotation),
        scaling=masked(gaussians.scaling),
        opacity=masked(gaussians.opacity),
        color=masked(gaussians.color))


def frontface_gaussians(gaussians: GaussianSet, camera: Camera,
                        mesh=None, face_id=None) -> GaussianSet:
    """把背向相机的高斯 opacity 置 0（保留参数，不破坏梯度/存储）。

    高斯的旋转轴方向有 ± 二义性；若给出 mesh/face_id，直接用
    绑定面的几何法线判断朝向，避免把正面一起剔掉。
    """
    if gaussians.space != "world":
        raise ValueError("frontface_gaussians 需要世界空间高斯")
    front = frontface_mask(gaussians, camera, mesh, face_id)
    return replace(gaussians, opacity=gaussians.opacity * front[..., None])
