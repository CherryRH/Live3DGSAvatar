"""头绑定残差行的父行选择。

E6 不再追加 detached 自由行，而是在已有 head 层里选一批父行做 append-only
分裂：新行继承父行的 FLAME 面/重心，因此自然跟头姿/表情；原父行保持不变。
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = ["ResidualBasisEnergy", "head_residual_parents"]


def head_residual_parents(
    world: np.ndarray,
    valid: np.ndarray,
    neck_y: float,
    *,
    neck_mm: float = 40.0,
    top_quantile: float = 0.75,
    back_quantile: float = 0.5,
    max_abs_x_mm: float = 0.0,
    max_rows: int = 8000,
    seed: int = 0,
) -> np.ndarray:
    """选择颈根带 + 头顶/发区的父行。

    Args:
        world: `[N,3]` 参考帧世界坐标
        valid: `[N]` bool，可用于残差行的高斯（通常是绑定行）
        neck_y: 颈根环的平均 y（世界坐标）
        neck_mm: 颈根带半高（毫米）
        top_quantile: 头顶/发区按 world y 的分位阈值；0.75 表示选最上面的 25%
        max_rows: 最多选多少父行；超了就按 seed 无放回抽样
        seed: 抽样种子，保证可复现

    Returns:
        升序父行索引 `[M]`，`M <= max_rows`
    """
    v = np.asarray(world, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"world 应为 [N,3]，实际 {v.shape}")
    if ok.shape != (v.shape[0],):
        raise ValueError(f"valid 应为 [{v.shape[0]}]，实际 {ok.shape}")
    if max_rows < 0:
        raise ValueError(f"max_rows 不能为负，实际 {max_rows}")
    if max_rows == 0:
        return np.empty(0, dtype=np.int64)
    if not 0.0 < top_quantile <= 1.0:
        raise ValueError(f"top_quantile 应在 (0,1]，实际 {top_quantile}")
    if not 0.0 < back_quantile <= 1.0:
        raise ValueError(f"back_quantile 应在 (0,1]，实际 {back_quantile}")

    y = v[:, 1]
    z = v[:, 2]
    neck = ok & (np.abs(y - float(neck_y)) <= float(neck_mm) / 1000.0)
    if bool(ok.any()):
        top_y = float(np.quantile(y[ok], float(top_quantile)))
        # 头后侧 z 更小；用 z 分位去掉前脸/额头，只保留头顶/后脑/头发。
        back_z = float(np.quantile(z[ok], float(back_quantile)))
        top = ok & (y >= top_y) & (z <= back_z)
    else:
        top = np.zeros_like(ok)
    cand = np.flatnonzero(neck | top)
    if max_abs_x_mm > 0:
        cand = cand[np.abs(v[cand, 0]) <= float(max_abs_x_mm) / 1000.0]
    if cand.size > int(max_rows):
        rng = np.random.default_rng(int(seed))
        cand = np.sort(rng.choice(cand, size=int(max_rows), replace=False))
    return cand.astype(np.int64)


class ResidualBasisEnergy:
    """残差行的非刚体基能量（只作用在追加行）。

    不惩罚 FLAME/TBN 的刚体运动，只惩罚 ``xyz_b/rotation_b/color_b`` 的
    残差；按不透明度加权，让大而可见的行承担更多能量代价。

    可直接作为 ``RenderSetup.geometry`` 的 callable 使用（签名与
    ``GeometryRegularizer`` 一致）。
    """

    def __init__(self, rows: torch.Tensor, *, weight: float = 0.0,
                 start: int = 0, rot_weight: float = 0.1,
                 color_weight: float = 0.1, scale_weight: float = 0.0,
                 scale_cap_mm: float = 6.0) -> None:
        self.rows = rows
        self.weight = float(weight)
        self.start = int(start)
        self.rot_weight = float(rot_weight)
        self.color_weight = float(color_weight)
        self.scale_weight = float(scale_weight)
        self.scale_cap_mm = float(scale_cap_mm)

    def __call__(self, avatar, mesh, weight, iteration):
        if (self.weight <= 0 and self.scale_weight <= 0) or int(iteration) < self.start:
            return None
        rows = self.rows.to(avatar.xyz_b.device).bool()
        if int(rows.numel()) != int(avatar.num_gaussians):
            raise ValueError(
                f"rows 长度 {int(rows.numel())} 与高斯数 "
                f"{int(avatar.num_gaussians)} 不一致")
        op = torch.sigmoid(avatar.opacity[rows, 0].detach()).clamp_min(1e-6)
        w = op / op.sum()
        # 切空间残差 / 行切向尺度（无量纲）；大尺度行不会被同等放大。
        scale_mm = torch.exp(avatar.scaling[rows].detach()).max(
            dim=-1).values.clamp_min(1e-6) * 1000.0
        xb = avatar.xyz_b[:, rows] * 1000.0
        e_xyz = (xb.pow(2).sum(-1) / scale_mm.pow(2).unsqueeze(0)).mean(0)
        rb = avatar.rotation_b[:, rows]
        e_rot = rb.pow(2).sum(-1).mean(0)
        cb = avatar.color_b[:, rows]
        e_color = cb.pow(2).mean(-1).mean(-1).mean(0)
        parts = {
            "res_xyz": (e_xyz * w).sum(),
            "res_rot": (e_rot * w).sum(),
            "res_color": (e_color * w).sum(),
        }
        total = (parts["res_xyz"] + self.rot_weight * parts["res_rot"]
                 + self.color_weight * parts["res_color"]) * self.weight
        if self.scale_weight > 0 and self.scale_cap_mm > 0:
            over = torch.relu(scale_mm - self.scale_cap_mm) / self.scale_cap_mm
            parts["res_scale"] = (over.pow(2) * w).sum()
            total = total + self.scale_weight * parts["res_scale"]
        return total, {k: float(v.detach()) for k, v in parts.items()}
