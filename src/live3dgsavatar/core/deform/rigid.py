"""刚体对齐（Kabsch）：求 `R, t` 使 `R·A + t ≈ B`。

单独放在 `core/deform/` 是因为它同时被：

- `tracking/pose_drive.py`（头转、躯干跟随的基准变换）
- `core/body.py`（静态躯干层逐帧跟随颈根环）
- `scripts/build_torso.py`（共用躯干模板对齐到数据集）

使用。**数学部分不依赖数据/跟踪层**，否则 `core/` 会反向依赖上层。

返回的 `R` 是**行主序**的 `[3,3]`，与项目里其它矩阵一致（`world = R @ x`）。
"""

from __future__ import annotations

import torch


def kabsch(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """求 `R, t` 使 `R·a + t ≈ b`（刚体，无缩放）。

    Args:
        a: `[P, 3]` 源点
        b: `[P, 3]` 目标点（与 `a` 逐行对应，顺序必须一致）

    Returns:
        `(R [3,3], t [3])`；`R` 为真旋转（`det=+1`，不会返回镜像）。
    """
    if a.ndim != 2 or b.ndim != 2 or a.shape[-1] != 3 or b.shape[-1] != 3:
        raise ValueError(f"kabsch 需要 [P,3] 的两组点，实际 {tuple(a.shape)} / {tuple(b.shape)}")
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"点数不一致：{a.shape[0]} vs {b.shape[0]}")
    if a.shape[0] < 3:
        raise ValueError("至少需要 3 个点才能确定刚体变换")

    ca, cb = a.mean(0), b.mean(0)
    h = (a - ca).T @ (b - cb)
    u, _, vt = torch.linalg.svd(h)
    d = torch.sign(torch.linalg.det(vt.T @ u.T))
    one = torch.ones((), dtype=a.dtype, device=a.device)
    R = vt.T @ torch.diag(torch.stack([one, one, d])) @ u.T
    return R, cb - R @ ca


def kabsch_batch(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """批量版本：`a` 对所有 batch 共用，`b` 是 `[B, P, 3]`。

    Returns:
        `R [B,3,3]`, `t [B,3]`。
    """
    if b.ndim != 3:
        raise ValueError(f"kabsch_batch 的 b 应为 [B,P,3]，实际 {tuple(b.shape)}")
    if a.ndim != 2:
        raise ValueError(f"kabsch_batch 的 a 应为 [P,3]，实际 {tuple(a.shape)}")
    rotations, translations = [], []
    for i in range(int(b.shape[0])):
        R, t = kabsch(a, b[i])
        rotations.append(R)
        translations.append(t)
    return torch.stack(rotations), torch.stack(translations)
