"""把点投到图像上取色（离线初始化用）。"""

from __future__ import annotations

import torch

__all__ = ["project_image_colors"]


def project_image_colors(
    xyz: torch.Tensor,
    *,
    K: torch.Tensor,
    w2c: torch.Tensor,
    image: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """把 base 帧采样点投到原图上取色（深度感知：同一像素取最近点）。

    Args:
        xyz: `[N,3]` 世界坐标（base 帧）
        K / w2c: 相机（`w2c` 取前 3×4）
        image: `[3,H,W]`，值域 [0,1]（背景已合成也不影响：mask 会筛掉）
        mask: `[H,W]` 或 `[1,H,W]` bool；``None`` 表示全图可见

    Returns:
        `[N,3]` RGB。不可见点用可见点的**中位色**填充（不是 0，避免整片黑）。
    """
    if xyz.ndim != 2 or xyz.shape[-1] != 3:
        raise ValueError(f"xyz 应为 [N,3]，实际 {tuple(xyz.shape)}")
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"image 应为 [3,H,W]，实际 {tuple(image.shape)}")
    w2c = w2c.to(xyz.device, xyz.dtype)
    K = K.to(xyz.device, xyz.dtype)
    if w2c.shape[-2:] != (4, 4) and w2c.shape[-2:] != (3, 4):
        raise ValueError(f"w2c 应为 4×4 或 3×4，实际 {tuple(w2c.shape)}")
    r, t = w2c[:3, :3], w2c[:3, 3]
    cam = xyz @ r.T + t
    z = cam[:, 2]
    uv = cam @ K.T
    u = uv[:, 0] / z.clamp_min(1e-8)
    v = uv[:, 1] / z.clamp_min(1e-8)
    H, W = int(image.shape[1]), int(image.shape[2])
    ui = torch.round(u).long()
    vi = torch.round(v).long()
    valid = (z > 1e-6) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    if mask is not None:
        m = mask.reshape(-1)
        if m.numel() != H * W:
            raise ValueError(f"mask 大小 {m.numel()} 与 {H}×{W} 不符")
        pix_all = (vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1))
        valid = valid & m[pix_all]

    colors = torch.zeros((xyz.shape[0], 3), dtype=xyz.dtype, device=xyz.device)
    if not bool(valid.any()):
        colors.fill_(0.5)
        return colors

    pix = (vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1))
    # 同一像素可能有前后多个采样点：取 z 最小者着色，其余走中位色兜底
    depth = torch.full((H * W,), float("inf"), dtype=xyz.dtype, device=xyz.device)
    depth.scatter_reduce_(0, pix[valid], z[valid], reduce="amin")
    front = valid & (z <= depth[pix] + 1e-6)
    if bool(front.any()):
        flat = image.reshape(3, -1).to(xyz.device, xyz.dtype)
        colors[front] = flat[:, pix[front]].T
        fallback = colors[front].median(dim=0).values
    else:
        fallback = torch.full((3,), 0.5, dtype=xyz.dtype, device=xyz.device)
    colors[~front] = fallback
    return colors
