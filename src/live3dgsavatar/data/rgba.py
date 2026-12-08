"""RGBA 图像的唯一读取 / 合成 / 边缘清理实现。

数据集约定
----------
`datasets/<name>/images/*.png` 是**直通（straight）RGBA**：

- alpha 是覆盖度；
- RGB 是前景颜色，**边缘像素不能保留采集背景色**；
- `alpha < 0.02` 的 RGB 置黑，但真正参与合成的 RGB 由
  `clean_edge_rgb()` 用最近的不透明前景颜色填好。

训练、评测、视频、前端对比都必须走 `composite_rgba()`，用
``rgb * alpha + bg * (1 - alpha)`` 合成，不能再用 ``alpha > 127`` 直接
拿直通 RGB —— 否则软边里残留的背景色会在黑底上变成白边。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: 前景 mask 的阈值（与训练 target / 评测 PSNR 共用）
FG_ALPHA = 0.5
#: 低于此 alpha 的 RGB 直接置黑
EDGE_ALPHA_LO = 0.02
#: 视为“不透明前景”的 alpha
EDGE_OPAQUE = 0.98


def read_rgba(path: str | Path) -> np.ndarray:
    """读一张图为 HWC uint8 RGBA（没有 alpha 时补 255）。"""
    from PIL import Image

    arr = np.asarray(Image.open(path).convert("RGBA"))
    return np.ascontiguousarray(arr)


def split_rgba(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """HWC 数组 → `(rgb uint8 [H,W,3], alpha float32 [H,W] in [0,1])`。"""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"期望 HWC RGB/RGBA，实际 {arr.shape}")
    rgb = arr[..., :3].astype(np.uint8, copy=False)
    if arr.shape[-1] == 4:
        alpha = arr[..., 3].astype(np.float32) / 255.0
    else:
        alpha = np.ones(arr.shape[:2], np.float32)
    return rgb, alpha


def composite_rgba(arr: np.ndarray, background=(0.0, 0.0, 0.0)
                   ) -> tuple[np.ndarray, np.ndarray]:
    """RGBA → `(rgb float32 [H,W,3] in [0,1], foreground mask bool [H,W])`。

    RGB 是直通颜色；这里按 alpha 正确合成到背景。mask 只用于“前景
    统计/损失区域”，不是显示颜色。训练/评测/前端统一用这一份。
    """
    rgb_u8, alpha = split_rgba(arr)
    rgb = rgb_u8.astype(np.float32) / 255.0
    bg = np.asarray(background, dtype=np.float32).reshape(1, 1, 3)
    out = rgb * alpha[..., None] + bg * (1.0 - alpha[..., None])
    return out.astype(np.float32), alpha > FG_ALPHA


def composite_rgba_uint8(arr: np.ndarray, background=(0.0, 0.0, 0.0)
                         ) -> tuple[np.ndarray, np.ndarray]:
    """同 `composite_rgba`，但 RGB 返回 uint8（对比图/前端用）。"""
    rgb, mask = composite_rgba(arr, background)
    return np.round(rgb * 255.0).clip(0, 255).astype(np.uint8), mask


def clean_edge_rgb(rgba: np.ndarray, *, alpha_lo: float = EDGE_ALPHA_LO,
                   opaque: float = EDGE_OPAQUE, core_iters: int = 2,
                   color_weight: float = 0.06,
                   neighbors: int = 32,
                   candidate_alpha: float = 0.8) -> np.ndarray:
    """把软边/硬边内侧的直通 RGB 换成**附近且颜色相近**的不透明前景色。

    只改 RGB，不改 alpha。纯空间最近会在发丝/脸颊交界处把发丝涂成肤色；
    这里在 `alpha >= candidate_alpha` 的候选里按
    `空间距离 + color_weight·RGB 距离` 选一个；若原图像素明显比填充色更暗
    （alpha≥0.5），保留原色。细发丝因此不会被脸颊色提亮。
    """
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[-1] != 4:
        raise ValueError(f"clean_edge_rgb 需要 HWC RGBA，实际 {arr.shape}")
    from scipy.ndimage import binary_erosion, distance_transform_edt
    from scipy.spatial import cKDTree

    rgb = arr[..., :3].astype(np.float32)
    alpha = arr[..., 3].astype(np.float32) / 255.0
    fg = alpha >= float(opaque)
    if not bool(fg.any()):
        out = arr.copy()
        out[alpha <= float(alpha_lo), :3] = 0
        return out

    core = binary_erosion(fg, iterations=max(1, int(core_iters)))
    src = core if bool(core.any()) else fg
    _, indices = distance_transform_edt(~src, return_indices=True)
    filled = rgb[tuple(indices)]
    out_rgb = rgb.copy()
    fill_mask = ((alpha > float(alpha_lo)) & ~fg) | (fg & ~src)
    ys, xs = np.nonzero(fill_mask)
    if ys.size:
        cand_mask = alpha >= float(candidate_alpha)
        if not bool(cand_mask.any()):
            cand_mask = src
        cy, cx = np.nonzero(cand_mask)
        cand_colors = rgb[cy, cx]
        if len(cy) and int(neighbors) > 1:
            k = min(int(neighbors), len(cy))
            tree = cKDTree(np.stack([cy, cx], axis=1))
            dist, idx = tree.query(np.stack([ys, xs], axis=1), k=k)
            if k == 1:
                dist = dist[:, None]; idx = idx[:, None]
            colors = cand_colors[idx]                      # [Q,k,3]
            base = rgb[ys, xs][:, None, :]
            col = np.linalg.norm(colors - base, axis=-1)   # [Q,k]
            score = dist + float(color_weight) * col
            pick = score.argmin(axis=1)
            out_rgb[ys, xs] = colors[np.arange(ys.size), pick]
        else:
            out_rgb[ys, xs] = filled[ys, xs]
        # 深色发丝/衣物：原图本来就比填充色暗时保留原色，避免被提亮成肤色。
        keep = (alpha >= 0.5) & (rgb.mean(axis=-1) + 10.0
                                 < out_rgb.mean(axis=-1))
        out_rgb[keep] = rgb[keep]
    out_rgb[alpha <= float(alpha_lo)] = 0.0

    out = arr.copy()
    out[..., :3] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    return out
