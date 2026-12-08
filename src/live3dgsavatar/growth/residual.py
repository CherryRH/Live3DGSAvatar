"""头绑定残差行的父行选择。

E6 不再追加 detached 自由行，而是在已有 head 层里选一批父行做 append-only
分裂：新行继承父行的 FLAME 面/重心，因此自然跟头姿/表情；原父行保持不变。
"""

from __future__ import annotations

import numpy as np

__all__ = ["head_residual_parents"]


def head_residual_parents(
    world: np.ndarray,
    valid: np.ndarray,
    neck_y: float,
    *,
    neck_mm: float = 40.0,
    top_quantile: float = 0.75,
    back_quantile: float = 0.5,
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
    if max_rows <= 0:
        raise ValueError(f"max_rows 必须为正，实际 {max_rows}")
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
    if cand.size > int(max_rows):
        rng = np.random.default_rng(int(seed))
        cand = np.sort(rng.choice(cand, size=int(max_rows), replace=False))
    return cand.astype(np.int64)
