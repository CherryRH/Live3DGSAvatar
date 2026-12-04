"""数据集的姿态统计：从驱动参数里取头姿 yaw。

用途是**增强阶段挑帧**：微调时希望锚定与选点都偏向大角度，而不是沿用预训练的
切片方式（预训练怎么切分是别人的事，增强阶段不该依赖它）。

## 约定

`blend_weight[100:106]` 是头姿 rot6d（旋转矩阵前两行，与 `matrix_to_rot6d` 互逆）。
Gram-Schmidt 还原矩阵后取 `yaw = atan2(-R[2,0], R[2,2])` 度；第 0 帧约为 0，
与数据朝向一致。这个量只用于**排序/加权**，不参与训练。
"""

from __future__ import annotations

import numpy as np

__all__ = ["rot6d_to_matrix", "head_yaw", "head_pitch",
           "frontal_index", "angle_weights"]

#: 头姿在 blend_weight 中的切片
HEAD_ROT_SLICE = slice(100, 106)


def rot6d_to_matrix(d6):
    """`[..., 6]` → `[..., 3, 3]`（行向量为基）。"""
    d6 = np.asarray(d6, dtype=np.float64)
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-2)


def head_yaw(blend_weight) -> np.ndarray:
    """`[N, >=106]` 驱动参数 → `[N]` 头姿 yaw（度）。"""
    w = np.asarray(blend_weight, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] < HEAD_ROT_SLICE.stop:
        raise ValueError(f"blend_weight 应为 [N,>=106]，实际 {w.shape}")
    R = rot6d_to_matrix(w[:, HEAD_ROT_SLICE])
    return np.degrees(np.arctan2(-R[..., 2, 0], R[..., 2, 2]))


def head_pitch(blend_weight) -> np.ndarray:
    """`[N, >=106]` 驱动参数 → `[N]` 头姿 pitch（度，绕 x）。"""
    w = np.asarray(blend_weight, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] < HEAD_ROT_SLICE.stop:
        raise ValueError(f"blend_weight 应为 [N,>=106]，实际 {w.shape}")
    R = rot6d_to_matrix(w[:, HEAD_ROT_SLICE])
    return np.degrees(np.arcsin(np.clip(R[..., 2, 1], -1.0, 1.0)))


#: 表情段（blendshape 系数）在 blend_weight 里的切片
EXPR_SLICE = slice(0, 100)
#: 下颌 rot6d
JAW_SLICE = slice(106, 112)


def expression_strength(blend_weight) -> np.ndarray:
    """``[N]`` 每帧表情偏离"这段数据的中性"的程度（0 = 最接近中性）。

    为什么不能只看头姿：正脸帧里眯眼、皱眉、张嘴都很常见，选到了就会把
    这个表情带进修复图、showcase 和大角度指标（实测修复图基帧选到过眯眼帧）。
    这里对表情系数做**逐维 z-score** 再取均方根：常开的表情维（这一段里一直
    存在）权重被压掉，真正"这一帧才有的表情"才会放大；下颌 rot6d 相对单位阵
    的偏离也计入（张嘴不会被表情系数完全覆盖）。

    Args:
        blend_weight: ``[N, >=112]`` 驱动参数
    """
    w = np.asarray(blend_weight, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] < JAW_SLICE.stop:
        raise ValueError(f"blend_weight 应为 [N,>=112]，实际 {w.shape}")
    exp = w[:, EXPR_SLICE]
    scale = exp.std(axis=0)
    scale = np.where(scale > 1e-6, scale, 1.0)
    z = np.sqrt(((exp / scale) ** 2).mean(axis=1))
    # 下颌：rot6d 与单位阵（前两行 = [1,0,0],[0,1,0]）的距离
    d6 = w[:, JAW_SLICE]
    jaw = np.linalg.norm(d6 - np.array([1, 0, 0, 0, 1, 0]), axis=1)
    jaw = jaw / max(float(np.median(jaw[jaw > 1e-6])) if np.any(jaw > 1e-6) else 1.0, 1e-6)
    return np.sqrt(z ** 2 + jaw ** 2)


def frontal_index(blend_weight, limit: int | None = None, *,
                  expression_weight: float = 1.0) -> int:
    """返回"最适合当基帧"的帧下标：头姿正 + 表情中性。

    只按 ``|yaw|`` 选会挑到"yaw=0 但仰头/低头 20°+"的帧；只加 pitch 又会
    挑到眯眼/张嘴的正脸帧。所以评分是

        ``|yaw| + |pitch| + 10·w·expression_strength``

    （`expression_weight` 以"1σ 表情 ≈ 10° 头姿"折算）；`expression_weight=0`
    退回旧口径。

    Args:
        blend_weight: ``[N, >=112]`` 驱动参数
        limit: 只在前 ``limit`` 帧里找；``None`` 表示全部
        expression_weight: 表情项的权重（0 = 只看头姿）
    """
    yaw = np.abs(head_yaw(blend_weight))
    pitch = np.abs(head_pitch(blend_weight))
    score = yaw + pitch
    if expression_weight and float(expression_weight) > 0:
        score = score + 10.0 * float(expression_weight) * expression_strength(
            blend_weight)
    if limit is not None:
        score = score[:max(1, int(limit))]
    if score.size == 0:
        raise ValueError("blend_weight 为空，无法选正脸帧")
    return int(np.argmin(score))


def angle_weights(yaw, *, scale: float = 20.0, floor: float = 1.0) -> np.ndarray:
    """采样权重：`floor + |yaw| / scale`，偏向大角度。

    Args:
        yaw: `[N]` 角度（度）
        scale: 多大角度算"权重翻倍"
        floor: 基础权重，保证小角度帧仍可能被抽到

    Returns:
        `[N]` 非负权重（未归一化）
    """
    y = np.abs(np.asarray(yaw, dtype=np.float64))
    return float(floor) + y / max(1e-9, float(scale))
