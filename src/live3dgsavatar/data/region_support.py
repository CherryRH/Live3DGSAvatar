"""几何依托的头区 support：用**头的几何本身**决定"这块像素归不归头"。

为什么不再用"每列一条横切线"
----------------------------
按列切一条线（`region_masks.rows_from_cloth`）只回答"衣服从哪一行开始"，
它对外侧的肩部、敞口、吊带一无所知：只要那些像素在接缝上方，就会被判给头层，
于是头层被要求去画肩/领口（表现为肩颈边缘的散落高斯和半透明鬼影）。

这里的判据是三条**语义/几何**事实的交集，没有需要调的量：

    support = 接缝上方  ∩  ¬衣服  ∩  (头网格投影轮廓 ∪ 头发)

- 头网格轮廓（逐帧投影、外扩 `dilate_px` 像素覆盖 splat 半径）回答"头的几何在
  哪儿"——肩部天然不在里面；
- 头发（人像解析的 hair 类）补上网格画不出的部分（发型、发梢）；
- ¬衣服 把领口/衣领排除掉（头层没有任何理由去渲染布料）；
- 接缝上方 保留原语义：不发散到脖子以下的躯干。

于是 `head` 与 `torso` 逐像素二值互补，**不存在"两层各画一半"的过渡带**：
合成覆盖率自然是 1，也是分层训练可以放心用二值 alpha 目标的前提。
"""

from __future__ import annotations

import numpy as np

__all__ = ["head_support", "feather_support", "SUPPORT_DILATE_PX"]

#: 轮廓外扩半径（像素）。
#:
#: 它必须盖住"网格画不出来但确实属于头的部分"——发梢、以及比 FLAME 颈管更宽的
#: 真实脖子。取 2px 时 user1 会漏掉约 3k 个脖子/头发像素（占头区 4%），这些像素
#: 会被判给躯干，躯干的管子就把脖子糊掉（单次渲染掉 2 dB，实测）。20px 时漏掉
#: 的只剩个位数，而"多算进来"的前景像素为 0 —— 也就是说这一圈只是容差，
#: 不是重新划分区域。
SUPPORT_DILATE_PX = 20


def head_support(verts: np.ndarray, faces: np.ndarray,
                 K: np.ndarray, R: np.ndarray, T: np.ndarray,
                 width: int, height: int, *,
                 rows: np.ndarray | None = None,
                 cloth: np.ndarray | None = None,
                 hair: np.ndarray | None = None,
                 dilate_px: int = SUPPORT_DILATE_PX) -> np.ndarray:
    """算一帧的头区 support（bool `[H,W]`）。

    Args:
        verts: `[V,3]` 世界坐标（该帧的 FLAME 顶点）
        faces: `[F,3]` 三角面
        K / R / T: 相机（内参 3×3、world→camera 的旋转与平移）
        width / height: 图像尺寸
        rows: `[W]` 每列接缝行号（接缝上方为头）；``None`` 表示不做接缝约束
        cloth: `[H,W]` 衣服掩码；``None`` 表示不做约束
        hair: `[H,W]` 头发掩码；``None`` 表示只用网格轮廓
        dilate_px: 轮廓外扩半径（像素）

    Returns:
        `[H,W]` bool
    """
    verts = np.asarray(verts, np.float64)
    faces = np.asarray(faces, np.int64)
    K = np.asarray(K, np.float64)
    R = np.asarray(R, np.float64)
    T = np.asarray(T, np.float64)
    h, w = int(height), int(width)

    cam = verts @ R.T + T
    uv = (K @ cam.T).T
    uv = uv[:, :2] / np.clip(uv[:, 2:3], 1e-6, None)
    poly = [np.round(uv[f]).astype(np.int32) for f in faces]

    import cv2  # noqa: PLC0415

    sil = np.zeros((h, w), np.uint8)
    cv2.fillPoly(sil, poly, 1)
    sil = sil.astype(bool)
    if int(dilate_px) > 0:
        k = 2 * int(dilate_px) + 1
        sil = cv2.dilate(sil.astype(np.uint8),
                         np.ones((k, k), np.uint8)).astype(bool)

    support = sil
    if hair is not None:
        support = support | np.asarray(hair, bool)
    if rows is not None:
        above = np.arange(h, dtype=np.float32)[:, None] < np.asarray(
            rows, np.float32)[None, :]
        support = support & above
    if cloth is not None:
        support = support & ~np.asarray(cloth, bool)
    return support


def feather_support(support: np.ndarray, band_px: float) -> np.ndarray:
    """二值 support → 带内的软权重（`[H,W]` float32，0..1）。

    用途只有一个：**alpha 目标**。二值目标会让两层在交界处都变成"必须完全不透明"，
    单次光栅化（合并模型）时近的那层（躯干管子）会直接把头层的脖子盖掉；
    软目标让交界两侧各自淡出，深度排序才有东西可叠。

    注意区域归属（损失的区域权重、分区指标）仍然用**二值** support：
    "这块像素归谁"和"alpha 该值多少"是两件事。

    Args:
        support: `[H,W]` bool
        band_px: 过渡带总宽（像素），0 = 硬边界
    """
    import cv2  # noqa: PLC0415

    sup = np.asarray(support, bool)
    if float(band_px) <= 0:
        return sup.astype(np.float32)
    band = float(band_px)
    # 有符号距离：support 内为负（到外边界的距离），外为正
    d_in = cv2.distanceTransform(sup.astype(np.uint8), cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform((~sup).astype(np.uint8), cv2.DIST_L2, 5)
    signed = np.where(sup, -d_in, d_out)
    t = np.clip(0.5 - signed / band, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)
