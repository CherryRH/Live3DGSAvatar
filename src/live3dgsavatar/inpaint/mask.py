"""mask 合成：mask 外像素逐字节保持源图，便于把生成结果安全地投影回 UV。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_binary_mask(path: Path, size: tuple[int, int]) -> Image.Image:
    """读取单通道 mask；白=生成，黑=保留。

    mask 与 source 尺寸必须一致：尺寸不同通常是把不同视角/分辨率的 mask
    配错了，自动缩放会悄悄生成错误的监督，所以直接失败。
    """
    with Image.open(path) as image:
        if image.size != size:
            raise ValueError(
                f"mask 尺寸 {image.size} != source 尺寸 {size}：{path}。"
                "请用同一视角、同一分辨率的 source/mask")
        mask = image.convert("L")
    arr = np.asarray(mask, dtype=np.uint8)
    return Image.fromarray(np.where(arr >= 128, 255, 0).astype(np.uint8), mode="L")


def composite_masked(
    source: Image.Image,
    generated: Image.Image,
    mask: Image.Image | None,
) -> Image.Image:
    """返回 RGB 图：mask 内取 generated，mask 外严格保留 source。"""
    source_rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    generated_rgb = np.asarray(generated.convert("RGB"), dtype=np.uint8)
    if generated_rgb.shape[:2] != source_rgb.shape[:2]:
        generated_rgb = np.asarray(
            generated.convert("RGB").resize(source.size, Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    if mask is None:
        return Image.fromarray(generated_rgb, mode="RGB")
    if mask.size != source.size:
        raise ValueError(f"mask 尺寸 {mask.size} != source 尺寸 {source.size}")
    mask_arr = np.asarray(mask.convert("L"), dtype=np.uint8) >= 128
    out = np.where(mask_arr[:, :, None], generated_rgb, source_rgb)
    return Image.fromarray(out.astype(np.uint8), mode="RGB")
