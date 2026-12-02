"""人像语义分割（衣服 / 头发 / 脸）——**全项目唯一**的解析模型入口。

此前 `scripts/matte_birefnet.py` 里内联了模型加载 + 前向 + 标签解释，
`scripts/make_region_masks.py` 也要用同样的东西。两处各写一遍就会出现
"同一张图在两个脚本里衣服范围不一样"的问题，而区域掩码正是靠它来估领口。

这里只做三件事：加载本地模型、跑一次分割、按标签取掩码。**不做** alpha
合成、不做抠图——那是 matte 脚本的事。

标签来自 `data/matting/clothes_seg`（SegFormer 人像解析，LIP 类标）：
    0=Background 1=Hat 2=Hair 3=Glove 4=Upper-clothes 5=Dress
    （不同权重文件的标签编号可能不同，这里按注释里的实测值 + 可配置覆盖）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "GarmentSegmenter",
    "CLOTH_LABELS",
    "HAIR_LABEL",
    "FACE_LABEL",
    "clothes_mask",
    "hair_mask",
    "face_mask",
]

#: `clothes_seg` 里"上半身衣服"的标签（4=Upper-clothes，7=Dress）
CLOTH_LABELS: tuple[int, ...] = (4, 7)
HAIR_LABEL = 2
FACE_LABEL = 11


@dataclass
class GarmentSegmenter:
    """本地人像解析模型。

    Attributes:
        model_dir: 权重目录（含 `model.safetensors` 与 processor 配置）
        device: 推理设备
        cloth_labels: 视为"衣服"的标签集合
    """

    model_dir: Path
    device: str = "cpu"
    cloth_labels: tuple[int, ...] = CLOTH_LABELS
    _processor: object = field(default=None, repr=False)
    _model: object = field(default=None, repr=False)

    @classmethod
    def load(cls, model_dir: Path | str, device: str = "cpu") -> "GarmentSegmenter":
        """加载本地权重（不联网）。

        Raises:
            FileNotFoundError: 权重缺失（提示下载位置，而不是静默降级）
        """
        model_dir = Path(model_dir)
        weights = model_dir / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(
                f"找不到人像解析权重：{weights}\n"
                "请在 data/matting/clothes_seg 放置 SegFormer 人像解析模型"
                "（matte_birefnet.py 用的是同一个目录）。")
        from transformers import (AutoImageProcessor,  # noqa: PLC0415
                                  AutoModelForSemanticSegmentation)

        obj = cls(model_dir=model_dir, device=device)
        obj._processor = AutoImageProcessor.from_pretrained(
            str(model_dir), local_files_only=True)
        obj._model = AutoModelForSemanticSegmentation.from_pretrained(
            str(model_dir), local_files_only=True).eval().to(device)
        return obj

    def predict(self, rgb) -> np.ndarray:
        """对一张 RGB（PIL.Image 或 HWC uint8）跑语义分割，返回 `[H,W]` int 标签。"""
        import torch
        import torch.nn.functional as F
        from PIL import Image

        if not isinstance(rgb, Image.Image):
            rgb = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        # 数据集是 RGBA；SegFormer 的 processor 不认 4 通道（"Unable to infer
        # channel dimension format"）。分割只用 RGB，alpha 由调用方另取。
        rgb = rgb.convert("RGB")
        ins = self._processor(images=rgb, return_tensors="pt")
        ins = {k: v.to(self.device) for k, v in ins.items()}
        with torch.no_grad():
            logits = self._model(**ins).logits
        h, w = np.asarray(rgb).shape[:2]
        logits = F.interpolate(logits, size=(h, w), mode="bilinear",
                               align_corners=False)
        return logits.argmax(dim=1)[0].cpu().numpy().astype(np.int32)

    def clothes(self, rgb) -> np.ndarray:
        """`[H,W]` bool：衣服像素。"""
        return np.isin(self.predict(rgb), list(self.cloth_labels))

    def hair(self, rgb) -> np.ndarray:
        return self.predict(rgb) == HAIR_LABEL


# --------------------------------------------------------------------- 便捷 --

def clothes_mask(labels: np.ndarray,
                 cloth_labels: tuple[int, ...] = CLOTH_LABELS) -> np.ndarray:
    """标签图 → 衣服 bool 掩码（兼容旧调用）。"""
    return np.isin(np.asarray(labels), list(cloth_labels))


def hair_mask(labels: np.ndarray) -> np.ndarray:
    return np.asarray(labels) == HAIR_LABEL


def face_mask(labels: np.ndarray) -> np.ndarray:
    return np.asarray(labels) == FACE_LABEL
