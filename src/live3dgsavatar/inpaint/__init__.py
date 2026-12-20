"""Qwen-Image-Edit-2511 图像补全（独立环境；见 docs/INPAINT.md）。

本包不在训练/评测路径上。`qwen.py` 延迟导入 torch/diffusers，因此
`import live3dgsavatar.inpaint` 本身不需要 GPU 或生成模型依赖。
"""

from __future__ import annotations

__all__: list[str] = []
