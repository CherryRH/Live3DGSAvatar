"""Qwen-Image-Edit-2511 推理封装。

显存策略（4090 24GB）：
- Transformer 用 Apache-2.0 的 Unsloth GGUF Q4_K_M（约 12.8 GB 磁盘）；
- 文本编码器用 Apache-2.0 的 Qwen2.5-VL-7B bnb-4bit（约 6.9 GB 磁盘）；
- 默认 `enable_model_cpu_offload()`，文本编码器与 Transformer 按需上 GPU；
- 输出强制按 mask 合成，mask 外保持 source 的 RGB 像素。
"""

from __future__ import annotations

import resource
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

from .loader import load_pipeline
from .mask import composite_masked, load_binary_mask
from .settings import InpaintSettings

Mode = Literal["native", "edit"]


def resolve_mode(requested: str, *, has_mask: bool, references: int) -> Mode:
    """把 CLI 的 auto 落成一种管线，并拒绝无法满足的约束。

    - native：Qwen 原生 mask inpainting；参考图只进入 VLM 条件，latent/mask 仍走原生。
    - edit：Qwen 多图编辑；无原生 mask。带 mask 时在输出端严格合成 mask 外像素。
    """
    if requested not in ("auto", "native", "edit"):
        raise ValueError(f"mode 只能是 auto/native/edit，实际 {requested!r}")
    if requested == "native":
        mode: Mode = "native"
    elif requested == "edit":
        mode = "edit"
    elif has_mask:
        mode = "native"
    elif references:
        mode = "edit"
    else:
        raise ValueError(
            "mode=auto 既没有 mask 也没有参考图："
            "inpainting 给 --mask，纯参考编辑给 --mode edit 和 --reference")
    if mode == "native":
        if not has_mask:
            raise ValueError("native 模式必须提供 --mask")
    return mode


def effective_prompt(prompt: str, *, reference_count: int) -> str:
    """有参考图时明确哪一张是 target；参考图都在 source 之前。"""
    if reference_count:
        return (
            f"Picture {reference_count + 1} is the target image to edit. "
            f"Pictures 1-{reference_count} are reference pictures of the same subject. "
            + prompt
        )
    return prompt


@dataclass(frozen=True)
class InpaintRequest:
    source: Path
    mask: Path | None
    references: tuple[Path, ...]
    prompt: str
    negative_prompt: str
    steps: int
    true_cfg_scale: float
    seed: int


@dataclass(frozen=True)
class InpaintResult:
    image: Image.Image
    raw_image: Image.Image
    mode: Mode
    mask_composited: bool
    elapsed_s: float
    peak_vram_bytes: int
    peak_reserved_bytes: int
    peak_rss_bytes: int
    prompt_used: str


class QwenInpainter:
    """加载一次，多次调用；适合后续逐视角生成 / UV 融合批处理。"""

    def __init__(self, settings: InpaintSettings, mode: Mode) -> None:
        import torch

        if mode not in ("native", "edit"):
            raise ValueError(f"mode 只能是 native/edit，实际 {mode!r}")
        settings.validate()
        if not torch.cuda.is_available():
            raise RuntimeError("Qwen-Image-Edit-2511 需要 CUDA；当前没有可用 GPU")
        self.settings = settings
        self.mode = mode
        self.pipeline = load_pipeline(settings, mode)
        if settings.vae_tiling and hasattr(self.pipeline.vae, "enable_tiling"):
            self.pipeline.vae.enable_tiling()
        if settings.offload:
            self.pipeline.enable_model_cpu_offload()
        else:
            self.pipeline.to("cuda")
        # 只统计生成阶段的峰值，避免把加载权重也算进去。
        torch.cuda.reset_peak_memory_stats()

    def __enter__(self) -> "QwenInpainter":
        return self

    def __exit__(self, *exc_info) -> None:  # noqa: ANN002
        self.close()

    def close(self) -> None:
        import torch

        self.pipeline = None
        torch.cuda.empty_cache()

    def generate(self, request: InpaintRequest) -> InpaintResult:
        import torch

        with Image.open(request.source) as image:
            source = image.convert("RGB")
        mask = None
        if request.mask is not None:
            mask = load_binary_mask(request.mask, source.size)
        if self.mode == "native" and mask is None:
            raise ValueError("native 模式需要 mask")

        refs = []
        for path in request.references:
            with Image.open(path) as image:
                refs.append(image.convert("RGB"))

        generator = torch.Generator(device="cuda").manual_seed(int(request.seed))
        prompt = effective_prompt(request.prompt, reference_count=len(refs))
        from .prompting import encode_multimodal_prompt

        kwargs = {
            "num_inference_steps": int(request.steps),
            "true_cfg_scale": float(request.true_cfg_scale),
            "guidance_scale": 1.0,
            "num_images_per_prompt": 1,
            "generator": generator,
        }
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        if self.mode == "native" and refs:
            # native 的 VLM 只认识单张图；带参考图时把 [refs, target] 一起编码，
            # 再把 embeddings 交给原生 inpaint 管线。mask 仍在 latent 域。
            images = [*refs, source]
            pe, pm = encode_multimodal_prompt(self.pipeline, images, prompt)
            ne, nm = encode_multimodal_prompt(
                self.pipeline, images, request.negative_prompt)
            kwargs.update(
                prompt_embeds=pe, prompt_embeds_mask=pm,
                negative_prompt_embeds=ne, negative_prompt_embeds_mask=nm,
            )
        else:
            kwargs.update(prompt=prompt, negative_prompt=request.negative_prompt)
        if self.mode == "native":
            kwargs.update(image=source, mask_image=mask, strength=1.0)
        else:
            kwargs["image"] = [*refs, source] if refs else [source]

        with torch.inference_mode():
            output = self.pipeline(**kwargs)
        elapsed = time.perf_counter() - t0
        raw = output.images[0]
        if raw.size != source.size:
            raw = raw.resize(source.size, Image.Resampling.LANCZOS)
        image = composite_masked(source, raw, mask)
        peak_vram = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        return InpaintResult(
            image=image,
            raw_image=raw,
            mode=self.mode,
            mask_composited=mask is not None,
            elapsed_s=elapsed,
            peak_vram_bytes=int(peak_vram),
            peak_reserved_bytes=int(peak_reserved),
            peak_rss_bytes=peak_rss,
            prompt_used=prompt,
        )
