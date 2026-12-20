"""Qwen-Image-Edit-2511 的组件加载（只在真正推理时导入重依赖）。"""

from __future__ import annotations

from .settings import InpaintSettings


def load_pipeline(settings: InpaintSettings, mode: str):
    """按 mode 构造 native / edit 管线；权重全部本地加载。"""
    import torch
    from diffusers import (
        AutoencoderKLQwenImage,
        FlowMatchEulerDiscreteScheduler,
        GGUFQuantizationConfig,
        QwenImageEditInpaintPipeline,
        QwenImageEditPlusPipeline,
        QwenImageTransformer2DModel,
    )
    from transformers import (
        AutoConfig,
        Qwen2_5_VLForConditionalGeneration,
        Qwen2Tokenizer,
        Qwen2VLProcessor,
    )

    print(f"[qwen] 加载 GGUF transformer：{settings.transformer}", flush=True)
    transformer = QwenImageTransformer2DModel.from_single_file(
        str(settings.transformer),
        config=str(settings.official_dir),
        subfolder="transformer",
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16,
    )
    print(f"[qwen] 加载 4-bit 文本编码器：{settings.text_encoder_dir}", flush=True)
    # Transformers 5.x 把视觉塔放在 `model.visual.*`，而旧 checkpoint 的
    # `llm_int8_skip_modules` 只写了 `visual`。skip 匹配从前缀/后缀开始，不会把
    # `model.visual.*` 当成 `visual`，于是视觉塔被错误替换成 4-bit Linear 却没有
    # quant_state，forward 报 "FP4 quantization state not initialized"。
    # 保留旧条目，并显式加入当前模块路径。
    text_config = AutoConfig.from_pretrained(str(settings.text_encoder_dir))
    quant = getattr(text_config, "quantization_config", None)
    if isinstance(quant, dict):
        skips = list(quant.get("llm_int8_skip_modules") or [])
        for name in ("visual", "model.visual"):
            if name not in skips:
                skips.append(name)
        quant["llm_int8_skip_modules"] = skips
    elif quant is not None:
        skips = list(quant.llm_int8_skip_modules or [])
        for name in ("visual", "model.visual"):
            if name not in skips:
                skips.append(name)
        quant.llm_int8_skip_modules = skips
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(settings.text_encoder_dir),
        config=text_config,
        torch_dtype=torch.bfloat16,
    )
    print("[qwen] 加载 VAE / scheduler / tokenizer / processor", flush=True)
    vae = AutoencoderKLQwenImage.from_pretrained(
        str(settings.official_dir), subfolder="vae", torch_dtype=torch.bfloat16)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        str(settings.official_dir), subfolder="scheduler")
    tokenizer = Qwen2Tokenizer.from_pretrained(
        str(settings.official_dir), subfolder="tokenizer")
    processor = Qwen2VLProcessor.from_pretrained(
        str(settings.official_dir), subfolder="processor")
    cls = QwenImageEditInpaintPipeline if mode == "native" else QwenImageEditPlusPipeline
    return cls(
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        processor=processor,
        transformer=transformer,
    )
