"""多图参考 prompt 编码：把参考图 + target 一起送进 Qwen2.5-VL。

Qwen-Image-Edit 的 native inpaint 管线原本只把 target 送进 VLM；本模块用于
`native + reference`：latent/mask 仍由 native 管线处理，参考图只进入 VLM 的
prompt 条件。模板与 Qwen-Image-Edit-2511 Plus 管线一致。
"""

from __future__ import annotations

import torch

_SYSTEM = (
    "<|im_start|>system\nDescribe the key features of the input image "
    "(color, shape, size, texture, objects, background), then explain how the user's "
    "text instruction should alter or modify the image. Generate a new image that meets "
    "the user's requirements while maintaining consistency with the original input "
    "where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
#: 与 `QwenImageEditPlusPipeline.prompt_template_encode_start_idx` 一致。
_DROP = 64


def multimodal_prompt_text(prompt: str, image_count: int) -> str:
    """构造 Qwen 多图编辑模板；每张图占一个 vision token 段。"""
    labels = "".join(
        f"Picture {i + 1}: <|vision_start|><|image_pad|><|vision_end|>"
        for i in range(image_count)
    )
    return _SYSTEM.format(labels + prompt)


def encode_multimodal_prompt(pipe, images, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 `(prompt_embeds, attention_mask)`；与 Plus 管线丢弃 system token 的方式一致。"""
    processor = pipe.processor
    text_encoder = pipe.text_encoder
    text = multimodal_prompt_text(prompt, len(images))
    inputs = processor(
        text=[text], images=images, padding=True, return_tensors="pt",
    ).to(pipe._execution_device)
    with torch.inference_mode():
        outputs = text_encoder(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            output_hidden_states=True,
        )
    hidden = outputs.hidden_states[-1]
    mask = inputs["attention_mask"].bool()
    selected = hidden[mask]
    lengths = mask.sum(dim=1).tolist()
    split = [part[_DROP:] for part in torch.split(selected, lengths, dim=0)]
    max_len = max(part.size(0) for part in split)
    embeds = torch.stack([
        torch.cat([part, part.new_zeros(max_len - part.size(0), part.size(1))])
        for part in split
    ])
    attn = torch.stack([
        torch.cat([
            torch.ones(part.size(0), dtype=torch.long, device=part.device),
            torch.zeros(max_len - part.size(0), dtype=torch.long, device=part.device),
        ])
        for part in split
    ])
    return embeds, attn
