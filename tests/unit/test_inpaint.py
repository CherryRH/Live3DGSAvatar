"""Qwen 补全的纯 CPU 逻辑：mask 合成、mode 选择、配置默认值。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from live3dgsavatar.inpaint.mask import composite_masked, load_binary_mask
from live3dgsavatar.inpaint.qwen import effective_prompt, resolve_mode
from live3dgsavatar.inpaint.settings import InpaintSettings


def test_composite_preserves_every_pixel_outside_mask() -> None:
    source = Image.fromarray(np.full((8, 8, 3), 10, np.uint8), mode="RGB")
    generated = Image.fromarray(np.full((8, 8, 3), 240, np.uint8), mode="RGB")
    mask_arr = np.zeros((8, 8), np.uint8)
    mask_arr[2:5, 3:7] = 255
    mask = Image.fromarray(mask_arr, mode="L")
    out = composite_masked(source, generated, mask)
    arr = np.asarray(out)
    assert arr.shape == (8, 8, 3)
    assert np.all(arr[mask_arr == 0] == 10)
    assert np.all(arr[mask_arr == 255] == 240)


def test_composite_does_not_accept_wrong_mask_size() -> None:
    source = Image.new("RGB", (8, 8))
    generated = Image.new("RGB", (8, 8))
    mask = Image.new("L", (4, 4))
    with pytest.raises(ValueError, match="mask 尺寸"):
        composite_masked(source, generated, mask)


def test_mask_is_binarised_and_requires_source_size(tmp_path: Path) -> None:
    path = tmp_path / "mask.png"
    Image.fromarray(np.array([[0, 127, 128, 255]], np.uint8), mode="L").save(path)
    mask = load_binary_mask(path, (4, 1))
    assert mask.getpixel((0, 0)) == 0
    assert mask.getpixel((1, 0)) == 0
    assert mask.getpixel((2, 0)) == 255
    assert mask.getpixel((3, 0)) == 255
    with pytest.raises(ValueError, match="mask 尺寸"):
        load_binary_mask(path, (3, 1))


def test_mode_auto_prefers_native_with_mask_and_edit_without_mask() -> None:
    assert resolve_mode("auto", has_mask=True, references=0) == "native"
    assert resolve_mode("auto", has_mask=True, references=2) == "native"
    assert resolve_mode("auto", has_mask=False, references=1) == "edit"


def test_native_accepts_references_and_requires_mask() -> None:
    assert resolve_mode("native", has_mask=True, references=1) == "native"
    with pytest.raises(ValueError, match="必须提供 --mask"):
        resolve_mode("native", has_mask=False, references=0)


def test_auto_requires_mask_or_reference() -> None:
    with pytest.raises(ValueError, match="既没有 mask 也没有参考图"):
        resolve_mode("auto", has_mask=False, references=0)


def test_inpaint_defaults_come_from_system_yaml() -> None:
    from live3dgsavatar.config import load_config

    settings = InpaintSettings.from_config(load_config())
    assert settings.model_dir.name == "qwen-image-edit-2511"
    assert settings.transformer.name == "qwen-image-edit-2511-Q4_K_M.gguf"
    assert settings.offload and settings.vae_tiling
    assert settings.prompt.strip()


def test_missing_inpaint_key_is_named() -> None:
    with pytest.raises(ValueError, match="inpaint.*official_dir"):
        InpaintSettings.from_config({"inpaint": {"model_dir": "models/x"}})


def test_edit_prompt_names_the_target_after_references() -> None:
    prompt = effective_prompt("fill the back of the head", reference_count=2)
    assert prompt.startswith("Picture 3 is the target image")
    assert "Pictures 1-2" in prompt
    assert effective_prompt("fill", reference_count=0) == "fill"


def test_multimodal_prompt_labels_each_picture() -> None:
    from live3dgsavatar.inpaint.prompting import multimodal_prompt_text

    text = multimodal_prompt_text("fill the back of the head", image_count=3)
    assert text.count("<|image_pad|>") == 3
    for i in range(1, 4):
        assert f"Picture {i}:" in text
    assert "fill the back of the head" in text
