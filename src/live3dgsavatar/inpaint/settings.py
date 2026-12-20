"""Qwen-Image-Edit-2511 部署参数；默认值唯一来源是 configs/system.yaml::inpaint。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


def _under(base: Path, value: Any) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else base / path


def _required(block: dict, key: str) -> Any:
    if key not in block:
        raise ValueError(f"configs/system.yaml::inpaint 缺少 {key}")
    return block[key]


@dataclass(frozen=True)
class InpaintSettings:
    """模型位置与默认生成参数。"""

    model_dir: Path
    official_dir: Path
    transformer: Path
    text_encoder_dir: Path
    offload: bool
    vae_tiling: bool
    steps: int
    true_cfg_scale: float
    seed: int
    prompt: str
    negative_prompt: str

    @classmethod
    def from_config(cls, cfg: Any, *, model_dir: Path | None = None) -> "InpaintSettings":
        """从已合并的 `load_config()` 读取；模型目录可用 CLI 覆盖。"""
        block = cfg.get("inpaint") or {}
        if not isinstance(block, dict):
            raise ValueError("configs/system.yaml::inpaint 必须是映射")
        configured_dir = block.get("model_dir")
        if model_dir is None:
            if not configured_dir:
                raise ValueError(
                    "缺少 inpaint.model_dir；在 configs/system.yaml 设置或传 --model-dir")
            resolved_dir = Path(str(configured_dir)).expanduser().resolve()
        else:
            resolved_dir = Path(model_dir).expanduser().resolve()
        return cls(
            model_dir=resolved_dir,
            official_dir=_under(resolved_dir, _required(block, "official_dir")),
            transformer=_under(resolved_dir, _required(block, "transformer")),
            text_encoder_dir=_under(resolved_dir, _required(block, "text_encoder_dir")),
            offload=bool(_required(block, "offload")),
            vae_tiling=bool(_required(block, "vae_tiling")),
            steps=int(_required(block, "steps")),
            true_cfg_scale=float(_required(block, "true_cfg_scale")),
            seed=int(_required(block, "seed")),
            prompt=str(_required(block, "prompt")),
            negative_prompt=str(_required(block, "negative_prompt")),
        )

    def with_overrides(self, **kwargs: Any) -> "InpaintSettings":
        """返回替换了非 None 字段的新设置（CLI 用）。"""
        fields = {
            name: value for name, value in kwargs.items()
            if name in self.__dataclass_fields__ and value is not None
        }
        return replace(self, **fields) if fields else self

    def validate(self) -> None:
        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"inpaint 模型目录不存在：{self.model_dir}\n"
                "  先按 docs/INPAINT.md 下载权重，或用 --model-dir 指定")
        required = {
            "GGUF transformer": self.transformer,
            "transformer config": self.official_dir / "transformer" / "config.json",
            "VAE": self.official_dir / "vae" / "diffusion_pytorch_model.safetensors",
            "scheduler": self.official_dir / "scheduler" / "scheduler_config.json",
            "tokenizer": self.official_dir / "tokenizer" / "tokenizer_config.json",
            "processor": self.official_dir / "processor" / "preprocessor_config.json",
            "text encoder": self.text_encoder_dir / "model.safetensors",
        }
        missing = [f"{name}: {path}" for name, path in required.items()
                   if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "inpaint 权重不完整：\n  " + "\n  ".join(missing)
                + "\n  按 docs/INPAINT.md 重新下载；不要用半下载的 .incomplete 文件")
        if self.steps <= 0:
            raise ValueError(f"inpaint.steps 必须 > 0，实际 {self.steps}")
        if self.true_cfg_scale < 0:
            raise ValueError(f"inpaint.true_cfg_scale 必须 >= 0，实际 {self.true_cfg_scale}")
        if not self.prompt.strip():
            raise ValueError("inpaint.prompt 不能为空（或在命令行给 --prompt）")
