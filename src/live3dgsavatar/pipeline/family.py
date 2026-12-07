"""模型家族：把“头模型”和“统一模型”的拓扑/口径固定在一处。

为什么需要它
------------
`train.py`（纯头）和 `train_unified.py`（头 + 躯干）共用大部分训练参数，但
有三件事必须不同，且不应由每个 shell 再写一遍：

- 拓扑：只绑 FLAME，还是 FLAME + 静态躯干；
- mask：只对头负责（surface），还是必须看到衣服（full）；
- 扩展：是否允许 torso/hair。

这些是**架构事实**，不是实验参数。放到 `configs/models.yaml`，入口只声明
家族名；`pipeline.settings` 解析一次，训练/评测/存档都读同一个结果。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
FAMILY_FILE = REPO_ROOT / "configs" / "models.yaml"

_KINDS = ("head", "unified")
_MASKS = ("full", "surface")
_TORSOS = ("none", "static", "free")
_HAIRS = ("none", "optional")


@dataclass(frozen=True)
class ModelFamily:
    """一个模型家族的能力边界。"""

    name: str
    kind: str
    mask: str
    torso: str = "none"
    hair: str = "none"
    head: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"{self.name}: kind 只能是 {_KINDS}，实际 {self.kind!r}")
        if self.mask not in _MASKS:
            raise ValueError(f"{self.name}: mask 只能是 {_MASKS}，实际 {self.mask!r}")
        if self.torso not in _TORSOS:
            raise ValueError(f"{self.name}: torso 只能是 {_TORSOS}，实际 {self.torso!r}")
        if self.hair not in _HAIRS:
            raise ValueError(f"{self.name}: hair 只能是 {_HAIRS}，实际 {self.hair!r}")
        if self.kind == "head" and (self.torso != "none" or self.hair != "none"):
            raise ValueError(f"{self.name}: head 家族不应带 torso/hair 扩展")
        if self.kind == "unified" and self.torso == "none":
            raise ValueError(f"{self.name}: unified 家族必须声明 torso")

    @property
    def head_only(self) -> bool:
        return self.kind == "head"

    @property
    def has_static_torso(self) -> bool:
        return self.torso == "static"

    @property
    def has_hair(self) -> bool:
        return self.hair != "none"


def _parse(name: str, raw: dict) -> ModelFamily:
    if not isinstance(raw, dict):
        raise ValueError(f"models.yaml 的 families.{name} 必须是 mapping")
    return ModelFamily(
        name=name,
        kind=str(raw.get("kind", "head")),
        mask=str(raw.get("mask", "surface")),
        torso=str(raw.get("torso", "none")),
        hair=str(raw.get("hair", "none")),
        head=(str(raw["head"]) if raw.get("head") else None),
    )


def load_families(path: Path | str | None = None) -> dict[str, ModelFamily]:
    """读取并校验全部家族；缺文件/空文件都明确报错。"""
    path = Path(path) if path is not None else FAMILY_FILE
    if not path.is_file():
        raise FileNotFoundError(f"缺少模型家族配置：{path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    block = raw.get("families")
    if not isinstance(block, dict) or not block:
        raise ValueError(f"{path} 缺少非空的 families 块")
    return {name: _parse(name, data) for name, data in block.items()}


def get_family(name: str, path: Path | str | None = None) -> ModelFamily:
    families = load_families(path)
    try:
        return families[name]
    except KeyError:
        raise SystemExit(
            f"[error] 未知模型家族：{name!r}；可选：{', '.join(sorted(families))}"
        ) from None


def family_for_recipe(recipe: str | None) -> ModelFamily:
    """配方名即家族名；缺省为 base（纯头基准）。"""
    return get_family(recipe or "base")
