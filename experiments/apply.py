"""experiments 自己的配方加载与键映射（与内核解耦）。

内核的 `apply_recipe` 只认识头层参数；unified/growth 的专属键
（`family/unified/growth/torso_*/free_static_geometry/init_suffix`）不再由内核
`_RECIPE_META` 容忍，而是在这里落 cfg。
"""

from __future__ import annotations

from pathlib import Path

from live3dgsavatar.config import repo_root
from live3dgsavatar.pipeline.settings import _RECIPE_TO_CFG, apply_recipe

#: 只属于 experiments 的键 → cfg 路径。
_EXTRA = {
    "family": "train.family",
    "unified": "train.pipeline.unified",
    "growth": "train.pipeline.growth",
    "free_static_geometry": "train.pipeline.free_static_geometry",
    "init_suffix": "train.pipeline.init_suffix",
    "torso_work": "train.pipeline.torso_work",
    "torso_rings": "train.pipeline.torso_rings",
    "torso_tex": "train.pipeline.torso_tex",
    "torso_fit": "train.pipeline.torso_fit",
}


def load_recipe(name: str) -> dict:
    """读 `experiments/configs/train_<name>.yaml`。"""
    import yaml

    path = repo_root() / "experiments" / "configs" / f"train_{name}.yaml"
    if not path.is_file():
        raise SystemExit(f"[error] 找不到实验配方：{path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def apply_recipe(cfg, recipe: dict) -> None:
    """内核认识的键交给内核；experiments 专属键在这里落 cfg。"""
    shared = {k: v for k, v in recipe.items() if k in _RECIPE_TO_CFG}
    extra = {k: v for k, v in recipe.items() if k in _EXTRA and v is not None}
    if shared:
        from live3dgsavatar.pipeline.settings import apply_recipe as kernel_apply
        kernel_apply(cfg, shared)
    for key, value in extra.items():
        cfg.set(_EXTRA[key], value)
