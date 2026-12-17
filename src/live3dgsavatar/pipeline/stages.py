"""阶段参数模板：`configs/fit_template.yaml`、`configs/repair_template.yaml`。

每个文件是该阶段的**完整默认值**；变体（例如"rgb 效果"）由用户复制后通过
`--config` 传入覆盖。`fit` 是第一个阶段，模板同时携带 `structure`，用于第一次
自动初始化 avatar；`repair` 继承 fit 的结构，不能自行初始化。

```text
configs/<stage>_template.yaml < 用户 --config 文件
```

`configs/train.yaml` 保留给 unified/growth 的旧入口，不再参与头层训练。
"""

from __future__ import annotations

from pathlib import Path

from .settings import (REPO_ROOT, _RECIPE_BLOCKS, _RECIPE_TO_CFG,
                       apply_recipe)

__all__ = ["STAGE_FILES", "STAGE_NAMES", "apply_stage", "load_stage",
           "stage_path"]

#: 阶段 → 模板文件（相对仓库根）。
STAGE_FILES: dict[str, str] = {
    "fit": "configs/fit_template.yaml",
    "repair": "configs/repair_template.yaml",
    "sample": "configs/sample_template.yaml",
}
STAGE_NAMES = tuple(STAGE_FILES)


def stage_path(stage: str) -> Path:
    if stage not in STAGE_FILES:
        raise SystemExit(
            f"[error] 未知阶段 {stage!r}；可选 {list(STAGE_NAMES)}")
    return Path(REPO_ROOT) / STAGE_FILES[stage]


def load_stage(stage: str) -> dict:
    """读取某阶段的默认参数（mapping）。"""
    import yaml

    path = stage_path(stage)
    if not path.is_file():
        raise SystemExit(f"[error] 找不到阶段模板：{path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise SystemExit(f"[error] 阶段模板必须是 mapping：{path}")
    return raw


#: 阶段模板必须完整覆盖这些路径（内核不再有第二套默认值可用）。
#: 叶子路径来自登记表；块路径额外列在下面。fit 不包含 repair 专用的
#: densify / 修复图生成参数；repair 不包含 fit 的 structure / init。
_REPAIR_ONLY = tuple(
    path for path in _RECIPE_TO_CFG
    if path.startswith("training.densify.")
    or (path.startswith("supervision.repair.")
        and path != "supervision.repair.schedule"))
_SAMPLE_ONLY = tuple(
    path for path in _RECIPE_TO_CFG if path.startswith("sample."))
_FIT_LEAVES = tuple(
    path for path in _RECIPE_TO_CFG
    if path not in _REPAIR_ONLY and path not in _SAMPLE_ONLY)
_REPAIR_LEAVES = tuple(
    path for path in _RECIPE_TO_CFG
    if not path.startswith("init.") and path not in _SAMPLE_ONLY)
_REQUIRED = {
    "fit": ("structure",) + _FIT_LEAVES + tuple(
        path for path in _RECIPE_BLOCKS if path != "training.densify"),
    "repair": _REPAIR_LEAVES + tuple(
        path for path in _RECIPE_BLOCKS if path != "init"),
    "sample": (
        "sample.seed", "sample.visibility_frames", "sample.color_modes",
        "sample.uv_neighbors", "sample.min_opacity",
    ),
}


def _missing_paths(recipe: dict, paths) -> list[str]:
    """按点路径检查键是否存在（块缺键留给 build_settings 再兜一层）。"""
    missing = []
    for path in paths:
        node = recipe
        ok = True
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                ok = False
                break
            node = node[part]
        if not ok:
            missing.append(path)
    return missing


def _validate(stage: str, recipe: dict) -> None:
    if stage != "fit" and "structure" in recipe:
        raise SystemExit(
            "[error] 只有 fit 模板可以声明 structure；"
            "repair 必须从 fit 继承结构，不允许自行初始化")
    missing = _missing_paths(recipe, _REQUIRED.get(stage, ()))
    if missing:
        raise SystemExit(
            f"[error] 阶段模板 {stage}.yaml 缺少键：{missing}\n"
            "        阶段模板必须是完整默认值（不要依赖 config/ 兜底）")


def apply_stage(cfg, stage: str, instance: dict | None = None) -> None:
    """把阶段模板（+ 可选的实例覆盖）合并进 `cfg`。

    Args:
        cfg: `load_config()` 的结果（就地修改）
        stage: `fit` / `repair`
        instance: 实例覆盖（键与模板相同；`None` = 只用模板）
    """
    recipe = load_stage(stage)
    _validate(stage, recipe)
    if instance and stage != "fit" and "structure" in instance:
        raise SystemExit(
            "[error] 只有 fit 阶段可以声明/覆盖 structure；"
            "repair 继承同 avatar 的 fit 结构")
    apply_recipe(cfg, recipe)
    if instance:
        apply_recipe(cfg, dict(instance))
