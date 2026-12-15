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

from .settings import REPO_ROOT, apply_recipe

__all__ = ["STAGE_FILES", "STAGE_NAMES", "apply_stage", "load_stage",
           "stage_path"]

#: 阶段 → 模板文件（相对仓库根）。
STAGE_FILES: dict[str, str] = {
    "fit": "configs/fit_template.yaml",
    "repair": "configs/repair_template.yaml",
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


#: 阶段模板必须完整覆盖这些键（内核不再有第二套默认值可用）。
_REQUIRED = {
    "fit": ("structure", "iterations", "batch_size", "blend_start", "scene_extent",
            "test_ratio", "mask_weight", "mask", "split", "selection",
            "eval_every", "eval_frames", "patience", "min_delta",
            "save_every", "prefetch_workers", "max_frames", "ssim_weight",
            "lpips_weight", "lpips_from", "alpha_weight", "novel_view",
            "geometry", "init", "xyz_lr", "merge_tex", "repair_schedule"),
    "repair": ("iterations", "batch_size", "blend_start", "scene_extent",
               "test_ratio", "mask_weight", "mask", "split", "selection",
               "eval_every", "eval_frames", "patience", "min_delta",
               "save_every", "prefetch_workers", "max_frames", "ssim_weight",
               "lpips_weight", "lpips_from", "alpha_weight", "novel_view",
               "geometry", "repair_schedule", "repair", "densify", "xyz_lr",
               "merge_tex"),
}


def _validate(stage: str, recipe: dict) -> None:
    if stage != "fit" and "structure" in recipe:
        raise SystemExit(
            "[error] 只有 fit 模板可以声明 structure；"
            "repair 必须从 fit 继承结构，不允许自行初始化")
    missing = [key for key in _REQUIRED.get(stage, ()) if key not in recipe]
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
