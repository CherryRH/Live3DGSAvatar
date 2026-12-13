"""阶段参数模板：`configs/stages/{init,fit,repair}.yaml`。

设计意图（2026-12-13）：参数模板**按阶段**组织，最多三份，每份都是该阶段的
**完整默认值**——不再有 `configs/train.yaml` 那种"全局模板 + 配方叠加"的第二层。
变体（例如"rgb 效果"）是**实例覆盖**，不是新的模板：

```text
代码兜底 < configs/stages/<stage>.yaml < 实例 yaml（--config）< 命令行开关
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
    "init": "configs/stages/init.yaml",
    "fit": "configs/stages/fit.yaml",
    "repair": "configs/stages/repair.yaml",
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


def apply_stage(cfg, stage: str, instance: dict | None = None) -> None:
    """把阶段模板（+ 可选的实例覆盖）合并进 `cfg`。

    Args:
        cfg: `load_config()` 的结果（就地修改）
        stage: `init` / `fit` / `repair`
        instance: 实例覆盖（键与模板相同；`None` = 只用模板）
    """
    apply_recipe(cfg, load_stage(stage))
    if instance:
        apply_recipe(cfg, dict(instance))
