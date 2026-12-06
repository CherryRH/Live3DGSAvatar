"""训练管线：参数解析、配置解析、数据源与渲染入口的**唯一**实现。

`scripts/train.py` 只保留命令行薄壳；所有"命令行 > 环境变量 > YAML > 兜底"
的解析都在 `settings.py` 里发生一次，避免同一个参数在脚本里出现多份副本。
"""

from __future__ import annotations

from .family import ModelFamily, family_for_recipe, get_family, load_families  # noqa: F401
from .settings import (TrainSettings, apply_recipe, build_settings,  # noqa: F401
                       load_recipe, resolve_structure_config,
                       snapshot_structure_config)

__all__ = ["TrainSettings", "build_settings",
           "resolve_structure_config", "snapshot_structure_config",
           "load_recipe", "apply_recipe",
           "ModelFamily", "family_for_recipe", "get_family", "load_families"]
