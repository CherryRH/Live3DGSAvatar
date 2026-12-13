"""训练管线：参数解析、配置解析、数据源与渲染入口的**唯一**实现。

所有"调用方覆盖 > 阶段模板 > YAML > 兜底"的解析都在 `settings.py` 里发生
一次，避免同一个参数在多处出现副本。
"""

from __future__ import annotations

from .settings import (TrainSettings, apply_recipe, build_settings,  # noqa: F401
                       resolve_structure_config, snapshot_structure_config)

__all__ = ["TrainSettings", "build_settings",
           "resolve_structure_config", "snapshot_structure_config",
           "apply_recipe"]
