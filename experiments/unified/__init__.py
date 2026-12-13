"""统一模型训练（一个高斯集，头 + 静态躯干）。

`scripts/train.py` 只训练纯头家族（rgb/base/avatar）；本包在复合拓扑上训练
一个集合，靠"绑定归属 + 梯度分配"控制头/躯干各学什么。两者共用数据、渲染、
训练循环和参数解析，只在编排与拓扑上分开。

| 模块 | 作用 | 需要 GPU |
|---|---|---|
| `settings` | 在通用 `TrainSettings` 之上只加"策略"与静态网格 | ❌ |
| `policy` | 归属（哪些行属于躯干）→ 梯度分配（哪些行不许动） | ❌ |
| `pipeline` | 编排：复合拓扑 → 数据源 → 渲染 → 训练 → 收尾 | ✅ |
"""

from __future__ import annotations

from .policy import FaceSplit, StaticPolicy
from .settings import (HairSettings, UnifiedMechanisms, UnifiedPolicy,
                       UnifiedSettings, build_unified_settings,
                       resolve_static_mesh)

__all__ = [
    "FaceSplit",
    "StaticPolicy",
    "HairSettings",
    "UnifiedMechanisms",
    "UnifiedPolicy",
    "UnifiedSettings",
    "build_unified_settings",
    "resolve_static_mesh",
]
