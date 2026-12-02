"""统一模型训练（一个高斯集，头 + 上半身）。

与 `scripts/train.py` 的分工：那里是**分层**路线（纯头层 / 独立躯干层，各自
一套拓扑与区域掩码，最后 2D 合成或合并成一个 work）；这里是**统一**路线 ——
一开始就在复合拓扑上训一个集合，靠"归属 + 梯度分配"控制谁学什么。

共用的是库（`data/` 数据源与拓扑、`core/` 渲染与绑定、`training/` 目标函数
与训练循环、`pipeline/` 设置与存档报告）；不共用的只有"编排"这一段，因为
两者的取舍确实不同（例如统一模型不能用新视角 spill，也不能整头旋转躯干）。

| 模块 | 作用 | 需要 GPU |
|---|---|---|
| `settings` | 在通用 `TrainSettings` 之上只加"策略"与静态网格 | ❌ |
| `policy` | 归属（哪些行属于躯干）→ 梯度分配（哪些行不许动） | ❌ |
| `pipeline` | 编排：复合拓扑 → 数据源 → 渲染 → 训练 → 收尾 | ✅ |
"""

from __future__ import annotations

from .policy import FaceSplit, StaticPolicy
from .settings import (UnifiedPolicy, UnifiedSettings,
                       build_unified_settings, resolve_static_mesh)

__all__ = [
    "FaceSplit",
    "StaticPolicy",
    "UnifiedPolicy",
    "UnifiedSettings",
    "build_unified_settings",
    "resolve_static_mesh",
]
