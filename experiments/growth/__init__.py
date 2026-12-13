"""生长路线：纯头模型 + 从颈根环长出来的躯干（自由高斯）。

入口是 `growth.pipeline.run`（`scripts/train_growth.py`）。设计说明见
`docs/GROWTH.md`。
"""

from live3dgsavatar.growth.pipeline import run  # noqa: F401
from live3dgsavatar.growth.ring import (GrownSurface, build_surface,  # noqa: F401
                                        boundary_loops, neck_ring)
from live3dgsavatar.growth.residual import head_residual_parents  # noqa: F401
from live3dgsavatar.growth.settings import (GrowthSettings,  # noqa: F401
                                            build_growth_settings)

__all__ = ["run", "GrowthSettings", "build_growth_settings", "GrownSurface",
           "build_surface", "boundary_loops", "neck_ring",
           "head_residual_parents"]
