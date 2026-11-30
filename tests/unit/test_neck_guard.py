"""颈根边界：center-only offset 只抬/压颈环中心带，两侧保持原边界。"""

from __future__ import annotations

import torch

from live3dgsavatar.core.neck_guard import neck_edge_boundary


def _ring() -> torch.Tensor:
    # 环投影：x 2..18，y 10..15（图像坐标）
    pts = torch.tensor([[2.0, 10.0], [18.0, 10.0],
                        [2.0, 15.0], [18.0, 15.0]])
    return pts[None]


def test_center_only_offset_keeps_sides() -> None:
    uv = _ring()
    full = neck_edge_boundary(uv, 20, 20, offset_px=-5, window_px=1)[0]
    center = neck_edge_boundary(
        uv, 20, 20, offset_px=-5, window_px=1, center_frac=0.5)[0]
    assert float(full[2]) == 10.0           # 环覆盖列：15 - 5
    assert float(full[0]) == 5.0            # 旧行为：侧列 fallback 也 -5
    assert float(center[10]) == 5.0         # 中心仍生效
    assert float(center[0]) == 10.0         # 侧列不再被抬
    assert float(center[19]) == 15.0  # 覆盖列只保留原边界，不加 offset
