"""轮廓尖刺指标：结构元开运算抓窄凸起，实心门控忽略半透明。"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from live3dgsavatar.core.silhouette import silhouette_spike_pct  # noqa: E402


def _rect() -> torch.Tensor:
    alpha = torch.zeros(1, 1, 64, 64)
    alpha[..., 16:48, 20:44] = 1.0
    return alpha


def test_clean_rectangle_has_no_spike() -> None:
    alpha = _rect()
    assert float(silhouette_spike_pct(alpha, radius=4).mean()) < 1e-3


def test_narrow_solid_spike_is_detected_and_gets_gradient() -> None:
    alpha = _rect()
    alpha[..., 8:16, 31] = 1.0                     # 1px 宽、8px 长的实心凸起
    alpha.requires_grad_(True)
    spike = silhouette_spike_pct(alpha, radius=4)
    assert float(spike.detach()) > 0.05
    spike.sum().backward()
    assert alpha.grad is not None
    assert float(alpha.grad[..., 8:16, 31].abs().sum()) > 0


def test_translucent_spike_is_left_to_spill() -> None:
    alpha = _rect()
    alpha[..., 8:16, 31] = 0.5
    assert float(silhouette_spike_pct(alpha, radius=4)) < 1e-3


def test_region_mask_excludes_protected_features() -> None:
    alpha = _rect()
    alpha[..., 8:16, 31] = 1.0
    region = torch.zeros_like(alpha)
    assert float(silhouette_spike_pct(alpha, radius=4, region=region)) == 0.0
    region[..., 8:16, 31] = 1.0
    assert float(silhouette_spike_pct(alpha, radius=4, region=region)) > 0.05
