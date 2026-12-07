"""躯干拟合：每环参数是否按轮廓生成，且保持拓扑/环数。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from live3dgsavatar.data.region_masks import RegionMasks
from live3dgsavatar.data.torso_asset import TorsoAsset
from live3dgsavatar.data.torso_fit import TorsoFitSettings, fit_torso_asset


class _Cfg:
    def __init__(self, data: dict) -> None:
        self.data = data

    def get(self, key: str, default=None):
        cur = self.data
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def _tube(rings: int = 2, n: int = 8) -> TorsoAsset:
    verts = []
    for r in range(rings + 1):
        radius = 0.05 if r == 0 else 0.10
        y = -0.10 * r
        for i in range(n):
            ang = 2.0 * np.pi * i / n
            verts.append([radius * np.cos(ang), y, radius * np.sin(ang)])
    return TorsoAsset.from_grid(np.asarray(verts, np.float32), ring_n=n,
                                rings=rings, meta={"k": 1})


def _dataset(tmp_path: Path, frames: int = 8) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    (data / "images").mkdir()
    h = w = 128
    for i in range(frames):
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[30:120, 54:75] = [255, 255, 255, 255]
        Image.fromarray(rgba).save(data / "images" / f"{i:05d}.png")
    K = np.array([[100.0, 0.0, 64.0], [0.0, 100.0, 64.0],
                  [0.0, 0.0, 1.0]], np.float32)
    w2v = np.eye(4, dtype=np.float32)
    w2v[2, 3] = 1.0  # 相机在 z=+1 看原点
    np.savez(data / "render_inputs.npz", mesh=np.zeros((frames, 4, 3), np.float32),
             names=np.asarray([f"{i:05d}" for i in range(frames)]),
             K=K, w2v=w2v, width=np.int64(w), height=np.int64(h))
    RegionMasks.from_rows(np.zeros((frames, w), np.float32),
                          valid=np.ones(frames, bool)).save(data / "region_masks.npz")
    return data


def test_fit_settings_read_nested_config() -> None:
    cfg = _Cfg({"torso": {"fit": {"enabled": True, "frames": 12,
                                  "mode": "component", "max_scale": 1.2,
                                  "asymmetric": True, "centerline": "template",
                                  "blend_rings": 3, "blend_shape_rings": 2}}})
    s = TorsoFitSettings.from_config(cfg)
    assert s.enabled is True and s.frames == 12
    assert s.mode == "component" and s.max_scale == pytest.approx(1.2)
    assert s.asymmetric is True and s.centerline == "template"
    assert (s.blend_rings, s.blend_shape_rings) == (3, 2)
    with pytest.raises(ValueError, match="mode"):
        TorsoFitSettings.from_config(
            _Cfg({"torso": {"fit": {"mode": "bad"}}}))


def test_fit_uses_silhouette_per_ring_and_keeps_topology(tmp_path: Path) -> None:
    data = _dataset(tmp_path)
    asset = _tube()
    cfg = _Cfg({"torso": {"fit": {"enabled": True, "frames": 8,
                                  "min_frames": 1, "smooth": 0.0,
                                  "mode": "full", "min_scale": 0.5,
                                  "max_scale": 1.5}}})
    fitted, report = fit_torso_asset(asset, data, cfg)
    assert report["enabled"] is True
    assert report["frames_used"] == 8
    assert report["coverage"][1] == 8
    # 模板 ring1 半径 100 mm；轮廓半宽约 10.5 px → 105 mm
    assert 90.0 <= report["half_width_mm"][1] <= 115.0
    # 后背深度必须是正数。旧实现用 min() 把最靠前的负值夹成 0.1 mm，
    # 整根管子没有后表面；这个断言防止回归。
    assert report["back_depth_mm"][1] > 1.0
    assert abs(report["center_z_mm"][1] - report["center_z_mm"][0]) < 5.0
    assert fitted.ring_n == asset.ring_n and fitted.rings == asset.rings
    assert fitted.faces.shape == asset.faces.shape
    ring1 = fitted.verts[1 * asset.ring_n:2 * asset.ring_n]
    assert np.allclose(ring1[:, 1], asset.verts[asset.ring_n:2 * asset.ring_n, 1])
