"""躯干骨骼：层级、权重归一化与颈/胸/腰的分配。"""

from __future__ import annotations

import numpy as np

from live3dgsavatar.data.torso_asset import TorsoAsset
from live3dgsavatar.data.torso_rig import TorsoRig


def _asset(rings: int = 8, n: int = 6) -> TorsoAsset:
    verts = []
    for r in range(rings + 1):
        y = -0.1 * r
        for i in range(n):
            a = 2.0 * np.pi * i / n
            verts.append([0.1 * np.cos(a), y, 0.1 * np.sin(a)])
    return TorsoAsset.from_grid(np.asarray(verts, np.float32), ring_n=n,
                                rings=rings, meta={"neck_ring_indices": list(range(n))})


def test_rig_hierarchy_and_weights() -> None:
    rig = TorsoRig.from_asset(_asset())
    assert rig.names == ["spine", "chest", "neck"]
    assert list(rig.parents) == [-1, 0, 1]
    assert rig.weights.shape == (9 * 6, 3)
    assert np.allclose(rig.weights.sum(axis=1), 1.0, atol=1e-5)
    # 顶部颈环应有更高的 neck 权重；底部应更高 spine。
    n = 6
    assert rig.weights[0, 2] > rig.weights[0, 0]
    assert rig.weights[-1, 0] >= rig.weights[-1, 2]


def test_rig_roundtrip(tmp_path) -> None:
    rig = TorsoRig.from_asset(_asset())
    path = rig.save(tmp_path / "torso_rig.npz")
    back = TorsoRig.load(path)
    assert back.names == rig.names
    assert np.allclose(back.weights, rig.weights)
