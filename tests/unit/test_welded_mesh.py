"""头+肩胸焊接网格：ring0 必须与当前头环**逐位一致**（没有第二条开放边）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from live3dgsavatar.data.welded_mesh import WeldedMesh, load


def _asset() -> WeldedMesh:
    ring = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    torso = torch.tensor([[0.5, -1.0, 0.0], [1.5, -1.0, 0.0], [0.5, 0.0, 0.0]])
    verts = torch.cat([ring, torso], 0)
    faces = torch.tensor([[0, 1, 4], [1, 5, 4], [1, 2, 5],
                          [2, 3, 5], [2, 0, 3], [0, 4, 3]])
    uvs = torch.zeros(6, 2)
    uv_faces = faces.clone()
    return WeldedMesh(verts=verts, faces=faces, uvs=uvs, uv_faces=uv_faces,
                      head_ring=[0, 1, 2], n_head=3, torso_ring_count=3,
                      torso_rings=1, band_rings=1, meta={})


def test_build_frame_welds_ring_exactly() -> None:
    asset = _asset()
    head = torch.tensor([[0.1, 0.2, 0.3], [1.1, 0.2, 0.3], [0.1, 1.2, 0.3]])
    out = asset.build_frame(head)
    assert out.shape == (6, 3)
    ring = torch.tensor(asset.head_ring)
    assert torch.equal(out[ring], head[ring])          # 逐位共享，不是近似
    # 躯干新顶点 = 刚体平移 + 颈根残差；band=1 时 ring1 完全跟随头环
    assert torch.allclose(out[3:], asset.verts[3:] + (head[0] - asset.verts[0]),
                          atol=1e-5)


def test_build_frame_rejects_short_head() -> None:
    asset = _asset()
    try:
        asset.build_frame(torch.zeros(2, 3))
    except ValueError as exc:
        assert "少于" in str(exc)
    else:                                              # pragma: no cover
        raise AssertionError("头顶点不足应当报错")


def test_load_roundtrip(tmp_path: Path) -> None:
    asset = _asset()
    path = tmp_path / "welded.npz"
    np.savez(path, verts=asset.verts.numpy(), faces=asset.faces.numpy(),
             uvs=asset.uvs.numpy(), uv_faces=asset.uv_faces.numpy(),
             head_ring=np.asarray(asset.head_ring),
             n_head=asset.n_head, torso_ring_count=asset.torso_ring_count,
             torso_rings=asset.torso_rings, band_rings=asset.band_rings)
    got = load(path)
    assert got.head_ring == asset.head_ring
    assert got.n_head == asset.n_head
    assert torch.equal(got.faces, asset.faces)


def test_real_asset_has_no_neck_boundary() -> None:
    """如果有本地焊接资产：颈根环不能留下单面边（说明真的焊上了）。"""
    path = Path("data/shoulder_mesh/flame2023_welded.npz")
    if not path.is_file():
        return
    asset = load(path)
    from collections import Counter
    c = Counter()
    for f in asset.faces.tolist():
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            c[tuple(sorted((a, b)))] += 1
    ring = asset.head_ring
    n = len(ring)
    neck = {tuple(sorted((ring[i], ring[(i + 1) % n]))) for i in range(n)}
    assert all(c[e] == 2 for e in neck), "颈根环仍有未焊接的边"
