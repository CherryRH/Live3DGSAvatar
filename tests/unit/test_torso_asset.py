"""躯干模板资产：环优先网格的三角化 / 柱面 UV / 面与 UV 面一一对应。"""

from __future__ import annotations

import numpy as np

from live3dgsavatar.data.torso_asset import TorsoAsset


def _grid(rings: int = 4, n: int = 6) -> np.ndarray:
    return np.stack([
        np.stack([np.cos(2 * np.pi * i / n), -r * 0.05,
                  np.sin(2 * np.pi * i / n)], axis=-1)
        for r in range(rings + 1) for i in range(n)
    ]).reshape(-1, 3)


def test_from_grid_builds_faces_and_uvs() -> None:
    asset = TorsoAsset.from_grid(_grid(rings=4, n=6), ring_n=6, rings=4)
    assert asset.faces.shape == (4 * 6 * 2, 3)          # 每格两个三角形
    assert asset.uv_faces.shape == asset.faces.shape
    # UV 顶点 = (rings+1)×(n+1)：接缝多复制一列
    assert asset.uvs.shape == ((4 + 1) * (6 + 1), 2)
    assert asset.uvs.min() >= 0.0 and asset.uvs.max() <= 1.0 + 1e-9


def test_uv_faces_match_faces_topology() -> None:
    """`uv_faces` 必须与 `faces` 逐面同形——MeshBinder 用
    `uvs[uv_faces[faces]]` 算 TBN，错位会静默给出错误切空间。"""
    asset = TorsoAsset.from_grid(_grid(rings=3, n=5), ring_n=5, rings=3)
    for f, uf in zip(asset.faces, asset.uv_faces):
        assert len(set(f.tolist())) == 3      # 三角形不退化
        assert len(set(uf.tolist())) == 3
        # UV 三角形在 uv 空间里非退化（同一条边上的两个点不能重合）
        pts = asset.uvs[uf]
        area = abs(np.cross(pts[1] - pts[0], pts[2] - pts[0]))
        assert area > 1e-9


def test_uv_area_covers_unit_square() -> None:
    """柱面参数化应铺满 [0,1]²（360 个格子的总面积≈1）。"""
    asset = TorsoAsset.from_grid(_grid(rings=5, n=8), ring_n=8, rings=5)
    total = 0.0
    for uf in asset.uv_faces:
        p = asset.uvs[uf]
        total += abs(np.cross(p[1] - p[0], p[2] - p[0])) / 2.0
    assert abs(total - 1.0) < 1e-9


def test_save_load_roundtrip(tmp_path) -> None:
    asset = TorsoAsset.from_grid(_grid(), ring_n=6, rings=4, meta={"k": 1})
    path = asset.save(tmp_path / "torso_asset.npz")
    back = TorsoAsset.load(path)
    assert np.allclose(back.verts, asset.verts)
    assert (back.faces == asset.faces).all()
    assert np.allclose(back.uvs, asset.uvs)
    assert back.ring_n == 6 and back.rings == 4
    assert back.meta["k"] == 1


def test_mesh_has_batch_dim() -> None:
    asset = TorsoAsset.from_grid(_grid(), ring_n=6, rings=4)
    mesh = asset.mesh("cpu")
    assert mesh.batch_size == 1
    assert mesh.num_vertices == 30
    assert mesh.faces.shape[0] == asset.faces.shape[0]


def test_rejects_wrong_vertex_count() -> None:
    try:
        TorsoAsset.from_grid(_grid(rings=4, n=6)[:-1], ring_n=6, rings=4)
    except ValueError:
        return
    raise AssertionError("顶点数与 (rings+1)×ring_n 不符时应报错")


def test_load_reports_missing_file(tmp_path) -> None:
    try:
        TorsoAsset.load(tmp_path / "nope.npz")
    except FileNotFoundError as exc:
        assert "prepare_torso_asset" in str(exc)
        return
    raise AssertionError("缺文件应报错并给出生成命令")
