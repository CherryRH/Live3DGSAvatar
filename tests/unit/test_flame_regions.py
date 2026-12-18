"""FLAME 语义区域分区：官方 masks → 无重叠的顶点/面/UV 资产。"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from live3dgsavatar.config import repo_root
from live3dgsavatar.data import flame_regions, flame_topology

FLAME_DIR = repo_root() / "data" / "FLAME2023"


def _has_flame_assets() -> bool:
    geom = FLAME_DIR / "flame2023.pkl"
    return (geom.is_file()
            and (FLAME_DIR / "flame_uv.npz").is_file()
            and (FLAME_DIR / "FLAME_masks.pkl").is_file())


pytestmark = pytest.mark.skipif(
    not _has_flame_assets(),
    reason="缺少 FLAME 模板、flame_uv.npz 或官方 FLAME_masks.pkl",
)


def _region_id(table, name: str) -> int:
    return table.names.index(name)


def _group_id(table, name: str) -> int:
    return table.group_names.index(name)


def test_partition_covers_every_vertex_face_and_uv() -> None:
    table = flame_regions.build(FLAME_DIR)
    assert table.names == flame_regions.REGION_NAMES
    assert table.groups == flame_regions.REGION_GROUPS
    assert table.vertex_region.ndim == 1
    assert table.face_region.ndim == 1
    assert table.uv_face_region.shape == table.face_region.shape
    assert table.face_purity.shape == table.face_region.shape
    assert table.uv_vertex_region.ndim == 1
    for arr in (table.vertex_region, table.face_region,
                table.uv_vertex_region, table.uv_face_region):
        assert arr.size
        assert 0 <= int(arr.min()) and int(arr.max()) < len(table.names)
    assert 1 <= int(table.face_purity.min()) <= 3
    assert 1 <= int(table.face_purity.max()) <= 3
    # 官方 mask 漏掉的内部区域也被补齐，没有未知顶点。
    for name in table.names:
        assert bool((table.vertex_region == _region_id(table, name)).any()), name


def test_scalp_split_and_groups() -> None:
    table = flame_regions.build(FLAME_DIR)
    vertices, _ = flame_topology.load_template(FLAME_DIR)
    scalp = np.isin(table.vertex_region, [
        _region_id(table, "scalp_top"),
        _region_id(table, "scalp_back"),
        _region_id(table, "scalp_side"),
    ])
    assert bool(scalp.any())
    assert bool((table.vertex_region[scalp] ==
                 _region_id(table, "scalp_top")).any())
    assert bool((table.vertex_region[scalp] ==
                 _region_id(table, "scalp_back")).any())
    # scalp 三个子区都属于同一个粗粒度组；采样按组投票才不会把后脑交给皮肤。
    scalp_group = _group_id(table, "scalp")
    assert bool((table.face_groups() == scalp_group).any())
    assert bool((table.uv_face_groups() == scalp_group).any())
    assert bool((table.vertex_groups()[scalp] == scalp_group).all())
    # 几何派生切分：头顶区都在高处，后脑区都在后侧。
    top = table.vertex_region == _region_id(table, "scalp_top")
    back = table.vertex_region == _region_id(table, "scalp_back")
    n_base = len(vertices)
    assert float(vertices[top[:n_base]].mean(axis=0)[1]) > 0.06
    assert float(vertices[back[:n_base]].mean(axis=0)[2]) < -0.06


def test_left_right_and_teeth_land_on_expected_sides() -> None:
    table = flame_regions.build(FLAME_DIR)
    vertices, _ = flame_topology.load_template(FLAME_DIR)
    n_base = len(vertices)
    for name, sign in (("left_ear", 1.0), ("right_ear", -1.0),
                       ("left_eyeball", 1.0), ("right_eyeball", -1.0)):
        mask = table.vertex_region[:n_base] == _region_id(table, name)
        assert bool(mask.any())
        assert sign * float(vertices[mask, 0].mean()) > 0.0
    teeth = _region_id(table, "teeth")
    assert not bool((table.vertex_region[:n_base] == teeth).any())
    assert bool((table.vertex_region[n_base:] == teeth).all())
    assert int((table.face_region == teeth).sum()) > 0


def test_load_writes_asset_and_can_reuse_it_without_source_masks(tmp_path) -> None:
    for name in ("flame2023.pkl", "flame_uv.npz", "FLAME_masks.pkl"):
        (tmp_path / name).symlink_to(FLAME_DIR / name)
    first = flame_regions.load(tmp_path)
    asset = flame_regions.asset_path(tmp_path)
    assert asset.is_file()
    assert first.source_sha256 == hashlib.sha256(
        (tmp_path / "FLAME_masks.pkl").read_bytes()).hexdigest()

    (tmp_path / "FLAME_masks.pkl").unlink()
    second = flame_regions.load(tmp_path)
    assert first.fingerprint == second.fingerprint
    assert np.array_equal(first.vertex_region, second.vertex_region)
    assert np.array_equal(first.face_region, second.face_region)
    assert np.array_equal(first.uv_vertex_region, second.uv_vertex_region)


def test_missing_masks_error_names_the_download(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="FLAME_masks.zip"):
        flame_regions.load(tmp_path)
