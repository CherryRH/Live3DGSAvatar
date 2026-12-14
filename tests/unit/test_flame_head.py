"""FLAME 颈部顶点环：ring 5 是干净的单闭合环，切面只动肩胸裙边。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from live3dgsavatar.config import repo_root
from live3dgsavatar.data.flame_head import head_face_mask, ring_vertices

FLAME_DIR = repo_root() / "data" / "FLAME2023"


def _has_asset() -> bool:
    return (FLAME_DIR / "flame2023.pkl").is_file() or (
        FLAME_DIR / "generic_model.pkl").is_file()


pytestmark = pytest.mark.skipif(not _has_asset(), reason="缺 FLAME 模板资产")


def test_ring5_is_single_clean_cycle() -> None:
    vs = ring_vertices(FLAME_DIR, 5)
    assert len(vs) == 26


def test_ring3_is_rejected_as_clean_ring() -> None:
    with pytest.raises(ValueError, match="不是干净"):
        ring_vertices(FLAME_DIR, 3)


def test_head_face_mask_keeps_teeth_and_eyes() -> None:
    keep = head_face_mask(FLAME_DIR, 5)
    assert keep.dtype == bool
    # FLAME 基础 9976 面 + 牙齿 56 面
    assert keep.shape[0] == 10032
    assert bool(keep[-56:].all()), "牙齿面必须保留"
    excluded = int((~keep).sum())
    assert 0 < excluded < 500, excluded
