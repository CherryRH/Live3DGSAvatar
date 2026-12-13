"""修复图参考帧选择的纯 CPU 测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def test_pick_ref_frames_uses_training_range_and_splits() -> None:
    """左右取训练段极值；ref=4 再加区间中点，ref=5 加两个三等分点。"""
    from live3dgsavatar.repair.generate import _pick_ref_frames

    yaw = np.array([-10.0, 0.0, 10.0, -30.0, 40.0, 5.0, 100.0])
    # 训练段只到前 6 帧 → 区间 [-30, 40]，最后那个 100° 的留出帧不能选
    picked2 = _pick_ref_frames(yaw, 6, base_idx=1, count=2)
    assert [round(float(yaw[i])) for i in picked2] == [-30, 40]
    picked3 = _pick_ref_frames(yaw, 6, base_idx=1, count=3)
    assert sorted(round(float(yaw[i])) for i in picked3) == [-30, 5, 40]
    picked4 = _pick_ref_frames(yaw, 6, base_idx=1, count=4)
    assert 100.0 not in [float(yaw[i]) for i in picked4]
    assert len(picked4) == 4


def test_pick_ref_frames_skips_base_and_duplicates() -> None:
    from live3dgsavatar.repair.generate import _pick_ref_frames

    yaw = np.array([0.0, 20.0, -20.0])
    picked = _pick_ref_frames(yaw, len(yaw), base_idx=0, count=2)
    assert sorted(picked) == [1, 2]


# ------------------------------------------------- 角度下限（min_yaw） --

def _rot6d_yaw(deg: float) -> np.ndarray:
    """绕 y 轴旋转 `deg` 的 rot6d（`blend_weight[100:106]` 的约定）。"""
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.concatenate([R[0], R[1]])


def _write_yaw_dataset(root, yaws) -> None:
    root.mkdir(parents=True, exist_ok=True)
    weight = np.zeros((len(yaws), 129), np.float32)
    for i, deg in enumerate(yaws):
        weight[i, 100:106] = _rot6d_yaw(float(deg))
    np.savez(root / "render_inputs.npz", blend_weight=weight)


def test_auto_angles_applies_min_yaw_floor(tmp_path) -> None:
    """分位数起点太低时用 `min_yaw` 兜住：近正脸不生成修复图。

    单侧分布高度偏斜时 p90 会落在很小角度（user1 正侧 p90=8°），
    没有下限会让修复图从 10° 就开始，白花 SyncFix 预算。
    """
    from live3dgsavatar.repair.generate import _auto_angles

    # 正侧：200 个 0.5–3° 的"几乎正脸" + 一条 40–90 的长尾（p90 落在小角度）；
    # 负侧：只有 40–90 的均匀分布（p90 落在 85°）。两侧分布刻意不对称。
    yaws = (list(np.linspace(0.5, 3.0, 200))
            + list(np.arange(40, 91, 5))
            + [-float(v) for v in np.arange(40, 91, 5)])
    root = tmp_path / "ds"
    _write_yaw_dataset(root, yaws)

    yaw_auto, _ = _auto_angles(root, len(yaws), step=5.0, quantile=90.0,
                               extrapolate=90.0)
    assert yaw_auto and min(abs(v) for v in yaw_auto) < 25

    yaw_floor, _ = _auto_angles(root, len(yaws), step=5.0, quantile=90.0,
                                extrapolate=90.0, min_yaw=25.0)
    assert yaw_floor, "下限不应把角度清空"
    assert all(abs(v) >= 25.0 for v in yaw_floor), yaw_floor
    # 两侧都要保留（只裁掉近正脸，不是砍掉一整侧）
    assert any(v > 0 for v in yaw_floor) and any(v < 0 for v in yaw_floor)
