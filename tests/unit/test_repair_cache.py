"""修复图新鲜度判定：`data/repair_cache.py`。

这套逻辑原先散在已删除的 `train_avatar.sh` 的三段 heredoc 里（基帧 / 算法版本 /
base mtime），既不能单测，也和 `make_repairs.py` 各写一遍。搬到 `src/` 之后
用"改一个条件、看是否报出对应原因"的方式把矩阵钉住。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: E402, F401

from live3dgsavatar.data.repair_cache import (expected_base_frame,  # noqa: E402
                                              manifest_of, stale_reason)


def _rot6d_yaw(deg: float) -> np.ndarray:
    """绕 y 轴旋转 `deg` 的 rot6d（`blend_weight[100:106]` 的约定）。"""
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.concatenate([R[0], R[1]])


def _write_dataset(root: Path, yaws: list[float]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    weight = np.zeros((len(yaws), 129), np.float32)
    for i, deg in enumerate(yaws):
        weight[i, 100:106] = _rot6d_yaw(float(deg))
    np.savez(root / "render_inputs.npz", blend_weight=weight,
             mesh=np.zeros((len(yaws), 4, 3), np.float32))
    return root


def _cfg(version: int = 3, split_mode: str = "all") -> dict:
    return {
        "train.pipeline.split.mode": split_mode,
        "train.pipeline.test_ratio": 0.3,
        "train.pipeline.repair": {"version": version,
                                  "base_expression_weight": 1.0},
    }


def _manifest(root: Path, *, base_frame: int, version: int = 3,
              mtime: float = 0.0) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    (root / "repairs").mkdir(exist_ok=True)
    (root / "repairs" / "yaw+45_pitch+0_roll+0_frame00001.png").write_bytes(b"")
    payload = {"base_frame": base_frame, "repair_version": version,
               "base_model_mtime": mtime}
    (root / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def test_expected_base_frame_prefers_frontal_neutral(tmp_path) -> None:
    """基帧 = 头姿最正 + 表情最中性；只在参与训练的帧里找（这里全量）。"""
    yaws = [30, -20, 0, 45, -40, 2]
    root = _write_dataset(tmp_path / "ds", [float(v) for v in yaws])
    # 索引 2 是 0°，索引 5 是 2°；表情没有偏差时取 |yaw| 最小 → 2
    assert expected_base_frame(_cfg(), root) == 2


def test_fresh_manifest_is_not_stale(tmp_path) -> None:
    root = _write_dataset(tmp_path / "ds", [0.0, 40.0])
    repair_root = tmp_path / "repair"
    base = tmp_path / "model.ply"
    base.write_bytes(b"x")
    _manifest(repair_root, base_frame=0, mtime=base.stat().st_mtime)
    assert stale_reason(manifest_of(repair_root), repair_root=repair_root,
                        data_dir=root, cfg=_cfg(), base_ply=base) is None


def test_missing_manifest_or_repairs(tmp_path) -> None:
    root = _write_dataset(tmp_path / "ds", [0.0])
    repair_root = tmp_path / "repair"
    assert "manifest" in stale_reason(None, repair_root=repair_root,
                                      data_dir=root, cfg=_cfg(),
                                      base_ply=tmp_path / "m.ply")
    # 有 manifest 但没有图
    repair_root.mkdir()
    (repair_root / "manifest.json").write_text("{}", encoding="utf-8")
    reason = stale_reason({}, repair_root=repair_root, data_dir=root,
                          cfg=_cfg(), base_ply=tmp_path / "m.ply")
    assert "修复图" in reason


def test_base_frame_change_is_stale(tmp_path) -> None:
    root = _write_dataset(tmp_path / "ds", [0.0, 40.0])
    repair_root = tmp_path / "repair"
    _manifest(repair_root, base_frame=1)          # 应为 0
    reason = stale_reason(manifest_of(repair_root), repair_root=repair_root,
                          data_dir=root, cfg=_cfg(), base_ply=tmp_path / "m.ply")
    assert "基帧过期" in reason and "应为 0" in reason


def test_repair_version_change_is_stale(tmp_path) -> None:
    root = _write_dataset(tmp_path / "ds", [0.0])
    repair_root = tmp_path / "repair"
    _manifest(repair_root, base_frame=0, version=2)
    reason = stale_reason(manifest_of(repair_root), repair_root=repair_root,
                          data_dir=root, cfg=_cfg(version=3),
                          base_ply=tmp_path / "m.ply")
    assert "算法版本过期" in reason


def test_newer_base_model_is_stale(tmp_path) -> None:
    """base 重训后修复图必须重建，否则训练吃的是旧模型的渲染。"""
    root = _write_dataset(tmp_path / "ds", [0.0])
    repair_root = tmp_path / "repair"
    base = tmp_path / "model.ply"
    base.write_bytes(b"x")
    _manifest(repair_root, base_frame=0,
              mtime=base.stat().st_mtime - 3600.0)   # 记的是一小时前
    reason = stale_reason(manifest_of(repair_root), repair_root=repair_root,
                          data_dir=root, cfg=_cfg(), base_ply=base)
    assert "旧 base" in reason


def test_unreadable_manifest_is_treated_as_missing(tmp_path) -> None:
    repair_root = tmp_path / "repair"
    repair_root.mkdir()
    (repair_root / "manifest.json").write_text("{ not json", encoding="utf-8")
    assert manifest_of(repair_root) is None


def test_manifest_of_missing_file(tmp_path) -> None:
    assert manifest_of(tmp_path / "nope") is None
