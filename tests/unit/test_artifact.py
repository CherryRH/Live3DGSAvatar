"""派生产物的指纹与原子写：`data/artifact.py`。

这一层的意义是**让"过期缓存"变成一条能执行的错误**，而不是训练到一半
`IndexError`，或者更糟——帧数没变但内容变了，用错 mask 训练、指标看起来正常。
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

from live3dgsavatar.data.artifact import (ARTIFACT_FINGERPRINT_KEY,  # noqa: E402
                                          artifact_fingerprint,
                                          describe_mismatch,
                                          load_artifact_fingerprint, save_npy,
                                          save_npz)


def _write_dataset(root: Path, frames: int = 3, size: int = 8) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(exist_ok=True)
    np.savez(root / "render_inputs.npz",
             mesh=np.zeros((frames, 4, 3), np.float32),
             blend_weight=np.zeros((frames, 129), np.float32),
             width=np.int64(size), height=np.int64(size),
             names=np.array([f"{i:05d}" for i in range(frames)]))
    for i in range(frames):
        (root / "images" / f"{i:05d}.png").write_bytes(b"")
    return root


def test_fingerprint_tracks_frame_count_and_params(tmp_path) -> None:
    root = _write_dataset(tmp_path / "ds", frames=3)
    fp = artifact_fingerprint(root, params={"kind": "surface", "size": 256})
    assert fp["frames"] == 3
    assert fp["width"] == fp["height"] == 8
    assert fp["images"] == 3
    assert fp["params"] == {"kind": "surface", "size": 256}

    root2 = _write_dataset(tmp_path / "ds2", frames=5)
    assert artifact_fingerprint(root2)["frames"] == 5


def test_fingerprint_requires_dataset_manifest(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="render_inputs"):
        artifact_fingerprint(tmp_path / "nope")


def test_npz_roundtrip_keeps_frames_and_fingerprint(tmp_path) -> None:
    root = _write_dataset(tmp_path / "ds")
    out = root / "masks.npz"
    fp = artifact_fingerprint(root, params={"size": 256})
    save_npz(out, {"00000": np.ones((4, 4), bool)}, fingerprint=fp)

    assert not list(root.glob("*.tmp")), "原子写不应留下 .tmp"
    with np.load(out) as d:
        # 指纹不是帧：读取侧必须能区分
        assert ARTIFACT_FINGERPRINT_KEY in d.files
        assert [k for k in d.files if k != ARTIFACT_FINGERPRINT_KEY] == ["00000"]
    assert load_artifact_fingerprint(out) == fp
    assert describe_mismatch(load_artifact_fingerprint(out), fp) is None


def test_npy_uses_sidecar(tmp_path) -> None:
    root = _write_dataset(tmp_path / "ds")
    out = root / "images.npy"
    fp = artifact_fingerprint(root, params={"kind": "images_cache"})
    save_npy(out, np.zeros((3, 4, 4, 3), np.uint8), fingerprint=fp)
    side = out.with_suffix(".npy.json")
    assert side.is_file()
    assert json.loads(side.read_text(encoding="utf-8"))["frames"] == 3
    assert load_artifact_fingerprint(out) == fp


def test_mismatch_reports_the_actual_difference(tmp_path) -> None:
    root = _write_dataset(tmp_path / "ds", frames=3)
    stored = artifact_fingerprint(root, params={"size": 256})
    # 数据集被重建：帧数、尺寸、参数都可能变
    root2 = _write_dataset(tmp_path / "ds2", frames=7, size=16)
    expected = artifact_fingerprint(root2, params={"size": 512})
    diff = describe_mismatch(stored, expected)
    assert diff is not None
    assert "frames: 3 → 7" in diff
    assert "params.size: 256 → 512" in diff


def test_mismatch_detects_rebuild_with_same_shape(tmp_path) -> None:
    """帧数/尺寸都没变，但数据集重建过（mtime 变了）也必须报出来。"""
    root = _write_dataset(tmp_path / "ds", frames=3)
    stored = artifact_fingerprint(root)
    expected = dict(stored, manifest_mtime=float(stored["manifest_mtime"]) + 10.0)
    diff = describe_mismatch(stored, expected)
    assert diff is not None and "重建" in diff


def test_missing_fingerprint_is_tolerated(tmp_path) -> None:
    """老文件没有指纹：不报警（返回 None），由调用方决定是否提示。"""
    root = _write_dataset(tmp_path / "ds")
    out = root / "old.npz"
    np.savez(out, **{"00000": np.ones((4, 4), bool)})
    assert load_artifact_fingerprint(out) is None
    assert describe_mismatch(None, artifact_fingerprint(root)) is None


def test_frame_masks_skips_fingerprint_and_validates(tmp_path) -> None:
    """`FrameMasks` 读带指纹的 npz：帧数不含指纹，数据集变了要拒绝加载。"""
    from live3dgsavatar.data.masks import FrameMasks, MaskSpec

    root = _write_dataset(tmp_path / "ds", frames=2)
    save_npz(root / "surface_masks.npz",
             {"00000": np.zeros((8, 8), bool), "00001": np.ones((8, 8), bool)},
             fingerprint=artifact_fingerprint(root))
    masks = FrameMasks(root / "surface_masks.npz", MaskSpec(kind="surface", dilate=0))
    assert len(masks) == 2
    assert masks.mask(0).shape == (1, 1, 8, 8)
    assert not bool(masks.mask(0).any())
    assert bool(masks.mask(1).all())

    # 帧数变了 → 明确报错，而不是 IndexError / 静默用错 mask
    _write_dataset(root, frames=4)
    with pytest.raises(SystemExit, match="不一致") as exc:
        FrameMasks(root / "surface_masks.npz", MaskSpec(kind="surface", dilate=0))
    # 修复命令必须原地重建，不能把同名数据集写到另一个根目录。
    assert "--out" in str(exc.value) and "--force" in str(exc.value)
