"""区域掩码数据集：从衣服掩码估接缝、存取、逐帧取权重。不需要 GPU/模型。"""

from __future__ import annotations

import numpy as np
import torch

from live3dgsavatar.data.region_masks import (
    RegionMasks,
    rows_from_cloth,
    rows_from_tops,
)


def _cloth_block(n: int = 3, h: int = 20, w: int = 16, top: int = 12,
                 margin: int = 3) -> np.ndarray:
    """构造一个"从第 top 行开始有衣服"的合成掩码。"""
    cloth = np.zeros((n, h, w), dtype=bool)
    cloth[:, top:, margin:w - margin] = True
    return cloth


def test_rows_follow_cloth_top_edge() -> None:
    cloth = _cloth_block()
    rows, valid = rows_from_cloth(cloth, smooth_px=1, min_cloth_px=8)
    assert valid.all()
    # 中间列的接缝就在衣服上边界（12）
    assert np.allclose(rows[:, 8], 12.0, atol=0.51)
    # 两侧无衣服列被插值补齐，不应是 -1
    assert (rows >= 0).all()


def test_rows_reject_frames_without_cloth() -> None:
    cloth = _cloth_block(n=2)
    cloth[1] = False
    rows, valid = rows_from_cloth(cloth, min_cloth_px=8)
    assert bool(valid[0]) and not bool(valid[1])
    assert pow(float(rows[1].max()), 2) >= 0.0      # 行号填充为 -1
    assert float(rows[1].max()) == -1.0


def test_rows_reject_too_few_cloth_pixels() -> None:
    cloth = np.zeros((1, 20, 16), dtype=bool)
    cloth[0, 10, 8] = True
    _, valid = rows_from_cloth(cloth, min_cloth_px=8)
    assert not bool(valid[0])


def test_rows_from_tops_matches_rows_from_cloth() -> None:
    cloth = _cloth_block(n=4)
    tops = np.full((4, 16), -1, dtype=np.int16)
    counts = np.zeros(4, dtype=np.int64)
    for i in range(4):
        has = cloth[i].any(axis=0)
        tops[i] = np.where(has, cloth[i].argmax(axis=0), -1)
        counts[i] = int(cloth[i].sum())
    a = rows_from_cloth(cloth, smooth_px=5)
    b = rows_from_tops(tops, counts, height=20, smooth_px=5)
    assert np.allclose(a[0], b[0], atol=1e-5)
    assert (a[1] == b[1]).all()


def test_rows_clamped_inside_image() -> None:
    cloth = _cloth_block(top=0)      # 衣服从第 0 行开始
    rows, valid = rows_from_cloth(cloth, smooth_px=3)
    assert valid.all()
    assert float(rows.min()) >= 0.0
    assert float(rows.max()) <= 19.0


def test_save_load_roundtrip(tmp_path) -> None:
    masks = RegionMasks.build(_cloth_block(), band_px=14.0, outside="top",
                              meta={"note": "unit"})
    path = masks.save(tmp_path / "region_masks.npz")
    back = RegionMasks.load(path)
    assert np.allclose(back.rows, masks.rows)
    assert (back.valid == masks.valid).all()
    assert abs(back.band_px - 14.0) < 1e-6
    assert back.outside == "top"
    assert back.meta["note"] == "unit"
    assert len(back) == len(masks)


def test_weights_shape_and_complement() -> None:
    masks = RegionMasks.build(_cloth_block(n=2, h=32, w=16), band_px=6.0)
    w = masks.weights([0, 1], height=32, width=16)
    assert w.head.shape == (2, 1, 32, 16)
    total = w.head + w.collar + w.torso
    assert torch.allclose(total, torch.ones_like(total), atol=1e-5)
    # 衣服区（下方）应当以 torso 为主
    assert float(w.torso[0, 0, -1, :].mean()) > 0.9
    # 顶部应当是头
    assert float(w.head[0, 0, 0, :].mean()) > 0.9


def test_invalid_frame_degrades_to_all_head() -> None:
    masks = RegionMasks.build(_cloth_block(n=2))
    masks.valid[1] = False
    w = masks.weights([0, 1], height=20, width=16)
    assert float(w.head[1].min()) > 0.99
    assert float(w.torso[1].max()) < 1e-5


def test_weights_width_mismatch_raises() -> None:
    masks = RegionMasks.build(_cloth_block(n=1))
    try:
        masks.weights([0], height=20, width=99)
    except ValueError:
        return
    raise AssertionError("宽度不一致应报错")


def test_subset_keeps_meta_and_rows() -> None:
    masks = RegionMasks.build(_cloth_block(n=3), meta={"k": 1})
    sub = masks.subset([2])
    assert len(sub) == 1
    assert sub.meta["k"] == 1
    assert np.allclose(sub.rows[0], masks.rows[2])


def test_from_rows_marks_valid_from_finite() -> None:
    rows = np.array([[1.0, 2.0], [-np.inf, 3.0]])
    masks = RegionMasks.from_rows(rows)
    assert bool(masks.valid[0]) and not bool(masks.valid[1])


# --------------------------------------------------------- 生成脚本（CLI） --

def _fake_dataset(root, frames: int = 2, h: int = 16, w: int = 12):
    d = root / "subj"
    (d / "images").mkdir(parents=True)
    names = np.array([f"{i:05d}" for i in range(frames)])
    np.savez(d / "render_inputs.npz",
             mesh=np.zeros((frames, 4, 3), np.float32),
             blend_weight=np.zeros((frames, 129), np.float32),
             names=names)
    return d


def test_make_region_masks_dry_run_writes_nothing(tmp_path) -> None:
    from script_loader import load_script

    m = load_script("make_region_masks.py")
    d = _fake_dataset(tmp_path)
    code = m.main(["--data-dir", str(d), "--dry-run"])
    assert code == 0
    assert not (d / "region_masks.npz").exists()


def test_make_region_masks_refuses_overwrite(tmp_path) -> None:
    from script_loader import load_script

    m = load_script("make_region_masks.py")
    d = _fake_dataset(tmp_path)
    (d / "region_masks.npz").write_bytes(b"stale")
    try:
        m.main(["--data-dir", str(d)])
    except SystemExit as exc:
        assert "--force" in str(exc)
        return
    raise AssertionError("已存在产物时应拒绝覆盖")
