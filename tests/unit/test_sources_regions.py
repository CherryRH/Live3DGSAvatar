"""区域掩码接入数据源 + 分区域指标（不需要 GPU）。"""

from __future__ import annotations

import numpy as np
from PIL import Image

from live3dgsavatar.data.region_masks import RegionMasks
from live3dgsavatar.data.sources import ManifestSource
from live3dgsavatar.evaluation.protocol import summarize_regions


def _make_dataset(root, frames: int = 4, h: int = 24, w: int = 16):
    d = root / "subj"
    (d / "images").mkdir(parents=True)
    names = [f"{i:05d}" for i in range(frames)]
    np.savez(d / "render_inputs.npz",
             mesh=np.zeros((frames, 4, 3), np.float32),
             blend_weight=np.zeros((frames, 129), np.float32),
             names=np.array(names))
    for n in names:
        arr = np.zeros((h, w, 4), np.uint8)
        arr[..., :3] = 128
        arr[..., 3] = 255
        Image.fromarray(arr, mode="RGBA").save(d / "images" / f"{n}.png")
    return d


def _region_masks(frames: int = 4, h: int = 24, w: int = 16,
                  seam: float = 12.0) -> RegionMasks:
    rows = np.full((frames, w), seam, np.float32)
    return RegionMasks.from_rows(rows, valid=np.ones(frames, bool),
                                 band_px=4.0)


def test_source_attaches_regions_to_batch(tmp_path) -> None:
    d = _make_dataset(tmp_path)
    src = ManifestSource(d, split="all", test_ratio=0.0, preload=False,
                         use_cache=False, region_masks=_region_masks())
    batch = src.batch([0, 1])
    assert batch.regions is not None
    assert batch.regions.head.shape == (2, 1, 24, 16)
    total = batch.regions.head + batch.regions.collar + batch.regions.torso
    assert np.allclose(total.numpy(), 1.0, atol=1e-5)


def test_source_without_regions_leaves_field_none(tmp_path) -> None:
    d = _make_dataset(tmp_path)
    src = ManifestSource(d, split="all", test_ratio=0.0, preload=False,
                         use_cache=False)
    batch = src.batch([0])
    assert batch.regions is None


def test_source_rejects_too_few_region_frames(tmp_path) -> None:
    d = _make_dataset(tmp_path, frames=4)
    masks = _region_masks(frames=2)
    try:
        ManifestSource(d, split="all", test_ratio=0.0, preload=False,
                       use_cache=False, region_masks=masks)
    except ValueError as exc:
        assert "region_masks" in str(exc)
        return
    raise AssertionError("帧数不足应报错")


def test_source_rejects_width_mismatch_at_batch_time(tmp_path) -> None:
    d = _make_dataset(tmp_path, h=24, w=16)
    masks = RegionMasks.from_rows(np.full((4, 8), 12.0, np.float32),
                                  valid=np.ones(4, bool))
    src = ManifestSource(d, split="all", test_ratio=0.0, preload=False,
                         use_cache=False, region_masks=masks)
    try:
        src.batch([0])
    except ValueError as exc:
        assert "宽度" in str(exc)
        return
    raise AssertionError("宽度不一致应报错")


def test_summarize_regions_reports_three_blocks() -> None:
    h, w = 48, 48
    ref = np.zeros((h, w, 3), np.uint8)
    mask = np.ones((h, w), bool)
    pred = ref.copy()
    pred[24:, :] = 30          # 只在下半部分（躯干）有误差
    gt = {0: (ref, mask)}
    quality = summarize_regions({0: pred}, gt,
                                _region_masks(frames=1, h=h, w=w, seam=24.0))
    assert set(quality) == {"head", "collar", "torso"}
    # 头区完全一致 → PSNR 极高；躯干区有误差 → 明显更低
    assert quality["head"]["psnr_masked"]["median"] > 60
    assert quality["torso"]["psnr_masked"]["median"] < 40


def test_summarize_regions_skips_tiny_regions() -> None:
    h, w = 8, 4
    ref = np.zeros((h, w, 3), np.uint8)
    gt = {0: (ref, np.zeros((h, w), bool))}       # 前景全空
    quality = summarize_regions({0: ref}, gt, _region_masks(frames=1, h=h, w=w))
    assert quality == {}
