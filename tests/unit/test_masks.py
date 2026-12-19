"""mask 口径：解析优先级、逐帧读取/外扩、模型侧的记录文件。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from live3dgsavatar.data.masks import (FrameMasks, MaskSpec, _mask_intrinsics,
                                       build_fg_masks, head_ring,
                                       mask_filename, read_mask_record,
                                       write_mask_record)


class _Cfg:
    def __init__(self, block=None):
        self.block = dict(block or {})

    def get(self, key, default=None):
        if key == "train.pipeline.mask":
            return self.block or default
        return default


# ------------------------------------------------------------- 解析 --
def test_mask_spec_default_is_surface_12() -> None:
    spec = MaskSpec.resolve()
    assert spec.kind == "surface" and spec.dilate == 12
    assert spec.enabled


def test_mask_spec_cli_beats_config() -> None:
    cfg = _Cfg({"kind": "surface", "dilate": 4})
    args = SimpleNamespace(mask="full", mask_dilate=None,
                           territory=None, territory_dilate=None)
    assert MaskSpec.resolve(args, cfg).kind == "full"


def test_mask_spec_old_territory_alias() -> None:
    args = SimpleNamespace(mask=None, mask_dilate=None,
                           territory="off", territory_dilate=None)
    assert MaskSpec.resolve(args, None).kind == "full"


def test_mask_spec_config_block_and_dilate_override() -> None:
    cfg = _Cfg({"kind": "surface", "dilate": 8})
    assert MaskSpec.resolve(None, cfg).dilate == 8
    args = SimpleNamespace(mask=None, mask_dilate=3,
                           territory=None, territory_dilate=None)
    assert MaskSpec.resolve(args, cfg).dilate == 3


def test_mask_spec_rejects_bad_kind() -> None:
    with pytest.raises(ValueError):
        MaskSpec(kind="grid")
    with pytest.raises(ValueError):
        MaskSpec(dilate=-1)


def test_mask_spec_fg_is_a_territory() -> None:
    spec = MaskSpec(kind="fg", dilate=0)
    assert spec.enabled and spec.dilate == 0
    assert spec.describe() == "GT 前景"
    args = SimpleNamespace(mask="fg", mask_dilate=None,
                           territory=None, territory_dilate=None)
    assert MaskSpec.resolve(args, None).kind == "fg"


# ------------------------------------------------------------- 读取 --
def _write_masks(path, frames=2, size=16):
    masks = {}
    for i in range(frames):
        arr = np.zeros((size, size), bool)
        arr[8, 8] = True              # 单像素
        masks[f"{i:05d}"] = arr
    np.savez_compressed(path, **masks)


def test_frame_masks_raw_and_dilate(tmp_path) -> None:
    path = tmp_path / "surface_masks.npz"
    _write_masks(path)
    raw = FrameMasks.open(tmp_path, MaskSpec(kind="surface", dilate=0))
    assert raw is not None
    assert raw.mask(0).sum().item() == 1
    grown = FrameMasks.open(tmp_path, MaskSpec(kind="surface", dilate=2))
    m = grown.mask(0)
    assert m.shape == (1, 1, 16, 16)
    assert m.sum().item() == 25        # (2*2+1)²
    assert bool(m[0, 0, 6, 6]) and bool(m[0, 0, 10, 10])
    assert not bool(m[0, 0, 5, 5])


def test_frame_masks_stack_and_full_is_none(tmp_path) -> None:
    path = tmp_path / "surface_masks.npz"
    _write_masks(path)
    mk = FrameMasks(path, MaskSpec(kind="surface", dilate=1))
    stack = mk.stack([0, 1])
    assert stack.shape == (2, 1, 16, 16)
    assert FrameMasks.open(tmp_path, MaskSpec(kind="full")) is None
    assert FrameMasks.open(tmp_path / "nope", MaskSpec()) is None


def test_mask_record_roundtrip(tmp_path) -> None:
    assert read_mask_record(tmp_path) is None
    write_mask_record(tmp_path, MaskSpec(kind="surface", dilate=6),
                      dataset="user1")
    back = read_mask_record(tmp_path)
    assert back is not None and back.kind == "surface" and back.dilate == 6


def test_describe() -> None:
    assert "12" in MaskSpec(dilate=12).describe()
    assert MaskSpec(kind="full").describe() == "全图前景"
    assert "支撑面" in MaskSpec(dilate=0).describe()


def test_fg_masks_build_from_gt_alpha(tmp_path) -> None:
    from PIL import Image

    (tmp_path / "images").mkdir()
    alpha = np.zeros((8, 8), np.uint8)
    alpha[2:6, 2:6] = 255
    rgba = np.dstack([np.zeros((8, 8, 3), np.uint8), alpha])
    Image.fromarray(rgba, mode="RGBA").save(tmp_path / "images" / "00000.png")
    np.savez(tmp_path / "render_inputs.npz", names=np.array(["00000"]))
    build_fg_masks(tmp_path, force=True)
    mk = FrameMasks.open(tmp_path, MaskSpec(kind="fg", dilate=0))
    assert mk is not None
    mask = mk.mask(0)
    assert int(mask.sum()) == 16
    assert bool(mask[0, 0, 3, 3])


# ------------------------------------------------- 指标口径同源 --
def test_objective_mask_out_term() -> None:
    from live3dgsavatar.training.objectives import Objective

    obj = Objective(l1=1.0, mask_out=0.5)
    pred = torch.zeros(1, 3, 8, 8)
    target = torch.zeros(1, 3, 8, 8)
    alpha = torch.zeros(1, 1, 8, 8)
    alpha[:, :, :4] = 1.0                 # 上半有覆盖
    mask = torch.zeros(1, 1, 8, 8, dtype=torch.bool)
    mask[:, :, 2:6] = True                # 只有中间几行被监督
    total, parts = obj(pred=pred, target=target, mask=mask, alpha=alpha,
                       target_alpha=mask.float(),
                       extras={"mask_out": torch.tensor(0.5)})
    assert "mask_out" in parts
    assert float(parts["mask_out"]) == pytest.approx(0.5, abs=1e-6)
    assert float(total) > 0.0


# ------------------------------------------------------------- head 口径 --
def test_head_kind_defaults_to_no_dilation() -> None:
    spec = MaskSpec.from_dict({"kind": "head"})
    assert spec.kind == "head" and spec.dilate == 0
    assert spec.enabled
    assert "头区域" in spec.describe()
    args = SimpleNamespace(mask="head", mask_dilate=None,
                           territory=None, territory_dilate=None)
    assert MaskSpec.resolve(args, None).kind == "head"
    assert MaskSpec.resolve(args, None).dilate == 0


def test_mask_filename_maps_kinds() -> None:
    assert mask_filename("head") == "head_masks.npz"
    assert mask_filename("surface") == "surface_masks.npz"
    with pytest.raises(ValueError):
        mask_filename("full")


def test_frame_masks_head_uses_its_own_file(tmp_path) -> None:
    _write_masks(tmp_path / "head_masks.npz")
    assert FrameMasks.open(tmp_path, MaskSpec(kind="head", dilate=0)) is not None
    # 只有 head 文件时，surface 口径不能误用 head 文件
    assert FrameMasks.open(tmp_path, MaskSpec(kind="surface", dilate=0)) is None


def test_head_ring_reads_config_key() -> None:
    class _HeadCfg:
        def get(self, key, default=None):
            return 5 if key == "dataset.masks.head_ring" else default

    assert head_ring(_HeadCfg()) == 5
    class _Missing:
        def get(self, key, default=None):
            return default

    with pytest.raises(SystemExit):
        head_ring(_Missing())


def test_mask_intrinsics_scales_rectangular_axes_independently() -> None:
    """非方图不能用 width 比例同时缩放 K 的两行（550×802 会错位）。"""
    k = torch.tensor([[100.0, 0.0, 50.0],
                      [0.0, 200.0, 100.0],
                      [0.0, 0.0, 1.0]])
    out = _mask_intrinsics(k, width=100, height=200, size=50)
    assert float(out[0, 0]) == pytest.approx(50.0)
    assert float(out[1, 1]) == pytest.approx(50.0)
    assert float(out[0, 2]) == pytest.approx(25.0)
    assert float(out[1, 2]) == pytest.approx(25.0)
    assert torch.equal(k, torch.tensor([[100.0, 0.0, 50.0],
                                        [0.0, 200.0, 100.0],
                                        [0.0, 0.0, 1.0]]))
