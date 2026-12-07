"""模型家族与 mask 默认值：head/unified 的拓扑口径只在一处解析。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from live3dgsavatar.config import Config
from live3dgsavatar.pipeline import build_settings, load_families
from live3dgsavatar.pipeline.settings import apply_recipe


def _args(**kw):
    base = dict(
        subject="bala", work_name="base", iterations=None, batch_size=None,
        blend_start=None, mask_weight=None, ssim_weight=None, lpips_weight=None,
        lpips_from=None, random_bg=False, train_split=None, test_ratio=None,
        eval_every=None, save_every=None, patience=None, min_delta=None,
        prefetch_workers=None, early_metric=None, eval_frames=None,
        early_stop_after=None, seed=0, model_config=None, stage=None,
        surface_spill_weight=None, surface_margin=None, surface_every=None,
        surface_point_weight=None, surface_normal_weight=None,
        surface_scale_weight=None, surface_size_weight=None,
        surface_iso_weight=None, surface_max_scale=None,
        surface_outside_weight=None, surface_bg_weight=None,
        alpha_weight=None, repair_dir=None, repair_schedule=None,
        repair_final_weight=None, repair_per_batch=None, angle_weight=0.0,
        freeze_xyz=False, densify=False, densify_every=None, densify_count=None,
        densify_max=None, densify_prune_opacity=None, densify_split_mode=None,
        densify_split_jitter=None, hard_xyz_lr=None, hard_offset_cap=None,
        resume_hard=False, init_ply=None, lr_scale=1.0, force=False,
        nv_every=None, nv_hole_weight=None, nv_spill_weight=None,
        nv_spill_margin=None, nv_alpha_min=None, nv_alpha_max=None,
        nv_min_px=None, nv_frames=None, nv_yaws=None, regions=None,
        region_masks=None, region_band_px=None, no_spill=False,
        output_dir=None, promote_name=None, dry_run=False, mask=None,
        mask_dilate=None, mask_out=None,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def _cfg(tmp_path: Path, **overrides) -> Config:
    data = {
        "paths": {"data_root": str(tmp_path), "models_dir": str(tmp_path / "models"),
                  "output_dir": str(tmp_path / "output")},
        "train": {"pipeline": {"iterations": 20000, "batch_size": 8,
                               "blend_start": 0, "test_ratio": 0.3}},
    }
    data.update(overrides)
    return Config(data)


def test_families_are_declared_with_expected_topology() -> None:
    fam = load_families()
    assert fam["rgb"].kind == "head" and fam["rgb"].mask == "full"
    assert fam["base"].kind == "head" and fam["base"].mask == "surface"
    assert fam["avatar"].kind == "head" and fam["avatar"].mask == "surface"
    assert fam["unified"].kind == "unified"
    assert fam["unified"].mask == "full"
    assert fam["unified"].torso == "static"
    assert fam["unified"].head == "avatar"
    assert fam["unified"].hair == "optional"


def test_avatar_defaults_to_surface_and_unified_to_full(tmp_path) -> None:
    avatar = build_settings(
        _args(), _cfg(tmp_path, train={"family": "avatar"}))
    assert avatar.mask.kind == "surface"
    assert avatar.outside_alpha == pytest.approx(0.1)

    unified = build_settings(
        _args(), _cfg(tmp_path, train={"family": "unified"}))
    assert unified.mask.kind == "full"


def test_unified_rejects_surface_mask(tmp_path) -> None:
    with pytest.raises(SystemExit, match="full mask"):
        build_settings(
            _args(mask="surface"),
            _cfg(tmp_path, train={"family": "unified"}))


def test_recipe_can_set_family(tmp_path) -> None:
    cfg = Config({"train": {"pipeline": {}}})
    apply_recipe(cfg, {"family": "rgb"})
    assert cfg.get("train.family") == "rgb"
