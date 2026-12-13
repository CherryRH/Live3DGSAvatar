"""训练参数解析：唯一落点、优先级、阶段约束。不需要 GPU。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from live3dgsavatar.config import Config
from live3dgsavatar.pipeline import build_settings
from live3dgsavatar.pipeline.settings import apply_recipe
from live3dgsavatar.training.geometry_reg import GeometrySpec
from live3dgsavatar.pipeline.settings import REPO_ROOT


def _args(**kw) -> argparse.Namespace:
    """只带解析器会产出的字段（其余保持 None/默认）。"""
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
        output_dir=None, promote_name=None, dry_run=False,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def _cfg(tmp_path: Path, **overrides) -> Config:
    """最小配置 + fit 阶段模板（`build_settings` 现在要求键有来源）。"""
    from live3dgsavatar.pipeline.stages import apply_stage

    cfg = Config({
        "paths": {"data_root": str(tmp_path), "models_dir": str(tmp_path / "models"),
                  "output_dir": str(tmp_path / "output")},
        "regions": {"enabled": False, "band_px": 20.0,
                    "loss": {"head": 1.0, "collar": 0.8, "torso": 0.6,
                             "ssim": "head"}},
    })
    apply_stage(cfg, "fit")
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            merged = dict(cfg.get(key) or {})
            for sub, sub_value in value.items():
                if isinstance(sub_value, dict) and isinstance(merged.get(sub), dict):
                    inner = dict(merged[sub]); inner.update(sub_value)
                    merged[sub] = inner
                else:
                    merged[sub] = sub_value
            cfg.set(key, merged)
        else:
            cfg.set(key, value)
    return cfg


def test_cli_wins_over_config(tmp_path) -> None:
    s = build_settings(_args(iterations=1234, batch_size=2),
                       _cfg(tmp_path))
    assert s.iterations == 1234 and s.batch_size == 2


def test_config_wins_over_fallback(tmp_path) -> None:
    s = build_settings(_args(), _cfg(tmp_path))
    assert s.iterations == 20000 and s.batch_size == 8


def test_stage_is_an_internal_constant(tmp_path) -> None:
    """`stage` 不再是表单字段：头层恒为 base，传别的值也不影响。"""
    assert build_settings(_args(), _cfg(tmp_path)).stage == "base"
    assert build_settings(_args(stage="hard_surface"),
                          _cfg(tmp_path)).stage == "base"


def test_base_zeroes_surface_terms(tmp_path) -> None:
    s = build_settings(_args(surface_spill_weight=0.3, nv_every=4,
                             nv_spill_weight=0.2), _cfg(tmp_path))
    assert s.surface_spill == 0.0 and s.surface_point == 0.0
    assert s.nv_enabled  # base 阶段新视角照常


def test_no_spill_flag_zeroes_nv_spill(tmp_path) -> None:
    s = build_settings(_args(nv_every=4, nv_spill_weight=0.2, no_spill=True),
                       _cfg(tmp_path))
    assert s.nv_spill == 0.0 and not s.nv_enabled


def test_lr_scale_must_be_positive(tmp_path) -> None:
    with pytest.raises(SystemExit):
        build_settings(_args(lr_scale=0.0), _cfg(tmp_path))


def test_missing_subject_or_work_raises(tmp_path) -> None:
    with pytest.raises(SystemExit):
        build_settings(_args(subject=""), _cfg(tmp_path, subject=""))


def test_regions_disabled_by_default(tmp_path) -> None:
    s = build_settings(_args(), _cfg(tmp_path))
    assert not s.regions.enabled and s.regions.path is None


def test_regions_path_from_dataset(tmp_path) -> None:
    s = build_settings(_args(regions=True),
                       _cfg(tmp_path, regions={"enabled": False, "band_px": 24.0,
                                               "loss": {}}))
    assert s.regions.enabled
    assert s.regions.path == tmp_path / "bala" / "region_masks.npz"
    assert s.regions.band_px == pytest.approx(24.0)
    # loss 缺键时用兜底
    assert s.regions.loss == (1.0, 0.8, 0.6)


def test_region_band_px_flag_overrides_config(tmp_path) -> None:
    s = build_settings(_args(regions=True, region_band_px=8.0),
                       _cfg(tmp_path, regions={"enabled": True, "band_px": 20.0,
                                               "loss": {}}))
    assert s.regions.band_px == pytest.approx(8.0)


def test_early_stop_after_follows_stage(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    base = build_settings(_args(), cfg)
    assert base.early_stop_after == 1000          # blend_start(0) + 1000
    explicit = build_settings(_args(early_stop_after=7), cfg)
    assert explicit.early_stop_after == 7


def test_model_config_falls_back_to_repo_template(tmp_path) -> None:
    s = build_settings(_args(), _cfg(tmp_path))
    assert s.model_cfg == REPO_ROOT / "configs" / "model.yaml"


def test_out_dir_and_target_name(tmp_path) -> None:
    s = build_settings(_args(promote_name="v2"), _cfg(tmp_path))
    assert s.out_dir == tmp_path / "output" / "train" / "bala" / "base"
    assert s.target_name == "v2"


# ------------------------------------------------- MixedHardSource（可离线测） --

def test_mixed_source_splits_real_and_repair() -> None:
    from types import SimpleNamespace

    import torch

    from live3dgsavatar.pipeline.sources import MixedHardSource

    n, size = 8, 4

    def _batch(k):
        return SimpleNamespace(
            mesh=torch.zeros(k, 4, 3), blend_weight=torch.zeros(k, 129),
            image=torch.zeros(k, 3, size, size),
            mask=torch.ones(k, 1, size, size, dtype=torch.bool),
            indices=torch.arange(k), K=torch.eye(3).unsqueeze(0).repeat(k, 1, 1),
            w2c=torch.eye(4).unsqueeze(0).repeat(k, 1, 1),
            surface=torch.zeros(k, 1, size, size))  # 4D: [B,1,H,W]

    class _Real:
        def random_batch(self, k):
            return _batch(k)

        def __len__(self):
            return 100

        def iter_batches(self, k, *, shuffle=False, limit=None):
            yield _batch(k)

        def random_indices(self, k):
            return list(range(k))

        def set_sample_weights(self, w):
            self._w = w

    repair = [_batch(1) for _ in range(5)]
    src = MixedHardSource(
        _Real(), repair, {i: torch.zeros(size, size) for i in range(n)},  # [H,W]
        K_data=torch.eye(3), w2c_data=torch.eye(4),
        repair_per_batch=2, schedule="none")
    batch = src.random_batch(n)
    assert batch.mesh.shape[0] == n
    assert batch.K.shape[0] == n and batch.w2c.shape[0] == n
    assert batch.surface is not None and batch.surface.shape[0] == n
    assert list(batch.indices[-2:]) == [0, 0]        # 两个修复帧
    # 修复帧参与 alpha，且目标是 surface∪matte（这里两者都是全 1/全 0）
    assert bool(batch.is_repair[-2:].all()) and not bool(batch.is_repair[:-2].any())
    assert torch.allclose(batch.alpha_weight[-2:], torch.ones(2))
    assert torch.allclose(batch.alpha_weight[:-2], torch.ones(n - 2))
    assert batch.alpha_target is not None
    assert float(batch.alpha_target[-1].min()) > 0.99


def test_mixed_source_ratio_schedule_decays_without_zero() -> None:
    from live3dgsavatar.pipeline.sources import MixedHardSource

    src = MixedHardSource(None, [None] * 8, {}, None, None,
                          repair_per_batch=2, schedule="ratio",
                          total_steps=10)
    assert src._repair_count(8) == 2      # 前段：满配额
    src._step = 9
    assert src._repair_count(8) == 1      # 后段：减半，但不清零


def test_mixed_source_linear_anneals_sample_weight() -> None:
    from live3dgsavatar.pipeline.sources import MixedHardSource

    src = MixedHardSource(None, [None], {}, None, None,
                          schedule="linear", total_steps=10, final_weight=0.2)
    assert src._repair_weight() == pytest.approx(1.0)
    src._step = 10
    assert src._repair_weight() == pytest.approx(0.2)


# --------------------------------------------------------------- 分层训练 --

def test_layer_head_sets_its_own_region_profile(tmp_path) -> None:
    s = build_settings(_args(layer="head", regions=True, iterations=1000),
                       _cfg(tmp_path))
    assert s.layer == "head"
    assert s.regions.loss == (1.0, 0.5, 0.0)      # 只监督头 + 颈带
    assert s.regions.ssim == "head"
    assert s.blend_start == 0                      # 头层照常启用形变基


def test_layer_torso_is_rejected(tmp_path) -> None:
    """本入口只做纯头层：独立躯干层已移除（合一走 train_unified.py）。"""
    with pytest.raises(SystemExit, match="train_unified"):
        build_settings(_args(layer="torso"), _cfg(tmp_path))


def test_default_layer_is_single_model(tmp_path) -> None:
    """不指定 --layer 时是单模型模式：区域权重仍取配置（旧行为不变）。"""
    s = build_settings(_args(regions=True), _cfg(tmp_path))
    assert s.layer == "all"
    assert s.regions.loss == (1.0, 0.8, 0.6)


def test_layer_head_region_profile(tmp_path) -> None:
    s = build_settings(_args(layer="head", regions=True), _cfg(tmp_path))
    assert s.layer == "head"
    assert s.regions.loss == (1.0, 0.5, 0.0)
    assert s.regions.ssim == "head"
    assert s.blend_start <= s.iterations


def test_unknown_layer_rejected(tmp_path) -> None:
    with pytest.raises(SystemExit):
        build_settings(_args(layer="neck"), _cfg(tmp_path))


def test_settings_have_no_torso_layer_fields(tmp_path) -> None:
    """躯干层整套（layer=torso / --torso-asset）已从纯头入口移除。"""
    s = build_settings(_args(), _cfg(tmp_path))
    assert not hasattr(s, "torso_asset")


def test_fit_stage_is_single_source_for_uv_geometry(tmp_path) -> None:
    """旧 `base` 配方已被 `configs/stages/fit.yaml` 取代（默认 = 旧 base 效果）。"""
    from live3dgsavatar.pipeline.stages import load_stage

    recipe = load_stage("fit")
    cfg = _cfg(tmp_path)
    apply_recipe(cfg, recipe)
    s = build_settings(_args(), cfg)
    assert s.ssim_weight == pytest.approx(0.1)
    assert s.alpha_weight == pytest.approx(0.2)
    assert s.nv_spill == pytest.approx(0.05)
    spec = GeometrySpec.from_config(cfg)
    assert spec.active
    assert spec.skin_offset_mm == pytest.approx(12.0)
    assert spec.offset_smooth == pytest.approx(0.0001)
    assert spec.uv_diffuse == pytest.approx(1.0)
    assert spec.uv_diffuse_residual is True
    assert spec.visibility_frames == 96


def test_context_regions_defaults_to_unset() -> None:
    """`regions` 不能有 bool 默认，否则每个 job 都成"显式覆盖"（评审 2.2）。"""
    from live3dgsavatar.pipeline.context import TrainContext

    assert TrainContext().regions is None


def test_densify_can_be_enabled_from_yaml(tmp_path) -> None:
    """阶段模板里的 `densify.enabled` 必须生效（CLI 已删除）。"""
    cfg = _cfg(tmp_path, train={"pipeline": {"densify": {"enabled": True}}})
    s = build_settings(_args(), cfg)
    assert s.densify.enabled is True


def test_geometry_explicit_false_is_respected(tmp_path) -> None:
    """`geometry.enabled: false` 不能被残留权重反推成 true。"""
    from live3dgsavatar.training.geometry_reg import GeometrySpec

    cfg = _cfg(tmp_path, train={"pipeline": {"geometry": {
        "enabled": False, "skin_offset_mm": 12.0, "uv_diffuse": 1.0}}})
    assert GeometrySpec.from_config(cfg).active is False

    cfg_on = _cfg(tmp_path, train={"pipeline": {"geometry": {
        "enabled": True, "uv_diffuse": 1.0}}})
    assert GeometrySpec.from_config(cfg_on).active is True
