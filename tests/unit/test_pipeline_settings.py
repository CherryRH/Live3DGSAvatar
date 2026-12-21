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
        early_stop_after=None, seed=0, model_config=None,
        xyz_lr=None,
        alpha_weight=None, repair_dir=None, repair_schedule=None,
        repair_final_weight=None, repair_per_batch=None, angle_weight=0.0,
        freeze_xyz=None, freeze_rotation=None, scale_cap_mm=None,
        scale_cap_normal_mm=None, offset_cap_normal_mm=None,
        offset_cap_tangent_mm=None,
        densify=False, densify_every=None, densify_count=None,
        densify_max=None, densify_prune_opacity=None, densify_split_mode=None,
        densify_split_jitter=None, init_ply=None, lr_scale=1.0, force=False,
        nv_every=None, nv_spill_weight=None,
        nv_spill_margin=None, nv_alpha_min=None, nv_alpha_max=None,
        nv_yaws=None, no_spill=False,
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


def test_lr_plan_comes_from_stage_template(tmp_path) -> None:
    """逐组学习率计划来自模板；CLI 的 xyz_lr 仍只覆盖 xyz。"""
    from live3dgsavatar.training.plans import ALL_GROUPS

    s = build_settings(_args(), _cfg(tmp_path))
    assert tuple(s.parameter_plan.groups) == ALL_GROUPS
    xyz = s.parameter_plan.groups["xyz"]
    xyz_b = s.parameter_plan.groups["xyz_b"]
    assert xyz.lr == pytest.approx(0.0008)
    assert xyz.final_lr == pytest.approx(0.000008)
    assert xyz_b.lr == pytest.approx(0.00004)
    assert xyz_b.final_lr == pytest.approx(0.0000004)
    assert s.parameter_plan.groups["rotation"].lr == pytest.approx(0.005)

    s = build_settings(_args(xyz_lr=1e-3), _cfg(tmp_path))
    assert s.parameter_plan.groups["xyz"].lr == pytest.approx(1e-3)
    assert s.parameter_plan.groups["xyz"].final_lr == pytest.approx(1e-4)


def test_scene_extent_scales_only_position_lr(tmp_path) -> None:
    cfg = _cfg(tmp_path, **{"train.pipeline.scene_extent": 2.0})
    s = build_settings(_args(), cfg)
    assert s.parameter_plan.groups["xyz"].lr == pytest.approx(0.0016)
    assert s.parameter_plan.groups["xyz_b"].lr == pytest.approx(0.00008)
    assert s.parameter_plan.groups["rotation"].lr == pytest.approx(0.005)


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


def test_early_stop_after_follows_stage(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    base = build_settings(_args(), cfg)
    assert base.early_stop_after == 1000          # blend_start(0) + 1000
    explicit = build_settings(_args(early_stop_after=7), cfg)
    assert explicit.early_stop_after == 7


def test_model_config_falls_back_to_repo_template(tmp_path) -> None:
    s = build_settings(_args(), _cfg(tmp_path))
    assert s.model_cfg == REPO_ROOT / "configs" / "fit_template.yaml"


def test_train_job_explicit_dataset_dir_wins(tmp_path) -> None:
    """`TrainJob.dataset_dir` 是显式输入，不能被 subject 推出路径覆盖。"""
    from live3dgsavatar.pipeline.settings import build_settings

    data = tmp_path / "custom_dataset"
    data.mkdir()
    args = _args()
    args.data_dir = str(data)
    s = build_settings(args, _cfg(tmp_path))
    assert s.data_dir == data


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


def test_settings_have_no_torso_layer_fields(tmp_path) -> None:
    """躯干层整套（layer=torso / --torso-asset）已从纯头入口移除。"""
    s = build_settings(_args(), _cfg(tmp_path))
    assert not hasattr(s, "torso_asset")


def test_fit_stage_is_single_source_for_uv_geometry(tmp_path) -> None:
    """`fit_template.yaml` 保持干净基线：不做正则、不启用前后表面分离。"""
    from live3dgsavatar.pipeline.stages import load_stage

    recipe = load_stage("fit")
    cfg = _cfg(tmp_path)
    apply_recipe(cfg, recipe)
    s = build_settings(_args(), cfg)
    assert s.l1_weight == pytest.approx(1.0)
    assert s.ssim_weight == pytest.approx(0.1)
    assert s.alpha_weight == pytest.approx(0.2)
    assert s.nv_spill == pytest.approx(0.05)
    assert s.update_front_only is False
    spec = GeometrySpec.from_config(cfg)
    assert not spec.active
    assert spec.skin_offset_mm == pytest.approx(12.0)
    assert spec.offset_smooth == pytest.approx(0.0)
    assert spec.scale_smooth == pytest.approx(0.0)
    assert spec.scale_soft == pytest.approx(0.0)
    assert spec.color_smooth == pytest.approx(0.0)
    assert spec.basis_energy == pytest.approx(0.0)
    assert spec.basis_energy_rotation == pytest.approx(0.0)
    assert spec.basis_energy_color == pytest.approx(0.0)
    assert spec.uv_diffuse == pytest.approx(0.0)
    assert spec.uv_diffuse_residual is False
    assert spec.uv_diffuse_position == pytest.approx(0.0)
    assert spec.uv_diffuse_scale == pytest.approx(0.0)
    assert spec.uv_diffuse_opacity == pytest.approx(0.0)
    assert spec.visibility_frames == 96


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


def test_freeze_and_scale_cap_are_stage_defaults(tmp_path) -> None:
    s = build_settings(_args(), _cfg(tmp_path))
    assert s.frozen_groups == ()
    assert s.scale_cap_mm == pytest.approx(0.0)
    assert s.scale_cap_normal_mm == pytest.approx(0.0)
    assert s.scale_min_mm == pytest.approx(0.0)
    assert s.scale_min_normal_mm == pytest.approx(0.0)
    assert s.opacity_min == pytest.approx(0.0)
    assert s.offset_cap_normal_mm == pytest.approx(0.0)
    assert s.offset_cap_tangent_mm == pytest.approx(0.0)


def test_freeze_and_scale_cap_can_be_overridden(tmp_path) -> None:
    from live3dgsavatar.training.plans import ALL_GROUPS

    cfg = _cfg(tmp_path, train={"pipeline": {
        "freeze": {"xyz": True, "rotation_b": True},
        "scale_cap_mm": 2.0, "scale_cap_normal_mm": 1.0,
        "scale_min_mm": 0.05, "scale_min_normal_mm": 0.04,
        "opacity_min": 0.01,
        "offset_cap_normal_mm": 2.0, "offset_cap_tangent_mm": 1.5}})
    s = build_settings(_args(), cfg)
    assert s.frozen_groups == ("xyz", "rotation_b")
    assert "xyz" not in s.parameter_plan.groups
    assert "rotation_b" not in s.parameter_plan.groups
    assert set(s.parameter_plan.groups) == set(ALL_GROUPS) - {"xyz", "rotation_b"}
    assert s.scale_cap_mm == pytest.approx(2.0)
    assert s.scale_cap_normal_mm == pytest.approx(1.0)
    assert s.scale_min_mm == pytest.approx(0.05)
    assert s.scale_min_normal_mm == pytest.approx(0.04)
    assert s.opacity_min == pytest.approx(0.01)
    assert s.offset_cap_normal_mm == pytest.approx(2.0)
    assert s.offset_cap_tangent_mm == pytest.approx(1.5)


def test_cli_freeze_family_expands_to_base_and_basis(tmp_path) -> None:
    """旧的调用方开关仍冻结整个几何族（xyz+xyz_b / rotation+rotation_b）。"""
    s = build_settings(_args(freeze_xyz=True, freeze_rotation=True),
                       _cfg(tmp_path))
    assert s.frozen_groups == (
        "xyz", "rotation", "xyz_b", "rotation_b")


def test_l1_comes_from_stage_template(tmp_path) -> None:
    s = build_settings(_args(), _cfg(tmp_path))
    assert s.l1_weight == pytest.approx(1.0)
    cfg = _cfg(tmp_path, **{"train.pipeline.l1": 0.35})
    assert build_settings(_args(), cfg).l1_weight == pytest.approx(0.35)


def test_update_front_only_comes_from_config(tmp_path) -> None:
    # 当前 clean baseline 默认关闭前后表面分离；实例/覆盖仍可开启。
    s = build_settings(_args(), _cfg(tmp_path))
    assert s.update_front_only is False
    cfg = _cfg(tmp_path, **{"train.pipeline.update_front_only": True})
    assert build_settings(_args(), cfg).update_front_only is True


def test_soft_front_only_comes_from_config(tmp_path) -> None:
    s = build_settings(_args(), _cfg(tmp_path))
    assert s.soft_front_only is False
    cfg = _cfg(tmp_path, **{"train.pipeline.soft_front_only": True})
    assert build_settings(_args(), cfg).soft_front_only is True


def test_front_modes_are_mutually_exclusive(tmp_path) -> None:
    cfg = _cfg(tmp_path, **{
        "train.pipeline.update_front_only": True,
        "train.pipeline.soft_front_only": True,
    })
    with pytest.raises(SystemExit, match="不能同时启用"):
        build_settings(_args(), cfg)


def test_novel_view_spike_comes_from_config(tmp_path) -> None:
    s = build_settings(_args(), _cfg(tmp_path))
    assert s.nv_spike == 0.0
    cfg = _cfg(tmp_path, **{
        "train.pipeline.novel_view.spike_weight": 0.2,
        "train.pipeline.novel_view.spike_radius": 3,
    })
    s = build_settings(_args(), cfg)
    assert s.nv_spike == pytest.approx(0.2)
    assert s.nv_spike_radius == 3
    assert s.nv_enabled is True


def test_repair_stage_is_a_clean_baseline(tmp_path) -> None:
    from live3dgsavatar.pipeline.stages import load_stage

    cfg = _cfg(tmp_path)
    apply_recipe(cfg, load_stage("repair"))
    s = build_settings(_args(), cfg)
    assert s.update_front_only is False
    spec = GeometrySpec.from_config(cfg)
    assert not spec.active
    assert spec.offset_smooth == pytest.approx(0.0)
    assert spec.scale_smooth == pytest.approx(0.0)
    assert spec.scale_soft == pytest.approx(0.0)
    assert spec.color_smooth == pytest.approx(0.0)
    assert spec.basis_energy == pytest.approx(0.0)
    assert spec.basis_energy_rotation == pytest.approx(0.0)
    assert spec.basis_energy_color == pytest.approx(0.0)
