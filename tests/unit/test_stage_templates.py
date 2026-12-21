"""阶段参数模板：`configs/{fit,repair}_template.yaml` 必须**自足**。

设计约束（2026-12-13）：
- 头层训练只读阶段模板 + 实例覆盖，不再把 `configs/train.yaml` 当可覆盖模板；
- 因此模板必须能单独喂出完整的 `TrainSettings`（清空 `train.pipeline` 后结果不变）；
- 变体（如"rgb 效果"）是实例覆盖，不是第四份模板。
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: E402, F401

from live3dgsavatar.config import load_config  # noqa: E402
from live3dgsavatar.pipeline.settings import build_settings  # noqa: E402
from live3dgsavatar.pipeline.stages import (STAGE_NAMES, apply_stage,  # noqa: E402
                                            load_stage, stage_path)


def _args(stage: str):
    from live3dgsavatar.pipeline.context import TrainContext

    return TrainContext(subject="u1", work_name=stage)


def _settings(stage: str, *, instance: dict | None = None, bare: bool = False):
    cfg = load_config()
    if bare:
        # 模拟"没有 train.yaml 兜底"：只留开关，其余全靠阶段模板
        cfg.set("train.pipeline", {"enabled": True})
    apply_stage(cfg, stage, instance)
    return build_settings(_args(stage), cfg)


def test_stage_files_exist_and_parse() -> None:
    assert set(STAGE_NAMES) == {"fit", "repair"}
    for stage in STAGE_NAMES:
        assert stage_path(stage).is_file(), stage
        payload = load_stage(stage)
        assert isinstance(payload, dict) and payload, stage
        # 每个键都必须能被 apply_recipe 识别（未登记会 SystemExit）
        cfg = load_config()
        apply_stage(cfg, stage)


def test_stage_templates_are_self_sufficient() -> None:
    """清空 `train.pipeline` 后，阶段模板必须仍然产出一模一样的设置。"""
    for stage in ("fit", "repair"):
        normal = _settings(stage)
        bare = _settings(stage, bare=True)
        diff = [name for name in normal.__dataclass_fields__
                if getattr(normal, name) != getattr(bare, name)]
        assert not diff, f"{stage} 依赖 train.yaml 兜底：{diff}"


def test_fit_defaults_are_the_full_mask_recipe() -> None:
    settings = _settings("fit")
    assert settings.mask.kind == "full" and settings.mask.dilate == 0
    assert settings.iterations == 20000
    assert settings.ssim_weight == pytest.approx(0.1)
    assert not settings.nv_enabled, "稳定配置默认关闭 novel-view 监督"


def test_repair_lr_scale_is_in_the_parsed_plan() -> None:
    settings = _settings("repair")
    xyz = settings.parameter_plan.groups["xyz"]
    assert xyz.lr == pytest.approx(0.0002 * 0.2)
    assert xyz.final_lr == pytest.approx(0.00002 * 0.2)
    assert settings.parameter_plan.groups["rotation"].lr == pytest.approx(
        0.005 * 0.2)


def test_repair_external_pseudo_gt_settings() -> None:
    settings = _settings("repair", instance={"supervision": {"repair": {
        "source": "external",
        "external_dir": "tmp/fake_video_labels",
        "motion": "orbit",
    }}})
    assert settings.repair_source == "external"
    assert settings.repair_external_dir == str(
        REPO_ROOT / "tmp" / "fake_video_labels")
    assert settings.repair_motion == "orbit"


def test_repair_source_and_motion_are_validated() -> None:
    with pytest.raises(SystemExit, match="source"):
        _settings("repair", instance={"supervision": {"repair": {
            "source": "bogus"}}})
    with pytest.raises(SystemExit, match="motion"):
        _settings("repair", instance={"supervision": {"repair": {
            "source": "syncfix", "motion": "orbit"}}})
    with pytest.raises(SystemExit, match="external_dir"):
        _settings("repair", instance={"supervision": {"repair": {
            "source": "external"}}})


def test_instance_overrides_only_what_it_names() -> None:
    """块覆盖是合并：只改自己写到的键，其余沿用 fit 模板。"""
    instance = {
        "supervision": {
            "mask": {"kind": "full"},
            "novel_view": {"spill_weight": 0.0},
        },
    }
    settings = _settings("fit", instance=instance)
    assert settings.mask.kind == "full"
    assert settings.mask.dilate == 0, "实例只改 kind，外扩半径仍取模板"
    assert settings.nv_spill == 0.0
    assert settings.alpha_weight == pytest.approx(0.2), "未覆盖的键沿用模板"
    assert settings.iterations == 20000, "未覆盖的键要沿用模板"


def test_fit_rgb_instance_is_the_full_mask_variant() -> None:
    """仓库里的 fit_rgb 实例保持全图 mask、关 spill/几何正则。"""
    from live3dgsavatar.training.geometry_reg import GeometrySpec

    instance = yaml.safe_load(
        (REPO_ROOT / "configs" / "instances" / "fit_rgb.yaml").read_text(
            encoding="utf-8"))
    settings = _settings("fit", instance=instance)
    assert settings.mask.kind == "full"
    assert settings.mask.dilate == 0, "实例只改 kind，外扩半径仍取模板"
    assert settings.nv_spill == 0.0
    assert settings.alpha_weight == pytest.approx(0.2)
    cfg = load_config()
    apply_stage(cfg, "fit", instance)
    assert GeometrySpec.from_config(cfg).active is False


def test_fit_template_declares_structure_and_repair_does_not() -> None:
    fit = load_stage("fit")
    assert "structure" in fit and "model_config" not in fit
    assert int(fit["structure"]["tex_size"]) > 0
    repair = load_stage("repair")
    assert "structure" not in repair and "model_config" not in repair


def test_stage_template_must_be_complete() -> None:
    """删掉 `iterations` 必须报错，而不是静默落到 50000（评审 2.2）。"""
    from live3dgsavatar.pipeline.stages import _validate

    recipe = copy.deepcopy(load_stage("fit"))
    recipe["training"]["loop"].pop("iterations")
    try:
        _validate("fit", recipe)
    except SystemExit as exc:
        assert "iterations" in str(exc)
    else:  # pragma: no cover - 防回归
        raise AssertionError("缺键必须报错")
    _validate("fit", load_stage("fit"))          # 完整模板应通过


def test_fit_structure_comes_from_template_and_instance() -> None:
    from live3dgsavatar.avatar import fit_structure

    base = fit_structure()
    assert int(base["tex_size"]) > 0
    overridden = fit_structure({"structure": {"tex_size": 128}})
    assert overridden["tex_size"] == 128
    assert overridden["num_basis_in"] == base["num_basis_in"]


def test_repair_cannot_declare_or_override_structure(tmp_path) -> None:
    from live3dgsavatar.avatar import fit_structure
    from live3dgsavatar.pipeline.stages import apply_stage

    cfg = load_config()
    with pytest.raises(SystemExit, match="structure"):
        apply_stage(cfg, "repair", {"structure": fit_structure()})
