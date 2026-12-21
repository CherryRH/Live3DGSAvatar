"""配方 → 配置的映射：**每个键都必须有落点**。

这条测试守的是 P1 的成果：参数只剩一条路径（`configs/*.yaml` → `settings`）。
以前的实现是手写白名单 + shell 展开，出现过的真实故障是：

- 配方里写了 `supervision.repair.schedule: ratio`，但映射表没登记 → 直接跑 `train.py`
  时静默用 `none`；
- 拼错键名（`ssim_weigth`）不会报错，只是静默不生效。

现在：未登记的键直接 `SystemExit`，且所有配方文件在测试里被枚举一遍。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: E402, F401

from live3dgsavatar.config import load_config  # noqa: E402
from live3dgsavatar.pipeline import apply_recipe  # noqa: E402


RECIPES = [REPO_ROOT / "configs" / "fit_template.yaml",
           REPO_ROOT / "configs" / "repair_template.yaml",
           REPO_ROOT / "configs" / "fit_front.yaml",
           REPO_ROOT / "configs" / "repair_front.yaml"] + \
    sorted((REPO_ROOT / "configs" / "instances").glob("*.yaml"))


def _recipe(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def test_every_recipe_key_has_a_mapping() -> None:
    """每个配方都必须能完整走通登记表（未知键会直接 SystemExit）。"""
    for path in RECIPES:
        cfg = load_config()
        apply_recipe(cfg, _recipe(path))


def test_apply_recipe_rejects_unknown_key() -> None:
    cfg = load_config()
    with pytest.raises(SystemExit, match="未登记的键"):
        apply_recipe(cfg, {"recipe": "avatar", "ssim_weigth": 0.1})


def test_apply_recipe_lands_values_on_documented_paths() -> None:
    cfg = load_config()
    apply_recipe(cfg, {
        "recipe": "probe",
        "training": {
            "loop": {"iterations": 1234},
            "optimization": {
                "lr": {"xyz": {
                    "start": 2e-4, "final": 2e-5, "steps": 30000}},
                "freeze": {"xyz": True},
                "update_front_only": True,
            },
            "split": {"test_ratio": 0.2},
            "merge_tex": 384,
        },
        "supervision": {
            "photometric": {"l1": 0.5, "ssim": 0.33},
            "mask": {"kind": "full"},
            "alpha": {"weight": 0.1, "outside": 0.2},
            "novel_view": {"spill_weight": 0.07},
            "repair": {"schedule": "linear"},
        },
        "regularization": {
            "shared": {
                "loss_start": 10,
                "neighbors": 5,
                "skin_offset_mm": 8.0,
                "color_sigma": 0.2,
                "diffusion": {"every": 400, "steps": 8, "start": 200},
            },
            "position": {
                "loss": {"smooth": 0.002, "smooth_normal": 3e-4},
                "constraint": {"normal_mm": 3.0},
                "post_step": {"diffuse": 0.8},
            },
            "scale": {"loss": {"soft": 0.4},
                      "constraint": {"min_tangent_mm": 0.05,
                                     "min_normal_mm": 0.04},
                      "post_step": {"diffuse": 0.7}},
            "opacity": {"constraint": {"min": 0.01},
                        "post_step": {"diffuse": 0.6}},
            "color": {"loss": {"smooth": 0.05},
                      "post_step": {"diffuse": 0.5, "residual": False}},
            "basis": {"loss": {"energy": 0.01, "rotation": 0.2,
                               "color": 0.9}},
        },
    })
    assert cfg.get("train.pipeline.iterations") == 1234
    assert cfg.get("train.pipeline.l1") == pytest.approx(0.5)
    assert cfg.get("train.pipeline.ssim_weight") == pytest.approx(0.33)
    assert cfg.get("train.pipeline.novel_view.spill_weight") == pytest.approx(0.07)
    assert cfg.get("train.pipeline.repair.schedule") == "linear"
    assert cfg.get("train.pipeline.lr.xyz.start") == pytest.approx(2e-4)
    assert cfg.get("train.pipeline.lr.xyz.final") == pytest.approx(2e-5)
    assert cfg.get("train.pipeline.merge_tex") == 384
    assert cfg.get("train.pipeline.freeze.xyz") is True
    assert cfg.get("train.pipeline.update_front_only") is True
    assert cfg.get("train.pipeline.test_ratio") == pytest.approx(0.2)
    assert cfg.get("train.pipeline.mask.kind") == "full"
    assert cfg.get("train.pipeline.mask.outside_alpha") == pytest.approx(0.2)
    assert cfg.get("train.pipeline.geometry.start") == 10
    assert cfg.get("train.pipeline.geometry.neighbors") == 5
    assert cfg.get("train.pipeline.geometry.skin_offset_mm") == pytest.approx(8.0)
    assert cfg.get("train.pipeline.geometry.color_sigma") == pytest.approx(0.2)
    assert cfg.get("train.pipeline.geometry.offset_smooth") == pytest.approx(0.002)
    assert cfg.get("train.pipeline.geometry.offset_smooth_normal") == pytest.approx(3e-4)
    assert cfg.get("train.pipeline.geometry.uv_diffuse") == pytest.approx(0.5)
    assert cfg.get("train.pipeline.geometry.uv_diffuse_position") == pytest.approx(0.8)
    assert cfg.get("train.pipeline.geometry.uv_diffuse_scale") == pytest.approx(0.7)
    assert cfg.get("train.pipeline.geometry.uv_diffuse_opacity") == pytest.approx(0.6)
    assert cfg.get("train.pipeline.geometry.uv_diffuse_every") == 400
    assert cfg.get("train.pipeline.geometry.uv_diffuse_steps") == 8
    assert cfg.get("train.pipeline.geometry.uv_diffuse_start") == 200
    assert cfg.get("train.pipeline.geometry.uv_diffuse_residual") is False
    assert cfg.get("train.pipeline.geometry.color_smooth") == pytest.approx(0.05)
    assert cfg.get("train.pipeline.geometry.basis_energy") == pytest.approx(0.01)
    assert cfg.get("train.pipeline.geometry.basis_energy_rotation") == pytest.approx(0.2)
    assert cfg.get("train.pipeline.geometry.basis_energy_color") == pytest.approx(0.9)
    assert cfg.get("train.pipeline.offset_cap_normal_mm") == pytest.approx(3.0)
    assert cfg.get("train.pipeline.geometry.scale_soft") == pytest.approx(0.4)
    assert cfg.get("train.pipeline.scale_min_mm") == pytest.approx(0.05)
    assert cfg.get("train.pipeline.scale_min_normal_mm") == pytest.approx(0.04)
    assert cfg.get("train.pipeline.opacity_min") == pytest.approx(0.01)


def test_nested_block_rejects_unknown_keys() -> None:
    """嵌套块拼错键必须报错（评审 2.2）。"""
    cfg = load_config()
    with pytest.raises(SystemExit, match="未登记的键"):
        apply_recipe(cfg, {"supervision": {
            "mask": {"kind": "full", "kindd": "typo"}}})


def test_unknown_parameter_domain_is_rejected() -> None:
    cfg = load_config()
    with pytest.raises(SystemExit, match="未登记的"):
        apply_recipe(cfg, {"regularization": {
            "geometry": {"position": {"loss": {"smoth": 1.0}}}}})


def test_missing_required_key_stops_early() -> None:
    """没有任何阶段默认值时，缺 `iterations` 必须直接报错。"""
    from live3dgsavatar.config import Config
    from live3dgsavatar.pipeline.context import TrainContext
    from live3dgsavatar.pipeline.settings import build_settings

    with pytest.raises(SystemExit, match="训练参数缺失"):
        build_settings(TrainContext(subject="u1", work_name="fit"),
                       Config({"paths": {"data_root": "/tmp"}}))
