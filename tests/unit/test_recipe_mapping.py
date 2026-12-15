"""配方 → 配置的映射：**每个键都必须有落点**。

这条测试守的是 P1 的成果：参数只剩一条路径（`configs/*.yaml` → `settings`）。
以前的实现是手写白名单 + shell 展开，出现过的真实故障是：

- 配方里写了 `repair_schedule: ratio`，但映射表没登记 → 直接跑 `train.py`
  时静默用 `none`；
- 拼错键名（`ssim_weigth`）不会报错，只是静默不生效。

现在：未登记的键直接 `SystemExit`，且所有配方文件在测试里被枚举一遍。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: E402, F401

from live3dgsavatar.config import load_config  # noqa: E402
from live3dgsavatar.pipeline import apply_recipe  # noqa: E402
from live3dgsavatar.pipeline.settings import (_RECIPE_META,  # noqa: E402
                                              _RECIPE_TO_CFG)

RECIPES = [REPO_ROOT / "configs" / "fit_template.yaml",
           REPO_ROOT / "configs" / "repair_template.yaml"] + \
    sorted((REPO_ROOT / "configs" / "instances").glob("*.yaml"))


def _recipe(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def test_every_recipe_key_has_a_mapping() -> None:
    known = set(_RECIPE_TO_CFG) | set(_RECIPE_META)
    problems: list[str] = []
    for path in RECIPES:
        unknown = sorted(set(_recipe(path)) - known)
        if unknown:
            problems.append(f"{path.name}: {unknown}")
    assert not problems, (
        "配方里有未登记的键（新参数要在 _RECIPE_TO_CFG 里加一行）：\n  "
        + "\n  ".join(problems))


def test_apply_recipe_rejects_unknown_key() -> None:
    cfg = load_config()
    with pytest.raises(SystemExit, match="未登记的键"):
        apply_recipe(cfg, {"recipe": "avatar", "ssim_weigth": 0.1})


def test_apply_recipe_lands_values_on_documented_paths() -> None:
    cfg = load_config()
    apply_recipe(cfg, {"recipe": "probe", "iterations": 1234,
                       "ssim_weight": 0.33, "spill_weight": 0.07,
                       "family": "avatar", "repair_schedule": "linear",
                       "xyz_lr": 2e-4, "merge_tex": 384})
    assert cfg.get("train.pipeline.iterations") == 1234
    assert cfg.get("train.pipeline.ssim_weight") == pytest.approx(0.33)
    assert cfg.get("train.pipeline.novel_view.spill_weight") == pytest.approx(0.07)
    assert cfg.get("train.pipeline.repair.schedule") == "linear"
    assert cfg.get("train.pipeline.xyz_lr") == pytest.approx(2e-4)
    assert cfg.get("train.pipeline.merge_tex") == 384




def test_nested_block_rejects_unknown_keys() -> None:
    """嵌套块拼错键必须报错（评审 2.2）。"""
    cfg = load_config()
    with pytest.raises(SystemExit, match="未登记的键"):
        apply_recipe(cfg, {"mask": {"kind": "full", "kindd": "typo"}})


def test_missing_required_key_stops_early() -> None:
    """没有任何阶段默认值时，缺 `iterations` 必须直接报错。"""
    from live3dgsavatar.config import Config
    from live3dgsavatar.pipeline.context import TrainContext
    from live3dgsavatar.pipeline.settings import build_settings

    with pytest.raises(SystemExit, match="训练参数缺失"):
        build_settings(TrainContext(subject="u1", work_name="fit"),
                       Config({"paths": {"data_root": "/tmp"}}))
