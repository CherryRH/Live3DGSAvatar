"""统一模型入口脚本与配方（`train_unified.sh` + `configs/train_unified.yaml`）。

这条流水线的关键是**初始权重的来源**：头层必须用一个真实训练好的纯头模型
（默认 `base`，它是仓库基准配方，也是修复图与 `avatar` 的来源），躯干层用独立
训练的静态躯干。合并 → 续训 → 装入，一条命令做完。
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "train_unified.sh"
RECIPE = REPO_ROOT / "configs" / "train_unified.yaml"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=str(REPO_ROOT),
                          capture_output=True, text=True, check=False)


def _recipe() -> dict:
    return yaml.safe_load(RECIPE.read_text(encoding="utf-8")) or {}


def test_recipe_defaults_to_base_head_and_torso_layer() -> None:
    data = _recipe()
    assert data["recipe"] == "unified"
    # 头层用仓库基准纯头模型（用户指定：基于 base，avatar 也以 base 为基础）
    assert data["head_work"] == "base"
    assert data["torso_work"] == "torso_regions"
    assert data["iterations"] > 0
    assert data["densify"] is True
    assert len(data["densify_shares"]) == 2
    # 几何优先的默认：躯干几何可动 + 低学习率（正面 PSNR 换角度稳定性）
    assert data["free_static_geometry"] is True
    assert 0.0 < data["lr_scale"] < 1.0


def test_script_help_lists_the_three_steps() -> None:
    p = _run("--help")
    assert p.returncode == 0
    for token in ("合并", "续训", "装入", "--head-work", "--work-name"):
        assert token in p.stdout, token


def test_script_requires_subject() -> None:
    p = _run()
    assert p.returncode == 2
    assert "--subject" in p.stderr


def test_script_reports_missing_head_model() -> None:
    """头层模型不存在时明确报错，并指出该先训哪个配方。"""
    p = _run("--subject", "__no_such_subject__", "--no-eval")
    assert p.returncode == 2
    assert "头层模型不存在" in p.stderr
    assert "train_" in p.stderr


def test_script_does_not_hardcode_recipe_values() -> None:
    """步数/加密参数必须来自配方，不能写死在脚本里。"""
    body = SCRIPT.read_text(encoding="utf-8")
    assert "RECIPE_ITERATIONS" in body
    assert "RECIPE_DENSIFY" in body
    assert "5500" not in body
    assert "--densify-shares 0.35" not in body
    assert "RECIPE_LR_SCALE" in body
    assert "RECIPE_FREE_STATIC_GEOMETRY" in body


def test_script_merges_into_dedicated_init_work() -> None:
    """合并产物单独放 `<work>_init`，不被续训覆盖，A/B 时可回看。"""
    body = SCRIPT.read_text(encoding="utf-8")
    assert "RECIPE_INIT_SUFFIX" in body
    # 续训结果直接落在 <work>（同名覆盖），init 单独保留；不再有 promote 名字
    assert '--work-name "$WORK"' in body
    # 不再把名字当 promote 参数传给训练器（CLI 里只作为 --work-name 的别名保留）
    assert '--promote-name "$WORK"' not in body
