"""统一模型入口脚本与配方（`train_unified.sh` + `configs/train_unified.yaml`）。

这条流水线的关键是**初始权重的来源**：头层用 surface 内训练好的纯头模型
（默认 `avatar`），躯干层由 torso_asset 初始化。合并 → 续训 → 装入，
一条命令做完。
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


def test_recipe_defaults_to_avatar_head_and_static_torso() -> None:
    data = _recipe()
    from live3dgsavatar.pipeline import get_family

    assert data["recipe"] == "unified"
    assert get_family("unified").head == "avatar"
    # 躯干不再写死 work：空串表示按当前 work 生成 `<work>_torso`
    # （用 "" 而不是 null：shell 通过 `show_config --get` 读它，null 会被当成缺键）。
    assert data["torso_work"] == ""
    assert data["torso_rings"] == 0          # 保留完整上半身
    assert data["torso_tex"] == 256          # 躯干采样 256²
    # 拟合每环半宽是默认路径；焊接默认关（见 docs/ISSUES.md）。
    assert data["torso_fit"] is False
    assert data["iterations"] > 0
    assert data["densify"] is False  # 当前先关 densify，隔离几何问题
    assert data["tex_size"] >= 384           # 头 512² + 躯干 256² 的容量
    assert len(data["densify_shares"]) == 2
    # 躯干是静态几何：默认冻结 xyz/scaling/rotation。
    assert data["free_static_geometry"] is False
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
    """训练参数只来自配方：脚本不展开配方、不写数值、不重复默认值。"""
    body = SCRIPT.read_text(encoding="utf-8")
    # 旧的"配方导出成 shell 变量"路径已删除：参数只经 settings 解析。
    assert "RECIPE_" not in body
    assert "show_recipe" not in body
    assert "--iterations" not in body
    assert "--lr-scale" not in body
    assert "--densify-shares" not in body
    assert "5500" not in body
    # 结构/资产参数也只能从配置读
    assert "show_config.py" in body and "--get" in body


def test_script_merges_into_dedicated_init_work() -> None:
    """合并产物单独放 `<work>_init`，不被续训覆盖，A/B 时可回看。"""
    body = SCRIPT.read_text(encoding="utf-8")
    assert "train.pipeline.init_suffix" in body
    # 续训结果直接落在 <work>（同名覆盖），init 单独保留；不再有 promote 名字
    assert '--work-name "$WORK"' in body
    # 不再把名字当 promote 参数传给训练器（CLI 里只作为 --work-name 的别名保留）
    assert '--promote-name "$WORK"' not in body
