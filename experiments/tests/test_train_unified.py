"""统一模型入口（`scripts/train_unified.py` + `unified/`）的离线测试。

不需要 GPU：只验证"命令行 → 设置"、"设置 → 归属/梯度分配"和入口的拒绝
清单。真正跑训练由 `docs/UNIFIED.md` 里的对照实验覆盖。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from script_loader import load_script

from live3dgsavatar.config import Config, load_config
from live3dgsavatar.core.avatar import AvatarConfig, GaussianAvatar
from live3dgsavatar.core.deform.bind import Binding
from experiments.unified import pipeline as unified_pipeline
from experiments.unified.policy import FaceSplit, StaticPolicy
from experiments.unified.settings import build_unified_settings

SCRIPT = "train_unified.py"
BASE_ARGV = ["--subject", "user1", "--work-name", "unified"]


def _parse(argv=None, **overrides):
    argv = BASE_ARGV + list(argv or [])
    a = load_script(SCRIPT).parse_args(argv)
    for name, value in overrides.items():
        setattr(a, name, value)
    return a


def _cfg(tmp_path: Path, **overrides) -> Config:
    data = {
        "subject": "user1",
        "work_name": "unified",
        "paths": {"data_root": str(tmp_path / "datasets"),
                  "models_dir": str(tmp_path / "models"),
                  "output_dir": str(tmp_path / "output")},
        "train": {"pipeline": {"iterations": 100, "batch_size": 2,
                               "test_ratio": 0.3, "enabled": True}},
    }
    cfg = Config(data)
    from live3dgsavatar.pipeline.stages import apply_stage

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


def _touch_static_mesh(tmp_path: Path, work: str = "unified") -> Path:
    path = tmp_path / "models" / "user1" / work / "static_mesh.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"stub")
    return path


# --------------------------------------------------------------- 命令行 --


def test_cli_exposes_unified_flags() -> None:
    a = _parse()
    assert a.static_mesh is None
    assert a.no_freeze_static is False
    b = _parse(["--static-mesh", "m.npz", "--no-freeze-static",
                "--iterations", "7"])
    assert str(b.static_mesh) == "m.npz" and b.no_freeze_static is True
    # 共用开关仍在（不是另写了一份 parser）
    assert b.iterations == 7 and b.subject == "user1"


def test_repo_config_still_loads() -> None:
    # 入口用 load_config() 而不是自己读 YAML；这里只确认它没被参数解析带坏
    cfg = load_config()
    assert bool(cfg.get("train.pipeline.enabled", True))


# --------------------------------------------------------------- 设置 --


def test_static_mesh_found_in_work_dir(tmp_path) -> None:
    mesh = _touch_static_mesh(tmp_path)
    s = build_unified_settings(_parse(), _cfg(tmp_path))
    assert s.static_mesh == mesh
    assert s.policy.freeze_static is True
    assert s.require_static_mesh() == mesh


def test_explicit_static_mesh_wins(tmp_path) -> None:
    explicit = tmp_path / "elsewhere.npz"
    explicit.write_bytes(b"stub")
    s = build_unified_settings(
        _parse(["--static-mesh", str(explicit)]), _cfg(tmp_path))
    assert s.static_mesh == explicit


def test_missing_static_mesh_is_reported_actionably(tmp_path) -> None:
    s = build_unified_settings(_parse(), _cfg(tmp_path))
    assert s.static_mesh is None
    with pytest.raises(SystemExit, match="static_mesh.npz"):
        s.require_static_mesh()


def test_missing_explicit_static_mesh_is_reported(tmp_path) -> None:
    with pytest.raises(SystemExit, match="--static-mesh 不存在"):
        build_unified_settings(
            _parse(["--static-mesh", str(tmp_path / "nope.npz")]),
            _cfg(tmp_path))


def test_no_freeze_static_flag_reaches_policy(tmp_path) -> None:
    _touch_static_mesh(tmp_path)
    s = build_unified_settings(_parse(["--no-freeze-static"]), _cfg(tmp_path))
    assert s.policy.freeze_static is False


def test_settings_do_not_clone_common_defaults(tmp_path) -> None:
    """统一模型不重写通用参数 —— 改动 train.yaml 必须同样生效。"""
    _touch_static_mesh(tmp_path)
    cfg = _cfg(tmp_path)
    cfg.set("train.pipeline.iterations", 4321)
    s = build_unified_settings(_parse(iterations=None), cfg)
    assert s.train.iterations == 4321


# ------------------------------------------------------------- 拒绝清单 --


def _settings(tmp_path):
    _touch_static_mesh(tmp_path)
    return build_unified_settings(_parse(), _cfg(tmp_path))


def test_rejects_layered_training(tmp_path) -> None:
    s = _settings(tmp_path)
    s = replace(s, train=replace(s.train, layer="head"))
    with pytest.raises(SystemExit, match="不接受 --layer"):
        unified_pipeline._reject(_parse(), s)


def test_rejects_geometry_init_stage(tmp_path) -> None:
    s = _settings(tmp_path)
    s = replace(s, train=replace(s.train, stage="hard_surface"))
    with pytest.raises(SystemExit, match="hard_surface"):
        unified_pipeline._reject(_parse(), s)


def test_rejects_repair_dir(tmp_path) -> None:
    s = _settings(tmp_path)
    with pytest.raises(SystemExit, match="repair-dir"):
        unified_pipeline._reject(_parse(repair_dir=tmp_path), s)


def test_densify_flags_reach_settings(tmp_path) -> None:
    """配额加密的开关与参数都来自命令行/配置，不写在代码里。"""
    _touch_static_mesh(tmp_path)
    s = build_unified_settings(
        _parse(["--densify", "--densify-every", "200",
                "--densify-count", "500", "--densify-shares", "0.3", "0.7",
                "--densify-prune-opacity", "0.02"]), _cfg(tmp_path))
    d = s.policy.densify
    assert d.enabled and d.every == 200 and d.budget == 500
    assert d.shares == (0.3, 0.7)
    assert d.prune_opacity == pytest.approx(0.02)


def test_alpha_weight_defaults_for_unified(tmp_path) -> None:
    """统一模型默认带 alpha 监督：没有它，漂到轮廓外的高斯会被训成画背景。"""
    _touch_static_mesh(tmp_path)
    cfg = _cfg(tmp_path, train={"pipeline": {"iterations": 100, "batch_size": 2,
                                             "test_ratio": 0.3, "enabled": True,
                                             "unified": {"alpha_weight": 0.1}}})
    assert build_unified_settings(_parse(), cfg).policy.alpha_weight == pytest.approx(0.1)
    # 命令行优先
    assert build_unified_settings(_parse(alpha_weight=0.2), cfg) \
        .policy.alpha_weight == pytest.approx(0.2)


def test_free_geometry_flag_reaches_policy(tmp_path) -> None:
    _touch_static_mesh(tmp_path)
    s = build_unified_settings(_parse(["--free-static-geometry"]),
                               _cfg(tmp_path))
    assert s.policy.free_static_geometry is True
    assert build_unified_settings(_parse(), _cfg(tmp_path)).policy.free_static_geometry is False


def test_offset_cap_defaults_to_off_and_takes_cli(tmp_path) -> None:
    _touch_static_mesh(tmp_path)
    assert build_unified_settings(_parse(), _cfg(tmp_path)).policy.offset_cap_mm == 0.0
    assert build_unified_settings(_parse(offset_cap_mm=6.0),
                                  _cfg(tmp_path)).policy.offset_cap_mm == 6.0


def test_densify_off_by_default_and_can_be_disabled(tmp_path) -> None:
    _touch_static_mesh(tmp_path)
    assert not build_unified_settings(_parse(), _cfg(tmp_path)).policy.densify.enabled
    on = build_unified_settings(_parse(["--densify"]), _cfg(tmp_path))
    off = build_unified_settings(_parse(["--densify", "--no-densify"]),
                                 _cfg(tmp_path))
    assert on.policy.densify.enabled and not off.policy.densify.enabled


def test_accepts_plain_unified_run(tmp_path) -> None:
    unified_pipeline._reject(_parse(), _settings(tmp_path))


# --------------------------------------------------------- 归属与冻结 --


def _avatar(face_ids, k: int = 2) -> GaussianAvatar:
    n = len(face_ids)
    binding = Binding(
        face_id=torch.tensor(face_ids, dtype=torch.long),
        face_bary=torch.tensor([[1.0, 0.0, 0.0]] * n),
        valid_mask=torch.ones(n, dtype=torch.bool))
    return GaussianAvatar(
        AvatarConfig(tex_size=8, num_basis_in=8, num_basis_blend=k,
                     mlp_hidden=()), binding)


def test_face_split_subtracts_static_faces() -> None:
    scene = SimpleNamespace(static=SimpleNamespace(num_faces=1200))
    split = FaceSplit.of(scene, 11232)
    assert (split.flame, split.static, split.total) == (10032, 1200, 11232)
    assert FaceSplit.of(SimpleNamespace(static=None), 10).static == 0


def test_face_split_rejects_missing_composite() -> None:
    scene = SimpleNamespace(static=SimpleNamespace(num_faces=1200))
    with pytest.raises(ValueError, match="复合拓扑"):
        FaceSplit.of(scene, 1200)


def test_static_policy_freezes_torso_rows_only() -> None:
    avatar = _avatar([0, 0, 0, 1, 1])
    for name in ("xyz", "scaling", "rotation", "xyz_b", "rotation_b", "color_b",
                 "color", "opacity"):
        param = getattr(avatar, name)
        param.grad = torch.ones_like(param)
    lines: list[str] = []
    policy = StaticPolicy(avatar, FaceSplit(flame=1, static=2), enabled=True,
                          print_fn=lines.append)
    assert policy.n_static == 2
    assert "2/5 个高斯绑在躯干上" in lines[0]
    hook = policy.post_step()
    assert hook is not None
    hook()
    for name in ("xyz", "scaling", "rotation"):
        assert float(getattr(avatar, name).grad[[0, 1, 2]].abs().sum()) > 0.0
        assert float(getattr(avatar, name).grad[[3, 4]].abs().sum()) == 0.0
    for name in ("xyz_b", "rotation_b", "color_b"):
        grad = getattr(avatar, name).grad
        assert float(grad[:, [3, 4]].abs().sum()) == 0.0
        assert float(grad[:, [0, 1, 2]].abs().sum()) > 0.0
    # 颜色/不透明度照学
    assert float(avatar.color.grad.abs().sum()) > 0.0
    assert float(avatar.opacity.grad.abs().sum()) > 0.0


def test_static_policy_restores_geometry_after_step() -> None:
    """只清梯度挡不住 Adam：post_step 必须把静态段参数写回。"""
    avatar = _avatar([0, 0, 1, 1])
    policy = StaticPolicy(avatar, FaceSplit(flame=1, static=1), enabled=True,
                          print_fn=lambda _line: None)
    names = ("xyz", "scaling", "rotation", "xyz_b", "rotation_b", "color_b")
    before = {name: getattr(avatar, name).detach().clone() for name in names}
    color_before = avatar.color.detach().clone()
    with torch.no_grad():
        for name in names:
            getattr(avatar, name).add_(1.0)
        avatar.color.add_(1.0)
    policy.post_step()()
    rows = torch.tensor([2, 3])
    for name in names:
        param = getattr(avatar, name).detach()
        if param.ndim == 2:
            assert torch.allclose(param[rows], before[name][rows])
        else:
            assert torch.allclose(param[:, rows], before[name][:, rows])
    # 颜色仍然可学，快照不覆盖它
    assert not torch.allclose(avatar.color.detach(), color_before)


def test_free_static_geometry_keeps_basis_frozen() -> None:
    """躯干几何可以放开，但形变基必须始终冻结（静态几何不能跟头动）。"""
    avatar = _avatar([0, 0, 1, 1])
    for name in ("xyz", "scaling", "rotation", "xyz_b", "rotation_b", "color_b"):
        param = getattr(avatar, name)
        param.grad = torch.ones_like(param)
    lines: list[str] = []
    policy = StaticPolicy(avatar, FaceSplit(flame=1, static=1), enabled=True,
                          freeze_geometry=False, print_fn=lines.append)
    policy.post_step()()
    for name in ("xyz", "scaling", "rotation"):
        assert float(getattr(avatar, name).grad[[2, 3]].abs().sum()) > 0.0
    for name in ("xyz_b", "rotation_b", "color_b"):
        grad = getattr(avatar, name).grad
        assert float(grad[:, [2, 3]].abs().sum()) == 0.0     # 基仍然冻结
        assert float(grad[:, [0, 1]].abs().sum()) > 0.0
    assert any("几何可动" in line for line in lines)


def test_static_policy_disabled_is_a_no_op() -> None:
    avatar = _avatar([0, 0, 1])
    lines: list[str] = []
    policy = StaticPolicy(avatar, FaceSplit(flame=1, static=1), enabled=False,
                          print_fn=lines.append)
    assert policy.post_step() is None
    assert any("不冻结" in line for line in lines)


def test_static_policy_warns_when_no_row_is_bound_to_torso() -> None:
    avatar = _avatar([0, 0, 0])
    lines: list[str] = []
    StaticPolicy(avatar, FaceSplit(flame=1, static=1), enabled=True,
                 print_fn=lines.append)
    assert any("没有高斯绑在静态段上" in line for line in lines)


def test_mechanisms_disable_old_paths(tmp_path) -> None:
    _touch_static_mesh(tmp_path)
    cfg = _cfg(tmp_path)
    cfg.set("train.pipeline.novel_view.every", 4)
    cfg.set("train.pipeline.novel_view.spill_weight", 0.05)
    cfg.set("train.pipeline.lpips_weight", 0.0)
    cfg.set("train.pipeline.unified.mechanisms", {
        "l1": True, "ssim": False, "lpips": False, "alpha": True,
        "geometry_reg": False, "novel_view": False, "repairs": False,
        "surface_mask": False, "region_masks": False, "head_turn": False,
    })
    s = build_unified_settings(_parse(), cfg)
    assert s.mechanisms.lpips is False
    assert s.train.nv_enabled is False
    assert s.train.nv_spill == 0.0 and s.train.nv_hole == 0.0
    assert s.train.lpips_weight == 0.0
    assert s.train.regions.enabled is False


def test_mechanisms_reject_unsupported(tmp_path) -> None:
    _touch_static_mesh(tmp_path)
    cfg = _cfg(tmp_path)
    cfg.set("train.pipeline.unified.mechanisms", {"novel_view": True})
    with pytest.raises(SystemExit, match="novel_view"):
        build_unified_settings(_parse(), cfg)


def test_mechanisms_reject_lpips(tmp_path) -> None:
    _touch_static_mesh(tmp_path)
    cfg = _cfg(tmp_path)
    cfg.set("train.pipeline.lpips_weight", 0.01)
    with pytest.raises(SystemExit, match="LPIPS"):
        build_unified_settings(_parse(), cfg)
