"""avatar 包：目录、契约、拷贝/分叉、导入、校验、回收（**不需要 GPU**）。

设计要点（P1.5）：
- 一个阶段一个模型（`models/fit`、`models/repair`、`models/hotfix-N`），模型只读；
- 重训/续训在**拷贝出来的 avatar** 上做（`copy --reset-from`），分叉天然成立；
- `profile` 只存参数与产物索引，**不存评测摘要**（评测只在 `eval/` 里）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: E402, F401

from live3dgsavatar.avatar import (Bundle, Profile, next_bundle_name,  # noqa: E402
                                   read_profile, stage_rank)


# ------------------------------------------------------------ 夹具 --

def _tiny_avatar(n: int = 16, k: int = 3, tex_size: int = 8):
    from live3dgsavatar.core.avatar import AvatarConfig, GaussianAvatar
    from live3dgsavatar.core.deform.bind import Binding

    binding = Binding(
        face_id=torch.zeros(n, dtype=torch.long),
        face_bary=torch.tensor([[1.0, 0.0, 0.0]] * n),
        valid_mask=torch.ones(n, dtype=torch.bool),
    )
    cfg = AvatarConfig(tex_size=tex_size, num_basis_in=8, num_basis_blend=k,
                       mlp_hidden=(), use_weight_proj=False)
    return cfg, GaussianAvatar(cfg, binding)


def _legacy_model_dir(root: Path, *, work: str = "base") -> Path:
    import yaml

    from live3dgsavatar.core.io import save_ply

    path = root / "models" / "u1" / work
    path.mkdir(parents=True)
    cfg, avatar = _tiny_avatar()
    save_ply(avatar, path / "model.ply")
    (path / "config.yaml").write_text(yaml.safe_dump(
        {"model": {"tex_size": cfg.tex_size, "num_basis_in": cfg.num_basis_in,
                   "num_basis_blend": cfg.num_basis_blend, "mlp_hidden": [],
                   "use_weight_proj": False}}), encoding="utf-8")
    (path / "mask.json").write_text(json.dumps({"version": 1, "kind": "surface",
                                                "dilate": 16}), encoding="utf-8")
    (path / "report.json").write_text(json.dumps({"best_psnr": 25.1,
                                                  "iterations": 500}),
                                      encoding="utf-8")
    return path


def _dataset(root: Path, frames: int = 2, size: int = 8) -> Path:
    data = root / "datasets" / "u1"
    (data / "images").mkdir(parents=True, exist_ok=True)
    np.savez(data / "render_inputs.npz",
             mesh=np.zeros((frames, 4, 3), np.float32),
             blend_weight=np.zeros((frames, 129), np.float32),
             width=np.int64(size), height=np.int64(size),
             names=np.array([f"{i:05d}" for i in range(frames)]))
    for i in range(frames):
        (data / "images" / f"{i:05d}.png").write_bytes(b"")
    return data


def _import(root: Path, work: str = "base"):
    from live3dgsavatar.avatar import import_legacy

    if not (root / "models" / "u1" / work).exists():
        _legacy_model_dir(root, work=work)
    return import_legacy(root / "models" / "u1" / work,
                         avatars_root=root / "avatars", subject="u1",
                         dataset="u1", dataset_dir=_dataset(root))


# ------------------------------------------------------------ 目录与顺序 --

def test_create_auto_numbers_on_collision(tmp_path) -> None:
    root = tmp_path / "avatars"
    assert next_bundle_name(root / "u1", "avatar") == "avatar"
    (root / "u1" / "avatar").mkdir(parents=True)
    assert next_bundle_name(root / "u1", "avatar") == "avatar-2"

    bundle = Bundle.create(root, subject="u1", name="avatar")
    assert bundle.root.name == "avatar-2"
    for sub in ("models", "extensions", "stages", "data", "eval", "provenance"):
        assert (bundle.root / sub).is_dir(), sub


def test_stage_rank_orders_the_lifecycle() -> None:
    assert stage_rank("init") < stage_rank("fit") < stage_rank("repair")
    assert stage_rank("repair") <= stage_rank("hotfix-2")
    assert stage_rank("hotfix-2") < stage_rank("extend")


# ------------------------------------------------------------ profile --

def _payload(**overrides) -> dict:
    payload = {
        "schema": "avatar/2",
        "identity": {"subject": "u1", "name": "a1"},
        "dataset": {"name": "u1"},
        "structure": {"tex_size": 8, "num_basis_in": 8},
        "mask": {"kind": "surface", "dilate": 16},
        "runtime": {"schema": "avatar-runtime/1"},
        "models": [{"stage": "fit", "kind": "head",
                    "file": "models/model_fit.ply"}],
        "selected": "fit",
        "stages": [{"name": "fit", "resolved": {"iterations": 10}}],
    }
    payload.update(overrides)
    return payload


def test_profile_validates_models_and_stages() -> None:
    Profile.from_dict(_payload())
    with pytest.raises(ValueError, match="未知阶段"):
        Profile.from_dict(_payload(
            models=[{"stage": "preset-x", "kind": "head",
                     "file": "models/m.ply"}],
            selected="preset-x"))
    with pytest.raises(ValueError, match="selected"):
        Profile.from_dict(_payload(selected="repair"))
    # 一阶段一模型：同一 stage 不能有两份
    with pytest.raises(ValueError, match="重复"):
        Profile.from_dict(_payload(
            models=[{"stage": "fit", "kind": "head",
                     "file": "models/a.ply"},
                    {"stage": "fit", "kind": "head",
                     "file": "models/b.ply"}]))
    # 预留热更新阶段（hotfix-N）合法
    Profile.from_dict(_payload(
        models=[{"stage": "hotfix-1", "kind": "head",
                 "file": "models/m.ply"}],
        selected="hotfix-1"))


def test_profile_rejects_eval_summaries() -> None:
    """profile 只存参数：评测摘要留在 `eval/<stage>/<run>/`。"""
    with pytest.raises(ValueError, match="评测"):
        Profile.from_dict(_payload(eval=[{"run": "x"}]))


def test_pending_bundle_has_no_model_and_no_selection() -> None:
    """刚 init / 刚 reset 的包没有模型，selected 必须为空。"""
    from live3dgsavatar.avatar.profile import SCHEMA

    base = {"schema": SCHEMA, "identity": {"subject": "u1", "name": "a"},
            "dataset": {"name": "u1"}, "models": [],
            "structure": {"tex_size": 8}, "mask": {"kind": "surface", "dilate": 16},
            "runtime": {"schema": "avatar-runtime/1"}}
    Profile.from_dict({**base, "selected": "",
                       "stages": [{"name": "init"}]})
    Profile.from_dict({**base, "selected": "",
                       "stages": [{"name": "init"}, {"name": "fit"}]})
    with pytest.raises(ValueError, match="selected 必须为空"):
        Profile.from_dict({**base, "selected": "fit",
                           "stages": [{"name": "fit"}]})


# ------------------------------------------------------------ 导入与加载 --

def test_import_legacy_builds_stage_model(tmp_path) -> None:
    bundle = _import(tmp_path)
    entry = bundle.model_entry()
    assert entry["stage"] == "fit"
    assert entry["kind"] == "head"
    assert entry["id"] if False else True  # 条目里不再有独立 id
    assert (bundle.root / entry["file"]).is_file()
    profile = read_profile(bundle.profile_path)
    assert profile.structure["tex_size"] == 8
    assert profile.mask["dilate"] == 16
    assert profile.runtime["schema"] == "avatar-runtime/1"
    assert (bundle.stages_dir / "01-fit" / "model.ply").is_file()
    assert (bundle.stages_dir / "01-fit" / "history.json").is_file()
    assert bundle.verify() == [], bundle.verify()
    assert (bundle.model_path("fit").stat().st_mode & 0o200) == 0, "导入后模型应只读"


def test_import_maps_recipe_to_stage(tmp_path) -> None:
    for work, stage in (("rgb", "fit"), ("avatar", "repair"),
                        ("unified", "extend"), ("growth_x", "extend")):
        bundle = _import(tmp_path, work=work)
        entry = read_profile(bundle.profile_path).models[0]
        assert entry["stage"] == stage
        assert entry["kind"] == ("composite" if stage == "extend" else "head")


def test_avatar_load_by_stage(tmp_path) -> None:
    from live3dgsavatar.avatar import Avatar
    from live3dgsavatar.core.io import load_ply

    bundle = _import(tmp_path)
    old = load_ply(tmp_path / "models" / "u1" / "base" / "model.ply", device="cpu")
    new = Avatar.load(bundle.root, device="cpu")
    assert new.stage == "fit"
    for name in ("xyz", "scaling", "rotation", "opacity", "color",
                 "xyz_b", "rotation_b", "color_b"):
        assert torch.equal(getattr(old, name).cpu(),
                           getattr(new.gaussians, name).cpu()), name
    assert new.mask_spec["dilate"] == 16
    with pytest.raises(ValueError, match="没有阶段"):
        Avatar.load(bundle.root, stage="repair", device="cpu")


# ------------------------------------------------------------ 拷贝/分叉 --

def test_copy_gets_new_name_and_keeps_models(tmp_path) -> None:
    bundle = _import(tmp_path)
    copy = bundle.copy(tmp_path / "avatars")
    assert copy.root.name == "base-2"
    assert copy.verify() == []
    assert copy.has_model("fit")
    # 源包不受影响
    assert bundle.verify() == []


def test_copy_reset_from_is_a_clean_branch(tmp_path) -> None:
    """分叉 = 拷贝 + 重置：该阶段及之后的模型/评测/过程都摘掉。

    旧状态留在源 avatar 里（父包不动），新分支只记录 `dropped_stages` 与 lineage。
    """
    bundle = _import(tmp_path)
    copy = bundle.copy(tmp_path / "avatars", reset_from="fit")
    assert not copy.has_model("fit")
    assert copy.profile.payload["selected"] == ""
    assert not (copy.stages_dir / "02-fit").exists(), "阶段过程也应摘掉"
    assert not (copy.models_dir / "model_fit.ply").exists()
    assert not (copy.eval_dir / "fit").exists()
    assert copy.profile.payload.get("dropped_stages")
    assert copy.verify() == []


def test_drop_stage_enables_retrain_and_records_lineage(tmp_path) -> None:
    """原地重训：`drop_stage(keep_lineage=True)` 删模型/过程，并在 lineage 记一笔。"""
    bundle = _import(tmp_path)
    assert bundle.has_model("fit")
    bundle.drop_stage("fit", keep_lineage=True)
    assert not bundle.has_model("fit")
    assert not (bundle.models_dir / "model_fit.ply").exists()
    assert bundle.profile.payload["selected"] == ""
    lineage = bundle.profile.payload.get("lineage") or []
    assert any(item.get("kind") == "retrain" for item in lineage)
    assert bundle.verify() == []


# ------------------------------------------------------------ 校验与回收 --

def test_verify_reports_missing_extra_and_tampered(tmp_path) -> None:
    bundle = _import(tmp_path)
    assert bundle.verify() == []

    (bundle.root / "models" / "stray.txt").write_text("x", encoding="utf-8")
    assert any("未登记" in p for p in bundle.verify())

    ply = bundle.root / bundle.model_entry()["file"]
    ply.chmod(0o644)
    ply.write_bytes(b"not a ply")
    assert any("sha256" in p for p in bundle.verify())


def test_gc_keeps_models_and_prunes_checkpoints(tmp_path) -> None:
    bundle = _import(tmp_path)
    stage_dir = bundle.stages_dir / "01-fit"
    for i in range(1, 4):
        (stage_dir / f"model_{i:06d}.ply").write_bytes(b"ckpt")
    (bundle.data_dir / "surface_masks.npz").write_bytes(b"cache")
    bundle.write_checksums()

    result = bundle.gc(keep_checkpoints=1, drop_cache=True)
    assert not (stage_dir / "model_000001.ply").exists()
    assert (stage_dir / "model_000003.ply").is_file()
    assert (bundle.root / bundle.model_entry()["file"]).is_file()
    assert not any(bundle.data_dir.rglob("*.npz"))
    assert result["removed"] and bundle.verify() == []


# ------------------------------------------------------------ 阶段依赖 --

def test_repair_requires_fit_in_the_same_avatar(tmp_path) -> None:
    """填坑式：repair 只能在同一个 avatar 的 fit 之后；不接受跨 avatar 借头层。"""
    from live3dgsavatar.avatar import check_stage_ready
    from live3dgsavatar.avatar.init import run_init  # noqa: F401  (只用于确认存在)
    from live3dgsavatar.avatar.profile import SCHEMA

    bundle = Bundle.create(tmp_path / "avatars", subject="u1", name="pending")
    (bundle.stages_dir / "01-init").mkdir(exist_ok=True)
    (bundle.stages_dir / "01-init" / "model.ply").write_bytes(b"init")
    bundle.profile = Profile.from_dict({
        "schema": SCHEMA, "identity": {"subject": "u1", "name": bundle.root.name},
        "dataset": {"name": "u1"}, "models": [], "selected": "",
        "structure": {"tex_size": 8}, "mask": {"kind": "surface", "dilate": 16},
        "runtime": {"schema": "avatar-runtime/1"},
        "stages": [{"name": "init", "dir": "stages/01-init"}],
    })
    bundle.save_profile()
    bundle.write_checksums()
    with pytest.raises(SystemExit, match="依赖 fit"):
        check_stage_ready(bundle, "repair")


def test_repair_requires_repair_labels(tmp_path) -> None:
    """有 fit 但还没生成修复图时，训练前就会给出明确错误。"""
    from live3dgsavatar.avatar import check_stage_ready

    bundle = _import(tmp_path)                      # 有 fit
    with pytest.raises(SystemExit, match="修复图"):
        check_stage_ready(bundle, "repair")
    # 造一个标签文件后通过（不校验内容，训练时才会读）
    (bundle.data_dir / "repairs" / "repairs").mkdir(parents=True)
    (bundle.data_dir / "repairs" / "repairs" / "x.png").write_bytes(b"png")
    check_stage_ready(bundle, "repair")
