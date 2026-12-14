"""`avatar` CLI：`train` 完成后默认自动评测一次。

只测编排（参数解析 + 调用顺序），不碰 GPU/数据集：
`run_stage` 与 `evaluate_bundle` 都是替身。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: E402, F401
import live3dgsavatar.avatar as avatar_pkg  # noqa: E402

from live3dgsavatar.commands import avatar as cli  # noqa: E402


class _FakeBundle:
    def __init__(self, root) -> None:
        self.root = Path(root)
        self.profile = SimpleNamespace(
            payload={"dataset": {"name": "ds"}, "selected": ""})

    @classmethod
    def open(cls, path):
        return cls(path)


def _cfg(tmp_path: Path):
    from live3dgsavatar.config import load_config

    cfg = load_config()
    cfg.set("paths.data_root", str(tmp_path / "datasets"))
    cfg.set("paths.avatars_dir", str(tmp_path / "avatars"))
    return cfg


def _run_train(tmp_path: Path, *extra: str):
    calls = {"stage": [], "eval": []}

    def fake_stage(bundle, *, stage, dataset_dir, cfg, **kwargs):
        calls["stage"].append((stage, Path(dataset_dir), kwargs))
        return Path("model.ply")

    def fake_eval(bundle, *, stage, frames=None, **kwargs):
        calls["eval"].append((stage, frames))
        return {"stage": stage, "exit": 0}

    args = cli.build_parser().parse_args(
        ["train", str(tmp_path / "av"), "--stage", "fit", *extra])
    with mock.patch.object(avatar_pkg, "Bundle", _FakeBundle), \
            mock.patch.object(avatar_pkg, "run_stage", fake_stage), \
            mock.patch("live3dgsavatar.data.datasets.resolve_dataset_dir",
                       lambda cfg, name: tmp_path), \
            mock.patch("live3dgsavatar.avatar.eval.evaluate_bundle", fake_eval):
        code = cli._do_train(args, _cfg(tmp_path))
    return code, calls


def test_train_auto_eval_is_default() -> None:
    args = cli.build_parser().parse_args(
        ["train", "av", "--stage", "fit"])
    assert args.no_eval is False
    assert args.eval_frames is None


def test_train_runs_eval_after_stage(tmp_path) -> None:
    code, calls = _run_train(tmp_path)
    assert code == 0
    assert [item[0] for item in calls["stage"]] == ["fit"]
    assert calls["eval"] == [("fit", None)]


def test_train_eval_frames_is_forwarded(tmp_path) -> None:
    _, calls = _run_train(tmp_path, "--eval-frames", "50")
    assert calls["eval"] == [("fit", 50)]


def test_train_no_eval_skips_evaluation(tmp_path) -> None:
    code, calls = _run_train(tmp_path, "--no-eval")
    assert code == 0
    assert calls["eval"] == []


def test_train_eval_failure_keeps_training_success(tmp_path) -> None:
    """评测失败不回滚已登记的模型，但返回 0 并打印明确警告。"""
    def boom(*args, **kwargs):
        raise SystemExit("syncfix 炸了")

    args = cli.build_parser().parse_args(
        ["train", str(tmp_path / "av"), "--stage", "fit"])
    with mock.patch.object(avatar_pkg, "Bundle", _FakeBundle), \
            mock.patch.object(avatar_pkg, "run_stage",
                              lambda *a, **k: Path("model.ply")), \
            mock.patch("live3dgsavatar.data.datasets.resolve_dataset_dir",
                       lambda cfg, name: tmp_path), \
            mock.patch("live3dgsavatar.avatar.eval.evaluate_bundle", boom):
        assert cli._do_train(args, _cfg(tmp_path)) == 0


def test_train_rejects_bad_eval_frames(tmp_path) -> None:
    args = cli.build_parser().parse_args(
        ["train", str(tmp_path / "av"), "--stage", "fit", "--eval-frames", "0"])
    with mock.patch.object(avatar_pkg, "Bundle", _FakeBundle), \
            mock.patch("live3dgsavatar.data.datasets.resolve_dataset_dir",
                       lambda cfg, name: tmp_path):
        with pytest.raises(SystemExit, match="eval-frames"):
            cli._do_train(args, _cfg(tmp_path))




def test_init_has_per_stage_mask_flags() -> None:
    args = cli.build_parser().parse_args([
        "init", "--dataset", "u1", "--name", "a",
        "--fit-mask", "full", "--fit-mask-dilate", "8",
        "--repair-mask", "surface", "--repair-mask-dilate", "12"])
    assert (args.fit_mask, args.fit_mask_dilate) == ("full", 8)
    assert (args.repair_mask, args.repair_mask_dilate) == ("surface", 12)


def test_eval_has_explicit_mask_flags() -> None:
    args = cli.build_parser().parse_args(
        ["eval", "av", "--mask", "full", "--mask-dilate", "4"])
    assert (args.mask, args.mask_dilate) == ("full", 4)


def test_stage_mask_comes_from_profile() -> None:
    from live3dgsavatar.avatar.train import stage_mask
    from live3dgsavatar.data.masks import MaskSpec

    bundle = SimpleNamespace(profile=SimpleNamespace(
        mask_for=lambda stage: {"fit": {"kind": "full", "dilate": 8},
                                "repair": {"kind": "surface", "dilate": 4}}[stage]))
    assert stage_mask(bundle, "fit") == MaskSpec(kind="full", dilate=8)
    assert stage_mask(bundle, "repair") == MaskSpec(kind="surface", dilate=4)


def test_stage_mask_absent_uses_stage_template() -> None:
    from live3dgsavatar.avatar.train import stage_mask

    bundle = SimpleNamespace(profile=SimpleNamespace(mask_for=lambda stage: {}))
    assert stage_mask(bundle, "fit") is None
