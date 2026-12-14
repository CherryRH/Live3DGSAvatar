"""avatar eval：mask 必须显式来自阶段参数，而不是旧全局 profile.mask。"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: E402, F401


def _bundle(tmp_path: Path):
    from live3dgsavatar.avatar.profile import SCHEMA, Profile

    profile = Profile.from_dict({
        "schema": SCHEMA,
        "identity": {"subject": "u1", "name": "a"},
        "dataset": {"name": "ds"},
        "structure": {"tex_size": 8},
        "masks": {"fit": {"kind": "surface", "dilate": 4},
                  "repair": {"kind": "full", "dilate": 8}},
        "runtime": {"schema": "avatar-runtime/1"},
        "models": [{"stage": "fit", "kind": "head",
                    "file": "models/model_fit.ply"}],
        "selected": "fit",
        "stages": [{"name": "fit", "resolved": {"iterations": 1}}],
    })
    model = tmp_path / "models" / "model_fit.ply"
    model.parent.mkdir()
    model.write_bytes(b"ply")
    return SimpleNamespace(
        root=tmp_path, profile=profile, eval_dir=tmp_path / "eval",
        model_entry=lambda stage=None: {
            "stage": "fit", "file": "models/model_fit.ply"},
        write_checksums=lambda: None)


def _eval(bundle, tmp_path, **kwargs):
    from live3dgsavatar.avatar.eval import evaluate_bundle

    seen: list[list[str]] = []

    def fake_main(argv):
        seen.append(list(argv))
        return 1

    with mock.patch("live3dgsavatar.commands.render_test.main", fake_main):
        result = evaluate_bundle(bundle, **kwargs)
    return result, seen[-1]


def test_eval_defaults_to_stage_mask(tmp_path) -> None:
    bundle = _bundle(tmp_path)
    _, argv = _eval(bundle, tmp_path, stage="fit")
    assert "--mask" in argv and argv[argv.index("--mask") + 1] == "surface"
    assert argv[argv.index("--mask-dilate") + 1] == "4"


def test_eval_explicit_mask_wins(tmp_path) -> None:
    bundle = _bundle(tmp_path)
    _, argv = _eval(bundle, tmp_path, stage="fit", mask="full")
    assert argv[argv.index("--mask") + 1] == "full"
    # 只给 kind 时保留阶段 dilate
    assert argv[argv.index("--mask-dilate") + 1] == "4"
