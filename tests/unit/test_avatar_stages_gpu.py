"""avatar 阶段编排的 GPU 行为测试：`create_bundle` / `evaluate_bundle` / `run_stage`。

这些路径都真的走 nvdiffrast 与训练器，只能用**真实数据集**验证：

- 没有 CUDA → skip；
- 仓库 `datasets/` 下没有可用数据集（manifest + 图像）→ skip。

单条用例约 4–10 s；覆盖"建包 → init 起点 → 登记只读模型 → 评测 → 训一步"。
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: E402, F401

DATASETS = REPO_ROOT / "datasets"

#: 优先用小的、适合纯头训练的数据集。
_CANDIDATES = ("user2", "guided_capture_01", "crh", "bala")


def _dataset() -> str:
    """返回可用数据集名；没有 CUDA 或数据时 skip。"""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("没有 CUDA（avatar 阶段需要 nvdiffrast）")
    for name in _CANDIDATES:
        d = DATASETS / name
        if ((d / "render_inputs.npz").is_file()
                and (d / "images").is_dir()):
            return name
    pytest.skip(f"{DATASETS} 下没有可用数据集")


def _cfg():
    from live3dgsavatar.config import load_config

    cfg = load_config()
    cfg.set("paths.data_root", str(DATASETS))
    return cfg


def _create(tmp_path: Path):
    from live3dgsavatar.avatar.init import create_bundle

    dataset = _dataset()
    bundle = create_bundle(
        tmp_path / "avatars", dataset=dataset, name="probe",
        cfg=_cfg(), device="cuda")
    return bundle, dataset


def _register_init_as_model(bundle, stage: str = "fit") -> Path:
    """把内部起点 `stages/00-init/model.ply` 登记成某个阶段的只读模型。

    `evaluate_bundle` 只需要"profile 里登记过、文件存在且 sha 对得上"的模型；
    初始化 PLY 本身可渲染（opacity/颜色有默认值），不需要真训练。
    """
    from live3dgsavatar.avatar.bundle import ply_vertex_count, sha256_file

    source = bundle.stages_dir / "00-init" / "model.ply"
    target = bundle.model_path(stage)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    profile = bundle.profile
    profile.payload["models"] = [{
        "stage": stage, "kind": "head", "file": f"models/{target.name}",
        "gaussians": ply_vertex_count(target), "sha256": sha256_file(target),
    }]
    profile.payload["selected"] = stage
    profile.payload["stages"] = [{"name": stage, "dir": f"stages/02-{stage}"}]
    bundle.save_profile()
    bundle.freeze_model(stage)
    bundle.write_checksums()
    return target


# ------------------------------------------------------------ create_bundle --


def test_create_bundle_initialises_profile_and_init_stage(tmp_path) -> None:
    """建包会写 profile/mask/dataset 指纹，并真的产出 init 起点 PLY。"""
    bundle, dataset = _create(tmp_path)

    assert bundle.root.is_dir()
    assert bundle.profile.payload["masks"] == {
        "fit": {"kind": "full", "dilate": 0},
        "repair": {"kind": "full", "dilate": 0},
    }
    assert bundle.profile.payload["dataset"]["name"] == dataset
    assert bundle.profile.payload["dataset"]["fingerprint"]
    assert bundle.profile.structure.get("tex_size")
    assert bundle.profile.payload["selected"] == ""
    assert bundle.profile.payload["models"] == []
    assert bundle.profile.payload["stages"] == []

    ply = bundle.stages_dir / "00-init" / "model.ply"
    assert ply.is_file() and ply.stat().st_size > 0
    init = json.loads((bundle.stages_dir / "00-init" / "init.json")
                      .read_text(encoding="utf-8"))
    assert int(init["gaussians"]) > 0
    assert init["structure"] == dict(bundle.profile.structure)
    assert (bundle.provenance_dir / "dataset.json").is_file()
    assert bundle.verify() == []


def test_create_bundle_init_is_idempotent(tmp_path) -> None:
    """`run_init` 已有 PLY 时直接返回，不重写（重跑不改变 mtime）。"""
    bundle, _ = _create(tmp_path)
    ply = bundle.stages_dir / "00-init" / "model.ply"
    before = ply.stat().st_mtime_ns

    from live3dgsavatar.avatar.init import run_init

    run_init(bundle, dataset_dir=DATASETS / bundle.profile.payload["dataset"]["name"],
             cfg=_cfg(), structure=dict(bundle.profile.structure), device="cuda")
    assert ply.stat().st_mtime_ns == before


# ---------------------------------------------------------- evaluate_bundle --


def test_evaluate_bundle_writes_report_and_checksums(tmp_path) -> None:
    """评测走真实 render_test：写 `eval/<stage>/<run>/`、登记校验和、不改 profile。"""
    bundle, _ = _create(tmp_path)
    _register_init_as_model(bundle)
    selected_before = bundle.profile.payload["selected"]

    from live3dgsavatar.avatar.eval import evaluate_bundle

    result = evaluate_bundle(bundle, stage="fit", frames=2, no_lpips=True)

    assert result["exit"] == 0 and result["stage"] == "fit"
    report = result["report"]
    assert report is not None and report.is_file()
    assert result["out"].parent == bundle.eval_dir / "fit"
    assert result["psnr_masked"] is not None
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["quality"]["psnr_masked"]["n"] == 2
    assert payload["params"]["render"]["showcase"] is True
    assert bundle.profile.payload["selected"] == selected_before
    assert bundle.verify() == []


# --------------------------------------------------------------- run_stage --


def test_run_stage_fit_registers_readonly_model(tmp_path) -> None:
    """`fit` 训一步就登记只读模型、写阶段参数，并让 verify 通过。"""
    bundle, dataset = _create(tmp_path)

    from live3dgsavatar.avatar.train import run_stage

    target = run_stage(bundle, stage="fit", dataset_dir=DATASETS / dataset,
                       cfg=_cfg(),
                       instance={"training": {"loop": {"iterations": 1}}},
                       device="cuda")

    assert target.is_file() and target.stat().st_mode & 0o777 == 0o444
    entry = bundle.model_entry("fit")
    assert entry["stage"] == "fit"
    assert int(entry["gaussians"]) > 0
    assert bundle.profile.payload["selected"] == "fit"
    stage = next(s for s in bundle.profile.payload["stages"]
                 if s.get("name") == "fit")
    assert stage["from"] is None
    assert stage["steps"] == 1
    assert stage["resolved"]["iterations"] == 1
    assert (bundle.root / stage["dir"] / "model_000001.ply").is_file()
    assert bundle.verify() == []


def test_run_stage_refuses_to_overwrite_existing_model(tmp_path) -> None:
    """训练完即只读：同阶段再训必须报错（改参数要 copy 或 --force）。"""
    bundle, dataset = _create(tmp_path)

    from live3dgsavatar.avatar.train import run_stage

    run_stage(bundle, stage="fit", dataset_dir=DATASETS / dataset,
              cfg=_cfg(),
              instance={"training": {"loop": {"iterations": 1}}},
              device="cuda")
    with pytest.raises(SystemExit, match="已经有 fit 模型"):
        run_stage(bundle, stage="fit", dataset_dir=DATASETS / dataset,
                  cfg=_cfg(),
                  instance={"training": {"loop": {"iterations": 1}}},
                  device="cuda")


def test_run_stage_records_effective_mask_in_profile(tmp_path) -> None:
    """训练 mask 来自实例/模板；成功后写入 profile.masks 作为评测记录。"""
    from live3dgsavatar.avatar.train import run_stage

    bundle, dataset = _create(tmp_path)
    run_stage(bundle, stage="fit", dataset_dir=DATASETS / dataset,
              cfg=_cfg(), instance={"training": {"loop": {"iterations": 1}},
                                    "supervision": {"mask": {"kind": "full", "dilate": 7}}},
              device="cuda")
    assert bundle.profile.payload["masks"]["fit"] == {"kind": "full", "dilate": 7}
    stage = next(s for s in bundle.profile.payload["stages"]
                 if s.get("name") == "fit")
    assert stage["resolved"]["mask"] == {"kind": "full", "dilate": 7}
