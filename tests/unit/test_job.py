"""参数入口与 job：`TrainOverrides` 的语义 + `run_job` 的装配（不需要 GPU）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: E402, F401

from live3dgsavatar.pipeline.job import TrainJob, run_job  # noqa: E402
from live3dgsavatar.pipeline.settings import TrainOverrides  # noqa: E402


def test_overrides_ignore_none_and_apply_to_namespace() -> None:
    overrides = TrainOverrides.from_dict(
        {"iterations": 123, "ssim_weight": None, "seed": 0})
    namespace = argparse.Namespace(iterations=None, ssim_weight=0.1, seed=7)
    overrides.apply_to(namespace)
    assert namespace.iterations == 123
    assert namespace.ssim_weight == 0.1, "None 表示未指定，不能写进去"
    assert namespace.seed == 0, "0 是有效覆盖值"
    assert "ssim_weight" not in overrides


def test_job_materializes_structure_and_forwards_overrides(tmp_path) -> None:
    from live3dgsavatar.pipeline import settings as settings_mod
    from live3dgsavatar.pipeline import train_head

    captured: dict = {}

    def fake_settings(args, cfg):            # 不解析真实配置，只检查装配
        captured["ctx"] = args
        captured["cfg"] = cfg
        return "SETTINGS"

    def fake_run(settings, ctx, cfg):       # 不跑训练
        captured["settings"] = settings
        return 0

    original_settings, original_run = settings_mod.build_settings, train_head.run_settings
    settings_mod.build_settings = fake_settings
    train_head.run_settings = fake_run
    try:
        job = TrainJob(
            subject="u1", dataset_dir=tmp_path / "data",
            out_dir=tmp_path / "out",
            structure={"tex_size": 64, "num_basis_in": 8},
            overrides=TrainOverrides.from_dict({"iterations": 7}),
            cfg=object(), start_ply=None, repairs_dir=None)
        assert run_job(job) == 0
    finally:
        settings_mod.build_settings = original_settings
        train_head.run_settings = original_run

    ctx = captured["ctx"]
    assert ctx.subject == "u1"
    assert ctx.init_ply is None and ctx.repair_dir is None
    assert ctx.iterations == 7, "覆盖必须写进 build_settings 读到的上下文"
    assert captured["cfg"] is job.cfg
    structure = Path(ctx.model_config)
    assert structure.is_file()
    assert "tex_size: 64" in structure.read_text(encoding="utf-8")


def test_job_accepts_path_structure_without_rewriting(tmp_path) -> None:
    structure = tmp_path / "config.yaml"
    structure.write_text("model:\n  tex_size: 8\n", encoding="utf-8")
    job = TrainJob(subject="u1", dataset_dir=tmp_path, out_dir=tmp_path / "o",
                   structure=structure, cfg=object())
    assert job.structure_path() == structure
    assert structure.read_text(encoding="utf-8").startswith("model:")


def test_job_forward_explicit_mask(tmp_path) -> None:
    """mask 是 job 的显式输入，不依赖 profile/cfg 的隐式读取。"""
    from live3dgsavatar.data.masks import MaskSpec
    from live3dgsavatar.pipeline.job import job_context

    job = TrainJob(
        subject="u1", dataset_dir=tmp_path, out_dir=tmp_path / "out",
        structure={"tex_size": 8}, cfg=object(),
        mask=MaskSpec(kind="full", dilate=8))
    ctx = job_context(job)
    assert ctx.mask == "full" and ctx.mask_dilate == 8

    job = TrainJob(
        subject="u1", dataset_dir=tmp_path, out_dir=tmp_path / "out",
        structure={"tex_size": 8}, cfg=object(), mask="surface",
        mask_dilate=4)
    ctx = job_context(job)
    assert ctx.mask == "surface" and ctx.mask_dilate == 4
