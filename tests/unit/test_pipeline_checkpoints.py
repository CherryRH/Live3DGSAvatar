"""存档 / 报告 / 装入的装配测试（**不需要 GPU**）。

这三件事三个训练入口共用，命名与报告字段是约定：渲染、评测、装入都按它
找文件，对比实验也按它读指标。这里把约定钉住。
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from types import SimpleNamespace

import pytest
import torch

from live3dgsavatar.core.avatar import AvatarConfig, GaussianAvatar
from live3dgsavatar.core.deform.bind import Binding
from live3dgsavatar.pipeline.checkpoints import CheckpointManager, resolve_metric
from live3dgsavatar.pipeline.promote import (RunMeta, promote_run, summarise_run,
                                             write_report)


def _avatar(n: int = 64, k: int = 2) -> GaussianAvatar:
    binding = Binding(
        face_id=torch.zeros(n, dtype=torch.long),
        face_bary=torch.tensor([[1.0, 0.0, 0.0]] * n),
        valid_mask=torch.ones(n, dtype=torch.bool))
    return GaussianAvatar(
        AvatarConfig(tex_size=8, num_basis_in=8, num_basis_blend=k,
                     mlp_hidden=()), binding)


def _manager(tmp_path, **kwargs):
    kwargs.setdefault("stage", "base")
    kwargs.setdefault("save_every", 400)
    return CheckpointManager(
        avatar=kwargs.pop("avatar", _avatar()), out_dir=tmp_path,
        val_source=None, evaluate=lambda _src: {}, eval_every=200,
        patience=4, min_delta=0.05, early_stop_after=1000, **kwargs)


def test_resolve_metric_defaults_and_guards() -> None:
    assert resolve_metric("base", None) == "score"
    assert resolve_metric("hard_surface", None) == "psnr_surface"
    assert resolve_metric("base", "psnr") == "psnr"
    with pytest.raises(SystemExit, match="psnr_surface"):
        resolve_metric("base", "psnr_surface")
    with pytest.raises(SystemExit, match="score"):
        resolve_metric("hard_surface", "score")


def test_hooks_cover_log_validation_and_checkpoint(tmp_path) -> None:
    ckpt = _manager(tmp_path)
    kinds = [type(h).__name__ for h in ckpt.hooks]
    assert kinds == ["LogHook", "ValidationHook", "CheckpointHook"]
    assert ckpt.val_hook is ckpt.hooks[1]
    assert ckpt.metric_name == "score"
    # 早停参数原样传给了验证钩子
    assert ckpt.val_hook.early_stop.patience == 4
    assert ckpt.val_hook.start_after == 1000


def test_save_writes_numbered_ply_and_records_timing(tmp_path) -> None:
    ckpt = _manager(tmp_path)
    ckpt.start()
    out = io.StringIO()
    with redirect_stdout(out):
        ckpt.save(1200)
    assert (tmp_path / "model_001200.ply").is_file()
    assert "[save] 第 1200 步 model_001200.ply" in out.getvalue()
    assert ckpt.timing["saves"][0]["iteration"] == 1200
    assert ckpt.timing["saves"][0]["file"] == "model_001200.ply"
    assert ckpt.timing["t0"] is not None and ckpt.elapsed() >= 0.0


def test_save_best_uses_declared_metric_label(tmp_path) -> None:
    ckpt = _manager(tmp_path)
    ckpt.start()
    out = io.StringIO()
    with redirect_stdout(out):
        ckpt.save_best(399, 100.94)
    text = out.getvalue()
    assert (tmp_path / "model_best.ply").is_file()
    assert "score 100.94" in text and "model_best.ply" in text
    assert ckpt.timing["best"] is not None


def test_save_best_prints_psnr_in_db(tmp_path) -> None:
    ckpt = _manager(tmp_path, early_metric="psnr")
    ckpt.start()
    out = io.StringIO()
    with redirect_stdout(out):
        ckpt.save_best(999, 21.4)
    assert "PSNR（mask 内） 21.40 dB" in out.getvalue()
    assert "score" not in out.getvalue()


REPORT_KEYS = {
    "subject", "work_name", "stage", "iterations", "seconds", "best_psnr",
    "best_iteration", "best_metric", "best_metric_name", "best_metric_values",
    "best_saved", "best_seconds", "checkpoints", "eval_every", "patience",
    "min_delta", "early_stop_after", "ssim_weight", "lpips_weight",
    "lpips_from", "eval_history", "stopped_early",
}


def _meta() -> RunMeta:
    return RunMeta(subject="user1", work="w", stage="base", metric_name="score",
                   eval_every=200, patience=4, min_delta=0.05,
                   early_stop_after=1000, ssim_weight=0.1, lpips_weight=0.0,
                   lpips_from=5000)


def _report(iterations: int = 600) -> SimpleNamespace:
    return SimpleNamespace(iterations=iterations, seconds=48.6, iters_per_s=12.3,
                           best_metric=101.13, best_iteration=599,
                           best_saved=True, stopped_early=False)


def _val_hook() -> SimpleNamespace:
    return SimpleNamespace(history=[
        (199, {"psnr": 21.31, "ssim": 0.719, "score": 99.87}),
        (599, {"psnr": 21.39, "ssim": 0.725, "score": 101.13}),
    ])


def test_run_meta_reads_settings() -> None:
    settings = SimpleNamespace(subject="s", work="w", stage="base",
                               eval_every=500, patience=4, min_delta=0.05,
                               early_stop_after=1000, ssim_weight=0.1,
                               lpips_weight=0.0, lpips_from=20000)
    meta = RunMeta.of(settings, metric_name="psnr")
    assert meta.metric_name == "psnr"
    assert (meta.subject, meta.work, meta.eval_every) == ("s", "w", 500)
    assert RunMeta.of(settings).metric_name == "score"


def test_summarise_run_prints_best_and_early_stop() -> None:
    report = _report()
    report.stopped_early = True
    out = io.StringIO()
    with redirect_stdout(out):
        summarise_run(_meta(), report, {"best": 48.6})
    text = out.getvalue()
    assert "训练结束：600 步" in text
    assert "最佳验证 score 101.13（第 599 步，累计 48.6s）" in text
    assert "早停" in text and "连续 4 次" in text


def test_write_report_uses_true_psnr_of_best_iteration(tmp_path) -> None:
    report_path, best_psnr = write_report(
        out_dir=tmp_path, meta=_meta(), report=_report(), val_hook=_val_hook(),
        timing={"best": 48.6, "saves": [{"iteration": 400, "file": "x"}]})
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert set(data) == REPORT_KEYS
    assert data["best_psnr"] == pytest.approx(21.39)
    assert best_psnr == pytest.approx(21.39)
    # best_metric 是组合分，不能拿来当 best_psnr
    assert data["best_metric"] == pytest.approx(101.13)
    assert data["best_metric_name"] == "score"
    assert data["best_seconds"] == 48.6
    assert len(data["eval_history"]) == 2
    assert data["eval_history"][1]["iteration"] == 599


def test_write_report_without_validation_history(tmp_path) -> None:
    report = SimpleNamespace(iterations=10, seconds=1.0, iters_per_s=10.0,
                             best_metric=None, best_iteration=None,
                             best_saved=False, stopped_early=False)
    path, best_psnr = write_report(
        out_dir=tmp_path, meta=_meta(), report=report,
        val_hook=SimpleNamespace(history=[]), timing={})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert best_psnr is None and data["best_psnr"] is None
    assert data["best_seconds"] is None and data["checkpoints"] == []


def test_promote_run_prefers_best_and_removes_duplicates(tmp_path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    for name in ("model.ply", "model_best.ply"):
        (out_dir / name).write_text(name, encoding="utf-8")
    report_path = out_dir / "report.json"
    report_path.write_text("{}", encoding="utf-8")
    structure = tmp_path / "config.yaml"
    structure.write_text("num_basis_blend: 20\n", encoding="utf-8")

    out = io.StringIO()
    with redirect_stdout(out):
        target = promote_run(out_dir=out_dir, report_path=report_path,
                             target=tmp_path / "models" / "user1" / "w",
                             subject="user1", name="w",
                             structure_config=structure)
    assert "装入来源：model_best.ply" in out.getvalue()
    assert (target / "model.ply").read_text(encoding="utf-8") == "model_best.ply"
    assert (target / "config.yaml").is_file()
    # 产物目录只留 checkpoint 与报告
    assert not (out_dir / "model.ply").exists()
    assert not (out_dir / "model_best.ply").exists()
    assert report_path.is_file()


def test_promote_run_copies_extra_files(tmp_path) -> None:
    """复合拓扑的模型目录要带 static_mesh.npz，否则载入时面表对不上。"""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "model.ply").write_text("final", encoding="utf-8")
    structure = tmp_path / "config.yaml"
    structure.write_text("num_basis_blend: 20\n", encoding="utf-8")
    mesh = tmp_path / "static_mesh.npz"
    mesh.write_bytes(b"stub")
    with redirect_stdout(io.StringIO()):
        target = promote_run(out_dir=out_dir, report_path=tmp_path / "none.json",
                             target=tmp_path / "models" / "user1" / "w",
                             subject="user1", name="w",
                             structure_config=structure, extra_files=[mesh])
    assert (target / "static_mesh.npz").read_bytes() == b"stub"


def test_promote_run_falls_back_to_final_model(tmp_path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "model.ply").write_text("final", encoding="utf-8")
    structure = tmp_path / "config.yaml"
    structure.write_text("num_basis_blend: 20\n", encoding="utf-8")
    with redirect_stdout(io.StringIO()):
        target = promote_run(out_dir=out_dir, report_path=tmp_path / "none.json",
                             target=tmp_path / "models" / "user1" / "w",
                             subject="user1", name="w",
                             structure_config=structure)
    assert (target / "model.ply").read_text(encoding="utf-8") == "final"
