"""`scripts/train.py` 里可离线验证的部分：结构配置的解析与回退。

真实训练要 GPU（CUDA 扩展 + nvdiffrast），这里只测"配置从哪来"。
这条回退链是有来由的：训练**新模型**时 `<models_dir>/<subject>/<work>/`
还不存在，若直接走 `resolve_model_config` 会报"还没有选择模型" ——
那句错误会让人以为数据或模型选错了，其实是"还没训过"。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from script_loader import load_script

from live3dgsavatar.data.models import promote_model

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "train.py"


def _load():
    from live3dgsavatar import pipeline
    return pipeline


def _write(path: Path, text: str = "model:\n  tex_size: 128\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ------------------------------------------------------------------ 回退链 --


def test_explicit_config_wins(tmp_path) -> None:
    m = _load()
    explicit = _write(tmp_path / "custom.yaml")
    models = tmp_path / "models"
    _write(models / "s" / "w" / "config.yaml")
    assert m.resolve_structure_config(models, "s", "w", explicit=explicit) == explicit


def test_uses_matching_work_config_when_present(tmp_path) -> None:
    m = _load()
    models = tmp_path / "models"
    direct = _write(models / "s" / "w" / "config.yaml")
    _write(models / "s" / "other" / "config.yaml")
    assert m.resolve_structure_config(models, "s", "w") == direct


def test_falls_back_to_sibling_work(tmp_path) -> None:
    """训练新版本时没有 `<work>/config.yaml`，用同对象下任一版本的结构。"""
    m = _load()
    models = tmp_path / "models"
    sibling = _write(models / "s" / "test" / "config.yaml")
    assert m.resolve_structure_config(models, "s", "smoke") == sibling


def test_falls_back_to_repo_default(tmp_path) -> None:
    m = _load()
    models = tmp_path / "models"
    models.mkdir()
    default = _write(tmp_path / "configs" / "model.yaml")
    assert m.resolve_structure_config(models, "s", "w",
                                      repo_default=default) == default


def test_reports_clearly_when_nothing_found(tmp_path) -> None:
    """全都没有时要说明"训练新模型需要结构配置"，而不是"没选模型"。"""
    m = _load()
    models = tmp_path / "models"
    models.mkdir()
    with pytest.raises(FileNotFoundError, match="model-config"):
        m.resolve_structure_config(models, "s", "w")


def test_explicit_missing_file_is_reported(tmp_path) -> None:
    m = _load()
    with pytest.raises(FileNotFoundError, match="不存在"):
        m.resolve_structure_config(tmp_path, "s", "w",
                                   explicit=tmp_path / "nope.yaml")


def test_snapshot_structure_config_survives_source_removal(tmp_path) -> None:
    """训练期间源模型目录可能被清理；开训前必须留一份结构配置快照。"""
    m = _load()
    src = _write(tmp_path / "models" / "s" / "w" / "config.yaml",
                 "model:\n  tex_size: 128\n")
    snap = m.snapshot_structure_config(src, tmp_path / "out")
    src.unlink()
    assert snap.is_file()
    assert "tex_size: 128" in snap.read_text(encoding="utf-8")


def test_snapshot_structure_config_reports_missing_source(tmp_path) -> None:
    m = _load()
    with pytest.raises(FileNotFoundError):
        m.snapshot_structure_config(tmp_path / "nope.yaml", tmp_path / "out")


# --------------------------------------------------------------- 仓库模板 --


def test_repo_template_is_valid() -> None:
    """`configs/fit_template.yaml::structure` 必须能被 `AvatarConfig` 读出来。"""
    from live3dgsavatar.core.avatar import AvatarConfig

    path = REPO_ROOT / "configs" / "fit_template.yaml"
    assert path.is_file()
    cfg = AvatarConfig.from_yaml(path)
    assert cfg.tex_size > 0 and cfg.num_basis_in > 0 and cfg.num_basis_blend > 0


# --------------------------------------------------------------- 模型落地 --


def test_promote_copies_model_structure_and_report(tmp_path) -> None:
    """把训练产物装进 `models/<对象>/<版本>/`，渲染侧才认得出来。"""
    m = _load()
    src = tmp_path / "out"
    src.mkdir()
    (src / "model.ply").write_bytes(b"ply-data")
    (src / "config.yaml").write_text("model:\n  tex_size: 256\n", encoding="utf-8")
    (src / "report.json").write_text("{\"best_psnr\": 29.0}", encoding="utf-8")

    target = tmp_path / "models" / "s" / "w"
    out = promote_model(source_ply=src / "model.ply",
                          structure_config=src / "config.yaml",
                          report=src / "report.json", target=target)

    assert out == target
    assert (target / "model.ply").read_bytes() == b"ply-data"
    assert (target / "config.yaml").is_file()
    assert (target / "report.json").is_file()


def test_promote_overwrites_existing_model(tmp_path) -> None:
    """同名版本直接覆盖：训练产物就落在 models/<对象>/<版本>，没有 promote 流程。"""
    m = _load()
    src = tmp_path / "model.ply"
    src.write_bytes(b"x")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("model: {}\n", encoding="utf-8")
    target = tmp_path / "models" / "s" / "w"
    promote_model(source_ply=src, structure_config=cfg, report=None, target=target)

    src.write_bytes(b"y")
    promote_model(source_ply=src, structure_config=cfg, report=None, target=target)
    assert (target / "model.ply").read_bytes() == b"y"


def test_promote_reports_missing_source(tmp_path) -> None:
    m = _load()
    cfg = tmp_path / "config.yaml"
    cfg.write_text("model: {}\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="找不到"):
        promote_model(source_ply=tmp_path / "nope.ply",
                        structure_config=cfg, report=None,
                        target=tmp_path / "models" / "s" / "w")


def test_promote_without_report_is_allowed(tmp_path) -> None:
    m = _load()
    src = tmp_path / "model.ply"
    src.write_bytes(b"x")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("model: {}\n", encoding="utf-8")
    target = tmp_path / "models" / "s" / "w"
    promote_model(source_ply=src, structure_config=cfg, report=None, target=target)
    assert not (target / "report.json").exists()


# ------------------------------------------------------ 数据集构建脚本 --


def test_build_dataset_new_dataset_from_baked_source(tmp_path) -> None:
    """已烘焙的来源 → 数据集（images/ + render_inputs.npz）。

    这是 `scripts/build_dataset.py` 的后半段：前端只负责拿到跟踪结果，整理交给这里。
    """
    import numpy as np

    from live3dgsavatar.pipeline import build_dataset as m
    src = tmp_path / "src"
    (src / "images").mkdir(parents=True)
    n, v = 3, 6
    np.savez(src / "render_inputs.npz",
             mesh=np.zeros((n, v, 3), np.float32),
             blend_weight=np.zeros((n, 129), np.float32),
             K=np.eye(3), w2v=np.eye(4),
             width=np.int64(8), height=np.int64(8),
             names=np.array([f"{i:05d}" for i in range(n)]))
    from PIL import Image

    for i in range(n):
        Image.fromarray(np.zeros((8, 8, 4), np.uint8)).save(
            src / "images" / f"{i:05d}.png")

    out = tmp_path / "datasets" / "ds1"
    m.build(source=src, out_dir=out, flame_dir=tmp_path,
            base_dataset=None, limit=0, force=False)

    assert (out / "images").is_dir()
    with np.load(out / "render_inputs.npz", allow_pickle=True) as d:
        for key in ("mesh", "blend_weight", "K", "w2v", "width", "height", "names"):
            assert key in d.files, key
        assert int(d["mesh"].shape[0]) == n


def test_build_dataset_cli_from_alias_is_not_shadowed() -> None:
    """位置参数与 --from 共用 destination 时，argparse 会把 --from 覆盖成 None。"""
    from live3dgsavatar.commands.build_dataset import parse_args

    assert parse_args(["--from", "/src", "--out", "/out"]).source == "/src"
    assert parse_args(["/src"]).source == "/src"


def test_build_dataset_refuses_to_overwrite(tmp_path) -> None:
    from live3dgsavatar.pipeline import build_dataset as m
    out = tmp_path / "ds"
    out.mkdir()
    (out / "render_inputs.npz").write_bytes(b"x")
    with pytest.raises(FileExistsError, match="force"):
        m.build(source=tmp_path, out_dir=out, flame_dir=tmp_path,
                base_dataset=None, force=False)


def test_build_dataset_requires_images_for_every_frame(tmp_path) -> None:
    """图像与跟踪结果必须一一对应：缺一张就报错，不能悄悄跳过。"""
    import numpy as np

    from live3dgsavatar.pipeline import build_dataset as m
    src = tmp_path / "src"
    (src / "images").mkdir(parents=True)
    np.savez(src / "render_inputs.npz",
             mesh=np.zeros((2, 6, 3), np.float32),
             blend_weight=np.zeros((2, 129), np.float32),
             K=np.eye(3), w2v=np.eye(4),
             width=np.int64(8), height=np.int64(8),
             names=np.array(["0", "1"]))
    with pytest.raises(FileNotFoundError, match="缺少第 0 帧"):
        m.build(source=src, out_dir=tmp_path / "out", flame_dir=tmp_path,
                base_dataset=None, force=False)


def test_build_dataset_renames_images_to_five_digits(tmp_path) -> None:
    """构建出的数据集图像一律 `00000.png …`，与 npz 行序一致。"""
    import numpy as np

    from live3dgsavatar.pipeline import build_dataset as m
    src = tmp_path / "src"
    (src / "images").mkdir(parents=True)
    n = 2
    np.savez(src / "render_inputs.npz",
             mesh=np.zeros((n, 6, 3), np.float32),
             blend_weight=np.zeros((n, 129), np.float32),
             K=np.eye(3), w2v=np.eye(4),
             width=np.int64(8), height=np.int64(8),
             names=np.array(["frame_1", "frame_2"]))
    from PIL import Image

    for name in ("frame_1", "frame_2"):
        Image.fromarray(np.zeros((8, 8, 4), np.uint8)).save(
            src / "images" / f"{name}.png")

    out = tmp_path / "ds"
    m.build(source=src, out_dir=out, flame_dir=tmp_path, base_dataset=None)
    assert sorted(p.name for p in (out / "images").iterdir()) == [
        "00000.png", "00001.png"]
    with np.load(out / "render_inputs.npz", allow_pickle=True) as d:
        assert list(d["names"]) == ["00000", "00001"]


# ------------------------------------------------------- 缺陷定位脚本 --


def test_structure_config_fallback_skips_merged_works(tmp_path) -> None:
    """合并模型（带 static_mesh.npz）的结构不能当新模型的结构。"""
    m = _load()
    merged = tmp_path / "models" / "s" / "layered"
    merged.mkdir(parents=True)
    (merged / "config.yaml").write_text("model:\n  tex_size: 456\n",
                                        encoding="utf-8")
    (merged / "static_mesh.npz").write_bytes(b"")
    plain = tmp_path / "models" / "s" / "head"
    plain.mkdir(parents=True)
    (plain / "config.yaml").write_text("model:\n  tex_size: 256\n",
                                       encoding="utf-8")
    got = m.resolve_structure_config(tmp_path / "models", "s", "brand_new")
    assert got == plain / "config.yaml"


def test_structure_config_fallback_falls_back_to_repo_default(tmp_path) -> None:
    m = _load()
    merged = tmp_path / "models" / "s" / "layered"
    merged.mkdir(parents=True)
    (merged / "config.yaml").write_text("model:\n  tex_size: 456\n",
                                        encoding="utf-8")
    (merged / "static_mesh.npz").write_bytes(b"")
    default = tmp_path / "configs" / "model.yaml"
    default.parent.mkdir(parents=True)
    default.write_text("model:\n  tex_size: 256\n", encoding="utf-8")
    got = m.resolve_structure_config(tmp_path / "models", "s", "brand_new",
                                     repo_default=default)
    assert got == default
