"""脚本入口薄层：CLI 在 `commands/`，脚本只转发。"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

#: 已完成迁移的数据流/评测入口（新增入口应加入此表）
THIN_ENTRIES = (
    "render_test.py",
    "train.py",
    "build_dataset.py",
)


def test_entry_scripts_only_forward() -> None:
    for name in THIN_ENTRIES:
        path = REPO_ROOT / "scripts" / name
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= 40, f"{name} 过厚：{len(lines)} 行，应只转发"
        assert "live3dgsavatar.commands" in text, f"{name} 应调用 commands"
        assert "def main(" not in text, f"{name} 不应自己实现 main"


def test_commands_expose_main() -> None:
    import importlib

    modules = (
        "render_test", "train", "build_dataset", "prepare_video", "matte",
        "build_regions",
    )
    for name in modules:
        mod = importlib.import_module(f"live3dgsavatar.commands.{name}")
        assert callable(getattr(mod, "main", None)), name


def test_data_build_modules_import_without_gpu() -> None:
    import importlib

    importlib.import_module("live3dgsavatar.pipeline.build_dataset")
    for name in ("video", "matte", "regions", "cache"):
        importlib.import_module(f"live3dgsavatar.data.build.{name}")
