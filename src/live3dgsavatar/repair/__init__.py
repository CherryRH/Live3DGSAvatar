"""修复图生成（内核模块）。入口：`live3dgsavatar.repair.generate.main`。"""
from .generate import main  # noqa: F401

__all__ = ["main"]
