#!/usr/bin/env python
"""`avatar` 命令的薄转发（实现见 `live3dgsavatar/commands/` 下的 avatar 模块）。"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from live3dgsavatar.commands.avatar import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
