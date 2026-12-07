#!/usr/bin/env python
"""数据集构建入口：实现见 `live3dgsavatar.commands.build_dataset`。"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from live3dgsavatar.commands.build_dataset import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
