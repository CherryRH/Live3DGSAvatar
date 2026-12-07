#!/usr/bin/env python
"""渲染测试入口：实现见 `live3dgsavatar.commands.render_test`。"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from live3dgsavatar.commands.render_test import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
