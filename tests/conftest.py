"""pytest 的路径引导。

项目的自研 runner（`tests/run_tests.py`）会把 `tests/` 与 `src/` 塞进
`sys.path`；直接用 `pytest tests/unit` 时没有这一步，`from support import ...`
会 `ModuleNotFoundError`（曾经 8 个模块收集失败，其中包括唯一的架构护栏）。
这里补上同一份引导，让两种跑法看到同一套模块。
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPO_ROOT / "tests", _REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
