#!/usr/bin/env python
"""把 `configs/models.yaml` 的家族默认值导出成 shell 变量。

用法：
    eval "$(python scripts/show_family.py --name unified --shell)"
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="导出模型家族默认值")
    p.add_argument("--name", required=True)
    p.add_argument("--shell", action="store_true")
    args = p.parse_args(argv)
    from live3dgsavatar.pipeline import get_family

    fam = get_family(args.name)
    values = {
        "KIND": fam.kind,
        "MASK": fam.mask,
        "HEAD": fam.head or "",
        "TORSO": fam.torso,
        "HAIR": fam.hair,
    }
    for key, value in values.items():
        print(f"FAMILY_{key}={shlex.quote(str(value))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
