#!/usr/bin/env python
"""把 `datasets/<对象>/torso.obj` 转成训练用的静态资产（含柱面 UV）。

`build_torso.py` 只产出几何（OBJ 没有 UV），而高斯绑定需要 UV 光栅化。
本脚本补上三角化 + 柱面参数化，写 `torso_asset.npz`。

用法::

    python scripts/build_torso.py --subject user1          # 生成 torso.obj
    python scripts/prepare_torso_asset.py --subject user1   # 生成 torso_asset.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="躯干模板 → 训练资产（几何 + UV）")
    p.add_argument("--subject", required=True)
    p.add_argument("--obj", type=Path, default=None,
                   help="默认 datasets/<对象>/torso.obj")
    p.add_argument("--out", type=Path, default=None,
                   help="默认 datasets/<对象>/torso_asset.npz")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)

    from live3dgsavatar.data.torso_asset import TorsoAsset

    obj = args.obj or (REPO_ROOT / "datasets" / args.subject / "torso.obj")
    out = args.out or (REPO_ROOT / "datasets" / args.subject / "torso_asset.npz")
    if not Path(obj).is_file():
        raise SystemExit(f"[error] 找不到 {obj}；先跑 scripts/build_torso.py")
    if Path(out).exists() and not args.force:
        raise SystemExit(f"[error] {out} 已存在；确认重跑请加 --force")

    asset = TorsoAsset.from_obj(Path(obj))
    asset.save(Path(out))
    print(f"躯干资产：{out}")
    print(f"  顶点 {asset.verts.shape[0]}  面 {asset.faces.shape[0]}  "
          f"UV 顶点 {asset.uvs.shape[0]}  环 {asset.rings}(×{asset.ring_n})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
