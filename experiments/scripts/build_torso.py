"""躯干资产生成命令：从数据集与 `configs/torso.yaml` 程序化生成。"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="从配置程序化生成 torso_asset.npz")
    p.add_argument("--subject", required=True)
    p.add_argument("--frame", type=int, default=None,
                   help="参考帧（默认 |yaw|+|pitch| 最小的帧）")
    p.add_argument("--out", type=Path, default=None,
                   help="输出路径（默认 datasets/<对象>/torso_asset.npz）")
    p.add_argument("--no-force", dest="force", action="store_false",
                   default=True, help="已存在时复用")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from live3dgsavatar.config import load_config, resolve_data_dir
    from experiments.torso.torso_build import ensure_torso_asset, load_torso_config

    cfg = load_config()
    cfg.set("subject", args.subject)
    load_torso_config(cfg)
    data_dir = Path(resolve_data_dir(cfg))
    out = ensure_torso_asset(data_dir, cfg, frame=args.frame, out=args.out,
                             force=bool(args.force))
    import numpy as np, json
    with np.load(out, allow_pickle=True) as d:
        meta = json.loads(str(d["meta"]))
    print(f"躯干资产：{out}（rings {meta.get('rings')}，"
          f"frame {meta.get('frame')}，drop {meta.get('params', {}).get('drop')}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
