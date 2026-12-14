#!/usr/bin/env python
"""用 SyncFix 对整幅渲染图做联合修复（全图，不走掩码）。

这是后训练的第二种标签来源：
    find_defects 的 views/  -> SyncFix 多视图 -> <out>/*.png -> refine

⚠️ SyncFix 是独立仓库/环境；仓库与权重路径必须显式给出（configs/local.yaml
或命令行），运行时检测失败会直接报错。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SyncFix 全图联合修复标签")
    p.add_argument("--defects", type=Path, required=True,
                   help="find_defects 产物目录（含 views/、refs/）")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--python", default="syncfix",
                   help="SyncFix 的 conda 环境名或 python 可执行文件")
    p.add_argument("--model", required=True)
    p.add_argument("--n-per-pass", type=int, default=4)
    p.add_argument("--ref-size", type=int, default=4)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    repo = Path(args.repo).expanduser().resolve()
    # 必须是绝对路径：subprocess 的 cwd 是 repo，相对路径会被解析成 repo/repo/…
    infer = repo / "inference.py"
    model = Path(args.model).expanduser()
    # SyncFix 在它自己的仓库目录下运行，相对路径会失效 —— 统一转绝对路径
    defects = Path(args.defects).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    model = model.resolve()
    views = defects / "views"
    refs = defects / "refs"
    if not infer.is_file():
        raise SystemExit(f"[error] 找不到 SyncFix inference.py：{infer}")
    if not model.exists():
        raise SystemExit(f"[error] 找不到 SyncFix 权重：{model}")
    if not views.is_dir():
        raise SystemExit(f"[error] 没有待修复的 views：{views}")
    out.mkdir(parents=True, exist_ok=True)
    # 输出目录按视角标签命名；先清掉上次残留，避免少视角时混入旧图。
    for stale in out.glob("*.png"):
        stale.unlink()

    py = Path(args.python).expanduser()
    if py.is_file():
        pycmd = [str(py)]
    else:
        pycmd = ["conda", "run", "-n", args.python,
                 "--no-capture-output", "python"]
    cmd = [*pycmd, str(infer),
           "--input_image", str(views),
           "--ref_image", str(refs),
           "--model_path", str(model),
           "--output_dir", str(out),
           "--n_per_pass", str(args.n_per_pass),
           "--ref_size", str(args.ref_size),
           "--height", str(args.height),
           "--width", str(args.width),
           "--seed", str(args.seed)]
    print("$ " + " ".join(cmd), flush=True)
    if args.dry_run:
        return 0
    p = subprocess.run(cmd, cwd=str(repo), check=False)
    if p.returncode != 0:
        print("[error] SyncFix 推理失败；检查 syncfix conda 环境与权重",
              file=sys.stderr)
    return p.returncode


if __name__ == "__main__":
    raise SystemExit(main())
