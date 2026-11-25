#!/usr/bin/env python
"""把 RDF 烘焙的 mesh 重烘焙成"颈椎蒙皮"语义（颈根不转、头骨转）。

RDF 的 `x` 明确分段：`[exp 100][global 3][neck 3][jaw 3][eye_l 3][eye_r 3][trans 3]`，
它用 FLAME LBS 的 global 旋转整头（颈根环也转）。真实 GT 的转头是颈椎蒙皮：
颈根/肩膀基本不动。这里对每一帧：

    R  = Kabsch(头骨带)：base → 当前帧
    J  = 颈根关节
    v0 = R⁻¹ (v − J) + J          # 先撤销整头刚性旋转
    v' = v0 + w·(R(v0 − J) + J − v0)   # 再按头骨权重（1−root）重放

用法（先输出到新目录核对，再覆盖）::

    python scripts/rebake_cervical.py --subject user1 --out /tmp/user1_cervical
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="重烘焙为颈椎蒙皮")
    p.add_argument("--subject", required=True)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    from live3dgsavatar.tracking.pose_drive import PoseDriver, _kabsch

    data = REPO_ROOT / "datasets" / args.subject
    src = data / "render_inputs.npz"
    out = Path(args.out) if args.out else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / "render_inputs.npz")
        src = out / "render_inputs.npz"

    d = PoseDriver(data, device="cpu")
    base = d.base_index()
    w = d.head_weight.double()
    head = w > 0.99
    mesh = d.mesh.clone()
    m_base = mesh[base]

    for idx in range(d.frames):
        if idx == base:
            continue
        R, _t = _kabsch(m_base[head].double(), mesh[idx][head].double())
        J = d.joint(idx).double()
        v = mesh[idx].double()
        v0 = (R.T @ (v - J).T).T + J
        v2 = v0 + w.unsqueeze(1) * ((R @ (v0 - J).T).T + J - v0)
        mesh[idx] = v2.float()

    z = dict(np.load(src, allow_pickle=True))
    z["mesh"] = mesh.numpy()
    target = src if out is None else out / "render_inputs.npz"
    np.savez(target, **z)
    print(f"rebaked {d.frames} frames -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
