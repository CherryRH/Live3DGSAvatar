"""把 RDF 烘焙的 mesh 转成"颈椎蒙皮"语义（颈根不转、头骨转）。

RDF 的 `x` 分段：`[exp 100][global 3][neck 3][jaw 3][eye_l 3][eye_r 3][trans 3]`，
它用 FLAME LBS 的 global 旋转整头（颈根环也跟着转）。真实 GT 的转头是颈椎蒙皮。
这里对每一帧：撤销整头刚性旋转，再按头骨权重（1−root）重放。

在 `build_dataset` 的烘焙阶段自动调用（不再需要单独的 rebake 脚本）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def cervicalize_dir(data_dir: Path, *, verbose: bool = True) -> int:
    """就地重烘焙 `data_dir/render_inputs.npz`；返回处理帧数。"""
    from .pose_drive import PoseDriver, _kabsch

    data_dir = Path(data_dir)
    baked = data_dir / "render_inputs.npz"
    if not baked.is_file():
        raise FileNotFoundError(baked)
    if not (data_dir / "rdf_tracking.npz").is_file():
        raise FileNotFoundError(data_dir / "rdf_tracking.npz")

    driver = PoseDriver(data_dir, device="cpu")
    base = driver.base_index()
    w = driver.head_weight.double()
    head = w > 0.99
    mesh = driver.mesh.clone()
    m_base = mesh[base]
    for idx in range(driver.frames):
        if idx == base:
            continue
        R, _t = _kabsch(m_base[head].double(), mesh[idx][head].double())
        J = driver.joint(idx).double()
        v = mesh[idx].double()
        v0 = (R.T @ (v - J).T).T + J
        mesh[idx] = (v0 + w.unsqueeze(1) * ((R @ (v0 - J).T).T + J - v0)).float()

    z = dict(np.load(baked, allow_pickle=True))
    z["mesh"] = mesh.numpy()
    np.savez(baked, **z)
    if verbose:
        print(f"  颈椎蒙皮重烘焙：{driver.frames} 帧（base={base}）")
    return driver.frames
