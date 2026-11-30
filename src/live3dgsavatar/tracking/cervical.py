"""把 RDF 烘焙的 mesh 转成"颈椎蒙皮"语义（颈根不转、头骨转）。

RDF 的 `x` 分段：`[exp 100][global 3][neck 3][jaw 3][eye_l 3][eye_r 3][trans 3]`，
它用 FLAME LBS 的 global 旋转整头（颈根环也跟着转）；数据集的 alpha/颈根轮廓
表明 GT 的颈根没有跟着头骨整圈转。这里对每一帧：用头骨顶点（`w_h>0.99`）的
Kabsch 求整头旋转 `R`（即 `global @ neck` 的效果），把 `R` 从所有顶点上撤销，
再按头骨权重（`1−root`）重放。

注意：

- 本函数**只改 `mesh`，不改 `blend_weight`**；驱动里的头姿段仍是
  `global @ neck` 的复合值，不拆成 global/neck 两段。
- 只在 `build_dataset` 的 `schema=rdf` 分支调用一次。对已经重烘焙过的 mesh
  再调用会二次反转颈根（不是幂等操作）。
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
