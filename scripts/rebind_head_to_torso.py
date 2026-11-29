#!/usr/bin/env python
"""把「物理上在衣服/领口上、但绑在头面」的高斯改绑到躯干面。

旧 welded 诊断/实验：把绑在头面的衣服高斯改绑到躯干；当前纯头层路线不使用。

为什么：统一焊接模型里，头面绑定的高斯仍可能落在衣服上；它们跟着头动，
躯干绑定的高斯不动 → 同一块衣服出现两层纹理（一层跟头、一层不动）。
按静止位置把颈线以下的头绑定高斯重新投影到最近的躯干面，可保留它们已经
学到的细节，同时让它们以后跟躯干走。

用法::

    python scripts/rebind_head_to_torso.py \
        --init-ply tmp/shoulder/welded_init/model.ply \
        --out tmp/shoulder/welded_init_rebind/model.ply
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ply", type=Path,
                   default=REPO / "tmp/shoulder/welded_init/model.ply")
    p.add_argument("--welded", type=Path,
                   default=REPO / "data/shoulder_mesh/flame2023_welded.npz")
    p.add_argument("--out", type=Path,
                   default=REPO / "tmp/shoulder/welded_init_rebind/model.ply")
    p.add_argument("--subject", default="user1")
    p.add_argument("--base-frame", type=int, default=845)
    p.add_argument("--below-margin", type=float, default=0.0,
                   help="颈根中心下方多少米内算衣服（默认 0；负值更靠下）")
    p.add_argument("--max-dist", type=float, default=0.06,
                   help="离最近躯干面超过该距离的不改绑（米）")
    args = p.parse_args(argv)

    from live3dgsavatar.config import load_config, resolve_data_dir
    from live3dgsavatar.core.deform.tbn import compute_face_tbn
    from live3dgsavatar.core.io import load_ply, save_ply
    from live3dgsavatar.core.types import Mesh
    from live3dgsavatar.data.welded_mesh import load as load_welded

    dev = "cuda"
    cfg = load_config(); cfg.set("subject", args.subject)
    data = resolve_data_dir(cfg)
    avatar = load_ply(args.init_ply, device=dev)
    wm = load_welded(args.welded).to(dev)
    nh = int(wm.meta["n_head_faces"])
    with np.load(data / "render_inputs.npz", allow_pickle=True) as d:
        mesh_np = np.asarray(d["mesh"][args.base_frame], np.float32)
    base = torch.from_numpy(mesh_np).to(dev)
    welded = wm.build_frame(base[None])[0]
    mesh = Mesh(verts=welded[None], faces=wm.faces, uvs=wm.uvs,
                uv_faces=wm.uv_faces)
    with torch.no_grad():
        gs = avatar.deform(mesh, torch.zeros(1, 129, device=dev))
        pos = gs.xyz[0]                                        # [N,3]
    head_bound = avatar.binding_face_id < nh
    ring = torch.as_tensor(wm.head_ring, device=dev)
    neck_y = welded[ring].mean(0)[1]
    sel = head_bound & (pos[:, 1] < neck_y - float(args.below_margin))
    idx = torch.where(sel)[0]
    if idx.numel() == 0:
        print("没有需要改绑的高斯"); return 0

    tris = welded[wm.faces[nh:]]                               # [F,3,3]
    centers = tris.mean(1)                                     # [F,3]
    tbn = compute_face_tbn(tris[None], wm.uvs[wm.uv_faces[nh:]])[0]
    p = pos[idx]
    best_d = torch.full((p.shape[0],), 1e9, device=dev)
    best_f = torch.zeros(p.shape[0], dtype=torch.long, device=dev)
    for s in range(0, p.shape[0], 2048):
        d = torch.cdist(p[s:s + 2048], centers)                # [m,F]
        v, f = d.min(1)
        best_d[s:s + 2048] = v; best_f[s:s + 2048] = f
    keep = best_d < float(args.max_dist)
    idx, best_f, best_d = idx[keep], best_f[keep], best_d[keep]
    q = pos[idx]
    R = tbn[best_f]                                            # [m,3,3]
    xyz_t = torch.einsum("mji,mj->mi", R, q - centers[best_f])
    bary = torch.full((idx.numel(), 3), 1.0 / 3.0, device=dev)

    avatar.binding_face_id.data[idx] = nh + best_f
    avatar.binding_face_bary.data[idx] = bary
    avatar.xyz.data[idx] = xyz_t
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    save_ply(avatar, out)
    # 旁边的 config/welded_meta 一起复制，训练目录结构保持一致
    for name in ("config.yaml", "welded_meta.json"):
        src = args.init_ply.parent / name
        if src.is_file(): shutil.copy2(src, out.parent / name)
    print(f"改绑 {idx.numel()} 个头绑定高斯 → 躯干面"
          f"（颈线 y={float(neck_y):.4f}，最大距离 {float(best_d.max()):.4f} m）")
    print(f"输出：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
