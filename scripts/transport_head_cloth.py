#!/usr/bin/env python
"""把颈线以下、绑在头面但物理上在衣服上的高斯“迁移”到躯干面。

旧 welded 诊断/实验：迁移颈线以下的头面衣服高斯；当前纯头层路线不使用。

与 `rebind_head_to_torso.py` 的区别：
- 用**最近三角面的最近点 + 重心坐标**，不是面心/固定 1/3；
- 迁移后的高斯放在躯干面上（`xyz_t=0`），scale/rotation 重置为躯干先验，
  避免头层大尺度/法向偏移在胸口拉出尖刺；
- 保留原颜色/不透明度（细节），基清零（几何由躯干网格负责）。

用法::

    python scripts/transport_head_cloth.py \
        --init-ply tmp/shoulder/welded_init/model.ply \
        --out tmp/shoulder/welded_init_transport/model.ply
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def closest_on_triangle(p, a, b, c):
    """标量版最近点；返回 (q[3], bary[3])。Ericson 的区域判据。"""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a, torch.tensor([1.0, 0.0, 0.0], device=p.device)
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b, torch.tensor([0.0, 1.0, 0.0], device=p.device)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return a + v * ab, torch.tensor([1 - v, v, 0.0], device=p.device)
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c, torch.tensor([0.0, 0.0, 1.0], device=p.device)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return a + w * ac, torch.tensor([1 - w, 0.0, w], device=p.device)
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), torch.tensor([0.0, 1 - w, w], device=p.device)
    denom = 1.0 / (va + vb + vc)
    v, w = vb * denom, vc * denom
    return a + ab * v + ac * w, torch.tensor([1 - v - w, v, w],
                                             device=p.device)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ply", type=Path,
                   default=REPO / "tmp/shoulder/welded_init/model.ply")
    p.add_argument("--welded", type=Path,
                   default=REPO / "data/shoulder_mesh/flame2023_welded.npz")
    p.add_argument("--out", type=Path,
                   default=REPO / "tmp/shoulder/welded_init_transport/model.ply")
    p.add_argument("--subject", default="user1")
    p.add_argument("--base-frame", type=int, default=845)
    p.add_argument("--below-margin", type=float, default=0.0)
    p.add_argument("--max-dist", type=float, default=0.06)
    p.add_argument("--scale", type=float, default=0.0008)
    args = p.parse_args(argv)

    from live3dgsavatar.config import load_config, resolve_data_dir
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
        pos = gs.xyz[0]
    head_bound = avatar.binding_face_id < nh
    ring = torch.as_tensor(wm.head_ring, device=dev)
    neck_y = welded[ring].mean(0)[1]
    sel = head_bound & (pos[:, 1] < neck_y - float(args.below_margin))
    idx = torch.where(sel)[0]
    if idx.numel() == 0:
        print("没有需要迁移的高斯"); return 0

    tris = welded[wm.faces[nh:]]
    centers = tris.mean(1)
    p_sel = pos[idx]
    best_d = torch.full((p_sel.shape[0],), 1e9, device=dev)
    best_f = torch.zeros(p_sel.shape[0], dtype=torch.long, device=dev)
    for s in range(0, p_sel.shape[0], 1024):
        d = torch.cdist(p_sel[s:s + 1024], centers)
        v, f = d.min(1)
        best_d[s:s + 1024] = v; best_f[s:s + 1024] = f
    keep = best_d < float(args.max_dist)
    idx, best_f = idx[keep], best_f[keep]

    barys = []
    for j in range(idx.numel()):
        f = int(best_f[j])
        _, bary = closest_on_triangle(p_sel[keep][j], tris[f, 0], tris[f, 1],
                                      tris[f, 2])
        barys.append(bary)
    barys = torch.stack(barys, 0)
    avatar.binding_face_id.data[idx] = nh + best_f
    avatar.binding_face_bary.data[idx] = barys
    avatar.xyz.data[idx] = 0.0
    avatar.rotation.data[idx] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
    avatar.scaling.data[idx] = torch.tensor([args.scale] * 3,
                                             device=dev).log()
    for t in (avatar.xyz_b, avatar.rotation_b, avatar.color_b):
        t.data[:, idx] = 0.0

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    save_ply(avatar, out)
    for name in ("config.yaml", "welded_meta.json"):
        src = args.init_ply.parent / name
        if src.is_file(): shutil.copy2(src, out.parent / name)
    print(f"迁移 {idx.numel()} 个头绑定高斯 → 躯干面（最近点重心，scale={args.scale}）")
    print(f"输出：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
