#!/usr/bin/env python
"""可视化 SMPL-X 躯干 + FLAME 头的颈环焊接与颈部转动。

不训练、不生成高斯：只构建复合网格和权重，渲染 rest/侧视/转头，检查
焊接处是否裂开、颈部权重是否连续。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SMPL-X 躯干焊接与转头预览")
    p.add_argument("--subject", default="user1")
    p.add_argument("--frame", type=int, default=2302)
    p.add_argument("--smplx-root", type=Path, default=REPO_ROOT / "data")
    p.add_argument("--gender", default="female")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "output/diag/smplx_weld.png")
    return p.parse_args(argv)


def _boundary_loops(faces):
    from collections import defaultdict
    edge = defaultdict(int)
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            edge[tuple(sorted((int(a), int(b))))] += 1
    bnd = [e for e, c in edge.items() if c == 1]
    adj = defaultdict(list)
    for a, b in bnd:
        adj[a].append(b); adj[b].append(a)
    seen, loops = set(), []
    for s in adj:
        if s in seen:
            continue
        comp, stack = [], [s]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u); comp.append(u); stack += adj[u]
        loops.append(comp)
    return loops, adj


def _order_loop(loop, adj):
    start = min(loop); order, prev, cur = [start], None, start
    while True:
        nxt = [v for v in adj[cur] if v != prev]
        if not nxt:
            break
        step = nxt[0]
        if step == start:
            break
        order.append(step); prev, cur = cur, step
        if len(order) > len(loop):
            break
    return order


def main(argv=None) -> int:
    args = parse_args(argv)
    import numpy as np
    import torch
    import cv2
    import smplx
    import trimesh
    from PIL import Image, ImageDraw
    from smplx.lbs import batch_rodrigues

    from live3dgsavatar.config import load_config
    from live3dgsavatar.data.scene import load_scene
    from live3dgsavatar.data.torso_asset import TorsoAsset

    data_dir = REPO_ROOT / "datasets" / args.subject
    asset = TorsoAsset.load(data_dir / "torso_asset.npz")
    neck_idx = np.asarray(asset.meta["neck_ring_indices"], np.int64)
    n = int(asset.ring_n)
    neck_base = np.asarray(asset.verts, np.float64).reshape(-1, 3)[:n]
    neck_c = neck_base.mean(0)
    neck_w = float(neck_base[:, 0].max() - neck_base[:, 0].min())

    cfg = load_config(); cfg.set("subject", args.subject)
    scene = load_scene(cfg, frames=1, frame_offset=int(args.frame),
                       device="cpu", static_mesh=None)
    head_v = scene.frames[0]["mesh"].numpy().astype(np.float64)
    head_f = scene.faces.numpy().astype(np.int64)
    print("head", head_v.shape, head_f.shape, "neck ring", len(neck_idx))

    model = smplx.create(str(args.smplx_root), model_type="smplx",
                         gender=args.gender, use_pca=False, num_betas=10,
                         batch_size=1)
    # SMPL-X 模板是 T-pose；先把上臂/前臂自然放下，再做焊接预览。
    pose = torch.zeros(1, 165)
    pose[0, 14 * 3 + 2] = np.deg2rad(60.0)    # 右肩
    pose[0, 16 * 3 + 2] = np.deg2rad(-60.0)   # 左肩
    out = model(body_pose=pose[:, 3:66], return_verts=True)
    V = np.asarray(out.vertices.detach().numpy()[0], np.float64)
    J = np.asarray(out.joints.detach().numpy()[0], np.float64)
    W = np.asarray(model.lbs_weights.detach().numpy(), np.float64)
    F = np.asarray(model.faces, np.int64)
    parents = np.asarray(model.parents.detach().numpy(), np.int64)
    joints = [0, 3, 6, 9, 12]
    tw = W[:, joints].sum(1)
    keep = tw > 0.3
    neck_j = J[12]
    near = keep & (np.abs(V[:, 1] - neck_j[1]) < 0.02)
    neck_w_s = float(V[near, 0].max() - V[near, 0].min())
    scale = neck_w / max(neck_w_s, 1e-6)
    V = scale * (V - neck_j) + neck_c
    J = scale * (J - neck_j) + neck_c
    print("scale", round(scale, 4))

    # 关键：按 FLAME 颈环拟合平面切 SMPL-X，而不是随便取一个水平 y。
    # 这样接缝高度/倾斜和 FLAME 环一致。
    _, _, vh = np.linalg.svd(neck_base - neck_c)
    neck_n = vh[-1]
    if float(np.dot(neck_n, np.array([0.0, 1.0, 0.0]))) < 0:
        neck_n = -neck_n
    mesh = trimesh.Trimesh(V, F, process=False)
    # 保留平面负侧（身体在下），切掉头
    neck_origin = neck_c + 0.06 * neck_n
    mesh = trimesh.intersections.slice_mesh_plane(
        mesh, -neck_n, neck_origin, cap=False)
    # 切掉下半身
    waist_y = neck_c[1] - 0.34
    mesh = trimesh.intersections.slice_mesh_plane(
        mesh, np.array([0.0, 1.0, 0.0]), np.array([0.0, waist_y, 0.0]),
        cap=False)
    body_v = np.asarray(mesh.vertices, np.float64)
    body_f = np.asarray(mesh.faces, np.int64)
    # slice 会产生新顶点：权重取最近的原 SMPL-X 顶点（可视化用）。
    from scipy.spatial import cKDTree
    _, nearest = cKDTree(V).query(body_v)
    body_w = W[nearest]
    print("body", body_v.shape, body_f.shape, "neck plane", np.round(neck_n, 3))

    loops, adj = _boundary_loops(body_f)
    cands = []
    for loop in loops:
        pts = body_v[loop]
        c = pts.mean(0)
        cands.append((float(np.linalg.norm(c - neck_c)), loop))
    cands.sort()
    neck_loop = _order_loop(cands[0][1], adj)
    print("neck loop", len(neck_loop), "cands",
          [round(a, 3) for a, _ in cands[:4]])
    _lp = body_v[neck_loop]
    print("loop bounds", np.round(_lp.min(0), 3), np.round(_lp.max(0), 3))

    # 让 FLAME 环和 SMPL-X 边界都按角度排序，桥接时方向一致。
    flame_order = np.argsort(np.arctan2(neck_base[:, 2] - neck_c[2],
                                        neck_base[:, 0] - neck_c[0]))
    flame_ring = neck_idx[flame_order]
    body_ring = np.asarray(neck_loop, np.int64)
    ang = np.arctan2(body_v[body_ring, 2] - neck_c[2],
                     body_v[body_ring, 0] - neck_c[0])
    body_ring = body_ring[np.argsort(ang)]
    # 保证与 FLAME 环同向
    if np.mean(body_v[body_ring, 0] - neck_c[0]) * np.mean(
            neck_base[flame_order, 0] - neck_c[0]) < 0:
        body_ring = body_ring[::-1]

    # 焊口收拢：把 SMPL-X 颈环顶点按角度拉向 FLAME 环的同角度位置，
    # 先缩小 100 边与 30 边的开口差，再桥接，避免大折扇。
    flame_pts = neck_base[flame_order]
    target = flame_pts[(np.arange(len(body_ring)) * n // len(body_ring)) % n]
    body_v[body_ring] = 0.15 * body_v[body_ring] + 0.85 * target

    # 焊口局部 Laplacian 平滑：只动 body 边界顶点，减少桥接后的折面。
    adj_body = [set() for _ in range(len(body_v))]
    for f in body_f:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        adj_body[a].update((b, c)); adj_body[b].update((a, c)); adj_body[c].update((a, b))
    for _ in range(8):
        old = body_v.copy()
        for v in body_ring:
            nb = list(adj_body[v])
            if nb:
                body_v[v] = 0.5 * old[v] + 0.5 * old[nb].mean(axis=0)

    off = len(head_v)
    comp_v = np.concatenate([head_v, body_v], axis=0)
    comp_f = [head_f]
    comp_f.append(body_f + off)
    # 桥接：每个 body 边界边对应一个 FLAME 环段，形成三角带。
    m = len(body_ring)
    bridge = []
    for j in range(m):
        a = j * n // m
        b = (a + 1) % n
        bj = body_ring[j]
        bj1 = body_ring[(j + 1) % m]
        bridge.append([flame_ring[a], flame_ring[b], bj + off])
        bridge.append([bj + off, flame_ring[b], bj1 + off])
    comp_f = np.concatenate([np.concatenate(comp_f, 0),
                             np.asarray(bridge, np.int64)], axis=0)
    weights = np.zeros((len(comp_v), 55), np.float64)
    weights[:len(head_v), 12] = 1.0
    weights[off:] = body_w
    s = weights.sum(1, keepdims=True)
    weights = weights / np.maximum(s, 1e-9)
    print("composite", comp_v.shape, comp_f.shape)

    # 固定相机；转头用 SMPL-X neck 关节的局部旋转。
    w2v = scene.R.numpy().astype(np.float64), scene.T.numpy().astype(np.float64)
    Rc, Tc = w2v
    K = scene.K.numpy().astype(np.float64)
    H, W = scene.height, scene.width

    def posed(angle_deg):
        # 手写 chain：M_j = M_parent @ T(J_j) @ R_j @ T(-J_j)
        rots = np.tile(np.eye(3), (55, 1, 1))
        a = np.deg2rad(angle_deg)
        rots[12] = np.array([[np.cos(a), 0, np.sin(a)],
                             [0, 1, 0],
                             [-np.sin(a), 0, np.cos(a)]])
        Ms = np.tile(np.eye(4), (55, 1, 1))
        for j in range(55):
            Tj = np.eye(4); Tj[:3, 3] = J[j]
            Tji = np.eye(4); Tji[:3, 3] = -J[j]
            R = np.eye(4); R[:3, :3] = rots[j]
            local = Tj @ R @ Tji
            pj = int(parents[j])
            Ms[j] = (Ms[pj] @ local) if pj >= 0 else local
        vh = np.concatenate([comp_v, np.ones((len(comp_v), 1))], 1)
        out = np.zeros_like(comp_v)
        for j in range(55):
            w = weights[:, j]
            if not np.any(w > 1e-4):
                continue
            out += w[:, None] * (vh @ Ms[j].T)[:, :3]
        return out

    def draw(verts, yaw=0.0, size=520):
        # 相机绕整模型中心旋转
        center = comp_v.mean(0)
        a = np.deg2rad(yaw)
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0],
                       [-np.sin(a), 0, np.cos(a)]], np.float64)
        vv = (verts - center) @ Ry.T + center
        cam = vv @ Rc.T + Tc
        uv = (cam @ K.T); uv = uv[:, :2] / np.clip(cam[:, 2:3], 1e-6, None)
        xs, ys = uv[:, 0], uv[:, 1]
        lo = np.array([xs.min(), ys.min()]); hi = np.array([xs.max(), ys.max()])
        sc = min((size - 20) / (hi[0] - lo[0]), (size - 40) / (hi[1] - lo[1]))
        pts = np.stack([size / 2 + (xs - (lo[0] + hi[0]) / 2) * sc,
                        (size - 20) / 2 + (ys - (lo[1] + hi[1]) / 2) * sc], 1)
        img = np.full((size, size, 3), 245, np.uint8)
        # 面深度排序（远到近）
        tri = vv[comp_f]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
        depth = cam[comp_f][:, :, 2].mean(1)
        order = np.argsort(depth)[::-1]
        view = Rc[2]
        for fi in order:
            f = comp_f[fi]
            p = pts[f].astype(np.int32)
            shade = float(np.clip(abs(nrm[fi] @ view), 0.2, 1.0))
            c = int(70 + 160 * shade)
            col = (c, c, min(255, c + 5))
            cv2.fillPoly(img, [p], col)
            cv2.polylines(img, [p], True, (150, 150, 150), 1)
        return img

    rest = posed(0)
    imgs = [(rest, 0, "rest front"), (rest, 90, "rest side +90"),
            (posed(30), 0, "neck +30"), (posed(60), 0, "neck +60"),
            (posed(-30), 0, "neck -30"), (posed(-60), 0, "neck -60")]
    tiles = []
    for verts, yaw, label in imgs:
        im = draw(verts, yaw)
        pim = Image.fromarray(im); d = ImageDraw.Draw(pim)
        d.text((8, 6), label, fill=(0, 0, 0))
        tiles.append(pim)
    sheet = Image.new("RGB", (520 * len(tiles), 540), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * 520, 20))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
