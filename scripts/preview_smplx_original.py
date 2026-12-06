#!/usr/bin/env python
"""原始 SMPL-X 的 neck-bone 转头参考渲染（不改拓扑、不切身体）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--smplx-root", type=Path, default=REPO_ROOT / "data")
    p.add_argument("--gender", default="female")
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "output/diag/smplx_original_turn.png")
    args = p.parse_args(argv)
    import numpy as np
    import torch
    import cv2
    import smplx
    from PIL import Image, ImageDraw

    from live3dgsavatar.config import load_config
    from live3dgsavatar.data.scene import load_scene

    cfg = load_config(); cfg.set("subject", "user1")
    scene = load_scene(cfg, frames=1, frame_offset=2302, device="cpu",
                       static_mesh=None)
    K = scene.K.numpy().astype(np.float64)
    Rc = scene.R.numpy().astype(np.float64)
    Tc = scene.T.numpy().astype(np.float64)

    m = smplx.create(str(args.smplx_root), model_type="smplx",
                     gender=args.gender, use_pca=False, num_betas=10,
                     batch_size=1)
    pose = torch.zeros(1, 165)
    pose[0, 14 * 3 + 2] = np.deg2rad(60.0)
    pose[0, 16 * 3 + 2] = np.deg2rad(-60.0)
    out = m(body_pose=pose[:, 3:66], return_verts=True)
    V = out.vertices.detach().numpy()[0].astype(np.float64)
    J = out.joints.detach().numpy()[0].astype(np.float64)
    W = m.lbs_weights.detach().numpy().astype(np.float64)
    F = np.asarray(m.faces, np.int64)
    parents = m.parents.detach().numpy().astype(np.int64)

    def posed(angle_deg):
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
        vh = np.concatenate([V, np.ones((len(V), 1))], 1)
        o = np.zeros_like(V)
        for j in range(55):
            w = W[:, j]
            if np.any(w > 1e-4):
                o += w[:, None] * (vh @ Ms[j].T)[:, :3]
        return o

    def draw(verts, yaw=0.0, size=620):
        center = V.mean(0)
        a = np.deg2rad(yaw)
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0],
                       [-np.sin(a), 0, np.cos(a)]])
        vv = (verts - center) @ Ry.T + center
        cam = vv @ Rc.T + Tc
        uv = cam @ K.T; uv = uv[:, :2] / np.clip(cam[:, 2:3], 1e-6, None)
        xs, ys = uv[:, 0], uv[:, 1]
        lo = np.array([xs.min(), ys.min()]); hi = np.array([xs.max(), ys.max()])
        sc = min((size - 20) / (hi[0] - lo[0]), (size - 60) / (hi[1] - lo[1]))
        pts = np.stack([size / 2 + (xs - (lo[0] + hi[0]) / 2) * sc,
                        (size - 30) / 2 + (ys - (lo[1] + hi[1]) / 2) * sc], 1)
        img = np.full((size, size, 3), 245, np.uint8)
        tri = vv[F]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
        depth = cam[F][:, :, 2].mean(1)
        order = np.argsort(depth)[::-1]
        for fi in order:
            f = F[fi]; pp = pts[f].astype(np.int32)
            sh = float(np.clip(abs(nrm[fi] @ Rc[2]), 0.2, 1.0))
            c = int(70 + 160 * sh)
            cv2.fillPoly(img, [pp], (c, c, min(255, c + 5)))
            cv2.polylines(img, [pp], True, (150, 150, 150), 1)
        return img

    tiles = []
    for ang, label in ((0, "original SMPL-X rest"),
                       (60, "original SMPL-X neck +60")):
        im = draw(posed(ang))
        pim = Image.fromarray(im); d = ImageDraw.Draw(pim)
        d.text((8, 6), label, fill=(0, 0, 0))
        tiles.append(pim)
    sheet = Image.new("RGB", (620 * len(tiles), 640), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * 620, 20))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
