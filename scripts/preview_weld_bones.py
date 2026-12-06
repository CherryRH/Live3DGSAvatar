#!/usr/bin/env python
"""用 extended FLAME 的 6 关节 rig 做真正的 LBS 颈部转头。

关节 0 是 neck（颈环 88% 权重），关节 1 是 head（其子节点），关节 5 是
躯干 root；torso 前几环在 neck/root 间混合。之前那张图是手写 y 权重绕
单点转，不是这套骨骼蒙皮。
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/flame2023_welded.npz")
    p.add_argument("--rig", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/flame2023_extended.pkl")
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "output/diag/weld_bone_turn.png")
    args = p.parse_args(argv)
    import numpy as np
    import cv2
    from PIL import Image, ImageDraw

    from live3dgsavatar.config import load_config
    from live3dgsavatar.data.scene import load_scene

    with np.load(args.mesh) as z:
        V = np.asarray(z["verts"], np.float64)
        F = np.asarray(z["faces"], np.int64)
    with open(args.rig, "rb") as f:
        rig = pickle.load(f)
    W = np.asarray(rig["weights"], np.float64)
    J = np.asarray(rig["J_regressor"] @ rig["v_template"], np.float64)
    parents = np.asarray(rig["parents"], np.int64)
    print("weights", W.shape, "joints", np.round(J, 4), "parents", parents)
    print("neck ring weights", np.round(W[:30].mean(0), 3))

    cfg = load_config(); cfg.set("subject", "user1")
    scene = load_scene(cfg, frames=1, frame_offset=2302, device="cpu",
                       static_mesh=None)
    K = scene.K.numpy().astype(np.float64)
    Rc = scene.R.numpy().astype(np.float64)
    Tc = scene.T.numpy().astype(np.float64)

    def lbs(bone: int, angle: float):
        rots = np.tile(np.eye(3), (len(J), 1, 1))
        a = np.deg2rad(angle)
        rots[bone] = np.array([[np.cos(a), 0, np.sin(a)],
                               [0, 1, 0],
                               [-np.sin(a), 0, np.cos(a)]])
        Ms = np.tile(np.eye(4), (len(J), 1, 1))
        for j in range(len(J)):
            Tj = np.eye(4); Tj[:3, 3] = J[j]
            Tji = np.eye(4); Tji[:3, 3] = -J[j]
            R = np.eye(4); R[:3, :3] = rots[j]
            local = Tj @ R @ Tji
            pj = int(parents[j])
            Ms[j] = (Ms[pj] @ local) if pj >= 0 else local
        vh = np.concatenate([V, np.ones((len(V), 1))], 1)
        out = np.zeros_like(V)
        for j in range(len(J)):
            w = W[:, j]
            if np.any(w > 1e-4):
                out += w[:, None] * (vh @ Ms[j].T)[:, :3]
        return out

    def yblend(angle):
        # 旧图用的手写权重，作为对照
        pivot = V[:30].mean(0); y0 = float(pivot[1]); y1 = y0 - 0.10
        w = np.ones(len(V))
        w[5083:] = np.clip((y1 - V[5083:, 1]) / (y1 - y0), 0, 1)
        w = w * w * (3 - 2 * w)
        a = np.deg2rad(angle)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0],
                      [-np.sin(a), 0, np.cos(a)]])
        q = V - pivot
        return V + w[:, None] * (q @ R.T - q)

    def draw(verts, yaw=0.0, size=620):
        center = V.mean(0); a = np.deg2rad(yaw)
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
        for fi in np.argsort(depth)[::-1]:
            f = F[fi]; pp = pts[f].astype(np.int32)
            sh = float(np.clip(abs(nrm[fi] @ Rc[2]), 0.2, 1.0))
            c = int(70 + 160 * sh)
            cv2.fillPoly(img, [pp], (c, c, min(255, c + 5)))
            cv2.polylines(img, [pp], True, (150, 150, 150), 1)
        return img

    tiles = [
        (draw(V), "rest"),
        (draw(yblend(60)), "old y-blend +60"),
        (draw(lbs(0, 30)), "bone0 neck +30"),
        (draw(lbs(0, 60)), "bone0 neck +60"),
        (draw(lbs(0, -60)), "bone0 neck -60"),
        (draw(V, 90), "side +90"),
    ]
    sheet = Image.new("RGB", (620 * len(tiles), 640), (255, 255, 255))
    for i, (im, label) in enumerate(tiles):
        pim = Image.fromarray(im); d = ImageDraw.Draw(pim)
        d.text((8, 6), label, fill=(0, 0, 0))
        sheet.paste(pim, (i * 620, 20))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
