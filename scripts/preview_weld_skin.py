#!/usr/bin/env python
"""用已有 FLAME+torso 焊接网格做颈部蒙皮转头预览。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/flame2023_welded.npz")
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "output/diag/weld_skin_turn.png")
    args = p.parse_args(argv)
    import numpy as np
    import cv2
    from PIL import Image, ImageDraw

    from live3dgsavatar.config import load_config
    from live3dgsavatar.data.scene import load_scene

    with np.load(args.mesh) as d:
        V = np.asarray(d["verts"], np.float64)
        F = np.asarray(d["faces"], np.int64)
        head_ring = np.asarray(d["head_ring"], np.int64)
        n_head = int(d["n_head"])
    cfg = load_config(); cfg.set("subject", "user1")
    scene = load_scene(cfg, frames=1, frame_offset=2302, device="cpu",
                       static_mesh=None)
    K = scene.K.numpy().astype(np.float64)
    Rc = scene.R.numpy().astype(np.float64)
    Tc = scene.T.numpy().astype(np.float64)

    # 颈轴：焊接环中心；头 1.0，躯干前几环平滑衰减到 0。
    pivot = V[head_ring].mean(0)
    y0 = float(pivot[1])
    y1 = y0 - 0.10
    w = np.ones(len(V))
    w[n_head:] = np.clip((y1 - V[n_head:, 1]) / (y1 - y0), 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)

    def posed(angle):
        a = np.deg2rad(angle)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0],
                      [-np.sin(a), 0, np.cos(a)]])
        q = V - pivot
        return V + w[:, None] * (q @ R.T - q)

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
        for fi in np.argsort(depth)[::-1]:
            f = F[fi]; pp = pts[f].astype(np.int32)
            sh = float(np.clip(abs(nrm[fi] @ Rc[2]), 0.2, 1.0))
            c = int(70 + 160 * sh)
            cv2.fillPoly(img, [pp], (c, c, min(255, c + 5)))
            cv2.polylines(img, [pp], True, (150, 150, 150), 1)
        return img

    tiles = []
    for ang, yaw, label in ((0, 0, "rest"), (30, 0, "neck +30"),
                            (60, 0, "neck +60"), (0, 90, "side +90"),
                            (-30, 0, "neck -30"), (-60, 0, "neck -60")):
        im = draw(posed(ang), yaw)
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
