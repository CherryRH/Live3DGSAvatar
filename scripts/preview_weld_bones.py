#!/usr/bin/env python
"""焊接网格（FLAME 头 + 躯干管）的颈部蒙皮转头预览。

**关键**：扩展 rig 的关节命名有坑：

- `bone0` = FLAME 的 **root**（颈根 J=(0,-0.146,-0.082)），
- `bone1` = FLAME 的 **neck**（J=(0,-0.009,-0.054)），
- `bone2/3/4` = jaw / 双眼。

转 `bone0` 等于整颗头绕颈根刚性转（与 `PoseDriver.turn` 完全一致），
所以看起来"只有整头转、脖子不扭"。真正的转头要转 `bone1`，并且
jaw/eyes 必须挂在 neck 下（FLAME 原树 `[-1,0,1,1,1]`）；资产里曾写成
`[5,0,0,0,0,-1]`，那样只转 bone1 会把下巴/眼睛撕开。

脚本会检查父节点，发现旧树就当场修正；这里直接对比
root 转（旧做法，肩带被剪成斜面）和 neck 转（焊带保持完整）。
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

FLAME_TREE = (5, 0, 1, 1, 1, -1)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/flame2023_extended.pkl")
    p.add_argument("--verts", type=Path, default=None,
                   help="可选：用另一份 npz 的 verts 覆盖几何（顶点顺序需一致）")
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "output/diag/weld_neck_turn.png")
    args = p.parse_args(argv)
    import numpy as np
    import cv2
    from PIL import Image, ImageDraw

    with open(args.mesh, "rb") as f:
        rig = pickle.load(f)
    V = np.asarray(rig["v_template"], np.float64)
    if args.verts is not None:
        with np.load(args.verts) as zz:
            V = np.asarray(zz["verts"], np.float64)
        print("geometry from", args.verts)
    W = np.asarray(rig["weights"], np.float64)
    F = np.asarray(rig["f"], np.int64)
    J = np.asarray(rig["J_regressor"], np.float64) @ V
    parents = np.asarray(rig["parents"], np.int64).copy()
    if tuple(parents) != FLAME_TREE:
        print("! parents", parents, "-> repairing to", FLAME_TREE)
        parents = np.array(FLAME_TREE, np.int64)

    def lbs(rot: dict[int, float]) -> np.ndarray:
        rots = np.tile(np.eye(3), (6, 1, 1))
        for b, ang in rot.items():
            a = np.deg2rad(ang)
            rots[b] = np.array([[np.cos(a), 0, np.sin(a)],
                                [0, 1, 0],
                                [-np.sin(a), 0, np.cos(a)]])
        Ms = np.tile(np.eye(4), (6, 1, 1))
        for j in range(6):
            Tj = np.eye(4); Tj[:3, 3] = J[j]
            Tji = np.eye(4); Tji[:3, 3] = -J[j]
            R = np.eye(4); R[:3, :3] = rots[j]
            loc = Tj @ R @ Tji
            par = int(parents[j])
            Ms[j] = (Ms[par] @ loc) if par >= 0 else loc
        vh = np.c_[V, np.ones(len(V))]
        out = np.zeros_like(V)
        for j in range(6):
            w = W[:, j]
            if np.any(w > 1e-4):
                out += w[:, None] * (vh @ Ms[j].T)[:, :3]
        return out

    view_yaw = 20.0
    a = np.deg2rad(view_yaw)
    Rv = np.array([[np.cos(a), 0, np.sin(a)],
                   [0, 1, 0],
                   [-np.sin(a), 0, np.cos(a)]])

    def draw(verts, crop, size=620):
        vv = verts @ Rv.T
        x0, x1, y0, y1 = crop
        sc = min((size - 30) / (x1 - x0), (size - 30) / (y1 - y0))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        pts = np.stack([size / 2 + (vv[:, 0] - cx) * sc,
                        size / 2 - (vv[:, 1] - cy) * sc], 1)
        img = np.full((size, size, 3), 248, np.uint8)
        tri = vv[F]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
        light = np.array([0.25, 0.55, 0.80]); light /= np.linalg.norm(light)
        shade = np.clip(np.abs(nrm @ light), 0.0, 1.0)
        for fi in np.argsort(tri[:, :, 2].mean(1)):
            c = int(70 + 160 * (0.3 + 0.7 * shade[fi]))
            pp = pts[F[fi]].astype(np.int32)
            cv2.fillPoly(img, [pp], (c, c, min(255, c + 5)))
            cv2.polylines(img, [pp], True, (150, 150, 150), 1)
        return img

    variants = [
        ("rest", V),
        ("bone0 root +45\n(shears the shoulder band)", lbs({0: 45})),
        ("bone1 neck +45\n(FLAME tree)", lbs({1: 45})),
        ("bone1 neck -45", lbs({1: -45})),
    ]
    full = (-0.24, 0.24, -0.55, 0.14)
    neck = (-0.145, 0.145, -0.32, -0.04)

    sheet = Image.new("RGB", (620 * len(variants), 620 * 2 + 40),
                      (255, 255, 255))
    for r, crop in enumerate((full, neck)):
        for c, (lab, v) in enumerate(variants):
            im = Image.fromarray(draw(v, crop))
            d = ImageDraw.Draw(im)
            d.text((8, 6), lab, fill=(0, 0, 0))
            sheet.paste(im, (c * 620, r * 630 + 14))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print("saved", args.out)

    # 焊带/肩带的边拉伸
    for lab, v in variants[1:]:
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        l0 = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
        l1 = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
        r = l1 / np.maximum(l0, 1e-9)
        print(f"edge stretch {lab.splitlines()[0]:>16}: {r.min():.2f} .. {r.max():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
