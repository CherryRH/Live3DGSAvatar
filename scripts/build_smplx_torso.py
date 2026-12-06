#!/usr/bin/env python
"""从 SMPL-X 躯干表面生成竖直躯干管（再焊到 FLAME 颈环）。

只取 SMPL-X 的躯干区域（排除头/腿/手臂主导的顶点），在若干水平高度上取
x/z 范围，生成 30 边环的竖直管；环 0 仍是 FLAME 颈环，前几环平滑过渡。
输出 `datasets/<subject>/torso_asset.npz`，字段与 `TorsoAsset` 一致。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SMPL-X 躯干 → 竖直管资产")
    p.add_argument("--subject", required=True)
    p.add_argument("--smplx-root", type=Path, default=REPO_ROOT / "data")
    p.add_argument("--gender", default="female", choices=("female", "neutral", "male"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--rings", type=int, default=20)
    p.add_argument("--drop", type=float, default=0.42)
    p.add_argument("--band-m", type=float, default=0.018)
    p.add_argument("--transition-rings", type=int, default=4)
    p.add_argument("--smooth", type=float, default=0.8)
    return p.parse_args(argv)


def _smooth01(x):
    x = max(0.0, min(1.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


def main(argv=None) -> int:
    args = parse_args(argv)
    import numpy as np
    import smplx

    from live3dgsavatar.data.torso_asset import TorsoAsset

    data_dir = REPO_ROOT / "datasets" / args.subject
    out = args.out or (data_dir / "torso_asset.npz")
    base = TorsoAsset.load(data_dir / "torso_asset.npz")
    n = int(base.ring_n)
    base_v = np.asarray(base.verts, np.float64).reshape(base.rings + 1, n, 3)
    neck = base_v[0]
    neck_c = neck.mean(axis=0)
    neck_w = float(neck[:, 0].max() - neck[:, 0].min())

    model = smplx.create(str(args.smplx_root), model_type="smplx",
                         gender=args.gender, use_pca=False, num_betas=10,
                         batch_size=1)
    V = model.v_template.detach().cpu().numpy().astype(np.float64)
    W = model.lbs_weights.detach().cpu().numpy().astype(np.float64)
    J = (model.J_regressor @ model.v_template).detach().cpu().numpy()
    # pelvis / spine1 / spine2 / spine3 / neck；不含手臂/腿/头
    torso_j = [0, 3, 6, 9, 12]
    tw = W[:, torso_j].sum(axis=1)
    keep = tw > 0.3

    neck_j = J[12]
    near = keep & (np.abs(V[:, 1] - neck_j[1]) < 0.02)
    if int(near.sum()) < 8:
        raise SystemExit("[error] SMPL-X 颈环附近没有足够躯干顶点")
    neck_w_s = float(V[near, 0].max() - V[near, 0].min())
    scale = neck_w / max(neck_w_s, 1e-6)
    V = scale * (V - neck_j) + neck_c
    print(f"SMPL-X {args.gender}: scale {scale:.4f}（颈宽 {neck_w_s:.3f}→{neck_w:.3f}m）")

    rings = int(args.rings)
    left = np.zeros(rings + 1)
    right = np.zeros(rings + 1)
    front = np.zeros(rings + 1)
    back = np.zeros(rings + 1)
    left[0] = neck_c[0] - neck[:, 0].min()
    right[0] = neck[:, 0].max() - neck_c[0]
    front[0] = neck[:, 2].max() - neck_c[2]
    back[0] = neck_c[2] - neck[:, 2].min()
    for r in range(1, rings + 1):
        y = neck_c[1] - float(args.drop) * r / rings
        band = keep & (np.abs(V[:, 1] - y) < float(args.band_m))
        if int(band.sum()) < 10:
            left[r], right[r] = left[r - 1], right[r - 1]
            front[r], back[r] = front[r - 1], back[r - 1]
            continue
        x, z = V[band, 0], V[band, 2]
        left[r] = max(1e-4, neck_c[0] - float(x.min()))
        right[r] = max(1e-4, float(x.max()) - neck_c[0])
        front[r] = max(1e-4, float(z.max()) - neck_c[2])
        back[r] = max(1e-4, neck_c[2] - float(z.min()))
    # 环间平滑（保留 ring0）
    from scipy.ndimage import gaussian_filter1d
    if float(args.smooth) > 0:
        for arr in (left, right, front, back):
            arr[1:] = gaussian_filter1d(arr[1:], float(args.smooth))

    theta = np.arctan2(neck[:, 2] - neck_c[2], neck[:, 0] - neck_c[0])
    cos, sin = np.cos(theta), np.sin(theta)
    verts = base_v.copy()
    t = np.arange(rings + 1, dtype=np.float64) / max(rings, 1)
    blend = max(1, int(args.transition_rings)) / max(rings, 1)
    for r in range(1, rings + 1):
        w = _smooth01(min(1.0, t[r] / max(blend, 1e-6)))
        avg = 0.5 * (left[r] + right[r])
        diff = 0.5 * (right[r] - left[r])
        x_off = (avg + diff * cos) * cos
        x_off -= float(x_off.mean())
        z_off = np.where(sin >= 0, front[r], back[r]) * sin
        z_off -= float(z_off.mean())
        y_flat = neck_c[1] - float(args.drop) * t[r]
        y_neck = neck[:, 1] + (y_flat - neck_c[1])
        verts[r, :, 0] = (1 - w) * neck[:, 0] + w * (neck_c[0] + x_off)
        verts[r, :, 1] = (1 - w) * y_neck + w * y_flat
        verts[r, :, 2] = (1 - w) * neck[:, 2] + w * (neck_c[2] + z_off)

    meta = dict(base.meta or {})
    meta.update({
        "smplx": {"gender": args.gender, "scale": float(scale),
                  "torso_joints": torso_j, "drop": float(args.drop)},
        "rings": rings, "n_neck": n,
        "neck_center": [float(x) for x in neck_c],
    })
    asset = TorsoAsset.from_grid(verts.reshape(-1, 3), ring_n=n, rings=rings,
                                 meta=meta)
    asset.save(out)
    print(f"SMPL-X 躯干资产：{out}（{asset.rings} 环 / {asset.faces.shape[0]} 面）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
