#!/usr/bin/env python
"""焊带 + 焊带下方到最宽处：一起加密并做完整的轮廓边缘拟合。

- 焊带已经是 K 圈（build_shoulder_band.py）；
- 这里把管子顶部 10 圈压到 y=-0.185..-0.235（约 5mm 一圈），让"焊带下沿
  → 最宽处"也有足够采样；
- 然后逐圈做轮廓拟合：每圈取投影中心行，按 人物可见宽度/网格宽度 修正
  该圈横向缩放，迭代到收敛；最宽处以下的躯干统一用最后一个拟合圈的尺度；
- 焊带每轮按 颈环→(缩放后的)ring0 重新插值，跟着肩部一起动。

只写网格，不训练。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--subject", default="user1")
    p.add_argument("--mesh", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/flame2023_shoulder_band.npz")
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/"
                                    "flame2023_shoulder_fitted.npz")
    p.add_argument("--dense", type=int, default=10)
    p.add_argument("--dense-y", type=float, default=-0.235)
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--step", type=int, default=20)
    args = p.parse_args(argv)
    import numpy as np
    import cv2
    from PIL import Image

    data = REPO_ROOT / "datasets" / args.subject
    with np.load(data / "render_inputs.npz", allow_pickle=True) as d:
        meshes = np.asarray(d["mesh"], np.float64)
        K = np.asarray(d["K"], np.float64)
        w2v = np.asarray(d["w2v"], np.float64)
        names = np.asarray(d["names"])
    with np.load(args.mesh) as z:
        V0 = np.asarray(z["verts"], np.float64)
        F = np.asarray(z["faces"], np.int64)
        uvs = np.asarray(z["uvs"])
        uv_faces = np.asarray(z["uv_faces"])
        n_head = int(z["n_head"])
        rn = int(z["torso_ring_count"])
        band_rings = int(z["band_rings"])
        head_ring = np.asarray(z["head_ring"], np.int64)
        meta = {k: z[k] for k in z.files
                if k not in ("verts", "faces", "uvs", "uv_faces")}
    n_band = (band_rings - 1) * rn
    n_tube = (len(V0) - n_head - n_band) // rn
    t0 = n_head + n_band
    R, t = w2v[:3, :3], w2v[:3, 3]
    torso_f = F[F.max(1) >= n_head]

    def project(V):
        cam = V @ R.T + t
        uv = cam @ K.T
        return uv[:, :2] / np.clip(cam[:, 2:3], 1e-6, None)

    def tube_slice(r):
        return slice(t0 + r * rn, t0 + (r + 1) * rn)

    old_y = np.array([V0[tube_slice(r), 1].mean() for r in range(n_tube)])
    dense = np.linspace(old_y[0], args.dense_y, args.dense)
    coarse = np.linspace(args.dense_y - 0.035, old_y[-1],
                         n_tube - args.dense)
    new_y = np.concatenate([dense, coarse])
    V = V0.copy()
    for r, y in enumerate(new_y):
        j = int(np.searchsorted(-old_y, -y))
        j = min(max(j, 0), n_tube - 2)
        tt = np.clip((old_y[j] - y) / max(old_y[j] - old_y[j + 1], 1e-9), 0, 1)
        ring = (1 - tt) * V0[tube_slice(j)] + tt * V0[tube_slice(j + 1)]
        ring[:, 1] = y
        V[tube_slice(r)] = ring
    print("dense tube y:", np.round(new_y[:args.dense], 4))

    # 人物逐行可见宽度
    rows = np.arange(380, 512)
    widths = {int(r): [] for r in rows}
    for fi in range(0, len(names), args.step):
        a = np.array(Image.open(data / "images" /
                                f"{str(names[fi])}.png"))[:, :, 3] > 128
        for row in rows:
            pp = np.nonzero(a[row])[0]
            if len(pp) == 0 or pp.min() <= 1 or pp.max() >= 510:
                continue
            widths[int(row)].append(int(pp.max() - pp.min()))
    person = {r: float(np.median(v)) for r, v in widths.items() if len(v) >= 8}
    print("usable rows", min(person), max(person))

    p_neck = V0[head_ring]
    scales_t = np.ones(n_tube)

    def build(st):
        Vn = V.copy()
        for r in range(n_tube):
            sl = tube_slice(r)
            ring = Vn[sl]
            cx = 0.5 * (ring[:, 0].min() + ring[:, 0].max())
            ring[:, 0] = cx + (ring[:, 0] - cx) * st[r]
            Vn[sl] = ring
        # 焊带：颈环 -> 缩放后的 ring0
        p_tube = Vn[tube_slice(0)]
        for k in range(1, band_rings):
            tt = k / band_rings
            Vn[n_head + (k - 1) * rn:n_head + k * rn] = (
                (1 - tt) * p_neck + tt * p_tube)
        return Vn

    def mask_of(Vn, fi):
        Vc = np.concatenate([meshes[fi], Vn[n_head:]], 0)
        uv = project(Vc)
        m = np.zeros((512, 512), np.uint8)
        for f in uv[torso_f]:
            cv2.fillPoly(m, [np.round(f).astype(np.int32)], 1)
        return m

    for it in range(args.iters):
        Vn = build(scales_t)
        m0 = mask_of(Vn, 0)
        uv0 = project(np.concatenate([meshes[0], Vn[n_head:]], 0))
        new = scales_t.copy()
        fit = []
        for r in range(n_tube):
            row = int(round(uv0[tube_slice(r), 1].mean()))
            if row not in person or not (0 <= row < 512):
                continue
            pm = np.nonzero(m0[row])[0]
            if len(pm) < 5:
                continue
            wm = float(pm.max() - pm.min())
            ratio = float(np.clip(person[row] / wm, 0.85, 1.2))
            new[r] = float(np.clip(scales_t[r] * ratio, 0.75, 1.9))
            fit.append(r)
        if not fit:
            break
        last = max(fit)
        for _ in range(2):
            for r in range(1, last):
                new[r] = 0.25 * new[r - 1] + 0.5 * new[r] + 0.25 * new[r + 1]
        new[last + 1:] = new[last]
        scales_t = new
        print(f"iter {it}: fit {fit} last={last} "
              f"scales {np.round(scales_t[:last + 1], 3)}")

    Vn = build(scales_t)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, verts=Vn.astype(np.float32), faces=F, uvs=uvs,
             uv_faces=uv_faces, **meta)
    print("saved", args.out, "last scale", round(float(scales_t[max(fit)]), 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
