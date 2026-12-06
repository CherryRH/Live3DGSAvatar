#!/usr/bin/env python
"""按 user1 的可见衣面轮廓，拟合焊接管的肩部环（躯干环不动）。

做法：
- 只改焊接管最上面两圈（肩部：环 0/1），用多帧 alpha 轮廓在环所在像素行的
  左右边界，分别求左/右缩放（逐帧求，取中位数）；
- 环 2 以下用指数衰减把缩放收回到 1（默认 decay=1.2，约 5 圈回正），
  避免在躯干上留下台阶；环 5 之后基本不动；
- FLAME 颈环与头部顶点完全不动，产出新的网格资产，原资产保留。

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
                   default=REPO_ROOT / "data/shoulder_mesh/flame2023_welded.npz")
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/"
                                    "flame2023_welded_shoulderfit.npz")
    p.add_argument("--rings", default="0,1", help="要拟合的环编号（逗号分隔）")
    p.add_argument("--decay", type=float, default=1.2,
                   help="拟合环以下的衰减尺度（圈数）")
    p.add_argument("--step", type=int, default=10, help="取样帧步长")
    p.add_argument("--max-scale", type=float, default=1.8)
    p.add_argument("--scales", default="1.2,1.35",
                   help="每个拟合环的左右缩放（默认 1.2/1.35：在肩带 392-462 "
                        "行上对多帧 alpha 覆盖率做粗搜得到的最优折中）")
    p.add_argument("--measure", action="store_true",
                   help="不用 --scales，改为逐帧量轮廓取中位数")
    args = p.parse_args(argv)
    import numpy as np
    from PIL import Image

    data = REPO_ROOT / "datasets" / args.subject
    with np.load(data / "render_inputs.npz", allow_pickle=True) as d:
        meshes = np.asarray(d["mesh"], np.float64)
        K = np.asarray(d["K"], np.float64)
        w2v = np.asarray(d["w2v"], np.float64)
        names = np.asarray(d["names"])
    with np.load(args.mesh) as z:
        V = np.asarray(z["verts"], np.float64)
        F = np.asarray(z["faces"], np.int64)
        uvs = np.asarray(z["uvs"])
        uv_faces = np.asarray(z["uv_faces"])
        n_head = int(z["n_head"])
        n_ring = int(z["torso_ring_count"])
        extra = {k: z[k] for k in z.files
                 if k not in ("verts", "faces", "uvs", "uv_faces")}
    R, t = w2v[:3, :3], w2v[:3, 3]
    n_torso = (len(V) - n_head) // n_ring

    def project(VV):
        cam = VV @ R.T + t
        uv = cam @ K.T
        return uv[:, :2] / np.clip(cam[:, 2:3], 1e-6, None)

    # 静态躯干的环在屏幕上的行号（相机固定，逐帧不变）
    V0 = np.concatenate([meshes[0], V[n_head:]], 0)
    uv0 = project(V0)
    rows = [int(round(uv0[n_head + r * n_ring:
                          n_head + (r + 1) * n_ring, 1].mean()))
            for r in range(n_torso)]
    fit_rings = [int(x) for x in args.rings.split(",") if x.strip()]
    print("fit rings", fit_rings, "rows", [rows[r] for r in fit_rings])

    # 逐帧测人物轮廓的左右边界
    sacc = {r: ([], []) for r in fit_rings}
    rings_u = {r: (uv0[n_head + r * n_ring:
                         n_head + (r + 1) * n_ring, 0])
               for r in fit_rings}
    for fi in range(0, len(names), args.step):
        img = np.array(Image.open(data / "images" / f"{str(names[fi])}.png"))
        a = img[:, :, 3] > 128
        for r in fit_rings:
            row = rows[r]
            if row < 0 or row >= a.shape[0]:
                continue
            p = np.nonzero(a[row])[0]
            if len(p) == 0 or p.min() <= 1 or p.max() >= a.shape[1] - 2:
                continue                       # 被画幅裁掉，不能当目标
            u = rings_u[r]
            uc = 0.5 * (u.min() + u.max())
            sl = (uc - p.min()) / max(uc - u.min(), 1e-6)
            sr = (p.max() - uc) / max(u.max() - uc, 1e-6)
            sacc[r][0].append(sl)
            sacc[r][1].append(sr)

    scales = {}
    if not args.measure:
        vals = [float(x) for x in args.scales.split(",")]
        for r, v in zip(fit_rings, vals):
            scales[r] = (v, v)
            print(f"ring {r}: explicit scale {v:.3f}")
    for r in ([] if not args.measure else fit_rings):
        sl = float(np.median(sacc[r][0])) if sacc[r][0] else 1.0
        sr = float(np.median(sacc[r][1])) if sacc[r][1] else 1.0
        sl = float(np.clip(sl, 1.0, args.max_scale))
        sr = float(np.clip(sr, 1.0, args.max_scale))
        scales[r] = (sl, sr)
        print(f"ring {r}: n={len(sacc[r][0])} scale L/R = "
              f"{sl:.3f} / {sr:.3f}")

    # 每圈左/右缩放；拟合环以下指数收回到 1；环 0 以上（颈环）不动
    ring_scale = []
    last = max(fit_rings)
    ref = scales[last]
    for r in range(n_torso):
        if r in scales:
            ring_scale.append(scales[r])
        elif r > last:
            w = float(np.exp(-(r - last) / max(args.decay, 1e-6)))
            ring_scale.append((1.0 + (ref[0] - 1.0) * w,
                               1.0 + (ref[1] - 1.0) * w))
        else:
            ring_scale.append((1.0, 1.0))

    Vn = V.copy()
    for r in range(n_torso):
        s = slice(n_head + r * n_ring, n_head + (r + 1) * n_ring)
        ring = Vn[s]
        cx = 0.5 * (ring[:, 0].min() + ring[:, 0].max())
        sl, sr = ring_scale[r]
        left = ring[:, 0] < cx
        ring[left, 0] = cx + (ring[left, 0] - cx) * sl
        ring[~left, 0] = cx + (ring[~left, 0] - cx) * sr
        Vn[s] = ring

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, verts=Vn.astype(np.float32), faces=F,
             uvs=uvs, uv_faces=uv_faces, **extra)
    print("saved", args.out)

    # 复核：新网格在环行上的投影宽度
    Vp = np.concatenate([meshes[0], Vn[n_head:]], 0)
    uvp = project(Vp)
    for r in fit_rings:
        u = uvp[n_head + r * n_ring:n_head + (r + 1) * n_ring, 0]
        print(f"ring {r}: projected width {u.max() - u.min():.0f}px "
              f"(was {rings_u[r].max() - rings_u[r].min():.0f}px)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
