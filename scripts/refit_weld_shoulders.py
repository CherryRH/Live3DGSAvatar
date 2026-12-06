#!/usr/bin/env python
"""加密肩部采样并重拟合焊接管：肩环更密，躯干跟上最后一个肩环的尺度。

上一版的三个问题：

1. 肩部只有 ring0/ring1 两圈可用，拟合出来是直线锥形，跟肩线对不上；
2. 每圈投影跨度约 30 行，只在环中心行取目标会外扩过头；
3. 肩部放大后躯干又缩回原尺度，绿色区域在胸口下方断开。

这一版：

- **加密**：把顶部 10 圈压进 y=-0.185..-0.24（约 6mm 一圈），肩部采样点从
  2 圈变成 ~7 圈；顶点顺序/数量不变，面表、UV、权重都不用改。
- **迭代拟合**：每轮把网格投影出来，按每圈中心行的"网格宽度 / 人物宽度"
  修正该圈的 x 缩放，做平滑，重复到收敛（直接对齐轮廓，而不是只看两行）。
- **躯干一致**：最后一个可拟合肩环以下的全部圈，统一用该环的缩放，不再
  收回 1.0。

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
    p.add_argument("--dense", type=int, default=10,
                   help="肩部加密的圈数（从顶部开始）")
    p.add_argument("--dense-y", type=float, default=-0.24,
                   help="加密区的最低 y")
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--slope", type=float, default=0.0,
                   help="肩环侧向下压量（米/米，按 |x|），>0 让肩线斜下来")
    p.add_argument("--slope-rings", type=int, default=8)
    p.add_argument("--step", type=int, default=20, help="测轮廓的取帧步长")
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
        meta = {k: z[k] for k in z.files
                if k not in ("verts", "faces", "uvs", "uv_faces")}
    n_head = int(meta["n_head"])
    rn = int(meta["torso_ring_count"])
    n_ring = (len(V0) - n_head) // rn
    R, t = w2v[:3, :3], w2v[:3, 3]
    torso_f = F[np.all(F >= n_head, axis=1)]

    def project(V):
        cam = V @ R.T + t
        uv = cam @ K.T
        return uv[:, :2] / np.clip(cam[:, 2:3], 1e-6, None)

    def ring_slice(r):
        return slice(n_head + r * rn, n_head + (r + 1) * rn)

    old_y = np.array([V0[ring_slice(r), 1].mean() for r in range(n_ring)])
    # ---- 重新排 y：肩部加密，下面稀疏 ----
    y_top, y_bot = old_y[0], old_y[-1]
    dense = np.linspace(y_top, args.dense_y, args.dense - 1, endpoint=False)
    coarse = np.linspace(args.dense_y - 0.03, y_bot, n_ring - args.dense + 1)
    new_y = np.concatenate([[y_top], dense[1:], coarse])
    new_y = np.sort(new_y)[::-1]
    new_y[0] = y_top
    new_y[-1] = y_bot
    print("new ring y:", np.round(new_y, 4))

    # ---- 按 y 在旧环之间插值，重建躯干顶点（顶点数/顺序不变）----
    V = V0.copy()
    for r, y in enumerate(new_y):
        j = int(np.searchsorted(-old_y, -y))
        j = min(max(j, 0), n_ring - 2)
        t_ = (old_y[j] - y) / max(old_y[j] - old_y[j + 1], 1e-9)
        t_ = float(np.clip(t_, 0.0, 1.0))
        ring = (1 - t_) * V0[ring_slice(j)] + t_ * V0[ring_slice(j + 1)]
        ring[:, 1] = y
        V[ring_slice(r)] = ring
    # 环 0 保持原样（焊接环）
    V[ring_slice(0)] = V0[ring_slice(0)]

    # ---- 人物每行的可见宽度（多帧中位数；被画幅裁掉的行不用）----
    rows = np.arange(380, 512)
    widths = {int(r): [] for r in rows}
    for fi in range(0, len(names), args.step):
        a = np.array(Image.open(data / "images" /
                                f"{str(names[fi])}.png"))[:, :, 3] > 128
        for row in rows:
            p_ = np.nonzero(a[row])[0]
            if len(p_) == 0 or p_.min() <= 1 or p_.max() >= 510:
                continue
            widths[int(row)].append(int(p_.max() - p_.min()))
    person = {r: (float(np.median(v)), len(v))
              for r, v in widths.items() if len(v) >= 8}
    print("rows with usable person width:", len(person),
          "range", min(person), max(person))

    def build(scales):
        Vn = V.copy()
        if args.slope > 0:
            for r in range(min(args.slope_rings, n_ring)):
                sl = ring_slice(r)
                ring = Vn[sl]
                ring[:, 1] -= args.slope * np.abs(ring[:, 0])
                Vn[sl] = ring
        for r in range(n_ring):
            sl = ring_slice(r)
            ring = Vn[sl]
            cx = 0.5 * (ring[:, 0].min() + ring[:, 0].max())
            ring[:, 0] = cx + (ring[:, 0] - cx) * scales[r]
            Vn[sl] = ring
        return Vn

    def torso_mask(Vn):
        Vc = np.concatenate([meshes[0], Vn[n_head:]], 0)
        uv = project(Vc)
        m = np.zeros((512, 512), np.uint8)
        for f in uv[torso_f]:
            cv2.fillPoly(m, [np.round(f).astype(np.int32)], 1)
        return m

    scales = np.ones(n_ring)
    last_fit = 0
    for it in range(args.iters):
        Vn = build(scales)
        m = torso_mask(Vn)
        uv = project(np.concatenate([meshes[0], Vn[n_head:]], 0))
        new = scales.copy()
        fit_idx = []
        for r in range(n_ring):
            row = int(round(uv[ring_slice(r), 1].mean()))
            if row < 0 or row >= m.shape[0]:
                continue
            pm = np.nonzero(m[row])[0]
            if row not in person or len(pm) == 0:
                continue
            wm = float(pm.max() - pm.min())
            wp = person[row][0]
            if wm < 5:
                continue
            ratio = np.clip(wp / wm, 0.85, 1.25)
            new[r] = float(np.clip(scales[r] * ratio, 0.75, 1.9))
            fit_idx.append(r)
        if not fit_idx:
            break
        last_fit = max(fit_idx)
        # 肩部平滑
        for _ in range(2):
            for r in range(1, last_fit):
                new[r] = 0.25 * new[r - 1] + 0.5 * new[r] + 0.25 * new[r + 1]
        # 躯干跟随最后一个肩环
        new[last_fit + 1:] = new[last_fit]
        scales = new
        err = [f"{person[int(round(uv[ring_slice(r),1].mean()))][0]:.0f}/"
               f"{np.ptp(np.nonzero(m[int(round(uv[ring_slice(r),1].mean()))])[0]):.0f}"
               for r in fit_idx]
        print(f"iter {it}: fitted rings {fit_idx}, last={last_fit}, "
              f"scales {np.round(scales[:last_fit+1],2)}")

    Vn = build(scales)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, verts=Vn.astype(np.float32), faces=F,
             uvs=uvs, uv_faces=uv_faces, **meta)
    print("saved", args.out)
    print("final scales:", np.round(scales, 3))
    print(f"last shoulder ring {last_fit} at y={new_y[last_fit]:.3f}, "
          f"torso uses {scales[last_fit]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
