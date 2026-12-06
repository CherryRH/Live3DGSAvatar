#!/usr/bin/env python
"""纯程序生成躯干：从 FLAME 颈环开始，按平行切面量半径生成管体。

不再缩放旧网格。做法：

1. 取 FLAME 颈环（head_ring 的 30 个顶点）作为第 0 圈（直接共用，无焊带）；
2. 从它下面开始，按固定间距取若干平行切面 y_k；
3. 每个切面用"颈环形状 × 半径比例 s_k"生成一圈（30 顶点）；
4. s_k 由可见衣面轮廓拟合：投影该圈中心行，按 人物宽度/网格宽度 修正，
   迭代到收敛；
5. 最后一个肩环以下，用同一个 s 再往下延伸几圈作为躯干。

只生成网格，不训练。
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
    p.add_argument("--weld", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/flame2023_welded.npz")
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/"
                                    "flame2023_procedural.npz")
    p.add_argument("--shoulder-rings", type=int, default=8)
    p.add_argument("--shoulder-top", type=float, default=-0.025,
                   help="第一圈相对颈环中心的 y 偏移")
    p.add_argument("--shoulder-step", type=float, default=0.007)
    p.add_argument("--torso-rings", type=int, default=3)
    p.add_argument("--torso-step", type=float, default=0.03)
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--step", type=int, default=15)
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
    with np.load(args.weld) as z:
        Vh = np.asarray(z["verts"], np.float64)[:int(z["n_head"])]
        Fh = np.asarray(z["faces"], np.int64)
        head_ring = np.asarray(z["head_ring"], np.int64)
        n_head = int(z["n_head"])
        UH = np.asarray(z["uvs"])
        UFh = np.asarray(z["uv_faces"])
    R, t = w2v[:3, :3], w2v[:3, 3]
    rn = len(head_ring)

    P0 = Vh[head_ring]                      # 颈环 [30,3]
    C = P0.mean(0)
    y0 = float(C[1])

    ring_y = [y0 + args.shoulder_top - args.shoulder_step * i
              for i in range(args.shoulder_rings)]
    last_y = ring_y[-1]
    ring_y += [last_y - args.torso_step * (i + 1)
               for i in range(args.torso_rings)]
    ring_y = np.asarray(ring_y)
    print("rings y:", np.round(ring_y, 4))

    def build(scales):
        rings = []
        for r, y in enumerate(ring_y):
            s = scales[r]
            loop = C + (P0 - C) * s
            loop[:, 1] = y
            rings.append(loop)
        rings = np.asarray(rings)
        V = np.concatenate([Vh, rings.reshape(-1, 3)], 0)
        faces = []
        for r in range(len(ring_y) + 1):
            if r == 0:
                A = [int(head_ring[j]) for j in range(rn)]
            else:
                A = [n_head + (r - 1) * rn + j for j in range(rn)]
            if r == len(ring_y):
                break
            B = [n_head + r * rn + j for j in range(rn)]
            for j in range(rn):
                j2 = (j + 1) % rn
                faces.append([A[j], A[j2], B[j2]])
                faces.append([A[j], B[j2], B[j]])
        faces = np.asarray(faces, np.int64)
        return V, faces, rings

    def project(V):
        cam = V @ R.T + t
        uv = cam @ K.T
        return uv[:, :2] / np.clip(cam[:, 2:3], 1e-6, None)

    # 人物逐行可见宽度
    rows = np.arange(370, 512)
    acc = {int(r): [] for r in rows}
    for fi in range(0, len(names), args.step):
        a = np.array(Image.open(data / "images" /
                                f"{str(names[fi])}.png"))[:, :, 3] > 128
        for row in rows:
            pp = np.nonzero(a[row])[0]
            if len(pp) == 0 or pp.min() <= 1 or pp.max() >= 510:
                continue
            acc[int(row)].append(int(pp.max() - pp.min()))
    person = {r: float(np.median(v)) for r, v in acc.items() if len(v) >= 8}
    print("usable rows", min(person), max(person))

    scales = np.ones(len(ring_y))
    # 躯干几圈跟随最后一个肩环
    n_sh = args.shoulder_rings
    scales[n_sh:] = 1.0
    for it in range(args.iters):
        V, F, rings = build(scales)
        uv = project(V)
        m = np.zeros((512, 512), np.uint8)
        for f in F:
            cv2.fillPoly(m, [np.round(uv[f]).astype(np.int32)], 1)
        new = scales.copy()
        fit = []
        for r in range(n_sh):
            row = int(round(uv[n_head + r * rn:n_head + (r + 1) * rn, 1].mean()))
            if row not in person or not (0 <= row < 512):
                continue
            pm = np.nonzero(m[row])[0]
            if len(pm) < 5:
                continue
            wm = float(pm.max() - pm.min())
            ratio = float(np.clip(person[row] / wm, 0.8, 1.25))
            new[r] = float(np.clip(scales[r] * ratio, 0.5, 4.0))
            fit.append(r)
        if not fit:
            break
        last = max(fit)
        for _ in range(2):
            for r in range(1, last):
                new[r] = 0.25 * new[r - 1] + 0.5 * new[r] + 0.25 * new[r + 1]
        new[last + 1:] = new[last]         # 躯干 = 最后一个肩环尺度
        scales = new
        print(f"iter {it}: fit {fit} scales {np.round(scales, 3)}")

    V, F, rings = build(scales)

    # UV：头图 + 柱面图（含着色接缝列）
    n_torso = len(ring_y)
    uvs = [UH]
    chart = []
    for r in range(n_torso + 1):
        for a in range(rn + 1):
            chart.append((a / rn, r / n_torso))
    chart = np.asarray(chart, np.float64)
    UV = np.concatenate([UH, chart], 0)
    base = len(UH)
    # 头面 uv 原样；skirt 面按（圈,角）重算
    head_uf = UFh[np.all(Fh < n_head, axis=1)]
    uf = []
    for f in F:
        angs = []
        for vi in f:
            if vi < n_head:
                ring_, ang_ = 0, int(np.nonzero(head_ring == vi)[0][0])
            else:
                tt = vi - n_head
                ring_, ang_ = 1 + tt // rn, tt % rn
            angs.append((ring_, ang_))
        aa = [a for _, a in angs]
        if 0 in aa and rn - 1 in aa:
            angs = [(rr, rn if a == 0 else a) for rr, a in angs]
        uf.append([base + rr * (rn + 1) + a for rr, a in angs])
    uf = np.asarray(uf, np.int64)
    # 头面保留原 uv（只取纯头面）
    UF = np.concatenate([head_uf, uf], 0)
    # 注意：F 与 UF 必须逐面对应；这里 F 的前 60 个是焊带（含头顶点），
    # 后面是躯干面；纯头面不在 F 里，需要把纯头面重新拼进来。
    head_f = Fh[np.all(Fh < n_head, axis=1)]
    F = np.concatenate([head_f, F], 0)
    UF = np.concatenate([head_uf, uf], 0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, verts=V.astype(np.float32), faces=F.astype(np.int32),
             uvs=UV.astype(np.float32), uv_faces=UF.astype(np.int32),
             head_ring=head_ring, n_head=np.array(n_head),
             torso_ring_count=np.array(rn), torso_rings=np.array(n_torso),
             band_rings=np.array(1))
    print("saved", args.out, "verts", len(V), "faces", len(F),
          "scales", np.round(scales, 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
