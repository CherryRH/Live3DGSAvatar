#!/usr/bin/env python
"""把 FLAME 颈环到躯干管口的那圈焊带（肩上沿/斜方肌）细分。

之前的"加密"压的是躯干管自己的顶环，焊带仍然是一圈巨大的三角面；这里改
成在 **颈环 → 管口 ring0** 之间插入 K 圈，顶点/权重/UV 都插值，并把管口
以内的躯干整体乘上同一个肩部尺度，保证上下一致。

顶点顺序：头(5083) + 焊带 1..K 圈(每圈 30) + 躯干 20 圈（原索引整体后移）。
UV 仍然放在原来的躯干柱面图里，柱面圈数从 21 变成 21+K。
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
    p.add_argument("--k", type=int, default=5, help="焊带插入的圈数")
    p.add_argument("--scale", type=float, default=1.316,
                   help="躯干整体横向缩放（与最后一圈肩环一致）")
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/"
                                    "flame2023_shoulder_band.npz")
    p.add_argument("--rig-out", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/"
                                    "flame2023_extended_band.pkl")
    args = p.parse_args(argv)
    import numpy as np

    with np.load(args.mesh) as z:
        V = np.asarray(z["verts"], np.float64)
        F = np.asarray(z["faces"], np.int64)
        UV = np.asarray(z["uvs"], np.float64)
        UF = np.asarray(z["uv_faces"], np.int64)
        head_ring = np.asarray(z["head_ring"], np.int64)
        n_head = int(z["n_head"])
        ring_n = int(z["torso_ring_count"])
        meta = {k: z[k] for k in z.files
                if k not in ("verts", "faces", "uvs", "uv_faces")}
    with open(args.rig, "rb") as f:
        rig = pickle.load(f)
    W = np.asarray(rig["weights"], np.float64)
    K = int(args.k)
    n_torso = (len(V) - n_head) // ring_n
    n_band = K * ring_n
    print(f"K={K} band verts={n_band} old n={len(V)} new n={len(V)+n_band}")

    # ---- 躯干整体缩放（肩部拟合后的尺度）----
    V = V.copy()
    for r in range(n_torso):
        sl = slice(n_head + r * ring_n, n_head + (r + 1) * ring_n)
        ring = V[sl]
        cx = 0.5 * (ring[:, 0].min() + ring[:, 0].max())
        ring[:, 0] = cx + (ring[:, 0] - cx) * args.scale
        V[sl] = ring

    # ---- 焊带：颈环 -> 管口 ring0 之间插值 ----
    P_neck = V[head_ring]                       # [30,3]
    P_tube = V[n_head:n_head + ring_n]          # [30,3]
    band = np.zeros((K, ring_n, 3), np.float64)
    band_w = np.zeros((K, ring_n, W.shape[1]), np.float64)
    for k in range(K):
        t = (k + 1) / (K + 1)
        band[k] = (1 - t) * P_neck + t * P_tube
        band_w[k] = (1 - t) * W[head_ring] + t * W[n_head:n_head + ring_n]
    print("band y:", np.round(band[:, :, 1].mean(1), 4))

    Vn = np.concatenate([V[:n_head], band.reshape(-1, 3), V[n_head:]], 0)
    Wn = np.concatenate([W[:n_head], band_w.reshape(-1, W.shape[1]),
                         W[n_head:]], 0)

    def tube_idx(r, j):
        return n_head + n_band + r * ring_n + j

    def band_idx(k, j):
        return n_head + k * ring_n + j

    # ---- 面表：头面不变，焊带重建，躯干面后移 ----
    head_f = F[F.max(1) < n_head]
    tube_f = F[F.min(1) >= n_head] + n_band
    new_band_f = []
    for layer in range(K + 1):                 # 0=颈环, K+1=管口
        if layer == 0:
            A = [int(head_ring[j]) for j in range(ring_n)]
        elif layer <= K:
            A = [band_idx(layer - 1, j) for j in range(ring_n)]
        else:
            A = [tube_idx(0, j) for j in range(ring_n)]
        if layer + 1 == K + 1:
            B = [tube_idx(0, j) for j in range(ring_n)]
        else:
            B = [band_idx(layer, j) for j in range(ring_n)]
        for j in range(ring_n):
            j2 = (j + 1) % ring_n
            new_band_f.append([A[j], A[j2], B[j2]])
            new_band_f.append([A[j], B[j2], B[j]])
    Fn = np.concatenate([head_f, np.asarray(new_band_f, np.int64), tube_f], 0)

    # ---- UV：头图不变，柱面图重排到 21+K 圈 ----
    n_head_uv = 5178
    chart_rings = n_torso + 1 + K
    uvs_head = UV[:n_head_uv]
    chart = np.zeros((chart_rings * (ring_n + 1), 2), np.float64)
    for rr in range(chart_rings):
        for a in range(ring_n + 1):
            chart[rr * (ring_n + 1) + a] = (a / ring_n,
                                            rr / (chart_rings - 1))
    UVn = np.concatenate([uvs_head, chart], 0)

    def uv_of(ring, ang):
        return n_head_uv + ring * (ring_n + 1) + ang

    # 头面的 uv 不变；焊带/躯干面按（圈,角）重算
    head_uf = UF[F.max(1) < n_head]
    new_uf = []
    for face in new_band_f:
        angs = []
        for vi in face:
            if vi < n_head:
                ring, ang = 0, int(np.nonzero(head_ring == vi)[0][0])
            elif vi < n_head + n_band:
                t_ = vi - n_head
                ring, ang = 1 + t_ // ring_n, t_ % ring_n
            else:
                t_ = vi - n_head - n_band
                ring, ang = 1 + K + t_ // ring_n, t_ % ring_n
            angs.append((ring, ang))
        aa = [a for _, a in angs]
        if 0 in aa and ring_n - 1 in aa:       # 跨接缝
            angs = [(rr, ring_n if a == 0 else a) for rr, a in angs]
        new_uf.append([uv_of(rr, a) for rr, a in angs])
    for face in tube_f:
        angs = []
        for vi in face:
            t_ = vi - n_head - n_band
            r, a = t_ // ring_n, t_ % ring_n
            angs.append((1 + K + r, a))
        aa = [a for _, a in angs]
        if 0 in aa and ring_n - 1 in aa:
            angs = [(rr, ring_n if a == 0 else a) for rr, a in angs]
        new_uf.append([uv_of(rr, a) for rr, a in angs])
    UFn = np.concatenate([head_uf, np.asarray(new_uf, np.int64)], 0)

    meta = dict(meta)
    meta["band_rings"] = np.array(K + 1, np.int64)
    meta["torso_rings"] = np.array(n_torso, np.int64)
    meta["torso_ring_count"] = np.array(ring_n, np.int64)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, verts=Vn.astype(np.float32),
             faces=Fn.astype(np.int32), uvs=UVn.astype(np.float32),
             uv_faces=UFn.astype(np.int32), **meta)
    print("saved", args.out)

    rig2 = dict(rig)
    rig2["v_template"] = Vn.astype(np.float32)
    rig2["verts"] = Vn.astype(np.float32)
    rig2["f"] = Fn.astype(np.int32)
    rig2["faces"] = Fn.astype(np.int32)
    rig2["uvs"] = UVn.astype(np.float32)
    rig2["uv_faces"] = UFn.astype(np.int32)
    rig2["weights"] = Wn.astype(np.float32)
    rig2["lbs_weights"] = Wn.astype(np.float32)
    jr = np.asarray(rig["J_regressor"], np.float64)
    rig2["J_regressor"] = np.concatenate(
        [jr[:, :n_head], np.zeros((jr.shape[0], n_band)), jr[:, n_head:]],
        axis=1).astype(np.float32)
    m = dict(rig.get("meta", {}))
    m.update({"band_rings": int(K + 1), "n_head": int(n_head),
              "n_torso": int(n_torso * ring_n)})
    rig2["meta"] = m
    args.rig_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.rig_out, "wb") as f:
        pickle.dump(rig2, f)
    print("saved", args.rig_out)
    print("new verts", len(Vn), "faces", len(Fn), "uvs", len(UVn))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
