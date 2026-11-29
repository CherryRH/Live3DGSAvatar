#!/usr/bin/env python
"""把当前 welded 上半身扩展成 FLAME2023-compatible 的扩展资产（pkl）。

资产仍是头/牙齿 5083 + 躯干，拓扑/顶点与 `flame2023_welded.npz` 一致；
额外写入：

- `weights`/`J_regressor`/`parents`/`shapedirs`/`posedirs`：扩到 V 个顶点，
  新增一个 body joint（index 5），躯干按逐顶点 body 权重滚降；
- `body_weight`：ring1/2 快速从 head ring 滚到 body，ring>=3 纯 body；
- UV：先沿用 welded 的 head UV + 躯干独立区域，保证与旧管线兼容。

写出的 pkl 是可独立加载的新版本，不修改 `data/FLAME2023/`。
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def _unify_uvs(uvs: np.ndarray, n_head_uv: int) -> np.ndarray:
    """头 UV 均匀缩放到左上 0.62²，躯干 UV 归一化后放进右侧 [0.65,0.99]。

    头的缩放是**均匀**的，TBN 的切/副切方向不变（compute_face_tbn 逐列归一化），
    所以已有头层高斯的切空间绑定不受影响。躯干是独立 chart，不与头 UV 重叠。
    """
    head = uvs[:n_head_uv].astype(np.float32)
    torso = uvs[n_head_uv:].astype(np.float32)
    s_head = 0.62
    head = head * s_head

    tmin, tmax = torso.min(0), torso.max(0)
    t = (torso - tmin) / np.clip(tmax - tmin, 1e-8, None)
    # 右侧区域 0.34 x 0.34；保持躯干 UV 的宽高比，居中。
    aspect = (tmax[0] - tmin[0]) / max(tmax[1] - tmin[1], 1e-8)
    w = min(0.34, 0.34 * aspect)
    h = w / max(aspect, 1e-8)
    if h > 0.34:
        h = 0.34; w = h * aspect
    x0 = 0.65 + (0.34 - w) * 0.5
    y0 = 0.02 + (0.34 - h) * 0.5
    torso = t * np.array([w, h], np.float32) + np.array([x0, y0], np.float32)
    return np.concatenate([head, torso], 0).astype(np.float32)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--welded", type=Path,
                   default=REPO / "data/shoulder_mesh/flame2023_welded.npz")
    p.add_argument("--out", type=Path,
                   default=REPO / "data/shoulder_mesh/flame2023_extended.pkl")
    p.add_argument("--flame-dir", default=None,
                   help="FLAME2023 目录（默认从 system.yaml）")
    p.add_argument("--neck-band", type=int, default=0,
                   help=">0 时用平滑 neck transition：body 权重在 N 圈内 smoothstep")
    args = p.parse_args(argv)

    from live3dgsavatar.config import load_config
    from live3dgsavatar.data.flame_model import FlameModel
    from live3dgsavatar.data.welded_mesh import load as load_welded

    cfg = load_config()
    fd = args.flame_dir or cfg.get("paths.flame_dir")
    m = FlameModel(fd, dtype=torch.float64)
    wm = load_welded(args.welded)
    nh = int(wm.n_head)
    V = wm.num_verts
    Vt = V - nh
    nt = int(wm.torso_ring_count)
    nr = int(wm.torso_rings)
    assert Vt == nt * nr, (Vt, nt, nr)

    # 逐顶点 body 权重：新躯干第 1/2 圈快速滚降，第 3 圈起纯 body。
    bw = np.ones(V, dtype=np.float32)
    bw[:nh] = 0.0
    for k in range(1, nr + 1):
        sl = slice(nh + (k - 1) * nt, nh + k * nt)
        if int(args.neck_band) > 0:
            # 局部 neck transition field：从 ring0 的 head 平滑滚到 body。
            u = min(1.0, max(0.0, (k - 1) / float(args.neck_band)))
            bw[sl] = u * u * (3.0 - 2.0 * u)
        elif k == 1:
            bw[sl] = 0.5       # 颈下第一圈：一半 head / 一半 body
        else:
            bw[sl] = 1.0       # 第二圈起纯 body

    v_head = m.v_template[:nh].detach().cpu().numpy().astype(np.float32)
    v_torso = wm.verts[nh:].detach().cpu().numpy().astype(np.float32)
    assert np.abs(v_head - wm.verts[:nh].numpy()).max() < 1e-5, \
        "welded 头顶点和 FLAME v_template 不一致"
    v_template = np.concatenate([v_head, v_torso], 0)

    w_head = m.lbs_weights.detach().cpu().numpy().astype(np.float32)  # [Vh,5]
    w_ring = w_head[np.asarray(wm.head_ring)].mean(0)                 # [5]
    w_ext = np.zeros((V, 6), dtype=np.float32)
    w_ext[:nh, :5] = w_head
    for k in range(1, nr + 1):
        sl = slice(nh + (k - 1) * nt, nh + k * nt)
        b = float(bw[nh + (k - 1) * nt])
        w_ext[sl, :5] = (1.0 - b) * w_ring[None]
        w_ext[sl, 5] = b
    # 归一化
    w_ext /= np.clip(w_ext.sum(1, keepdims=True), 1e-8, None)

    # J_regressor：前 5 行保持，新增 body joint 行放在颈根环中心。
    J = np.zeros((6, V), dtype=np.float32)
    J[:5, :nh] = m.J_regressor.detach().cpu().numpy().astype(np.float32)[:, :nh]
    ring = np.asarray(wm.head_ring, dtype=np.int64)
    J[5, ring] = 1.0 / len(ring)
    parents = np.asarray([5, 0, 0, 0, 0, -1], dtype=np.int64)

    # shapedirs: [V,3,D]，新增躯干补零；posedirs: [45,V*3]，前 36 行拷贝头。
    sd = m.shapedirs.detach().cpu().numpy().astype(np.float32)        # [Vh,3,D]
    shapedirs = np.zeros((V, 3, sd.shape[2]), dtype=np.float32)
    shapedirs[:nh] = sd
    pd = m.posedirs.detach().cpu().numpy().astype(np.float32)         # [36,Vh*3]
    posedirs = np.zeros((45, V * 3), dtype=np.float32)
    posedirs[:36, :nh * 3] = pd

    f = wm.faces.numpy().astype(np.int32)
    n_head_uv = int(wm.meta.get("n_head_uv", 0))
    if n_head_uv <= 0:
        raise SystemExit("[error] welded meta 缺少 n_head_uv，无法统一 UV")
    uvs = _unify_uvs(wm.uvs.numpy().astype(np.float32), n_head_uv)
    uv_faces = wm.uv_faces.numpy().astype(np.int32)
    meta = {
        "version": "flame2023_extended_v1",
        "flame_dir": str(fd),
        "n_head": nh, "n_torso": Vt, "n_verts": V,
        "n_head_faces": int(wm.meta.get("n_head_faces", 0)),
        "n_faces": int(f.shape[0]),
        "head_ring": [int(i) for i in wm.head_ring],
        "torso_ring_count": nt, "torso_rings": nr,
        "body_joint": 5,
        "n_head_uv": n_head_uv,
        "body_weight_profile": ({"smooth_band_rings": int(args.neck_band)}
                                if int(args.neck_band) > 0 else
                                {"ring1": 0.5, "ring2+": 1.0}),
        "uv_layout": "unified [0,1]: head scaled 0.62 + torso chart x>=0.65",
    }
    data = {
        "v_template": v_template,
        "f": f, "verts": v_template, "faces": f,
        "uvs": uvs, "uv_faces": uv_faces,
        "head_ring": np.asarray(wm.head_ring, dtype=np.int64),
        "n_head": nh, "torso_ring_count": nt, "torso_rings": nr,
        "band_rings": 1,
        "body_weight": bw,
        "weights": w_ext, "lbs_weights": w_ext,
        "J_regressor": J, "parents": parents,
        "shapedirs": shapedirs, "posedirs": posedirs,
        "meta": meta,
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        pickle.dump(data, fh, protocol=4)
    print(f"写出扩展资产：{out}")
    print(f"  头 {nh} + 躯干 {Vt} = {V} 顶点；{f.shape[0]} 面")
    if int(args.neck_band) > 0:
        print(f"  body joint=5，neck transition field：{args.neck_band} 圈 smoothstep")
    else:
        print("  body joint=5，权重滚降 ring1=0.5, ring2+=1.0")
    print(f"  weights {w_ext.shape}，J_regressor {J.shape}，posedirs {posedirs.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
