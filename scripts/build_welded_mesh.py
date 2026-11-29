#!/usr/bin/env python
"""构建「FLAME2023 头/牙齿 + 肩胸网格」的**焊接模板**（独立资产）。

旧 welded 路线（实验）：用来生成 `flame2023_welded.npz`。
当前 `--body` 用的是 `build_extended_flame.py` 产出的统一上半身 pkl；
本脚本只保留给旧资产/旧模型复现。

输出（默认 `data/shoulder_mesh/`，与 `data/FLAME2023/` 独立）：

    flame2023_welded.npz   verts/faces/uvs/uv_faces + 颈根环信息
    flame2023_welded.obj   同一份网格的 OBJ（检查用，不含 UV）
    meta.json              计数/参数

关键点：
- 躯干顶环**直接引用 FLAME 颈根环的顶点下标**，不复制 30 个顶点；
- 头/牙齿顶点保持 FLAME2023 的 5083 个；躯干新增 600 个（20 圈 ×30）；
- 头 UV 保持 FLAME/牙齿原样；躯干 UV 放在独立区域（`u>1`，只给 TBN 用，
  后续若要 UV 光栅化绑定需要再打包）。

用法::

    python scripts/build_welded_mesh.py --preview tmp/shoulder/welded_preview.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import torch  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="构建头+肩胸焊接模板（独立于 FLAME2023）")
    p.add_argument("--flame-dir", type=Path, default=None,
                   help="FLAME 资产目录（默认取 paths.flame_dir）")
    p.add_argument("--torso-config", type=Path,
                   default=REPO_ROOT / "configs/torso.yaml")
    p.add_argument("--out-dir", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh")
    p.add_argument("--band-rings", type=int, default=1,
                   help="颈根校正向下衰减的圈数（逐帧构建用）")
    p.add_argument("--preview", type=Path, default=None)
    return p.parse_args(argv)


def _edge_stats(faces: np.ndarray):
    from collections import Counter
    c = Counter()
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            c[tuple(sorted((int(a), int(b))))] += 1
    boundary = [e for e, n in c.items() if n == 1]
    nonmanifold = [e for e, n in c.items() if n > 2]
    return boundary, nonmanifold


def main(argv=None) -> int:
    args = parse_args(argv)
    import yaml
    from build_torso import build_torso
    from live3dgsavatar.config import load_config
    from live3dgsavatar.data.flame_model import FlameModel
    from live3dgsavatar.data.flame_topology import load as load_topo

    cfg = load_config()
    flame_dir = Path(args.flame_dir) if args.flame_dir else Path(
        str(cfg.get("paths.flame_dir")))
    if not flame_dir.is_dir():
        raise SystemExit(f"[error] FLAME 目录不存在：{flame_dir}")

    model = FlameModel(flame_dir, dtype=torch.float64)
    topo = load_topo(flame_dir, REPO_ROOT / "output" / "cache", "cpu")
    head_v = model.v_template.detach().cpu().numpy().astype(np.float64)  # [5083]
    head_f = topo["faces"].cpu().numpy().astype(np.int64)                 # [10032]
    head_uv = topo["uvs"].cpu().numpy().astype(np.float32)
    head_uvf = topo["uv_faces"].cpu().numpy().astype(np.int64)
    n_head = int(head_v.shape[0])
    n_base = 5023
    if n_head != n_base + 60:
        raise SystemExit(f"[error] 头顶点数 {n_head} != 5023+60")

    torso_cfg = yaml.safe_load(Path(args.torso_config).read_text(encoding="utf-8"))
    f_base = head_f[(head_f < n_base).all(axis=1)]
    torso_v, torso_q, tmeta = build_torso(head_v[:n_base], f_base, torso_cfg, None)
    # build_torso 返回的 neck_ring_indices 是**未排序**的原始环；而 torso_v 的
    # ring0 按方位角排过序。焊接必须用同一顺序，否则面会拧。
    ring_raw = [int(i) for i in tmeta["neck_ring_indices"]]
    # 用**原始环点**的方位角排序（与 build_torso 内部的 order 完全一致）；
    # 不能对 torso_v[:n]（已经排好序）再排一次，否则会得到另一个置换。
    p_raw = head_v[ring_raw]
    c0 = p_raw.mean(axis=0)
    order = np.argsort(np.arctan2(p_raw[:, 2] - c0[2], p_raw[:, 0] - c0[0]))
    ring = [ring_raw[int(i)] for i in order]
    n = len(ring)
    rings = int(tmeta["rings"])
    if torso_v.shape[0] != (rings + 1) * n:
        raise SystemExit(f"[error] 躯干顶点数 {torso_v.shape[0]} != {(rings+1)*n}")
    if not np.allclose(torso_v[:n], head_v[ring], atol=1e-9):
        raise SystemExit("[error] 躯干 ring0 与 FLAME 颈根环不一致")
    torso_new = torso_v[n:]
    verts = np.concatenate([head_v, torso_new], axis=0).astype(np.float32)

    # 躯干四边形 → 三角形；ring0 顶点映射到 FLAME 环下标
    def map_idx(i: int) -> int:
        i = int(i)
        return ring[i] if i < n else (n_head + (i - n))

    torso_tris = []
    for q in torso_q:
        a, b, c, d = (map_idx(x) for x in q)
        torso_tris.append([a, b, c])
        torso_tris.append([a, c, d])
    torso_f = np.asarray(torso_tris, dtype=np.int64)

    # 让躯干面法线朝外（围绕躯干中心）
    center = verts[n_head:].mean(axis=0)
    p = verts[torso_f]
    nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    cen = p.mean(axis=1)
    outward = float((np.sum(nrm * (cen - center), axis=1) > 0).mean())
    if outward < 0.5:
        torso_f = torso_f[:, [0, 2, 1]]
        print(f"  躯干面绕序翻转（朝外比例 {outward:.2f} → {1-outward:.2f}）")

    faces = np.concatenate([head_f, torso_f], axis=0).astype(np.int32)

    # 躯干 UV：31 列（带接缝重复）× 21 行，放在 u>1 的独立区域（TBN 用）
    cols = n + 1
    rows = rings + 1
    tu = []
    for k in range(rows):
        for c in range(cols):
            tu.append([1.0 + 0.3 * c / max(1, cols - 1),
                       1.0 - k / max(1, rings)])
    torso_uv = np.asarray(tu, dtype=np.float32)
    off = int(head_uv.shape[0])
    torso_uvf = []
    for r in range(rings):
        for c in range(n):
            c1 = c + 1
            v00 = r * cols + c
            v01 = r * cols + c1
            v11 = (r + 1) * cols + c1
            v10 = (r + 1) * cols + c
            torso_uvf.append([v00 + off, v01 + off, v11 + off])
            torso_uvf.append([v00 + off, v11 + off, v10 + off])
    torso_uvf = np.asarray(torso_uvf, dtype=np.int64)
    uvs = np.concatenate([head_uv, torso_uv], axis=0)
    uv_faces = np.concatenate([head_uvf, torso_uvf], axis=0).astype(np.int32)

    # ---- 自检 ----
    if int(faces.max()) >= verts.shape[0]:
        raise SystemExit("[error] 面索引越界")
    boundary, nonmanifold = _edge_stats(faces)
    ring_set = {(min(ring[i], ring[(i + 1) % n]), max(ring[i], ring[(i + 1) % n]))
                for i in range(n)}
    neck_boundary = ring_set & set(boundary)
    if neck_boundary:
        raise SystemExit(f"[error] 颈根环仍有 {len(neck_boundary)} 条单面边（没焊上）")
    if nonmanifold:
        raise SystemExit(f"[error] 存在 {len(nonmanifold)} 条 >2 面边")
    # 躯干 TBN 自检
    from live3dgsavatar.core.deform.tbn import compute_face_tbn
    tri = torch.from_numpy(verts[torso_f][None]).float()
    uvf = torch.from_numpy(uvs[uv_faces[len(head_f):]]).float()
    tbn = compute_face_tbn(tri, uvf)[0]
    if not bool(torch.isfinite(tbn).all()):
        raise SystemExit("[error] 躯干 TBN 出现非有限值")
    if float(tbn[..., 2].norm(dim=-1).min()) < 0.99:
        raise SystemExit("[error] 躯干 TBN 法线未归一化")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "flame2023_welded.npz"
    np.savez(npz_path,
             verts=verts, faces=faces, uvs=uvs, uv_faces=uv_faces,
             head_ring=np.asarray(ring, np.int32),
             n_head=np.int32(n_head), torso_ring_count=np.int32(n),
             torso_rings=np.int32(rings), band_rings=np.int32(args.band_rings))
    meta = {
        "flame_dir": str(flame_dir),
        "flame_version": "FLAME2023",
        "n_head": n_head,
        "n_torso_new": int(torso_new.shape[0]),
        "n_verts": int(verts.shape[0]),
        "n_head_faces": int(head_f.shape[0]),
        "n_torso_faces": int(torso_f.shape[0]),
        "n_faces": int(faces.shape[0]),
        "head_ring": ring,
        "torso_ring_count": n,
        "torso_rings": rings,
        "band_rings": int(args.band_rings),
        "n_uv": int(uvs.shape[0]),
        "n_head_uv": off,
        "torso_uv_region": [1.0, 1.3],
        "boundary_edges": len(boundary),
        "nonmanifold_edges": len(nonmanifold),
        "torso_config": tmeta.get("params", {}),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # OBJ（不含 UV，检查用）
    lines = ["# FLAME2023 head+teeth welded to shoulder/torso",
             f"# n_verts {verts.shape[0]}  n_faces {faces.shape[0]}"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines += ["f " + " ".join(str(int(i) + 1) for i in f) for f in faces]
    (out_dir / "flame2023_welded.obj").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    print(f"焊接模板: {npz_path}")
    print(f"  头/牙齿 {n_head} + 躯干新增 {torso_new.shape[0]} = {verts.shape[0]} 顶点")
    print(f"  头面 {head_f.shape[0]} + 躯干面 {torso_f.shape[0]} = {faces.shape[0]} 面")
    print(f"  颈根环 {n} 点已共享；单面边 {len(boundary)} 条（都在头/牙齿/躯干底边）")
    print(f"  头 UV {off} + 躯干 UV {torso_uv.shape[0]} = {uvs.shape[0]}")

    if args.preview is not None:
        _preview(verts, faces, head_f.shape[0], Path(args.preview))
    return 0


def _preview(verts: np.ndarray, faces: np.ndarray, head_face_count: int,
             path: Path) -> None:
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    W, H = 960, 480
    img = Image.new("RGB", (W, H), (22, 24, 31))
    d = ImageDraw.Draw(img)
    y = -verts[:, 1]
    x = verts[:, 0]
    z = verts[:, 2]
    # 正视图 + 侧视图
    for view, (a, b) in enumerate(((x, y), (z, y))):
        lo = np.array([a.min(), b.min()]); hi = np.array([a.max(), b.max()])
        scale = 0.9 * min((W / 2) / max(1e-6, hi[0] - lo[0]),
                          H / max(1e-6, hi[1] - lo[1]))
        mid = (lo + hi) / 2
        for fi, f in enumerate(faces):
            pts = []
            for i in f:
                px = (a[i] - mid[0]) * scale + (W // 4 if view == 0 else 3 * W // 4)
                py = (b[i] - mid[1]) * scale + H / 2
                pts.append((px, py))
            col = (90, 150, 200) if fi < head_face_count else (255, 150, 70)
            d.line(pts + [pts[0]], fill=col, width=1)
    d.text((8, 6), "FLAME2023 head+teeth (blue) / welded torso (orange)   front | side",
           fill=(220, 220, 220))
    img.save(path)
    print(f"  preview: {path}")


if __name__ == "__main__":
    raise SystemExit(main())
