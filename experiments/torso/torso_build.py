"""程序化生成躯干资产：FLAME 颈环 + `configs/torso.yaml` → `torso_asset.npz`。

不依赖 `torso.obj` / `torso_asset.npz` 等固定资产：每次按当前数据集的正脸帧
重新挤出环网格，参数只来自配置。生成后由 `init_torso` 直接使用。
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

__all__ = ["boundary_loops", "build_rings", "ensure_torso_asset",
           "generate_torso_asset", "load_torso_config"]


def load_torso_config(cfg) -> dict:
    """把 `configs/torso.yaml` 与可选 `torso_profile.yaml` 写进 cfg。"""
    import yaml

    from live3dgsavatar.config import repo_root

    block = dict(cfg.get("torso") or {})
    if not block:
        path = repo_root() / "configs" / "torso.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        block = dict(raw.get("torso", {}) or {})
    profile_path = repo_root() / "configs" / "torso_profile.yaml"
    if block.get("use_profile", True) and profile_path.is_file():
        raw = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
        block["profile"] = raw.get("profile", {})
    cfg.set("torso", block)
    return block


def boundary_loops(faces: np.ndarray) -> list[list[int]]:
    """网格的边界环（只被一个三角面使用的边连成的连通分量）。"""
    edge: dict[tuple[int, int], int] = defaultdict(int)
    for f in np.asarray(faces, dtype=np.int64):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            edge[tuple(sorted((int(a), int(b))))] += 1
    bnd = [e for e, c in edge.items() if c == 1]
    adj: dict[int, list[int]] = defaultdict(list)
    for a, b in bnd:
        adj[a].append(b)
        adj[b].append(a)
    seen: set[int] = set()
    loops: list[list[int]] = []
    for s in adj:
        if s in seen:
            continue
        comp, stack = [], [s]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            comp.append(u)
            stack += [v for v in adj[u] if v not in seen]
        loops.append(comp)
    return loops


def build_rings(mesh_verts: np.ndarray, faces: np.ndarray,
                torso_cfg: dict) -> tuple[np.ndarray, dict]:
    """从 FLAME 颈环向下挤出 `rings` 圈，返回 `(verts, meta)`。

    `verts` 按环优先排列：ring 0 = FLAME 颈环（按方位角排序），
    ring k 的 y = 颈环中心 y − drop·k/rings，宽度按肩宽/胸宽过渡。
    """
    V = np.asarray(mesh_verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    loops = boundary_loops(F)
    if not loops:
        raise ValueError("网格没有边界环：无法定位颈根")
    neck = min(loops, key=lambda lp: float(V[lp, 1].mean()))
    ring = list(neck)
    P = V[ring]
    n = len(P)
    c = P.mean(axis=0)
    ang = np.arctan2(P[:, 2] - c[2], P[:, 0] - c[0])
    order = np.argsort(ang)
    P = P[order]
    ang = ang[order]

    cfg = torso_cfg or {}
    rings = int(cfg.get("rings", 20))
    shoulder = float(cfg.get("shoulder_width", 0.215))
    chest = float(cfg.get("chest_width", 0.215))
    dfront = float(cfg.get("depth_front", 0.095))
    dback = float(cfg.get("depth_back", 0.125))
    drop = float(cfg.get("drop", 0.42))
    shoulder_at = max(0.05, min(float(cfg.get("shoulder_at", 0.10)), 1.0))
    profile = str(cfg.get("profile", "smooth"))
    transition = max(0, int(cfg.get("transition_rings", 0)))

    neck_hx = float(np.abs(P[:, 0] - c[0]).max())
    neck_fz = float(max(1e-3, P[:, 2].max() - c[2]))
    neck_bz = float(max(1e-3, c[2] - P[:, 2].min()))

    # 共享形状先验：把旧网格按当前颈环刚体对齐；逐点复现拟合形状。
    template_path = None
    if bool(cfg.get("use_template", False)):
        from live3dgsavatar.config import repo_root
        template_path = repo_root() / str(cfg.get("template", "configs/torso_template.npz"))
        if not template_path.is_file():
            template_path = None
    if template_path is not None:
        from live3dgsavatar.core.deform.rigid import kabsch as _kabsch
        import torch

        with np.load(template_path) as td:
            tv = np.asarray(td["verts"], np.float64)
            tn, tr = int(td["ring_n"]), int(td["rings"])
        if tn == n and tr == rings:
            base = torch.from_numpy(tv[:n])
            cur = torch.from_numpy(P)
            R, t = _kabsch(base, cur)
            v = (torch.from_numpy(tv) @ R.double().T + t.double()).numpy()
            meta = {
                "neck_ring_indices": [int(ring[int(i)]) for i in order],
                "n_neck": n, "rings": rings,
                "neck_center": [float(x) for x in c],
                "weld": bool(cfg.get("weld", False)),
                "skin_band_rings": int(cfg.get("skin_band_rings", 0) or 0),
                "params": dict(cfg),
                "source": "shared_template",
            }
            return v, meta

    profile = (cfg.get("profile") or {}).get("rings_data")
    use_profile = (bool(profile) and len(profile) == rings + 1)
    drop = float(cfg.get("drop", 0.42))
    verts = [P]
    for k in range(1, rings + 1):
        if use_profile:
            row = profile[k]
            cx = c[0] + float(row.get("dx", 0.0))
            cz = c[2] + float(row.get("dz", 0.0))
            hx = neck_hx + float(row.get("dhx", 0.0))
            fz = neck_fz + float(row.get("dfront", 0.0))
            bz = neck_bz + float(row.get("dback", 0.0))
            yy = c[1] + float(row.get("dy", 0.0))
            ring_k = np.empty_like(P)
            for i in range(n):
                ca, sa = np.cos(ang[i]), np.sin(ang[i])
                ring_k[i, 0] = cx + hx * ca
                ring_k[i, 2] = cz + (fz if sa >= 0 else bz) * sa
                ring_k[i, 1] = yy
            verts.append(ring_k)
            continue
        s = k / rings
        if s <= shoulder_at:
            u = s / shoulder_at
            u = u * u * (3 - 2 * u) if profile == "smooth" else u
            hx = neck_hx + (shoulder - neck_hx) * u
            fz = neck_fz + (dfront - neck_fz) * u
            bz = neck_bz + (dback - neck_bz) * u
        else:
            u = (s - shoulder_at) / max(1e-6, 1.0 - shoulder_at)
            hx = shoulder + (chest - shoulder) * u
            fz, bz = dfront, dback
        ring_k = np.empty_like(P)
        for i in range(n):
            ca, sa = np.cos(ang[i]), np.sin(ang[i])
            ring_k[i, 0] = c[0] + hx * ca
            ring_k[i, 2] = c[2] + (fz if sa >= 0 else bz) * sa
            ring_k[i, 1] = c[1] - drop * s
        if transition > 0 and s <= float(transition) / max(rings, 1) + 1e-9:
            wt = float(s) / (float(transition) / max(rings, 1))
            wt = wt * wt * (3.0 - 2.0 * wt)
            ring_k[:, 0] = (1.0 - wt) * P[:, 0] + wt * ring_k[:, 0]
            ring_k[:, 2] = (1.0 - wt) * P[:, 2] + wt * ring_k[:, 2]
            ring_k[:, 1] = ((1.0 - wt) * (P[:, 1] + (ring_k[0, 1] - c[1]))
                            + wt * (c[1] - drop * s))
        verts.append(ring_k)

    meta = {
        "neck_ring_indices": [int(ring[int(i)]) for i in order],
        "n_neck": n, "rings": rings,
        "neck_center": [float(x) for x in c],
        "weld": bool(cfg.get("weld", False)),
        "skin_band_rings": int(cfg.get("skin_band_rings", 0) or 0),
        "params": dict(cfg),
    }
    return np.concatenate(verts, axis=0), meta


def _flame_faces(cfg) -> np.ndarray:
    from live3dgsavatar.config import repo_root
    from live3dgsavatar.data.flame_topology import load as load_topo

    flame_dir = Path(str(cfg.get("paths.flame_dir") or
                         (repo_root() / "data" / "FLAME2023")))
    topo = load_topo(flame_dir, repo_root() / "output" / "cache", "cpu")
    faces = np.asarray(topo["faces"], dtype=np.int64)
    return faces[(faces < 5023).all(axis=1)]


def generate_torso_asset(data_dir: Path, cfg, *, frame: int | None = None,
                         out: Path | None = None, force: bool = True) -> Path:
    """按当前数据集与配置生成 `torso_asset.npz`（默认覆盖）。"""
    from .pose import frontal_index
    from .torso_asset import TorsoAsset

    load_torso_config(cfg)
    data_dir = Path(data_dir)
    out = Path(out) if out is not None else data_dir / "torso_asset.npz"
    if out.is_file() and not force:
        return out
    manifest = data_dir / "render_inputs.npz"
    if not manifest.is_file():
        raise FileNotFoundError(f"缺少数据集：{manifest}")
    with np.load(manifest, allow_pickle=True) as d:
        mesh = np.asarray(d["mesh"], dtype=np.float32)
        blend = np.asarray(d["blend_weight"], dtype=np.float32)
    if frame is None:
        frame = int(frontal_index(blend))
    if not 0 <= frame < mesh.shape[0]:
        raise ValueError(f"frame={frame} 越界（共 {mesh.shape[0]} 帧）")
    verts, meta = build_rings(mesh[frame][:5023], _flame_faces(cfg),
                              dict(cfg.get("torso", {}) or {}))
    meta["frame"] = int(frame)
    meta["verts"] = int(verts.shape[0])
    meta["source"] = "procedural"
    asset = TorsoAsset.from_grid(verts, ring_n=int(meta["n_neck"]),
                                 rings=int(meta["rings"]), meta=meta)
    asset.save(out)
    return out


def ensure_torso_asset(data_dir: Path, cfg, *, frame: int | None = None,
                       out: Path | None = None, force: bool = True) -> Path:
    """确保资产存在；`force=True` 时每次按配置重建（训练启动用）。"""
    return generate_torso_asset(data_dir, cfg, frame=frame, out=out,
                                force=force)
