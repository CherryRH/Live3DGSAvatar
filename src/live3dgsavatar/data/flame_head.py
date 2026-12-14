"""FLAME 头部面集：按颈部顶点环切出 head 区域。

这里**不切拓扑**，只给出"哪些三角面属于头"的布尔面集。切法是
**顶点环**而不是测地距离等值面：

- ring 0 是从 FLAME 颈根开放边界环（30 顶点）开始的 BFS 层；
- 沿网格 BFS 的第 k 层顶点恰好构成一条闭合顶点环；
- 保留 `min(ring) >= k` 的面，切出来的边界就是这条顶点环，不会像
  测地距离切面那样落在三角面内部产生锯齿。

FLAME 颈部：ring 0–4 是肩胸裙边的收缩段，ring 5 起是干净、单闭合的
颈管环（ring 5/6 均为 26 顶点、组内度数 2）。ring ≥ 10 逐渐进入面部；
ring 28–29 才到口腔边界，因此 ring 5 不会切到脸。眼睛/牙齿是独立连通
分量（从颈根 BFS 不可达），原样保留。
"""

from __future__ import annotations

import pickle
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

from .. import compat  # noqa: F401  （FLAME pkl 含 chumpy 对象）
from . import flame_topology

__all__ = ["head_face_mask", "ring_vertices"]


def _load_template(flame_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    geom_path, _ = flame_topology.asset_paths(Path(flame_dir))
    if not geom_path.is_file():
        raise FileNotFoundError(
            f"缺少 FLAME 模型：{geom_path}（切 head 环需要模板顶点）")
    with open(geom_path, "rb") as fh:
        data = pickle.load(fh, encoding="latin1")
    return (np.asarray(data["v_template"], dtype=np.float64),
            np.asarray(data["f"], dtype=np.int64))


def _neighbor_map(faces: np.ndarray) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = defaultdict(set)
    for f in faces:
        f = [int(x) for x in f]
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            adj[a].add(b)
            adj[b].add(a)
    return adj


def _boundary_loops(faces: np.ndarray) -> list[list[int]]:
    edges: Counter = Counter()
    for f in faces:
        f = [int(x) for x in f]
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            edges[tuple(sorted((a, b)))] += 1
    badj: dict[int, set[int]] = defaultdict(set)
    for (a, b), count in edges.items():
        if count == 1:
            badj[a].add(b)
            badj[b].add(a)
    seen: set[int] = set()
    loops: list[list[int]] = []
    for v in badj:
        if v in seen:
            continue
        stack = [v]
        comp: list[int] = []
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            comp.append(u)
            stack.extend(badj[u] - seen)
        loops.append(comp)
    return loops


def _rings(verts: np.ndarray, base_faces: np.ndarray
           ) -> tuple[dict[int, set[int]], dict[int, int]]:
    """从颈根开放环做 BFS，返回 `(ring -> 顶点集合, 顶点 -> ring)`。

    颈根环取"平均 y 最低"的边界环（FLAME 另有一个口腔边界环在 y≈-0.05）。
    """
    adj = _neighbor_map(base_faces)
    loops = _boundary_loops(base_faces)
    if not loops:
        raise ValueError("FLAME 模板没有开放边界环，无法定位颈根")
    neck = min(loops, key=lambda vs: float(verts[vs, 1].mean()))
    dist: dict[int, int] = {int(v): 0 for v in neck}
    queue = deque(dist)
    while queue:
        u = queue.popleft()
        for w in adj[u]:
            if w not in dist:
                dist[w] = dist[u] + 1
                queue.append(w)
    rings: dict[int, set[int]] = defaultdict(set)
    for v, k in dist.items():
        rings[k].add(v)
    return rings, dist


def ring_vertices(flame_dir: Path | str, ring: int) -> set[int]:
    """返回第 `ring` 层顶点集合；必须是一条干净的单一闭合环。"""
    verts, base_faces = _load_template(Path(flame_dir))
    rings, _ = _rings(verts, base_faces)
    k = int(ring)
    if k < 0:
        raise ValueError(f"head ring 不能为负，实际 {k}")
    if k not in rings:
        raise ValueError(
            f"head ring={k} 超出 FLAME 颈部 BFS 层范围（0..{max(rings)}）")
    vs = rings[k]
    adj = _neighbor_map(base_faces)
    deg = [sum(1 for w in adj[v] if w in vs) for v in vs]
    if any(d != 2 for d in deg):
        raise ValueError(
            f"head ring={k} 不是干净的单一闭合环：环内度数 "
            f"{sorted(set(deg))}（应为 2）；请换一个环编号")
    # 连通性：单一闭合环必须连通
    start = next(iter(vs))
    seen = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for w in adj[u] & vs:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    if seen != vs:
        raise ValueError(
            f"head ring={k} 不连通（{len(seen)}/{len(vs)} 个顶点）；请换一个环编号")
    return set(int(v) for v in vs)


def head_face_mask(flame_dir: Path | str, ring: int) -> np.ndarray:
    """返回 FLAME 面表（含牙齿）的 `keep` 布尔数组。

    保留：ring 编号 >= `ring` 的面；从颈根不可达的独立分量（眼睛）和
    追加的牙齿面。排除：颈部 ring 以下的肩胸裙边。
    """
    flame_dir = Path(flame_dir)
    verts, base_faces = _load_template(flame_dir)
    rings, dist = _rings(verts, base_faces)
    # 校验 ring（同时确保错误配置立即失败，而不是静默切错）
    ring_vertices(flame_dir, ring)

    topo_faces = np.asarray(flame_topology.build(flame_dir)["faces"])
    if len(topo_faces) < len(base_faces):
        raise ValueError(
            f"FLAME 面表不一致：拓扑 {len(topo_faces)} 面 < 基础 "
            f"{len(base_faces)} 面")
    keep = np.ones(len(topo_faces), dtype=bool)
    k = int(ring)
    for fi, f in enumerate(base_faces):
        layers = [dist.get(int(v)) for v in f]
        if any(layer is None for layer in layers):
            continue        # 眼睛等独立分量：保留
        if min(layers) < k:
            keep[fi] = False
    return keep
