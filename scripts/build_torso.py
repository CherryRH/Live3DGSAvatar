#!/usr/bin/env python
"""从 FLAME 的脖子边界环挤出肩/胸网格（legacy 资产生成）。

**训练暂不读本脚本的产物**：它生成独立躯干层的模板网格
（`data/torso_template.obj` + meta），给后续"头/躯干分层训练"预留资产。
当前训练入口不读
`torso.obj` / `body.npz`。

输出：
    datasets/<subject>/torso.obj          # 肩部网格（单独文件）
    datasets/<subject>/torso_meta.json    # 参数与脖子环顶点索引

用法::

    python scripts/build_torso.py --subject user1 --preview tmp/torso.png
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="从 FLAME 脖子环挤出肩部网格")
    p.add_argument("--subject", required=True)
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs/torso.yaml")
    p.add_argument("--out", type=Path, default=None,
                   help="输出 OBJ（默认 datasets/<subject>/torso.obj）")
    p.add_argument("--preview", type=Path, default=None,
                   help="同时画一张正/侧视预览 PNG")
    p.add_argument("--frame", type=int, default=None,
                   help="用哪一帧的网格建躯干（默认 |yaw|+|pitch| 最小的训练帧）")
    p.add_argument("--save-template", action="store_true",
                   help="把本次结果存为 data/torso_template.obj 供所有数据集共用")
    p.add_argument("--no-template", action="store_true",
                   help="忽略共用模板，按当前帧重建竖直管（重做躯干时用）")
    return p.parse_args(argv)


def load_obj(path: Path):
    V, F = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return np.asarray(V, np.float64), np.asarray(F, np.int64)


def boundary_loops(F: np.ndarray):
    edge = defaultdict(int)
    for f in F:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            edge[tuple(sorted((a, b)))] += 1
    bnd = [e for e, c in edge.items() if c == 1]
    adj = defaultdict(list)
    for a, b in bnd:
        adj[a].append(b)
        adj[b].append(a)
    seen, loops = set(), []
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


def order_loop(loop, adj):
    """沿邻接把环排成顺序；返回顶点下标列表。"""
    if not loop:
        return []
    start = min(loop)
    order, prev, cur = [start], None, start
    while True:
        nxt = [v for v in adj[cur] if v != prev]
        if not nxt:
            break
        step = nxt[0]
        if step == start:
            break
        order.append(step)
        prev, cur = cur, step
        if len(order) > len(loop):
            break
    return order


def build_torso(V: np.ndarray, F: np.ndarray, cfg: dict, preview: Path | None):
    loops = boundary_loops(F)
    # 脖子环：y 最低的那个环（嘴部环 y 更高）
    neck = min(loops, key=lambda lp: float(np.asarray(V)[lp, 1].mean()))
    # 边界环是无序集合；直接取下标的点，随后按方位角排序
    ring = list(neck)
    P = V[ring]                       # (N,3)
    n = len(P)
    c = P.mean(axis=0)
    # 按方位角排序，保证环绕顺序单调（否则 ring 之间会扭转、出现交叉边）
    ang = np.arctan2(P[:, 2] - c[2], P[:, 0] - c[0])
    order = np.argsort(ang)
    P = P[order]
    ang = ang[order]
    n = len(P)

    tcfg = cfg.get("torso", {}) or {}
    rings = int(tcfg.get("rings", 5))
    shoulder = float(tcfg.get("shoulder_width", 0.215))
    chest = float(tcfg.get("chest_width", 0.185))
    dfront = float(tcfg.get("depth_front", 0.095))
    dback = float(tcfg.get("depth_back", 0.125))
    drop = float(tcfg.get("drop", 0.16))
    shoulder_at = max(0.05, min(float(tcfg.get("shoulder_at", 0.40)), 1.0))
    profile = str(tcfg.get("profile", "smooth"))
    transition = max(0, int(tcfg.get("transition_rings", 4)))

    # 脖子环的半径尺度：用该环在 x 方向的半宽和 z 方向的前后半深
    neck_hx = float(np.abs(P[:, 0] - c[0]).max())
    neck_fz = float(max(1e-3, P[:, 2].max() - c[2]))
    neck_bz = float(max(1e-3, c[2] - P[:, 2].min()))

    verts = [P]
    for k in range(1, rings + 1):
        s = k / rings
        w = s * s * (3 - 2 * s) if profile == "smooth" else s
        # 先在 shoulder_at 处到肩宽，再向胸宽收
        if s <= shoulder_at:
            u = s / shoulder_at
            u = u * u * (3 - 2 * u) if profile == "smooth" else u
            hx = neck_hx + (shoulder - neck_hx) * u
            fz = neck_fz + (dfront - neck_fz) * u
            bz = neck_bz + (dback - neck_bz) * u
        else:
            # 肩点之后按 u 向胸宽收；默认 chest=shoulder 时保持不变。
            u = (s - shoulder_at) / max(1e-6, 1.0 - shoulder_at)
            hx = shoulder + (chest - shoulder) * u
            fz = dfront
            bz = dback
        ring_k = np.empty_like(P)
        for i in range(n):
            ca, sa = np.cos(ang[i]), np.sin(ang[i])
            ring_k[i, 0] = c[0] + hx * ca
            ring_k[i, 2] = c[2] + (fz if sa >= 0 else bz) * sa
            # 先确定竖直管：环平面水平，y 由颈环中心均匀下降。
            ring_k[i, 1] = c[1] - drop * s
        if transition > 0 and s <= float(transition) / max(rings, 1) + 1e-9:
            # 竖直管的上端焊到 FLAME 颈环：前几环从颈环的倾斜/不规则形状
            # 平滑过渡到水平圆环；环 0 本身保持 FLAME 顶点。
            wt = float(s) / (float(transition) / max(rings, 1))
            wt = wt * wt * (3.0 - 2.0 * wt)
            ring_k[:, 0] = (1.0 - wt) * P[:, 0] + wt * ring_k[:, 0]
            ring_k[:, 2] = (1.0 - wt) * P[:, 2] + wt * ring_k[:, 2]
            ring_k[:, 1] = ((1.0 - wt) * (P[:, 1] + (ring_k[0, 1] - c[1]))
                            + wt * (c[1] - drop * s))
        verts.append(ring_k)
    verts = np.concatenate(verts, axis=0)

    n_extra = n * rings
    faces = []
    for r in range(rings):
        o0, o1 = r * n, (r + 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append([o0 + i, o0 + j, o1 + j, o1 + i])
    if bool(tcfg.get("cap_bottom", False)):
        last = rings * n
        faces.append([last + i for i in range(n)][::-1])

    # ⚠️ ring 顶点已经按方位角排序（`P = P[order]`），meta 里的索引也必须
    # 用同一个顺序；否则 weld/skin 会把第 i 个躯干顶点绑到错的 FLAME 颈环
    # 顶点，头一转就把脖子拧成麻花（这是旧资产的实际 bug）。
    meta = {"neck_ring_indices": [int(ring[int(i)]) for i in order],
            "n_neck": n, "rings": rings,
            "neck_center": [float(x) for x in c],
            # 默认不焊：FLAME 脖颈环是躯干/胸口的切口，不是衬衫领口；把躯干
            # 顶环焊上去会让它跟着头动、盖住头层学到的领口（见 ISSUES）。
            "weld": bool(tcfg.get("weld", False)),
            "skin_band_rings": int(tcfg.get("skin_band_rings", 0) or 0),
            "params": tcfg}
    if preview is not None:
        _preview(V, F, verts, np.asarray(faces), preview)
    return verts, np.asarray(faces, np.int64), meta


def _preview(flame_v, flame_f, torso_v, torso_f, path: Path):
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    W, H = 840, 420
    canvas = Image.new("RGB", (W, H), (24, 26, 33))
    d = ImageDraw.Draw(canvas)
    allv = np.concatenate([flame_v, torso_v], axis=0)

    def make_proj(plane):
        pts = allv
        a = pts[:, 0] if plane == "front" else pts[:, 2]
        b = -pts[:, 1]
        lo = np.array([a.min(), b.min()])
        hi = np.array([a.max(), b.max()])
        scale = 0.9 * min((W / 2) / (hi[0] - lo[0]), H / (hi[1] - lo[1]))
        mid = (lo + hi) / 2

        def proj(pts_in, off):
            pts_arr = np.asarray(pts_in)
            x = (pts_arr[:, 0] if plane == "front" else pts_arr[:, 2]) - mid[0]
            y = -pts_arr[:, 1] - mid[1]
            return np.stack([off + W / 4 + x * scale, H / 2 + y * scale], axis=1)
        return proj

    for plane, off in (("front", 0), ("side", W // 2)):
        proj = make_proj(plane)
        pf = proj(flame_v, 0)
        pt = proj(torso_v, 0)
        # FLAME 面边
        for f in flame_f:
            for i in range(3):
                a, b = pf[f[i]], pf[f[(i + 1) % 3]]
                d.line([a[0] + off, a[1], b[0] + off, b[1]], fill=(70, 78, 92))
        # 躯干面边
        for f in torso_f:
            for i in range(len(f)):
                a, b = pt[f[i]], pt[f[(i + 1) % len(f)]]
                d.line([a[0] + off, a[1], b[0] + off, b[1]], fill=(255, 170, 90))
    d.text((8, 6), "FLAME (gray) + torso (orange)   front | side",
           fill=(220, 220, 220))
    canvas.save(path)


def main(argv=None) -> int:
    args = parse_args(argv)
    import yaml
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data = REPO_ROOT / "datasets" / args.subject
    import numpy as np
    from live3dgsavatar.data.flame_topology import load as load_topo
    from live3dgsavatar.config import REPO_ROOT as ROOT, load_config

    flame_dir = load_config().get("paths.flame_dir") or (ROOT / "data" / "FLAME2023")
    manifest = data / "render_inputs.npz"
    if manifest.is_file():
        # 世界坐标的帧网格：躯干必须和数据集/相机在同一坐标系
        d = np.load(manifest, allow_pickle=True)
        mesh = np.asarray(d["mesh"], np.float32)
        if args.frame is None:
            from live3dgsavatar.data.pose import frontal_index
            frame = frontal_index(np.asarray(d["blend_weight"], np.float32))
        else:
            frame = int(args.frame)
        V = mesh[frame][:5023].astype(np.float64)
    elif (data / "canonical.obj").is_file():
        V, _ = load_obj(data / "canonical.obj")
        frame = 0
    else:
        raise SystemExit(f"[error] {data} 既无 render_inputs.npz 也无 canonical.obj")

    topo = load_topo(flame_dir, ROOT / "output" / "cache", "cpu")
    F = np.asarray(topo["faces"], np.int64)
    F = F[(F < 5023).all(axis=1)]
    template = ROOT / "data" / "torso_template.obj"
    template_meta = ROOT / "data" / "torso_template_meta.json"
    if template.is_file() and not args.save_template and not args.no_template:
        # 共用模板：按脖子环做刚体对齐到当前数据集
        from live3dgsavatar.tracking.pose_drive import _kabsch
        tV, tF = load_obj(template)
        meta = json.loads(template_meta.read_text())
        n = int(meta["n_neck"])
        ring_idx = meta["neck_ring_indices"]
        # 当前数据集的脖子环（重新检测）
        loops = boundary_loops(F)
        neck = min(loops, key=lambda lp: float(np.asarray(V)[lp, 1].mean()))
        # 模板顶点是按方位角排序的；数据集环也必须同样排序，
        # 否则 Kabsch 的对应关系错乱，躯干会整体歪掉。
        subj = np.asarray(V)[neck]
        c = subj.mean(axis=0)
        ang = np.arctan2(subj[:, 2] - c[2], subj[:, 0] - c[0])
        order = np.argsort(ang)
        subj = subj[order]
        neck = [neck[i] for i in order]
        R, t = _kabsch(torch.from_numpy(tV[:n]), torch.from_numpy(subj))
        verts = (torch.from_numpy(tV).double() @ R.double().T + t.double()).numpy()
        faces = tF
        # neck_ring_indices 必须指向**当前数据集**的环，而不是模板的下标
        meta = dict(meta)
        meta["frame"] = int(frame)
        meta["neck_ring_indices"] = [int(i) for i in neck]
        meta["weld"] = bool((cfg.get("torso") or {}).get("weld", False))
        meta["skin_band_rings"] = int(
            (cfg.get("torso") or {}).get("skin_band_rings", 0) or 0)
        meta["n_neck"] = int(n)
        meta["neck_center"] = [float(x) for x in c]
        print(f"使用共用模板 data/torso_template.obj（对齐 {n} 点脖子环）")
    else:
        verts, faces, meta = build_torso(V, F, cfg, args.preview)
        if args.save_template:
            lines = ["# shared torso template"]
            lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
            lines += ["f " + " ".join(str(i + 1) for i in f) for f in faces]
            template.write_text("\n".join(lines) + "\n", encoding="utf-8")
            template_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                     encoding="utf-8")
            print(f"模板已保存：{template}")
    out = args.out or data / "torso.obj"
    lines = ["# torso generated by build_torso.py"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines += ["f " + " ".join(str(i + 1) for i in f) for f in faces]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta["frame"] = int(frame)
    meta["verts"] = len(verts)
    meta["faces"] = len(faces)
    (data / "torso_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"torso: {len(verts)} verts, {len(faces)} faces -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
