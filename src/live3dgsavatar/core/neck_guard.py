"""纯头层的颈根局部保护（可装配，不改全局高斯支撑）。

只对**颈根附近**的高斯生效：
- 在颈根环下方 margin 内按 smoothstep 淡出不透明度；
- 横向只作用于 neck_radius 内，头发/脸部远处不受影响；
- 训练 loss 另外用颈线以上的几何 mask，避免学习衣服/背景。
"""

from __future__ import annotations

from collections import defaultdict

import torch

from .types import GaussianSet


def find_neck_ring(faces: torch.Tensor, verts: torch.Tensor) -> list[int]:
    """从开放边里找颈根环：边界环中平均 y 最低、且顶点数最多的一圈。"""
    from collections import Counter

    cnt = Counter()
    for f in faces.tolist():
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            cnt[tuple(sorted((a, b)))] += 1
    edges = [e for e, c in cnt.items() if c == 1]
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b); adj[b].append(a)
    seen: set[int] = set()
    loops: list[list[int]] = []
    for start in adj:
        if start in seen:
            continue
        stack = [start]; loop = []
        seen.add(start)
        while stack:
            v = stack.pop(); loop.append(v)
            for u in adj[v]:
                if u not in seen:
                    seen.add(u); stack.append(u)
        loops.append(loop)
    if not loops:
        raise ValueError("找不到颈根边界环")
    y = verts[0, :, 1]
    loops.sort(key=lambda L: (float(y[L].mean()), -len(L)))
    return sorted(loops[0], key=lambda i: i)


class NeckGuardAvatar(torch.nn.Module):
    def __init__(self, avatar, neck_ring: list[int], *, margin=0.02,
                 band=0.03, radius=0.12, scale_cap=0.0,
                 opacity_cap=0.0, cap_height=0.06) -> None:
        super().__init__()
        self.avatar = avatar
        self.register_buffer("neck_ring", torch.as_tensor(neck_ring, dtype=torch.long))
        self.margin = float(margin); self.band = max(float(band), 1e-4)
        self.radius = float(radius)
        self.scale_cap = float(scale_cap)
        self.opacity_cap = float(opacity_cap)
        self.cap_height = float(cap_height)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            pass
        try:
            avatar = super().__getattr__("avatar")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(avatar, name)

    def deform(self, mesh, weight):
        gs = self.avatar.deform(mesh, weight)
        ring = self.neck_ring.to(gs.xyz.device)
        c = mesh.verts[:, ring].mean(1)                         # [B,3]
        neck_y = c[:, 1]
        y = gs.xyz[..., 1]
        dx = gs.xyz[..., 0] - c[:, None, 0]
        dz = gs.xyz[..., 2] - c[:, None, 2]
        x = ((y - (neck_y[:, None] - self.margin)) / self.band).clamp(0, 1)
        w = x * x * (3.0 - 2.0 * x)
        near = (dx * dx + dz * dz) < self.radius ** 2
        cap_band = ((y - neck_y[:, None]).abs() < self.cap_height)
        local = near & cap_band
        op = torch.where(near[..., None], gs.opacity * w[..., None], gs.opacity)
        scaling = gs.scaling
        if self.scale_cap > 0:
            cap = torch.tensor(self.scale_cap, device=scaling.device,
                               dtype=scaling.dtype).log()
            scaling = torch.where(local[..., None],
                                  torch.minimum(scaling, cap), scaling)
        if self.opacity_cap > 0:
            capo = torch.tensor(self.opacity_cap, device=op.device,
                                dtype=op.dtype).clamp(1e-4, 1 - 1e-4).logit()
            op = torch.where(local[..., None], torch.minimum(op, capo), op)
        return GaussianSet(xyz=gs.xyz, rotation=gs.rotation, scaling=scaling,
                           opacity=op, color=gs.color, space=gs.space)
