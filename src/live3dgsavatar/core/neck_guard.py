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


def neck_edge_boundary(uv: torch.Tensor, height: int, width: int,
                       *, window_px: float = 10.0,
                       offset_px: float = 0.0,
                       center_frac: float = 1.0,
                       center_feather_px: float = 0.0,
                       return_outside: bool = False):
    """颈根环投影后的**下边界行号** `[B,W]`。

    直接取网格颈根边界环（`find_neck_ring`）的投影：每个像素列取环上
    距离该列 `window_px` 内的最大行号，就是该列网格边缘的最低位置。
    环投影范围之外的列退回到环的**最高行号**（保留头/发两侧、排除肩部）。
    这样不需要另找一条"颈线"，边界完全由网格边缘决定；`offset_px>0`
    把边界往下放（保留更多领口）。`center_frac` 只对颈环投影中心
    `±center_frac/2 × 环宽` 的列应用 offset，两侧不再被抬/压；`center_feather_px`
    在中心带边缘做横向过渡。`return_outside=True` 时额外返回
    "该列没有网格边缘"的掩码，供 spill 决定是否整列压 alpha。
    """
    if uv.ndim != 3 or uv.shape[-1] != 2:
        raise ValueError(f"uv 需为 [B,R,2]，实际 {tuple(uv.shape)}")
    b, r, _ = uv.shape
    device = uv.device
    xs = uv[..., 0]
    ys = uv[..., 1]
    cols = torch.arange(width, device=device, dtype=uv.dtype).view(1, 1, width)
    # [B,R,W]：每个环点覆盖的列范围
    near = (xs.unsqueeze(-1) - cols).abs() <= float(window_px)
    cand = torch.where(near, ys.unsqueeze(-1),
                       torch.full_like(near, -1e9, dtype=uv.dtype))
    bnd = cand.max(dim=1).values                            # [B,W]
    has = bnd > -1e8
    # 颈环投影范围之外（两侧）没有"网格边缘"：退回环的**最高行号**，
    # 保留头/发两侧，同时排除低于该行的肩/衣服。退回最低行号会留下
    # 白肩带；退回 -inf 会把转头时的侧脸一起切掉。
    fallback = ys.min(dim=1).values
    bnd = torch.where(has, bnd, fallback[:, None])
    if float(center_frac) >= 0.999 and float(center_feather_px) <= 0:
        out = bnd + float(offset_px)
    else:
        # 只给“颈环投影中心带”应用 offset；两侧脸/头发保持原边界，
        # 避免大角度转头时把侧脸/下巴一起抬掉。
        cx = xs.mean(dim=1)                         # [B]
        rw = (xs.max(dim=1).values - xs.min(dim=1).values).clamp_min(1.0)
        half = 0.5 * float(center_frac) * rw         # [B]
        dist = (cols - cx[:, None, None]).abs()      # [B,1,W]
        fw = float(center_feather_px)
        if fw > 0:
            lat = ((half[:, None, None] + fw - dist) / fw).clamp(0, 1)
        else:
            lat = (dist <= half[:, None, None]).to(uv.dtype)
        out = bnd + float(offset_px) * lat[:, 0]
    if return_outside:
        return out, ~has
    return out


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
                 opacity_cap=0.0, cap_height=0.06, fade=True) -> None:
        super().__init__()
        self.avatar = avatar
        self.register_buffer("neck_ring", torch.as_tensor(neck_ring, dtype=torch.long))
        self.margin = float(margin); self.band = max(float(band), 1e-4)
        self.radius = float(radius)
        self.scale_cap = float(scale_cap)
        self.opacity_cap = float(opacity_cap)
        self.cap_height = float(cap_height)
        self.fade = bool(fade)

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
        if self.fade:
            op = torch.where(near[..., None], gs.opacity * w[..., None],
                             gs.opacity)
        else:
            op = gs.opacity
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
