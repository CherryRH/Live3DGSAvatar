"""按参数域拆分的几何正则：UV 邻域平滑 + 未观测颜色先验/扩散。

配置把它们放在 `regularization.shared` 和各参数域下：

- `shared`：`loss_start` / `neighbors` / `skin_offset_mm` / `visibility_frames`；
  `color_sigma` 是邻域权重（所有邻域平滑项共用），不是参数本身。
- `position`：偏移平滑（总/法向/切向）、位置基平滑与未观测位置扩散；
- `rotation`：法向平滑/对齐与旋转基平滑；
- `scale`：尺度平滑、软上限与未观测 log-scale 扩散；
- `opacity`：未观测 opacity(logit) 扩散；
- `color`：全局 RGB 邻域平滑与 unseen mean；`post_step` 是原地扩散，无梯度；
- `basis`：opacity 加权的残差能量（位置/旋转/颜色基；位置按尺度归一化）。

只有各参数域 `.loss.*` 项进入 autograd；
硬边界在 `param_mask` 的 `constraint` 投影里，`uv_diffuse` 在 render 前
原地更新。`color_smooth` / `unseen_color` 的预测侧不再 detach。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..core.avatar import SH_C0, sh0_to_rgb
from ..core.types import Mesh

__all__ = ["GeometrySpec", "GeometryRegularizer", "split_offset"]


def split_offset(offset: torch.Tensor,
                 normals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """把世界空间偏移拆成面法向/切向分量。

    Args:
        offset: `[B, N, 3]`，高斯相对绑定面锚点的世界空间偏移。
        normals: `[B, N, 3]`，每个高斯绑定面的单位法线。
    """
    normal = (offset * normals).sum(dim=-1, keepdim=True) * normals
    return normal, offset - normal


def face_normals(mesh: Mesh) -> torch.Tensor:
    """`[B,F,3]` 三角形面法线（未归一化）。"""
    tri = mesh.verts[:, mesh.faces]
    return torch.cross(tri[:, :, 1] - tri[:, :, 0],
                       tri[:, :, 2] - tri[:, :, 0], dim=-1)


def _quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """WXYZ 单位四元数 → `[...,3,3]` 旋转矩阵。"""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(dim=-1)
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    return torch.stack([
        torch.stack([ww + xx - yy - zz, 2 * (xy - wz), 2 * (xz + wy)], -1),
        torch.stack([2 * (xy + wz), ww - xx + yy - zz, 2 * (yz - wx)], -1),
        torch.stack([2 * (xz - wy), 2 * (yz + wx), ww - xx - yy + zz], -1),
    ], dim=-2)


def _pair_mean(value: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """对最后一维取平均后，再按 `[B,P]` 权重求加权均值。"""
    v = value.reshape(value.shape[0], value.shape[1], -1).mean(-1)
    return (v * weights).sum() / weights.sum().clamp_min(1.0)


def _pair_mean_k(value: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """`[K,P]` 先在基轴取平均，再按 `[B,P]` 权重求均值。"""
    v = value.mean(dim=0)
    return (v[None, :] * weights).sum() / weights.sum().clamp_min(1.0)


@dataclass
class _UVFrame:
    """一次前向共享的 UV 邻接图与局部几何量（只读）。"""

    i: torch.Tensor
    j: torch.Tensor
    pw: torch.Tensor
    near: torch.Tensor
    offset: torch.Tensor
    fn: torch.Tensor
    axis: torch.Tensor
    scale: torch.Tensor
    tangent_max: torch.Tensor


@dataclass(frozen=True)
class GeometrySpec:
    enabled: bool = False
    neighbors: int = 4
    # 近表面/皮肤门限（毫米）；0 = 不做门限。
    skin_offset_mm: float = 0.0
    # 颜色引导的邻域权重尺度；0 = 不做颜色加权。
    color_sigma: float = 0.0
    # 全局 RGB 邻域平滑；不再限制在 unseen pair。
    color_smooth: float = 0.0
    # 未观测颜色拉向已观测均值；与 uv_diffuse 二选一。
    unseen_color: float = 0.0
    # 显式 UV 颜色扩散强度（1=每次完全取邻域平均）；0=关闭。
    uv_diffuse: float = 0.0
    # 未观测区域扩散：位置/尺度/不透明度（残差基不扩散）。
    uv_diffuse_position: float = 0.0
    uv_diffuse_scale: float = 0.0
    uv_diffuse_opacity: float = 0.0
    uv_diffuse_every: int = 500
    uv_diffuse_steps: int = 32
    uv_diffuse_start: int = 1000
    # 同时扩散 pose 颜色残差 color_b；当前默认只扩散 base，残差保留。
    uv_diffuse_residual: bool = False
    # 可见性统计帧数；24 会误判部分可见 texel。
    visibility_frames: int = 96
    offset_smooth: float = 0.0
    offset_smooth_normal: float = 0.0
    offset_smooth_tangent: float = 0.0
    normal_smooth: float = 0.0
    scale_smooth: float = 0.0
    basis_offset_smooth: float = 0.0
    basis_rotation_smooth: float = 0.0
    normal_align: float = 0.0
    scale_soft: float = 0.0
    scale_soft_mm: float = 4.0
    # 基残差能量：按 opacity 加权，位置除以尺度；颜色基默认同样受罚。
    basis_energy: float = 0.0
    basis_energy_rotation: float = 0.1
    basis_energy_color: float = 1.0
    start: int = 0

    @property
    def needs_seen(self) -> bool:
        """是否需要训练前统计的可见性集合（unseen 先验/扩散）。"""
        return any(v > 0 for v in (
            self.unseen_color, self.uv_diffuse, self.uv_diffuse_position,
            self.uv_diffuse_scale, self.uv_diffuse_opacity))

    @property
    def active(self) -> bool:
        return bool(self.enabled) and any(v > 0 for v in (
            self.color_smooth, self.unseen_color, self.uv_diffuse,
            self.uv_diffuse_position, self.uv_diffuse_scale,
            self.uv_diffuse_opacity,
            self.offset_smooth, self.offset_smooth_normal,
            self.offset_smooth_tangent, self.normal_smooth, self.scale_smooth,
            self.basis_offset_smooth, self.basis_rotation_smooth,
            self.normal_align, self.scale_soft, self.basis_energy))

    def describe(self) -> str:
        parts = [f"UV/{self.neighbors}nn"]
        if self.skin_offset_mm > 0:
            parts.append(f"skin<={self.skin_offset_mm:g}mm")
        if self.color_sigma > 0:
            parts.append(f"color_sigma={self.color_sigma:g}")
        if self.uv_diffuse > 0:
            parts.append(f"uv_diffuse={self.uv_diffuse:g}")
            parts.append(f"uv_residual={int(self.uv_diffuse_residual)}")
            parts.append(f"vis={self.visibility_frames}")
        for name in ("uv_diffuse_position", "uv_diffuse_scale",
                     "uv_diffuse_opacity"):
            value = float(getattr(self, name))
            if value > 0:
                parts.append(f"{name}={value:g}")
        for name in ("color_smooth", "unseen_color", "offset_smooth",
                     "offset_smooth_normal", "offset_smooth_tangent",
                     "normal_smooth", "scale_smooth", "basis_offset_smooth",
                     "basis_rotation_smooth", "normal_align", "scale_soft",
                     "basis_energy"):
            value = float(getattr(self, name))
            if value > 0:
                parts.append(f"{name}={value:g}")
        return " ".join(parts)

    @classmethod
    def from_config(cls, cfg) -> "GeometrySpec":
        """只从 `train.pipeline.geometry` 读；参数源是 YAML，不是 CLI。"""
        block = cfg.get("train.pipeline.geometry", {}) or {}
        values = dict(
            enabled=bool(block.get("enabled", False)),
            neighbors=int(block.get("neighbors", 4)),
            skin_offset_mm=float(block.get("skin_offset_mm", 0.0)),
            color_sigma=float(block.get("color_sigma", 0.0)),
            color_smooth=float(block.get("color_smooth", 0.0)),
            unseen_color=float(block.get("unseen_color", 0.0)),
            uv_diffuse=float(block.get("uv_diffuse", 0.0)),
            uv_diffuse_position=float(block.get("uv_diffuse_position", 0.0)),
            uv_diffuse_scale=float(block.get("uv_diffuse_scale", 0.0)),
            uv_diffuse_opacity=float(block.get("uv_diffuse_opacity", 0.0)),
            uv_diffuse_every=int(block.get("uv_diffuse_every", 500)),
            uv_diffuse_steps=int(block.get("uv_diffuse_steps", 32)),
            uv_diffuse_start=int(block.get("uv_diffuse_start", 1000)),
            uv_diffuse_residual=bool(block.get("uv_diffuse_residual", False)),
            visibility_frames=int(block.get("visibility_frames", 96)),
            offset_smooth=float(block.get("offset_smooth", 0.0)),
            offset_smooth_normal=float(block.get("offset_smooth_normal", 0.0)),
            offset_smooth_tangent=float(block.get("offset_smooth_tangent", 0.0)),
            normal_smooth=float(block.get("normal_smooth", 0.0)),
            scale_smooth=float(block.get("scale_smooth", 0.0)),
            basis_offset_smooth=float(block.get("basis_offset_smooth", 0.0)),
            basis_rotation_smooth=float(block.get("basis_rotation_smooth", 0.0)),
            normal_align=float(block.get("normal_align", 0.0)),
            scale_soft=float(block.get("scale_soft", 0.0)),
            scale_soft_mm=float(block.get("scale_soft_mm", 4.0)),
            basis_energy=float(block.get("basis_energy", 0.0)),
            basis_energy_rotation=float(block.get("basis_energy_rotation", 0.1)),
            basis_energy_color=float(block.get("basis_energy_color", 1.0)),
            start=int(block.get("start", 0)),
        )
        # 显式 `enabled` 优先：rgb 实例用 geometry.enabled=false 关掉正则，
        # 不能被模板里残留的权重反推回 true（评审 2.2）。
        explicit = "enabled" in block
        if not explicit and any(values[n] > 0 for n in (
                "color_smooth", "unseen_color", "uv_diffuse",
                "uv_diffuse_position", "uv_diffuse_scale",
                "uv_diffuse_opacity", "offset_smooth", "offset_smooth_normal",
                "offset_smooth_tangent", "normal_smooth", "scale_smooth",
                "basis_offset_smooth", "basis_rotation_smooth",
                "normal_align", "scale_soft", "basis_energy")):
            values["enabled"] = True
        return cls(**values)


def _uv_coords(avatar, uvs: torch.Tensor,
               uv_faces: torch.Tensor) -> torch.Tensor:
    """每个高斯在 UV 图上的坐标 `[N,2]`（由绑定面重心插值）。"""
    fid = avatar.binding_face_id.long()
    bary = avatar.binding_face_bary.to(uvs.dtype)
    tri = uvs[uv_faces[fid]]                     # [N,3,2]
    return (tri * bary[..., None]).sum(dim=1)


class GeometryRegularizer:
    """在 UV 邻接图上计算软几何正则；不依赖光栅化。"""

    def __init__(self, spec: GeometrySpec, avatar, uvs: torch.Tensor,
                 uv_faces: torch.Tensor, seen: torch.Tensor | None = None,
                 rows: torch.Tensor | None = None) -> None:
        self.spec = spec
        self.seen = None if seen is None else seen.detach().cpu().bool()
        #: 只正则这些行（例如 unified 的静态躯干）。None = 全部。
        self.rows = None if rows is None else rows.detach().cpu().bool()
        self.uvs = uvs.detach().clone()
        self.uv_faces = uv_faces.detach().clone()
        self._pairs: torch.Tensor | None = None
        self._nbr_idx: torch.Tensor | None = None
        self._nbr_w: torch.Tensor | None = None
        self._reachable: torch.Tensor | None = None
        self._n = -1
        self.diffuse_calls = 0
        self.diffuse_texels = 0
        self._rebuild(avatar)

    def _rebuild(self, avatar) -> None:
        uv = _uv_coords(avatar, self.uvs, self.uv_faces).cpu().numpy()
        n = uv.shape[0]
        kq = min(int(self.spec.neighbors) + 1, n)
        from scipy.spatial import cKDTree
        tree = cKDTree(uv)
        dist, idx = tree.query(uv, k=kq)
        dist = np.asarray(dist, np.float64).reshape(n, kq)
        idx = np.asarray(idx, np.int64).reshape(n, kq)
        # 去掉第一列（通常是自身）；重复 UV 时按无向边去重，不写自环。
        nbr_idx = idx[:, 1:]
        nbr_dist = dist[:, 1:]
        if nbr_idx.shape[1] == 0:
            self._nbr_idx = torch.zeros(n, 0, dtype=torch.long)
            self._nbr_w = torch.zeros(n, 0)
        else:
            w = 1.0 / np.maximum(nbr_dist, 1e-6)
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            self._nbr_idx = torch.from_numpy(nbr_idx.copy())
            self._nbr_w = torch.from_numpy(w.copy())
        pairs = set()
        for j in range(nbr_idx.shape[1]):
            for i in range(n):
                a, b = int(i), int(nbr_idx[i, j])
                if a == b:
                    continue
                pairs.add((a, b) if a < b else (b, a))
        self._pairs = (torch.tensor(sorted(pairs), dtype=torch.long)
                       if pairs else torch.zeros(0, 2, dtype=torch.long))
        # 只更新与已观测集连通的未观测分量；孤立分量没有边界颜色可扩散。
        if self.seen is None or self.seen.numel() != n or self._pairs.numel() == 0:
            self._reachable = None
        else:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            a = self._pairs[:, 0].numpy()
            b = self._pairs[:, 1].numpy()
            adj = coo_matrix((np.ones(a.shape[0] * 2, np.int8),
                              (np.concatenate([a, b]), np.concatenate([b, a]))),
                             shape=(n, n))
            _, labels = connected_components(adj, directed=False)
            seen_labels = np.unique(labels[self.seen.numpy()])
            self._reachable = torch.from_numpy(
                np.isin(labels, seen_labels).copy())
        self._n = n

    def _ensure(self, avatar) -> None:
        n = int(avatar.num_gaussians)
        if n != self._n:
            self._rebuild(avatar)
        if self.rows is not None and int(self.rows.numel()) != n:
            # densify/prune 改行数后旧行掩码失效；不要静默正则错行。
            raise ValueError(
                f"GeometryRegularizer.rows 长度 {int(self.rows.numel())} 与"
                f"高斯数 {n} 不一致（加密/剪枝后需要重建）")

    @torch.no_grad()
    def maybe_diffuse(self, avatar, iteration: int) -> int:
        """把已观测边界沿 UV 图扩散到未观测 texel（原地更新，不进梯度）。

        从 ``uv_diffuse_start`` 起每 ``uv_diffuse_every`` 步做
        ``uv_diffuse_steps`` 轮邻域平均；已观测 texel 固定不动。
        可扩散 base 颜色、位置、尺度、不透明度；基残差默认不扩散。
        位置/尺度/不透明度是参数变换，不改变 ``seen`` 的定义。
        返回本次更新的 texel 数。
        """
        spec = self.spec
        strengths = {
            "color": float(spec.uv_diffuse),
            "position": float(spec.uv_diffuse_position),
            "scale": float(spec.uv_diffuse_scale),
            "opacity": float(spec.uv_diffuse_opacity),
        }
        if not spec.active or not any(v > 0 for v in strengths.values()):
            return 0
        iteration = int(iteration)
        start = int(spec.uv_diffuse_start)
        if iteration < start:
            return 0
        if (iteration - start) % max(1, int(spec.uv_diffuse_every)) != 0:
            return 0
        self._ensure(avatar)
        if (self.seen is None
                or self.seen.numel() != int(avatar.num_gaussians)
                or self._nbr_idx is None
                or self._nbr_idx.shape[1] == 0):
            # densify/prune 后旧 seen 不再对应新行：没有新统计就不扩散。
            return 0
        device = avatar.color.device
        seen = self.seen.to(device)
        update = ~seen
        if self.rows is not None:
            update = update & self.rows.to(device)
        if self._reachable is not None:
            update = update & self._reachable.to(device)
        n_update = int(update.sum())
        if n_update == 0:
            return 0

        nbr_idx = self._nbr_idx.to(device)
        nbr_w = self._nbr_w.to(device=device, dtype=avatar.color.dtype)
        wsum = nbr_w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        n_steps = max(1, int(spec.uv_diffuse_steps))

        def smooth(x: torch.Tensor, strength: float, *,
                   residual: bool) -> torch.Tensor:
            s = min(max(float(strength), 0.0), 1.0)
            if s <= 0:
                return x
            if residual:
                w = nbr_w[None, :, :, None]                 # [1,N,k,1]
                ws = wsum[None, :, :]                       # [1,N,1]
                for _ in range(n_steps):
                    avg = (x[:, nbr_idx] * w).sum(dim=2) / ws
                    new = (1.0 - s) * x + s * avg
                    x = torch.where(update[None, :, None], new, x)
            else:
                for _ in range(n_steps):
                    avg = (x[nbr_idx] * nbr_w[..., None]).sum(dim=1) / wsum
                    new = (1.0 - s) * x + s * avg
                    x = torch.where(update[:, None], new, x)
            return x

        def diffuse_base(value: torch.Tensor, strength: float) -> None:
            if strength <= 0:
                return
            x = value.detach().clone()
            value.data.copy_(smooth(x, strength, residual=False))

        # 位置/尺度/不透明度：原地扩散到与已观测集连通的未观测行。
        if strengths["position"] > 0:
            diffuse_base(avatar.xyz, strengths["position"])
        if strengths["scale"] > 0:
            diffuse_base(avatar.scaling, strengths["scale"])
        if strengths["opacity"] > 0:
            x = avatar.opacity.detach().clone()
            avatar.opacity.data.copy_(
                smooth(x, strengths["opacity"], residual=False))

        color = avatar.color[:, 0, :].detach().clone()
        avatar.color[:, 0, :].copy_(
            smooth(color, strengths["color"], residual=False))
        color_b = getattr(avatar, "color_b", None)
        if (spec.uv_diffuse_residual and strengths["color"] > 0
                and color_b is not None
                and color_b.numel() > 0):
            cb = smooth(color_b[:, :, 0, :].detach().clone(),
                        strengths["color"], residual=True)
            color_b.data[:, :, 0, :].copy_(cb)
        self.diffuse_calls += 1
        self.diffuse_texels += n_update
        return n_update

    def __call__(self, avatar, mesh: Mesh, weight, iteration: int):
        if not self.spec.active or int(iteration) < int(self.spec.start):
            return None
        self._ensure(avatar)
        if self._pairs is None or self._pairs.numel() == 0:
            return None

        gs = avatar.deform(mesh, weight)
        if gs.space != "world":
            raise ValueError("GeometryRegularizer 需要世界空间高斯")
        device = gs.xyz.device
        pair = self._pairs.to(device)
        if self.rows is not None:
            keep = self.rows.to(device)
            if int(keep.numel()) != int(avatar.num_gaussians):
                raise ValueError(
                    f"GeometryRegularizer.rows 长度 {int(keep.numel())} 与"
                    f"高斯数 {int(avatar.num_gaussians)} 不一致")
            pair = pair[keep[pair[:, 0]] & keep[pair[:, 1]]]
        if pair.numel() == 0:
            return None
        i, j = pair[:, 0], pair[:, 1]

        fid = avatar.binding_face_id.to(device)
        tri = mesh.verts[:, mesh.faces[fid]]                  # [B,N,3,3]
        bary = avatar.binding_face_bary.to(device=device, dtype=tri.dtype)
        anchor = (tri * bary[None, :, :, None]).sum(dim=-2)   # [B,N,3]
        offset = gs.xyz - anchor                              # [B,N,3]

        fn = F.normalize(face_normals(mesh), dim=-1)[:, fid]  # [B,N,3]
        rot = _quat_to_matrix(gs.rotation)                    # [B,N,3,3]
        scale = gs.scaling.clamp_min(1e-12)
        axis_idx = scale.argmin(dim=-1)
        onehot = F.one_hot(axis_idx, 3).to(scale.dtype)
        axis = (rot * onehot[..., None, :]).sum(-1)           # [B,N,3]
        tangent = torch.where(onehot.bool(),
                              torch.full_like(scale, -1.0), scale)
        tangent_max = tangent.max(dim=-1).values              # [B,N]

        if self.spec.skin_offset_mm > 0:
            near = (offset.norm(dim=-1) * 1000.0
                    <= float(self.spec.skin_offset_mm))
        else:
            near = torch.ones_like(offset[:, :, 0], dtype=torch.bool)
        if self.rows is not None:
            near = near & self.rows.to(device)[None, :]
        pair_near = near[:, i] & near[:, j]                   # [B,P]

        color = avatar.color.detach()[:, 0, :] * SH_C0 + 0.5
        if float(self.spec.color_sigma) > 0:
            cdiff = (color[i] - color[j]).abs().mean(dim=-1)
            cw = torch.exp(-(cdiff / float(self.spec.color_sigma)).pow(2))
        else:
            cw = torch.ones(pair.shape[0], dtype=offset.dtype, device=device)
        pw = pair_near.to(offset.dtype) * cw[None, :]         # [B,P]

        frame = _UVFrame(i=i, j=j, pw=pw, near=near, offset=offset, fn=fn,
                         axis=axis, scale=scale, tangent_max=tangent_max)
        parts: dict[str, torch.Tensor] = {}
        parts.update(self._color_parts(avatar, frame, device))
        parts.update(self._position_parts(frame))
        parts.update(self._rotation_parts(frame))
        parts.update(self._scale_parts(frame))
        parts.update(self._basis_parts(avatar, frame))

        total = gs.xyz.new_zeros(())
        for name, value in parts.items():
            total = total + float(getattr(self.spec, name)) * value
        if not parts:
            return None
        return total, {k: float(v.detach()) for k, v in parts.items()}

    # --------------------------------------------------- 参数域分块 --

    def _color_parts(self, avatar, frame: _UVFrame, device) -> dict[str, torch.Tensor]:
        """颜色域：全局 RGB 邻域平滑；预测侧保梯度；`color_sigma` 权重为固定值。"""
        parts: dict[str, torch.Tensor] = {}
        if self.spec.color_smooth > 0:
            # 平滑所有邻域对，不再只限制在 unseen 边界；RGB 便于按颜色看权重。
            col = sh0_to_rgb(avatar.color[:, 0, :])
            d = (col[frame.i] - col[frame.j]).pow(2).mean(dim=-1)
            parts["color_smooth"] = _pair_mean(d[None], frame.pw)
        if (self.spec.unseen_color > 0 and self.seen is not None
                and self.seen.numel() == int(avatar.num_gaussians)):
            seen = self.seen.to(device)
            # 不 clamp：饱和色处 clamp 的导数为 0，会让“参与梯度”名不副实。
            col = sh0_to_rgb(avatar.color[:, 0, :])
            if bool(seen.any()) and bool((~seen).any()):
                # 已观测均值作为稳定参照；梯度只更新未观测颜色。
                target = col.detach()[seen].mean(dim=0)
                parts["unseen_color"] = (col[~seen] - target).pow(2).mean()
            else:
                parts["unseen_color"] = col.new_zeros(())
        return parts

    def _position_parts(self, frame: _UVFrame) -> dict[str, torch.Tensor]:
        parts: dict[str, torch.Tensor] = {}
        i, j = frame.i, frame.j
        offset, fn = frame.offset, frame.fn
        if self.spec.offset_smooth > 0:
            d = (offset[:, i] - offset[:, j]) * 1000.0        # mm
            parts["offset_smooth"] = _pair_mean(d.pow(2).sum(-1), frame.pw)
        if (self.spec.offset_smooth_normal > 0
                or self.spec.offset_smooth_tangent > 0):
            nvec, tvec = split_offset(offset, fn)
            if self.spec.offset_smooth_normal > 0:
                d = (nvec[:, i] - nvec[:, j]) * 1000.0
                parts["offset_smooth_normal"] = _pair_mean(
                    d.pow(2).sum(-1), frame.pw)
            if self.spec.offset_smooth_tangent > 0:
                d = (tvec[:, i] - tvec[:, j]) * 1000.0
                parts["offset_smooth_tangent"] = _pair_mean(
                    d.pow(2).sum(-1), frame.pw)
        return parts

    def _rotation_parts(self, frame: _UVFrame) -> dict[str, torch.Tensor]:
        parts: dict[str, torch.Tensor] = {}
        i, j = frame.i, frame.j
        if self.spec.normal_smooth > 0:
            dots = (frame.axis[:, i] * frame.axis[:, j]).sum(-1).abs().clamp(max=1.0)
            parts["normal_smooth"] = _pair_mean(1.0 - dots, frame.pw)
        if self.spec.normal_align > 0:
            cos = (frame.axis * frame.fn).sum(-1).abs().clamp(max=1.0)
            w = frame.near.to(frame.offset.dtype)
            parts["normal_align"] = ((1.0 - cos) * w).sum() / w.sum().clamp_min(1.0)
        return parts

    def _scale_parts(self, frame: _UVFrame) -> dict[str, torch.Tensor]:
        parts: dict[str, torch.Tensor] = {}
        i, j = frame.i, frame.j
        if self.spec.scale_smooth > 0:
            ls = torch.log(frame.scale)
            d = ls[:, i] - ls[:, j]
            parts["scale_smooth"] = _pair_mean(d.pow(2), frame.pw)
        if self.spec.scale_soft > 0:
            over = torch.relu(
                frame.tangent_max * 1000.0 - float(self.spec.scale_soft_mm))
            w = frame.near.to(frame.offset.dtype)
            parts["scale_soft"] = (over.pow(2) * w).sum() / w.sum().clamp_min(1.0)
        return parts

    def _basis_parts(self, avatar, frame: _UVFrame) -> dict[str, torch.Tensor]:
        parts: dict[str, torch.Tensor] = {}
        i, j = frame.i, frame.j
        if self.spec.basis_offset_smooth > 0:
            b = avatar.xyz_b[:, i] - avatar.xyz_b[:, j]       # [K,P,3]
            d = (b * 1000.0).pow(2).sum(-1)                   # [K,P]
            parts["basis_offset_smooth"] = _pair_mean_k(d, frame.pw)
        if self.spec.basis_rotation_smooth > 0:
            b = avatar.rotation_b[:, i] - avatar.rotation_b[:, j]
            d = b.pow(2).sum(-1)
            parts["basis_rotation_smooth"] = _pair_mean_k(d, frame.pw)
        if self.spec.basis_energy > 0:
            # 残差能量：按 opacity 加权；位置除以该行尺度（无量纲），颜色基也受罚。
            if self.rows is not None:
                keep = self.rows.to(avatar.xyz_b.device).bool()
            else:
                keep = torch.ones(int(avatar.num_gaussians),
                                  dtype=torch.bool, device=avatar.xyz_b.device)
            op = torch.sigmoid(avatar.opacity[keep, 0].detach()).clamp_min(1e-6)
            w = op / op.sum()
            scale_mm = torch.exp(avatar.scaling[keep].detach()).max(
                dim=-1).values.clamp_min(1e-6) * 1000.0
            xb = avatar.xyz_b[:, keep] * 1000.0
            e_xyz = (xb.pow(2).sum(-1) / scale_mm.pow(2).unsqueeze(0)).mean(0)
            rb = avatar.rotation_b[:, keep]
            e_rot = rb.pow(2).sum(-1).mean(0)
            cb = avatar.color_b[:, keep]
            e_color = cb.pow(2).mean(-1).mean(-1).mean(0)
            parts["basis_energy"] = (
                e_xyz + float(self.spec.basis_energy_rotation) * e_rot
                + float(self.spec.basis_energy_color) * e_color).mul(w).sum()
        return parts
