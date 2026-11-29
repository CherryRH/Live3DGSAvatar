"""头 + 肩/胸的**焊接网格**：共享颈根环顶点，一套拓扑。

为什么不是两张网格拼起来：FLAME 的颈根环和躯干顶环是两条开放边，高斯在
交界处必然外溢；无论怎么给两层分权重，交界处都存在几何缝/alpha 洞
（见 `docs` 之外的实验记录）。焊接把两条边合成一条：躯干面直接引用 FLAME
颈根环的顶点，没有第二套边界。

资产（`data/shoulder_mesh/`，与 `data/FLAME2023/` 独立）：

    flame2023_welded.npz   verts/faces/uvs/uv_faces + 环信息
    meta.json              人类可读的计数/参数

逐帧构建：
1. 头/牙齿顶点直接取数据集（`render_inputs.npz` 的 mesh，5083）；
2. 躯干 canonical 顶点只做**身体平移**（`translate`，不带头部旋转）；
3. 把头环相对平移后的残差按圈数衰减加到躯干各圈；ring0 顶点本身就是头环
   顶点 → 交界处逐位重合，没有缝；ring1 跟随头环，往下逐渐回到 body 平移；
4. 返回 `[V_head + V_torso_new, 3]`，面表前 `n_head_faces` 是头/牙齿，后面是
   引用头环顶点的躯干面。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class WeldedMesh:
    verts: torch.Tensor       # [V,3] canonical（base 帧）
    faces: torch.Tensor       # [F,3]
    uvs: torch.Tensor         # [U,2]
    uv_faces: torch.Tensor    # [F,3]
    head_ring: list[int]      # FLAME 头网格里的颈根环下标（有序）
    n_head: int               # 头/牙齿顶点数（5083）
    torso_ring_count: int     # 每圈顶点数（30）
    torso_rings: int          # 躯干圈数（20）
    band_rings: int           # 颈根校正往下衰减的圈数
    meta: dict
    #: 每顶点 body 权重（0=跟 head ring，1=只跟 body 平移）。
    #: `None` 时退回按圈衰减的旧行为（兼容 flame2023_welded.npz）。
    body_weight: torch.Tensor | None = None

    def to(self, device) -> "WeldedMesh":
        return WeldedMesh(verts=self.verts.to(device), faces=self.faces.to(device),
                          uvs=self.uvs.to(device), uv_faces=self.uv_faces.to(device),
                          head_ring=self.head_ring, n_head=self.n_head,
                          torso_ring_count=self.torso_ring_count,
                          torso_rings=self.torso_rings,
                          band_rings=self.band_rings, meta=self.meta,
                          body_weight=None if self.body_weight is None
                          else self.body_weight.to(device))

    def build_frame(self, head_verts: torch.Tensor) -> torch.Tensor:
        """头/牙齿当前帧顶点 `[V_head,3]` 或 `[B,V_head,3]` → 焊接网格。

        头环顶点在返回张量里就是 `head_verts[head_ring]`（**逐位相同**），
        躯干面引用这些下标，所以交界处没有重复顶点、没有缝。
        """
        single = head_verts.ndim == 2
        src = head_verts[None] if single else head_verts
        if src.shape[1] < int(self.n_head):
            raise ValueError(
                f"头顶点数 {src.shape[1]} 少于焊接资产要求的 {self.n_head}")
        device = src.device
        dtype = src.dtype
        ring = torch.as_tensor(self.head_ring, device=device)
        cur_ring = src[:, ring].to(torch.float64)             # [B,R,3]
        can_ring = self.verts[ring].to(device=device, dtype=torch.float64)
        can_torso = self.verts[self.n_head:].to(device=device,
                                               dtype=torch.float64)
        if self.body_weight is not None:
            # FLAME 扩展资产：逐顶点权重在 head ring 刚体与 body 平移之间插值。
            # ring0 权重 0（逐位等于头环），ring1/2 快速滚降到 1（body）。
            from ..core.deform.rigid import kabsch_batch

            R, t_head = kabsch_batch(can_ring, cur_ring)     # [B,3,3],[B,3]
            t_body = cur_ring.mean(1) - can_ring.mean(0)     # [B,3]
            head_v = (torch.einsum("bij,vj->bvi", R, can_torso)
                      + t_head[:, None, :])
            body_v = can_torso[None] + t_body[:, None, :]
            bw = self.body_weight[self.n_head:].to(device=device,
                                                   dtype=torch.float64)
            torso = (1.0 - bw)[None, :, None] * head_v \
                + bw[None, :, None] * body_v
        else:
            # 旧 welded 资产：按圈衰减（兼容）
            t = cur_ring.mean(1) - can_ring.mean(0)
            torso = can_torso[None] + t[:, None, :]
            ring_t = can_ring[None] + t[:, None, :]
            corr = cur_ring - ring_t
            n = int(self.torso_ring_count)
            band = max(1, int(self.band_rings))
            for k in range(1, int(self.torso_rings) + 1):
                u = min(1.0, max(0.0, (k - 1) / max(1, band - 1)))
                w = 1.0 - (u * u * (3.0 - 2.0 * u))
                if w <= 0:
                    continue
                sl = slice((k - 1) * n, k * n)
                torso[:, sl] = torso[:, sl] + w * corr
        out = torch.cat([src.to(torch.float64), torso], dim=1).to(dtype)
        return out[0] if single else out

    @property
    def num_verts(self) -> int:
        return int(self.verts.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.faces.shape[0])


def load(path: Path) -> WeldedMesh:
    """读 `.npz`（旧 welded）或 `.pkl`（FLAME2023 扩展资产）。"""
    path = Path(path)
    if path.suffix == ".pkl":
        import pickle

        with path.open("rb") as f:
            data = pickle.load(f)
        head_ring = [int(i) for i in np.asarray(data["head_ring"]).reshape(-1)]
        meta = dict(data.get("meta", {}))
        bw = data.get("body_weight")
        return WeldedMesh(
            verts=torch.from_numpy(np.asarray(data["verts"])).float(),
            faces=torch.from_numpy(np.asarray(data["faces"])).long(),
            uvs=torch.from_numpy(np.asarray(data["uvs"])).float(),
            uv_faces=torch.from_numpy(np.asarray(data["uv_faces"])).long(),
            head_ring=head_ring, n_head=int(data["n_head"]),
            torso_ring_count=int(data["torso_ring_count"]),
            torso_rings=int(data["torso_rings"]),
            band_rings=int(data.get("band_rings", 1)), meta=meta,
            body_weight=(torch.from_numpy(np.asarray(bw)).float()
                         if bw is not None else None))
    with np.load(path) as z:
        verts = torch.from_numpy(z["verts"].copy()).float()
        faces = torch.from_numpy(z["faces"].copy()).long()
        uvs = torch.from_numpy(z["uvs"].copy()).float()
        uv_faces = torch.from_numpy(z["uv_faces"].copy()).long()
        head_ring = [int(i) for i in z["head_ring"]]
        n_head = int(z["n_head"])
        n_ring = int(z["torso_ring_count"])
        rings = int(z["torso_rings"])
        band = int(z["band_rings"])
    meta_path = path.with_name("meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return WeldedMesh(verts=verts, faces=faces, uvs=uvs, uv_faces=uv_faces,
                      head_ring=head_ring, n_head=n_head,
                      torso_ring_count=n_ring, torso_rings=rings,
                      band_rings=band, meta=meta)


def default_asset_path(data_root: Path | str) -> Path:
    return Path(data_root) / "shoulder_mesh" / "flame2023_welded.npz"


class WeldedAvatar:
    """焊接模型推理包装：`deform` 后按绑定域把 head-bound 高斯在颈线以下关掉。

    为什么需要：训练时 `train.py` 用了同一套域切分（torso 接管衣服）；推理
    （eval/GUI）如果直接渲染未切分的模型，头域高斯仍会在衣服上、且跟着头动。
    切只改 opacity，不改几何；网格本身是连续的，所以不会产生两层之间的缝。
    """

    def __init__(self, avatar, welded: "WeldedMesh", *,
                 head_cut_margin: float = 0.02,
                 head_band: float = 0.03,
                 body_color_kb: int = 0,
                 body_slice: tuple[int, int] = (126, 129),
                 head_cut: bool = True) -> None:
        self.avatar = avatar
        self.welded = welded
        self.head_cut_margin = float(head_cut_margin)
        self.head_band = max(1e-6, float(head_band))
        self.body_color_kb = int(body_color_kb)
        self.body_slice = (int(body_slice[0]), int(body_slice[1]))
        self.head_cut = bool(head_cut)
        n_head_faces = int(welded.meta.get("n_head_faces", 0))
        self.head_bound = (avatar.binding_face_id < n_head_faces)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "avatar"), name)

    def deform(self, mesh, weight):
        import torch

        from ..core.types import GaussianSet

        gs = self.avatar.deform(mesh, weight)
        if self.body_color_kb > 0:
            coeff = (weight[:, self.body_slice[0]:self.body_slice[1]]
                     if weight is not None else None)
            if coeff is None:
                coeff = torch.zeros(gs.color.shape[0], self.body_color_kb,
                                    device=gs.color.device)
            basis = self.avatar.color_b[:self.body_color_kb][
                :, ~self.head_bound].reshape(self.body_color_kb, -1, 1, 3)
            delta = torch.einsum("bk,knmc->bnmc", coeff, basis)
            color = gs.color.clone()
            color[:, ~self.head_bound] = (self.avatar.color[~self.head_bound]
                                          + delta)
            gs = GaussianSet(xyz=gs.xyz, rotation=gs.rotation,
                             scaling=gs.scaling, opacity=gs.opacity,
                             color=color, space=gs.space)
        if not self.head_cut:
            return gs
        ring = torch.as_tensor(self.welded.head_ring, device=gs.xyz.device)
        neck_y = mesh.verts[:, ring].mean(1)[:, 1]
        x = ((gs.xyz[..., 1] - (neck_y[:, None] - self.head_cut_margin))
             / self.head_band).clamp(0, 1)
        w = x * x * (3.0 - 2.0 * x)
        opacity = torch.where(self.head_bound[None, :, None],
                              gs.opacity * w[..., None], gs.opacity)
        return GaussianSet(xyz=gs.xyz, rotation=gs.rotation, scaling=gs.scaling,
                           opacity=opacity, color=gs.color, space=gs.space)
