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
2. 躯干 canonical 顶点用 Kabsch(颈根环) 变换到当前帧；
3. 把 ring0 的残差按圈数衰减加到躯干各圈，ring0 顶点本身就是头环顶点
   → 交界处逐位重合，没有缝；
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

    def to(self, device) -> "WeldedMesh":
        return WeldedMesh(verts=self.verts.to(device), faces=self.faces.to(device),
                          uvs=self.uvs.to(device), uv_faces=self.uv_faces.to(device),
                          head_ring=self.head_ring, n_head=self.n_head,
                          torso_ring_count=self.torso_ring_count,
                          torso_rings=self.torso_rings,
                          band_rings=self.band_rings, meta=self.meta)

    def build_frame(self, head_verts: torch.Tensor) -> torch.Tensor:
        """头/牙齿当前帧顶点 `[V_head,3]` → 焊接后的整张网格 `[V,3]`。

        头环顶点在返回张量里就是 `head_verts[head_ring]`（**逐位相同**），
        躯干面引用这些下标，所以交界处没有重复顶点、没有缝。
        """
        from ..core.deform.rigid import kabsch

        if head_verts.shape[0] < int(self.n_head):
            raise ValueError(
                f"头顶点数 {head_verts.shape[0]} 少于焊接资产要求的 {self.n_head}")
        device = head_verts.device
        dtype = head_verts.dtype
        ring = torch.as_tensor(self.head_ring, device=device)
        cur_ring = head_verts[ring].to(torch.float64)
        can_ring = self.verts[ring].to(device=device, dtype=torch.float64)
        R, t = kabsch(can_ring, cur_ring)                    # canonical → current
        torso = self.verts[self.n_head:].to(device=device, dtype=torch.float64)
        torso = torso @ R.T + t                              # [Vt,3]
        ring_t = can_ring @ R.T + t                          # 刚体变换后的颈根环
        corr = cur_ring - ring_t                             # [R,3] 逐点残差
        n = int(self.torso_ring_count)
        band = max(1, int(self.band_rings))
        for k in range(1, int(self.torso_rings) + 1):
            # k=1 完全跟随头环，k>=band 完全交给 body 刚体
            u = min(1.0, max(0.0, (k - 1) / max(1, band - 1)))
            w = 1.0 - (u * u * (3.0 - 2.0 * u))
            if w <= 0:
                continue
            sl = slice((k - 1) * n, k * n)
            # 该圈的角向顺序与 ring 相同
            torso[sl] = torso[sl] + w * corr
        return torch.cat([head_verts.to(torch.float64), torso], dim=0).to(dtype)

    @property
    def num_verts(self) -> int:
        return int(self.verts.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.faces.shape[0])


def load(path: Path) -> WeldedMesh:
    """读 `flame2023_welded.npz`（同目录 `meta.json` 可选）。"""
    path = Path(path)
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
