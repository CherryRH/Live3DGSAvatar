"""独立躯干层的静态模板资产：几何 + 圆柱 UV。

为什么单独一个模块
------------------
躯干模板由 `data/torso_build.py` 从 FLAME 颈环程序化挤出一根管（30 边 × N 圈），
OBJ 里**没有 UV**，而高斯绑定（`build_binding`）是按 UV 光栅化分配 texel 的。
把"三角化 + 圆柱参数化"放在这里，训练入口只拿 `Mesh`，不再各自造一套。

约定
----
- 顶点按**环优先**排列：`vid = ring * ring_n + i`，ring 0 是颈口（与 FLAME 颈环
  共享 30 个顶点），ring `rings` 是下摆；
- UV 是柱面参数化：`u = i / ring_n`（接缝在 u=0/1 处复制一列），
  `v = ring / rings`；
- 面是**重新生成**的，不读 OBJ 的 `f`（模板的四边形写法在 `load_obj` 里会被
  截成三角形，顺序也不保证）。这样 `faces` 与 `uv_faces` 天然一一对应——
  这是 `MeshBinder` 的前提（它用 `mesh.uv_faces[faces]` 算 TBN）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["TorsoAsset", "load_obj_verts"]


def load_obj_verts(path: Path) -> np.ndarray:
    """只读 OBJ 的 `v` 行（模板的 `f` 不用，见模块注释）。"""
    verts = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
    if not verts:
        raise ValueError(f"{path} 里没有顶点（v 行）")
    return np.asarray(verts, np.float64)


@dataclass
class TorsoAsset:
    """独立躯干层模板。

    Attributes:
        verts: `[V,3]` 世界坐标（已按对象颈环对齐）
        faces: `[F,3]` 三角面（由网格重建，非 OBJ 原样）
        uvs: `[Vuv,2]`
        uv_faces: `[F,3]`，与 `faces` 逐面对应
        ring_n / rings: 颈环边数 / 圈数
        meta: 生成信息
    """

    verts: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray
    uv_faces: np.ndarray
    ring_n: int
    rings: int
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        v = np.asarray(self.verts, np.float64)
        f = np.asarray(self.faces, np.int64)
        uv = np.asarray(self.uvs, np.float64)
        uvf = np.asarray(self.uv_faces, np.int64)
        if v.ndim != 2 or v.shape[1] != 3:
            raise ValueError(f"verts 应为 [V,3]，实际 {v.shape}")
        if f.shape != uvf.shape or f.shape[1] != 3:
            raise ValueError(
                f"faces/uv_faces 必须同形状且为 [F,3]，实际 {f.shape} vs {uvf.shape}")
        if uv.ndim != 2 or uv.shape[1] != 2:
            raise ValueError(f"uvs 应为 [Vuv,2]，实际 {uv.shape}")
        want_v = (int(self.rings) + 1) * int(self.ring_n)
        if v.shape[0] != want_v:
            raise ValueError(
                f"顶点数 {v.shape[0]} 与 (rings+1)×ring_n={want_v} 不符："
                "模板必须按环优先排列")
        self.verts, self.faces = v, f
        self.uvs, self.uv_faces = uv, uvf

    # ------------------------------------------------------------ 构造 --
    @classmethod
    def from_obj(cls, obj: Path, meta: Path | None = None) -> "TorsoAsset":
        """从 `torso.obj` + `torso_meta.json` 建资产（含柱面 UV）。"""
        obj = Path(obj)
        meta_path = Path(meta) if meta is not None else obj.with_name("torso_meta.json")
        info = {}
        if meta_path.is_file():
            info = json.loads(meta_path.read_text(encoding="utf-8"))
        ring_n = int(info.get("n_neck", 0))
        rings = int(info.get("rings", 0))
        verts = load_obj_verts(obj)
        if ring_n <= 0:
            # 没 meta 时按"环数 = V/30"兜底（模板是 30 边环）
            ring_n = int(info.get("n_neck") or 30)
        if rings <= 0:
            if verts.shape[0] % ring_n:
                raise ValueError(
                    f"{obj} 顶点数 {verts.shape[0]} 不能被 ring_n={ring_n} 整除；"
                    "缺少 torso_meta.json 时无法推断圈数")
            rings = verts.shape[0] // ring_n - 1
        return cls.from_grid(verts, ring_n=ring_n, rings=rings, meta=info)

    @classmethod
    def from_grid(cls, verts: np.ndarray, *, ring_n: int, rings: int,
                  meta: dict | None = None) -> "TorsoAsset":
        """按环优先网格重建面与 UV。"""
        v = np.asarray(verts, np.float64)
        n, r = int(ring_n), int(rings)
        faces: list[list[int]] = []
        uv_faces: list[list[int]] = []
        cols = n + 1                      # UV 多一列：接缝复制

        def vid(ring: int, i: int) -> int:
            return ring * n + (i % n)

        def uvid(ring: int, i: int) -> int:
            # i 取 0..n：i==n 用复制列（u=1.0）
            return ring * cols + i

        for ring in range(r):
            for i in range(n):
                a = vid(ring, i)
                b = vid(ring, i + 1)
                c = vid(ring + 1, i + 1)
                d = vid(ring + 1, i)
                ua = uvid(ring, i)
                ub = uvid(ring, i + 1)
                uc = uvid(ring + 1, i + 1)
                ud = uvid(ring + 1, i)
                faces.append([a, b, c])
                uv_faces.append([ua, ub, uc])
                faces.append([a, c, d])
                uv_faces.append([ua, uc, ud])

        uv = np.zeros(((r + 1) * cols, 2), np.float64)
        for ring in range(r + 1):
            for i in range(cols):
                uv[ring * cols + i] = (i / n, ring / r)
        return cls(verts=v, faces=np.asarray(faces, np.int64),
                   uvs=uv, uv_faces=np.asarray(uv_faces, np.int64),
                   ring_n=n, rings=r, meta=dict(meta or {}))

    # ------------------------------------------------------------ 存取 --
    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        from live3dgsavatar.data.artifact import ARTIFACT_FINGERPRINT_KEY, fingerprint_if_dataset_dir

        payload = dict(
            verts=self.verts.astype(np.float32),
            faces=self.faces.astype(np.int32),
            uvs=self.uvs.astype(np.float32),
            uv_faces=self.uv_faces.astype(np.int32),
            ring_n=np.int32(self.ring_n), rings=np.int32(self.rings),
            meta=np.array(json.dumps(self.meta)),
        )
        fingerprint = fingerprint_if_dataset_dir(
            path.parent, params={"kind": "torso_asset"})
        if fingerprint is not None:
            payload[ARTIFACT_FINGERPRINT_KEY] = np.asarray(
                json.dumps(fingerprint, sort_keys=True))
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def load(cls, path: Path) -> "TorsoAsset":
        from live3dgsavatar.data.artifact import validate_next_to_dataset

        validate_next_to_dataset(Path(path), params={"kind": "torso_asset"},
                                 what="躯干资产")
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"找不到躯干模板资产：{path}\n"
                "先生成：python scripts/build_torso.py --subject <对象>")
        with np.load(path, allow_pickle=False) as d:
            info = json.loads(str(d["meta"])) if "meta" in d.files else {}
            return cls(verts=d["verts"], faces=d["faces"], uvs=d["uvs"],
                       uv_faces=d["uv_faces"], ring_n=int(d["ring_n"]),
                       rings=int(d["rings"]), meta=info)

    # ------------------------------------------------------------ 转 Mesh --
    def mesh(self, device="cpu"):
        """`core.types.Mesh`（单帧 batch=1）。"""
        import torch

        from live3dgsavatar.core.types import Mesh
        return Mesh(
            verts=torch.from_numpy(self.verts.astype(np.float32))[None].to(device),
            faces=torch.from_numpy(self.faces.astype(np.int32)).to(device),
            uvs=torch.from_numpy(self.uvs.astype(np.float32)).to(device),
            uv_faces=torch.from_numpy(self.uv_faces.astype(np.int32)).to(device),
        )
