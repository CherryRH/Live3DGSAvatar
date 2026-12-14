"""静态子网格：把"不动的那部分几何"接到 `render_inputs.npz` 的 FLAME 网格后面。

为什么需要它
------------
头/躯干分层训练时是两个模型、**两套拓扑**（头绑 FLAME 的 5083 顶点，躯干绑
`torso_asset` 的 630 顶点）。GUI 只有一个 `avatar` + 一套拓扑，所以两个层
无法同时载入 —— 把躯干层当普通模型喂进去，它的 `face_id` 会指到 FLAME 的
三角形上（"错误绑定"）。

解法不是让前端支持"多模型"，而是让**拓扑本身**包含躯干：把躯干顶点接在
FLAME 顶点之后（面表 / UV 面表同步偏移），于是

- 一个 PLY、一次光栅化、一份深度排序 —— 层间的遮挡关系是真的；
- `load_scene` 只要多看一眼 `static_mesh.npz`，上层（训练/评测/GUI）全部不用改；
- 躯干顶点逐帧恒定，所以"静止躯干"是白拿的，不需要额外的骨骼或变换。

坐标约定
--------
静态顶点是**世界坐标**（与 `render_inputs.npz` 的 mesh 同一空间），不做任何
变换。这样它天然随相机走、不随头转走。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["StaticLayer", "STATIC_MESH_NAME"]

#: 合并后的 work 里这份文件的固定名字（`load_scene` 按它找）
STATIC_MESH_NAME = "static_mesh.npz"


@dataclass
class StaticLayer:
    """一段**逐帧不变**的子网格。

    Attributes:
        verts: `[V,3]` 世界坐标
        faces: `[F,3]` 三角面（索引相对本网格，**未**偏移）
        uvs: `[Vuv,2]`
        uv_faces: `[F,3]`，与 `faces` 逐面对应
        poses: 可选的逐帧仿射 `[N,4,4]`（`torso_pose.npz`）；None = 静止
        weld_indices: 可选，把前 `weld_count` 个顶点焊到 FLAME 顶点索引
        weld_count: 需要焊接的顶点数（通常是颈环 `ring_n`）；0 = 不焊
        skin_weights: 可选 `[V]`，每个顶点跟随颈环的权重（0=静止，1=完全跟随
            当帧 FLAME 颈环）。非 0 时用 **线性混合蒙皮** 把躯干顶部的位移
            分摊到多个环上，而不是只焊死第一圈；
        skin_head_indices: `[ring_n]`，FLAME 颈环顶点索引（与 `skin_ref` 同序）；
        skin_ref: `[ring_n,3]`，资产参考帧的颈环位置。
    """

    verts: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray
    uv_faces: np.ndarray
    poses: np.ndarray | None = None
    weld_indices: np.ndarray | None = None
    weld_count: int = 0
    skin_weights: np.ndarray | None = None
    skin_head_indices: np.ndarray | None = None
    skin_ref: np.ndarray | None = None
    rig: object | None = None          # TorsoRig（spine/chest/neck）或 None
    ring: np.ndarray | None = None     # FLAME 颈环索引（与 torso 前 ring_n 个顶点同序）

    def __post_init__(self) -> None:
        self.verts = np.asarray(self.verts, np.float32)
        self.faces = np.asarray(self.faces, np.int32)
        self.uvs = np.asarray(self.uvs, np.float32)
        self.uv_faces = np.asarray(self.uv_faces, np.int32)
        if self.verts.ndim != 2 or self.verts.shape[1] != 3:
            raise ValueError(f"verts 应为 [V,3]，实际 {self.verts.shape}")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError(f"faces 应为 [F,3]，实际 {self.faces.shape}")
        if self.uvs.ndim != 2 or self.uvs.shape[1] != 2:
            raise ValueError(f"uvs 应为 [Vuv,2]，实际 {self.uvs.shape}")
        if self.uv_faces.shape != self.faces.shape:
            raise ValueError(
                f"uv_faces {self.uv_faces.shape} 应与 faces {self.faces.shape} 一致")
        if int(self.faces.max(initial=-1)) >= int(self.verts.shape[0]):
            raise ValueError("faces 引用了不存在的顶点")
        if int(self.uv_faces.max(initial=-1)) >= int(self.uvs.shape[0]):
            raise ValueError("uv_faces 引用了不存在的 UV 顶点")
        if self.poses is not None:
            self.poses = np.asarray(self.poses, np.float32)
            if self.poses.ndim != 3 or self.poses.shape[1:] != (4, 4):
                raise ValueError(
                    f"poses 应为 [N,4,4]，实际 {self.poses.shape}")
        self.weld_count = int(self.weld_count)
        if self.weld_count < 0 or self.weld_count > int(self.verts.shape[0]):
            raise ValueError(
                f"weld_count={self.weld_count} 超出顶点数 {self.verts.shape[0]}")
        if self.weld_count > 0:
            if self.weld_indices is None:
                raise ValueError("weld_count>0 时必须给 weld_indices")
            self.weld_indices = np.asarray(self.weld_indices, np.int64)
            if self.weld_indices.shape != (self.weld_count,):
                raise ValueError(
                    f"weld_indices 应为 [{self.weld_count}]，"
                    f"实际 {self.weld_indices.shape}")
        if self.ring is not None:
            self.ring = np.asarray(self.ring, np.int64)
            if self.ring.ndim != 1:
                raise ValueError(f"ring 应为 [N]，实际 {self.ring.shape}")
        if self.rig is not None:
            if self.rig.weights.shape[0] != self.verts.shape[0]:
                raise ValueError(
                    f"torso_rig 权重 {self.rig.weights.shape} 与顶点 "
                    f"{self.verts.shape[0]} 不一致")
        if self.skin_weights is not None:
            self.skin_weights = np.asarray(self.skin_weights, np.float32)
            if self.skin_weights.shape != (self.verts.shape[0],):
                raise ValueError(
                    f"skin_weights 应为 [{self.verts.shape[0]}]，"
                    f"实际 {self.skin_weights.shape}")
            if self.skin_weights.min(initial=0.0) < -1e-6 or \
                    self.skin_weights.max(initial=0.0) > 1.0 + 1e-6:
                raise ValueError("skin_weights 必须在 [0,1]")
            if self.skin_head_indices is None or self.skin_ref is None:
                raise ValueError(
                    "skin_weights 非空时必须给 skin_head_indices/skin_ref")
            self.skin_head_indices = np.asarray(
                self.skin_head_indices, np.int64)
            self.skin_ref = np.asarray(self.skin_ref, np.float64)
            if (self.skin_head_indices.ndim != 1
                    or self.skin_ref.shape != (self.skin_head_indices.size, 3)):
                raise ValueError(
                    "skin_head_indices/skin_ref 形状不匹配："
                    f"{self.skin_head_indices.shape} / {self.skin_ref.shape}")
            if self.weld_count > 0:
                raise ValueError("skin 与 weld 不能同时启用")

    @property
    def num_verts(self) -> int:
        return int(self.verts.shape[0])

    @property
    def skinned(self) -> bool:
        return self.skin_weights is not None

    @property
    def num_faces(self) -> int:
        return int(self.faces.shape[0])

    def vertices_for(self, index: int | None = None, head=None) -> np.ndarray:
        """取第 `index` 帧的静态顶点；无 poses/越界时返回参考形状。

        `head`（`[V,3]` 或 `[B,V,3]`，FLAME 当帧/目标头网格）非空且
        `skin_weights` 存在时，按 `skin_ref -> head[skin_head_indices]` 的
        逐列位移做线性混合蒙皮；返回形状与 `head` 的 batch 维度一致。
        """
        if self.poses is None or index is None:
            base = self.verts
        else:
            i = int(index)
            if i < 0 or i >= int(self.poses.shape[0]):
                base = self.verts
            else:
                m = self.poses[i]
                base = (self.verts @ m[:3, :3].T + m[:3, 3]).astype(
                    np.float32)
        if (self.rig is not None and self.ring is not None
                and head is not None):
            return self._rig(base, head)
        if self.skin_weights is None or head is None:
            return base
        return self._skin(base, head)

    def _rig(self, base: np.ndarray, head) -> np.ndarray:
        """用 torso_rig 的 spine/chest/neck 驱动躯干。

        - spine/chest：身体平移（颈环质心相对参考帧的位移）；
        - neck：颈环的刚体变换（Kabsch：参考帧颈环 → 当帧 FLAME 颈环），
          领口/颈根跟头颈，但肩线不跟着头转；
        - 头/脸仍由 PoseDriver 的 neck LBS 转，头和躯干在颈环处保持连续。
        """
        h = np.asarray(head, np.float64)
        squeeze = h.ndim == 2
        if squeeze:
            h = h[None]
        if h.ndim != 3 or h.shape[-1] != 3:
            raise ValueError(f"head 应为 [V,3] 或 [B,V,3]，实际 {h.shape}")
        n = int(self.ring.size)
        r0 = self.verts[:n].astype(np.float64)
        out = np.empty((h.shape[0], base.shape[0], 3), dtype=base.dtype)
        for b in range(h.shape[0]):
            hr = h[b, self.ring, :].astype(np.float64)
            t_body = hr.mean(0) - r0.mean(0)
            R, t = _kabsch_np(r0, hr)
            T_body = np.eye(4, dtype=np.float64)
            T_body[:3, 3] = t_body
            T_neck = np.eye(4, dtype=np.float64)
            T_neck[:3, :3] = R
            T_neck[:3, 3] = t
            poses = np.stack([T_body, T_body, T_neck])
            out[b] = self.rig.lbs(base, poses)
        return out[0] if squeeze else out

    def _skin(self, base: np.ndarray, head) -> np.ndarray:
        """把颈环位移按 `skin_weights` 分摊到躯干顶点。"""
        h = np.asarray(head, dtype=np.float64)
        squeeze = h.ndim == 2
        if squeeze:
            h = h[None]
        if h.ndim != 3 or h.shape[-1] != 3:
            raise ValueError(f"head 应为 [V,3] 或 [B,V,3]，实际 {h.shape}")
        n = int(self.skin_head_indices.size)
        cur = h[:, self.skin_head_indices, :]              # [B,n,3]
        ref = self.skin_ref.astype(h.dtype)
        delta = cur - ref[None]                            # [B,n,3]
        cols = (np.arange(base.shape[0]) % n).astype(np.int64)
        out = (base[None] + self.skin_weights[None, :, None]
               * delta[:, cols, :]).astype(base.dtype)
        return out[0] if squeeze else out

    # ------------------------------------------------------------- 拼接 --
    def append_to(self, frames: list[dict], faces, uvs, uv_faces):
        """把本网格接在 `frames` 的网格后面（**原地**改 `frames`，返回拓扑）。

        Args:
            frames: `[{"mesh": [V,3], "blend_weight": [D]}, ...]`；会被追加顶点
            faces / uvs / uv_faces: FLAME 侧拓扑（张量，任意设备）

        Returns:
            `(faces, uvs, uv_faces)`：拼接后的复合拓扑
        """
        import torch  # noqa: PLC0415

        if not frames:
            raise ValueError("frames 为空，无法拼接静态网格")
        v_off = int(frames[0]["mesh"].shape[0])
        uv_off = int(uvs.shape[0])
        device = frames[0]["mesh"].device
        w = int(self.weld_count)
        for pos, fr in enumerate(frames):
            idx = int(fr.get("index", pos))
            if self.skinned:
                head = fr["mesh"].detach().cpu().numpy()
                sv = torch.from_numpy(
                    self.vertices_for(idx, head=head)).to(device)
                fr["mesh"] = torch.cat([fr["mesh"], sv], dim=0)
            else:
                head = fr["mesh"].detach().cpu().numpy()
                sv = torch.from_numpy(
                    self.vertices_for(idx, head=head)[w:]).to(device)
                fr["mesh"] = torch.cat([fr["mesh"], sv], dim=0)
        # 几何面：前 w 个顶点焊到 FLAME 索引；其余追加到复合网格末尾。
        local = torch.from_numpy(self.faces).to(device)
        mapped = torch.where(
            local < w,
            torch.from_numpy(self.weld_indices).to(device)[local.clamp_max(max(w - 1, 0))]
            if w > 0 else local,
            local - w + v_off)
        faces2 = torch.cat([faces, mapped], dim=0)
        uv_faces2 = torch.cat(
            [uv_faces, torch.from_numpy(self.uv_faces).to(uv_faces.device) + uv_off],
            dim=0)
        uvs2 = torch.cat([uvs, torch.from_numpy(self.uvs).to(uvs.device)], dim=0)
        return faces2, uvs2, uv_faces2

    # ------------------------------------------------------------- 存取 --
    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(verts=self.verts, faces=self.faces,
                       uvs=self.uvs, uv_faces=self.uv_faces,
                       weld_count=np.int32(self.weld_count))
        if self.weld_indices is not None:
            payload["weld_indices"] = self.weld_indices
        if self.ring is not None:
            self.ring = np.asarray(self.ring, np.int64)
            if self.ring.ndim != 1:
                raise ValueError(f"ring 应为 [N]，实际 {self.ring.shape}")
        if self.rig is not None:
            if self.rig.weights.shape[0] != self.verts.shape[0]:
                raise ValueError(
                    f"torso_rig 权重 {self.rig.weights.shape} 与顶点 "
                    f"{self.verts.shape[0]} 不一致")
        if self.skin_weights is not None:
            payload["skin_weights"] = self.skin_weights
            payload["skin_head_indices"] = self.skin_head_indices
            payload["skin_ref"] = self.skin_ref
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def load(cls, path: Path | str, *, use_rig: bool = False) -> "StaticLayer":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"找不到静态网格：{path}")
        with np.load(path, allow_pickle=False) as d:
            missing = [k for k in ("verts", "faces", "uvs", "uv_faces")
                       if k not in d.files]
            if missing:
                raise ValueError(f"{path} 缺少字段 {missing}")
            pose_path = path.with_name("torso_pose.npz")
            poses = None
            if pose_path.is_file():
                with np.load(pose_path) as p:
                    poses = p["matrices"] if "matrices" in p.files else None
            rig = None
            ring = None
            rig_path = path.with_name("torso_rig.npz")
            if use_rig and rig_path.is_file():
                from experiments.torso.torso_rig import TorsoRig
                rig = TorsoRig.load(rig_path)
            asset_path = path.with_name("torso_asset.npz")
            if asset_path.is_file():
                import json
                with np.load(asset_path, allow_pickle=True) as a:
                    if "meta" in a.files:
                        meta = json.loads(str(a["meta"]))
                        if "neck_ring_indices" in meta:
                            # 必须用资产里**存储顺序**：torso 环0 是按它排列的。
                            # 排序会打乱 ring0 <-> FLAME 颈环的逐点对应，Kabsch
                            # 会算出 ~196 mm 的错位（躯干被拧成球）。
                            ring = np.asarray(
                                [int(i) for i in meta["neck_ring_indices"]],
                                np.int64)
            return cls(verts=d["verts"], faces=d["faces"], uvs=d["uvs"],
                       uv_faces=d["uv_faces"], poses=poses,
                       weld_indices=(d["weld_indices"] if "weld_indices" in d
                                     else None),
                       weld_count=(int(d["weld_count"])
                                   if "weld_count" in d else 0),
                       skin_weights=(d["skin_weights"]
                                     if "skin_weights" in d else None),
                       skin_head_indices=(d["skin_head_indices"]
                                          if "skin_head_indices" in d else None),
                       skin_ref=(d["skin_ref"] if "skin_ref" in d else None),
                       rig=rig, ring=ring)


def _kabsch_np(a: np.ndarray, b: np.ndarray):
    """numpy 版 Kabsch：R @ a + t ≈ b。"""
    ca, cb = a.mean(0), b.mean(0)
    h = (a - ca).T @ (b - cb)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return R, cb - R @ ca


def resolve_static_mesh(work_dir: Path | str | None) -> Path | None:
    """work 目录里若有 `static_mesh.npz` 就返回它（否则 ``None``）。"""
    if work_dir is None:
        return None
    path = Path(work_dir) / STATIC_MESH_NAME
    return path if path.is_file() else None
