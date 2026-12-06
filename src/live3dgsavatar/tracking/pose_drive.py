#!/usr/bin/env python
"""把任意帧的头"转"到目标角度：**直接对烘焙 mesh 做绕颈关节的整头刚性旋转**。

为什么不是相机绕转：数据集里的"大角度"是**头转、肩/胸不动**。绕头心转相机
会把胸口一起转走（与 GT 差约 12 dB），并在颈/胸边界教出错误的"背景"目标。

为什么不是"重算 FLAME 再配准"：烘焙数据走的是 `teeth(rdf.verts)`，而重算
FLAME + Kabsch 只能贴到 ~3 mm（p99 1–2 cm），`turn(idx, 0)` 都不是恒等。
这里改成**纯几何**做法，闭环天然成立：

    v' = D·(v − J) + J

- `J` 是颈关节在**数据集坐标**里的位置（用 RDF 的 identity/pose 经一次刚体
  映射得到；没有 RDF 时退回"过渡带顶点的质心"），
- `D` 是目标相对当前头姿的**世界系增量旋转**。

所有顶点（颈根、牙齿、头发）一起转，与 RDF 的 `global` 整头语义一致；
**不再**按 `1−root` 权重做颈椎蒙皮。`D = I` 时 `v' = v` 严格成立，
所以 `turn(idx, 0)` 与烘焙 mesh 逐位一致。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..data.flame_model import FlameModel
from ..data.pose import rot6d_to_matrix
from ..core.deform.rigid import kabsch as _kabsch
from .param_map import matrix_to_rot6d, rotvec_to_matrix, split_pose

#: 数据集里有第二套 RDF 资产时优先用（跟踪就是 2023 做的）
DEFAULT_FLAME_DIR = Path("data/FLAME2023")


@dataclass
class TurnedFrame:
    """一次"转头"的结果（都在数据集空间）。"""

    mesh: torch.Tensor      # [V,3] float32
    weight: torch.Tensor    # [129] float32
    head: torch.Tensor      # [3,3] float32，实际头姿


class PoseDriver:
    """把数据集某一帧的头姿转 `dyaw/dpitch`，返回可直接渲染的 mesh/weight。"""

    def __init__(self, data_dir: Path, flame_dir: Path | str | None = None,
                 device: str = "cpu", neck_skin: bool = True) -> None:
        from .tracked import RDF_TRACKING_FILE

        self.data_dir = Path(data_dir)
        baked = self.data_dir / "render_inputs.npz"
        if not baked.is_file():
            raise FileNotFoundError(f"缺少烘焙数据：{baked}")
        with np.load(baked, allow_pickle=True) as d:
            self.mesh = torch.from_numpy(d["mesh"].copy()).float()
            self.weight = torch.from_numpy(d["blend_weight"].copy()).float()
        self.device = torch.device(device)
        #: True = FLAME 原生颈部 LBS（neck 关节转、root 不动、jaw/eyes 作为
        #: neck 的子节点只继承旋转）；False = 旧版整头刚性转（保留 A/B 对照）。
        self.neck_skin = bool(neck_skin)

        # FLAME 只用来拿 LBS 权重（拓扑）与（可选的）颈关节位置，不参与顶点重建。
        flame_dir = Path(flame_dir) if flame_dir else DEFAULT_FLAME_DIR
        if not (flame_dir / "generic_model.pkl").is_file() and not (
                flame_dir / "flame2023.pkl").is_file():
            flame_dir = Path("data/FLAME2020")
        self.flame = FlameModel(flame_dir, dtype=torch.float64)
        # 头骨权重：FLAME 的 5 个关节里 0 是 root（胸/颈根），其余（neck/jaw/eyes）
        # 都随头转；牙齿的权重在 FlameModel 里已经补好。
        lbs = self.flame.lbs_weights.float()
        self.head_weight = (1.0 - lbs[:, 0]).clamp(0.0, 1.0)
        if int(self.mesh.shape[1]) != int(self.head_weight.shape[0]):
            raise ValueError(
                f"mesh 顶点数 {self.mesh.shape[1]} 与 FLAME 拓扑 "
                f"{self.head_weight.shape[0]} 不一致，无法做整头转头")

        self.rdf_path = self.data_dir / RDF_TRACKING_FILE
        self._x = self._identity = None
        if self.rdf_path.is_file():
            with np.load(self.rdf_path, allow_pickle=True) as d:
                self._x = torch.from_numpy(
                    np.asarray(d["x"], dtype=np.float32))
                self._identity = torch.from_numpy(
                    np.asarray(d["identity"], dtype=np.float32)).reshape(-1)
            if self._x.shape[0] != self.mesh.shape[0]:
                self._x = self._identity = None   # 帧数对不上就退回几何兜底

        self._joint: dict[int, torch.Tensor] = {}
        self._rig_cache: dict[int, tuple] = {}
        self._body: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._cache: dict[tuple[int, float, float], TurnedFrame] = {}

    # ------------------------------------------------------------ 基础 --

    @property
    def frames(self) -> int:
        return int(self.mesh.shape[0])

    def base_index(self, train_only: int | None = None) -> int:
        """最正脸的帧（``|yaw| + |pitch|`` 最小，可用 ``train_only`` 限制）。"""
        from ..data.pose import frontal_index

        return frontal_index(self.weight.numpy(), train_only)

    def head_matrix(self, idx: int) -> torch.Tensor:
        """该帧的头姿（烘焙驱动里的 `[100:106]` rot6d，与训练同一口径）。"""
        return torch.from_numpy(
            rot6d_to_matrix(self.weight[idx:idx + 1, 100:106].numpy())[0]).float()

    # ------------------------------------------------------------ 躯干跟随 --

    def body_transform(self, idx: int, base: int | None = None):
        """`base → idx` 的**身体**变换：只平移，不旋转。

        颈根带（`head_weight < 0.2`）的质心随身体平移，但**会绕自身中心随头转**；
        对它做 Kabsch 会把头转（可达 60°+）也当成身体旋转，肩膀就会跟着头转。
        颈根环近似圆形，绕竖直轴旋转对环形状几乎无影响，所以只取质心平移即可
        保持脖子与躯干贴合，又不让躯干随头转。
        """
        base_idx = self.base_index() if base is None else int(base)
        key = (base_idx, int(idx))
        hit = self._body.get(key)
        if hit is not None:
            return hit
        band = self.head_weight < 0.2
        ident = torch.eye(3, dtype=torch.float32)
        if int(idx) == base_idx or not bool(band.any()):
            out = (ident, torch.zeros(3, dtype=torch.float32))
        else:
            t = (self.mesh[int(idx)][band].mean(dim=0)
                 - self.mesh[base_idx][band].mean(dim=0)).float()
            out = (ident, t)
        self._body[key] = out
        return out

    # ------------------------------------------------------------ 颈关节 --

    def joint(self, idx: int) -> torch.Tensor:
        """颈关节在数据集坐标里的位置（按帧缓存）。"""
        hit = self._joint.get(int(idx))
        if hit is not None:
            return hit
        J = None
        if self._x is not None:
            J = self._joint_from_rdf(int(idx))
        if J is None:
            J = self._joint_from_weights(int(idx))
        self._joint[int(idx)] = J
        return J

    def world_rig(self, idx: int):
        """数据集世界坐标里的 FLAME 5 joint 变换 `(R, t, J5)`。

        `R,t` 把 FLAME 的 posed/rest 空间刚体映射到烘焙 mesh；`J5` 是
        FLAME rest 空间里的 5 个关节。颈部 LBS 用 `R @ J5 + t` 作为世界关节。
        """
        key = int(idx)
        hit = self._rig_cache.get(key)
        if hit is not None:
            return hit
        try:
            if self._x is not None:
                p = split_pose(self._x[idx:idx + 1].float())
                g = rotvec_to_matrix(p["global"].double())
                nk = rotvec_to_matrix(p["neck"].double())
                jw = rotvec_to_matrix(p["jaw"].double())
                el = rotvec_to_matrix(p["eye_l"].double())
                er = rotvec_to_matrix(p["eye_r"].double())
                J5 = self.flame.joints(
                    self._identity[None], self._x[idx:idx + 1, :100])[0]
                v = self.flame.forward(
                    self._identity[None].double(),
                    self._x[idx:idx + 1, :100].double(), nk.double(),
                    jw, torch.stack([el, er], dim=1).double(), None,
                    g.double())[0].float()
            else:
                J5 = self.flame.joints(
                    torch.zeros(1, 300), torch.zeros(1, 100))[0]
                v = self.flame.v_template.float()
            R, t = _kabsch(v[:5023], self.mesh[idx][:5023])
        except Exception:
            return None
        out = (R, t, J5.float())
        self._rig_cache[key] = out
        return out

    def _joint_from_rdf(self, idx: int) -> torch.Tensor | None:
        """颈根（FLAME joint 0）在数据集坐标里的位置。"""
        rig = self.world_rig(int(idx))
        if rig is None:
            return None
        R, t, J5 = rig
        return (R @ J5[0] + t).float()

    def _joint_from_weights(self, idx: int) -> torch.Tensor:
        """兜底：取"头/胸权重各半"的过渡带质心当关节锚点。"""
        w = self.head_weight
        band = (w > 0.35) & (w < 0.65)
        if bool(band.any()):
            return self.mesh[idx][band].mean(dim=0)
        return self.mesh[idx].mean(dim=0)

    def _neck_lbs(self, v: torch.Tensor, D: torch.Tensor,
                  idx: int) -> torch.Tensor:
        """FLAME 原生 neck 蒙皮：只转 bone1，root 固定，jaw/eyes 局部单位阵。

        与 `FlameModel.forward(neck=R)` 一致（差异仅 posedirs，约 0.5 mm）。
        `D` 是 neck 关节的世界增量旋转；`v` 是烘焙 mesh（含牙齿）。
        """
        rig = self.world_rig(int(idx))
        if rig is None:
            return v.clone()
        R, t, J5 = rig
        dtype = torch.float64
        R = R.to(dtype)
        t = t.to(dtype)
        Jw = (R @ J5.to(dtype).T).T + t
        parents = self.flame.parents.long()
        rots = torch.eye(3, dtype=dtype).repeat(5, 1, 1)
        rots[1] = D.to(dtype)          # neck；jaw/eyes 局部 I，只继承
        # 层级局部变换
        T = torch.eye(4, dtype=dtype).repeat(5, 1, 1)
        rel = Jw.clone()
        rel[1:] -= Jw[parents[1:]]
        T[:, :3, :3] = rots
        T[:, :3, 3] = rel
        for j in range(1, 5):
            T[j] = T[int(parents[j])] @ T[j]
        A = T.clone()
        for j in range(5):
            A[j, :3, 3] -= T[j, :3, :3] @ Jw[j]
        vh = torch.cat([v.to(dtype), torch.ones(len(v), 1, dtype=dtype)], 1)
        W = self.flame.lbs_weights.to(dtype)
        out = torch.zeros_like(v.to(dtype))
        for j in range(5):
            out += W[:, j:j + 1] * (vh @ A[j].T)[:, :3]
        return out.to(v.dtype)

    # ------------------------------------------------------------ 转头 --

    def turn(self, idx: int, dyaw: float = 0.0, dpitch: float = 0.0,
             Rf: torch.Tensor | None = None,
             tf: torch.Tensor | None = None) -> TurnedFrame:
        """把第 `idx` 帧的头转 `(dyaw, dpitch)`。

        `Rf/tf` 仅为兼容旧调用保留，已不使用（不再做 FLAME 重建）。
        """
        key = (int(idx), round(float(dyaw), 2), round(float(dpitch), 2))
        hit = self._cache.get(key)
        if hit is not None:
            return hit

        from ..core.camera import rotation_x, rotation_y

        D = ((rotation_x(float(dpitch)) @ rotation_y(float(dyaw)))[:3, :3]
             .double())
        v = self.mesh[int(idx)].double()
        weight = self.weight[int(idx)].clone()
        if bool(torch.allclose(D, torch.eye(3, dtype=D.dtype))):
            verts = v                                   # 恒等：逐位不动
            head = self.head_matrix(int(idx))
        else:
            J = self.joint(int(idx)).double()
            if self.neck_skin:
                # FLAME 原生 neck LBS：bone1 转、root 固定、jaw/eyes 只继承。
                verts = self._neck_lbs(v, D, int(idx))
            else:
                # 与 RDF 的 global 一致：整头绕颈根刚性旋转，所有顶点一起转。
                verts = (D @ (v - J).T).T + J
            head = (D @ self.head_matrix(int(idx)).double()).float()
            weight[100:106] = torch.from_numpy(
                matrix_to_rot6d(head.float()).numpy()).float()
        out = TurnedFrame(mesh=verts.float().to(self.device),
                          weight=weight.to(self.device), head=head.float())
        if len(self._cache) > 512:
            self._cache.clear()
        self._cache[key] = out
        return out
