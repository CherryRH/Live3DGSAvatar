"""躯干骨骼的轻量描述：spine → chest → neck。

这里不是完整的 SMPL 蒙皮，只给后续"躯干跟随身体、脖子跟随头"提供一个明确的
骨架与权重载体：

- 关节位置来自躯干环中心（rest pose）；
- 层级 spine → chest → neck；颈部是 chest 的子节点；
- 每顶点 3 个权重（spine/chest/neck），归一化，按环位置平滑分配；
- 保存为 `torso_rig.npz`，当前渲染不消费；焊接后的颈环由 FLAME 顶点天然跟随头。

将来做颈部衔接时，用 neck 关节承载头部/颈环运动，chest/spine 承载躯干，
不需要把躯干重新变回自由高斯。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["TorsoRig", "RIG_NAME"]


RIG_NAME = "torso_rig.npz"


@dataclass
class TorsoRig:
    names: list[str]
    joints: np.ndarray      # [J,3]
    parents: np.ndarray     # [J] int, -1 = root
    weights: np.ndarray     # [V,J] float, rows sum to 1

    def __post_init__(self) -> None:
        self.joints = np.asarray(self.joints, np.float32)
        self.parents = np.asarray(self.parents, np.int64)
        self.weights = np.asarray(self.weights, np.float32)
        j = int(self.joints.shape[0])
        if self.joints.ndim != 2 or self.joints.shape[1] != 3:
            raise ValueError(f"joints 应为 [J,3]，实际 {self.joints.shape}")
        if self.parents.shape != (j,):
            raise ValueError(f"parents 应为 [{j}]，实际 {self.parents.shape}")
        if len(self.names) != j:
            raise ValueError("names 与 joints 数量不一致")
        if self.weights.ndim != 2 or self.weights.shape[1] != j:
            raise ValueError(f"weights 应为 [V,{j}]，实际 {self.weights.shape}")
        if np.any(self.parents >= np.arange(j)):
            raise ValueError("parent 必须指向更早的关节（拓扑序）")
        s = self.weights.sum(axis=1, keepdims=True)
        self.weights = self.weights / np.maximum(s, 1e-9)

    @classmethod
    def from_asset(cls, asset) -> "TorsoRig":
        """按环位置建 spine/chest/neck 三关节与平滑权重。"""
        rings, n = int(asset.rings), int(asset.ring_n)
        v = np.asarray(asset.verts, np.float64).reshape(rings + 1, n, 3)
        centers = v.mean(axis=1)
        names = ["spine", "chest", "neck"]
        joints = np.stack([centers[min(rings, max(1, int(rings * 0.65)))],
                           centers[min(rings, max(1, int(rings * 0.35)))],
                           centers[0]], axis=0)
        parents = np.array([-1, 0, 1], np.int64)

        # 按顶点 y 在颈环/胸/腰之间做三角形权重。
        y = v[:, :, 1].reshape(-1)
        y_neck, y_chest, y_spine = (float(joints[2, 1]), float(joints[1, 1]),
                                    float(joints[0, 1]))
        w_neck = np.clip((y - y_chest) / max(y_neck - y_chest, 1e-6), 0, 1)
        w_spine = np.clip((y_chest - y) / max(y_chest - y_spine, 1e-6), 0, 1)
        w_chest = np.clip(1.0 - w_neck - w_spine, 0, 1)
        weights = np.stack([w_spine, w_chest, w_neck], axis=1)
        return cls(names=names, joints=joints, parents=parents,
                   weights=weights)

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, names=np.asarray(self.names),
            joints=self.joints, parents=self.parents, weights=self.weights)
        return path

    def lbs(self, verts, poses) -> np.ndarray:
        """用每帧 3 个关节的**绝对**变换 [3,4,4] 做 LBS。

        spine/chest 由身体驱动，neck 由颈环驱动；这样躯干跟身体、领口跟颈根，
        头和躯干的相对运动不会在颈环处撕开。
        """
        v = np.asarray(verts, np.float64)
        poses = np.asarray(poses, np.float64)
        if poses.shape != (len(self.joints), 4, 4):
            raise ValueError(f"poses 应为 [{len(self.joints)},4,4]，"
                             f"实际 {poses.shape}")
        out = np.zeros_like(v)
        for j in range(len(self.joints)):
            m = poses[j]
            out += self.weights[:, j: j + 1] * (
                v @ m[:3, :3].T + m[:3, 3])
        return out.astype(np.float32)

    @classmethod
    def load(cls, path: Path | str) -> "TorsoRig":
        path = Path(path)
        with np.load(path) as d:
            return cls(names=[str(x) for x in d["names"]],
                       joints=d["joints"], parents=d["parents"],
                       weights=d["weights"])
