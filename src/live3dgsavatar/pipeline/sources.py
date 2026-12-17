"""训练用的数据源组合器（真实帧 + 修复帧）。

`MixedHardSource` 原本内联在旧训练入口的 `main()` 里，导致：
它拿不到单元测试、又被旧 shell 入口的语义间接依赖。
挪成模块后可以离线构造 `Batch` 验证混批比例与退火曲线。
"""

from __future__ import annotations

import math

import torch

from ..data.sources import Batch

__all__ = ["MixedHardSource"]


class MixedHardSource:
    """真实帧 + 修复帧按配额混批；修复帧带各自的相机与 FLAME surface mask。

    Args:
        real: 真实帧源（`ManifestSource` / `PrefetchSource`）
        repair_batches: 修复帧 `Batch` 列表（每项 batch=1）
        surface_masks: `{帧号: surface mask}`，为真实帧补 FLAME 表面遮罩
        K_data / w2c_data: 数据集相机（修复帧用自己的相机）
        repair_per_batch: 每批修复帧数量；`None` 表示 `batch//2`
        schedule: `none` / `linear` / `cosine` / `ratio`（退火方式）
        total_steps: 退火总步数
        final_weight: 退火结束时的样本权重
        repair_alpha_weight: 修复帧的 alpha 监督权重（默认 1.0）。
            修复帧是唯一的大角度观测，alpha 必须参与；目标就是它的
            几何有效区（`surface ∩ base 渲染 alpha`），不再是整张表面。
    """

    def __init__(self, real, repair_batches, surface_masks, K_data, w2c_data,
                 repair_per_batch=None, *, schedule="none", total_steps=0,
                 final_weight=0.2, repair_alpha_weight=1.0):
        self.real = real
        self.repair = repair_batches
        self.surface_masks = surface_masks
        self.K_data = K_data
        self.w2c_data = w2c_data
        self.repair_per_batch = repair_per_batch
        self.batch_size = 10
        # 修复图退火：前期当"锚定"权重高，后期让真实帧主导
        self.schedule = str(schedule)
        self.total_steps = max(1, int(total_steps))
        self.final_weight = float(final_weight)
        self.repair_alpha_weight = float(repair_alpha_weight)
        self._step = 0

    def _repair_weight(self) -> float:
        """当前步修复图的样本权重（1 = 与真实帧同权）。"""
        if self.schedule == "none":
            return 1.0
        t = min(1.0, self._step / self.total_steps)
        if self.schedule == "linear":
            return 1.0 + (self.final_weight - 1.0) * t
        if self.schedule == "cosine":
            return self.final_weight + (1.0 - self.final_weight) * 0.5 * (
                1.0 + math.cos(math.pi * t))
        return 1.0

    def _repair_count(self, n: int) -> int:
        if self.schedule != "ratio":
            return (int(self.repair_per_batch) if self.repair_per_batch
                    is not None else max(1, int(n) // 2))
        full = int(self.repair_per_batch or 0)
        t = min(1.0, self._step / self.total_steps)
        # 温和退火：后段只减半，不清零（清零会让大角度轮廓后期失守）
        if t < 0.5:
            return full
        return max(1, full // 2)

    def random_batch(self, n: int) -> Batch:
        n_rep = self._repair_count(n)
        rep_w = self._repair_weight()
        self._step += 1
        n_rep = min(n_rep, int(n) - 1, len(self.repair))
        n_real = int(n) - n_rep
        rb = self.real.random_batch(n_real)
        if getattr(rb, "K", None) is None:
            if self.K_data is None or self.w2c_data is None:
                raise ValueError(
                    "真实帧 batch 没有逐帧相机，且混合源没有回退相机")
            rb.K = self.K_data.unsqueeze(0).repeat(n_real, 1, 1)
            rb.w2c = self.w2c_data.unsqueeze(0).repeat(n_real, 1, 1)
        rb.surface = torch.stack(
            [self.surface_masks[int(i)] for i in rb.indices]).unsqueeze(1)
        picks = [torch.randint(0, len(self.repair), (1,)).item()
                 for _ in range(n_rep)]
        reps = [self.repair[i] for i in picks]

        def cat(name):
            vals = [getattr(rb, name)] + [getattr(r, name) for r in reps]
            return torch.cat(vals, 0)

        # 修复帧的 alpha 目标就是它的光度 mask（几何有效区）：
        # `surface ∩ base 渲染 alpha`。不再把整张 surface 当目标，否则
        # base 没画到的颈部/胸口没有颜色监督，会被 alpha 项做成灰白围脖。
        alpha_target = cat("mask")
        alpha_weight = torch.cat([
            torch.ones(n_real),
            torch.full((n_rep,), self.repair_alpha_weight),
        ])
        is_repair = torch.cat([
            torch.zeros(n_real, dtype=torch.bool),
            torch.ones(n_rep, dtype=torch.bool),
        ])
        weight = None
        if n_rep > 0 and rep_w != 1.0:
            weight = torch.cat([
                torch.ones(n_real),
                torch.full((n_rep,), float(rep_w)),
            ])
        return Batch(
            mesh=cat("mesh"), blend_weight=cat("blend_weight"),
            image=cat("image"), mask=cat("mask"),
            indices=cat("indices"), K=cat("K"), w2c=cat("w2c"),
            surface=cat("surface"),
            alpha_target=alpha_target, alpha_weight=alpha_weight,
            is_repair=is_repair, weight=weight)

    def __len__(self):
        return len(self.real)

    def close(self):
        close = getattr(self.real, "close", None)
        if callable(close):
            close()

    def random_indices(self, n):
        return self.real.random_indices(n)

    def iter_batches(self, batch_size):
        """透传真实帧批次（逐面统计只用真实帧，修复帧没有对应 GT）。"""
        return self.real.iter_batches(batch_size)

    def set_sample_weights(self, weights):
        """透传给真实帧源：修复帧按固定配额混入，不受权重影响。"""
        self.real.set_sample_weights(weights)
