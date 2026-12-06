"""目标函数：把若干损失项按权重组合，并返回**每项的值**。

设计要点：

- 各项权重是 `Objective` 的字段（配置），不是代码里的分支
- 返回值带分项，日志与报告直接用它，不必重算
- `mask` 一律可选：背景不可信时把背景排除（在线更新、白底合成图都靠它）
- 分阶段启用（例如 LPIPS 到某一步再开）由 `lpips_from` 表达

已实现的项：

| 项 | 作用 | 备注 |
|---|---|---|
| `l1` | 主损失 | 对离群像素稳健 |
| `ssim` | 结构相似度 | 用 `fused_ssim`（submodule 里有），比手写实现快 |
| `lpips` | 感知损失 | 默认关；开启时按需加载 VGG 权重 |
| `alpha` | 不透明度对齐 | 合成数据/白底图有用 |
| `sparsity` | 驱动基稀疏 | 让 K 个基各管一块，避免互相抵消 |
| `orth` | 基正交 | 减少基之间冗余 |
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..core.regions import RegionWeights
from .losses import local_ssim_loss, weighted_l1


def _as_mask(mask: torch.Tensor | None, ref: torch.Tensor) -> torch.Tensor | None:
    """把 mask 规整到 `[B,1,H,W]` 的 bool；`None` 原样返回。"""
    if mask is None:
        return None
    m = mask
    if m.ndim == 2:
        m = m[None, None]
    elif m.ndim == 3:
        m = m[:, None] if m.shape[0] == ref.shape[0] else m[None]
    if m.shape[0] == 1 and ref.shape[0] > 1:
        m = m.expand(ref.shape[0], -1, -1, -1)
    if m.dtype != torch.bool:
        m = m > 0.5
    return m


def _ssim(pred: torch.Tensor, target: torch.Tensor,
          mask: torch.Tensor | None) -> torch.Tensor:
    """`1 - SSIM`（纯 PyTorch 局部窗口）。

    **不使用 `fused_ssim`**：该算子的 backward 在本机构建上与光栅化 backward
    同进程时会触发 CUDA illegal memory access（2026-11-11 实测）。
    """
    return local_ssim_loss(pred, target, mask)


@dataclass
class Objective:
    """加权损失。

    Attributes:
        l1 / ssim / lpips / alpha: 各项权重；0 表示不计算（省时间）
        mask_weight: mask 外像素的权重（0 = 完全不看背景）
        lpips_from: 第几步开始启用 LPIPS（前几步颜色还没成形，感知损失意义不大）
    """

    l1: float = 1.0
    ssim: float = 0.0
    lpips: float = 0.0
    alpha: float = 0.0
    # 新视角几何监督（默认 0 = 关闭；由 train.py 按配置打开）
    nv_hole: float = 0.0
    nv_spill: float = 0.0
    # 几何初始化阶段：直接在真实视角的 FLAME 支撑面上约束 alpha 覆盖/外溢
    surface_spill: float = 0.0
    surface_point: float = 0.0
    surface_normal: float = 0.0
    surface_scale: float = 0.0
    surface_size: float = 0.0
    surface_iso: float = 0.0
    surface_outside: float = 0.0
    surface_bg: float = 0.0
    # 焊接统一模型：按绑定域的分区监督（head-bound 只在上半区、torso-bound 只在下半区）
    domain_head: float = 0.0
    domain_torso: float = 0.0
    # 纯头层颈根保护：颈线以下 alpha 压到 0（training-time，不是后处理）
    neck_spill: float = 0.0
    # 区域化光度损失：head / collar / torso 三块**各自归一化**后加权。
    # 三者之和会被归一化成 1，所以"打开分区"不会改变整体损失量级。
    # 全 0 = 关闭（走整幅 mask 的旧路径）。
    region_l1: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # 区域化 SSIM 用哪块：head / collar / torso（只算该区）| all=三块各自算
    region_ssim: str = "head"
    # 加密阶段：FLAME 表面内 alpha 要接近实心（防"半透明、透出背面"）
    mask_weight: float = 0.0
    # mask 外 alpha 压到 0（额外项）。一般不需要：alpha 项默认就是**全图**
    # 对齐 GT 前景，已经能压住网格外的高斯；只有在特殊配方里才单独加。
    mask_out: float = 0.0
    # base UV/offset 正则（权重已由 GeometryRegularizer 内部乘好，这里给 1.0）
    geometry: float = 0.0
    # 躯干单独监督（O-only 渲一张图，再在 outside 域内算 L1/SSIM）
    torso_l1: float = 0.0
    torso_ssim: float = 0.0
    # alpha 项是否全图监督（不看 loss_mask）。mask 只该收窄光度项：
    # 一旦 alpha 也被关进 mask，网格外的高斯就拿不到任何梯度、永远飘着。
    alpha_global: bool = True
    lpips_from: int = 20_000
    _lpips_model: object | None = field(default=None, repr=False)

    # ------------------------------------------------------------ 主入口 --

    def __call__(self, *, pred: torch.Tensor, target: torch.Tensor,
                 mask: torch.Tensor | None = None,
                 sample_weight: torch.Tensor | None = None,
                 weight_map: torch.Tensor | None = None,
                 alpha: torch.Tensor | None = None,
                 target_alpha: torch.Tensor | None = None,
                 regions: RegionWeights | None = None,
                 alpha_sample_weight: torch.Tensor | None = None,
                 iteration: int = 0,
                 extras: dict[str, torch.Tensor] | None = None
                 ) -> tuple[torch.Tensor, dict[str, float]]:
        """算总损失。

        Args:
            pred: `[B,3,H,W]` 渲染结果（已叠背景）
            target: `[B,3,H,W]` 目标图
            mask: `[B,1,H,W]` 前景掩码；`None` 表示全图
            weight_map: `[B,1,H,W]` 逐像素权重；用于"只在缺陷区域监督"
            alpha: `[B,1,H,W]` 渲染的不透明度
            target_alpha: `[B,1,H,W]` 目标掩码（作为不透明度监督）
            regions: `RegionWeights`；给出且 `region_l1` 非全 0 时，L1 按
                头/颈带/躯干**各自归一化**后加权（见 `_region_l1`）
            iteration: 当前步（用于 LPIPS 的启用时机）
            extras: 额外的正则项，如 `{"sparsity": ..., "orth": ...}`

        Returns:
            `(total, parts)`，`parts` 是各项的**标量值**（用于日志）
        """
        if target.device != pred.device:
            raise RuntimeError(
                f"pred 在 {pred.device}，target 在 {target.device}；"
                "数据源与训练设备不一致 —— 应由 Trainer 统一搬到训练设备")
        m = _as_mask(mask, pred)
        parts: dict[str, float] = {}
        total = pred.new_zeros(())

        region_l1 = self._region_l1(pred, target, m, sample_weight,
                                    weight_map, regions)
        if self.l1 > 0:
            if region_l1 is not None:
                v, region_parts = region_l1
                total = total + self.l1 * v
                parts["l1"] = float(v.detach())
                parts.update(region_parts)
            else:
                v = weighted_l1(pred, target, m, self.mask_weight,
                                sample_weight, weight_map=weight_map)
                total = total + self.l1 * v
                parts["l1"] = float(v.detach())

        if self.ssim > 0:
            if regions is not None and self.region_ssim == "all":
                v = self._region_ssim(pred, target, m, regions)
            elif regions is not None and self.region_ssim in (
                    "head", "collar", "torso"):
                w = getattr(regions, self.region_ssim)
                w = w > 0.5
                v = _ssim(pred, target, w if m is None else (m & w))
            else:
                v = _ssim(pred, target, m)
            total = total + self.ssim * v
            parts["ssim"] = float(v.detach())

        if self.lpips > 0 and iteration >= self.lpips_from:
            v = self._lpips(pred, target, m)
            total = total + self.lpips * v
            parts["lpips"] = float(v.detach())

        for key in ("nv_hole", "nv_spill", "surface_spill",
                    "surface_point", "surface_normal", "surface_scale",
                    "surface_size", "surface_iso", "surface_outside",
                    "surface_bg", "domain_head", "domain_torso", "neck_spill",
                    "mask_out", "geometry"):
            if extras and key in extras:
                weight = float(getattr(self, key, 0.0))
                if weight > 0:
                    v = extras[key]
                    total = total + weight * v
                    parts[key] = float(v.detach())

        if self.alpha > 0 and alpha is not None and target_alpha is not None:
            ta = target_alpha.to(alpha.dtype)
            if alpha_sample_weight is not None:
                # 逐样本 alpha 权重（真实帧=1，修复帧=repair_alpha_weight）。
                # 先算每个样本自己的平均误差，再按 alpha 权重 × 退火权重平均：
                # 否则前景面积不同的样本会按像素数抢梯度，修复帧一大就压过真实帧。
                per = (alpha - ta).abs().flatten(1).mean(dim=1)
                w = alpha_sample_weight.to(per.dtype).reshape(-1)
                if sample_weight is not None:
                    sw = sample_weight.to(per.dtype).reshape(-1)
                    if sw.numel() == w.numel():
                        w = w * sw
                if float(w.sum()) <= 0:
                    v = alpha.new_zeros(())
                else:
                    v = (per * w).sum() / w.sum()
            elif self.alpha_global:
                v = weighted_l1(alpha, ta, None, 0.0, sample_weight)
            else:
                v = weighted_l1(alpha, ta, m, self.mask_weight, sample_weight)
            total = total + self.alpha * v
            parts["alpha"] = float(v.detach())

        for name, value in (extras or {}).items():
            if name in ("nv_hole", "nv_spill", "surface_spill",
                        "surface_point", "surface_normal", "surface_scale",
                    "surface_size", "surface_iso", "surface_outside",
                    "surface_bg", "mask_out"):
                continue  # 已在上面按字段处理，避免重复计入
            weight = getattr(self, name, 0.0)
            if weight > 0:
                total = total + weight * value
                parts[name] = float(value.detach())

        parts["total"] = float(total.detach())
        return total, parts

    # ------------------------------------------------------------ 内部 --

    def _region_l1(self, pred: torch.Tensor, target: torch.Tensor,
                   m: torch.Tensor | None, sample_weight,
                   weight_map: torch.Tensor | None,
                   regions: RegionWeights | None
                   ) -> tuple[torch.Tensor, dict[str, float]] | None:
        """区域化 L1：每块**自己的分母**，再按系数加权。

        为什么不能用 `weight_map` 一步到位：`weighted_l1` 的分母是权重之和，
        一个整体权重图只能做"再加权"，不能保证三块各自 0.33 的份额；
        而且 SSIM/LPIPS 不吃 `weight_map`，语义会不一致。

        返回 `None` 表示"不启用分区"（调用方走旧路径）。
        """
        coefs = tuple(float(c) for c in self.region_l1)
        if regions is None or not any(c > 0 for c in coefs):
            return None
        if regions.batch_size != int(pred.shape[0]):
            raise ValueError(
                f"区域权重 batch {regions.batch_size} 与损失 batch "
                f"{int(pred.shape[0])} 不一致")
        base = m.to(pred.dtype) if m is not None else torch.ones_like(pred[:, :1])
        if weight_map is not None:
            base = base * weight_map.to(pred.dtype)
        blocks = ((regions.head, "head"), (regions.collar, "collar"),
                  (regions.torso, "torso"))
        values: list[torch.Tensor] = []
        active: list[float] = []
        parts: dict[str, float] = {}
        for (w, name), coef in zip(blocks, coefs):
            if coef <= 0:
                continue
            wm = w.to(pred.dtype) * base
            mass = float(wm.sum())
            if mass < 1.0:        # 这一块在本批里没有有效像素
                continue
            v = weighted_l1(pred, target, None, 0.0, sample_weight,
                            weight_map=wm)
            values.append(v * coef)
            active.append(coef)
            parts[f"l1_{name}"] = float(v.detach())
        if not values:
            return None
        total_active = sum(active)
        return torch.stack(values).sum() / total_active, parts

    def _region_ssim(self, pred: torch.Tensor, target: torch.Tensor,
                     m: torch.Tensor | None,
                     regions: RegionWeights) -> torch.Tensor:
        """三块 SSIM 的等权平均（`region_ssim="all"`）。"""
        base = m if m is not None else torch.ones_like(pred[:, :1])
        vals = []
        for w in (regions.head, regions.collar, regions.torso):
            mk = base & (w > 0.5)
            if int(mk.sum()) < 64:
                continue
            vals.append(_ssim(pred, target, mk))
        if not vals:
            return _ssim(pred, target, m)
        return torch.stack(vals).mean()

    def _lpips(self, pred: torch.Tensor, target: torch.Tensor,
               mask: torch.Tensor | None) -> torch.Tensor:
        import lpips as lpips_lib

        if self._lpips_model is None:
            model = lpips_lib.LPIPS(net="vgg").to(pred.device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self._lpips_model = model
        p, t = pred, target
        if mask is not None:
            # LPIPS 没有 mask 参数；用 target 填外面，避免背景干扰
            p = torch.where(mask, p, t)
        return self._lpips_model(p * 2 - 1, t * 2 - 1).mean()

    @classmethod
    def rgba_avatar_defaults(cls) -> "Objective":
        """完整训练默认：只有 L1，但**背景也参与**（`mask_weight=1`）。

        为什么背景必须参与：只在前景 mask 内算损失时，落在人像之外的
        高斯完全拿不到梯度 —— 它们的位置/颜色会在训练中漂移，推理时表现
        为"头周围出现大片发散的高斯球"。把背景一起监督（渲染背景色已知），
        这些高斯会被压成透明或被拉回目标颜色。

        代价是背景预测不完全准时会带来一点噪声；用 `mask_weight < 1`
        可以折中（例如 0.2）。
        """
        return cls(l1=1.0, ssim=0.0, lpips=0.0, alpha=0.0, mask_weight=1.0)

    @classmethod
    def appearance_only(cls, *, l1: bool = True, mask_weight: float = 0.0
                        ) -> "Objective":
        """在线微调用：只有像素 L1（+可选 mask）。"""
        return cls(l1=1.0 if l1 else 0.0, mask_weight=mask_weight)
