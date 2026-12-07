"""训练期验证：前景 PSNR / SSIM / LPIPS + 几何初始化段的表面指标。

为什么单走一条推理路径
----------------------
训练态的 `render_fn` 会把 `target_image` 传给光栅化器，让它额外算
`est_color` / `est_weight`（供颜色回写用）。验证只需要颜色与 alpha，
带上 `target_image` 会走一条在 `no_grad` 下容易出错的内核路径
（实测在第 2000 步验证时触发过 CUDA illegal memory access）。

所以这里**不复用** `render_fn`，而是用 `ForwardBundle` 里的 eval 选项
自己跑一次；两边的 ForwardOptions 由同一处（`pipeline/render.py`）产生，
不会出现"训练用一套、验证用另一套"。
"""

from __future__ import annotations

from typing import Callable

import torch

from ..core.metrics import ssim as _ssim
from ..evaluation.defects import HOLE_THRESHOLD
from ..evaluation.protocol import lpips_score as _lpips
from ..training.forward import forward_avatar
from .render import ForwardBundle, SurfaceMaskCache

__all__ = ["make_evaluator"]


def make_evaluator(
    *, avatar, rasterizer, scene, device, make_mesh: Callable, camera,
    stage: str, batch_size: int, eval_frames: int | None,
    sel_ssim: float, sel_lpips: float, sel_frames: int,
    surfaces: SurfaceMaskCache, forwards: ForwardBundle,
    geom_ref: dict | None = None, last_eval: dict | None = None,
    mask_region: str | None = None, masker=None,
) -> Callable:
    """构造 `ValidationHook` 用的 `evaluate(source) -> dict[str, float]`。

    Args:
        eval_frames: 只验证其中 N 帧（等间隔抽样）；`None` = 全部留出集
        sel_ssim / sel_lpips: 组合分系数 `PSNR + w_s·SSIM + w_l·(1−LPIPS)`
        sel_frames: 感知项抽样预算（全量算 LPIPS 太慢）
        surfaces: 表面 mask 缓存（`hard_surface` 阶段统计表面 PSNR/孔洞）
        geom_ref: 跨次验证保留的状态（几何漂移），由调用方持有
        last_eval: 最近一次指标的容器（`save_best` 打印用），由调用方持有
        mask_region: 只在该区域（`head`/`collar`/`torso`）内统计 PSNR。
            分层训练时必须给：躯干层在头部像素上本来就是"没画"，
            全前景 PSNR 会把选模带偏。
        masker: 训练用的 `data.masks.FrameMasks`。给出时验证的 mask 与损失**同源**
            （支撑面外扩 ∩ 前景），否则网格外不参与训练却被计入 PSNR，
            会把指标压到 11 dB 这种量级、把选模带偏。
    """
    state = geom_ref if geom_ref is not None else {}
    options = forwards.hard_eval if stage == "hard_surface" else forwards.base_eval

    @torch.no_grad()
    def evaluate(source) -> dict[str, float]:
        total, n = 0.0, 0
        surf_psnr, surf_hole = 0.0, 0.0
        do_ssim = float(sel_ssim) > 0
        do_lpips = float(sel_lpips) > 0
        perc_budget = int(sel_frames) if (do_ssim or do_lpips) else 0
        perc_seen = 0
        ssim_sum, lpips_sum, ssim_n, lpips_n = 0.0, 0.0, 0, 0

        # 逐批验证：`list()` 会把整个留出集（1000×512² RGBA）压进内存，
        # 这是 unified 训练在 500 步验证时 OOM 的直接原因。
        limit = int(eval_frames) if eval_frames and eval_frames > 0 else None
        batches = source.iter_batches(max(1, batch_size), limit=limit)
        if limit is not None:
            # 数据源可能忽略 limit（测试替身/自定义源）；这里按批数再兜一层。
            import itertools
            import math

            want = max(1, math.ceil(limit / max(1, batch_size)))
            batches = itertools.islice(batches, want)

        for batch in batches:
            mesh = make_mesh(batch.mesh)
            bg = torch.zeros(batch.image.shape[0], 3, 1, 1, device=device)
            out = forward_avatar(
                avatar, rasterizer, mesh, batch.blend_weight.to(device),
                camera, bg, options=options).out
            pred = out.color
            tgt = batch.image.to(device)
            mask = batch.mask.to(device)
            if masker is not None and getattr(batch, "indices", None) is not None:
                mask = mask & masker.stack(batch.indices, device=device)
            regions = getattr(batch, "regions", None)
            if mask_region is not None and regions is not None:
                weight = getattr(regions, mask_region, None)
                if weight is not None:
                    mask = mask & (weight.to(mask.device) > 0.5)
            mse = (((pred - tgt) ** 2) * mask).sum() / (mask.sum() * 3).clamp(min=1)
            total += float(10.0 * torch.log10(1.0 / mse.clamp(min=1e-10))) * len(batch)
            n += len(batch)

            if perc_seen < perc_budget:
                # 权重为 0 的感知项不计算、也不加载模型（LPIPS 很贵）。
                import numpy as np
                img_np = (pred.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
                          * 255.0).astype(np.uint8)
                tgt_np = (tgt.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
                          * 255.0).astype(np.uint8)
                msk_np = mask[:, 0].cpu().numpy().astype(bool)
                for j in range(int(img_np.shape[0])):
                    if perc_seen >= perc_budget:
                        break
                    if do_ssim:
                        v = _ssim(img_np[j], tgt_np[j], msk_np[j])
                        if v is not None:
                            ssim_sum += float(v)
                            ssim_n += 1
                    if do_lpips:
                        l = _lpips(img_np[j], tgt_np[j])
                        if l is not None:
                            lpips_sum += float(l)
                            lpips_n += 1
                    perc_seen += 1

            if stage == "hard_surface":
                # 几何初始化只负责 FLAME 表面那一片：mask 内 PSNR 会被头发/
                # 衣服拖住，不能反映"壳做得好不好"。
                surf = surfaces.stack(batch) & mask
                mse_s = (((pred - tgt) ** 2) * surf).sum() \
                    / (surf.sum() * 3).clamp(min=1)
                surf_psnr += float(
                    10.0 * torch.log10(1.0 / mse_s.clamp(min=1e-10))) * len(batch)
                surf_hole += float(
                    (out.alpha < HOLE_THRESHOLD)[surf].float().mean()) * len(batch)

        metrics: dict[str, float] = {"psnr": total / max(1, n)}
        score = metrics["psnr"]
        if ssim_n:
            metrics["ssim"] = ssim_sum / ssim_n
            score += float(sel_ssim) * metrics["ssim"]
        if lpips_n:
            metrics["lpips"] = lpips_sum / lpips_n
            score += float(sel_lpips) * (1.0 - metrics["lpips"])
        # 选模型/早停用；权重全 0 时退化为 PSNR。
        metrics["score"] = score
        if stage == "hard_surface":
            metrics["psnr_surface"] = surf_psnr / max(1, n)
            metrics["surface_hole"] = surf_hole / max(1, n)
            # "初始化是否定型"：几何参数每次验证之间还在挪多少（mm）。
            geom = (avatar.xyz.detach().clone(), avatar.scaling.detach().clone())
            off_mm = avatar.xyz.detach().norm(dim=-1) * 1000.0
            metrics["offset_mean_mm"] = float(off_mm.mean())
            metrics["offset_p99_mm"] = float(off_mm.quantile(0.99))
            prev = state.get("prev")
            if prev is not None:
                d_xyz = float((geom[0] - prev[0]).norm(dim=-1).mean()) * 1000.0
                d_sc = float((geom[1] - prev[1]).abs().mean()) * 1000.0
                metrics["geom_drift_mm"] = d_xyz
                metrics["scale_drift_mm"] = d_sc
                # EarlyStopping 越大越好：取负号
                metrics["geom_settled"] = -d_xyz
            state["prev"] = geom
        if last_eval is not None:
            last_eval.clear()
            last_eval.update(metrics)
        return metrics

    return evaluate
