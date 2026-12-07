"""区域化损失：三块各自归一化、加权、批量不匹配时报错。不需要 GPU。"""

from __future__ import annotations

import torch

from live3dgsavatar.core.regions import weights_from_rows
from live3dgsavatar.training.objectives import Objective


def _setup(h=8, w=8, seam=4, band=2.0):
    """上半（行<seam）= 头，下半 = 躯干，中间一条过渡带。"""
    rows = torch.full((1, w), float(seam))
    weights = weights_from_rows(rows, h, w, band_px=band)
    pred = torch.zeros(1, 3, h, w)
    target = torch.zeros(1, 3, h, w)
    # 头区误差 0，躯干区误差 1
    target[:, :, seam:, :] = 1.0
    mask = torch.ones(1, 1, h, w, dtype=torch.bool)
    return pred, target, mask, weights


def test_regions_disabled_matches_legacy_path() -> None:
    pred, target, mask, _ = _setup()
    obj = Objective(l1=1.0, ssim=0.0)
    legacy, _ = obj(pred=pred, target=target, mask=mask)
    same, parts = obj(pred=pred, target=target, mask=mask, regions=None)
    assert torch.allclose(legacy, same)
    assert "l1_head" not in parts


def test_region_weights_change_total_loss() -> None:
    pred, target, mask, w = _setup()
    # 只有躯干误差：加大头区权重会**降低**总损失（头区误差为 0）
    torso_heavy = Objective(l1=1.0, region_l1=(0.1, 0.0, 0.9))
    head_heavy = Objective(l1=1.0, region_l1=(0.9, 0.0, 0.1))
    a, pa = torso_heavy(pred=pred, target=target, mask=mask, regions=w)
    b, pb = head_heavy(pred=pred, target=target, mask=mask, regions=w)
    assert float(a) > float(b)
    assert "l1_head" in pa and "l1_torso" in pa
    assert float(pa["l1_head"]) < 1e-6
    assert float(pa["l1_torso"]) > 0.9


def test_region_loss_is_average_not_area_sum() -> None:
    """两个区域面积差 4 倍，但等权时损失应是两者误差的算术平均。"""
    h, w, seam = 10, 4, 2          # 头区 2 行、躯干区 8 行
    weights = weights_from_rows(torch.full((1, w), float(seam)), h, w,
                                band_px=0.0)
    pred = torch.zeros(1, 3, h, w)
    target = torch.zeros(1, 3, h, w)
    target[:, :, seam:, :] = 0.5   # 躯干误差 0.5，头区 0
    mask = torch.ones(1, 1, h, w, dtype=torch.bool)
    obj = Objective(l1=1.0, region_l1=(1.0, 0.0, 1.0))
    total, parts = obj(pred=pred, target=target, mask=mask, regions=weights)
    # (0 + 0.5) / 2 = 0.25；若按面积加权会得到 ~0.4
    assert abs(float(total) - 0.25) < 0.02, f"实际 {float(total):.4f}"
    assert abs(float(parts["l1_torso"]) - 0.5) < 0.02


def test_empty_region_is_skipped_and_reweighted() -> None:
    pred, target, mask, w = _setup()
    mask_no_torso = mask.clone()
    mask_no_torso[:, :, 5:, :] = False     # 躯干区完全无有效像素
    obj = Objective(l1=1.0, region_l1=(1.0, 0.0, 1.0))
    total, parts = obj(pred=pred, target=target, mask=mask_no_torso, regions=w)
    # 头区误差 0 → 只剩头区，总损失应为 0（而不是 0.5）
    assert float(total) < 1e-5
    assert "l1_torso" not in parts


def test_region_batch_mismatch_raises() -> None:
    pred, target, mask, w = _setup()
    w2 = weights_from_rows(torch.full((2, 8), 4.0), 8, 8, band_px=2.0)
    obj = Objective(l1=1.0, region_l1=(1.0, 0.0, 0.0))
    try:
        obj(pred=pred, target=target, mask=mask, regions=w2)
    except ValueError:
        return
    raise AssertionError("batch 不一致应报错")


def test_region_ssim_head_runs() -> None:
    pred, target, mask, w = _setup()
    obj = Objective(l1=0.0, ssim=1.0, region_ssim="head")
    total, parts = obj(pred=pred, target=target, mask=mask, regions=w)
    assert torch.isfinite(total)
    assert "ssim" in parts


def test_region_ssim_all_runs() -> None:
    pred, target, mask, w = _setup()
    obj = Objective(l1=0.0, ssim=1.0, region_ssim="all")
    total, parts = obj(pred=pred, target=target, mask=mask, regions=w)
    assert torch.isfinite(total)
    assert "ssim" in parts


# ------------------------------------------------------- 训练循环集成（CPU） --

def test_trainer_passes_batch_regions_into_objective() -> None:
    """Batch.regions 必须真的走到 Objective（否则区域损失是死代码）。"""
    from types import SimpleNamespace

    from live3dgsavatar.training.objectives import Objective
    from live3dgsavatar.training.plans import ParameterPlan
    from live3dgsavatar.training.trainer import Trainer

    h, w = 8, 8
    regions = weights_from_rows(torch.full((2, w), 4.0), h, w, band_px=2.0)
    color = torch.nn.Parameter(torch.zeros(1, 3, 1, 1))
    target = torch.ones(2, 3, h, w)

    class _Src:
        def random_batch(self, n):
            return SimpleNamespace(
                mesh=torch.zeros(n, 4, 3),
                blend_weight=torch.zeros(n, 129),
                image=target,
                mask=torch.ones(n, 1, h, w, dtype=torch.bool),
                regions=regions,
            )

        def iter_batches(self, batch_size, shuffle=False, limit=None):
            yield self.random_batch(batch_size)

        def __len__(self):
            return 10

    def render_fn(mesh, weight, batch, it):
        return SimpleNamespace(
            color=color.expand(batch.image.shape[0], 3, h, w),
            alpha=torch.ones(batch.image.shape[0], 1, h, w))

    obj = Objective(l1=1.0, ssim=0.0, region_l1=(1.0, 0.0, 1.0))
    trainer = Trainer(source=_Src(), plan=ParameterPlan.appearance_only(
        with_opacity=False), objective=obj, render_fn=render_fn,
        params={"f_dc": color}, iterations=1, batch_size=2, device="cpu")
    report = trainer.run()
    assert "l1_head" in report.last_parts
    assert "l1_torso" in report.last_parts
    # 颜色应当被推动（说明梯度确实回传了）
    assert float(color.detach().abs().sum()) > 0.0
