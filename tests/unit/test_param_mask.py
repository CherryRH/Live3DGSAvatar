"""参数行掩码测试（**不需要 GPU**）。

统一模型里"这一行属于谁"决定冻什么：验证掩码边界、梯度只清掩码行、
以及加密封裂改变集合大小时掩码会重建（否则会索引到错的形状）。
"""

from __future__ import annotations

import pytest
import torch

from live3dgsavatar.core.avatar import AvatarConfig, GaussianAvatar
from live3dgsavatar.core.deform.bind import Binding
from live3dgsavatar.training.param_mask import (OffsetCap, OpacityFloor,
                                                RowFreezer, ScaleCap, chain,
                                                freeze_rows, static_rows,
                                                zero_column_grads,
                                                zero_row_grads)


def _avatar(face_ids: list[int], k: int = 2) -> GaussianAvatar:
    n = len(face_ids)
    binding = Binding(
        face_id=torch.tensor(face_ids, dtype=torch.long),
        face_bary=torch.tensor([[1.0, 0.0, 0.0]] * n),
        valid_mask=torch.ones(n, dtype=torch.bool))
    return GaussianAvatar(
        AvatarConfig(tex_size=8, num_basis_in=8, num_basis_blend=k,
                     mlp_hidden=()), binding)


def _full_grads(avatar: GaussianAvatar) -> None:
    for name in ("xyz", "scaling", "rotation", "color", "opacity",
                 "xyz_b", "rotation_b", "color_b"):
        param = getattr(avatar, name)
        param.grad = torch.ones_like(param)


def test_static_rows_marks_faces_after_flame_block() -> None:
    ids = torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.long)
    mask = static_rows(ids, n_flame_faces=2)
    assert mask.tolist() == [False, False, False, False, False, True]
    # 没有静态段时全 False；全是静态段时全 True
    assert not bool(static_rows(ids, n_flame_faces=3).any())
    assert bool(static_rows(ids, n_flame_faces=0).all())


def test_static_rows_rejects_negative_face_count() -> None:
    with pytest.raises(ValueError):
        static_rows(torch.zeros(3, dtype=torch.long), n_flame_faces=-1)


def test_zero_row_grads_only_touches_masked_rows() -> None:
    avatar = _avatar([0, 0, 1, 1])
    _full_grads(avatar)
    mask = static_rows(avatar.binding_face_id, n_flame_faces=1)
    touched = zero_row_grads(avatar, mask)
    assert touched == 3
    for name in ("xyz", "scaling", "rotation"):
        grad = getattr(avatar, name).grad
        assert float(grad[mask].abs().sum()) == 0.0
        assert float(grad[~mask].abs().sum()) == float(grad[~mask].numel())


def test_zero_column_grads_uses_gaussian_axis() -> None:
    avatar = _avatar([0, 0, 1, 1], k=2)
    _full_grads(avatar)
    mask = static_rows(avatar.binding_face_id, n_flame_faces=1)
    touched = zero_column_grads(avatar, mask)
    assert touched == 3
    for name in ("xyz_b", "rotation_b", "color_b"):
        grad = getattr(avatar, name).grad
        assert grad.shape[:2] == (2, 4)
        assert float(grad[:, mask].abs().sum()) == 0.0
        assert float(grad[:, ~mask].abs().sum()) > 0.0


def test_freeze_rows_covers_geometry_and_basis() -> None:
    avatar = _avatar([0, 0, 1], k=2)
    _full_grads(avatar)
    mask = static_rows(avatar.binding_face_id, n_flame_faces=1)
    assert freeze_rows(avatar, mask) == 6
    # 颜色/不透明度**不**冻结：静态段只学外观
    for name in ("color", "opacity"):
        assert float(getattr(avatar, name).grad.abs().sum()) > 0.0


def test_row_freezer_rebuilds_mask_when_collection_grows() -> None:
    avatar = _avatar([0, 0, 1], k=2)
    calls: list[int] = []

    def mask_fn(a):
        calls.append(int(a.num_gaussians))
        return torch.arange(int(a.num_gaussians)) >= 1

    freezer = RowFreezer(avatar, mask_fn,
                         on_rebuild=lambda m: calls.append(-int(m.sum())))
    first = freezer.mask
    assert first.tolist() == [False, True, True]
    assert freezer.count == 2
    # 同一大小不重算
    assert freezer.mask is first
    assert calls == [3, -2]
    # 加密封裂：集合变大，掩码必须重建（长度跟随 num_gaussians）
    avatar.num_gaussians = 5
    grown = freezer.mask
    assert grown.numel() == 5
    assert calls == [3, -2, 5, -4]


def test_row_freezer_clears_grads_on_call() -> None:
    avatar = _avatar([0, 0, 1], k=2)
    _full_grads(avatar)
    mask = static_rows(avatar.binding_face_id, n_flame_faces=1)
    freezer = RowFreezer(avatar, lambda a: mask)
    freezer()
    assert float(avatar.xyz.grad[mask].abs().sum()) == 0.0
    assert float(avatar.xyz.grad[~mask].abs().sum()) > 0.0


def test_chain_skips_none_and_keeps_order() -> None:
    seen: list[str] = []
    assert chain(None, None) is None
    single = chain(lambda: seen.append("a"), None)
    assert single is not None
    single()
    assert seen == ["a"]
    both = chain(lambda: seen.append("b"), None, lambda: seen.append("c"))
    both()
    assert seen == ["a", "b", "c"]


def test_scale_cap_clamps_lower_and_upper() -> None:
    avatar = _avatar([0, 0, 1])
    with torch.no_grad():
        avatar.scaling.data.copy_(torch.log(torch.tensor([
            [0.0002, 0.0002, 0.001],     # 切向下界
            [0.003, 0.003, 0.0002],      # 切向上界 + 法向下界
            [0.001, 0.001, 0.001],       # 范围内
        ])))
    cap = ScaleCap(0.002, 0.001, min_tangent=0.0005, min_normal=0.0004)
    cap(avatar)
    scale = avatar.scaling.detach().exp()
    assert torch.allclose(scale[0].cpu(),
                          torch.tensor([0.0005, 0.0005, 0.001]), atol=1e-6)
    assert torch.allclose(scale[1].cpu(),
                          torch.tensor([0.002, 0.002, 0.0004]), atol=1e-6)
    assert torch.allclose(scale[2].cpu(),
                          torch.tensor([0.001, 0.001, 0.001]), atol=1e-6)
    assert cap.clipped == 1
    assert cap.floor_clipped == 2


def test_opacity_floor_clamps_only_low_rows() -> None:
    avatar = _avatar([0, 0, 1])
    with torch.no_grad():
        avatar.opacity.data.copy_(torch.tensor([[-10.0], [0.0], [2.0]]))
    floor = OpacityFloor(0.01)
    floor(avatar)
    p = torch.sigmoid(avatar.opacity.detach()[:, 0])
    assert float(p[0]) == pytest.approx(0.01, abs=1e-6)
    assert float(p[1]) == pytest.approx(0.5)
    assert float(torch.sigmoid(torch.tensor(2.0))) == pytest.approx(float(p[2]))
    assert floor.clipped == 1


def test_offset_cap_projects_back_into_radius() -> None:
    """偏移没有上限时会一路漂：这一步把它拉回半径内。"""
    avatar = _avatar([0, 0, 1])
    with torch.no_grad():
        avatar.xyz.data.copy_(torch.tensor([[0.0, 0.0, 0.0],
                                            [0.03, 0.0, 0.0],
                                            [0.0, 0.002, 0.0]]))
    cap = OffsetCap(0.01)
    cap(avatar)
    lengths = avatar.xyz.data.norm(dim=-1)
    assert float(lengths.max()) <= 0.01 + 1e-6
    assert float(lengths[1]) == pytest.approx(0.01)
    assert float(lengths[2]) == pytest.approx(0.002)      # 没超的不动
    assert cap.clipped == 1


def test_offset_cap_can_be_limited_to_some_rows() -> None:
    avatar = _avatar([0, 0, 1])
    with torch.no_grad():
        avatar.xyz.data.copy_(torch.tensor([[0.03, 0.0, 0.0],
                                            [0.03, 0.0, 0.0],
                                            [0.03, 0.0, 0.0]]))
    cap = OffsetCap(0.01, mask=torch.tensor([True, False, False]))
    cap(avatar)
    lengths = avatar.xyz.data.norm(dim=-1)
    assert float(lengths[0]) == pytest.approx(0.01)
    assert float(lengths[1]) == pytest.approx(0.03)       # 不在掩码里，原样
    assert cap.clipped == 1


def test_offset_cap_disabled_is_noop() -> None:
    avatar = _avatar([0, 0, 1])
    with torch.no_grad():
        avatar.xyz.data.copy_(torch.tensor([[0.03, 0.0, 0.0]] * 3))
    OffsetCap(0.0)(avatar)
    assert float(avatar.xyz.data.norm(dim=-1)[0]) == pytest.approx(0.03)


def test_offset_bound_clamps_normal_and_tangent() -> None:
    from live3dgsavatar.training.param_mask import OffsetBound

    avatar = _avatar([0, 0, 1])
    with torch.no_grad():
        avatar.xyz.data.copy_(torch.tensor([
            [0.0, 0.0, 0.005],          # 法向超 2mm
            [0.01, 0.0, 0.0],           # 切向超 3mm
            [0.002, 0.001, 0.001],      # 不超
        ]))
    bound = OffsetBound(0.002, 0.003)
    bound(avatar)
    xyz = avatar.xyz.data
    assert float(xyz[0, 2]) == pytest.approx(0.002)
    assert float(xyz[1, :2].norm()) == pytest.approx(0.003)
    assert torch.allclose(xyz[2], torch.tensor([0.002, 0.001, 0.001]))
    assert bound.clipped >= 2


def test_offset_bound_can_be_limited_to_some_rows_and_basis() -> None:
    from live3dgsavatar.training.param_mask import OffsetBound

    avatar = _avatar([0, 0, 1])
    with torch.no_grad():
        avatar.xyz.data.fill_(0.01)
        avatar.xyz_b.data.fill_(0.01)
    bound = OffsetBound(0.002, 0.003,
                        mask=torch.tensor([True, False, False]))
    bound(avatar)
    assert float(avatar.xyz.data[0, 2]) == pytest.approx(0.002)
    assert float(avatar.xyz.data[1, 2]) == pytest.approx(0.01)
    assert float(avatar.xyz_b.data[:, 0, 2].abs().max()) == pytest.approx(0.002)
    assert float(avatar.xyz_b.data[:, 1, 2].abs().max()) == pytest.approx(0.01)


def test_offset_bound_disabled_is_noop() -> None:
    from live3dgsavatar.training.param_mask import OffsetBound

    avatar = _avatar([0, 0, 1])
    with torch.no_grad():
        avatar.xyz.data.fill_(0.03)
    bound = OffsetBound(0.0, 0.0)
    bound(avatar)
    assert float(avatar.xyz.data.abs().max()) == pytest.approx(0.03)


def test_offset_bound_works_inside_post_step_chain() -> None:
    from live3dgsavatar.training.param_mask import OffsetBound, chain

    avatar = _avatar([0, 0, 1])
    with torch.no_grad():
        avatar.xyz.data.fill_(0.01)
    bound = OffsetBound(0.002, 0.003, avatar=avatar)
    step = chain(bound)
    step()
    assert float(avatar.xyz.data[:, 2].abs().max()) == pytest.approx(0.002)
