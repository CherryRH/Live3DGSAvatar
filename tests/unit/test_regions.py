"""区域权重与分层合成：接缝语义、互补性、合成公式。不需要 GPU。"""

from __future__ import annotations

import torch

from live3dgsavatar.core.regions import (
    RegionSpec,
    RegionWeights,
    polyline_rows,
    region_masks_from_weights,
    weights_from_polyline,
    weights_from_rows,
)
from live3dgsavatar.core.render.composite import composite_layers
from live3dgsavatar.core.types import RenderOutput
from live3dgsavatar.data.region_masks import RegionMasks, weights_from_support
from live3dgsavatar.data.region_support import head_support


def _weights_sum_to_one(w: RegionWeights) -> torch.Tensor:
    return w.head + w.collar + w.torso


# ------------------------------------------------------------------ 权重语义 --

def test_weights_are_complementary_everywhere() -> None:
    rows = torch.full((2, 8), 6.0)
    w = weights_from_rows(rows, 12, 8, band_px=4.0)
    total = _weights_sum_to_one(w)
    assert torch.allclose(total, torch.ones_like(total), atol=1e-5)
    assert w.head.min() >= -1e-6 and w.head.max() <= 1.0 + 1e-6
    assert w.torso.min() >= -1e-6 and w.torso.max() <= 1.0 + 1e-6
    assert w.collar.min() >= -1e-6 and w.collar.max() <= 1.0 + 1e-6


def test_head_above_torso_below_and_half_at_seam() -> None:
    rows = torch.full((1, 4), 5.0)
    w = weights_from_rows(rows, 11, 4, band_px=4.0)
    h = w.head[0, 0, :, 0]        # 单列，沿高度
    t = w.torso[0, 0, :, 0]
    c = w.collar[0, 0, :, 0]
    assert float(h[0]) > 0.99          # 顶行：头
    assert float(t[-1]) > 0.99         # 底行：躯干
    # 接缝行：左中右三者的份额都落在 collar 上（head=torso=0），
    # 这是"过渡带峰值在接缝上"的定义
    assert abs(float(h[5])) < 1e-4
    assert abs(float(t[5])) < 1e-4
    assert float(c[5]) > 0.99


def test_band_zero_is_hard_boundary() -> None:
    rows = torch.full((1, 2), 3.0)
    w = weights_from_rows(rows, 6, 2, band_px=0.0)
    assert float(w.collar.max()) == 0.0
    assert torch.allclose(w.head + w.torso, torch.ones_like(w.head))


def test_outside_top_falls_back_to_highest_row() -> None:
    # 折线只覆盖中间两列；两侧列应退回折线最高行（图像最上方）
    poly = torch.tensor([[[2.0, 8.0], [3.0, 6.0]]])       # x=2..3，行 8→6
    rows, covered = polyline_rows(poly, 6)
    assert bool(covered[0, 0, 2]) and bool(covered[0, 0, 3])
    # 列 0/5 无覆盖 → 退回最高行 6
    assert abs(float(rows[0, 0]) - 6.0) < 1e-5
    assert abs(float(rows[0, 5]) - 6.0) < 1e-5


def test_polyline_takes_lowest_intersection() -> None:
    # 同一列被两段折线覆盖时取更低（行号更大）的交点，避免过早切断头部
    poly = torch.tensor([[[0.0, 2.0], [3.0, 9.0], [0.0, 4.0]]])
    rows, _ = polyline_rows(poly, 4)
    # 列 1 被两段覆盖：y≈4.33（上段）与 y≈5.67（下段），取更低者
    assert float(rows[0, 1]) >= 5.5
    # 列 3 是折线顶点，两段都在 y=9
    assert abs(float(rows[0, 3]) - 9.0) < 1e-4


def test_ignore_outside_marks_columns_as_collar() -> None:
    poly = torch.tensor([[[1.0, 2.0], [2.0, 2.0]]])
    w = weights_from_polyline(poly, 6, 4, band_px=0.0, outside="ignore")
    # 列 0/3 不在折线 x 范围内 → 整列 collar
    assert torch.allclose(w.collar[0, 0, :, 0], torch.ones(6))
    assert torch.allclose(w.head[0, 0, :, 0], torch.zeros(6))
    assert torch.allclose(w.collar[0, 0, :, 3], torch.ones(6))


def test_region_masks_are_mutually_exclusive() -> None:
    rows = torch.linspace(0, 9, 10).view(1, 10)
    w = weights_from_rows(rows, 10, 10, band_px=2.0)
    masks = region_masks_from_weights(w)
    stack = torch.stack([masks["head"], masks["collar"], masks["torso"]])
    # 每个像素恰好属于一类
    assert torch.allclose(stack.sum(dim=0).float(), torch.ones(1, 1, 10, 10))


def test_regionspec_rejects_bad_values() -> None:
    for bad in ({"band_px": -1.0}, {"outside": "middle"}):
        try:
            RegionSpec(**bad)      # type: ignore[arg-type]
        except ValueError:
            continue
        raise AssertionError(f"RegionSpec 应拒绝 {bad}")


def test_regionweights_rejects_mismatched_shapes() -> None:
    a = torch.zeros(1, 1, 4, 4)
    try:
        RegionWeights(head=a, collar=a, torso=torch.zeros(1, 1, 3, 4))
    except ValueError:
        return
    raise AssertionError("形状不一致应报错")


# -------------------------------------------------------------------- 合成 --

def _out(color: torch.Tensor, alpha: torch.Tensor) -> RenderOutput:
    return RenderOutput(color=color, alpha=alpha)


def test_composite_matches_weighted_sum_without_background() -> None:
    b, h, w = 1, 2, 2
    head = _out(torch.ones(b, 3, h, w), torch.ones(b, 1, h, w))
    torso = _out(torch.zeros(b, 3, h, w), torch.zeros(b, 1, h, w))
    rows = torch.full((b, w), 1.0)
    weights = weights_from_rows(rows, h, w, band_px=0.0)
    out = composite_layers(head, torso, weights, background=None)
    # 上半行纯头、下半行纯躯干
    assert torch.allclose(out.color[0, :, 0, :], torch.ones(3, w))
    assert torch.allclose(out.color[0, :, 1, :], torch.zeros(3, w))
    assert torch.allclose(out.alpha[0, 0, 0, :], torch.ones(w))
    assert torch.allclose(out.alpha[0, 0, 1, :], torch.zeros(w))


def test_composite_alpha_is_clamped_in_band() -> None:
    b, h, w = 1, 3, 1
    # 两层在带内都满 alpha：加权和会 >1，必须夹紧
    head = _out(torch.ones(b, 3, h, w), torch.ones(b, 1, h, w))
    torso = _out(torch.ones(b, 3, h, w), torch.ones(b, 1, h, w))
    rows = torch.full((b, w), 1.0)
    weights = weights_from_rows(rows, h, w, band_px=2.0)
    out = composite_layers(head, torso, weights, background=None)
    assert float(out.alpha.max()) <= 1.0 + 1e-6
    assert float(out.alpha.min()) >= 0.0


def test_composite_adds_background_once() -> None:
    b, h, w = 1, 2, 2
    # 两层都完全不透明且颜色为 0.25：合成后不应出现背景
    head = _out(torch.full((b, 3, h, w), 0.25), torch.ones(b, 1, h, w))
    torso = _out(torch.full((b, 3, h, w), 0.25), torch.ones(b, 1, h, w))
    rows = torch.full((b, w), 1.0)
    weights = weights_from_rows(rows, h, w, band_px=0.0)
    bg = torch.tensor([1.0, 0.0, 0.0])
    out = composite_layers(head, torso, weights, background=bg)
    assert torch.allclose(out.color, torch.full((b, 3, h, w), 0.25), atol=1e-6)


def test_composite_background_fills_transparent_area() -> None:
    b, h, w = 1, 1, 1
    head = _out(torch.zeros(b, 3, h, w), torch.zeros(b, 1, h, w))
    torso = _out(torch.zeros(b, 3, h, w), torch.zeros(b, 1, h, w))
    weights = weights_from_rows(torch.full((b, w), 0.0), h, w, band_px=0.0)
    bg = torch.tensor([0.2, 0.4, 0.6])
    out = composite_layers(head, torso, weights, background=bg)
    assert torch.allclose(out.color[0, :, 0, 0], bg)


def test_composite_rejects_shape_mismatch() -> None:
    head = _out(torch.zeros(1, 3, 4, 4), torch.zeros(1, 1, 4, 4))
    torso = _out(torch.zeros(1, 3, 3, 4), torch.zeros(1, 1, 3, 4))
    weights = weights_from_rows(torch.zeros(1, 4), 4, 4, band_px=0.0)
    try:
        composite_layers(head, torso, weights)
    except ValueError:
        return
    raise AssertionError("形状不一致应报错")


def test_composite_does_not_dip_in_band() -> None:
    """带内 head+torso<1（collar 占了一份）时不能塌出暗环。

    三个区域权重相加恒为 1，但合成只有两层：必须把 collar 的份额对半
    摊回两层。否则过渡带里 alpha/颜色都会掉一块，表现是"脖子上有一圈暗环"。
    """
    b, h, w = 1, 21, 1
    head = _out(torch.ones(b, 3, h, w), torch.ones(b, 1, h, w))
    torso = _out(torch.zeros(b, 3, h, w), torch.ones(b, 1, h, w))
    weights = weights_from_rows(torch.full((b, w), 10.0), h, w, band_px=6.0)
    out = composite_layers(head, torso, weights, background=None)
    # 两层都不透明 → 合成后每一行都必须不透明（没有洞、没有半透明带）
    assert float(out.alpha.min()) > 1.0 - 1e-5
    # 颜色沿高度单调过渡（不出现回弹）
    col = out.color[0, 0, :, 0]
    assert bool((col[1:] <= col[:-1] + 1e-6).all())


def test_over_background_does_not_double_colour() -> None:
    """单层预览必须是 C + bg·(1−A)，不能把同一层叠两次。"""
    from live3dgsavatar.core.render.composite import over_background

    b, h, w = 1, 2, 2
    layer = _out(torch.full((b, 3, h, w), 0.4), torch.ones(b, 1, h, w))
    bg = torch.tensor([0.0, 0.0, 0.0])
    out = over_background(layer, bg)
    assert torch.allclose(out.color, torch.full((b, 3, h, w), 0.4), atol=1e-6)
    # 半透明处背景按 (1−A) 补进来
    # 预乘色 C=0.25、A=0.5（等价于原色 0.5 半透明）叠白底：0.25+0.5=0.75
    half = _out(torch.full((b, 3, h, w), 0.25), torch.full((b, 1, h, w), 0.5))
    out2 = over_background(half, torch.tensor([1.0, 1.0, 1.0]))
    assert torch.allclose(out2.color, torch.full((b, 3, h, w), 0.75), atol=1e-6)


def test_head_coverage_override_wins_where_head_is_opaque() -> None:
    """头层覆盖到的地方优先：头转时固定接缝会把躯干糊到脸上。"""
    b, h, w = 1, 8, 8
    # 接缝在 4：上半头区、下半躯干区
    weights = weights_from_rows(torch.full((b, w), 4.0), h, w, band_px=0.0)
    head = _out(torch.zeros(b, 3, h, w), torch.zeros(b, 1, h, w))
    # 头层实际覆盖了下半区（模拟头转过来）
    head.alpha[:, :, 4:, :] = 1.0
    torso = _out(torch.ones(b, 3, h, w), torch.ones(b, 1, h, w))
    out = composite_layers(head, torso, weights, background=None,
                           head_coverage=True)
    # 下半区应由"头层"（黑）覆盖，而不是躯干（白）
    assert float(out.color[0, :, 5, :].max()) < 1e-5
    # 不开启时仍由躯干覆盖
    out2 = composite_layers(head, torso, weights, background=None)
    assert float(out2.color[0, :, 5, :].min()) > 0.99


# ------------------------------------------------- 几何 support（头区掩码） --

def _quad_and_camera():
    """相机前方 1 m 处一块 0.4×0.4 的方片，投到图像中间约 200×200 像素。"""
    import numpy as np

    verts = np.array([[-0.2, -0.2, 1.0], [0.2, -0.2, 1.0],
                      [0.2, 0.2, 1.0], [-0.2, 0.2, 1.0]], np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
    K = np.array([[500.0, 0.0, 256.0], [0.0, 500.0, 256.0],
                  [0.0, 0.0, 1.0]])
    R = np.eye(3)
    T = np.zeros(3)
    return verts, faces, K, R, T


def test_head_support_is_mesh_silhouette() -> None:
    import numpy as np

    verts, faces, K, R, T = _quad_and_camera()
    sup = head_support(verts, faces, K, R, T, 512, 512, dilate_px=0)
    assert sup.dtype == bool and sup.shape == (512, 512)
    # 方片中心在内、远处在外
    assert bool(sup[256, 256])
    assert not bool(sup[10, 10])
    # 方片投影约 200×200：面积对得上（±10%）
    assert 0.8 * 200 * 200 < int(sup.sum()) < 1.2 * 200 * 200
    # 外扩 2 像素后面积变大
    bigger = head_support(verts, faces, K, R, T, 512, 512, dilate_px=2)
    assert int(bigger.sum()) > int(sup.sum())


def test_head_support_respects_seam_cloth_and_hair() -> None:
    import numpy as np

    verts, faces, K, R, T = _quad_and_camera()
    # 接缝在 256 行：只有上半归头
    rows = np.full(512, 256.0, np.float32)
    sup = head_support(verts, faces, K, R, T, 512, 512, rows=rows, dilate_px=0)
    assert not bool(sup[400, 256])       # 接缝下方 → 不是头
    assert bool(sup[200, 256])
    # 衣服：方片右下 1/4 判给衣服 → 排除
    cloth = np.zeros((512, 512), bool)
    cloth[256:, 256:] = True
    sup2 = head_support(verts, faces, K, R, T, 512, 512, rows=rows,
                        cloth=cloth, dilate_px=0)
    assert not bool(sup2[300, 300])
    # 头发：网格之外的区域也能进（发型画不出来）
    hair = np.zeros((512, 512), bool)
    hair[100:140, 100:140] = True          # 网格之外、接缝上方
    sup3 = head_support(verts, faces, K, R, T, 512, 512, rows=rows,
                        hair=hair, dilate_px=0)
    assert bool(sup3[120, 120])


def test_support_weights_are_binary_and_complementary() -> None:
    import torch

    sup = torch.zeros(2, 1, 4, 4)
    sup[0, 0, :2] = 1.0
    sup[1, 0, :, :2] = 1.0
    w = weights_from_support(sup)
    assert torch.allclose(w.head + w.torso, torch.ones_like(w.head))
    assert float(w.collar.abs().sum()) == 0.0
    assert set(w.head.unique().tolist()) <= {0.0, 1.0}


def test_region_masks_roundtrip_with_support(tmp_path) -> None:
    import numpy as np

    support = np.zeros((2, 8, 6), bool)
    support[0, :4] = True
    rows = np.full((2, 6), 4.0, np.float32)
    m = RegionMasks.from_support(support, rows, valid=np.array([True, True]),
                                 meta={"geometric": True})
    path = m.save(tmp_path / "rm.npz")
    back = RegionMasks.load(path)
    assert back.support is not None and np.array_equal(back.support, support)
    w = back.weights([0], 8, 6)
    assert float(w.head.sum()) == 24.0          # 4 行 × 6 列
    assert float(w.torso.sum()) == 24.0
    # subset 也带着 support
    assert np.array_equal(back.subset([1]).support, support[1:2])


def test_region_masks_without_support_still_uses_rows(tmp_path) -> None:
    import numpy as np

    rows = np.full((1, 4), 3.0, np.float32)
    m = RegionMasks.from_rows(rows, valid=np.array([True]), band_px=2.0)
    w = m.weights([0], 6, 4)
    assert float(w.collar.sum()) > 0.0          # 旧路径有过渡带
