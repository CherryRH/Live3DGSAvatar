"""训练期渲染/验证入口（`pipeline/render.py` + `pipeline/evaluate.py`）。

这两块原来是 `scripts/train.py` 里的两个大闭包，抓 20+ 个局部变量，只能靠
"跑一次训练"验证。现在构造参数显式，可以用假的前向/假的数据源离线覆盖：
阶段分支、损失挂载、抽样预算、组合分。
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

import live3dgsavatar.pipeline.evaluate as E
import live3dgsavatar.pipeline.render as R
from live3dgsavatar.core.types import RenderOutput
from live3dgsavatar.pipeline.evaluate import make_evaluator
from live3dgsavatar.pipeline.render import (ForwardBundle, RenderSetup,
                                            SurfaceMaskCache, make_render_fn)
from support import patched


def test_forward_bundle_front_only_applies_to_train_and_eval() -> None:
    bundle = ForwardBundle.from_setup(RenderSetup(update_front_only=True))
    assert bundle.base_train.update_front_only is True
    assert bundle.base_train.frontface is True
    assert bundle.base_eval.update_front_only is False
    assert bundle.base_eval.frontface is True


def test_forward_bundle_soft_front_only_applies_to_train_and_eval() -> None:
    bundle = ForwardBundle.from_setup(RenderSetup(soft_front_only=True))
    assert bundle.base_train.soft_front_only is True
    assert bundle.base_train.frontface is False
    assert bundle.base_eval.soft_front_only is True
    assert bundle.base_eval.frontface is False


# ----------------------------------------------------------------- 夹具 --

def _camera(w=8, h=8):
    return SimpleNamespace(w2c=torch.eye(4)[None], K=torch.eye(3),
                           width=w, height=h)


def _scene(w=8, h=8):
    return SimpleNamespace(K=torch.eye(3), width=w, height=h,
                           faces=torch.zeros(1, 3, dtype=torch.long))


def _avatar():
    return SimpleNamespace(binding_face_id=torch.zeros(1, dtype=torch.long),
                           binding_face_bary=torch.zeros(1, 3))


def _out(b, h=8, w=8, fill=0.0):
    return RenderOutput(color=torch.full((b, 3, h, w), fill),
                        alpha=torch.full((b, 1, h, w), 1.0))


class _Batch(SimpleNamespace):
    """够像 `Batch`：评估里会 `len(batch)`。"""

    def __len__(self):
        return int(self.image.shape[0])


def _batch(b=1, h=8, w=8, fill=0.5):
    return _Batch(
        mesh=torch.zeros(b, 4, 3), blend_weight=torch.zeros(b, 129),
        image=torch.full((b, 3, h, w), fill),
        mask=torch.ones(b, 1, h, w, dtype=torch.bool),
        indices=torch.arange(b), K=None, w2c=None, bg=None, surface=None)


def _make_mesh(verts):
    return SimpleNamespace(verts=verts,
                           faces=torch.zeros(1, 3, dtype=torch.long),
                           uvs=torch.zeros(1, 2),
                           uv_faces=torch.zeros(1, 3, dtype=torch.long))


class _AllTrueSurfaces:
    """表面 mask 缓存替身：整幅都在 FLAME 表面内。"""

    def stack(self, batch):
        return torch.ones(batch.mask.shape, dtype=torch.bool)


def _render_fn(setup, surfaces=None, *,
               pose_driver=None, scene=None, post_diffuse=None):
    return make_render_fn(
        avatar=_avatar(), rasterizer=None, scene=scene or _scene(), device="cpu",
        make_mesh=_make_mesh, camera=_camera(), data_w2c=torch.eye(4),
        glctx=None, train_faces=torch.zeros(1, 3, dtype=torch.long),
        pose_driver=pose_driver,
        surfaces=surfaces, setup=setup, post_diffuse=post_diffuse,
        forwards=ForwardBundle.from_setup(setup))


def _composite_scene(w=8, h=8):
    """复合拓扑（带静态段）：统一模型用的那套。"""
    scene = _scene(w, h)
    scene.static = SimpleNamespace(num_faces=2)
    return scene


class _RecordingDriver:
    """记下有没有被调用（自由躯干整体旋转时不被调用）。"""

    def __init__(self):
        self.calls = 0

    def turn(self, index, yaw, pitch=0.0):
        self.calls += 1
        return SimpleNamespace(mesh=torch.zeros(4, 3),
                               weight=torch.zeros(129))


# ------------------------------------------------------------- render_fn --

def test_base_stage_renders_with_base_train_options() -> None:
    calls = {}

    def fake_forward(avatar, rasterizer, mesh, weight, cam, bg, *, options=None,
                     target_image=None):
        calls["options"] = options
        calls["target"] = target_image
        return SimpleNamespace(out=_out(int(mesh.verts.shape[0])), gaussians=None)

    with patched(R, forward_avatar=fake_forward):
        setup = RenderSetup()
        out = _render_fn(setup)(torch.zeros(1, 4, 3), torch.zeros(1, 129),
                                _batch(), 0)
    assert out.color.shape == (1, 3, 8, 8)
    assert calls["options"] is not None          # 走 base_train 选项
    assert calls["target"] is not None           # 训练态要传 target_image


def test_diffusion_is_followed_by_constraints() -> None:
    order = []

    class Geo:
        def maybe_diffuse(self, avatar, iteration):
            order.append(("diffuse", int(iteration)))
            return 1

        def __call__(self, avatar, mesh, weight, iteration):
            return None

    def fake_forward(avatar, rasterizer, mesh, weight, cam, bg, *, options=None,
                     target_image=None):
        return SimpleNamespace(out=_out(int(mesh.verts.shape[0])), gaussians=None)

    def constrain():
        order.append(("cap", None))

    with patched(R, forward_avatar=fake_forward):
        setup = RenderSetup(geometry=Geo())
        _render_fn(setup, post_diffuse=constrain)(
            torch.zeros(1, 4, 3), torch.zeros(1, 129), _batch(), 1000)
    assert order == [("diffuse", 1000), ("cap", None)]


def test_novel_view_loss_attached_only_on_interval() -> None:
    def fake_forward(avatar, rasterizer, mesh, weight, cam, bg, *, options=None,
                     target_image=None):
        return SimpleNamespace(out=_out(int(mesh.verts.shape[0])), gaussians=None)

    def fake_face_id(verts, faces, cam, glctx, flip_y=False):
        return torch.zeros(8, 8, dtype=torch.long)   # face_id_map 返回 [H,W]

    with patched(R, forward_avatar=fake_forward, face_id_map=fake_face_id):
        setup = RenderSetup(nv_enabled=True, nv_every=2,
                            nv_spill=0.5, nv_yaws=(10.0,))
        fn = _render_fn(setup, surfaces=_AllTrueSurfaces())
        # iteration+1 能被 nv_every 整除才触发
        assert not hasattr(fn(torch.zeros(1, 4, 3), None, _batch(), 0),
                           "nv_spill_loss")
        assert hasattr(fn(torch.zeros(1, 4, 3), None, _batch(), 1),
                       "nv_spill_loss")


def test_novel_view_forwards_all_gaussians_under_frontface() -> None:
    """主前向可以 frontface；novel-view 必须脱离 frontface 看全部高斯。"""
    seen = []

    def fake_forward(avatar, rasterizer, mesh, weight, cam, bg, *, options=None,
                     target_image=None):
        seen.append(options)
        return SimpleNamespace(out=_out(int(mesh.verts.shape[0])), gaussians=None)

    def fake_face_id(verts, faces, cam, glctx, flip_y=False):
        return torch.zeros(8, 8, dtype=torch.long)

    with patched(R, forward_avatar=fake_forward, face_id_map=fake_face_id):
        setup = RenderSetup(update_front_only=True, nv_enabled=True,
                            nv_every=1, nv_spill=0.5, nv_yaws=(40.0,))
        fn = _render_fn(setup)
        fn(torch.zeros(1, 4, 3), None, _batch(), 0)
    assert len(seen) == 2
    assert seen[0].frontface is True
    assert seen[0].update_front_only is True
    nv = seen[1]
    assert nv.frontface is False
    assert nv.update_front_only is False
    assert nv.soft_front_only is False


def test_novel_view_is_camera_orbit() -> None:
    """新视角/spill 是优化 3D 表现的，一律相机绕模型转，不调用头转驱动。"""
    def fake_forward(avatar, rasterizer, mesh, weight, cam, bg, *, options=None,
                     target_image=None):
        return SimpleNamespace(out=_out(int(mesh.verts.shape[0])), gaussians=None)

    calls = {}

    def fake_face_id(verts, faces, cam, glctx, flip_y=False):
        calls["cam"] = cam
        return torch.zeros(8, 8, dtype=torch.long)

    setup = RenderSetup(nv_enabled=True, nv_every=1,
                        nv_spill=0.5, nv_yaws=(40.0,))
    with patched(R, forward_avatar=fake_forward, face_id_map=fake_face_id):
        pure = _RecordingDriver()
        fn = _render_fn(setup, pose_driver=pure)
        fn(torch.zeros(1, 4, 3), None, _batch(), 0)
        assert pure.calls == 0                  # 新视角：相机绕转

        static = _RecordingDriver()
        fn = _render_fn(setup, pose_driver=static, scene=_composite_scene())
        fn(torch.zeros(1, 4, 3), None, _batch(), 0)
        assert static.calls == 0                # 复合拓扑：相机绕转

        body = _RecordingDriver()
        body_scene = _scene()
        body_scene.body_rotation = True
        fn = _render_fn(setup, pose_driver=body, scene=body_scene)
        fn(torch.zeros(1, 4, 3), None, _batch(), 0)
        assert body.calls == 0


def test_novel_view_spill_applies_to_composite_topology() -> None:
    """复合拓扑**也要**算 spill：判据是 `train_faces`（复合面表），
    躯干本来就在表面内，罚的只是轮廓之外的那圈薄雾。"""
    def fake_forward(avatar, rasterizer, mesh, weight, cam, bg, *, options=None,
                     target_image=None):
        return SimpleNamespace(out=_out(int(mesh.verts.shape[0])), gaussians=None)

    def fake_face_id(verts, faces, cam, glctx, flip_y=False):
        return torch.zeros(8, 8, dtype=torch.long)

    setup = RenderSetup(nv_enabled=True, nv_every=1,
                        nv_spill=0.5, nv_yaws=(40.0,))
    with patched(R, forward_avatar=fake_forward, face_id_map=fake_face_id):
        fn = _render_fn(setup, scene=_composite_scene())
        out = fn(torch.zeros(1, 4, 3), None, _batch(), 0)
    assert hasattr(out, "nv_spill_loss")


def test_surface_cache_prefers_explicit_batch_mask() -> None:
    cache = SurfaceMaskCache(_scene(), _camera(), glctx=None, device="cpu")
    batch = _batch()
    batch.surface = torch.zeros(batch.mask.shape, dtype=torch.bool)
    got = cache.mask(batch, 0)
    assert got.shape == batch.surface.shape


def test_surface_cache_is_lru_and_lazy(tmp_path) -> None:
    """`surface_masks.npz` 按需解码，超过上限的帧被淘汰（不再整份驻留）。"""
    import numpy as np

    only_corner = np.zeros((8, 8), dtype=bool)
    only_corner[0, 0] = True
    masks = {f"{i:05d}": (only_corner if i == 0
                          else np.zeros((8, 8), dtype=bool))
             for i in range(4)}
    path = tmp_path / "surface_masks.npz"
    np.savez(path, **masks)

    cache, hit = SurfaceMaskCache.load(_scene(), _camera(), None, "cpu", path,
                                       max_frames=2)
    assert hit and not cache.cache          # 惰性：打开文件但不预读
    batch = _batch(3)
    batch.indices = torch.tensor([0, 1, 2])

    first = cache.mask(batch, 0)
    assert first.shape == (1, 1, 8, 8)
    assert bool(first[0, 0, 0, 0]) and not bool(first[0, 0, 2, 2])
    cache.mask(batch, 1)
    cache.mask(batch, 2)
    assert len(cache.cache) == 2            # 上限生效
    assert 0 not in cache.cache             # 最久未用被淘汰
    assert [1, 2] == list(cache.cache)


# -------------------------------------------------------------- evaluate --

class _Src:
    def __init__(self, n: int = 1) -> None:
        self.n = n

    def iter_batches(self, k, *, shuffle=False, limit=None):
        for _ in range(self.n):
            yield _batch(1, fill=0.0)


def _evaluator(**kw):
    base = dict(
        avatar=_avatar(), rasterizer=None, scene=_scene(), device="cpu",
        make_mesh=_make_mesh, camera=_camera(), batch_size=1,
        eval_frames=None, sel_ssim=50.0, sel_lpips=50.0, sel_frames=1,
        forwards=ForwardBundle.from_setup(RenderSetup()))
    base.update(kw)
    return make_evaluator(**base)


def test_evaluate_reports_psnr_and_score() -> None:
    fake = lambda *a, **kw: SimpleNamespace(out=_out(1, fill=0.0))  # noqa: E731
    # SSIM/LPIPS 用固定值替身：LPIPS 权重可能没装，不替身会拿不到组合分
    with patched(E, forward_avatar=fake,
                 _ssim=lambda *a, **k: 0.8, _lpips=lambda *a, **k: 0.2):
        metrics = _evaluator()(_Src())
    assert metrics["psnr"] >= 99.9        # 预测与目标完全一致（上限 100）
    assert metrics["ssim"] == 0.8 and metrics["lpips"] == 0.2
    # score = PSNR + 50·SSIM + 50·(1−LPIPS)
    assert abs(metrics["score"] - (metrics["psnr"] + 50 * 0.8 + 50 * 0.8)) < 1e-3


def test_evaluate_respects_eval_frames() -> None:
    seen = {"n": 0}

    def fake_forward(avatar, rasterizer, mesh, weight, cam, bg, *, options=None,
                     target_image=None):
        seen["n"] += int(mesh.verts.shape[0])
        return SimpleNamespace(out=_out(int(mesh.verts.shape[0])), gaussians=None)

    with patched(E, forward_avatar=fake_forward):
        _evaluator(eval_frames=2, sel_frames=0)(_Src(8))
    assert seen["n"] == 2                 # 只跑抽样后的 2 批


def test_evaluate_uses_batch_camera_when_present() -> None:
    """多相机单目训练：验证必须和训练一样按 batch 的 K/w2c 渲染。"""
    batch = _batch(1)
    batch.K = torch.eye(3).unsqueeze(0) * 2.0
    batch.w2c = torch.eye(4).unsqueeze(0) * 3.0
    seen = {}

    class _Source:
        def iter_batches(self, k, *, shuffle=False, limit=None):
            yield batch

    def fake_forward(avatar, rasterizer, mesh, weight, cam, bg, *, options=None,
                     target_image=None):
        seen["cam"] = cam
        return SimpleNamespace(out=_out(1, fill=0.0))

    with patched(E, forward_avatar=fake_forward):
        _evaluator(sel_frames=0)(_Source())
    assert seen["cam"].K.shape[0] == 1
    assert float(seen["cam"].K[0, 0, 0]) == 2.0
    assert float(seen["cam"].w2c[0, 0, 0]) == 3.0


def test_evaluate_updates_last_eval() -> None:
    holder: dict = {}
    fake = lambda *a, **kw: SimpleNamespace(out=_out(1, fill=0.0))  # noqa: E731
    with patched(E, forward_avatar=fake):
        _evaluator(sel_frames=0, last_eval=holder)(_Src())
    assert "psnr" in holder               # save_best 依赖它


class _HalfSurfaces:
    """表面 mask 缓存替身：上半在 FLAME 表面内，下半在表面外。"""

    def stack(self, batch):
        s = torch.zeros(batch.mask.shape, dtype=torch.bool)
        s[:, :, :4, :] = True
        return s


def test_territory_alpha_target_is_loss_mask() -> None:
    """开 surface mask 后，真实帧 alpha 目标必须跟 loss_mask 同域。

    网格外的前景（肩/衣服）不在光度损失里，alpha 就不能要求它不透明；
    否则就是"有透明度、没颜色"的彩色尖刺。
    """
    batch = _batch()
    batch.is_repair = torch.zeros(1, dtype=torch.bool)

    def fake_forward(avatar, rasterizer, mesh, weight, cam, bg, *, options=None,
                     target_image=None):
        return SimpleNamespace(out=_out(1), gaussians=None)

    with patched(R, forward_avatar=fake_forward):
        out = _render_fn(RenderSetup(territory=True,
                                     territory_dilate=0),
                         surfaces=_HalfSurfaces())(torch.zeros(1, 4, 3), None,
                                                   batch, 0)
    assert out.alpha_target is not None
    assert torch.equal(out.alpha_target, out.loss_mask)
    assert float(out.alpha_target[0, 0, :4, :].min()) > 0.99   # 表面内
    assert float(out.alpha_target[0, 0, 4:, :].max()) < 1e-5   # 表面外 = 0


def test_territory_repair_alpha_target_is_valid_mask() -> None:
    """修复帧的 alpha 目标 = 光度有效区，不是整张表面。

    表面内 base 没画到的地方（这里用 matte 之外的区域代表）没有颜色监督，
    alpha 目标也必须是 0，否则会得到一圈灰白色的"围脖"。
    """
    batch = _batch()
    batch.is_repair = torch.ones(1, dtype=torch.bool)
    batch.mask = torch.zeros(1, 1, 8, 8, dtype=torch.bool)
    batch.mask[:, :, :4, :4] = True
    batch.surface = torch.zeros(1, 1, 8, 8, dtype=torch.bool)
    batch.surface[:, :, :4, :] = True

    def fake_forward(avatar, rasterizer, mesh, weight, cam, bg, *, options=None,
                     target_image=None):
        return SimpleNamespace(out=_out(1), gaussians=None)

    with patched(R, forward_avatar=fake_forward):
        out = _render_fn(RenderSetup(territory=True,
                                     territory_dilate=0),
                         surfaces=_AllTrueSurfaces())(torch.zeros(1, 4, 3),
                                                      None, batch, 0)
    assert torch.equal(out.alpha_target, out.loss_mask)
    assert float(out.alpha_target[0, 0, :4, 4:].max()) < 1e-5
    assert float(out.alpha_target[0, 0, 4:, :].max()) < 1e-5
