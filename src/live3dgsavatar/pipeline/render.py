"""训练用的渲染入口：`render_fn` 与表面 mask 缓存。

为什么从 `scripts/train.py` 搬出来
----------------------------------
`render_fn` 原来是 `main()` 里的一个 170 行闭包，抓了 20 多个局部变量
（stage/surface_*/nv_*/pose_driver/supported_face/...），后果是：

- 没有任何单元测试能构造它，只能靠"跑一次训练"验证；
- 改一个 surface 权重要横跨脚本和配置两处；
- 几何初始化与主阶段的差异藏在 `if stage == ...` 里，读起来靠猜。

现在构造参数显式列出（`RenderSetup` + 关键字参数），调用方（`scripts/train.py`）
只负责把上下文备齐。行为完全不变：同样的 ForwardOptions、同样的采样顺序、
同样的损失项挂载。

⚠️ 这里**不做**验证：验证走 `pipeline/evaluate.py` 的纯推理路径，
原因见那边的 docstring。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch

from ..core.camera import orbit_w2c
from ..core.render.faceid import face_id_map
from ..core.types import Camera, Mesh
from ..training.forward import ForwardOptions, forward_avatar
from ..training.geometry import hard_surface_terms
from ..training.losses import (alpha_hole_loss, local_ssim_loss,
                               outside_alpha_loss, surface_bg_alpha_loss,
                               surface_spill_loss, weighted_l1)

__all__ = ["RenderSetup", "SurfaceMaskCache", "ForwardBundle",
           "make_render_fn"]


@dataclass(frozen=True)
class RenderSetup:
    """渲染阶段的开关与权重（全部来自 `TrainSettings`）。"""

    stage: str = "base"
    # 几何初始化
    surface_spill: float = 0.0
    surface_margin: int = 4
    surface_every: int = 10
    surface_point: float = 0.0
    surface_normal: float = 0.0
    surface_scale: float = 0.0
    surface_size: float = 0.0
    surface_iso: float = 0.0
    surface_outside: float = 0.0
    surface_bg: float = 0.0
    surface_max_scale: float = 0.002
    # 新视角几何监督
    nv_enabled: bool = False
    nv_every: int = 0
    nv_hole: float = 0.0
    nv_spill: float = 0.0
    nv_margin: int = 12
    nv_alpha_min: float = 0.05
    nv_alpha_max: float = 0.6
    nv_yaws: tuple[float, ...] = ()
    #: 分层训练时本层负责的区域名（`head`/`torso`）：alpha 目标只在区域内有效。
    #: 不分层时为 None（alpha 目标就是整张前景 mask）。
    alpha_region: str | None = None
    #: 损失的地盘：只在 FLAME 网格投影范围内（外扩 `territory_dilate` 像素）算损失。
    #: 网格外（衣服/背景）既不惩罚也不奖励 —— 头层不会再去解释躯干。
    territory: bool = False
    territory_dilate: int = 12
    #: mask 外 alpha 压到 0 的权重（0 = 不压；见 `Objective.mask_out`）
    mask_out: float = 0.0
    #: 训练损失的像素域：full | inside | outside。inside/outside 需要
    #: `domain_masks`（SurfaceMasks）逐帧取 FLAME 支撑面。
    loss_domain: str = "full"
    domain_masks: object | None = None
    #: base 的 UV 正则（`training/geometry_reg.py`）；None = 关闭。
    geometry: object | None = None
    #: 单独监督的行（unified 的静态躯干 O）；None = 关闭单独监督。
    torso_rows: object | None = None
    #: 单独监督的权重：只在 `loss_mask`（E1 的 outside 域）内算。
    torso_l1: float = 0.0
    torso_ssim: float = 0.0
    #: 逐像素归属的**来源**：`(avatar, rasterizer, mesh, weight, camera) ->
    #: RegionWeights`。给出时损失用渲染导出的归属（不读数据侧掩码），
    #: 例如 `unified.ownership` 里的实现。None = 用 batch 带进来的掩码。
    ownership: object | None = None


@dataclass(frozen=True)
class ForwardBundle:
    """训练/验证两套 ForwardOptions（训练与验证必须各用各的一份）。"""

    hard_train: ForwardOptions
    base_train: ForwardOptions
    hard_eval: ForwardOptions
    base_eval: ForwardOptions

    @classmethod
    def from_setup(cls, setup: RenderSetup) -> "ForwardBundle":
        return cls(
            hard_train=ForwardOptions(build_graph=True, frontface=True,
                                      clamp_max_scale=setup.surface_max_scale),
            base_train=ForwardOptions(build_graph=True),
            hard_eval=ForwardOptions(frontface=True,
                                     clamp_max_scale=setup.surface_max_scale),
            base_eval=ForwardOptions())


class SurfaceMaskCache:
    """按全局帧号缓存半分辨率 FLAME 支撑面 mask。

    几何初始化每步都要在"FLAME 表面内"算 L1；512² 的面 id 光栅化太贵，
    所以半分辨率算一次再最近邻上采样。缓存只为几何初始化阶段启用。

    Args:
        scene: 数据集场景（取 faces / 分辨率 / 内参）
        glctx: nvdiffrast 光栅化上下文
        device: 输出放到哪个设备
    """

    def __init__(self, scene, camera, glctx, device) -> None:
        self.scene = scene
        self.glctx = glctx
        self.device = device
        k_half = scene.K.clone()
        k_half[:2] *= 0.5
        self.cam_half = Camera(K=k_half, w2c=camera.w2c[:1],
                               width=max(1, scene.width // 2),
                               height=max(1, scene.height // 2)).to(device)
        self.cache: dict[int, torch.Tensor] = {}

    @classmethod
    def load(cls, scene, camera, glctx, device,
             path: Path) -> tuple["SurfaceMaskCache", bool]:
        """从 `surface_masks.npz` 预载缓存；返回 `(cache, 是否命中)`。"""
        obj = cls(scene, camera, glctx, device)
        if not Path(path).is_file():
            return obj, False
        import numpy as np
        with np.load(path) as d:
            obj.cache = {int(k): torch.from_numpy(d[k].copy()).bool()[None, None]
                         for k in d.files}
        return obj, True

    def mask(self, batch, i: int) -> torch.Tensor:
        """第 i 帧的 `[1,1,H,W]` CPU bool mask（缺缓存时现算）。"""
        explicit = getattr(batch, "surface", None)
        if explicit is not None:
            return explicit[i:i + 1].to(self.device)
        key = (int(batch.indices[i]) if getattr(batch, "indices", None)
               is not None else -1)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        with torch.no_grad():
            ids = face_id_map(batch.mesh[i:i + 1].to(self.device),
                              self.scene.faces.to(self.device),
                              self.cam_half, self.glctx, flip_y=False)
            s = (ids >= 0).float()[None, None]
            s = torch.nn.functional.interpolate(
                s, size=(self.scene.height, self.scene.width), mode="nearest")
            s = (s > 0.5).cpu()
        if key >= 0:
            self.cache[key] = s
        return s

    def stack(self, batch) -> torch.Tensor:
        """整批 `[B,1,H,W]`。"""
        return torch.cat([self.mask(batch, i).to(self.device)
                          for i in range(int(batch.mesh.shape[0]))], dim=0)


def make_render_fn(
    *, avatar, rasterizer, scene, device, make_mesh: Callable[[torch.Tensor], Mesh],
    camera, data_w2c: torch.Tensor, glctx, train_faces: torch.Tensor,
    pose_driver, supported_face, surfaces: SurfaceMaskCache,
    setup: RenderSetup, forwards: ForwardBundle | None = None,
) -> Callable:
    """构造 `Trainer` 用的 `render_fn(mesh_verts, weight, batch, iteration)`。

    Args:
        avatar: 参数容器
        rasterizer: 光栅化器
        scene: 数据集场景（分辨率/内参）
        device: 训练设备
        make_mesh: `[B,V,3]` 顶点 → `Mesh`
        camera: 数据集相机（没有逐帧相机时用它）
        data_w2c: 数据集 world→camera（新视角用它做相机绕转）
        glctx: nvdiffrast 上下文（新视角面 id）
        train_faces: 训练用拓扑（新视角面 id / 支撑面）
        pose_driver: 头转驱动；`None` 时新视角退回相机绕转
        supported_face: `[F]` bool，数据支持过的面（`nv_hole` 用）
        surfaces: 几何初始化的表面 mask 缓存
        setup: 阶段开关与权重
        forwards: 预构造的 ForwardOptions；缺省按 `setup` 生成
    """
    fwd = forwards or ForwardBundle.from_setup(setup)
    nv_enabled = bool(setup.nv_enabled)

    def render_fn(mesh_verts, weight, batch, iteration):
        mesh = make_mesh(mesh_verts)
        if getattr(batch, "K", None) is not None:
            cam = Camera(K=batch.K.to(device), w2c=batch.w2c.to(device),
                         width=scene.width, height=scene.height).to(device)
        else:
            cam = camera
        if getattr(batch, "bg", None) is not None:
            bg = batch.bg.to(device)
        else:
            bg = torch.zeros(batch.image.shape[0], 3, 1, 1, device=device)

        if (setup.stage != "hard_surface" and setup.geometry is not None
                and hasattr(setup.geometry, "maybe_diffuse")):
            # 显式 UV 颜色扩散：在渲染/反传之前原地更新未观测 texel，
            # 让后脑/侧面从已观测边界获得连续颜色。只影响模型参数，
            # 不进入 autograd 图。
            setup.geometry.maybe_diffuse(avatar, int(iteration))

        surface = None
        if setup.stage == "hard_surface":
            res = forward_avatar(
                avatar, rasterizer, mesh,
                None if weight is None else weight.to(device), cam, bg,
                options=fwd.hard_train, target_image=batch.image.to(device))
            out = res.out
            terms = hard_surface_terms(
                res.gaussians, mesh, avatar.binding_face_id,
                avatar.binding_face_bary, max_scale=setup.surface_max_scale)
            for name, weight_ in (("surface_point", setup.surface_point),
                                  ("surface_normal", setup.surface_normal),
                                  ("surface_scale", setup.surface_scale),
                                  ("surface_size", setup.surface_size),
                                  ("surface_iso", setup.surface_iso)):
                if weight_ > 0:
                    setattr(out, f"{name}_loss", terms[name])
            # FLAME 支撑面作为几何初始化 loss mask：只拟合表面内部，
            # 不把头发/背景/衣服一并纳入 L1。
            surface = surfaces.stack(batch)
            out.loss_mask = surface & batch.mask.to(device).bool()
        else:
            out = forward_avatar(
                avatar, rasterizer, mesh,
                None if weight is None else weight.to(device), cam, bg,
                options=fwd.base_train,
                target_image=batch.image.to(device)).out
            if setup.loss_domain != "full" and setup.domain_masks is not None:
                # E1：按 surface 把训练域切成 inside/outside。只在各自域内
                # 算颜色，alpha 目标也同域；H 冻结时 outside 只训 O。
                surf = torch.cat([
                    setup.domain_masks.mask(
                        int(batch.indices[i]) if getattr(batch, "indices", None)
                        is not None else int(i)
                    ).to(device)
                    for i in range(int(batch.mesh.shape[0]))
                ], dim=0)
                fg = batch.mask.to(device).bool()
                if setup.loss_domain == "outside":
                    dom = fg & ~surf
                else:
                    dom = fg & surf
                out.loss_mask = dom
                out.alpha_target = dom
            if setup.territory and surfaces is not None:
                # 地盘：FLAME 支撑面外扩后 ∩ 前景。网格外不再进损失（含 alpha），
                # 头层的容量只能花在头上；衣服交给统一/生长路线。
                surf = surfaces.stack(batch)
                k = int(setup.territory_dilate)
                if k > 0:
                    pad = 2 * k + 1
                    surf = (torch.nn.functional.max_pool2d(
                        surf.to(torch.float32), pad, stride=1, padding=k) > 0.5)
                fg = batch.mask.to(device).bool()
                out.loss_mask = surf & fg
                # alpha 目标 = loss_mask（含修复帧）。修复帧的 loss_mask 是
                # `surface ∩ base 渲染 alpha`（几何有效区），不是整张表面：
                # 表面内 base 没画到的颈部/胸口没有颜色监督，若 alpha 还逼它
                # 不透明，就会长出一圈灰白色的"围脖"。
                out.alpha_target = out.loss_mask
            if (setup.torso_rows is not None
                    and (setup.torso_l1 > 0 or setup.torso_ssim > 0)):
                # `torso_rows` 可以是函数：densify 会改变行数，静态张量在
                # 第一次追加行之后长度就对不上了。
                rows = (setup.torso_rows() if callable(setup.torso_rows)
                        else setup.torso_rows)
                # 单独渲 O（不经过 H），只在 E1 的 outside 域内监督。
                # 目的不是换合成方式，而是让躯干的结构/感知项不经过头层。
                torso = forward_avatar(
                    avatar, rasterizer, mesh,
                    None if weight is None else weight.to(device), cam, bg,
                    options=ForwardOptions(build_graph=True,
                                           rows=rows)).out
                target = batch.image.to(device)
                tmask = getattr(out, "loss_mask", None)
                if tmask is None:
                    tmask = batch.mask.to(device).bool()
                else:
                    tmask = tmask.to(device).bool()
                if setup.torso_l1 > 0:
                    out.torso_l1_loss = weighted_l1(
                        torso.color, target, tmask, 0.0)
                if setup.torso_ssim > 0:
                    out.torso_ssim_loss = local_ssim_loss(
                        torso.color, target, tmask)
            if (setup.mask_out > 0 and getattr(out, "loss_mask", None) is not None):
                out.mask_out_loss = outside_alpha_loss(
                    out.alpha, out.loss_mask)
            if setup.geometry is not None:
                geo = setup.geometry(avatar, mesh, weight, int(iteration))
                if geo is not None:
                    out.geometry_loss, out.geometry_parts = geo

        if nv_enabled and (int(iteration) + 1) % int(setup.nv_every) == 0:
            _add_novel_view(
                out, mesh_verts, weight, batch, avatar, rasterizer, device,
                make_mesh, scene, data_w2c, glctx, train_faces, pose_driver,
                supported_face, setup, fwd.base_train)
        if setup.ownership is not None and setup.stage != "hard_surface":
            # 归属由**这一帧的渲染**导出：谁在画这块像素，就由谁承担它的损失。
            # 它不改图像、不禁止任何高斯画任何位置，只决定区域归一化的分母。
            out.regions = setup.ownership(
                avatar, rasterizer, mesh,
                None if weight is None else weight.to(device), cam)
        if setup.alpha_region is not None and setup.stage != "hard_surface":
            regions = getattr(batch, "regions", None)
            if regions is not None:
                # 分层：本层只对"自己的区域"负责。否则头层会因为躯干区
                # alpha=0 而被 alpha 项处罚，被鼓励向下 splat 去解释衣服。
                # alpha 用**羽化**权重（交界处淡出）；区域归属仍用二值 support。
                alpha = getattr(batch, "alpha_regions", None) or regions
                w = getattr(alpha, setup.alpha_region, None)
                if w is not None:
                    # 区域 alpha 以已经解析好的目标为底（territory 下是
                    # loss_mask）：不能又用整张 GT 前景把网格外的肩/衣服拉回来。
                    base = getattr(out, "alpha_target", None)
                    if base is None:
                        base = getattr(out, "loss_mask", batch.mask)
                    out.alpha_target = base.to(out.alpha.dtype) * w
        if (setup.stage == "hard_surface" and setup.surface_spill > 0
                and (int(iteration) + 1) % setup.surface_every == 0):
            _add_surface_terms(out, batch, surface, device, setup)
        return out

    return render_fn


def _add_novel_view(out, mesh_verts, weight, batch, avatar, rasterizer, device,
                    make_mesh, scene, data_w2c, glctx, train_faces, pose_driver,
                    supported_face, setup: RenderSetup,
                    train_options: ForwardOptions) -> None:
    """挂新视角几何项（spill / hole）到 `out`。"""
    i = random.randrange(int(mesh_verts.shape[0]))
    yaw = float(random.choice(setup.nv_yaws))
    from live3dgsavatar.tracking import view_turn

    # 新视角/spill 是优化 3D 表现的，一律**相机绕模型转**；头转只在
    # --head-turn / GT 渲染里用，别混进来。turner 保留为 None 的显式语义。
    turner = None
    if turner is not None:
        turned = turner.turn(int(batch.indices[i]), yaw, 0.0)
        verts_nv = turned.mesh.unsqueeze(0).to(device)
        # ⚠️ warm-up 期间主路径不传 weight，这里也必须一致，
        #    否则形变基会在 blend_start 之前被偷偷训练。
        weight_nv = (None if weight is None
                     else turned.weight.unsqueeze(0).to(device))
        cam_nv = Camera(K=scene.K, w2c=data_w2c.unsqueeze(0).to(device),
                        width=scene.width, height=scene.height).to(device)
    else:
        # verts 是当前帧的完整网格（复合拓扑已含静态段）→ 转轴是整模型中心
        verts_nv = mesh_verts[i:i + 1].to(device)
        weight_nv = None if weight is None else weight[i:i + 1].to(device)
        center_nv = verts_nv[0].mean(dim=0).detach().cpu()
        view_nv = orbit_w2c(data_w2c, center_nv, yaw, 0.0)
        cam_nv = Camera(K=scene.K, w2c=view_nv.unsqueeze(0).to(device),
                        width=scene.width, height=scene.height).to(device)
    mesh_nv = make_mesh(verts_nv)
    with torch.no_grad():
        ids_nv = face_id_map(verts_nv, train_faces, cam_nv, glctx, flip_y=False)
        surface_nv = ids_nv >= 0
        supported_nv = None
        if supported_face is not None:
            supported_nv = surface_nv & supported_face[ids_nv.clamp(min=0)]
    out_nv = forward_avatar(
        avatar, rasterizer, mesh_nv, weight_nv, cam_nv,
        torch.zeros(1, 3, 1, 1, device=device), options=train_options).out
    if setup.nv_hole > 0 and supported_nv is not None:
        out.nv_hole_loss = alpha_hole_loss(
            out_nv.alpha, supported_nv.unsqueeze(0).unsqueeze(0))
    if setup.nv_spill > 0:
        out.nv_spill_loss = surface_spill_loss(
            out_nv.alpha, surface_nv.unsqueeze(0).unsqueeze(0),
            margin=setup.nv_margin, alpha_min=setup.nv_alpha_min,
            alpha_max=setup.nv_alpha_max)


def _add_surface_terms(out, batch, surface: torch.Tensor, device,
                       setup: RenderSetup) -> None:
    """挂几何初始化阶段的表面项。"""
    if surface is None:
        return
    if setup.surface_spill > 0:
        out.surface_spill_loss = surface_spill_loss(
            out.alpha, surface, margin=setup.surface_margin)
    if setup.surface_outside > 0:
        out.surface_outside_loss = outside_alpha_loss(out.alpha, surface)
    if setup.surface_bg > 0:
        out.surface_bg_loss = surface_bg_alpha_loss(
            out.alpha, surface, batch.mask.to(device).bool())
