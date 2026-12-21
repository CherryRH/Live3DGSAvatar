"""训练用的渲染入口：`render_fn` 与表面 mask 缓存。

`RenderSetup` 显式列出所有开关与权重（来自 `TrainSettings`），调用方
（`pipeline/train_head.py`）只负责把上下文备齐；不再有闭包抓局部变量，
也没有"哪一步开哪个分支"的隐式阶段判断。

⚠️ 这里**不做**验证：验证走 `pipeline/evaluate.py` 的纯推理路径，
原因见那边的 docstring。
"""

from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import torch

from ..core.camera import orbit_w2c
from ..core.render.faceid import face_id_map
from ..core.types import Camera, Mesh
from ..training.forward import ForwardOptions, forward_avatar
from ..core.silhouette import silhouette_spike_pct
from ..training.losses import (local_ssim_loss, outside_alpha_loss,
                               surface_spill_loss, weighted_l1)

__all__ = ["RenderSetup", "SurfaceMaskCache", "ForwardBundle",
           "make_render_fn"]


@dataclass(frozen=True)
class RenderSetup:
    """渲染阶段的开关与权重（全部来自 `TrainSettings`）。"""

    # 新视角几何监督
    nv_enabled: bool = False
    nv_every: int = 0
    nv_spill: float = 0.0
    nv_spike: float = 0.0
    nv_spike_radius: int = 4
    nv_margin: int = 12
    nv_alpha_min: float = 0.0
    nv_alpha_max: float = 0.6
    nv_yaws: tuple[float, ...] = ()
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
    #: 硬 front-only：前向把背向相机的绑定面高斯 opacity 置 0 并切断背面梯度。
    update_front_only: bool = False
    #: 软 front-only：按朝向权重缩放前向/梯度，前面垂直=1，反向平滑到 0。
    soft_front_only: bool = False


@dataclass(frozen=True)
class ForwardBundle:
    """训练/验证两套 ForwardOptions（训练与验证必须各用各的一份）。"""

    base_train: ForwardOptions
    base_eval: ForwardOptions

    @classmethod
    def from_setup(cls, setup: RenderSetup) -> "ForwardBundle":
        # update_front_only 是真正的 frontface：训练和验证都只渲染
        # 前向高斯，否则验证/选模仍会由背面白色高斯补洞。
        if setup.soft_front_only and setup.update_front_only:
            raise ValueError(
                "soft_front_only 不能与 update_front_only 同时启用")
        front = bool(setup.update_front_only)
        return cls(base_train=ForwardOptions(
                       build_graph=True, frontface=front,
                       update_front_only=front,
                       soft_front_only=bool(setup.soft_front_only)),
                   base_eval=ForwardOptions(
                       frontface=front,
                       soft_front_only=bool(setup.soft_front_only)))


class SurfaceMaskCache:
    """按全局帧号缓存半分辨率 FLAME 支撑面 mask。

    几何初始化每步都要在"FLAME 表面内"算 L1；512² 的面 id 光栅化太贵，
    所以半分辨率算一次再最近邻上采样。

    缓存是 **LRU**（`max_frames` 帧上限）且 mask 文件按需解码：
    以前一次性把全部帧读进内存（3436 帧 ≈ 874 MiB，10k 帧 ≈ 2.6 GiB），
    现在只在命中上限内驻留。

    Args:
        scene: 数据集场景（取 faces / 分辨率 / 内参）
        glctx: nvdiffrast 光栅化上下文
        device: 输出放到哪个设备
        max_frames: 内存里最多保留多少帧（`<=0` = 不限）
    """

    def __init__(self, scene, camera, glctx, device, *,
                 max_frames: int = 512) -> None:
        self.scene = scene
        self.glctx = glctx
        self.device = device
        self.max_frames = int(max_frames)
        k_half = scene.K.clone()
        k_half[:2] *= 0.5
        self.cam_half = Camera(K=k_half, w2c=camera.w2c[:1],
                               width=max(1, scene.width // 2),
                               height=max(1, scene.height // 2)).to(device)
        self.cache: "OrderedDict[int, torch.Tensor]" = OrderedDict()
        self._npz = None
        self._npz_keys: dict[int, str] = {}

    @classmethod
    def load(cls, scene, camera, glctx, device,
             path: Path, *, max_frames: int = 512
             ) -> tuple["SurfaceMaskCache", bool]:
        """打开 mask 文件（`head_masks.npz` / `surface_masks.npz`，按需解码）。"""
        obj = cls(scene, camera, glctx, device, max_frames=max_frames)
        path = Path(path)
        if not path.is_file():
            return obj, False
        import numpy as np
        from ..data.artifact import ARTIFACT_FINGERPRINT_KEY
        obj._npz = np.load(path)
        # 指纹键不是帧：与 FrameMasks 一样必须跳过，否则 int(k) 直接失败。
        obj._npz_keys = {int(k): k for k in obj._npz.files
                         if k != ARTIFACT_FINGERPRINT_KEY}
        return obj, True

    def _remember(self, key: int, value: torch.Tensor) -> None:
        self.cache[key] = value
        self.cache.move_to_end(key)
        if self.max_frames > 0:
            while len(self.cache) > self.max_frames:
                self.cache.popitem(last=False)

    def _stored(self, key: int) -> torch.Tensor | None:
        name = self._npz_keys.get(key)
        if name is None:
            return None
        return torch.from_numpy(self._npz[name].copy()).bool()[None, None]

    def mask(self, batch, i: int) -> torch.Tensor:
        """第 i 帧的 `[1,1,H,W]` CPU bool mask（缺缓存时现算）。"""
        explicit = getattr(batch, "surface", None)
        if explicit is not None:
            return explicit[i:i + 1].to(self.device)
        key = (int(batch.indices[i]) if getattr(batch, "indices", None)
               is not None else -1)
        cached = self.cache.get(key)
        if cached is not None:
            self.cache.move_to_end(key)
            return cached
        stored = self._stored(key) if key >= 0 else None
        if stored is not None:
            self._remember(key, stored)
            return stored
        with torch.no_grad():
            cam_i = self.cam_half
            if getattr(batch, "K", None) is not None:
                k_i = batch.K[i].to(self.device).clone()
                k_i[:2] *= 0.5
                cam_i = Camera(
                    K=k_i.unsqueeze(0), w2c=batch.w2c[i:i + 1].to(self.device),
                    width=max(1, self.scene.width // 2),
                    height=max(1, self.scene.height // 2)).to(self.device)
            ids = face_id_map(batch.mesh[i:i + 1].to(self.device),
                              self.scene.faces.to(self.device),
                              cam_i, self.glctx, flip_y=False)
            s = (ids >= 0).float()[None, None]
            s = torch.nn.functional.interpolate(
                s, size=(self.scene.height, self.scene.width), mode="nearest")
            s = (s > 0.5).cpu()
        if key >= 0:
            self._remember(key, s)
        return s

    def stack(self, batch) -> torch.Tensor:
        """整批 `[B,1,H,W]`。"""
        return torch.cat([self.mask(batch, i).to(self.device)
                          for i in range(int(batch.mesh.shape[0]))], dim=0)


def make_render_fn(
    *, avatar, rasterizer, scene, device, make_mesh: Callable[[torch.Tensor], Mesh],
    camera, data_w2c: torch.Tensor, glctx, train_faces: torch.Tensor,
    pose_driver, surfaces: SurfaceMaskCache,
    setup: RenderSetup, forwards: ForwardBundle | None = None,
    post_diffuse: Callable[[], None] | None = None,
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
        surfaces: 几何初始化的表面 mask 缓存
        setup: 阶段开关与权重
        forwards: 预构造的 ForwardOptions；缺省按 `setup` 生成
        post_diffuse: 扩散后的硬约束回调（位置/尺度 cap）；None = 无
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

        if setup.geometry is not None and hasattr(setup.geometry, "maybe_diffuse"):
            # 显式 UV 扩散：在渲染/反传之前原地更新未观测 texel，
            # 让后脑/侧面从已观测边界获得连续颜色/位置/尺度/不透明度。
            # 只影响模型参数，不进入 autograd 图。
            changed = setup.geometry.maybe_diffuse(avatar, int(iteration))
            if changed and post_diffuse is not None:
                # 扩散也是参数更新；立刻重投影，别把 cap 外的值送进下一次渲染。
                post_diffuse()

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
                setup, fwd.base_train)
        return out

    return render_fn


def _add_novel_view(out, mesh_verts, weight, batch, avatar, rasterizer, device,
                    make_mesh, scene, data_w2c, glctx, train_faces, pose_driver,
                    setup: RenderSetup,
                    train_options: ForwardOptions) -> None:
    """挂新视角几何项（spill / 轮廓尖刺）到 `out`。

    新视角必须看到全部高斯，哪怕主训练前向正在 frontface。
    """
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
    # 新视角只做外部约束，不参与主前向；必须用全部高斯，否则 front
    # 模式下背面高斯永远拿不到新视角边界/形状约束。
    nv_options = replace(train_options, frontface=False,
                         update_front_only=False, soft_front_only=False)
    out_nv = forward_avatar(
        avatar, rasterizer, mesh_nv, weight_nv, cam_nv,
        torch.zeros(1, 3, 1, 1, device=device), options=nv_options).out
    if setup.nv_spill > 0:
        out.nv_spill_loss = surface_spill_loss(
            out_nv.alpha, surface_nv.unsqueeze(0).unsqueeze(0),
            margin=setup.nv_margin, alpha_min=setup.nv_alpha_min,
            alpha_max=setup.nv_alpha_max)
    if setup.nv_spike > 0:
        # 只罚 FLAME 外的实心尖刺；鼻子/耳廓等真实轮廓由主图/光度和
        # 表面内的约束负责，不能靠“轮廓光滑”把它们抹掉。
        outside = (~surface_nv).unsqueeze(0).unsqueeze(0)
        out.nv_spike_loss = silhouette_spike_pct(
            out_nv.alpha, radius=setup.nv_spike_radius,
            region=outside).mean()
