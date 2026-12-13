"""生长路线的训练编排（需要 GPU）。

一段话：**从纯头模型出发，把躯干"长"出来**。

    base（纯头，已收敛） + 颈根环 → 逐环铺出躯干表面（自由高斯）
        ↓ 冻结头部几何、只训外观与躯干
    一个模型：头（绑定 FLAME、跟头动） + 躯干（自由高斯、世界坐标、不动）

与统一模型（`unified/pipeline.py`）的区别：

| 环节 | 统一模型 | 生长模型 |
|---|---|---|
| 躯干来源 | `torso_asset` 的 UV 初始化（参数化几何） | 颈根环往下按图像铺（见 `growth/ring.py`） |
| 躯干归属 | `face_id ≥ n_flame`（绑在静态管子上） | `binding_detached`（不属于任何面） |
| 归属判定 | 逐像素从渲染反推（循环依赖） | 不用判 —— 构造上就分开 |
| 区域损失 | 归属概率当分母 | 数据侧区域掩码（图像行），与指标同一口径 |
| 加密 | 区域配额腾挪 | 不做（出生时数量就定了） |
| 头部溢出 | 会发生（实测 91% 前景归头） | 头部几何冻结，溢不出来 |
"""

from __future__ import annotations

import random
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from live3dgsavatar.growth.settings import GrowthSettings, build_growth_settings
from live3dgsavatar.growth.ring import build_surface, neck_ring
from live3dgsavatar.growth.residual import (ResidualBasisEnergy,
                                             head_residual_parents)
from live3dgsavatar.growth.shoulder import (append_image_rows,
                                            append_shoulder_rows, image_seeds)
from live3dgsavatar.training.param_mask import (COLUMN_PARAMS, ParamSnapshot,
                                                ScaleCap, chain)


def _reject(args) -> None:
    if getattr(args, "layer", None) not in (None, "all"):
        raise SystemExit("[error] 生长模型只有一层（头 + 生出来的躯干），不接受 --layer")
    if getattr(args, "stage", None) not in (None, "base"):
        raise SystemExit("[error] 生长路线只做 --stage base")
    if getattr(args, "repair_dir", None) is not None:
        raise SystemExit("[error] --repair-dir 只用于 pure-head 入口")
    mask_arg = (getattr(args, "mask", None)
                or getattr(args, "territory", None))
    if mask_arg not in (None, "off", "full"):
        raise SystemExit(
            "[error] 生长路线不接受 --mask surface：它的躯干本来就在 FLAME 网格外，"
            "把网格外的损失关掉等于不让躯干学东西")


class PositionAnchor:
    """把"生出来的行"钉在出生位置附近（每步一次）。

    自由高斯没有绑定面兜底，位置项会把它们拉着走（和纯头层的漂移是同一个
    机理）。这里每步把它们投影回以出生点为心、半径 ``cap`` 的球内。
    """

    def __init__(self, cap: float, mask: torch.Tensor,
                 origin: torch.Tensor) -> None:
        self.cap = float(cap)
        self.mask = mask
        self.origin = origin
        self.clipped = 0

    @property
    def enabled(self) -> bool:
        return self.cap > 0

    def __call__(self, avatar) -> None:
        if not self.enabled:
            return
        with torch.no_grad():
            d = avatar.xyz.data - self.origin
            n = d.norm(dim=-1, keepdim=True)
            f = (self.cap / n.clamp_min(1e-8)).clamp(max=1.0)
            f = torch.where(self.mask.unsqueeze(-1), f, torch.ones_like(f))
            self.clipped = int((self.mask & (f < 1.0).squeeze(-1)).sum())
            avatar.xyz.data.copy_(self.origin + d * f)


def _reference_views(scene, data_dir: Path, ids: list[int], n_ref: int):
    """取参考帧的中位前景掩码与中位原图（身体是静止的，取中位更稳）。"""
    from PIL import Image

    from live3dgsavatar.data.rgba import composite_rgba

    with np.load(data_dir / "render_inputs.npz", allow_pickle=True) as d:
        names = [str(n) for n in d["names"]]
    step = max(1, len(ids) // max(1, n_ref))
    pick = ids[::step][:max(1, n_ref)]
    masks, images = [], []
    for i in pick:
        path = data_dir / "images" / f"{names[i]}.png"
        if not path.is_file():
            continue
        arr = np.asarray(Image.open(path).convert("RGBA"))
        rgb, mask = composite_rgba(arr, np.zeros(3, np.float32))
        masks.append(np.asarray(mask) > 0.5)
        images.append(np.asarray(rgb, dtype=np.float64))
    if not masks:
        raise SystemExit(f"[error] 没有可用原图：{data_dir / 'images'}")
    return (np.median(np.stack(masks).astype(np.float32), axis=0) > 0.5,
            np.median(np.stack(images), axis=0), pick)


def run(args, cfg) -> int:
    settings: GrowthSettings = build_growth_settings(args, cfg)
    _reject(args)
    train = settings.train

    from live3dgsavatar.core.avatar import (AvatarConfig, GaussianAvatar,
                                            inverse_sigmoid, rgb2sh0)
    from live3dgsavatar.core.io import load_ply
    from live3dgsavatar.core.io.ply import save_ply
    from live3dgsavatar.core.render import SimpleRasterizer, make_glctx
    from live3dgsavatar.core.types import Camera, Mesh
    from live3dgsavatar.data.masks import write_mask_record
    from live3dgsavatar.data.region_masks import RegionMasks
    from live3dgsavatar.data.scene import load_scene
    from live3dgsavatar.data.sources import ManifestSource, PrefetchSource
    from live3dgsavatar.pipeline.checkpoints import CheckpointManager
    from live3dgsavatar.pipeline.evaluate import make_evaluator
    from live3dgsavatar.pipeline.promote import (RunMeta, promote_run,
                                                 summarise_run, write_report)
    from live3dgsavatar.pipeline.render import (ForwardBundle, RenderSetup,
                                                make_render_fn)
    from live3dgsavatar.pipeline.settings import snapshot_structure_config
    from live3dgsavatar.tracking import view_turn
    from live3dgsavatar.training.geometry_reg import GeometryRegularizer, GeometrySpec
    from live3dgsavatar.training.objectives import Objective
    from live3dgsavatar.training.plans import GroupPlan, ParameterPlan
    from live3dgsavatar.training.trainer import Trainer

    torch.manual_seed(train.seed)
    random.seed(train.seed)
    device = torch.device(str(cfg.get("runtime.device", "cuda")))
    if not torch.cuda.is_available():
        raise SystemExit("[error] 训练需要 GPU。")

    target_dir = Path(train.models_dir) / train.subject / train.target_name
    if not args.dry_run and train.out_dir.exists():
        shutil.rmtree(train.out_dir)

    # ---------------------------------------------------------- 场景 --
    region_masks = None
    if train.regions.enabled:
        region_path = Path(train.regions.path)
        if not region_path.is_file():
            from live3dgsavatar.data.build.ensure import ensure_dataset_assets
            print(f"  区域掩码缺失，自动生成：{region_path.name}", flush=True)
            ensure_dataset_assets(Path(train.data_dir), surface=False, cache=False)
        try:
            region_masks = RegionMasks.load(region_path)
        except FileNotFoundError as exc:
            raise SystemExit(f"[error] {exc}") from None
        region_masks.band_px = float(train.regions.band_px)
    scene = load_scene(cfg, frames=-1, device=str(device))
    if scene.static is not None:
        raise SystemExit(
            "[error] 生长路线不接受复合拓扑（带 static_mesh 的模型）。"
            "它要的是纯头模型：--init-ply models/<对象>/base/model.ply")
    residual = bool(settings.head_residual.enabled)
    # 自由高斯是躯干，视角整体旋转；头绑定残差行仍属于头，按头转。
    scene.body_rotation = not residual

    train_src = ManifestSource(
        train.data_dir, split=train.train_split, test_ratio=train.test_ratio,
        split_mode=train.split_mode, monitor_frames=train.monitor_frames,
        device="cpu", seed=train.seed, max_frames=train.max_frames,
        random_bg=train.random_bg, region_masks=region_masks)
    val_src = ManifestSource(train.data_dir, split="monitor",
                             test_ratio=train.test_ratio,
                             split_mode=train.split_mode,
                             monitor_frames=train.monitor_frames, device="cpu",
                             region_masks=region_masks)

    if train.init_path is None:
        raise SystemExit("[error] 生长路线必须从纯头模型出发：--init-ply <ply>")
    avatar_cfg = AvatarConfig.from_yaml(
        snapshot_structure_config(train.model_cfg, train.out_dir)
        if not args.dry_run else train.model_cfg)
    avatar = load_ply(train.init_path, config=avatar_cfg, device=str(device))
    view_turn.mark_body(scene, avatar)

    print(f"训练 {train.subject}/{train.work}（{'头绑定残差' if residual else '生长模型'}）")
    print(f"  头层   : {train.init_path}（{avatar.num_gaussians} 个高斯）")
    print(f"  数据   : {train.data_dir}")
    if train.split_mode == "all":
        print(f"  训练集 : {len(train_src)} 帧（全部）  监控集 : {len(val_src)} 帧"
              f"（全量里的等间隔抽样，只用于选 checkpoint，不代表泛化）")
    else:
        print(f"  训练集 : {len(train_src)} 帧    验证集 : {len(val_src)} 帧")

    rasterizer = SimpleRasterizer()
    camera = Camera.from_intrinsics_extrinsics(
        K=scene.K, R=scene.R, T=scene.T,
        width=scene.width, height=scene.height).to(str(device))
    glctx = make_glctx()
    train_faces = scene.faces.to(device)
    train_uvs = scene.uvs.to(device)
    train_uv_faces = scene.uv_faces.to(device)

    def make_mesh(verts: torch.Tensor) -> Mesh:
        return Mesh(verts=verts.to(device), faces=train_faces, uvs=train_uvs,
                    uv_faces=train_uv_faces)

    # ---------------------------------------------------------- 生长 --
    n_head = int(avatar.num_gaussians)
    train_ids = list(range(0, len(scene.frames) - int(
        round(len(scene.frames) * train.test_ratio))))
    mask, image, pick = _reference_views(scene, Path(train.data_dir),
                                         train_ids, settings.ref_frames)
    ref = pick[len(pick) // 2]
    verts_mid = scene.frames_tensor([ref], device="cpu")[0].numpy()
    ring_idx = neck_ring(verts_mid, scene.faces.detach().cpu().numpy())
    born = None
    origin = None
    shoulder_mask = None
    if residual:
        # E6：原头层完全冻结，只 append 头绑定的残差子行。
        with torch.no_grad():
            ref_verts = scene.frames_tensor([ref], device=device)
            ref_w = scene.weights_tensor([ref], device=device)
            world = avatar.deform(make_mesh(ref_verts), ref_w).xyz[0]
        neck_y = float(verts_mid[ring_idx][:, 1].mean())
        valid = (~avatar.detached_rows).detach().cpu().numpy()
        parents = head_residual_parents(
            world.detach().cpu().numpy(), valid, neck_y,
            neck_mm=settings.head_residual.neck_mm,
            top_quantile=settings.head_residual.top_quantile,
            back_quantile=settings.head_residual.back_quantile,
            max_abs_x_mm=settings.head_residual.max_abs_x_mm,
            max_rows=settings.head_residual.max_rows,
            seed=train.seed)
        print(f"  颈根环 : {len(ring_idx)} 顶点（参考帧 {ref}）")
        print(f"  残差   : 选 {parents.size} 个头绑定父行"
              f"（颈根 ±{settings.head_residual.neck_mm:g} mm + "
              f"top q={settings.head_residual.top_quantile:g} / "
              f"back q={settings.head_residual.back_quantile:g}）")
        if parents.size == 0:
            print("  残差   : 0（无 neck residual，只保留独立/自适应 root 组）")
        if not args.dry_run:
            added = avatar.split_unified(
                torch.from_numpy(parents).to(device),
                scale_factor=settings.head_residual.scale_factor,
                opacity_factor=settings.head_residual.opacity_factor,
                jitter=settings.head_residual.jitter,
                mode="copy")
            gain = float(settings.head_residual.basis_gain)
            if gain != 1.0 and added:
                with torch.no_grad():
                    for name in ("xyz_b", "rotation_b", "color_b"):
                        getattr(avatar, name).data[:, n_head:] *= gain
            print(f"  总数   : {avatar.num_gaussians}（原头 {n_head} + "
                  f"头绑定残差 {added}，基增益 {gain:g}）")
            if settings.head_residual.outer_densify:
                # 只对已有外侧残差行追加更小的子行，不改父行选择。
                pworld = world.detach().cpu().numpy()[parents]
                outer = ((np.abs(pworld[:, 0]) >= settings.head_residual.outer_min_x_mm / 1000.0)
                         & (pworld[:, 1] < neck_y + 0.03))
                outer_idx = np.flatnonzero(outer)
                if outer_idx.size:
                    children = max(1, int(settings.head_residual.outer_children))
                    idx = np.repeat(n_head + outer_idx, children)
                    if idx.size > int(settings.head_residual.outer_max_rows):
                        idx = idx[:int(settings.head_residual.outer_max_rows)]
                    n_before_outer = int(avatar.num_gaussians)
                    added_outer = avatar.split_unified(
                        torch.from_numpy(idx).to(device),
                        scale_factor=settings.head_residual.outer_scale,
                        opacity_factor=settings.head_residual.outer_opacity,
                        jitter=settings.head_residual.outer_jitter,
                        mode="copy")
                    if gain != 1.0 and added_outer:
                        with torch.no_grad():
                            for name in ("xyz_b", "rotation_b", "color_b"):
                                getattr(avatar, name).data[:, n_before_outer:] *= gain
                    print(f"  外侧   : {outer_idx.size} 个父行 × {children} = "
                          f"{added_outer} 个子行（|x|≥{settings.head_residual.outer_min_x_mm:g} mm）")
                    print(f"  总数   : {avatar.num_gaussians}（原头 {n_head} + "
                          f"残差 {avatar.num_gaussians - n_head}）")
            if settings.head_residual.shoulder:
                # E13：独立肩部组，不从父行 split，也不继承父行局部 TBN。
                K_np = scene.K.detach().cpu().numpy().astype(np.float64)
                R_np = scene.R.detach().cpu().numpy().astype(np.float64)
                T_np = scene.T.detach().cpu().numpy().astype(np.float64)
                surf = build_surface(
                    verts_mid[ring_idx], K=K_np, R=R_np, T=T_np, mask=mask,
                    image=image,
                    step=settings.ring_step_mm / 1000.0,
                    spacing=settings.ring_spacing_mm / 1000.0,
                    margin=settings.ring_margin_mm / 1000.0,
                    max_rings=settings.max_rings)
                n_before_shoulder = int(avatar.num_gaussians)
                append_shoulder_rows(
                    avatar, surf, root_ids=ring_idx,
                    root_rest=verts_mid[ring_idx],
                    opacity=settings.head_residual.shoulder_opacity)
                shoulder_mask = torch.zeros(avatar.num_gaussians,
                                            dtype=torch.bool, device=device)
                shoulder_mask[n_before_shoulder:] = True
                print(f"  肩部   : {surf.rings} 环 × ~{surf.samples} = "
                      f"{surf.count} 个独立行（detached + 全局 T_root，"
                      f"颈根 {len(ring_idx)} 顶点，高度 {surf.height_m * 100:.0f} cm）")
                if settings.head_residual.shoulder_adaptive:
                    # E16：从参考帧躯干前景/轮廓采样，优先边缘，再网格补齐。
                    K_np = scene.K.detach().cpu().numpy().astype(np.float64)
                    R_np = scene.R.detach().cpu().numpy().astype(np.float64)
                    T_np = scene.T.detach().cpu().numpy().astype(np.float64)
                    c0 = verts_mid[ring_idx].mean(0)
                    cam0 = c0 @ R_np.T + T_np
                    uv0 = (K_np @ cam0)[:2] / max(float(cam0[2]), 1e-6)
                    neck_row = int(round(float(uv0[1])))
                    depth = float((np.asarray(surf.xyz) @ R_np.T + T_np)[:, 2].mean())
                    seeds = image_seeds(
                        mask, image, K_np, R_np, T_np, neck_row=neck_row,
                        depth=depth, stride=settings.head_residual.shoulder_stride,
                        max_rows=settings.head_residual.shoulder_max_rows)
                    n_before_adapt = int(avatar.num_gaussians)
                    append_image_rows(
                        avatar, seeds, root_ids=ring_idx,
                        root_rest=verts_mid[ring_idx],
                        opacity=settings.head_residual.shoulder_opacity)
                    n_adapt = int(avatar.num_gaussians) - n_before_adapt
                    if n_adapt:
                        shoulder_mask = torch.cat([
                            shoulder_mask,
                            torch.ones(n_adapt, dtype=torch.bool, device=device)])
                    print(f"  自适应 : 躯干前景/边缘 + {n_adapt} 行"
                          f"（neck_row={neck_row}, stride={settings.head_residual.shoulder_stride}）")
                if settings.head_residual.shoulder_densify:
                    # 只对 root 组靠近 GT 轮廓的行做局部增密；不改 head/neck。
                    follow_np = avatar.follow_root.detach().cpu().numpy()
                    f_idx = np.flatnonzero(follow_np)
                    rest = avatar.follow_rest_xyz.detach().cpu().numpy()[f_idx]
                    K_np = scene.K.detach().cpu().numpy().astype(np.float64)
                    R_np = scene.R.detach().cpu().numpy().astype(np.float64)
                    T_np = scene.T.detach().cpu().numpy().astype(np.float64)
                    cam = rest @ R_np.T + T_np
                    uv = (cam @ K_np.T)[:, :2] / np.clip(cam[:, 2:3], 1e-6, None)
                    u = np.clip(np.round(uv[:, 0]).astype(int), 0, mask.shape[1] - 1)
                    v = np.clip(np.round(uv[:, 1]).astype(int), 0, mask.shape[0] - 1)
                    m = mask.astype(bool)
                    er = m.copy()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        er &= np.roll(m, (dy, dx), axis=(0, 1))
                    edge = m & ~er
                    band = edge.copy()
                    for _ in range(2):
                        nb = band.copy()
                        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            nb |= np.roll(band, (dy, dx), axis=(0, 1))
                        band = nb
                    sel = np.flatnonzero(band[v, u])
                    if sel.size == 0:
                        sel = np.arange(f_idx.size)
                    if sel.size > int(settings.head_residual.shoulder_densify_count):
                        sel = sel[:int(settings.head_residual.shoulder_densify_count)]
                    idx = torch.from_numpy(f_idx[sel]).to(device)
                    n_before_dense = int(avatar.num_gaussians)
                    added = avatar.split_unified(
                        idx, scale_factor=0.5, opacity_factor=0.8,
                        jitter=0.6, mode="copy")
                    if added:
                        shoulder_mask = torch.cat([
                            shoulder_mask,
                            torch.ones(added, dtype=torch.bool, device=device)])
                    print(f"  局部增密: 边缘 {sel.size} 行 → +{added}（root 组）")
                if settings.head_residual.shoulder_gravity > 0:
                    # 局部“引力”：只对 root 组做 kNN 邻域均值的小步吸引。
                    fol = avatar.follow_root
                    rest = avatar.follow_rest_xyz[fol]
                    if int(rest.shape[0]) > 8:
                        k = min(6, int(rest.shape[0]) - 1)
                        for _ in range(max(1, settings.head_residual.shoulder_gravity_iters)):
                            d = torch.cdist(rest, rest)
                            d.fill_diagonal_(float("inf"))
                            nn = d.topk(k, largest=False).indices
                            mean = rest[nn].mean(dim=1)
                            rest = rest + float(settings.head_residual.shoulder_gravity) * (mean - rest)
                        avatar.follow_rest_xyz[fol] = rest
                        print(f"  局部引力: {int(rest.shape[0])} 行，k={k}，"
                              f"strength={settings.head_residual.shoulder_gravity:g}")
                if settings.head_residual.torso_mlp:
                    mode = settings.head_residual.torso_input
                    if settings.head_residual.torso_pose:
                        mode = "full"
                    avatar.enable_torso_mlp(
                        settings.head_residual.torso_hidden,
                        input_mode=mode,
                        depth=settings.head_residual.torso_depth,
                        rotation_basis=settings.head_residual.torso_rotation_basis,
                        color_basis=settings.head_residual.torso_color_basis)
                    print(f"  torsoMLP: {mode} → "
                          f"{settings.head_residual.torso_hidden}×"
                          f"{settings.head_residual.torso_depth} → K"
                          f"（独立于冻结 head MLP）")
                print(f"  总数   : {avatar.num_gaussians}（原头 {n_head} + "
                      f"颈根/残差 {n_before_shoulder - n_head} + "
                      f"独立/自适应 {int(shoulder_mask.sum())}）")
    else:
        K_np = scene.K.detach().cpu().numpy().astype(np.float64)
        R_np = scene.R.detach().cpu().numpy().astype(np.float64)
        T_np = scene.T.detach().cpu().numpy().astype(np.float64)
        surf = build_surface(
            verts_mid[ring_idx], K=K_np, R=R_np, T=T_np, mask=mask, image=image,
            step=settings.ring_step_mm / 1000.0,
            spacing=settings.ring_spacing_mm / 1000.0,
            margin=settings.ring_margin_mm / 1000.0,
            max_rings=settings.max_rings)
        # 出生尺度先压到上限之内，否则第一步就会渲染出一堆大盘片
        if settings.cap_tangent_mm > 0 or settings.cap_normal_mm > 0:
            t = settings.cap_tangent_mm / 1000.0 if settings.cap_tangent_mm > 0 else np.inf
            n = settings.cap_normal_mm / 1000.0 if settings.cap_normal_mm > 0 else np.inf
            surf.scaling = np.minimum(surf.scaling, np.array([t, t, n]))
        print(f"  颈根环 : {len(ring_idx)} 顶点（参考帧 {ref}）")
        print(f"  生长   : {surf.rings} 环 × ~{surf.samples} 采样 = "
              f"{surf.count} 个自由高斯，高度 {surf.height_m * 100:.0f} cm")
        if not args.dry_run:
            avatar.append_free(
                torch.from_numpy(surf.xyz).float(),
                rgb2sh0(torch.from_numpy(surf.color).float()).unsqueeze(1),
                torch.from_numpy(surf.scaling).float(),
                torch.from_numpy(surf.rotation).float(),
                torch.full((surf.count, 1), inverse_sigmoid(settings.birth_opacity)))
            born = avatar.detached_rows.clone()
            origin = avatar.xyz.detach().clone()
            print(f"  总数   : {avatar.num_gaussians}（头 {n_head} + 躯干 "
                  f"{avatar.num_detached}）")

    if args.dry_run:
        print("  [dry-run] 未执行训练（需要 GPU）")
        return 0

    # ------------------------------------------------- 冻结与锚（约束） --
    pins = []
    freeze_mlp = False
    if residual:
        # 原头层完全冻结；追加的残差行（索引 >= n_head）可训练。
        old_rows = torch.arange(avatar.num_gaussians, device=device) < n_head
        pins.append(ParamSnapshot(
            avatar, old_rows,
            ("xyz", "scaling", "rotation", "opacity", "color")))
        pins.append(ParamSnapshot(avatar, old_rows, COLUMN_PARAMS, axis=1))
        freeze_mlp = True
        print(f"  冻结   : 原头 {n_head} 行（base + 基列）；残差行可训，"
              "weight MLP 冻结")
    elif settings.freeze_head:
        # 头已经收敛：整块钉死（几何 + 颜色 + 不透明度）。
        # ⚠️ 只清梯度不够 —— Adam 的动量会把第一步的残留继续推几百步
        #    （实测头部尺度 36 mm → 120 mm），冻结要的是"一格都不动"。
        pins.append(ParamSnapshot(
            avatar, ~avatar.detached_rows,
            ("xyz", "scaling", "rotation", "opacity", "color")))
        # 头层的 blendshape 基列也属于“头”，漏冻结会让颈/肩继续变形。
        pins.append(ParamSnapshot(avatar, ~avatar.detached_rows,
                                  COLUMN_PARAMS, axis=1))
        freeze_mlp = True
        print("  冻结   : 头部整块钉死（base + 基列 + weight MLP；只训生出来的行）")
    if freeze_mlp and getattr(avatar.config, "use_weight_proj", False):
        # 共享的权重投影 MLP 同时影响头层；头层冻结时必须一起关掉。
        for p in avatar.weight_module.parameters():
            p.requires_grad_(False)
    # 自由行的形变基必须为零且永不为零；残差行是头绑定，基可以训练。
    if not residual:
        pins.append(ParamSnapshot(avatar, avatar.detached_rows, COLUMN_PARAMS,
                                  axis=1))
    if shoulder_mask is not None and not settings.head_residual.shoulder_local:
        # E13a：肩部只学外观；位置/尺度/旋转与局部基先冻结。
        freeze_geo = (("xyz", "rotation") if settings.head_residual.torso_scale
                      else ("xyz", "scaling", "rotation"))
        pins.append(ParamSnapshot(avatar, shoulder_mask, freeze_geo))
        if avatar.torso_mlp is None:
            pins.append(ParamSnapshot(avatar, shoulder_mask,
                                      ("xyz_b", "rotation_b"), axis=1))
            print("  肩部   : 几何/局部基冻结（只训颜色/不透明度）")
        else:
            print("  肩部   : 几何冻结；基由独立 torso MLP 驱动（可训）")
    static_hook = chain(*pins)
    residual_scale_cap = None
    if residual and (settings.head_residual.scale_cap_mm > 0
                     or settings.head_residual.normal_cap_mm > 0):
        residual_rows = torch.arange(avatar.num_gaussians,
                                     device=device) >= n_head
        residual_scale_cap = ScaleCap(
            settings.head_residual.scale_cap_mm / 1000.0,
            settings.head_residual.normal_cap_mm / 1000.0,
            residual_rows)
        print(f"  残差尺度: 切向 ≤{settings.head_residual.scale_cap_mm:g} mm / "
              f"法向 ≤{settings.head_residual.normal_cap_mm:g} mm")
    anchor = (None if residual else
              PositionAnchor(settings.anchor_mm / 1000.0, born.to(device),
                             origin))

    # 尺度上限：作用范围按"谁"选（头层颈部 / 生出来的行 / 全部）
    scale_cap = None
    if not residual and (settings.cap_tangent_mm > 0 or settings.cap_normal_mm > 0):
        with torch.no_grad():
            ref_verts = scene.frames_tensor([ref], device=device)
            ref_w = scene.weights_tensor([ref], device=device)
            world = avatar.deform(make_mesh(ref_verts), ref_w).xyz[0]
        ring_y = float(verts_mid[ring_idx][:, 1].mean())
        band = ((world[:, 1] > ring_y - 0.03) & (world[:, 1] < ring_y + 0.02))
        scope = settings.cap_scope
        if scope == "all":
            cap_mask = torch.ones(int(avatar.num_gaussians), dtype=torch.bool,
                                  device=device)
        elif scope == "born":
            cap_mask = avatar.detached_rows.clone()
        else:
            cap_mask = avatar.detached_rows | (~avatar.detached_rows & band)
        if settings.freeze_head:
            # 头部已被 ParamSnapshot 钉死：cap 若覆盖到这些行，会在写回之后
            # 再把它夹小 —— 等于"冻结"没生效，且报告里还写着"整块钉死"。
            cap_mask = cap_mask & avatar.detached_rows
        scale_cap = ScaleCap(settings.cap_tangent_mm / 1000.0,
                             settings.cap_normal_mm / 1000.0, cap_mask)
        print(f"  尺度上限: 切向 {settings.cap_tangent_mm:g} mm / 法向 "
              f"{settings.cap_normal_mm:g} mm（范围 {scope}，命中 "
              f"{int(cap_mask.sum())} 行）")
    if anchor is not None and anchor.enabled:
        print(f"  锚     : 生出来的行漂移半径 ≤ {settings.anchor_mm:g} mm")

    # E6 通用几何正则：只作用于追加的残差行。
    geo_reg = None
    if residual:
        geo_spec = GeometrySpec.from_config(cfg)
        overrides = {}
        for arg, key in (("geo_scale_soft", "scale_soft"),
                         ("geo_scale_soft_mm", "scale_soft_mm"),
                         ("geo_scale_smooth", "scale_smooth"),
                         ("geo_offset_smooth", "offset_smooth"),
                         ("geo_normal_smooth", "normal_smooth"),
                         ("geo_color_smooth", "color_smooth"),
                         ("geo_basis_l2", "basis_l2"),
                         ("geo_normal_align", "normal_align"),
                         ("geo_skin_mm", "skin_offset_mm"),
                         ("geo_start", "start")):
            value = getattr(args, arg, None)
            if value is not None:
                overrides[key] = value
        if overrides:
            geo_spec = replace(geo_spec, **overrides)
        if any(float(getattr(geo_spec, k)) > 0 for k in (
                "scale_soft", "scale_smooth", "offset_smooth",
                "normal_smooth", "color_smooth", "basis_l2",
                "normal_align")):
            geo_spec = replace(geo_spec, enabled=True)
        if geo_spec.active:
            residual_rows = torch.arange(
                avatar.num_gaussians, device=device) >= n_head
            geo_reg = GeometryRegularizer(
                geo_spec, avatar, train_uvs, train_uv_faces,
                rows=residual_rows)
            print(f"  几何正则: {geo_spec.describe()}（只作用于残差行）")

    residual_energy = None
    if residual and (settings.head_residual.energy > 0
                     or settings.head_residual.scale_energy > 0):
        residual_rows = torch.arange(
            avatar.num_gaussians, device=device) >= n_head
        residual_energy = ResidualBasisEnergy(
            residual_rows, weight=settings.head_residual.energy,
            start=settings.head_residual.energy_start,
            scale_weight=settings.head_residual.scale_energy,
            scale_cap_mm=settings.head_residual.scale_energy_mm)
        print(f"  残差能量: 基 {settings.head_residual.energy:g} + "
              f"尺度×不透明度 {settings.head_residual.scale_energy:g}"
              f"（阈值 {settings.head_residual.scale_energy_mm:g} mm），"
              f"从第 {settings.head_residual.energy_start} 步开始")
    regularizer = geo_reg if geo_reg is not None else residual_energy

    # ------------------------------------------------------------ 优化 --
    plan = ParameterPlan.rgba_avatar_defaults(
        scene_extent=float(settings.scene_extent))
    if avatar.torso_mlp is not None:
        plan.groups["torso_mlp"] = GroupPlan(
            lr=float(settings.head_residual.torso_lr))
    if train.lr_scale != 1.0:
        plan = plan.scaled(train.lr_scale)
    objective = Objective.rgba_avatar_defaults()
    objective.mask_weight = train.mask_weight
    objective.ssim = train.ssim_weight
    objective.lpips = train.lpips_weight
    objective.lpips_from = train.lpips_from
    objective.alpha = float(cfg.get("train.pipeline.growth.alpha_weight", 0.1))
    objective.geometry = 1.0 if regularizer is not None else 0.0
    if region_masks is not None:
        objective.region_l1 = train.regions.loss
        objective.region_ssim = train.regions.ssim
    print(f"  损失   : L1（背景 {train.mask_weight:.2f}） + alpha "
          f"{objective.alpha:g}"
          + (f" + regions" if region_masks is not None else ""))

    nv_on = bool(residual and settings.head_residual.novel_view
                 and train.nv_enabled and train.nv_spill > 0)
    if nv_on:
        objective.nv_spill = float(train.nv_spill)
    setup = RenderSetup(stage="base", alpha_region=None, nv_enabled=nv_on,
                        nv_every=train.nv_every,
                        nv_spill=(float(train.nv_spill) if nv_on else 0.0),
                        nv_hole=0.0,
                        nv_margin=train.nv_margin, nv_alpha_min=train.nv_alpha_min,
                        nv_alpha_max=train.nv_alpha_max,
                        nv_yaws=tuple(float(v) for v in train.nv_yaws),
                        ownership=None, geometry=regularizer)
    forwards = ForwardBundle.from_setup(setup)
    if nv_on:
        print(f"  新视角 : 每 {train.nv_every} 步，yaw {list(train.nv_yaws)}，"
              f"spill {train.nv_spill:g}（相机绕转；hole 关闭）")
    else:
        print("  新视角 : 关闭")

    last_eval: dict[str, float] = {}
    evaluate = make_evaluator(
        avatar=avatar, rasterizer=rasterizer, scene=scene, device=device,
        make_mesh=make_mesh, camera=camera, stage="base",
        batch_size=train.batch_size, eval_frames=train.eval_frames,
        sel_ssim=train.sel_ssim, sel_lpips=train.sel_lpips,
        sel_frames=train.sel_frames, surfaces=None, forwards=forwards,
        geom_ref={}, last_eval=last_eval, mask_region=None)
    train.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(
        avatar=avatar, out_dir=train.out_dir, stage="base", val_source=val_src,
        evaluate=evaluate, eval_every=train.eval_every, patience=train.patience,
        min_delta=train.min_delta, early_stop_after=train.early_stop_after,
        save_every=train.save_every, early_metric=train.early_metric,
        last_eval=last_eval)

    train_source = train_src
    if train.workers > 0:
        train_source = PrefetchSource(train_source, train.batch_size,
                                      workers=train.workers,
                                      depth=max(2, train.workers * 2))
    print(f"  取数   : 预取 {train.workers} 线程（批 {train.batch_size}）")

    def _post_step():
        # 顺序有讲究：先写回被钉死的参数，再让锚/尺度上限在**写回之后**生效，
        # 否则冻结行会被快照还原、卡尺度的效果当场丢失。
        if static_hook is not None:
            static_hook()
        if residual_scale_cap is not None:
            residual_scale_cap(avatar)
        if anchor is not None:
            anchor(avatar)
        if scale_cap is not None:
            scale_cap(avatar)

    data_w2c = torch.eye(4, dtype=torch.float32)
    data_w2c[:3, :3] = scene.R.detach().cpu()
    data_w2c[:3, 3] = scene.T.detach().cpu()
    render_fn = make_render_fn(
        avatar=avatar, rasterizer=rasterizer, scene=scene, device=device,
        make_mesh=make_mesh, camera=camera, data_w2c=data_w2c, glctx=glctx,
        train_faces=train_faces, pose_driver=None, supported_face=None,
        surfaces=None, setup=setup, forwards=forwards)
    params = avatar.parameter_groups()
    if freeze_mlp and getattr(avatar.config, "use_weight_proj", False):
        # 头层冻结后 weight MLP 没有可训参数，不能作为空组传给优化器。
        params.pop("weight_module", None)
        plan.groups.pop("weight_module", None)
    trainer = Trainer(source=train_source, plan=plan, objective=objective,
                      render_fn=render_fn, params=params,
                      iterations=train.iterations, batch_size=train.batch_size,
                      blend_start=train.blend_start, hooks=ckpt.hooks,
                      device=device, post_step=_post_step)
    ckpt.start()
    report = trainer.run()

    final_ply = train.out_dir / "model.ply"
    save_ply(avatar, final_ply)
    print(f"\n最终模型：{final_ply}（累计 {ckpt.elapsed():.1f}s）")
    meta = RunMeta.of(train, metric_name=ckpt.metric_name)
    summarise_run(meta, report, ckpt.timing)
    report_path, _ = write_report(out_dir=train.out_dir, meta=meta,
                                 report=report, val_hook=ckpt.val_hook,
                                 timing=ckpt.timing)
    name = train.work
    try:
        promote_run(out_dir=train.out_dir, report_path=report_path,
                    target=Path(train.models_dir) / train.subject / name,
                    subject=train.subject, name=name,
                    structure_config=train.model_cfg,
                    extra_files=(write_mask_record(
                        train.out_dir, train.mask, dataset=train.subject),))
    except (FileExistsError, FileNotFoundError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0
