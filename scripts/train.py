#!/usr/bin/env python
"""训练入口：在**我们自己的管线**上训一个约简高斯 blendshape 头像。

流程：

1. 从 `datasets/<subject>/` 读 `render_inputs.npz` + 图像，末尾 N 帧作验证
2. 从模型目录的 `config.yaml`（没有就用 `configs/model.yaml`）读网络结构
3. 用 UV 绑定初始化高斯，按参数计划优化，期间定期验证/存档
4. 产出：`model_XXXXXX.ply` + `report.json`（含验证指标与耗时）

用法::

    conda activate live3dgs
    python scripts/train.py --subject <对象> --work-name <版本>
    python scripts/train.py --subject <对象> --work-name base --recipe base

默认超参取 `configs/train.yaml`：batch 8、20000 步、blend_start 0、
L1 + SSIM 0.1 + 新视角 spill；LPIPS 默认关。验证集取末尾 30%。

**分工**：本入口只做**纯头层** —— 它是纯头数据的高质量实现，也是统一模型的
对照基线。`--layer all`（默认）与 `--layer head` 是纯头层的两种口径，差别只在
姿态驱动与本层区域 alpha。"一个高斯集同时覆盖头和上半身"是另一条路线，走
`scripts/train_unified.py`（编排在 `src/live3dgsavatar/unified/`）—— 拓扑、
数据、策略都不同，硬塞进同一个 `main` 只会让两边都不敢改。

**参数解析不在这里**：所有"命令行 > 环境变量 > YAML > 兜底"的解析都在
`live3dgsavatar.pipeline.settings`，结果是不可变的 `TrainSettings`；
本脚本只做编排（建数据源、建模型、跑 Trainer、落盘与装入模型目录）。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: F401
# `resolve_structure_config` / `snapshot_structure_config` 在测试里从本脚本
# 取用（历史入口），实现已迁到 pipeline；这里保留再导出。
from live3dgsavatar.pipeline import (  # noqa: E402, F401
    apply_recipe, build_settings, load_recipe, resolve_structure_config,
    snapshot_structure_config)
from live3dgsavatar.pipeline import args as args_parser  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """命令行解析：开关定义在 `pipeline.args`（与统一模型入口共用）。"""
    return args_parser.build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from live3dgsavatar.config import load_config

    cfg = load_config()

    # 配方文件是参数的唯一来源：入口只传 --recipe，不重复写具体数值。
    if args.recipe:
        recipe = load_recipe(args.recipe)
        if args.model_config is None and recipe.get("model_config"):
            args.model_config = Path(str(recipe["model_config"]))
        apply_recipe(cfg, recipe)

    if not bool(cfg.get("train.pipeline.enabled", True)):
        raise SystemExit(
            "[error] train.pipeline.enabled=false：训练入口已关闭（configs/train.yaml）")
    settings = build_settings(args, cfg)
    from live3dgsavatar.pipeline import get_family
    if not get_family(settings.family).head_only:
        raise SystemExit(
            f"[error] {settings.family} 不是纯头家族；头 + 躯干请走 "
            "scripts/train_unified.py")
    subject, work = settings.subject, settings.work
    # work 写回配置：`load_scene` 按 (subject, work) 找拓扑与静态段，续训已有
    # 版本时必须跟"这次训的 work"一致（合并模型的复合拓扑走 train_unified.py）。
    cfg.set("work_name", work)
    data_dir, out_dir = settings.data_dir, settings.out_dir
    models_dir = settings.models_dir
    target_name = settings.target_name
    model_cfg = settings.model_cfg
    init_path = settings.init_path
    stage = settings.stage
    iterations, batch_size, blend_start = (settings.iterations,
                                           settings.batch_size,
                                           settings.blend_start)
    test_ratio, eval_every, eval_frames = (settings.test_ratio,
                                           settings.eval_every,
                                           settings.eval_frames)
    save_every, patience, min_delta = (settings.save_every, settings.patience,
                                       settings.min_delta)
    workers, lr_scale, seed = settings.workers, settings.lr_scale, settings.seed
    early_stop_after, early_metric = (settings.early_stop_after,
                                      settings.early_metric)
    mask_weight, ssim_weight, lpips_weight = (settings.mask_weight,
                                              settings.ssim_weight,
                                              settings.lpips_weight)
    lpips_from, alpha_weight = settings.lpips_from, settings.alpha_weight
    repair_schedule, repair_final_weight = (settings.repair_schedule,
                                            settings.repair_final_weight)
    repair_per_batch = settings.repair_per_batch
    repair_alpha_weight = float(args.repair_alpha_weight
                                if args.repair_alpha_weight is not None else 1.0)
    surface_spill, surface_margin, surface_every = (settings.surface_spill,
                                                    settings.surface_margin,
                                                    settings.surface_every)
    surface_point, surface_normal, surface_scale = (settings.surface_point,
                                                    settings.surface_normal,
                                                    settings.surface_scale)
    surface_size, surface_iso = settings.surface_size, settings.surface_iso
    surface_max_scale, surface_outside, surface_bg = (settings.surface_max_scale,
                                                      settings.surface_outside,
                                                      settings.surface_bg)
    nv_enabled, nv_every = settings.nv_enabled, settings.nv_every
    nv_hole, nv_spill = settings.nv_hole, settings.nv_spill
    nv_margin, nv_alpha_min, nv_alpha_max = (settings.nv_margin,
                                             settings.nv_alpha_min,
                                             settings.nv_alpha_max)
    nv_min_px, nv_frames = settings.nv_min_px, settings.nv_frames
    nv_yaws = list(settings.nv_yaws)
    max_frames, train_split = settings.max_frames, settings.train_split
    layer = settings.layer
    regions_enabled = settings.regions.enabled
    region_loss_cfg = settings.regions.loss
    region_ssim = settings.regions.ssim
    region_path = settings.regions.path
    region_band_px = settings.regions.band_px
    sel_ssim_weight, sel_lpips_weight = settings.sel_ssim, settings.sel_lpips
    sel_percept_frames = settings.sel_frames
    need_support = nv_enabled and nv_hole > 0

    from live3dgsavatar.data.sources import ManifestSource
    from live3dgsavatar.data.sources import Batch
    from live3dgsavatar.pipeline.sources import MixedHardSource

    # ---- 区域化（头/颈带/躯干）：路径/权重由 settings 解析，这里只加载 ----
    region_masks = None
    if regions_enabled:
        from live3dgsavatar.data.region_masks import RegionMasks
        try:
            region_masks = RegionMasks.load(region_path)
        except FileNotFoundError as exc:
            raise SystemExit(f"[error] {exc}") from None
        region_masks.band_px = float(region_band_px)
        import numpy as _np
        with _np.load(Path(data_dir) / "render_inputs.npz", allow_pickle=True) as _d:
            _n_frames = int(_d["mesh"].shape[0])
        if len(region_masks) < _n_frames:
            raise SystemExit(
                f"[error] 区域掩码只有 {len(region_masks)} 帧，少于数据集的 "
                f"{_n_frames} 帧；请重新运行 scripts/make_region_masks.py")
        print(f"  区域   : {Path(region_path).name}  过渡带 "
              f"{region_masks.band_px:g}px  有效帧 {region_masks.valid_ratio:.0%}")

    train_src = ManifestSource(data_dir, split=train_split, test_ratio=test_ratio,
                               device="cpu", seed=args.seed,
                               max_frames=(None if max_frames is None
                                           else int(max_frames)),
                               random_bg=bool(args.random_bg),
                               region_masks=region_masks)
    val_src = ManifestSource(data_dir, split="test", test_ratio=test_ratio,
                             device="cpu", region_masks=region_masks)

    print(f"训练 {subject}/{work}")
    print(f"  数据   : {data_dir}")
    print(f"  阶段   : {stage}")
    print(f"  训练集 : {len(train_src)} 帧    验证集 : {len(val_src)} 帧"
          f"（末尾 {test_ratio:.0%}）")
    target_dir = models_dir / subject / target_name
    # 训练结果直接落在 models/<对象>/<版本>，同名版本直接覆盖（没有 promote 流程）
    if not args.dry_run and out_dir.exists():
        if out_dir.resolve() in Path(model_cfg).resolve().parents:
            raise SystemExit(
                f"[error] 产物目录会删除结构配置：{model_cfg}\n"
                "         请先把 config 移出产物目录")
        shutil.rmtree(out_dir)

    from live3dgsavatar.core.avatar import AvatarConfig

    avatar_cfg = AvatarConfig.from_yaml(model_cfg)

    print(f"  结构   : {model_cfg}")
    print(f"           tex {avatar_cfg.tex_size}  D {avatar_cfg.num_basis_in}  "
          f"K {avatar_cfg.num_basis_blend}")
    print(f"  步数   : {iterations}   batch {batch_size}   "
          f"blend_start {blend_start}")
    print(f"  早停   : 每 {eval_every} 步验证，连续 {patience} 次 "
          f"< {min_delta:g} dB；第 {early_stop_after} 步后生效")
    if blend_start >= iterations:
        print(f"  [hint] blend_start({blend_start}) ≥ 步数({iterations})："
              "整段都不会启用形变基，只在拟合静态外观")

    if args.dry_run:
        b = train_src.random_batch(min(batch_size, 2))
        print(f"  [dry-run] batch: mesh {tuple(b.mesh.shape)}  "
              f"weight {tuple(b.blend_weight.shape)}  image {tuple(b.image.shape)}")
        if init_path is not None:
            print(f"  [dry-run] warm start: {init_path}")
        if nv_enabled:
            print(f"  [dry-run] 新视角监督: 每 {nv_every} 步，yaw {nv_yaws}，"
                  f"hole {nv_hole:g} + spill {nv_spill:g}"
                  f"（margin {nv_margin}px, alpha "
                  f"{nv_alpha_min:g}–{nv_alpha_max:g}）")
        if stage == "hard_surface":
            print(f"  [dry-run] 几何初始化: spill "
                  f"{surface_spill:g}（每 {surface_every} 步，"
                  f"margin {surface_margin}px）")
        print(f"  [dry-run] 产物目录 {out_dir}")
        print("  [dry-run] 未执行训练（需要 GPU）")
        return 0

    # 结构配置可能来自 models/<subject>/ 下的某个兄弟版本；训练期间那个目录
    # 可能被清理（例如重训时先删旧 best），所以立刻在产物目录留一份快照，
    # 后面训练/装入都用快照，避免结束时 copyfile 找不到源。
    try:
        model_cfg = snapshot_structure_config(model_cfg, out_dir)
    except FileNotFoundError:
        raise SystemExit(
            f"[error] 结构配置在训练开始前已被删除；"
            "可用 --model-config configs/model.yaml 指定一份")

    import random

    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("[error] 训练需要 GPU。可用 --dry-run 检查数据。")

    import nvdiffrast.torch as dr

    from live3dgsavatar.core.avatar import GaussianAvatar
    from live3dgsavatar.core.deform.binding import build_binding
    from live3dgsavatar.core.io import load_ply
    from live3dgsavatar.core.camera import orbit_w2c
    from live3dgsavatar.core.render import (SimpleRasterizer, render_frame,
                                            render_gaussians)
    from live3dgsavatar.core.render.faceid import detect_flip, face_id_map
    from live3dgsavatar.core.types import Camera, Mesh
    from live3dgsavatar.data.scene import load_scene
    from live3dgsavatar.training.objectives import Objective
    from live3dgsavatar.training.plans import GroupPlan, ParameterPlan
    from live3dgsavatar.training.trainer import Trainer

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(str(cfg.get("runtime.device", "cuda")))
    # ---- 几何与相机 ----
    scene = load_scene(cfg, frames=1, device=str(device))
    glctx = dr.RasterizeCudaContext()

    # 训练用拓扑/UV：来自数据集（FLAME + 牙齿）。头与上半身合一（复合拓扑）
    # 走 scripts/train_unified.py，这里只管纯头层。
    train_faces = scene.faces.to(device)
    train_uvs = scene.uvs.to(device)
    train_uv_faces = scene.uv_faces.to(device)

    def make_mesh(verts: torch.Tensor) -> Mesh:
        """`[B,V,3]` 世界空间顶点 → 训练用 Mesh（拓扑固定为数据集网格）。"""
        return Mesh(verts=verts.to(device), faces=train_faces, uvs=train_uvs,
                    uv_faces=train_uv_faces)

    if init_path is not None:
        avatar = load_ply(init_path, config=avatar_cfg, device=str(device))
        print(f"  初始化 : {init_path}（warm start）")
    else:
        binding = build_binding(train_uvs, train_uv_faces,
                                tex_size=avatar_cfg.tex_size, glctx=glctx,
                                device=device)
        avatar = GaussianAvatar(avatar_cfg, binding).to(device)

    rasterizer = SimpleRasterizer()

    # 头转（pose 驱动）需要 RDF 的 identity/pose；没有就退回相机绕转。
    # 本入口只训纯头层（`--layer all|head` 都是纯头），两种口径都必须用
    # **与 GT/修复图一致的头转语义**：`make_repairs.py`、`render_test.py`
    # 都走 PoseDriver.turn；这里若退回相机绕转，修复图（头转、相机不动）
    # 会被配到一个"相机绕头转"的网格上，角度/取景对不上，修复图就学不进去。
    # 躯干/复合拓扑走 `scripts/train_unified.py`，不在本入口。
    pose_driver = None
    try:
        from live3dgsavatar.tracking.pose_drive import PoseDriver
        pose_driver = PoseDriver(
            data_dir, device="cpu",
            neck_skin=getattr(scene, "static", None) is not None)
    except Exception as exc:  # 资产/拓扑不匹配等：不阻断训练
        print(f"  提示   : pose 驱动不可用（{exc}），退回相机绕转")
    print(f"  视角   : {'头转（PoseDriver）' if pose_driver is not None else '相机绕转'}")

    camera = Camera.from_intrinsics_extrinsics(
        K=scene.K, R=scene.R, T=scene.T,
        width=scene.width, height=scene.height).to(str(device))

    from live3dgsavatar.training.geometry_reg import (GeometryRegularizer,
                                                      GeometrySpec)
    geo_spec = GeometrySpec.from_config(cfg)
    geo_reg = None
    if geo_spec.active:
        seen = None
        if (geo_spec.color_smooth > 0 or geo_spec.unseen_color > 0
                or geo_spec.uv_diffuse > 0):
            import numpy as _np
            from live3dgsavatar.core.render.faceid import face_id_map as _fid
            with _np.load(data_dir / "render_inputs.npz",
                          allow_pickle=True) as _d:
                _meshes = _d["mesh"]
                n_all = int(_meshes.shape[0])
            n_vis = min(max(1, int(geo_spec.visibility_frames)), n_all)
            idx = _np.linspace(0, n_all - 1, n_vis).astype(int)
            counts = torch.zeros(int(scene.faces.shape[0]), dtype=torch.long)
            for i in idx:
                verts = torch.from_numpy(_meshes[int(i)].copy()).float()
                verts = verts.unsqueeze(0).to(device)
                ids = _fid(verts, scene.faces.to(device), camera, glctx,
                           flip_y=False)
                ids = ids[0] if ids.ndim == 3 else ids
                ids = ids[ids >= 0].detach().cpu()
                counts += torch.bincount(ids, minlength=counts.numel())
            seen = (counts > 0)[avatar.binding_face_id.cpu()]
            print(f"  未观测 : {int((~seen).sum())}/{len(seen)} 个高斯"
                  f"（{n_vis} 帧可见性统计）")
        geo_reg = GeometryRegularizer(geo_spec, avatar, train_uvs,
                                      train_uv_faces, seen=seen)
        print(f"  base正则 : {geo_spec.describe()}")
    print(f"  高斯数 : {avatar.num_gaussians}   基 K={avatar.num_basis}")

    # 几何初始化时，可把 SyncFix 修复图作为等比例额外观测。
    # 修复图没有相机/网格，用基准帧的 mesh + 目标 yaw 构造 camera。
    if args.repair_dir is not None:
        if stage not in ("hard_surface", "base"):
            raise SystemExit("--repair-dir 只用于 --stage hard_surface/base")
        from PIL import Image
        from live3dgsavatar.core.camera import (orbit_w2c_matrix, rotation_x,
                                                rotation_y)
        from live3dgsavatar.core.render.faceid import face_id_map
        from live3dgsavatar.core.types import Camera
        from live3dgsavatar.data.pose import rot6d_to_matrix, head_yaw
        from live3dgsavatar.evaluation.views import parse_view_label

        import numpy as _np
        with np.load(data_dir / "render_inputs.npz", allow_pickle=True) as d:
            meshes_np = d["mesh"]; weights_np = d["blend_weight"]
        labels = sorted(Path(args.repair_dir).glob("*.png"))
        if not labels:
            raise SystemExit(f"repair-dir 没有 PNG：{args.repair_dir}")
        # 修复图使用基准帧（第一个标签的 frame 表达式）
        base_idx = int(parse_view_label(labels[0].stem)["expr"][5:])
        base_mesh = torch.from_numpy(meshes_np[base_idx].copy()).float()
        base_weight = torch.from_numpy(weights_np[base_idx].copy()).float()
        head_R = torch.from_numpy(rot6d_to_matrix(
            base_weight.numpy()[None, 100:106])[0]).float()
        center = base_mesh.mean(dim=0)
        w2c_data = torch.eye(4, dtype=torch.float32)
        w2c_data[:3, :3] = scene.R.detach().cpu()
        w2c_data[:3, 3] = scene.T.detach().cpu()
        K_data = scene.K.detach().cpu()
        # 修复图是"头转、胸不动"：网格必须用同一套 pose 驱动重建，
        # 相机保持数据集相机；没有 RDF 跟踪结果才退回相机绕转。
        driver = pose_driver
        repair_batches = []
        for pth in labels:
            info = parse_view_label(pth.stem)
            yaw = float(info["yaw"])
            pitch = float(info["pitch"]) if info.get("pitch") is not None else 0.0
            if driver is not None:
                turned = driver.turn(base_idx, yaw, pitch)
                mesh_t = turned.mesh.unsqueeze(0)
                weight_t = turned.weight.unsqueeze(0)
                view = w2c_data
                cam = Camera(K=K_data, w2c=w2c_data.unsqueeze(0),
                             width=scene.width, height=scene.height).to("cuda")
            else:
                R_target = (rotation_x(0.0) @ rotation_y(yaw))[:3, :3]
                view = orbit_w2c_matrix(w2c_data, center, R_target @ head_R.T)
                cam = Camera(K=K_data, w2c=view.unsqueeze(0),
                             width=scene.width, height=scene.height).to("cuda")
                mesh_t = base_mesh.unsqueeze(0)
                weight_t = base_weight.unsqueeze(0)
            with torch.no_grad():
                ids = face_id_map(mesh_t.cuda(),
                                  scene.faces.cuda(), cam, glctx, flip_y=False)
                surf = (ids >= 0).unsqueeze(0).unsqueeze(0).cpu()
            raw = Image.open(pth)
            if raw.mode in ("RGBA", "LA") or "transparency" in raw.info:
                arr = _np.asarray(raw.convert("RGBA"), _np.float32)
                rgb = arr[..., :3]
                valid = arr[..., 3] > 127
            else:
                arr = _np.asarray(raw.convert("RGB"), _np.float32)
                rgb = arr
                valid = _np.ones(arr.shape[:2], bool)
            image = torch.from_numpy(rgb.transpose(2, 0, 1) / 255.0).float()
            # 修复帧的 alpha 不再是背景色 matte，而是几何有效区：
            # FLAME 表面 ∩ base 渲染 alpha（生成时写入 alpha 通道）。
            # 光度损失只在这个有效区内；alpha 目标仍是完整 surface，
            # 所以 base 没画到的洞/颈部由 alpha 项补完整度，但不会学灰底。
            mask = torch.from_numpy(valid[None, None]).bool() & surf.bool()
            repair_batches.append(Batch(
                mesh=mesh_t, blend_weight=weight_t,
                image=image.unsqueeze(0), mask=mask,
                indices=torch.tensor([base_idx], dtype=torch.long),
                K=K_data.unsqueeze(0), w2c=view.unsqueeze(0),
                surface=surf))
        with _np.load(data_dir / "surface_masks.npz") as d:
            surface_masks = {int(k): torch.from_numpy(d[k].copy()).bool()
                              for k in d.files}
        train_src = MixedHardSource(
            train_src, repair_batches, surface_masks, K_data, w2c_data,
            repair_per_batch=args.repair_per_batch,
            schedule=repair_schedule,
            total_steps=int(iterations),
            final_weight=repair_final_weight,
            repair_alpha_weight=repair_alpha_weight)
        ratio = (f"{int(args.repair_per_batch)}:{int(batch_size) - int(args.repair_per_batch)}"
                 if args.repair_per_batch is not None else "1:1")
        print(f"  初始化混合: {len(repair_batches)} 张修复图，batch 修复:真实={ratio}")

    # 数据相机（world→camera）：修复图/新视角监督共用
    w2c_data = torch.eye(4, dtype=torch.float32)
    w2c_data[:3, :3] = scene.R.detach().cpu()
    w2c_data[:3, 3] = scene.T.detach().cpu()
    plan = ParameterPlan.rgba_avatar_defaults(
        scene_extent=float(cfg.get("train.pipeline.scene_extent", 1.0)))
    if args.freeze_xyz:
        plan = ParameterPlan(
            groups={k: v for k, v in plan.groups.items()
                    if k not in ("xyz", "xyz_b")},
            scene_extent=plan.scene_extent)
        print("  位移   : 冻结几何初始化 xyz / xyz_b")
    hard_xyz_lr = (args.hard_xyz_lr if args.hard_xyz_lr is not None
                   else (cfg.get("train.pipeline.hard_surface.xyz_lr")
                         if stage == "hard_surface" else None))
    if hard_xyz_lr is not None:
        from live3dgsavatar.training.plans import GroupPlan
        plan.groups["xyz"] = GroupPlan(
            lr=float(hard_xyz_lr),
            final_lr=float(hard_xyz_lr) * 0.1,
            max_steps=30000)
        print(f"  硬位移 : xyz lr {hard_xyz_lr:g}（轻度）")
    if lr_scale != 1.0:
        plan = plan.scaled(lr_scale)
    def params_groups():
        return avatar.parameter_groups()

    # 几何初始化允许微小形变（补偿 FLAME/RDF 误差），但每步把切空间偏移投影到
    # 上限之内：否则长期训练时 1% 的高斯会慢慢漂到表面外 8mm+，既不再是
    # 几何初始化，也浪费步数。
    offset_guard = None
    if stage == "hard_surface":
        cap = float(args.hard_offset_cap if args.hard_offset_cap is not None
                    else cfg.get("train.pipeline.hard_surface.max_offset", 0.003))
        if cap > 0:
            def offset_guard() -> None:
                with torch.no_grad():
                    n = avatar.xyz.data.norm(dim=-1, keepdim=True)
                    f = (cap / n.clamp_min(1e-8)).clamp(max=1.0)
                    avatar.xyz.data.mul_(f)
            print(f"  硬偏移 : 切空间偏移上限 {cap * 1000:.1f} mm（每步投影）")
    objective = Objective.rgba_avatar_defaults()
    # mask 口径由家族决定（base/avatar=surface，rgb=full），解析一次并写进
    # 模型目录的 mask.json；验证/评测脚本读同一份，不再各写一套。
    from live3dgsavatar.data.masks import FrameMasks, write_mask_record

    mask_spec = settings.mask
    territory = mask_spec.enabled
    territory_dilate = int(mask_spec.dilate)
    mask_out = float(settings.outside_alpha)
    masker = FrameMasks.ensure(data_dir, mask_spec) if territory else None
    if masker is not None:
        print(f"  mask    : {mask_spec.describe()}（{len(masker)} 帧，"
              f"mask 外 alpha 权重 {mask_out:g}）")
    # 地盘开着时，mask 外（= 网格外）的像素必须**完全**不进 L1：mask_weight 是
    # "mask 外的权重"，只有 0 才是真的不看。
    objective.mask_weight = (0.0 if (stage == "hard_surface" or territory)
                             else mask_weight)
    objective.mask_out = (float(mask_out) if territory else 0.0)
    objective.nv_hole = nv_hole
    objective.nv_spill = nv_spill
    objective.surface_spill = surface_spill
    objective.surface_point = surface_point
    objective.surface_normal = surface_normal
    objective.surface_scale = surface_scale
    objective.surface_size = surface_size
    objective.surface_iso = surface_iso
    objective.surface_outside = surface_outside
    objective.surface_bg = surface_bg
    objective.alpha = alpha_weight
    objective.geometry = 1.0 if geo_reg is not None else 0.0
    objective.ssim = ssim_weight
    objective.lpips = lpips_weight
    objective.lpips_from = lpips_from
    # 区域化光度损失：三块各自归一化（见 core.regions / training.objectives）
    if region_masks is not None:
        objective.region_l1 = region_loss_cfg
        objective.region_ssim = region_ssim
    supported_face = None
    effective_mask_weight = (0.0 if (stage == "hard_surface" or territory)
                             else mask_weight)
    loss_terms = [f"L1（背景权重 {effective_mask_weight:.2f}）"]
    if territory:
        loss_terms.append(f"地盘=FLAME 支撑面+{territory_dilate}px（网格外不看）")
    if nv_spill > 0:
        loss_terms.append(f"nv_spill {nv_spill:g}")
    if nv_hole > 0:
        loss_terms.append(f"nv_hole {nv_hole:g}")
    if surface_spill > 0:
        loss_terms.append(f"surface_spill {surface_spill:g}")
    if region_masks is not None:
        loss_terms.append(
            f"regions(头/颈带/躯干 {region_loss_cfg[0]:g}/{region_loss_cfg[1]:g}"
            f"/{region_loss_cfg[2]:g}，带 {region_masks.band_px:g}px，"
            f"有效帧 {region_masks.valid_ratio:.0%})")
    if surface_point > 0:
        loss_terms.append(f"surface_point {surface_point:g}")
    if surface_normal > 0:
        loss_terms.append(f"surface_normal {surface_normal:g}")
    if surface_scale > 0:
        loss_terms.append(f"surface_scale {surface_scale:g}")
    if surface_size > 0:
        loss_terms.append(f"surface_size {surface_size:g}")
    if surface_iso > 0:
        loss_terms.append(f"surface_iso {surface_iso:g}")
    if surface_outside > 0:
        loss_terms.append(f"surface_outside {surface_outside:g}")
    if surface_bg > 0:
        loss_terms.append(f"surface_bg {surface_bg:g}")
    if repair_schedule != "none":
        loss_terms.append(f"修复图退火 {repair_schedule}"
                          f"（末权重 {repair_final_weight:g}）")
    if alpha_weight > 0:
        loss_terms.append(f"alpha {alpha_weight:g}(对 loss_mask；修复=几何有效区)")
    if ssim_weight > 0:
        loss_terms.append(f"ssim {ssim_weight:g}")
    if lpips_weight > 0:
        loss_terms.append(f"lpips {lpips_weight:g}")
    print(f"  损失   : {' + '.join(loss_terms)}")
    if ssim_weight > 0 or lpips_weight > 0:
        print(f"  感知项 : SSIM {ssim_weight:g} + LPIPS {lpips_weight:g}"
              f"（LPIPS 第 {lpips_from} 步后启用）")
    else:
        print("  感知项 : 关闭（SSIM/LPIPS 只在后训练 refine 启用）")
    if nv_enabled:
        print(f"  新视角 : 每 {nv_every} 步，yaw {nv_yaws}，"
              f"hole {nv_hole:g} + spill {nv_spill:g}"
              f"（margin {nv_margin}px, alpha {nv_alpha_min:g}–{nv_alpha_max:g}）")
    else:
        print("  新视角 : 关闭")
    if stage == "hard_surface":
        print(f"  几何初始化 : spill {surface_spill:g}"
              f"（每 {surface_every} 步，margin {surface_margin}px），"
              f"point {surface_point:g} + normal {surface_normal:g} + "
              f"scale {surface_scale:g} + size {surface_size:g} + "
              f"iso {surface_iso:g} + outside {surface_outside:g} + "
              f"bg {surface_bg:g}（cap {surface_max_scale:g}m）")
    from live3dgsavatar.pipeline.evaluate import make_evaluator
    from live3dgsavatar.pipeline.render import (ForwardBundle, RenderSetup,
                                                SurfaceMaskCache,
                                                make_render_fn)

    setup = RenderSetup(
        stage=stage,
        alpha_region=(layer if (region_masks is not None
                                and layer == "head") else None),
        surface_spill=surface_spill, surface_margin=surface_margin,
        surface_every=surface_every, surface_point=surface_point,
        surface_normal=surface_normal, surface_scale=surface_scale,
        surface_size=surface_size, surface_iso=surface_iso,
        surface_outside=surface_outside, surface_bg=surface_bg,
        surface_max_scale=surface_max_scale,
        nv_enabled=nv_enabled, nv_every=nv_every, nv_hole=nv_hole,
        nv_spill=nv_spill, nv_margin=nv_margin, nv_alpha_min=nv_alpha_min,
        nv_alpha_max=nv_alpha_max, nv_yaws=tuple(float(v) for v in nv_yaws),
        territory=territory, territory_dilate=territory_dilate,
        mask_out=(mask_out if territory else 0.0),
        geometry=geo_reg)
    forwards = ForwardBundle.from_setup(setup)

    surfaces = None
    if stage == "hard_surface" or territory:
        surfaces, hit = SurfaceMaskCache.load(
            scene, camera, glctx, device, data_dir / "surface_masks.npz")
        if hit:
            print(f"  表面mask: 缓存 {len(surfaces.cache)} 帧（surface_masks.npz）")
        else:
            print("  表面mask: 未找到缓存，训练中按需光栅化（可能较慢）",
                  flush=True)

    last_eval: dict[str, float] = {}
    geom_ref: dict[str, tuple] = {}

    evaluate = make_evaluator(
        avatar=avatar, rasterizer=rasterizer, scene=scene, device=device,
        make_mesh=make_mesh, camera=camera, stage=stage, batch_size=batch_size,
        eval_frames=eval_frames, sel_ssim=sel_ssim_weight,
        sel_lpips=sel_lpips_weight, sel_frames=sel_percept_frames,
        surfaces=surfaces, forwards=forwards, geom_ref=geom_ref,
        last_eval=last_eval,
        mask_region=(layer if layer == "head" else None), masker=masker)

    out_dir.mkdir(parents=True, exist_ok=True)

    # 存档 / 验证 / 早停：与其他训练入口共用一套装配（pipeline/checkpoints.py）。
    from live3dgsavatar.pipeline.checkpoints import CheckpointManager

    ckpt = CheckpointManager(
        avatar=avatar, out_dir=out_dir, stage=stage, val_source=val_src,
        evaluate=evaluate, eval_every=eval_every, patience=patience,
        min_delta=min_delta, early_stop_after=early_stop_after,
        save_every=save_every, early_metric=early_metric, last_eval=last_eval)
    hooks = ckpt.hooks
    val_hook, timing = ckpt.val_hook, ckpt.timing
    if need_support:
        def sample_face_stats(n_frames: int):
            """逐面真实前景像素数（只统计真实数据，给新视角 hole 用）。

            脖子/胸口在图像里是背景，mask 会排除，所以不会被当成"看到过"。
            """
            n_faces = int(train_faces.shape[0])
            counts = np.zeros(n_faces, np.int64)
            flip = None
            seen = 0
            bg_stats = torch.zeros(1, 3, 1, 1, device=device)
            for batch in train_src.iter_batches(batch_size):
                for i in range(batch.mesh.shape[0]):
                    if seen >= n_frames:
                        break
                    verts = batch.mesh[i:i + 1].to(device)
                    weight_i = batch.blend_weight[i:i + 1].to(device)
                    if flip is None:
                        mesh = make_mesh(verts)
                        with torch.no_grad():
                            out = render_frame(avatar, rasterizer, mesh,
                                               weight_i, camera, bg_stats)
                        flip, _ = detect_flip(
                            verts, train_faces, camera, glctx,
                            out.alpha[0, 0].detach().cpu().numpy())
                    ids = face_id_map(verts, train_faces, camera, glctx,
                                      flip_y=flip).detach().cpu().numpy()
                    fg = batch.mask[i, 0].numpy() > 0.5
                    sel = fg & (ids >= 0)
                    if bool(sel.any()):
                        np.add.at(counts, ids[sel], 1)
                    seen += 1
                if seen >= n_frames:
                    break
            print(f"  逐面前景统计: {seen} 帧，"
                  f"{int((counts > 0).sum())} 个面被看到", flush=True)
            return counts

        counts = sample_face_stats(nv_frames)
        supported_face = torch.as_tensor(counts >= int(nv_min_px),
                                         device=device)
        print(f"  新视角支持面: {int(supported_face.sum())}/"
              f"{supported_face.numel()}（≥{nv_min_px} px）", flush=True)

    from live3dgsavatar.data.sources import PrefetchSource

    if float(args.angle_weight) > 0:
        from live3dgsavatar.data.pose import angle_weights, head_yaw
        with np.load(data_dir / "render_inputs.npz", allow_pickle=True) as _d:
            _bw = np.asarray(_d["blend_weight"], dtype=np.float32)
        _yaw = np.abs(head_yaw(_bw))
        train_src.set_sample_weights(
            angle_weights(_yaw, scale=float(args.angle_weight), floor=1.0))
        print(f"  采样   : 按 |yaw| 加权（每 {float(args.angle_weight):g}° 翻倍）")

    train_source = train_src
    if workers > 0:
        train_source = PrefetchSource(train_source, batch_size, workers=workers,
                                      depth=max(2, workers * 2))
    print(f"  取数   : 预取 {workers} 线程（批 {batch_size}）")
    if getattr(train_src, "has_image_cache", False):
        print("  取数   : 使用 images.npy 缓存（跳过 PNG 解码）")
    else:
        print("  取数   : 逐帧解 PNG —— 可跑 scripts/cache_images.py 加速")

    densify_hook = None
    if args.densify:
        avatar_cfg = cfg.get("train.pipeline.avatar", {}) or {}
        dcfg = avatar_cfg.get("densify", {}) or {}
        d_every = int(args.densify_every if args.densify_every is not None
                      else dcfg.get("every", 300))
        d_count = int(args.densify_count if args.densify_count is not None
                      else dcfg.get("count", 500))
        d_max = int(args.densify_max if args.densify_max is not None
                    else dcfg.get("max_gaussians", avatar.num_gaussians * 2))
        d_op = float(args.densify_prune_opacity
                     if args.densify_prune_opacity is not None
                     else dcfg.get("prune_opacity", 0.01))
        d_jitter = float(args.densify_split_jitter
                         if args.densify_split_jitter is not None
                         else dcfg.get("split_jitter", 0.8))
        d_state = {"step": 0}

        d_hole = float(dcfg.get("split_hole_weight", 0.0))
        d_pattern = str(dcfg.get("split_pattern", "random"))
        d_mode = str(args.densify_split_mode
                     if args.densify_split_mode is not None
                     else dcfg.get("split_mode", "copy"))
        d_scale = float(dcfg.get("split_scale", 0.7))
        d_state = {"step": 0, "splits": 0}

        def densify_post():
            d_state["step"] += 1
            if d_state["step"] % d_every != 0:
                return
            if int(avatar.num_gaussians) >= d_max:
                return
            idx = None
            try:
                lb, lo = trainer.last_batch, trainer.last_out
                if lb is None or lo is None:
                    return
                nf = int(scene.faces.shape[0])
                face_err = torch.zeros(nf, device=device)
                face_cnt = torch.zeros(nf, device=device)
                face_hole = torch.zeros(nf, device=device)
                for i in range(int(lb.mesh.shape[0])):
                    if getattr(lb, "K", None) is not None:
                        cam_i = Camera(K=lb.K[i:i+1].to(device),
                                       w2c=lb.w2c[i:i+1].to(device),
                                       width=scene.width,
                                       height=scene.height).to(device)
                    else:
                        cam_i = camera
                    v = lb.mesh[i:i+1].to(device)
                    ids = face_id_map(v, scene.faces.to(device), cam_i,
                                      glctx, flip_y=False)
                    if ids.ndim == 3:
                        ids = ids[0]
                    err = (lo.color[i:i+1] - lb.image[i:i+1].to(device)).abs().mean(1).reshape(-1)
                    ids = ids.reshape(-1)
                    m = lb.mask[i:i+1, 0].to(device).reshape(-1).bool()
                    valid = (ids >= 0) & m
                    if bool(valid.any()):
                        f = ids[valid].long()
                        face_err.index_add_(0, f, err[valid])
                        face_cnt.index_add_(0, f, torch.ones_like(
                            err[valid], dtype=face_cnt.dtype))

                # 大角度覆盖缺口：渲染一个随机侧视角，统计表面内 alpha<0.5
                # 的像素。颜色残差会把"有高斯但纹理糊"和"根本没盖住"混在一起，
                # 这一项专门找后者，让分裂长到真正缺覆盖的面上。
                if d_hole > 0:
                    i = random.randrange(int(lb.mesh.shape[0]))
                    yaw_nv = float(random.choice((-40.0, -30.0, 30.0, 40.0)))
                    if pose_driver is not None:
                        turned = pose_driver.turn(int(lb.indices[i]), yaw_nv, 0.0)
                        verts_nv = turned.mesh.unsqueeze(0).to(device)
                        weight_nv = turned.weight.unsqueeze(0).to(device)
                        cam_nv = Camera(K=scene.K,
                                        w2c=w2c_data.unsqueeze(0).to(device),
                                        width=scene.width,
                                        height=scene.height).to(device)
                    else:
                        verts_nv = lb.mesh[i:i + 1].to(device)
                        weight_nv = lb.blend_weight[i:i + 1].to(device)
                        center_nv = verts_nv[0].mean(dim=0).detach().cpu()
                        view_nv = orbit_w2c(w2c_data, center_nv, yaw_nv, 0.0)
                        cam_nv = Camera(K=scene.K,
                                        w2c=view_nv.unsqueeze(0).to(device),
                                        width=scene.width,
                                        height=scene.height).to(device)
                    mesh_nv = Mesh(verts=verts_nv, faces=scene.faces.to(device),
                                   uvs=scene.uvs.to(device),
                                   uv_faces=scene.uv_faces.to(device))
                    with torch.no_grad():
                        ids_nv = face_id_map(verts_nv, scene.faces.to(device),
                                             cam_nv, glctx, flip_y=False)
                        gs_nv = avatar.deform(mesh_nv, weight_nv)
                        out_nv = render_gaussians(
                            gs_nv, rasterizer, cam_nv,
                            torch.zeros(1, 3, 1, 1, device=device))
                        surf_nv = ids_nv >= 0
                        hole_nv = (out_nv.alpha[0, 0] < 0.5) & surf_nv
                        if bool(surf_nv.any()):
                            f_nv = ids_nv[surf_nv].long()
                            face_hole.index_add_(0, f_nv, hole_nv[surf_nv].float())

                cnt = face_cnt.clamp_min(1.0)
                err_mean = face_err / cnt
                err_mean = err_mean / err_mean.max().clamp_min(1e-8)
                hole_rate = face_hole / cnt
                score = d_hole * hole_rate + (1.0 - d_hole) * err_mean
                if float(score.max()) > 0:
                    idx = avatar.residual_indices(
                        score,
                        min(d_count, d_max - int(avatar.num_gaussians)),
                        min_opacity=d_op,
                        max_offset=float(dcfg.get("max_offset", 0.08)))
            except Exception as e:
                print(f"  [densify] 残差选择失败：{e}", flush=True)
            if idx is None or idx.numel() == 0:
                return
            n_before = int(avatar.num_gaussians)
            added = avatar.split_unified(
                idx, scale_factor=(d_scale if d_mode == "subdivide" else 0.5),
                jitter=d_jitter, pattern=d_pattern,
                phase=d_state["splits"] % 8, mode=d_mode)
            d_state["splits"] += 1
            if added:
                with torch.no_grad():
                    # 已有高斯全部保留；只剪本次新增的低 opacity 副本。
                    keep = torch.ones(int(avatar.num_gaussians), dtype=torch.bool,
                                      device=avatar.opacity.device)
                    keep[n_before:] = (
                        torch.sigmoid(avatar.opacity).squeeze(-1)[n_before:] >= d_op)
                avatar.prune_unified(keep)
                trainer.rebuild_optimizer()
                print(f"  [densify] split +{added} → {int(avatar.num_gaussians)}", flush=True)
        densify_hook = densify_post

    # 复合拓扑上的"静态段只学颜色"属于统一模型路线，走 scripts/train_unified.py；
    # 这里（纯头层 / 独立躯干层）只有一个可选的后处理钩子。
    scale_cap = None
    cap_t = float(getattr(args, "scale_cap_mm", None) or 0.0)
    cap_n = float(getattr(args, "scale_cap_normal_mm", None) or 0.0)
    from live3dgsavatar.training.param_mask import ScaleCap, chain

    if cap_t > 0 or cap_n > 0:
        scale_cap = ScaleCap(cap_t / 1000.0, cap_n / 1000.0, avatar=avatar)
        print(f"  尺度上限: 切向 {cap_t:g} mm / 法向 {cap_n:g} mm（每步投影）")
    post_step = chain(offset_guard, scale_cap, densify_hook)

    # supported_face 在 hooks 之后才算出，所以 render_fn 也必须在这里构造
    # （闭包按行需传值；早构造会拿到 None，新视角 hole 项会被静默关掉）。
    render_fn = make_render_fn(
        avatar=avatar, rasterizer=rasterizer, scene=scene, device=device,
        make_mesh=make_mesh, camera=camera, data_w2c=w2c_data, glctx=glctx,
        train_faces=train_faces, pose_driver=pose_driver,
        supported_face=supported_face, surfaces=surfaces, setup=setup,
        forwards=forwards)

    trainer = Trainer(source=train_source, plan=plan, objective=objective,
                      render_fn=render_fn, params=params_groups,
                      iterations=iterations, batch_size=batch_size,
                      blend_start=blend_start, hooks=hooks, device=device,
                      post_step=post_step)
    ckpt.start()
    report = trainer.run()

    # 最终模型（训练结束时的那一份）—— 定期存档已在 CheckpointHook 里做过
    from live3dgsavatar.core.io.ply import save_ply

    final_ply = out_dir / "model.ply"
    save_ply(avatar, final_ply)
    print(f"\n最终模型：{final_ply}（累计 {ckpt.elapsed():.1f}s）")
    if geo_reg is not None and getattr(geo_reg, "diffuse_calls", 0):
        print(f"  UV扩散 : {geo_reg.diffuse_calls} 次，"
              f"累计更新 {geo_reg.diffuse_texels} 个 texel")

    # 摘要 / 报告 / 装入 models/：与其他训练入口共用（pipeline/promote.py）
    from live3dgsavatar.pipeline.promote import RunMeta, promote_run, summarise_run, write_report

    meta = RunMeta.of(settings, metric_name=ckpt.metric_name)
    summarise_run(meta, report, timing)
    report_path, _ = write_report(out_dir=out_dir, meta=meta, report=report,
                                  val_hook=val_hook, timing=timing)

    name = work
    try:
        promote_run(out_dir=out_dir, report_path=report_path,
                    target=models_dir / subject / name, subject=subject,
                    name=name, structure_config=model_cfg,
                    extra_files=(write_mask_record(out_dir, mask_spec,
                                                   dataset=subject),))
    except (FileExistsError, FileNotFoundError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
