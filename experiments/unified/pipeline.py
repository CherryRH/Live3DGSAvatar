"""统一模型的训练编排（需要 GPU）。

一段话概括：**在一套复合拓扑上训一个高斯集**，靠归属把"哪些行属于躯干"
固定下来，再用梯度分配让静态段只学外观。

与 `scripts/train.py` 的编排差别（其余全部走同一批模块）：

| 环节 | 纯头层 | 统一模型 |
|---|---|---|
| 拓扑 | FLAME + 牙齿 | FLAME + 牙齿 + 静态躯干（复合） |
| 每帧网格 | 数据里的顶点 | 末尾拼同一段静态顶点 |
| 视角旋转 | 头转（绕颈关节） | **整体旋转**（相机绕整模型中心）|
| 新视角 spill | 可开 | 可开（判据是**复合面表**，躯干不算溢出） |
| 几何初始化 | 可选 | **不做** —— 初始几何来自已收敛的合并模型 |
| 修复图混采 | 可选 | **不做** —— 同上 |
| 存档/报告/装入 | `pipeline.checkpoints` / `pipeline.promote` | 同 |

加密走**区域配额**（`unified/densify.py`），不是整套残差加密：UV 图已满，
所以是"剪掉窗口期内没在画的高斯 → 把名额分给残差大的区域"。整套加密会把
躯干段也推得发毛（肩上的白色拉丝），这里刻意不做。
"""

from __future__ import annotations

import random
import shutil
import sys
from pathlib import Path

from live3dgsavatar.unified.policy import (FaceSplit, StaticPolicy,
                                                make_ownership)
from live3dgsavatar.unified.settings import UnifiedSettings, build_unified_settings


def _reject(args, settings: UnifiedSettings) -> None:
    """统一模型不支持的开关：**明确报错**，别让人以为它生效了。"""
    train = settings.train
    if train.layer != "all":
        raise SystemExit(
            f"[error] 统一模型不接受 --layer {train.layer}；"
            "分层训练走 scripts/train.py")
    if train.stage != "base":
        raise SystemExit(
            f"[error] 统一模型只做 --stage base（当前 {train.stage}）："
            "几何初始化与硬表面约束是为纯头层准备的")
    if getattr(args, "repair_dir", None) is not None:
        raise SystemExit("[error] --repair-dir 只用于 pure-head 入口")
    if settings.train.mask.kind != "full":
        raise SystemExit(
            "[error] 统一模型必须用 full mask：躯干是复合拓扑的一段，"
            "按 FLAME 网格裁损失会把躯干整段排掉")
    if (settings.policy.densify.enabled
            and not (settings.policy.head_freeze
                     and settings.policy.loss_domain == "outside")):
        raise SystemExit(
            "[error] densify 目前只支持 E2（head_freeze=true + "
            "loss_domain=outside）的 OutsideDensify；旧 H/O 配额会从头抢容量")
    if settings.mechanisms.geometry_reg and settings.policy.densify.enabled:
        raise SystemExit(
            "[error] geometry_reg 与 densify 暂不组合：几何正则的行掩码"
            "在 O 追加后需要重建，当前未实现；先只开一个")


def run(args, cfg) -> int:
    """跑一次统一模型训练，返回进程退出码。"""
    settings = build_unified_settings(args, cfg)
    _reject(args, settings)
    train = settings.train
    static_path = settings.require_static_mesh()

    import numpy as np
    import torch

    from live3dgsavatar.data.masks import (FrameMasks, MaskSpec,
                                           write_mask_record)
    from live3dgsavatar.data.region_masks import RegionMasks
    from live3dgsavatar.data.sources import ManifestSource, PrefetchSource
    from experiments.torso.static_layer import StaticLayer

    # ---------------------------------------------------------- 数据 --
    ownership_on = bool(settings.policy.ownership)
    region_masks = None
    if train.regions.enabled and ownership_on:
        print("  区域   : 忽略 --regions（归属由渲染导出，训练不读掩码）")
    elif train.regions.enabled:
        try:
            region_masks = RegionMasks.load(train.regions.path)
        except FileNotFoundError as exc:
            raise SystemExit(f"[error] {exc}") from None
        region_masks.band_px = float(train.regions.band_px)
        with np.load(Path(train.data_dir) / "render_inputs.npz",
                     allow_pickle=True) as d:
            n_frames = int(d["mesh"].shape[0])
        if len(region_masks) < n_frames:
            raise SystemExit(
                f"[error] 区域掩码只有 {len(region_masks)} 帧，少于数据集的 "
                f"{n_frames} 帧；请重新运行 scripts/build_dataset.py 或删除 region_masks.npz")

    static_layer = StaticLayer.load(static_path)
    print(f"训练 {train.subject}/{train.work}（统一模型）")
    print(f"  数据   : {train.data_dir}")
    print(f"  静态段 : {Path(static_path).name}（{static_layer.num_verts} 顶点 / "
          f"{static_layer.num_faces} 面）接在每帧网格后面")

    train_src = ManifestSource(
        train.data_dir, split=train.train_split, test_ratio=train.test_ratio,
        split_mode=train.split_mode, monitor_frames=train.monitor_frames,
        device="cpu", seed=train.seed, max_frames=train.max_frames,
        random_bg=train.random_bg, region_masks=region_masks,
        static=static_layer)
    val_src = ManifestSource(train.data_dir, split="monitor",
                             test_ratio=train.test_ratio,
                             split_mode=train.split_mode,
                             monitor_frames=train.monitor_frames, device="cpu",
                             region_masks=region_masks, static=static_layer)
    if train.split_mode == "all":
        print(f"  训练集 : {len(train_src)} 帧（全部）  监控集 : {len(val_src)} 帧"
              f"（全量里的等间隔抽样，只用于选 checkpoint，不代表泛化）")
    else:
        print(f"  训练集 : {len(train_src)} 帧    验证集 : {len(val_src)} 帧"
              f"（末尾 {train.test_ratio:.0%}）")
    if region_masks is not None:
        print(f"  区域   : {Path(train.regions.path).name}  过渡带 "
              f"{region_masks.band_px:g}px  有效帧 {region_masks.valid_ratio:.0%}")

    # 训练结果直接落到 models/<对象>/<版本>（同名覆盖，没有 promote 流程）
    if not args.dry_run and train.out_dir.exists():
        if train.out_dir.resolve() in Path(train.model_cfg).resolve().parents:
            raise SystemExit(
                f"[error] 产物目录会删除结构配置：{train.model_cfg}\n"
                "         请先把 config 移出产物目录")
        shutil.rmtree(train.out_dir)

    if args.dry_run:
        b = train_src.random_batch(min(train.batch_size, 2))
        print(f"  [dry-run] batch: mesh {tuple(b.mesh.shape)}  "
              f"weight {tuple(b.blend_weight.shape)}  "
              f"image {tuple(b.image.shape)}")
        print(f"  [dry-run] 静态段 {static_layer.num_verts} 顶点 / "
              f"{static_layer.num_faces} 面已拼进每帧 mesh")
        if train.init_path is not None:
            print(f"  [dry-run] warm start: {train.init_path}")
        print(f"  [dry-run] 产物目录 {train.out_dir}")
        print("  [dry-run] 未执行训练（需要 GPU）")
        return 0

    if not torch.cuda.is_available():
        raise SystemExit("[error] 训练需要 GPU。可用 --dry-run 检查数据。")

    from live3dgsavatar.core.avatar import AvatarConfig, GaussianAvatar
    from live3dgsavatar.core.deform.binding import build_binding
    from live3dgsavatar.core.io import load_ply
    from live3dgsavatar.core.io.ply import save_ply
    from live3dgsavatar.core.render import SimpleRasterizer, make_glctx
    from live3dgsavatar.core.types import Camera, Mesh
    from live3dgsavatar.data.scene import load_scene
    from live3dgsavatar.pipeline.checkpoints import CheckpointManager
    from live3dgsavatar.pipeline.evaluate import make_evaluator
    from live3dgsavatar.pipeline.promote import (RunMeta, promote_run,
                                                 summarise_run, write_report)
    from live3dgsavatar.pipeline.render import (ForwardBundle, RenderSetup,
                                                make_render_fn)
    from live3dgsavatar.pipeline.settings import snapshot_structure_config
    from live3dgsavatar.training.objectives import Objective
    from live3dgsavatar.training.param_mask import (COLUMN_PARAMS,
                                                    OffsetCap, ParamSnapshot)
    from live3dgsavatar.training.plans import ParameterPlan
    from live3dgsavatar.training.trainer import Trainer

    torch.manual_seed(train.seed)
    random.seed(train.seed)
    device = torch.device(str(cfg.get("runtime.device", "cuda")))

    # ------------------------------------------------- 结构与复合拓扑 --
    model_cfg = snapshot_structure_config(train.model_cfg, train.out_dir)
    avatar_cfg = AvatarConfig.from_yaml(model_cfg)
    scene = load_scene(cfg, frames=1, device=str(device),
                       static_mesh=static_path)
    glctx = make_glctx()
    train_faces = scene.faces.to(device)
    train_uvs = scene.uvs.to(device)
    train_uv_faces = scene.uv_faces.to(device)
    split = FaceSplit.of(scene, int(train_faces.shape[0]))

    def make_mesh(verts: torch.Tensor) -> Mesh:
        """`[B,V,3]` 顶点 → 训练用 Mesh（拓扑固定为复合面表）。"""
        return Mesh(verts=verts.to(device), faces=train_faces, uvs=train_uvs,
                    uv_faces=train_uv_faces)

    if train.init_path is not None:
        avatar = load_ply(train.init_path, config=avatar_cfg, device=str(device))
        print(f"  初始化 : {train.init_path}（warm start）")
    else:
        binding = build_binding(train_uvs, train_uv_faces,
                                tex_size=avatar_cfg.tex_size, glctx=glctx,
                                device=device)
        avatar = GaussianAvatar(avatar_cfg, binding).to(device)

    rasterizer = SimpleRasterizer()
    camera = Camera.from_intrinsics_extrinsics(
        K=scene.K, R=scene.R, T=scene.T,
        width=scene.width, height=scene.height).to(str(device))
    print(f"  结构   : {model_cfg}")
    print(f"           tex {avatar_cfg.tex_size}  D {avatar_cfg.num_basis_in}  "
          f"K {avatar_cfg.num_basis_blend}")
    print(f"  拓扑   : FLAME {split.flame} 面 + 静态 {split.static} 面 "
          f"= {split.total} 面")
    print(f"  高斯数 : {avatar.num_gaussians}   基 K={avatar.num_basis}")

    # ------------------------------------------------ 归属 → 梯度分配 --
    policy = StaticPolicy(avatar, split,
                          enabled=settings.policy.freeze_static,
                          freeze_geometry=not settings.policy.free_static_geometry)
    print(f"  策略   : {policy.describe()}")
    if settings.policy.head_freeze:
        print("  头冻结 : avatar 初始化行整块冻结（几何/颜色/不透明度/基）")
    print(f"  训练域 : {settings.policy.loss_domain}")
    geo_reg = None
    if settings.mechanisms.geometry_reg:
        from live3dgsavatar.training.geometry_reg import (GeometryRegularizer,
                                                          GeometrySpec)

        geo_spec = GeometrySpec.from_config(cfg)
        if not geo_spec.active:
            raise SystemExit(
                "[error] unified.mechanisms.geometry_reg=true 但 "
                "train.pipeline.geometry 没有启用任何项")
        # 只正则静态段（O）；H 已冻结，且纯头 UV 正则不该改头。
        geo_reg = GeometryRegularizer(
            geo_spec, avatar, train_uvs, train_uv_faces, rows=policy.mask)
        print(f"  躯干正则: {geo_spec.describe()}（只作用于 O）")
    owner_fn = None
    if ownership_on:
        owner_fn = make_ownership(
            policy, scale=float(settings.policy.ownership_scale))
        print(f"  归属   : 渲染导出（{settings.policy.ownership_scale:g}× 分辨率，"
              "不读掩码）")
    else:
        print("  归属   : 数据侧区域掩码（实验口径）")
    if int(avatar.num_gaussians) and int(avatar.binding_face_id.max()) >= split.total:
        raise SystemExit(
            f"[error] 初始模型的 face_id 最大 {int(avatar.binding_face_id.max())}"
            f" ≥ 复合面表 {split.total}：PLY 与 static_mesh 不匹配，"
            "请确认 --init-ply 来自同一个合并模型")

    # ------------------------------------------------------------ 优化 --
    plan = ParameterPlan.rgba_avatar_defaults(
        scene_extent=float(settings.scene_extent))
    if args.freeze_xyz:
        plan = ParameterPlan(
            groups={k: v for k, v in plan.groups.items()
                    if k not in ("xyz", "xyz_b")},
            scene_extent=plan.scene_extent)
        print("  位移   : 冻结 xyz / xyz_b（只训外观与形变基）")
    if getattr(args, "hard_xyz_lr", None) is not None:
        # avatar 配方用 2e-4：几何慢慢移动，靠外观项把形状"雕"出来
        from live3dgsavatar.training.plans import GroupPlan

        xyz_lr = float(args.hard_xyz_lr)
        plan.groups["xyz"] = GroupPlan(lr=xyz_lr, final_lr=xyz_lr * 0.1,
                                       max_steps=30000)
        print(f"  位移 lr : {xyz_lr:g}（低 lr，几何慢速细化）")
    if train.lr_scale != 1.0:
        plan = plan.scaled(train.lr_scale)

    objective = Objective.rgba_avatar_defaults()
    loss_domain = settings.policy.loss_domain
    # outside/inside 时只在目标域内算颜色；mask 外的像素不参与。
    objective.mask_weight = 0.0 if loss_domain != "full" else train.mask_weight
    objective.ssim = train.ssim_weight
    objective.lpips = train.lpips_weight
    objective.lpips_from = train.lpips_from
    objective.alpha = settings.policy.alpha_weight
    objective.geometry = 1.0 if geo_reg is not None else 0.0
    if settings.torso_loss.enabled:
        objective.torso_l1 = float(settings.torso_loss.l1)
        objective.torso_ssim = float(settings.torso_loss.ssim)
    if ownership_on and loss_domain == "full":
        # 只有头和躯干两块：归属概率在交界处自己淡出，没有独立颈带
        objective.region_l1 = settings.policy.region_coefs
        # SSIM 留在整幅图上：区域 SSIM 需要二值 mask，与"连续归属"不是一回事
        objective.region_ssim = "image"
    elif ownership_on:
        # inside/outside 已经按 surface 切域；不再叠 layer 区域损失。
        objective.region_l1 = (0.0, 0.0, 0.0)
    elif region_masks is not None:
        objective.region_l1 = train.regions.loss
        objective.region_ssim = train.regions.ssim
    terms = [f"L1（域 {loss_domain}）"]
    if ownership_on:
        coefs = settings.policy.region_coefs
        terms.append(f"regions(头/躯干 {coefs[0]:g}/{coefs[2]:g}，归属由渲染导出)")
    elif region_masks is not None:
        terms.append(f"regions(头/颈带/躯干 {train.regions.loss[0]:g}/"
                     f"{train.regions.loss[1]:g}/{train.regions.loss[2]:g}，"
                     f"带 {region_masks.band_px:g}px)")
    if settings.policy.alpha_weight > 0:
        terms.append(f"alpha {settings.policy.alpha_weight:g}(对 GT mask)")
    if train.ssim_weight > 0:
        terms.append(f"ssim {train.ssim_weight:g}")
    if train.lpips_weight > 0:
        terms.append(f"lpips {train.lpips_weight:g}")
    if geo_reg is not None:
        terms.append("geometry(O)")
    if settings.torso_loss.enabled:
        terms.append(f"torso单独监督(L1 {settings.torso_loss.l1:g}"
                     f"/SSIM {settings.torso_loss.ssim:g})")
    print(f"  损失   : {' + '.join(terms)}")
    # 新视角监督：注意它判"表面外"用的是 `train_faces`，而统一模型的
    # `train_faces` 是**复合面表**（FLAME + 静态段）—— 所以躯干本来就在表面内，
    # 不会被当成溢出。这恰好是我们想要的：罚的是"模型轮廓之外"的薄雾，
    # 也就是肩/脸外围那圈漂浮高斯。采样视角按 `tracking/view_turn` 整体旋转。
    nv_on = bool(train.nv_enabled) and train.nv_spill > 0
    if nv_on:
        print(f"  新视角 : 每 {train.nv_every} 步，yaw {list(train.nv_yaws)}，"
              f"spill {train.nv_spill:g}（轮廓按复合面表，整体旋转采样）")
    else:
        print("  新视角 : 关闭")

    domain_masks = None
    if loss_domain != "full":
        domain_masks = FrameMasks.ensure(
            Path(train.data_dir), MaskSpec(kind="surface",
                                           dilate=int(train.mask.dilate)))
        if domain_masks is None:
            raise SystemExit(
                "[error] loss_domain != full 需要 surface_masks.npz")
    setup = RenderSetup(stage="base", alpha_region=None, nv_enabled=nv_on,
                        nv_every=train.nv_every, nv_spill=train.nv_spill,
                        nv_hole=0.0, nv_margin=train.nv_margin,
                        nv_alpha_min=train.nv_alpha_min,
                        nv_alpha_max=train.nv_alpha_max,
                        nv_yaws=tuple(float(v) for v in train.nv_yaws),
                        ownership=owner_fn,
                        geometry=geo_reg,
                        # getter：densify 追加行后总行数会变，静态张量会失配
                        torso_rows=((lambda: policy.mask)
                                    if settings.torso_loss.enabled else None),
                        torso_l1=(float(settings.torso_loss.l1)
                                  if settings.torso_loss.enabled else 0.0),
                        torso_ssim=(float(settings.torso_loss.ssim)
                                    if settings.torso_loss.enabled else 0.0),
                        loss_domain=loss_domain, domain_masks=domain_masks)
    forwards = ForwardBundle.from_setup(setup)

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
        evaluate=evaluate, eval_every=train.eval_every,
        patience=train.patience, min_delta=train.min_delta,
        early_stop_after=train.early_stop_after, save_every=train.save_every,
        early_metric=train.early_metric, last_eval=last_eval)
    print(f"  早停   : 每 {train.eval_every} 步验证，连续 {train.patience} 次 "
          f"< {train.min_delta:g} dB；第 {train.early_stop_after} 步后生效")

    # ------------------------------------------------------------ 取数 --
    if float(args.angle_weight) > 0:
        from live3dgsavatar.data.pose import angle_weights, head_yaw

        with np.load(Path(train.data_dir) / "render_inputs.npz",
                     allow_pickle=True) as d:
            bw = np.asarray(d["blend_weight"], dtype=np.float32)
        train_src.set_sample_weights(
            angle_weights(np.abs(head_yaw(bw)),
                          scale=float(args.angle_weight), floor=1.0))
        print(f"  采样   : 按 |yaw| 加权（每 {float(args.angle_weight):g}° 翻倍）")

    train_source = train_src
    if train.workers > 0:
        train_source = PrefetchSource(train_source, train.batch_size,
                                      workers=train.workers,
                                      depth=max(2, train.workers * 2))
    print(f"  取数   : 预取 {train.workers} 线程（批 {train.batch_size}）")
    print("  机制   : L1 + alpha + ownership；训练损失无整幅 ssim/lpips；"
          "选模仍用组合分；novel-view/repairs/region-masks = off")

    # ---- 每步之后：先冻结（梯度分配），再按配额腾挪名额（容量分配） ----
    static_hook = policy.post_step()
    head_hook = None
    if settings.policy.head_freeze:
        # MLP 是头/躯干共享的；不钉死它，O 的梯度会改掉头的形变。
        mlp_params = list(avatar.weight_module.parameters())
        mlp_values = [p.detach().clone() for p in mlp_params]
        head_pins = []
        head_n = -1

        def _snapshot_head():
            nonlocal head_n, head_pins
            head_rows = ~policy.mask
            if not bool(head_rows.any()):
                raise SystemExit("[error] head_freeze 但没有头行")
            head_pins = [
                ParamSnapshot(avatar, head_rows,
                              ("xyz", "scaling", "rotation", "opacity", "color")),
                ParamSnapshot(avatar, head_rows, COLUMN_PARAMS, axis=1),
            ]
            head_n = int(avatar.num_gaussians)

        def head_hook():
            if int(avatar.num_gaussians) != head_n:
                # OutsideDensify 只追加 O；头行索引不变，但列参数长度变了，
                # 快照必须按新集合重建。
                _snapshot_head()
            for pin in head_pins:
                pin()
            for p, value in zip(mlp_params, mlp_values):
                p.data.copy_(value)

        _snapshot_head()
    cap = OffsetCap(settings.policy.offset_cap_mm / 1000.0)
    if cap.enabled:
        print(f"  偏移上限: {settings.policy.offset_cap_mm:g} mm（每步投影）")
    quota = None
    dens = settings.policy.densify
    if dens.enabled:
        if settings.policy.head_freeze and loss_domain == "outside":
            from live3dgsavatar.unified.densify import OutsideDensify

            quota = OutsideDensify(
                avatar, split, scene=scene, camera=camera, glctx=glctx,
                every=dens.every, budget=dens.budget,
                capacity=dens.capacity, max_offset=dens.max_offset_m,
                mode=dens.mode, jitter=dens.jitter)
            print(f"  加密   : 每 {dens.every} 步只增长 O（+{dens.budget}，"
                  f"容量 {quota.capacity}）；H 不参与")
        else:
            from live3dgsavatar.unified.densify import QuotaDensify

            quota = QuotaDensify(
                avatar, split, scene=scene, camera=camera, glctx=glctx,
                every=dens.every, budget=dens.budget, shares=dens.shares,
                alpha=dens.alpha, prune_opacity=dens.prune_opacity,
                prune_usage_frac=dens.prune_usage_frac, scale=0.7,
                jitter=dens.jitter, mode=dens.mode, capacity=dens.capacity,
                max_offset=dens.max_offset_m)
            whose = ("自动" if dens.shares is None
                     else f"{dens.shares[0]:.0%}/{dens.shares[1]:.0%}")
            print(f"  加密   : 每 {dens.every} 步按区域配额腾挪（预算 "
                  f"{dens.budget}，配额 {whose}，容量 {quota.capacity}）")

    def _post_step():
        cap(avatar)
        if head_hook is not None:
            head_hook()
        if static_hook is not None:
            static_hook()
        if quota is not None:
            quota(trainer)

    data_w2c = torch.eye(4, dtype=torch.float32)
    data_w2c[:3, :3] = scene.R.detach().cpu()
    data_w2c[:3, 3] = scene.T.detach().cpu()
    render_fn = make_render_fn(
        avatar=avatar, rasterizer=rasterizer, scene=scene, device=device,
        make_mesh=make_mesh, camera=camera, data_w2c=data_w2c, glctx=glctx,
        train_faces=train_faces, pose_driver=None, supported_face=None,
        surfaces=None, setup=setup, forwards=forwards)

    trainer = Trainer(source=train_source, plan=plan, objective=objective,
                      render_fn=render_fn, params=avatar.parameter_groups,
                      iterations=train.iterations,
                      batch_size=train.batch_size,
                      blend_start=train.blend_start, hooks=ckpt.hooks,
                      device=device, post_step=_post_step)
    ckpt.start()
    report = trainer.run()

    # ------------------------------------------------------------ 收尾 --
    final_ply = train.out_dir / "model.ply"
    save_ply(avatar, final_ply)
    print(f"\n最终模型：{final_ply}（累计 {ckpt.elapsed():.1f}s）")
    meta = RunMeta.of(train, metric_name=ckpt.metric_name)
    summarise_run(meta, report, ckpt.timing)
    report_path, _ = write_report(out_dir=train.out_dir, meta=meta,
                                 report=report, val_hook=ckpt.val_hook,
                                 timing=ckpt.timing)
    name = train.work
    extra_files = [static_path,
                   write_mask_record(train.out_dir, train.mask,
                                     dataset=train.subject)]
    for extra_name in ("torso_asset.npz", "torso_fit.json",
                       "torso_pose.npz", "torso_align.json",
                       "torso_rig.npz"):
        extra = Path(static_path).parent / extra_name
        if extra.is_file():
            extra_files.append(extra)
    try:
        promote_run(out_dir=train.out_dir, report_path=report_path,
                    target=train.models_dir / train.subject / name,
                    subject=train.subject, name=name,
                    structure_config=model_cfg,
                    extra_files=tuple(extra_files))
    except FileNotFoundError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0
