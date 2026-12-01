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

默认超参取 `configs/train.yaml`：batch 8、20000 步、blend_start 0、
L1 + SSIM 0.1 + 新视角 spill；LPIPS 默认关。验证集取末尾 30%。

**参数解析不在这里**：所有"命令行 > 环境变量 > YAML > 兜底"的解析都在
`live3dgsavatar.pipeline.settings`，结果是不可变的 `TrainSettings`；
本脚本只做编排（建数据源、建模型、跑 Trainer、落盘与装入模型目录）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import live3dgsavatar  # noqa: F401
# `resolve_structure_config` / `snapshot_structure_config` 在测试里从本脚本
# 取用（历史入口），实现已迁到 pipeline；这里保留再导出。
from live3dgsavatar.pipeline import (  # noqa: E402, F401
    build_settings, resolve_structure_config, snapshot_structure_config)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练一个约简高斯 blendshape 头像")
    p.add_argument("--subject", default=None, help="对象名（默认取配置）")
    p.add_argument("--work-name", default=None, help="版本名（默认取配置）")
    p.add_argument("--iterations", type=int, default=None, help="覆盖训练步数")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--blend-start", type=int, default=None,
                   help="第几步开始启用形变基（默认取 config，当前 0）")
    p.add_argument("--mask-weight", type=float, default=None,
                   help="背景在损失里的权重；1 表示与前景同权（默认）")
    p.add_argument("--ssim-weight", type=float, default=None,
                   help="SSIM 项权重（默认取 config，当前 0.1）")
    p.add_argument("--lpips-weight", type=float, default=None,
                   help="LPIPS 项权重（默认 0；建议 >=20000 步再开 0.01–0.03）")
    p.add_argument("--lpips-from", type=int, default=None,
                   help="第几步开始启用 LPIPS（默认取配置）")
    p.add_argument("--random-bg", action="store_true",
                   help="每批随机背景色（RGBAvatar 的 random_bg_color）")
    p.add_argument("--train-split", choices=("train", "all"), default=None,
                   help="训练帧来源：train=前 70%%（默认）；all=全数据集"
                        "（仅用于对齐后训练口径的诊断，会让留出集指标虚高）")
    p.add_argument("--test-ratio", type=float, default=None,
                   help="验证集比例（0.3 表示末尾 30%%，默认 0.3）")
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--patience", type=int, default=None,
                   help="验证连续多少次无提升就停（次数 × eval-every 步）")
    p.add_argument("--min-delta", type=float, default=None,
                   help="认为'有提升'的最小 dB 幅度")
    p.add_argument("--prefetch-workers", type=int, default=None,
                   help="后台预取线程数；0 表示不预取")
    p.add_argument("--early-metric",
                   choices=("psnr", "psnr_surface", "score"),
                   default=None,
                   help="早停指标；psnr=mask 内 PSNR，psnr_surface=FLAME 表面内 PSNR"
                        "（几何初始化阶段默认）")
    p.add_argument("--eval-frames", type=int, default=None,
                   help="验证只用其中 N 帧（等间隔抽样）；缺省用全部留出集")
    p.add_argument("--early-stop-after", type=int, default=None,
                   help="第几步之后允许早停；几何初始化默认 200，其余默认 blend_start+1000")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model-config", type=Path, default=None,
                   help="模型结构配置（默认：模型目录里的 config.yaml，"
                        "没有就用仓库模板 configs/model.yaml）")
    p.add_argument("--stage", choices=("base", "hard_surface"), default=None,
                   help="训练阶段标签：base 保持旧流程；hard_surface 从 UV/FLAME "
                        "初始化，先拟合几何表面（可选工具，主流程不用）")
    p.add_argument("--surface-spill-weight", type=float, default=None,
                   help="几何初始化：FLAME 表面外半透明溢出的权重（默认取配置）")
    p.add_argument("--surface-margin", type=int, default=None,
                   help="几何初始化：surface_spill 的边界余量像素")
    p.add_argument("--surface-every", type=int, default=None,
                   help="几何初始化：每多少步计算一次表面 alpha 约束；默认取配置")
    p.add_argument("--surface-point-weight", type=float, default=None,
                   help="几何初始化：高斯中心到 FLAME 表面的距离权重")
    p.add_argument("--surface-normal-weight", type=float, default=None,
                   help="几何初始化：最短轴与面法线对齐权重")
    p.add_argument("--surface-scale-weight", type=float, default=None,
                   help="几何初始化：法向尺度压短权重")
    p.add_argument("--surface-size-weight", type=float, default=None,
                   help="几何初始化：切向尺度上限权重")
    p.add_argument("--surface-iso-weight", type=float, default=None,
                   help="几何初始化：切向两轴等长（小圆片）权重")
    p.add_argument("--surface-max-scale", type=float, default=None,
                   help="几何初始化：切向尺度上限（米）")
    p.add_argument("--surface-outside-weight", type=float, default=None,
                   help="几何初始化：FLAME 表面外 alpha 归零权重")
    p.add_argument("--alpha-weight", type=float, default=None,
                   help="alpha 直接监督权重：向 GT 前景 mask 回归（0=关）")
    p.add_argument("--surface-bg-weight", type=float, default=None,
                   help="几何初始化：FLAME 表面内、原图无数据区域的 alpha 归零权重")
    p.add_argument("--repair-dir", type=Path, default=None,
                   help="几何初始化：额外混入的 SyncFix 修复图目录")
    p.add_argument("--repair-schedule", default=None,
                   choices=("none", "linear", "cosine", "ratio"),
                   help="修复图退火：linear/cosine 衰减权重；ratio 后期减半（2/8→1/8）")
    p.add_argument("--repair-final-weight", type=float, default=None,
                   help="退火结束时的修复图样本权重（默认见配置）")
    p.add_argument("--repair-per-batch", type=int, default=None,
                   help="每个 batch 的修复图数量；缺省为 batch/2")
    p.add_argument("--angle-weight", type=float, default=0.0,
                   help="训练帧按 |yaw| 加权的尺度：20 = 每 20° 权重翻倍；0=均匀")
    p.add_argument("--freeze-xyz", action="store_true",
                   help="冻结 xyz / xyz_b（只训练外观与形状参数）")
    p.add_argument("--densify", action="store_true",
                   help="统一集合加密：全部高斯漂移，高残差处统一 split/prune")
    p.add_argument("--densify-every", type=int, default=None)
    p.add_argument("--densify-count", type=int, default=None)
    p.add_argument("--densify-max", type=int, default=None)
    p.add_argument("--densify-prune-opacity", type=float, default=None)
    p.add_argument("--densify-split-mode", choices=("copy", "subdivide"),
                   default=None,
                   help="copy=父不动+追加副本（偏软）；subdivide=父换成两个子高斯")
    p.add_argument("--densify-split-jitter", type=float, default=None,
                   help="分裂副本沿自身尺度的随机位移倍数（1σ；0=原地复制）")
    p.add_argument("--hard-xyz-lr", type=float, default=None,
                   help="分层全量阶段的 xyz 小学习率；缺省沿用默认")
    p.add_argument("--hard-offset-cap", type=float, default=None,
                   help="几何初始化：切空间偏移上限（米）；每步后投影，防止长训练缓慢外漂")
    p.add_argument("--resume-hard", action="store_true",
                   help="hard_surface 阶段允许 --init-ply 热启动（带几何约束的 refine）")
    p.add_argument("--init-ply", type=Path, default=None,
                   help="从已有 PLY warm start（默认从 UV 绑定新建）")

    p.add_argument("--lr-scale", type=float, default=1.0,
                   help="所有参数组学习率乘该系数（warm start 微调用，默认 1）")
    p.add_argument("--force", action="store_true",
                   help="覆盖已存在的产物目录/模型版本（默认拒绝）")
    p.add_argument("--nv-every", type=int, default=None,
                   help="每 N 步做一次新视角几何监督；0 关闭（默认取配置）")
    p.add_argument("--nv-hole-weight", type=float, default=None,
                   help="新视角 supported 面上的 alpha 孔洞权重（默认 0）")
    p.add_argument("--nv-spill-weight", type=float, default=None,
                   help="新视角表面外半透明溢出权重（默认 0）")
    p.add_argument("--nv-spill-margin", type=int, default=None,
                   help="FLAME 表面外扩多少像素后仍允许（给头发留余量）")
    p.add_argument("--nv-alpha-min", type=float, default=None,
                   help="溢出惩罚的 alpha 下限（默认 0.05）")
    p.add_argument("--nv-alpha-max", type=float, default=None,
                   help="溢出惩罚的 alpha 上限（默认 0.6；实色头发不罚）")
    p.add_argument("--nv-min-px", type=int, default=None,
                   help="面至少多少真实前景像素才算 supported")
    p.add_argument("--nv-frames", type=int, default=None,
                   help="统计逐面支持时抽多少帧真实图（默认 80）")
    p.add_argument("--nv-yaws", type=float, nargs="+", default=None,
                   help="新视角的 yaw 候选（默认 ±10/20/30/40）")
    p.add_argument("--regions", dest="regions", action="store_true",
                   default=None,
                   help="启用头/颈带/躯干区域化训练（读 datasets/<对象>/region_masks.npz）")
    p.add_argument("--no-regions", dest="regions", action="store_false",
                   help="关闭区域化训练（覆盖 configs/regions.yaml）")
    p.add_argument("--region-masks", type=Path, default=None,
                   help="区域掩码路径（默认 <数据集>/region_masks.npz）")
    p.add_argument("--region-band-px", type=float, default=None,
                   help="接缝过渡带宽度（像素；默认取 configs/regions.yaml）")

    p.add_argument("--no-spill", action="store_true",
                   help="关闭新视角 spill（原版无几何监督基线）")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--promote-name", default=None,
                   help="装进 models/ 时用的名字（默认与 --work-name 相同）")
    p.add_argument("--dry-run", action="store_true",
                   help="不需要 GPU：检查数据与配置，打印将要做的事")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from live3dgsavatar.config import load_config
    from live3dgsavatar.data.models import promote_model

    cfg = load_config()

    if not bool(cfg.get("train.pipeline.enabled", True)):
        raise SystemExit(
            "[error] train.pipeline.enabled=false：训练入口已关闭（configs/train.yaml）")
    settings = build_settings(args, cfg)
    subject, work = settings.subject, settings.work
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
    if not args.dry_run and target_dir.exists() and not args.force:
        raise SystemExit(
            f"[error] 模型版本已存在：{target_dir}\n"
            "         覆盖会替换旧模型；确认请加 --force，或换个 --promote-name")
    if not args.dry_run and out_dir.exists() and args.force:
        if out_dir.resolve() in Path(model_cfg).resolve().parents:
            raise SystemExit(
                f"[error] --force 会删除结构配置所在目录：{model_cfg}\n"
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
    from live3dgsavatar.evaluation import HOLE_THRESHOLD
    from live3dgsavatar.core.types import Camera, Mesh
    from live3dgsavatar.data.scene import load_scene
    from live3dgsavatar.training.geometry import hard_surface_terms
    from live3dgsavatar.training.objectives import Objective
    from live3dgsavatar.training.plans import GroupPlan, ParameterPlan
    from live3dgsavatar.training.schedule import EarlyStopping
    from live3dgsavatar.training.trainer import (CheckpointHook, LogHook, Trainer,
                                                 ValidationHook)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(str(cfg.get("runtime.device", "cuda")))
    # ---- 几何与相机 ----
    scene = load_scene(cfg, frames=1, device=str(device))
    glctx = dr.RasterizeCudaContext()

    # 训练用拓扑/UV 一律来自数据集（FLAME 头 + 牙齿）
    train_faces = scene.faces.to(device)
    train_uvs = scene.uvs.to(device)
    train_uv_faces = scene.uv_faces.to(device)

    def make_mesh(verts: torch.Tensor) -> Mesh:
        """`[B,V,3]` 世界空间顶点 → 训练用 Mesh。"""
        return Mesh(verts=verts.to(device), faces=train_faces, uvs=train_uvs,
                    uv_faces=train_uv_faces)

    if init_path is not None:
        avatar = load_ply(init_path, config=avatar_cfg, device=str(device))
        print(f"  初始化 : {init_path}（warm start）")
    else:
        binding = build_binding(scene.uvs.to(device), scene.uv_faces.to(device),
                                tex_size=avatar_cfg.tex_size, glctx=glctx,
                                device=device)
        avatar = GaussianAvatar(avatar_cfg, binding).to(device)

    rasterizer = SimpleRasterizer()

    # 头转（pose 驱动）需要 RDF 的 identity/pose；没有就退回相机绕转
    pose_driver = None
    try:
        from live3dgsavatar.tracking.pose_drive import PoseDriver
        pose_driver = PoseDriver(data_dir, device="cpu")
    except Exception as exc:  # 资产/拓扑不匹配等：不阻断训练
        print(f"  提示   : pose 驱动不可用（{exc}），退回相机绕转")

    camera = Camera.from_intrinsics_extrinsics(
        K=scene.K, R=scene.R, T=scene.T,
        width=scene.width, height=scene.height).to(str(device))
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
                rgb = arr[..., :3]; fg = arr[..., 3] > 127
            else:
                arr = _np.asarray(raw.convert("RGB"), _np.float32)
                rgb = arr; fg = arr.max(axis=-1) > 8
            image = torch.from_numpy(rgb.transpose(2, 0, 1) / 255.0).float()
            mask = torch.from_numpy(fg[None, None]).bool()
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
            final_weight=repair_final_weight)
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
    # 几何初始化只监督 FLAME mask 内部，背景/头发/衣服不进入 L1。
    objective.mask_weight = 0.0 if stage == "hard_surface" else mask_weight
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
    objective.ssim = ssim_weight
    objective.lpips = lpips_weight
    objective.lpips_from = lpips_from
    # 区域化光度损失：三块各自归一化（见 core.regions / training.objectives）
    if region_masks is not None:
        objective.region_l1 = region_loss_cfg
        objective.region_ssim = region_ssim
    supported_face = None
    effective_mask_weight = 0.0 if stage == "hard_surface" else mask_weight
    loss_terms = [f"L1（背景权重 {effective_mask_weight:.2f}）"]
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
        loss_terms.append(f"alpha {alpha_weight:g}(对 GT mask)")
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
    # 几何初始化 mask 用半分辨率面 id 图再上采样；512² 每步算代价太高。
    k_half = scene.K.clone()
    k_half[:2] *= 0.5
    cam_half = Camera(K=k_half, w2c=camera.w2c[:1],
                      width=scene.width // 2, height=scene.height // 2).to(device)
    surface_cache: dict[int, torch.Tensor] = {}
    surface_cache_path = data_dir / "surface_masks.npz"
    if stage == "hard_surface" and surface_cache_path.is_file():
        with np.load(surface_cache_path) as d:
            surface_cache = {
                int(k): torch.from_numpy(d[k].copy()).bool()[None, None]
                for k in d.files}
        print(f"  表面mask: 缓存 {len(surface_cache)} 帧（{surface_cache_path.name}）")
    elif stage == "hard_surface":
        print("  表面mask: 未找到缓存，训练中按需光栅化（可能较慢）", flush=True)

    def _surface_mask(batch, i: int) -> torch.Tensor:
        """按全局帧号缓存半分辨率 FLAME mask，避免每步重复光栅化。

        返回 CPU bool `[1,1,H,W]`；缓存缺失时才做一次面 id 光栅化。
        """
        explicit = getattr(batch, "surface", None)
        if explicit is not None:
            return explicit[i:i + 1].to(device)
        key = (int(batch.indices[i]) if getattr(batch, "indices", None)
               is not None else -1)
        cached = surface_cache.get(key)
        if cached is not None:
            return cached
        with torch.no_grad():
            ids = face_id_map(
                batch.mesh[i:i + 1].to(device), scene.faces.to(device),
                cam_half, glctx, flip_y=False)
            s = (ids >= 0).float()[None, None]
            s = torch.nn.functional.interpolate(
                s, size=(scene.height, scene.width), mode="nearest")
            s = (s > 0.5).cpu()
        if key >= 0:
            surface_cache[key] = s
        return s

    from live3dgsavatar.training.forward import ForwardOptions, forward_avatar
    hard_forward = ForwardOptions(build_graph=True, frontface=True,
                                  clamp_max_scale=surface_max_scale)
    base_forward = ForwardOptions(build_graph=True)
    hard_eval = ForwardOptions(frontface=True,
                               clamp_max_scale=surface_max_scale)
    base_eval = ForwardOptions()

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
        if stage == "hard_surface":
            res = forward_avatar(
                avatar, rasterizer, mesh,
                None if weight is None else weight.to(device), cam, bg,
                options=hard_forward, target_image=batch.image.to(device))
            out = res.out
            gs = res.gaussians
            terms = hard_surface_terms(
                gs, mesh, avatar.binding_face_id, avatar.binding_face_bary,
                max_scale=surface_max_scale)
            if surface_point > 0:
                out.surface_point_loss = terms["surface_point"]
            if surface_normal > 0:
                out.surface_normal_loss = terms["surface_normal"]
            if surface_scale > 0:
                out.surface_scale_loss = terms["surface_scale"]
            if surface_size > 0:
                out.surface_size_loss = terms["surface_size"]
            if surface_iso > 0:
                out.surface_iso_loss = terms["surface_iso"]

            # FLAME 支撑面作为几何初始化 loss mask；只拟合表面内部，不把
            # 头发/背景/衣服一并纳入 L1。半分辨率面 id 上采样足够稳定。
            surface = torch.cat(
                [_surface_mask(batch, i).to(device)
                 for i in range(int(mesh_verts.shape[0]))], dim=0)
            out.loss_mask = surface & batch.mask.to(device).bool()
        else:
            out = forward_avatar(
                avatar, rasterizer, mesh,
                None if weight is None else weight.to(device), cam, bg,
                options=base_forward, target_image=batch.image.to(device)).out
        if nv_enabled and (int(iteration) + 1) % int(nv_every) == 0:
            from live3dgsavatar.training.losses import (outside_alpha_loss,
                                                       surface_bg_alpha_loss,
                                                       surface_spill_loss)
            i = random.randrange(int(mesh_verts.shape[0]))
            yaw = float(random.choice(nv_yaws))
            if pose_driver is not None:
                # 与 GT 同语义：相机不动，头转
                turned = pose_driver.turn(int(batch.indices[i]), yaw, 0.0)
                verts_nv = turned.mesh.unsqueeze(0).to(device)
                # ⚠️ warm-up 期间主路径不传 weight，这里也必须一致，
                #    否则形变基会在 blend_start 之前被偷偷训练（评审 B2）。
                weight_nv = (None if weight is None
                             else turned.weight.unsqueeze(0).to(device))
                cam_nv = Camera(K=scene.K,
                                w2c=w2c_data.unsqueeze(0).to(device),
                                width=scene.width,
                                height=scene.height).to(device)
            else:
                verts_nv = mesh_verts[i:i + 1].to(device)
                weight_nv = None if weight is None else weight[i:i + 1].to(device)
                center_nv = verts_nv[0].mean(dim=0).detach().cpu()
                view_nv = orbit_w2c(w2c_data, center_nv, yaw, 0.0)
                cam_nv = Camera(K=scene.K, w2c=view_nv.unsqueeze(0).to(device),
                                width=scene.width,
                                height=scene.height).to(device)
            mesh_nv = make_mesh(verts_nv)
            with torch.no_grad():
                ids_nv = face_id_map(verts_nv, train_faces,
                                     cam_nv, glctx, flip_y=False)
                surface_nv = ids_nv >= 0
                supported_nv = None
                if supported_face is not None:
                    supported_nv = (surface_nv
                                    & supported_face[ids_nv.clamp(min=0)]
                                    & surface_nv)
            out_nv = forward_avatar(
                avatar, rasterizer, mesh_nv, weight_nv, cam_nv,
                torch.zeros(1, 3, 1, 1, device=device),
                options=base_forward).out
            if nv_hole > 0 and supported_nv is not None:
                out.nv_hole_loss = alpha_hole_loss(
                    out_nv.alpha, supported_nv.unsqueeze(0).unsqueeze(0))
            if nv_spill > 0:
                support_nv = surface_nv
                out.nv_spill_loss = surface_spill_loss(
                    out_nv.alpha, support_nv.unsqueeze(0).unsqueeze(0),
                    margin=nv_margin, alpha_min=nv_alpha_min,
                    alpha_max=nv_alpha_max)

        if (stage == "hard_surface" and surface_spill > 0
                and (int(iteration) + 1) % surface_every == 0):
            from live3dgsavatar.training.losses import (alpha_hole_loss,
                                                       outside_alpha_loss,
                                                       surface_bg_alpha_loss,
                                                       surface_spill_loss)
            if surface_spill > 0:
                out.surface_spill_loss = surface_spill_loss(
                    out.alpha, surface, margin=surface_margin)
            if surface_outside > 0:
                out.surface_outside_loss = outside_alpha_loss(out.alpha, surface)
            if surface_bg > 0:
                out.surface_bg_loss = surface_bg_alpha_loss(
                    out.alpha, surface, batch.mask.to(device).bool())

        return out

    last_eval: dict[str, float] = {}
    geom_ref: dict[str, tuple] = {}

    @torch.no_grad()
    def evaluate(source) -> dict[str, float]:
        """验证集 PSNR（前景掩码内）。

        这里**不走** `render_fn`：训练态会把 `target_image` 传给光栅化器，
        由它额外算 `est_color`/`est_weight`（供颜色回写用）。评测只需要
        颜色与 alpha，带上 `target_image` 会走一条在 `no_grad` 下容易出错的
        内核路径（实测在第 2000 步验证时触发过 CUDA illegal memory access）。
        所以评测单独走一条纯推理路径。
        """
        from live3dgsavatar.core.metrics import ssim as _ssim
        from live3dgsavatar.evaluation.protocol import lpips_score as _lpips

        eval_avatar = avatar

        total, n = 0.0, 0
        surf_psnr, surf_hole = 0.0, 0.0
        # 感知项只在抽样子集上算（全量太慢），PSNR 仍是全量。
        perc_budget = int(sel_percept_frames)
        perc_seen = 0
        ssim_sum, lpips_sum, perc_n = 0.0, 0.0, 0
        try:
            batches = list(source.iter_batches(max(1, batch_size)))
            if eval_frames is not None and eval_frames > 0 and batches:
                # 等间隔抽批：几何初始化每 100 步就要验证一次，跑全量太贵
                per_batch = max(1, int(batches[0].mesh.shape[0]))
                want = max(1, int(eval_frames) // per_batch)
                if want < len(batches):
                    step = max(1, len(batches) // want)
                    batches = batches[::step][:want]
        except Exception as e:                                  # noqa: BLE001
            print(f"[warn] 验证集遍历失败：{type(e).__name__}: {e}", flush=True)
            raise
        for batch in batches:
            mesh = make_mesh(batch.mesh)
            bg = torch.zeros(batch.image.shape[0], 3, 1, 1, device=device)
            out = forward_avatar(
                eval_avatar, rasterizer, mesh, batch.blend_weight.to(device),
                camera, bg,
                options=(hard_eval if stage == "hard_surface"
                         else base_eval)).out
            pred, tgt, mask = out.color, batch.image.to(device), batch.mask.to(device)
            mse = (((pred - tgt) ** 2) * mask).sum() / (mask.sum() * 3).clamp(min=1)
            total += float(10.0 * torch.log10(1.0 / mse.clamp(min=1e-10))) * len(batch)
            n += len(batch)
            if perc_seen < perc_budget:
                img_np = (pred.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
                          * 255.0).astype(np.uint8)
                tgt_np = (tgt.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
                          * 255.0).astype(np.uint8)
                msk_np = mask[:, 0].cpu().numpy().astype(bool)
                for j in range(int(img_np.shape[0])):
                    if perc_seen >= perc_budget:
                        break
                    v = _ssim(img_np[j], tgt_np[j], msk_np[j])
                    l = _lpips(img_np[j], tgt_np[j])
                    if v is not None and l is not None:
                        ssim_sum += float(v)
                        lpips_sum += float(l)
                        perc_n += 1
                    perc_seen += 1
            if stage == "hard_surface":
                # 几何初始化只负责 FLAME 表面那一片：mask 内 PSNR 会被头发/衣服
                # 拖住，不能反映"壳做得好不好"。这里按表面 mask 单独统计，
                # 顺带量一下表面被覆盖的比例（孔洞率）。
                surf = torch.cat(
                    [_surface_mask(batch, i).to(device)
                     for i in range(int(batch.mesh.shape[0]))], dim=0) & mask
                mse_s = (((pred - tgt) ** 2) * surf).sum() \
                    / (surf.sum() * 3).clamp(min=1)
                surf_psnr += float(
                    10.0 * torch.log10(1.0 / mse_s.clamp(min=1e-10))) * len(batch)
                surf_hole += float(
                    (out.alpha < HOLE_THRESHOLD)[surf].float().mean()) * len(batch)
        metrics = {"psnr": total / max(1, n)}
        if perc_n:
            metrics["ssim"] = ssim_sum / perc_n
            metrics["lpips"] = lpips_sum / perc_n
            # 选模型/早停用：PSNR + w_s·SSIM + w_l·(1−LPIPS)
            metrics["score"] = (metrics["psnr"]
                                + float(sel_ssim_weight) * metrics["ssim"]
                                + float(sel_lpips_weight) * (1.0 - metrics["lpips"]))
        if stage == "hard_surface":
            metrics["psnr_surface"] = surf_psnr / max(1, n)
            metrics["surface_hole"] = surf_hole / max(1, n)
            # "初始化是否定型"：几何参数每次验证之间还在挪多少（mm）。
            # 覆盖与贴面会先收敛，颜色/PSNR 会后收敛 —— 后者训练会重练，
            # 所以几何初始化段的早停应该看几何，而不是看 PSNR 平台。
            with torch.no_grad():
                geom = (avatar.xyz.detach().clone(),
                        avatar.scaling.detach().clone())
                # 离绑定面的切空间偏移（mm）：初始化时是 0，训练中被允许
                # "微小形变"补偿 FLAME/RDF 误差，但不应长期缓慢外漂。
                off_mm = avatar.xyz.detach().norm(dim=-1) * 1000.0
                metrics["offset_mean_mm"] = float(off_mm.mean())
                metrics["offset_p99_mm"] = float(off_mm.quantile(0.99))
            prev = geom_ref.get("prev")
            if prev is not None:
                d_xyz = float((geom[0] - prev[0]).norm(dim=-1).mean()) * 1000.0
                d_sc = float((geom[1] - prev[1]).abs().mean()) * 1000.0
                metrics["geom_drift_mm"] = d_xyz
                metrics["scale_drift_mm"] = d_sc
                # EarlyStopping 越大越好：取负号
                metrics["geom_settled"] = -d_xyz
            geom_ref["prev"] = geom

        last_eval.clear()
        last_eval.update(metrics)
        return metrics

    out_dir.mkdir(parents=True, exist_ok=True)

    from live3dgsavatar.core.io.ply import save_ply

    # 训练循环内的墙钟：每次存盘打印累计耗时，report 里也留一份。
    # t0 在 trainer.run() 前才置位，不把数据加载/预处理算进训练时间。
    timing = {"t0": None, "best": None, "saves": []}

    def _elapsed() -> float:
        return 0.0 if timing["t0"] is None else time.perf_counter() - timing["t0"]

    def save(iteration: int) -> None:
        path = out_dir / f"model_{iteration:06d}.ply"
        save_ply(avatar, path)
        secs = _elapsed()
        timing["saves"].append({"iteration": iteration, "file": path.name,
                                "seconds": round(secs, 1)})
        print(f"  [save] 第 {iteration} 步 {path.name}（累计 {secs:.1f}s）",
              flush=True)

    early_metric_name = (early_metric or
                         ("psnr_surface" if stage == "hard_surface" else "score"))
    # 指标必须真的会被算出来，否则 ValidationHook 永远不 update，
    # 跑满预算却没有 best 模型（评审 B6）。
    if early_metric_name == "psnr_surface" and stage != "hard_surface":
        raise SystemExit(
            "[error] --early-metric psnr_surface 只适用于 --stage hard_surface")
    if early_metric_name == "score" and stage == "hard_surface":
        raise SystemExit(
            "[error] --early-metric score 只适用于 base 阶段")

    def save_best(iteration: int, metric: float) -> None:
        """验证指标刷新最好成绩时存一份 —— 后训变差也能拿回好的那份。"""
        save_ply(avatar, out_dir / "model_best.ply")
        secs = _elapsed()
        timing["best"] = secs
        shown_psnr = (last_eval.get("psnr_surface", last_eval.get("psnr", float("nan")))
                      if stage == "hard_surface"
                      else last_eval.get("psnr", float("nan")))
        if early_metric_name == "score":
            print(f"  [best] 第 {iteration} 步 score {metric:.2f}"
                  f"（PSNR {last_eval.get('psnr', float('nan')):.2f}，"
                  f"SSIM {last_eval.get('ssim', float('nan')):.4f}，"
                  f"LPIPS {last_eval.get('lpips', float('nan')):.4f}）"
                  f" → model_best.ply（累计 {secs:.1f}s）", flush=True)
        else:
            label = {"psnr_surface": "表面 PSNR", "psnr": "PSNR（mask 内）"}.get(
                early_metric_name, early_metric_name)
            print(f"  [best] 第 {iteration} 步 {label} {metric:.2f} dB"
                  f" → model_best.ply（累计 {secs:.1f}s）", flush=True)

    val_hook = ValidationHook(
        source=val_src, evaluate=evaluate, every=eval_every,
        early_stop=EarlyStopping(patience=patience, min_delta=min_delta),
        metric=early_metric_name,
        on_improve=save_best, start_after=early_stop_after)
    hooks = [
        LogHook(every=100),
        val_hook,
        CheckpointHook(save=save, every=save_every),
    ]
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

    post_step = (densify_hook if densify_hook is not None else offset_guard)
    trainer = Trainer(source=train_source, plan=plan, objective=objective,
                      render_fn=render_fn, params=params_groups,
                      iterations=iterations, batch_size=batch_size,
                      blend_start=blend_start, hooks=hooks, device=device,
                      post_step=post_step)
    timing["t0"] = time.perf_counter()
    report = trainer.run()

    # 最终模型（训练结束时的那一份）—— 定期存档已在 CheckpointHook 里做过
    from live3dgsavatar.core.io.ply import save_ply

    final_ply = out_dir / "model.ply"
    save_ply(avatar, final_ply)

    print(f"\n最终模型：{final_ply}（累计 {_elapsed():.1f}s）")

    print(f"\n训练结束：{report.iterations} 步，{report.seconds:.1f} s，"
          f"{report.iters_per_s:.2f} it/s")
    if report.best_metric is not None:
        best_secs = timing["best"]
        suffix = f"，累计 {best_secs:.1f}s" if best_secs is not None else ""
        _label = {"score": "score", "psnr": "PSNR（mask 内）",
                  "psnr_surface": "表面 PSNR"}.get(
            early_metric_name, early_metric_name)
        _unit = " dB" if early_metric_name in ("psnr", "psnr_surface") else ""
        print(f"  最佳验证 {_label} {report.best_metric:.2f}{_unit}"
              f"（第 {report.best_iteration} 步{suffix}）")
    if report.stopped_early:
        print(f"  早停   : 连续 {patience} 次验证提升 < {min_delta:g} dB"
              f"（每 {eval_every} 步验证）")
    eval_history = [
        {"iteration": int(it),
         **{k: float(v) for k, v in metrics.items()
            if isinstance(v, (int, float, np.integer, np.floating))}}
        for it, metrics in val_hook.history
    ]
    # best_psnr 必须是"best 那一步真实的 PSNR"，不能塞组合分（评审 B3）
    best_psnr = None
    best_metric_values: dict = {}
    for it, metrics in val_hook.history:
        if report.best_iteration is not None and int(it) == int(report.best_iteration):
            best_metric_values = {k: float(v) for k, v in metrics.items()
                                  if isinstance(v, (int, float, np.integer, np.floating))}
            best_psnr = best_metric_values.get("psnr",
                                               best_metric_values.get("psnr_surface"))
            break
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps({
        "subject": subject, "work_name": work, "stage": stage,
        "iterations": report.iterations, "seconds": report.seconds,
        "best_psnr": best_psnr, "best_iteration": report.best_iteration,
        "best_metric": report.best_metric,
        "best_metric_name": early_metric_name,
        "best_metric_values": best_metric_values,
        "best_saved": bool(report.best_saved),
        "best_seconds": (round(timing["best"], 1)
                         if timing["best"] is not None else None),
        "checkpoints": timing["saves"],
        "eval_every": eval_every, "patience": patience,
        "min_delta": min_delta, "early_stop_after": early_stop_after,
        "ssim_weight": ssim_weight, "lpips_weight": lpips_weight,
        "lpips_from": lpips_from,
        "eval_history": eval_history,
        "stopped_early": report.stopped_early,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    best_ply = out_dir / "model_best.ply"
    src = best_ply if best_ply.is_file() else final_ply
    print(f"  装入来源：{src.name}")
    name = args.promote_name or work
    target = models_dir / subject / name
    try:
        promote_model(source_ply=src, structure_config=model_cfg,
                      report=report_path, target=target, force=args.force)
    except (FileExistsError, FileNotFoundError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    print(f"已装入：{target}")
    # 最终模型只保留在 models/；output/train 只留 checkpoint 与报告。
    for duplicate in (final_ply, best_ply):
        if duplicate.is_file():
            duplicate.unlink()
    print(f"  评测：bash eval.sh --subject {subject} --work-name {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
