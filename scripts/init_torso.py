#!/usr/bin/env python
"""从 `torso_asset.npz` 初始化一个静态躯干模型（统一模型的 torso 层）。

为什么需要
----------
`train_unified.py` 需要「头模型 + 躯干模型」两个输入。不是每个对象都有
独立躯干模型；本脚本用对象的 `torso_asset.npz` 现场生成一个可合并的躯干
模型，避免把临时 PLY 当成正式资产。

几何完全来自 asset，颜色用参考帧投影；它只是**初始化**，后续由统一模型训练。
脚本不写死对象/帧号/圈数，参数全部来自命令行或配置。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="从 torso_asset 初始化静态躯干模型")
    p.add_argument("--subject", required=True)
    p.add_argument("--out", type=Path, default=None,
                   help="输出 work 目录（默认 models/<subject>/torso_init）")
    p.add_argument("--asset", type=Path, default=None,
                   help="躯干资产（默认 datasets/<subject>/torso_asset.npz）")
    p.add_argument("--rings", type=int, default=0,
                   help="只保留前 N 圈（0=全部）；默认保留完整上半身")
    p.add_argument("--tex", type=int, default=256, help="躯干 UV 边长（默认 256²）")
    p.add_argument("--model-config", type=Path, default=None,
                   help="结构模板（默认 models/<subject>/avatar/config.yaml）")
    p.add_argument("--frame", type=int, default=None,
                   help="取色参考帧；缺省取头姿最正的一帧")
    p.add_argument("--fit", dest="fit", action="store_true", default=None,
                   help="用多帧轮廓拟合每环形状（默认取 torso.fit.enabled）")
    p.add_argument("--no-fit", dest="fit", action="store_false",
                   help="不拟合，直接使用资产模板")
    p.add_argument("--fit-frames", type=int, default=None,
                   help="覆盖 torso.fit.frames（抽样帧数）")
    p.add_argument("--align", dest="align", action="store_true", default=None,
                   help="估计逐帧躯干对齐（默认取 torso.align.enabled）")
    p.add_argument("--no-align", dest="align", action="store_false",
                   help="不做躯干逐帧对齐")
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    import numpy as np
    import torch

    from live3dgsavatar.config import load_config, resolve_data_dir
    from live3dgsavatar.core.avatar import (AvatarConfig, GaussianAvatar,
                                            inverse_sigmoid, rgb2sh0)
    from live3dgsavatar.core.deform.binding import build_binding
    from live3dgsavatar.core.io import save_ply
    from live3dgsavatar.core.projection import project_image_colors
    from live3dgsavatar.data.pose import frontal_index
    from live3dgsavatar.data.rgba import composite_rgba
    from live3dgsavatar.data.scene import load_scene
    import yaml

    from live3dgsavatar.data.torso_asset import TorsoAsset
    from live3dgsavatar.data.torso_align import (TorsoAlignSettings,
                                                 estimate_torso_pose)
    from live3dgsavatar.data.torso_fit import TorsoFitSettings, fit_torso_asset
    from live3dgsavatar.data.torso_rig import RIG_NAME, TorsoRig

    cfg = load_config()
    cfg.set("subject", args.subject)
    data_dir = Path(resolve_data_dir(cfg))

    # 拟合参数属于躯干资产，不属于训练管线；从 configs/torso.yaml 读。
    torso_cfg = yaml.safe_load(
        (REPO_ROOT / "configs" / "torso.yaml").read_text(encoding="utf-8"))
    cfg.set("torso", torso_cfg.get("torso", {}))
    if args.asset is not None:
        asset_path = args.asset
    else:
        from live3dgsavatar.data.torso_build import ensure_torso_asset
        asset_path = ensure_torso_asset(data_dir, cfg, frame=args.frame,
                                        force=True)
        print(f"  躯干资产: {asset_path}（从配置程序化生成）")
    full = TorsoAsset.load(asset_path)
    fit_settings = TorsoFitSettings.from_config(cfg)
    if args.fit_frames is not None:
        fit_settings = replace(fit_settings, frames=int(args.fit_frames))
    do_fit = (fit_settings.enabled if args.fit is None else bool(args.fit))
    fit_report = None
    asset = full
    if do_fit:
        fit_settings = replace(fit_settings, enabled=True)
        asset, fit_report = fit_torso_asset(
            full, data_dir, cfg, settings=fit_settings)
        if not fit_report.get("enabled"):
            asset = full
    print(f"  拟合   : {'是' if fit_report else '否'}"
          + (f"（{fit_report['frames_used']} 帧，{fit_report['mode']}）"
             if fit_report else ""))

    align_settings = TorsoAlignSettings.from_config(cfg)
    do_align = (align_settings.enabled if args.align is None
                else bool(args.align))
    align_report = None
    align_matrices = None
    if do_align:
        align_settings = replace(align_settings, enabled=True)
        align_matrices, align_report = estimate_torso_pose(
            asset, data_dir, cfg, settings=align_settings)

    rings = int(args.rings)
    if 0 < rings < asset.rings:
        n = asset.ring_n
        asset = TorsoAsset.from_grid(
            asset.verts[:(rings + 1) * n], ring_n=n, rings=rings,
            meta={**asset.meta, "rings": rings, "cropped_from": str(asset_path)})

    out = args.out or (Path(str(cfg.get("paths.models_dir"))) / args.subject
                       / "torso_init")
    out.mkdir(parents=True, exist_ok=True)
    # 合并时必须用同一份 asset（否则 face_id 会指到另一套几何）。
    asset.save(out / "torso_asset.npz")
    TorsoRig.from_asset(asset).save(out / RIG_NAME)
    if fit_report is not None:
        import json

        (out / "torso_fit.json").write_text(
            json.dumps(fit_report, indent=2, ensure_ascii=False),
            encoding="utf-8")
    if align_matrices is not None:
        np.savez_compressed(out / "torso_pose.npz", matrices=align_matrices)
        import json

        (out / "torso_align.json").write_text(
            json.dumps(align_report, indent=2, ensure_ascii=False),
            encoding="utf-8")

    model_config = args.model_config
    if model_config is None:
        candidate = (Path(str(cfg.get("paths.models_dir"))) / args.subject
                     / "avatar" / "config.yaml")
        model_config = candidate if candidate.is_file() else (
            REPO_ROOT / "configs" / "model.yaml")
    avatar_cfg = replace(AvatarConfig.from_yaml(model_config),
                         tex_size=int(args.tex))

    device = str(args.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("[error] 初始化躯干需要 GPU（nvdiffrast）")
    import nvdiffrast.torch as dr
    glctx = dr.RasterizeCudaContext() if device.startswith("cuda") else \
        dr.RasterizeGLContext()
    binding = build_binding(
        torch.from_numpy(asset.uvs).float().to(device),
        torch.from_numpy(asset.uv_faces).long().to(device),
        tex_size=int(args.tex), glctx=glctx, device=device)
    avatar = GaussianAvatar(avatar_cfg, binding).to(device)
    need = sum(int(p.numel()) for p in avatar.weight_module.parameters())
    if need > int(avatar.num_gaussians):
        raise SystemExit(
            f"[error] tex={args.tex} 只有 {avatar.num_gaussians} 个高斯，"
            f"装不下权重投影的 {need} 个参数；请增大 --tex（默认 256）")

    scene = load_scene(cfg, frames=-1, device=device, data_dir=data_dir)
    with np.load(data_dir / "render_inputs.npz", allow_pickle=True) as d:
        weights = np.asarray(d["blend_weight"], np.float32)
        names = [str(n) for n in d["names"]] if "names" in d.files else None
    frame = int(args.frame) if args.frame is not None else frontal_index(
        weights, len(weights))
    name = names[frame] if names is not None else f"{frame:05d}"
    from PIL import Image
    arr = np.asarray(Image.open(data_dir / "images" / f"{name}.png").convert("RGBA"))
    rgb, mask = composite_rgba(arr, np.zeros(3, np.float32))

    with torch.no_grad():
        tri = torch.from_numpy(asset.verts.astype(np.float32)).to(device)[
            torch.from_numpy(asset.faces.astype(np.int64)).to(device)[
                binding.face_id.long()]]
        anchor = (tri * binding.face_bary.to(device)[..., None]).sum(1)
        image = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(device)
        mask_t = torch.from_numpy(np.asarray(mask, bool)).to(device)
        w2c = torch.eye(4, device=device)
        w2c[:3, :3] = scene.R.to(device)
        w2c[:3, 3] = scene.T.to(device)
        color = project_image_colors(anchor, K=scene.K.to(device), w2c=w2c,
                                     image=image, mask=mask_t)
        avatar.color.data.copy_(rgb2sh0(color).unsqueeze(1))
        avatar.opacity.data.fill_(inverse_sigmoid(0.5))
        avatar.scaling.data.fill_(float(np.log(0.0015)))
        avatar.rotation.data.copy_(
            torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(
                int(avatar.num_gaussians), 1))
        avatar.xyz.data.zero_()

    save_ply(avatar, out / "model.ply")
    (out / "config.yaml").write_text(
        "model:\n"
        f"  tex_size: {int(args.tex)}\n"
        f"  num_basis_in: {avatar_cfg.num_basis_in}\n"
        f"  num_basis_blend: {avatar_cfg.num_basis_blend}\n"
        f"  mlp_hidden: {list(avatar_cfg.mlp_hidden)}\n"
        "  use_weight_proj: true\n"
        "  init_opacity: 0.5\n"
        "  init_scaling: 0.0015\n"
        "  sh_degree: 0\n",
        encoding="utf-8")
    print(f"躯干初始化：{out}")
    print(f"  资产   : {asset_path}（{asset.rings} 环 / {asset.faces.shape[0]} 面）")
    print(f"  高斯   : {avatar.num_gaussians}（tex {args.tex}）")
    print(f"  参考帧 : {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
