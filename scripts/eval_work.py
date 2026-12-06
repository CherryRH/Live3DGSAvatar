#!/usr/bin/env python
"""用**官方指标**评一个 work（单次渲染）。

指标走 `evaluation.protocol`（uint8 量化 + 每帧 PSNR 取中位数）；纯头与
统一/生长模型共用同一把尺子，差异只在 mask 口径（见 docs/EVALUATION.md）。

用法::

    python scripts/eval_work.py --subject user1 --work stage1b
    python scripts/eval_work.py --subject user1 --work unified --frames 200

⚠️ 不要拿 `float + 均值` 的临时脚本去和 `uint8 + 中位数` 的数字比：同一批帧
同一模型，两种口径能差 1 dB 以上（头区尤其明显）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="用一个模型评留出集（官方指标）")
    p.add_argument("--subject", required=True)
    p.add_argument("--work", required=True, help="模型版本名（models/<对象>/<work>）")
    p.add_argument("--frames", type=int, default=-1,
                   help="评测帧数；-1/0=全部留出集（默认），N=等间隔取 N 帧")
    p.add_argument("--test-ratio", type=float, default=0.3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--region-masks", type=Path, default=None)
    p.add_argument("--mask", choices=("full", "surface"), default=None,
                   help="指标 mask 口径；缺省读模型目录的 mask.json，"
                        "没有则按拓扑推断（有躯干=full，纯头=surface）")
    p.add_argument("--mask-dilate", type=int, default=None,
                   help="surface mask 外扩像素（缺省用模型记录里的）")
    p.add_argument("--lpips-frames", type=int, default=30,
                   help="用多少帧算 LPIPS（0=不算；LPIPS 贵，默认抽 30 帧）")
    p.add_argument("--ply", type=Path, default=None,
                   help="直接指定 PLY（评 output/train 里的中间 checkpoint 用）")
    p.add_argument("--json", type=Path, default=None, help="把报告写到这个文件")
    return p.parse_args(argv)


def _to_uint8(rgb) -> np.ndarray:
    return (rgb.clamp(0, 1).permute(0, 2, 3, 1) * 255).byte().cpu().numpy()


def main(argv=None) -> int:
    args = parse_args(argv)
    import torch

    from live3dgsavatar.config import load_config, resolve_data_dir
    from live3dgsavatar.core.io import load_ply
    from live3dgsavatar.core.io.ply import read_embedded_config
    from live3dgsavatar.core.render import SimpleRasterizer, render_gaussians
    from live3dgsavatar.core.types import Camera, Mesh
    from live3dgsavatar.data.region_masks import RegionMasks
    from live3dgsavatar.data.rgba import composite_rgba
    from live3dgsavatar.data.scene import load_scene
    from live3dgsavatar.data.static_layer import resolve_static_mesh
    from live3dgsavatar.data.masks import (MaskSpec, FrameMasks,
                                           read_mask_record)
    from live3dgsavatar.evaluation.protocol import (lpips_score,
                                                    summarize_quality,
                                                    summarize_regions)
    from PIL import Image

    cfg = load_config()
    cfg.set("subject", args.subject)
    cfg.set("work_name", args.work)
    data_dir = resolve_data_dir(cfg)
    models_dir = Path(str(cfg.get("paths.model_dir", "models")))
    model_dir = models_dir / args.subject / args.work
    ply = args.ply or (model_dir / "model.ply")
    if not ply.is_file():
        raise SystemExit(f"[error] 找不到模型：{ply}")

    # 合并模型（带 static_mesh.npz）要载入复合拓扑，否则 face_id 越界
    # 中间 checkpoint 所在目录没有 static_mesh.npz，退回按 work 名找
    static = resolve_static_mesh(model_dir) or resolve_static_mesh(
        models_dir / args.subject / args.work)
    scene = load_scene(cfg, frames=-1, device="cuda", static_mesh=static)
    avatar = load_ply(ply, config=read_embedded_config(ply), device="cuda")
    # 生长模型没有 static_mesh，靠"自由高斯"判定它有没有身体（视角要整体转）
    from live3dgsavatar.tracking.view_turn import mark_body
    mark_body(scene, avatar)
    cam = Camera.from_intrinsics_extrinsics(
        K=scene.K, R=scene.R, T=scene.T, width=scene.width,
        height=scene.height).to("cuda")
    rasterizer = SimpleRasterizer()
    zeros = torch.zeros(1, 3, 1, 1, device="cuda")

    with np.load(data_dir / "render_inputs.npz", allow_pickle=True) as d:
        names = ([str(n) for n in d["names"]] if "names" in d.files
                 else [f"{i:05d}" for i in range(int(d["mesh"].shape[0]))])
    n_all = int(scene.dataset_frames or scene.num_frames)
    held = max(1, int(round(n_all * args.test_ratio)))
    ids = list(range(n_all - held, n_all))
    if args.frames > 0 and args.frames < len(ids):
        step = max(1, len(ids) // args.frames)
        ids = ids[::step][: args.frames]

    # mask 口径：模型记录 > 命令行 > 按拓扑推断。
    # 复合拓扑（static_mesh）或自由躯干（detached）必须评全图前景；
    # 纯头模型才默认 surface。旧模型没有 mask.json 时这条兜底尤其重要。
    has_body = static is not None or int(getattr(avatar, "num_detached", 0)) > 0
    spec = (read_mask_record(model_dir)
            or MaskSpec(kind="full" if has_body else "surface"))
    if args.mask is not None:
        spec = MaskSpec(kind=args.mask, dilate=spec.dilate)
    if args.mask_dilate is not None:
        spec = MaskSpec(kind=spec.kind, dilate=int(args.mask_dilate))
    masker = FrameMasks.open(data_dir, spec)
    if spec.enabled and masker is None:
        raise SystemExit(
            f"[error] mask=surface 但缺少 {data_dir / 'surface_masks.npz'}；"
            f"先跑 python scripts/make_masks.py --data-dir {data_dir}")
    print(f"  mask    : {spec.describe()}")

    # 区域掩码是可选的：只有带肩数据才生成（make_region_masks）。没有就只报
    # 整体/分区为空的版本，不要让整次评测失败。
    region_path = (Path(args.region_masks).expanduser() if args.region_masks
                   else data_dir / "region_masks.npz")
    masks = None
    if region_path.is_file():
        masks = RegionMasks.load(region_path)
    else:
        print(f"  [warn] 没有 {region_path.name}，只报整体指标"
              f"（带肩数据可先跑 python scripts/make_region_masks.py --subject "
              f"{args.subject}）")
    images: dict[int, np.ndarray] = {}
    gt: dict[int, tuple] = {}
    for start in range(0, len(ids), args.batch_size):
        chunk = ids[start:start + args.batch_size]
        idx = torch.tensor(chunk, dtype=torch.long)
        verts = scene.frames_tensor(idx, device="cuda")
        weights = scene.weights_tensor(idx, device="cuda")
        mesh = Mesh(verts=verts, faces=scene.faces.to("cuda"),
                    uvs=scene.uvs.to("cuda"), uv_faces=scene.uv_faces.to("cuda"))
        with torch.no_grad():
            out = render_gaussians(avatar.deform(mesh, weights), rasterizer,
                                   cam, zeros.expand(len(chunk), 3, 1, 1))
        imgs = _to_uint8(out.color)
        for j, i in enumerate(chunk):
            images[int(i)] = imgs[j]
            path = data_dir / "images" / f"{names[int(i)]}.png"
            arr = np.asarray(Image.open(path).convert("RGBA"))
            rgb, mask = composite_rgba(arr, np.zeros(3, np.float32))
            if masker is not None:
                mask = mask & masker.mask(int(i))[0, 0].numpy()
            gt[int(i)] = (np.round(rgb * 255.0).clip(0, 255).astype(np.uint8),
                          mask)

    quality = summarize_quality(images, gt)
    quality["regions"] = (summarize_regions(images, gt, masks)
                          if masks is not None else {})
    if args.lpips_frames > 0:
        picked = sorted(images)[:: max(1, len(images) // args.lpips_frames)]
        scores = [lpips_score(images[i], gt[i][0], gt[i][1])
                  for i in picked[:args.lpips_frames]]
        scores = [v for v in scores if v is not None]
        if scores:
            quality["lpips"] = {"median": float(np.median(scores)),
                                "n": len(scores)}

    def median(block):
        return (block or {}).get("psnr_masked", {}).get("median")

    regions = {k: median(v) for k, v in quality["regions"].items()}
    print(f"{args.work}: 整体 {median(quality):6.2f} dB"
          f"（{len(ids)} 帧，留出集，片中位数）  "
          + "  ".join(f"{k} {v:6.2f}" for k, v in regions.items()
                      if v is not None))
    report = {"subject": args.subject, "work": args.work,
              "frames": len(ids), "overall": median(quality),
              "regions": regions,
              "ssim": quality.get("ssim", {}).get("median"),
              "lpips": (quality.get("lpips") or {}).get("median")}
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                             encoding="utf-8")
        print(f"  报告：{args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
