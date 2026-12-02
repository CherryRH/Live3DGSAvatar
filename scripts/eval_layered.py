#!/usr/bin/env python
"""分层（头 + 躯干）评测：分别渲染两层，按区域权重合成，出指标与对比图。

与 `render_test.py` 的区别：render_test 评**一个**模型；这里评**两个独立模型
合成**后的效果，并额外给出：
    - 头层在头区、躯干层在躯干区各自的 PSNR（分层是否各自到位）
    - 合成后的全图 / 分区 PSNR（接缝有没有把整体拖坏）
    - 可选的头转 showcase（相机不动、头转，躯干保持静止）

用法::

    python scripts/eval_layered.py --subject user1 \
        --head-work head_regions --torso-work torso_regions --frames 200
    python scripts/eval_layered.py --subject user1 --head-work h --torso-work t \
        --yaws 0,20,40 --showcase-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="头 + 躯干分层评测")
    p.add_argument("--subject", required=True)
    p.add_argument("--head-work", required=True, help="头层模型版本名")
    p.add_argument("--torso-work", required=True, help="躯干层模型版本名")
    p.add_argument("--frames", type=int, default=200,
                   help="评测帧数（从留出集末尾等间隔取；-1=全部）")
    p.add_argument("--test-ratio", type=float, default=0.3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--out", type=Path, default=None,
                   help="产物目录（默认 output/layered/<对象>/<头>+<躯干>）")
    p.add_argument("--yaws", default="0,20,40",
                   help="showcase 的头转角度（逗号分隔）；空字符串则跳过")
    p.add_argument("--no-lpips", action="store_true")
    p.add_argument("--region-masks", type=Path, default=None,
                   help="区域掩码（默认 <数据集>/region_masks.npz）")
    p.add_argument("--background", type=float, nargs=3, default=None,
                   metavar=("R", "G", "B"))
    p.add_argument("--head-coverage", action="store_true",
                   help="头层覆盖到的地方优先（头转时固定接缝会失效，建议开）")
    return p.parse_args(argv)


def _load_avatar(ply: Path, device: str):
    from live3dgsavatar.core.io import load_ply
    from live3dgsavatar.core.io.ply import read_embedded_config

    if not ply.is_file():
        raise SystemExit(f"[error] 找不到模型：{ply}")
    embedded = read_embedded_config(ply)
    return load_ply(ply, config=embedded, device=device)


def _render_layer(avatar, mesh, weight, rasterizer, camera):
    """渲染单层为**预乘**颜色（零背景）+ alpha。"""
    import torch

    from live3dgsavatar.core.render import render_gaussians

    gs = avatar.deform(mesh, weight)
    zeros = torch.zeros(1, 3, 1, 1, device=camera.device)
    return render_gaussians(gs, rasterizer, camera, zeros, build_graph=False)


def main(argv=None) -> int:
    args = parse_args(argv)
    import torch
    from PIL import Image

    from live3dgsavatar.config import load_config, resolve_data_dir
    from live3dgsavatar.core.render import SimpleRasterizer
    from live3dgsavatar.core.render.composite import (composite_layers,
                                                      over_background)
    from live3dgsavatar.core.types import Camera, Mesh
    from live3dgsavatar.data.region_masks import RegionMasks
    from live3dgsavatar.data.rgba import composite_rgba
    from live3dgsavatar.data.scene import load_scene
    from live3dgsavatar.data.torso_asset import TorsoAsset
    from live3dgsavatar.evaluation.protocol import summarize_quality, summarize_regions

    cfg = load_config()
    cfg.set("subject", args.subject)
    data_dir = Path(resolve_data_dir(cfg))
    models = Path(str(cfg.get("paths.models_dir")))
    out = (Path(args.out) if args.out else
           Path("output") / "layered" / args.subject
           / f"{args.head_work}+{args.torso_work}")
    out.mkdir(parents=True, exist_ok=True)
    bg = torch.tensor(args.background if args.background else (0.0, 0.0, 0.0),
                      dtype=torch.float32, device="cuda")

    scene = load_scene(cfg, frames=-1, device="cuda")   # 逐帧网格要全量
    with np.load(data_dir / "render_inputs.npz", allow_pickle=True) as d:
        names = [str(n) for n in d["names"]] if "names" in d.files else [
            f"{i:05d}" for i in range(int(d["mesh"].shape[0]))]
    n_all = int(scene.dataset_frames or scene.num_frames)
    held = max(1, int(round(n_all * args.test_ratio)))
    held_ids = list(range(n_all - held, n_all))
    if args.frames > 0 and args.frames < len(held_ids):
        step = max(1, len(held_ids) // args.frames)
        held_ids = held_ids[::step][: args.frames]
    print(f"留出集 {len(held_ids)} 帧（共 {n_all}，末尾 {args.test_ratio:.0%}）")

    masks = RegionMasks.load(args.region_masks or (data_dir / "region_masks.npz"))
    torso_asset = TorsoAsset.load(data_dir / "torso_asset.npz")

    head = _load_avatar(models / args.subject / args.head_work / "model.ply", "cuda")
    torso = _load_avatar(models / args.subject / args.torso_work / "model.ply", "cuda")
    print(f"头层 {head.num_gaussians} 高斯 / 躯干层 {torso.num_gaussians} 高斯")

    rasterizer = SimpleRasterizer()
    cam = Camera.from_intrinsics_extrinsics(
        K=scene.K, R=scene.R, T=scene.T, width=scene.width,
        height=scene.height).to("cuda")
    torso_mesh = torso_asset.mesh("cuda")
    zeros = torch.zeros(1, int(torso.config.num_basis_in), device="cuda")
    H, W = int(scene.height), int(scene.width)

    images: dict[int, np.ndarray] = {}
    head_only: dict[int, np.ndarray] = {}
    torso_only: dict[int, np.ndarray] = {}
    gt: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    times: list[float] = []

    def _to_np(rgb: torch.Tensor) -> np.ndarray:
        return (rgb.clamp(0, 1).permute(0, 2, 3, 1) * 255).byte().cpu().numpy()

    for start in range(0, len(held_ids), args.batch_size):
        chunk = held_ids[start:start + args.batch_size]
        idx = torch.tensor(chunk, dtype=torch.long)
        meshes = scene.frames_tensor(idx, device="cuda")
        weights = scene.weights_tensor(idx, device="cuda")
        b = len(chunk)
        hm = Mesh(verts=meshes, faces=scene.faces.to("cuda"),
                  uvs=scene.uvs.to("cuda"), uv_faces=scene.uv_faces.to("cuda"))
        tm = Mesh(verts=torso_mesh.verts.expand(b, -1, -1).contiguous(),
                  faces=torso_mesh.faces, uvs=torso_mesh.uvs,
                  uv_faces=torso_mesh.uv_faces)
        w = masks.weights(chunk, height=H, width=W).to("cuda")
        t0 = time.perf_counter()
        with torch.no_grad():
            oh = _render_layer(head, hm, weights, rasterizer, cam)
            ot = _render_layer(torso, tm, zeros.expand(b, -1).contiguous(),
                               rasterizer, cam)
            oh_bg = over_background(oh, bg)      # 单层预览（不能叠两次颜色）
            ot_bg = over_background(ot, bg)
            fused = composite_layers(oh, ot, w, background=bg,
                                     head_coverage=args.head_coverage)
        times.append((time.perf_counter() - t0) * 1000.0 / b)

        img = _to_np(oh_bg.color)
        timg = _to_np(ot_bg.color)
        fimg = _to_np(fused.color)
        for j, i in enumerate(chunk):
            images[int(i)] = fimg[j]
            head_only[int(i)] = img[j]
            torso_only[int(i)] = timg[j]
            path = data_dir / "images" / f"{names[int(i)]}.png"
            if not path.is_file():
                path = data_dir / "images" / names[int(i)]
            arr = np.asarray(Image.open(path).convert("RGBA"))
            rgb, mask = composite_rgba(arr, np.zeros(3, np.float32))
            gt[int(i)] = (np.round(rgb * 255.0).clip(0, 255).astype(np.uint8), mask)

    # 分区统计需要同一次权重；这里按帧重算一次（每帧一次很便宜）
    quality = summarize_quality(images, gt)
    quality["regions"] = summarize_regions(images, gt, masks)
    # 单层单独上背景时的整幅指标：说明"为什么要分层"
    quality["head_only_full"] = summarize_quality(head_only, gt)
    quality["torso_only_full"] = summarize_quality(torso_only, gt)
    quality["head_only_in_head"] = summarize_regions(head_only, gt, masks).get("head")
    quality["torso_only_in_torso"] = summarize_regions(torso_only, gt, masks).get("torso")
    if not args.no_lpips:
        quality["lpips"] = _lpips_summary(images, gt)

    report = {
        "subject": args.subject,
        "head_work": args.head_work,
        "torso_work": args.torso_work,
        "frames": len(images),
        "resolution": [W, H],
        "quality": quality,
        "perf": {
            "mean_ms_per_frame": float(np.mean(times)) if times else None,
            "fps": (1000.0 / float(np.mean(times))) if times else None,
            "num_gaussian_head": int(head.num_gaussians),
            "num_gaussian_torso": int(torso.num_gaussians),
        },
        "notes": {
            "head_only_in_head": "头层单独渲染在头区的 PSNR（分层是否到位）",
            "torso_only_in_torso": "躯干层单独渲染在躯干区的 PSNR",
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                     encoding="utf-8")
    _write_compare(out / "compare.png", gt, head_only, torso_only, images,
                   held_ids[:3])
    hf = quality.get("head_only_full", {}).get("psnr_masked", {}).get("median")
    tf = quality.get("torso_only_full", {}).get("psnr_masked", {}).get("median")
    if hf is not None and tf is not None:
        print(f"单层整幅：头 {hf:.2f} dB / 躯干 {tf:.2f} dB（分层前）")
    print(f"\n合成（{len(images)} 帧）：PSNR(mask) "
          f"{quality['psnr_masked']['median']:.2f} dB  "
          f"SSIM {quality['ssim']['median']:.4f}")
    rq = quality.get("regions", {})
    for name in ("head", "collar", "torso"):
        if name in rq:
            print(f"  {name:6s} PSNR {rq[name]['psnr_masked']['median']:.2f} dB "
                  f"SSIM {rq[name]['ssim']['median']:.4f}  (n={rq[name]['n']})")
    if quality.get("lpips"):
        print(f"  LPIPS  {quality['lpips']['median']:.4f}")
    print(f"  耗时  {report['perf']['mean_ms_per_frame']:.2f} ms/帧，"
          f"{report['perf']['fps']:.0f} FPS")
    print(f"产物：{out}")

    if args.yaws.strip():
        _showcase(args, scene, head, torso, torso_mesh, masks, rasterizer,
                  out, held_ids, bg)
    return 0


def _lpips_summary(images, gt):
    from live3dgsavatar.evaluation.protocol import frame_metrics

    vals = []
    for i, img in images.items():
        ref, mask = gt[i]
        m = frame_metrics(img, ref, mask, with_lpips=True)
        if m.get("lpips") is not None:
            vals.append(float(m["lpips"]))
    if not vals:
        return None
    arr = np.asarray(vals)
    return {"median": round(float(np.median(arr)), 4), "n": int(arr.size)}


def _write_compare(path: Path, gt, head_only, torso_only, fused, frames):
    from PIL import Image

    tiles = []
    for i in frames:
        ref = gt[i][0]
        row = [("GT", ref), ("head only", head_only[i]),
               ("torso only", torso_only[i]), ("composite", fused[i])]
        for label, arr in row:
            im = Image.fromarray(arr).resize((256, 256))
            tiles.append((label, im))
    W = 256 * 4
    H = 272 * len(frames)
    canvas = Image.new("RGB", (W, H), (18, 20, 26))
    from PIL import ImageDraw
    d = ImageDraw.Draw(canvas)
    for r, i in enumerate(frames):
        for c, (label, im) in enumerate(tiles[r * 4:(r + 1) * 4]):
            canvas.paste(im, (c * 256, r * 272 + 16))
            d.text((c * 256 + 6, r * 272 + 2),
                   f"{label}  frame {i}", fill=(220, 220, 220))
    canvas.save(path)


def _showcase(args, scene, head, torso, torso_mesh, masks, rasterizer, out,
              held_ids, bg):
    """头转 showcase：相机不动、头转，躯干静止（看颈部衔接）。"""
    import torch
    from PIL import Image, ImageDraw

    from live3dgsavatar.core.camera import orbit_w2c
    from live3dgsavatar.core.render import render_gaussians
    from live3dgsavatar.core.render.composite import (composite_layers,
                                                      over_background)
    from live3dgsavatar.core.types import Camera, Mesh
    from live3dgsavatar.tracking.pose_drive import PoseDriver

    from live3dgsavatar.config import load_config, resolve_data_dir
    cfg = load_config()
    cfg.set("subject", args.subject)
    driver = PoseDriver(Path(resolve_data_dir(cfg)), device="cpu")
    base = int(held_ids[len(held_ids) // 2])
    cam = Camera.from_intrinsics_extrinsics(
        K=scene.K, R=scene.R, T=scene.T, width=scene.width,
        height=scene.height).to("cuda")
    zeros = torch.zeros(1, int(torso.config.num_basis_in), device="cuda")
    H, W = int(scene.height), int(scene.width)
    yaws = [float(v) for v in args.yaws.split(",") if v.strip()]
    tiles = []
    for yaw in yaws:
        turned = driver.turn(base, yaw, 0.0)
        hm = Mesh(verts=turned.mesh.unsqueeze(0).to("cuda"),
                  faces=scene.faces.to("cuda"), uvs=scene.uvs.to("cuda"),
                  uv_faces=scene.uv_faces.to("cuda"))
        tm = torso_mesh
        weight = turned.weight.unsqueeze(0).to("cuda")
        w = masks.weights([base], height=H, width=W).to("cuda")
        with torch.no_grad():
            oh = _render_layer(head, hm, weight, rasterizer, cam)
            ot = _render_layer(torso, tm, zeros, rasterizer, cam)
            fused = composite_layers(oh, ot, w, background=bg,
                                     head_coverage=args.head_coverage)
        arr = (fused.color.clamp(0, 1).permute(0, 2, 3, 1) * 255).byte().cpu().numpy()[0]
        im = Image.fromarray(arr)
        tiles.append((f"yaw {yaw:+.0f}°", im))
    canvas = Image.new("RGB", (256 * len(tiles), 280), (18, 20, 26))
    d = ImageDraw.Draw(canvas)
    for k, (label, im) in enumerate(tiles):
        canvas.paste(im.resize((256, 256)), (k * 256, 20))
        d.text((k * 256 + 6, 4), label, fill=(220, 220, 220))
    canvas.save(out / "showcase_headturn.png")
    print(f"  showcase：{out / 'showcase_headturn.png'}")


if __name__ == "__main__":
    raise SystemExit(main())
