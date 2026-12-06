#!/usr/bin/env python
"""E0：统一模型的 H/O 归属诊断（不训练、不改模型）。

回答三个问题：

1. avatar 初始化的头高斯（H）在 surface 外还有多少可见 alpha？
2. surface 外的躯干高斯（O）在 surface 内还有多少可见 alpha？
3. full / H-only / O-only 三种渲染在 S/O 上各自是什么质量？

S = FLAME 支撑面（+ dilate）∩ 前景；O = 前景 − S。脚本只做推理。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="E0：unified H/O 归属诊断")
    p.add_argument("--subject", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--frames", type=int, default=100,
                   help="留出集里等间隔取多少帧；0=全部")
    p.add_argument("--test-ratio", type=float, default=0.3)
    p.add_argument("--dilate", type=int, default=12)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def _median(values):
    import numpy as np

    values = [float(v) for v in values if v is not None]
    return float(np.median(values)) if values else None


def main(argv=None) -> int:
    args = parse_args(argv)
    import numpy as np
    import torch
    from PIL import Image

    from live3dgsavatar.config import load_config, resolve_data_dir
    from live3dgsavatar.core.io import load_ply
    from live3dgsavatar.core.io.ply import read_embedded_config
    from live3dgsavatar.core.metrics import psnr_masked
    from live3dgsavatar.core.render import SimpleRasterizer, render_gaussians
    from live3dgsavatar.core.types import Camera, Mesh
    from live3dgsavatar.data.masks import FrameMasks, MaskSpec
    from live3dgsavatar.data.rgba import composite_rgba
    from live3dgsavatar.data.scene import load_scene
    from live3dgsavatar.data.static_layer import resolve_static_mesh
    from live3dgsavatar.tracking.view_turn import mark_body

    cfg = load_config()
    cfg.set("subject", args.subject)
    cfg.set("work_name", args.work)
    data_dir = Path(resolve_data_dir(cfg))
    model_dir = Path(str(cfg.get("paths.models_dir", "models"))) / args.subject / args.work
    ply = model_dir / "model.ply"
    if not ply.is_file():
        raise SystemExit(f"[error] 找不到模型：{ply}")
    static = resolve_static_mesh(model_dir)
    if static is None:
        raise SystemExit("[error] E0 需要复合拓扑（static_mesh.npz）")

    scene = load_scene(cfg, frames=-1, device=args.device, static_mesh=static)
    avatar = load_ply(ply, config=read_embedded_config(ply), device=args.device)
    mark_body(scene, avatar)
    cam = Camera.from_intrinsics_extrinsics(
        K=scene.K, R=scene.R, T=scene.T,
        width=scene.width, height=scene.height).to(args.device)
    rasterizer = SimpleRasterizer()
    zeros = torch.zeros(1, 3, 1, 1, device=args.device)

    n_static_faces = int(scene.static.num_faces)
    n_flame = int(scene.faces.shape[0]) - n_static_faces
    fid = avatar.binding_face_id
    h_mask = fid < n_flame
    o_mask = ~h_mask
    if not bool(h_mask.any()) or not bool(o_mask.any()):
        raise SystemExit(
            f"[error] H/O 为空：head {int(h_mask.sum())} / outside {int(o_mask.sum())}")

    with np.load(data_dir / "render_inputs.npz", allow_pickle=True) as d:
        names = ([str(n) for n in d["names"]] if "names" in d.files
                 else [f"{i:05d}" for i in range(int(d["mesh"].shape[0]))])
    n_all = int(scene.dataset_frames or scene.num_frames)
    held = max(1, int(round(n_all * args.test_ratio)))
    ids = list(range(n_all - held, n_all))
    if args.frames > 0 and args.frames < len(ids):
        step = max(1, len(ids) // args.frames)
        ids = ids[::step][: args.frames]

    masks = FrameMasks(str(data_dir / "surface_masks.npz"),
                       MaskSpec(kind="surface", dilate=int(args.dilate)))
    rows: list[dict] = []
    for i in ids:
        idx = torch.tensor([int(i)], dtype=torch.long)
        mesh = Mesh(verts=scene.frames_tensor(idx, device=args.device),
                    faces=scene.faces.to(args.device),
                    uvs=scene.uvs.to(args.device),
                    uv_faces=scene.uv_faces.to(args.device))
        weight = scene.weights_tensor(idx, device=args.device)
        with torch.no_grad():
            gs = avatar.deform(mesh, weight)
            out_full = render_gaussians(gs, rasterizer, cam, zeros)
            out_h = render_gaussians(
                replace(gs, xyz=gs.xyz[:, h_mask], rotation=gs.rotation[:, h_mask],
                        scaling=gs.scaling[:, h_mask], opacity=gs.opacity[:, h_mask],
                        color=gs.color[:, h_mask]),
                rasterizer, cam, zeros)
            out_o = render_gaussians(
                replace(gs, xyz=gs.xyz[:, o_mask], rotation=gs.rotation[:, o_mask],
                        scaling=gs.scaling[:, o_mask], opacity=gs.opacity[:, o_mask],
                        color=gs.color[:, o_mask]),
                rasterizer, cam, zeros)

        arr = np.asarray(Image.open(data_dir / "images" / f"{names[int(i)]}.png")
                         .convert("RGBA"))
        gt, fg = composite_rgba(arr, (0.0, 0.0, 0.0))
        gt = np.round(gt * 255.0).clip(0, 255).astype(np.uint8)
        surf = masks.mask(int(i))[0, 0].numpy()
        s = fg & surf
        o = fg & ~surf
        if not bool(s.any()) or not bool(o.any()):
            continue

        def rgb(out):
            # psnr_masked 按 0–255 的 uint8 口径；和 eval_work 一致。
            return (out.color[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                    * 255.0).round().astype(np.uint8)

        full, h_rgb, o_rgb = rgb(out_full), rgb(out_h), rgb(out_o)
        a_h = out_h.alpha[0, 0].cpu().numpy()
        a_o = out_o.alpha[0, 0].cpu().numpy()
        row = {
            "frame": int(i),
            "psnr_full_S": psnr_masked(full, gt, s),
            "psnr_full_O": psnr_masked(full, gt, o),
            "psnr_H_S": psnr_masked(h_rgb, gt, s),
            "psnr_H_O": psnr_masked(h_rgb, gt, o),
            "psnr_O_O": psnr_masked(o_rgb, gt, o),
            "psnr_O_S": psnr_masked(o_rgb, gt, s),
            "alpha_H_in": float(a_h[s].mean()),
            "alpha_H_out": float(a_h[o].mean()),
            "alpha_O_in": float(a_o[s].mean()),
            "alpha_O_out": float(a_o[o].mean()),
            "solid_H_out": float((a_h[o] > 0.5).mean()),
            "solid_O_in": float((a_o[s] > 0.5).mean()),
            "overlap": float((a_h * a_o)[fg].mean()),
            "S_px": int(s.sum()),
            "O_px": int(o.sum()),
        }
        rows.append(row)

    def med(key):
        return _median([r[key] for r in rows])

    summary = {
        "subject": args.subject,
        "work": args.work,
        "frames": len(rows),
        "n_head": int(h_mask.sum()),
        "n_outside": int(o_mask.sum()),
        "n_flame_faces": n_flame,
        "metrics": {k: med(k) for k in (
            "psnr_full_S", "psnr_full_O", "psnr_H_S", "psnr_H_O",
            "psnr_O_O", "psnr_O_S", "alpha_H_in", "alpha_H_out",
            "alpha_O_in", "alpha_O_out", "solid_H_out", "solid_O_in",
            "overlap", "S_px", "O_px")},
    }
    out_dir = args.out or (Path(str(cfg.get("paths.output_dir", "output")))
                           / "diag" / "e0" / args.work)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e0.json").write_text(json.dumps(
        {"summary": summary, "frames": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    m = summary["metrics"]
    print(f"E0 {args.subject}/{args.work}：{len(rows)} 帧，"
          f"H {summary['n_head']} / O {summary['n_outside']}")
    print(f"  PSNR  full S {m['psnr_full_S']:.2f}  full O {m['psnr_full_O']:.2f}  "
          f"H-only S {m['psnr_H_S']:.2f}  O-only O {m['psnr_O_O']:.2f}")
    print(f"  越界  H→O mean α {m['alpha_H_out']:.3f}（solid {m['solid_H_out']:.3f}）  "
          f"O→S mean α {m['alpha_O_in']:.3f}（solid {m['solid_O_in']:.3f}）")
    print(f"  覆盖  H-in {m['alpha_H_in']:.3f}  O-out {m['alpha_O_out']:.3f}  "
          f"overlap {m['overlap']:.3f}")
    print(f"  报告：{out_dir / 'e0.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
