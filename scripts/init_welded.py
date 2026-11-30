#!/usr/bin/env python
"""初始化一个「头 + 焊接触干」的统一 GaussianAvatar（不训练）。

旧 welded 初始化（实验）：当前统一上半身训练走 `--body` +
`flame2023_extended.pkl`，本脚本仅保留旧模型复现。

输入：
- 已训头层 `models/<subject>/<head-work>/model.ply`（默认 `base_body18`；
  它的头层高斯已较少覆盖衣服）；
- 焊接资产 `data/shoulder_mesh/flame2023_welded.npz`；
- 数据集 base 帧（默认 845）用于颜色初值/躯干采样。

输出（默认 `tmp/shoulder/welded_init/`）：
    model.ply / config.yaml / welded_meta.json

躯干初始化与**头层配置保持一致**：头层是各向同性小球（base/rgb）就用同尺寸
小球；头层是盘状（avatar）就用同样的切向/法向尺寸。opacity 也取头层的
`init_opacity`，不另调参。

用法::

    python scripts/init_welded.py --subject user1 --head-work base_body18
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="初始化焊接头+躯干统一模型")
    p.add_argument("--subject", default="user1")
    p.add_argument("--head-work", default="base_body18")
    p.add_argument("--welded", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/flame2023_welded.npz")
    p.add_argument("--out-dir", type=Path,
                   default=REPO_ROOT / "tmp/shoulder/welded_init")
    p.add_argument("--base-frame", type=int, default=845)
    p.add_argument("--spacing", type=float, default=0.0025,
                   help="躯干采样间距（米）")
    p.add_argument("--max-torso", type=int, default=120000)
    p.add_argument("--render", action="store_true",
                   help="额外渲染一张 base 帧前向图（不训练）")
    return p.parse_args(argv)


def _sample_torso(welded_base, faces, nh, uvs, uvf, spacing, max_n):
    """在焊接网格的躯干面上采样，返回 (face_id, bary, pos, tbn)。"""
    from live3dgsavatar.core.deform.tbn import compute_face_tbn

    tris = faces[nh:]
    tri_v = welded_base[tris]
    tbn = compute_face_tbn(tri_v[None], uvs[uvf[nh:]])[0]
    area = 0.5 * torch.linalg.cross(tri_v[:, 1] - tri_v[:, 0],
                                    tri_v[:, 2] - tri_v[:, 0]).norm(dim=-1)
    counts = torch.clamp(torch.round(area / spacing ** 2), min=1).long()
    total = int(counts.sum())
    if total > max_n:
        spacing *= math.sqrt(total / max_n)
        counts = torch.clamp(torch.round(area / spacing ** 2), min=1).long()
    cache = {}
    pos, fid, bary = [], [], []
    for t in range(int(tris.shape[0])):
        n = int(counts[t])
        rows = max(1, int(math.ceil(math.sqrt(2 * n))))
        b = cache.get(rows)
        if b is None:
            b = torch.tensor([((i + 1 / 3) / rows, (j + 1 / 3) / rows)
                              for i in range(rows) for j in range(rows - i)],
                             device=tri_v.device)
            cache[rows] = b
        a, c = b[:, 0], b[:, 1]
        cc = 1 - a - c
        p = (a[:, None] * tri_v[t, 1] + c[:, None] * tri_v[t, 2]
             + cc[:, None] * tri_v[t, 0])
        pos.append(p)
        fid.append(torch.full((p.shape[0],), nh + t, dtype=torch.long,
                              device=p.device))
        bary.append(torch.cat([cc[:, None], a[:, None], c[:, None]], 1))
    return torch.cat(fid), torch.cat(bary), torch.cat(pos), tbn


def main(argv=None) -> int:
    args = parse_args(argv)
    from dataclasses import asdict

    import yaml

    from live3dgsavatar.config import load_config, resolve_data_dir
    from live3dgsavatar.core.avatar import AvatarConfig, GaussianAvatar, rgb2sh0
    from live3dgsavatar.core.projection import project_image_colors
    from live3dgsavatar.core.deform.bind import Binding
    from live3dgsavatar.core.io import load_ply, save_ply
    from live3dgsavatar.data.scene import load_scene
    from live3dgsavatar.data.sources import ManifestSource
    from live3dgsavatar.data.welded_mesh import load as load_welded

    cfg = load_config(); cfg.set("subject", args.subject)
    data = resolve_data_dir(cfg)
    dev = "cuda"
    head_path = REPO_ROOT / "models" / args.subject / args.head_work / "model.ply"
    if not head_path.is_file():
        raise SystemExit(f"[error] 找不到头层模型：{head_path}")
    head = load_ply(head_path, device=dev)
    wm = load_welded(args.welded).to(dev)
    nh_faces = int(wm.meta["n_head_faces"])

    with np.load(data / "render_inputs.npz", allow_pickle=True) as d:
        mesh = np.asarray(d["mesh"], np.float32)
        weight = np.asarray(d["blend_weight"], np.float32)
    base_frame = int(args.base_frame)
    head_base = torch.from_numpy(mesh[base_frame]).to(dev)
    welded_base = wm.build_frame(head_base).to(dev)

    fid, bary, pos, tbn = _sample_torso(
        welded_base, wm.faces.to(dev), nh_faces, wm.uvs.to(dev),
        wm.uv_faces.to(dev), float(args.spacing), int(args.max_torso))
    # 在表面上的切空间偏移（≈0）；保留接口，后续可加法向偏移
    tri = welded_base[wm.faces.to(dev)[fid]]
    p_surf = (bary[..., 0:1] * tri[:, 0] + bary[..., 1:2] * tri[:, 1]
              + bary[..., 2:3] * tri[:, 2])
    tbn_sel = tbn[fid - nh_faces]
    xyz_t = torch.einsum("nji,nj->ni", tbn_sel, pos - p_surf)
    Nt = int(pos.shape[0])

    # 颜色：base 帧原图投影
    scene = load_scene(cfg, frames=None, device=dev, data_dir=data)
    src = ManifestSource(data, split="all", device="cpu")
    s0 = src.sample(base_frame)
    w2c = torch.cat([torch.cat([scene.R.detach().cpu(),
                                scene.T.detach().cpu()[:, None]], 1),
                     torch.tensor([[0.0, 0.0, 0.0, 1.0]])], 0)
    rgb = project_image_colors(pos.cpu(), K=scene.K.detach().cpu(), w2c=w2c,
                               image=s0.image, mask=s0.mask[0])
    color = rgb2sh0(rgb).to(dev)[:, None, :]

    # 初始化尺寸/不透明度：直接复制头层配置
    st = head.config.init_scale_tangent
    sn = head.config.init_scale_normal
    if st is None and sn is None:
        st = sn = float(head.config.init_scaling)
    else:
        st = float(head.config.init_scaling if st is None else st)
        sn = float(head.config.init_scaling if sn is None else sn)
    scale = torch.tensor([st, st, sn], device=dev).log()[None].repeat(Nt, 1)
    rot = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).repeat(Nt, 1)
    import math as _m
    op = torch.full((Nt, 1), _m.log(head.config.init_opacity
                                    / (1.0 - head.config.init_opacity)),
                    device=dev)

    face_id = torch.cat([head.binding_face_id.long().to(dev), fid])
    fb = torch.cat([head.binding_face_bary.float().to(dev), bary])
    n_total = int(face_id.numel())
    # tex_size 只是 split/densify 的容量上限；给统一集合留出 ~1.5× 加密余量。
    tex = max(512, int(math.ceil(math.sqrt(n_total * 1.5))))
    acfg = AvatarConfig(tex_size=tex,
                        num_basis_in=head.config.num_basis_in,
                        num_basis_blend=head.config.num_basis_blend,
                        mlp_hidden=head.config.mlp_hidden,
                        use_weight_proj=head.config.use_weight_proj,
                        init_opacity=head.config.init_opacity,
                        init_scaling=head.config.init_scaling,
                        sh_degree=head.config.sh_degree)
    binding = Binding(face_id=face_id, face_bary=fb,
                      valid_mask=torch.ones(n_total, dtype=torch.bool, device=dev))
    uni = GaussianAvatar(acfg, binding).to(dev)
    K = head.num_basis
    with torch.no_grad():
        uni.xyz = torch.nn.Parameter(torch.cat([head.xyz, xyz_t]))
        uni.rotation = torch.nn.Parameter(torch.cat([head.rotation, rot]))
        uni.scaling = torch.nn.Parameter(torch.cat([head.scaling, scale]))
        uni.opacity = torch.nn.Parameter(torch.cat([head.opacity, op]))
        uni.color = torch.nn.Parameter(torch.cat([head.color, color]))
        uni.xyz_b = torch.nn.Parameter(torch.cat(
            [head.xyz_b, torch.zeros(K, Nt, 3, device=dev)], 1))
        uni.rotation_b = torch.nn.Parameter(torch.cat(
            [head.rotation_b, torch.zeros(K, Nt, 4, device=dev)], 1))
        uni.color_b = torch.nn.Parameter(torch.cat(
            [head.color_b, torch.zeros(K, Nt, 1, 3, device=dev)], 1))
        uni.weight_module.load_state_dict(head.weight_module.state_dict())
    uni.num_gaussians = n_total
    uni._binder_cache = None

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    save_ply(uni, out / "model.ply")
    out_cfg = {"model": {k: v for k, v in asdict(acfg).items()
                         if k in ("tex_size", "num_basis_in", "num_basis_blend",
                                  "mlp_hidden", "use_weight_proj", "init_opacity",
                                  "init_scaling", "init_scale_tangent",
                                  "init_scale_normal", "sh_degree")
                         and v is not None}}
    (out / "config.yaml").write_text(yaml.safe_dump(out_cfg, sort_keys=False),
                                     encoding="utf-8")
    meta = {"head_ply": str(head_path), "base_frame": base_frame,
            "welded": str(args.welded), "n_head": int(head.num_gaussians),
            "n_torso": Nt, "n_total": n_total, "tex_size": tex,
            "torso_init_scale_tangent": st, "torso_init_scale_normal": sn,
            "torso_init_opacity": float(head.config.init_opacity),
            "spacing": float(args.spacing)}
    (out / "welded_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"统一初始化: {out/'model.ply'}")
    print(f"  头 {head.num_gaussians} + 躯干 {Nt} = {n_total} 高斯  tex {tex}")
    print(f"  躯干尺寸 {st*1000:.2f} / {sn*1000:.2f} mm  opacity {head.config.init_opacity}")
    if args.render:
        _render(uni, wm, mesh, weight, base_frame, scene, data, out / "preview.png")
    return 0


def _render(uni, wm, mesh, weight, frame, scene, data, path):
    from PIL import Image
    from live3dgsavatar.core.render import SimpleRasterizer, render_frame
    from live3dgsavatar.core.types import Camera, Mesh
    dev = "cuda"
    cam = Camera.from_intrinsics_extrinsics(K=scene.K, R=scene.R, T=scene.T,
                                            width=scene.width,
                                            height=scene.height).to(dev)
    welded = wm.build_frame(torch.from_numpy(mesh[frame]).to(dev))
    m = Mesh(verts=welded[None], faces=wm.faces.to(dev), uvs=wm.uvs.to(dev),
             uv_faces=wm.uv_faces.to(dev))
    with torch.no_grad():
        out = render_frame(uni, SimpleRasterizer(), m,
                           torch.from_numpy(weight[frame]).to(dev)[None], cam,
                           torch.zeros(1, 3, 1, 1, device=dev))
    img = (out.color[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(img).save(path)
    print(f"  preview: {path}")


if __name__ == "__main__":
    raise SystemExit(main())
