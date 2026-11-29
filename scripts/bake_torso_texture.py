#!/usr/bin/env python
"""可见性感知地烘焙 torso 共享 UV texture。

旧分层躯干纹理实验：当前主路线不使用；保留作对照。

只把「当前帧 front face id == 该高斯 binding face」的样本写进 texture，
避免背面/遮挡/背景污染；多帧累积后孔洞用最近邻填充。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ply", type=Path,
                   default=REPO / "tmp/shoulder/welded_ext_dense_init/model.ply")
    p.add_argument("--welded", type=Path,
                   default=REPO / "data/shoulder_mesh/flame2023_extended.pkl")
    p.add_argument("--out", type=Path,
                   default=REPO / "tmp/shoulder/torso_tex.npz")
    p.add_argument("--subject", default="user1")
    p.add_argument("--base-frame", type=int, default=845)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--res", type=int, default=256)
    args = p.parse_args(argv)

    import nvdiffrast.torch as dr
    from scipy.ndimage import distance_transform_edt

    from live3dgsavatar.config import load_config, resolve_data_dir
    from live3dgsavatar.core.io import load_ply
    from live3dgsavatar.core.render.faceid import face_id_map
    from live3dgsavatar.core.types import Camera, Mesh
    from live3dgsavatar.data.scene import load_scene
    from live3dgsavatar.data.sources import ManifestSource
    from live3dgsavatar.data.welded_mesh import load as load_welded

    dev = "cuda"
    cfg = load_config(); cfg.set("subject", args.subject)
    data = resolve_data_dir(cfg)
    scene = load_scene(cfg, frames=None, device=dev, data_dir=data)
    src = ManifestSource(data, split="train", device="cpu")
    avatar = load_ply(args.init_ply, device=dev)
    wm = load_welded(args.welded).to(dev)
    nhf = int(wm.meta["n_head_faces"])
    head_bound = avatar.binding_face_id < nhf
    torso = ~head_bound
    fid = avatar.binding_face_id[torso]
    bary = avatar.binding_face_bary[torso]
    uv = (bary[:, 0:1] * wm.uvs[wm.uv_faces[fid, 0]]
          + bary[:, 1:2] * wm.uvs[wm.uv_faces[fid, 1]]
          + bary[:, 2:3] * wm.uvs[wm.uv_faces[fid, 2]])
    lo, hi = uv.min(0).values, uv.max(0).values
    uv_n = ((uv - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
    print("torso uv bbox", lo.tolist(), hi.tolist(), "n", int(uv.shape[0]))

    with np.load(data / "render_inputs.npz", allow_pickle=True) as d:
        base = torch.from_numpy(np.asarray(d["mesh"][args.base_frame],
                                           np.float32)).to(dev)
    welded = wm.build_frame(base[None])[0]
    mesh = Mesh(verts=welded[None], faces=wm.faces, uvs=wm.uvs,
                uv_faces=wm.uv_faces)
    with torch.no_grad():
        pos = avatar.deform(mesh, torch.zeros(1, 129, device=dev)).xyz[0][torso]
        face_sel = avatar.binding_face_id[torso]
    glctx = dr.RasterizeCudaContext()
    cam = Camera.from_intrinsics_extrinsics(
        K=scene.K, R=scene.R, T=scene.T, width=scene.width,
        height=scene.height).to(dev)
    w2c = cam.w2c[0]
    Kc = cam.K[0]
    R = int(args.res)
    tex = torch.zeros(R, R, 3, device=dev)
    wsum = torch.zeros(R, R, device=dev)
    n_all = len(src)
    idxs = np.linspace(0, n_all - 1, min(int(args.frames), n_all)).astype(int)
    for fi, i in enumerate(idxs):
        s = src.sample(int(i))
        hv = torch.from_numpy(np.asarray(s.mesh, np.float32)).to(dev)
        w = torch.from_numpy(np.asarray(s.blend_weight, np.float32)).to(dev)
        welded_f = wm.build_frame(hv[None])[0]
        m = Mesh(verts=welded_f[None], faces=wm.faces, uvs=wm.uvs,
                 uv_faces=wm.uv_faces)
        with torch.no_grad():
            p = avatar.deform(m, w[None]).xyz[0][torso]
            ids = face_id_map(welded_f[None], wm.faces, cam, glctx,
                              flip_y=False)
            x = torch.einsum("ij,nj->ni", w2c[:3, :3], p) + w2c[:3, 3]
            z = x[:, 2].clamp_min(1e-6)
            uvp = torch.einsum("ij,nj->ni", Kc, x)
            px = (uvp[:, 0] / z).round().long()
            py = (uvp[:, 1] / z).round().long()
            inside = ((px >= 0) & (px < scene.width)
                      & (py >= 0) & (py < scene.height))
            px_c = px.clamp(0, scene.width - 1)
            py_c = py.clamp(0, scene.height - 1)
            id_at = ids[py_c, px_c]
            visible = inside & (id_at >= nhf) & s.mask[0].to(dev)[py_c, px_c].bool()
            # bilinear image sample at pixel
            img = s.image.to(dev)[None]
            gx = (px.float() / max(1, scene.width - 1)) * 2 - 1
            gy = (py.float() / max(1, scene.height - 1)) * 2 - 1
            g = torch.stack([gx, gy], 1)[None].view(1, -1, 1, 2)
            rgb = torch.nn.functional.grid_sample(
                img, g, mode="bilinear", align_corners=True)[0, :, :, 0].T
            tx = (uv_n[:, 0] * (R - 1)).round().long()
            ty = (uv_n[:, 1] * (R - 1)).round().long()
            flat = (ty * R + tx)[visible]
            vals = rgb[visible]
            if flat.numel():
                tex.view(-1, 3).index_add_(0, flat, vals)
                wsum.view(-1).index_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
        if (fi + 1) % 20 == 0:
            print(f"  bake {fi+1}/{len(idxs)}", flush=True)
    known = wsum > 0
    tex = tex / wsum.clamp_min(1e-6)[..., None]
    if not bool(known.all()):
        inds = distance_transform_edt(~known.cpu().numpy(),
                                      return_distances=False,
                                      return_indices=True)
        tex = tex[torch.from_numpy(inds[0]).to(dev),
                  torch.from_numpy(inds[1]).to(dev)]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, tex=tex.permute(2, 0, 1).cpu().numpy().astype(np.float32),
             uv=uv_n.cpu().numpy().astype(np.float32),
             head_faces=np.int64(nhf), res=np.int64(R))
    print(f"texture {R}x{R}，torso {uv.shape[0]} 个 anchor，已知像素 "
          f"{float(known.float().mean())*100:.1f}%")
    print("输出：", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
