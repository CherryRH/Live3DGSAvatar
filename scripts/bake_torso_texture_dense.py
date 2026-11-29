#!/usr/bin/env python
"""在 torso 三角面上按 UV 密集采样烘焙共享 texture（比逐高斯散点更满）。

旧分层躯干纹理实验/负结果对照：当前主路线不使用；保留作对照。

每个 torso 三角面上取固定重心网格点，投影到可见帧图像；用 front face id
筛掉遮挡/背面。这样 texture 的每个 texel 都有面内样本，而不是只有 56k 个
高斯中心点。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def bary_grid(n: int) -> np.ndarray:
    pts = []
    for i in range(n):
        for j in range(n - i):
            a = (i + 1.0 / 3.0) / n
            b = (j + 1.0 / 3.0) / n
            pts.append([1.0 - a - b, a, b])
    return np.asarray(pts, np.float32)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ply", type=Path,
                   default=REPO / "tmp/shoulder/welded_ext_dense_init/model.ply")
    p.add_argument("--welded", type=Path,
                   default=REPO / "data/shoulder_mesh/flame2023_extended.pkl")
    p.add_argument("--out", type=Path,
                   default=REPO / "tmp/shoulder/torso_tex_dense.npz")
    p.add_argument("--subject", default="user1")
    p.add_argument("--base-frame", type=int, default=845)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--subdiv", type=int, default=6)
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
    wm = load_welded(args.welded).to(dev)
    nhf = int(wm.meta["n_head_faces"])
    tf = wm.faces[nhf:]                                   # [F,3]
    uvf = wm.uvs[wm.uv_faces[nhf:]]                       # [F,3,2]
    lo, hi = uvf.reshape(-1, 2).min(0).values, uvf.reshape(-1, 2).max(0).values
    span = (hi - lo).clamp_min(1e-6)
    uv_face_n = ((uvf - lo) / span).clamp(0, 1)           # [F,3,2]
    bary = torch.from_numpy(bary_grid(int(args.subdiv))).to(dev)  # [S,3]
    avatar = load_ply(args.init_ply, device=dev)
    ghb = avatar.binding_face_id >= nhf
    gfid = avatar.binding_face_id[ghb]
    gbary = avatar.binding_face_bary[ghb]
    guv = (gbary[:, 0:1] * wm.uvs[wm.uv_faces[gfid, 0]]
           + gbary[:, 1:2] * wm.uvs[wm.uv_faces[gfid, 1]]
           + gbary[:, 2:3] * wm.uvs[wm.uv_faces[gfid, 2]])
    guv_n = ((guv - lo) / span).clamp(0, 1).cpu().numpy().astype(np.float32)
    print("torso faces", int(tf.shape[0]), "samples/face", int(bary.shape[0]),
          "uv bbox", lo.tolist(), hi.tolist())

    cam = Camera.from_intrinsics_extrinsics(
        K=scene.K, R=scene.R, T=scene.T, width=scene.width,
        height=scene.height).to(dev)
    w2c, Kc = cam.w2c[0], cam.K[0]
    glctx = dr.RasterizeCudaContext()
    R = int(args.res)
    tex = torch.zeros(R, R, 3, device=dev)
    wsum = torch.zeros(R, R, device=dev)
    n_all = len(src)
    idxs = np.linspace(0, n_all - 1, min(int(args.frames), n_all)).astype(int)
    for fi, i in enumerate(idxs):
        s = src.sample(int(i))
        hv = torch.from_numpy(np.asarray(s.mesh, np.float32)).to(dev)
        welded = wm.build_frame(hv[None])[0]
        fv = welded[tf]                                    # [F,3,3]
        # [F,S,3]
        pts = torch.einsum("si,fij->fsj", bary, fv)
        uvp = torch.einsum("si,fij->fsj", bary, uv_face_n)  # [F,S,2]
        flat = pts.reshape(-1, 3)
        x = torch.einsum("ij,nj->ni", w2c[:3, :3], flat) + w2c[:3, 3]
        z = x[:, 2].clamp_min(1e-6)
        uv = torch.einsum("ij,nj->ni", Kc, x)
        px = (uv[:, 0] / z).round().long()
        py = (uv[:, 1] / z).round().long()
        inside = ((px >= 0) & (px < scene.width) & (py >= 0)
                  & (py < scene.height))
        px_c = px.clamp(0, scene.width - 1)
        py_c = py.clamp(0, scene.height - 1)
        ids = face_id_map(welded[None], wm.faces, cam, glctx, flip_y=False)
        face_idx = torch.arange(nhf, wm.num_faces, device=dev).repeat_interleave(
            int(bary.shape[0]))
        visible = (inside & (ids[py_c, px_c] >= nhf)
                   & s.mask[0].to(dev)[py_c, px_c].bool())
        img = s.image.to(dev)[None]
        gx = (px.float() / max(1, scene.width - 1)) * 2 - 1
        gy = (py.float() / max(1, scene.height - 1)) * 2 - 1
        g = torch.stack([gx, gy], 1)[None].view(1, -1, 1, 2)
        rgb = torch.nn.functional.grid_sample(
            img, g, mode="bilinear", align_corners=True)[0, :, :, 0].T
        uvn = uvp.reshape(-1, 2)
        tx = (uvn[:, 0] * (R - 1)).round().long()
        ty = (uvn[:, 1] * (R - 1)).round().long()
        flat_idx = (ty * R + tx)[visible]
        vals = rgb[visible]
        if flat_idx.numel():
            tex.view(-1, 3).index_add_(0, flat_idx, vals)
            wsum.view(-1).index_add_(
                0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float32))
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
    # 只保留 torso chart bbox 内的 uv 归一化坐标（与训练 wrapper 一致）
    gauss_uv = None
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, tex=tex.permute(2, 0, 1).cpu().numpy().astype(np.float32),
             uv=guv_n, head_faces=np.int64(nhf),
             res=np.int64(R), dense=np.int64(1))
    print(f"texture {R}x{R} 已知像素 {float(known.float().mean())*100:.1f}%")
    print("输出：", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
