#!/usr/bin/env python
"""为 torso 高斯烘焙多帧 anchor 颜色（Anchor-guided torso texture 的最小版）。

旧分层躯干/Anchor 纹理实验：当前主路线不使用；保留作对照。

在 base frame 的 torso 高斯位置上，把训练帧图像投影过来取色，逐高斯取中位数；
写成新的 init PLY，训练时冻结 torso 基色（几何/opacity 仍可训练），
让衣服颜色成为独立于 head 的静态 anchor，而不是 head-driven 的残差。
"""

from __future__ import annotations

import argparse
import shutil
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
                   default=REPO / "tmp/shoulder/welded_ext_anchor/model.ply")
    p.add_argument("--subject", default="user1")
    p.add_argument("--base-frame", type=int, default=845)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--batch", type=int, default=4096)
    args = p.parse_args(argv)

    from live3dgsavatar.config import load_config, resolve_data_dir
    from live3dgsavatar.core.avatar import rgb2sh0
    from live3dgsavatar.core.projection import project_image_colors
    from live3dgsavatar.core.io import load_ply, save_ply
    from live3dgsavatar.core.types import Mesh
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
    torso = (avatar.binding_face_id >= nhf)
    with np.load(data / "render_inputs.npz", allow_pickle=True) as d:
        base = torch.from_numpy(np.asarray(d["mesh"][args.base_frame],
                                           np.float32)).to(dev)
    welded = wm.build_frame(base[None])[0]
    mesh = Mesh(verts=welded[None], faces=wm.faces, uvs=wm.uvs,
                uv_faces=wm.uv_faces)
    with torch.no_grad():
        gs = avatar.deform(mesh, torch.zeros(1, 129, device=dev))
        pos = gs.xyz[0][torso].detach().cpu()                 # [Nt,3]
    n = int(pos.shape[0])
    w2c = torch.cat([torch.cat([scene.R.detach().cpu(),
                                scene.T.detach().cpu()[:, None]], 1),
                     torch.tensor([[0., 0., 0., 1.]])], 0)
    n_all = len(src)
    idxs = np.linspace(0, max(1, n_all - 1), min(int(args.frames), n_all)).astype(int)
    samples = []
    for fi, i in enumerate(idxs):
        s = src.sample(int(i))
        cols = torch.zeros(n, 3)
        with torch.no_grad():
            for a in range(0, n, int(args.batch)):
                cols[a:a + int(args.batch)] = project_image_colors(
                    pos[a:a + int(args.batch)], K=scene.K.detach().cpu(),
                    w2c=w2c, image=s.image, mask=s.mask[0]).cpu()
        samples.append(cols)
        if (fi + 1) % 20 == 0:
            print(f"  bake {fi+1}/{len(idxs)}", flush=True)
    st = torch.stack(samples, 0)                              # [F,Nt,3]
    # 只统计非背景样本（全黑视为无效； torso 多数是白衣，避免把背景当颜色）
    valid = st.sum(-1) > 1e-3
    med = torch.zeros(n, 3)
    for j in range(n):
        v = st[:, j][valid[:, j]]
        med[j] = v.median(0).values if v.numel() else avatar.color[torso, 0, :][j].cpu()
    new = rgb2sh0(med.to(dev))[:, None, :]
    with torch.no_grad():
        avatar.color.data[torso] = new
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    save_ply(avatar, out)
    for name in ("config.yaml", "welded_meta.json"):
        s = args.init_ply.parent / name
        if s.is_file():
            shutil.copy2(s, out.parent / name)
    print(f"烘焙 {n} 个 torso anchor，帧数 {len(idxs)}")
    print(f"输出：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
