#!/usr/bin/env python
"""在已训好的头模型上，单独训练静态躯干高斯（衣服区域）。

旧分层躯干训练（实验）：只训练 `body.npz` 静态体层；当前 `--body` 是统一
上半身网格，本入口仅保留旧路线/对照。

头层固定，只优化躯干层；渲染时头+躯干 concat 一次光栅化。
产物：models/<subject>/<work>/body.npz + body_meta.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def load_obj(path):
    V, F = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.asarray(V, np.float64), np.asarray(F, np.int64)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--subject", required=True)
    p.add_argument("--work-name", required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    from live3dgsavatar.config import load_config, resolve_model_ply, resolve_model_config
    from live3dgsavatar.core.avatar import AvatarConfig
    from live3dgsavatar.core.io import load_ply
    from live3dgsavatar.core.render import SimpleRasterizer
    from live3dgsavatar.core.types import Camera, GaussianSet, Mesh
    from live3dgsavatar.data.datasets import resolve_dataset_dir
    from live3dgsavatar.data.scene import load_scene
    from PIL import Image

    def gt_rgb(i):
        arr = np.asarray(Image.open(data / "images" / f"{i:05d}.png").convert("RGBA"))
        rgb = arr[..., :3].astype(np.float32) / 255.0
        a = arr[..., 3:4].astype(np.float32) / 255.0
        return torch.from_numpy(rgb * a).permute(2, 0, 1)
    from live3dgsavatar.tracking.pose_drive import _kabsch

    cfg = load_config()
    cfg.set("subject", args.subject)
    data = resolve_dataset_dir(cfg, args.subject)
    scene = load_scene(cfg, frames=None, data_dir=data)
    ply = Path(str(cfg.get("paths.models_dir"))) / args.subject / args.work_name / "model.ply"
    avatar = load_ply(ply, config=AvatarConfig.from_yaml(ply.parent / "config.yaml"),
                      device="cuda")

    meta = json.loads((data / "torso_meta.json").read_text())
    tv, tf = load_obj(data / "torso.obj")
    base = int(meta["frame"])
    ring = meta["neck_ring_indices"]
    base_ring = scene.frames_tensor([base])[0].double()

    # 初始化：顶点 + 面中心各一个
    cent = tv[tf].mean(axis=1)
    xyz0 = torch.tensor(np.concatenate([tv, cent]), dtype=torch.float32, device="cuda")
    n = xyz0.shape[0]
    scale0 = torch.full((n, 3), 0.012, device="cuda")
    rot0 = torch.tensor([1.0, 0, 0, 0], device="cuda").repeat(n, 1)
    op0 = torch.full((n, 1), -1.0, device="cuda")     # sigmoid ≈ 0.27
    col0 = torch.full((n, 1, 3), 0.4, device="cuda")
    params = {"xyz": xyz0.clone().requires_grad_(True),
              "scale": scale0.clone().requires_grad_(True),
              "rot": rot0.clone().requires_grad_(True),
              "op": op0.clone().requires_grad_(True),
              "col": col0.clone().requires_grad_(True)}
    opt = torch.optim.Adam([{"params": [params["xyz"]], "lr": args.lr},
                            {"params": [params["scale"]], "lr": 0.01},
                            {"params": [params["rot"]], "lr": 1e-3},
                            {"params": [params["op"]], "lr": 0.05},
                            {"params": [params["col"]], "lr": 0.01}], eps=1e-15)

    total = int(scene.total_frames)
    train_n = int(total * (1.0 - float(cfg.get("train.pipeline.test_ratio", 0.3))))
    raster = SimpleRasterizer()
    import random
    for step in range(1, args.steps + 1):
        idx = random.sample(range(train_n), min(args.batch, train_n))
        mesh = scene.frames_tensor(idx)
        weight = scene.weights_tensor(idx)
        target = torch.stack([gt_rgb(i) for i in idx]).to("cuda")
        cam = Camera.from_intrinsics_extrinsics(
            K=scene.K, R=scene.R, T=scene.T,
            width=scene.width, height=scene.height).to("cuda")
        with torch.no_grad():
            head = avatar.deform(Mesh(verts=mesh, faces=scene.faces, uvs=scene.uvs,
                                      uv_faces=scene.uv_faces), weight)
        # 每帧躯干刚体变换（颈根环 Kabsch）
        Rs, ts = [], []
        for i in idx:
            cur = scene.frames_tensor([i])[0].double()[ring]
            R, t = _kabsch(base_ring[ring].float(), cur.float())
            Rs.append(R); ts.append(t)
        R = torch.stack(Rs); t = torch.stack(ts)
        xyz = torch.einsum("bij,nj->bni", R, params["xyz"]) + t[:, None, :]
        B = len(idx)
        body = GaussianSet(
            xyz=xyz,
            rotation=params["rot"].unsqueeze(0).expand(B, -1, -1).contiguous(),
            scaling=params["scale"].abs().unsqueeze(0).expand(B, -1, -1).contiguous(),
            opacity=params["op"].sigmoid().unsqueeze(0).expand(B, -1, -1).contiguous(),
            color=params["col"].unsqueeze(0).expand(B, -1, -1, -1).contiguous(),
            space="world")
        gs = GaussianSet(
            xyz=torch.cat([head.xyz, body.xyz], dim=1),
            rotation=torch.cat([head.rotation, body.rotation], dim=1),
            scaling=torch.cat([head.scaling, body.scaling], dim=1),
            opacity=torch.cat([head.opacity, body.opacity], dim=1),
            color=torch.cat([head.color, body.color], dim=1),
            space="world")
        bg = torch.zeros(3, device="cuda")
        out = raster.render(gs, cam, bg)
        loss = (out.color - target).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(f"  [body] {step}/{args.steps} l1 {float(loss):.4f}", flush=True)

    out_dir = args.out or (Path(str(cfg.get("paths.models_dir"))) / args.subject / args.work_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    # 保存为简单 npz（body.ply 待接 PLY 写入器）
    np.savez(out_dir / "body.npz",
             xyz=params["xyz"].detach().cpu().numpy(),
             scaling=params["scale"].detach().cpu().numpy(),
             rotation=params["rot"].detach().cpu().numpy(),
             opacity=params["op"].detach().cpu().numpy(),
             color=params["col"].detach().cpu().numpy())
    (out_dir / "body_meta.json").write_text(json.dumps(
        {"template": "data/torso_template.obj", "base_frame": base,
         "neck_ring_indices": ring, "n": int(n)}, indent=2))
    print(f"body -> {out_dir}/body.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
