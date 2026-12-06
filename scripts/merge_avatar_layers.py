#!/usr/bin/env python
"""把"头层 + 躯干层"两个独立模型合并成**一个 work**。

> 注意与 `scripts/merge_layers.py` 区分：那个是"把高斯摊到更大的 UV 网格上
> （给加密留容量）"，高斯数不变；这个是把两层合成一个模型，高斯数是两者之和。

为什么合并而不是让前端支持多模型
--------------------------------
每个高斯都绑在**某个拓扑**的三角形上（`face_id` + 重心坐标）。头层绑 FLAME
（5083 顶点），躯干层绑 `torso_asset`（630 顶点）。GUI 只有一个 `avatar` 和一套
拓扑，所以躯干层单独载入时 `face_id` 会指到 FLAME 的面上 —— 就是"错误绑定"。

合并做的事只有一件：**把躯干顶点接在 FLAME 顶点之后**（面表 / UV 面表同步偏移），
于是两个层活在同一套拓扑里：

    verts  = [FLAME 5083] ++ [躯干 630]        （躯干段逐帧恒定 = 静止）
    faces  = [FLAME 面]   ++ [躯干面 + FLAME 面数]
    高斯   = [头层高斯]   ++ [躯干层高斯]      （躯干层的 face_id + FLAME 面数）

合并后**一次光栅化**渲染，层间遮挡由深度排序决定（2D 加权合成做不到这一点），
而且 GUI / 评测 / 网格视图全部走原路径，不需要任何"多模型"支持。

躯干层的形变基会被清零（它本来就不该动），权重投影 MLP 沿用头层的 —— 这是
"同一个 MLP 服务所有高斯"的项目约定，清零基之后躯干层对 MLP 输出不敏感。

用法::

    python scripts/merge_avatar_layers.py --subject user1 \
        --head-work head_regions --torso-work torso_regions
    # 产物：models/<对象>/layered/{model.ply, config.yaml, static_mesh.npz, layers.json}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="合并头层与躯干层为单个模型 work")
    p.add_argument("--subject", required=True)
    p.add_argument("--head-work", required=True, help="头层模型版本名")
    p.add_argument("--torso-work", required=True, help="躯干层模型版本名")
    p.add_argument("--torso-asset", type=Path, default=None,
                   help="躯干模板 npz（默认 <数据集>/torso_asset.npz）")
    p.add_argument("--out", type=Path, default=None,
                   help="输出 work 目录（默认 <models>/<对象>/layered）")
    p.add_argument("--tex-size", type=int, default=None,
                   help="输出 UV 容量（默认最小可容纳；E2 需要给 O 留增长空间）")
    p.add_argument("--force", action="store_true", help="覆盖已存在的输出")
    return p.parse_args(argv)


def _model_dir(cfg, subject: str, work: str) -> Path:
    root = Path(str(cfg.get("paths.model_dir", "models")))
    return root / subject / work


def _load(ply: Path):
    from live3dgsavatar.core.io import load_ply
    from live3dgsavatar.core.io.ply import read_embedded_config

    if not ply.is_file():
        raise SystemExit(f"[error] 找不到模型：{ply}")
    return load_ply(ply, config=read_embedded_config(ply), device="cpu")


def main(argv=None) -> int:
    args = parse_args(argv)

    import numpy as np

    from live3dgsavatar.config import load_config, resolve_data_dir
    from live3dgsavatar.core.io import save_ply
    from live3dgsavatar.data.layer_merge import merge_avatar_pair
    from live3dgsavatar.data.static_layer import STATIC_MESH_NAME, StaticLayer
    from live3dgsavatar.data.torso_asset import TorsoAsset

    cfg = load_config()
    cfg.set("subject", args.subject)
    head_dir = _model_dir(cfg, args.subject, args.head_work)
    torso_dir = _model_dir(cfg, args.subject, args.torso_work)
    out = Path(args.out) if args.out else (
        Path(str(cfg.get("paths.model_dir", "models"))) / args.subject / "layered")
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit(f"[error] {out} 非空；确认覆盖请加 --force")

    head = _load(head_dir / "model.ply")
    torso = _load(torso_dir / "model.ply")
    asset_path = args.torso_asset or (Path(resolve_data_dir(cfg)) / "torso_asset.npz")
    asset = TorsoAsset.load(asset_path)
    neck = (asset.meta or {}).get("neck_ring_indices")
    # 是否焊由资产显式声明；旧的自动焊接会让躯干顶环跟着 FLAME 的胸口切口
    # 动，遮住头层的领口。默认 false。
    welded = (bool((asset.meta or {}).get("weld", False))
              and neck is not None and len(neck) == int(asset.ring_n))
    # 蒙皮带：前 K 环按权重跟随当帧 FLAME 颈环，把焊接位移摊到多环上；
    # 躯干其余部分保持静止。与 weld 互斥（weld 只适合实验的单环刚性）。
    skin_bands = int((asset.meta or {}).get("skin_band_rings", 0) or 0)
    skin = None
    if (skin_bands > 0 and neck is not None
            and len(neck) == int(asset.ring_n) and not welded):
        ring_n = int(asset.ring_n)
        k = np.arange(asset.verts.shape[0], dtype=np.float64) // ring_n
        t = np.clip(1.0 - k / float(skin_bands), 0.0, 1.0)
        w = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        skin = dict(skin_weights=w,
                    skin_head_indices=np.asarray(neck, np.int64),
                    skin_ref=np.asarray(asset.verts[:ring_n], np.float64))
    static = StaticLayer(verts=asset.verts, faces=asset.faces,
                         uvs=asset.uvs, uv_faces=asset.uv_faces,
                         weld_indices=(np.asarray(neck, np.int64)
                                       if welded else None),
                         weld_count=(int(asset.ring_n) if welded else 0),
                         **(skin or {}))
    n_flame_faces = _flame_face_count(cfg, head)

    merged = merge_avatar_pair(head, torso, n_flame_faces=n_flame_faces,
                               tex_size=args.tex_size)
    config = merged.config
    n_head = int(head.xyz.shape[0])
    n_torso = int(torso.xyz.shape[0])

    out.mkdir(parents=True, exist_ok=True)
    save_ply(merged, out / "model.ply")
    static.save(out / STATIC_MESH_NAME)
    # 把拟合用的资产/报告一起留在 init，训练收尾时会随 static_mesh 装进 work。
    import shutil

    shutil.copyfile(asset_path, out / "torso_asset.npz")
    for extra in ("torso_fit.json", "torso_pose.npz", "torso_align.json",
                  "torso_rig.npz"):
        src = Path(asset_path).parent / extra
        if src.is_file():
            shutil.copyfile(src, out / extra)
    (out / "config.yaml").write_text(
        "# 由 scripts/merge_avatar_layers.py 生成：头层 + 躯干层合并成**一个** work。\n"
        f"# 拓扑是复合网格：FLAME + 静态躯干（见 {STATIC_MESH_NAME}）。\n"
        f"# 来源：{args.head_work}（头）+ {args.torso_work}（躯干）\n"
        "model:\n"
        f"  tex_size: {config.tex_size}\n"
        f"  num_basis_in: {config.num_basis_in}\n"
        f"  num_basis_blend: {config.num_basis_blend}\n"
        f"  mlp_hidden: {list(config.mlp_hidden)}\n"
        f"  use_weight_proj: {str(config.use_weight_proj).lower()}\n"
        f"  init_opacity: {config.init_opacity}\n"
        f"  init_scaling: {config.init_scaling}\n"
        f"  sh_degree: {config.sh_degree}\n",
        encoding="utf-8")
    (out / "layers.json").write_text(json.dumps({
        "head_work": args.head_work,
        "torso_work": args.torso_work,
        "head_gaussians": n_head,
        "torso_gaussians": n_torso,
        "flame_faces": n_flame_faces,
        "torso_faces": static.num_faces,
        "torso_verts": static.num_verts,
        "static_mesh": STATIC_MESH_NAME,
        "torso_asset": str(asset_path),
        "weld_count": int(static.weld_count),
        "skin_band_rings": int(skin_bands) if skin is not None else 0,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"合并完成：{out}")
    print(f"  高斯   {n_head}（头）+ {n_torso}（躯干）= {n_head + n_torso}，"
          f"tex_size={config.tex_size}")
    print(f"  拓扑   FLAME 面 {n_flame_faces} + 躯干面 {static.num_faces}")
    print(f"  躯干层基已清零，绑定 face_id 偏移 {n_flame_faces}")
    return 0


def _flame_face_count(cfg, head) -> int:
    """FLAME 面数：从数据集拓扑取（合并时拓扑就是它 + 躯干）。"""
    from live3dgsavatar.data.scene import load_scene

    # 显式不拼静态段：这里要的是 FLAME 面数，不是复合面表。
    scene = load_scene(cfg, frames=1, device="cpu", static_mesh=None)
    faces = int(scene.faces.shape[0])
    if int(head.binding_face_id.max()) >= faces:
        raise SystemExit(
            f"[error] 头层模型绑定的面 {int(head.binding_face_id.max())} "
            f"超出 FLAME 面表 {faces}；不是同一套拓扑")
    return faces


if __name__ == "__main__":
    raise SystemExit(main())
