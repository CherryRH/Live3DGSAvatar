#!/usr/bin/env python
"""删掉“绑在头面、但物理上在衣服/领口上”的高斯，避免两层衣服纹理。

旧 welded 诊断/实验：当前纯头层路线不使用；保留用于旧模型分析。
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, torch
REPO=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(REPO/'src'))

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--init-ply',type=Path,default=REPO/'tmp/shoulder/welded_init/model.ply')
    p.add_argument('--welded',type=Path,default=REPO/'data/shoulder_mesh/flame2023_welded.npz')
    p.add_argument('--out',type=Path,default=REPO/'tmp/shoulder/welded_init_prune/model.ply')
    p.add_argument('--subject',default='user1'); p.add_argument('--base-frame',type=int,default=845)
    p.add_argument('--below-margin',type=float,default=0.0)
    a=p.parse_args(argv)
    from live3dgsavatar.config import load_config, resolve_data_dir
    from live3dgsavatar.core.avatar import GaussianAvatar
    from live3dgsavatar.core.deform.bind import Binding
    from live3dgsavatar.core.io import load_ply, save_ply
    from live3dgsavatar.core.types import Mesh
    from live3dgsavatar.data.welded_mesh import load as load_welded
    dev='cuda'; cfg=load_config(); cfg.set('subject',a.subject); data=resolve_data_dir(cfg)
    avatar=load_ply(a.init_ply,device=dev); wm=load_welded(a.welded).to(dev)
    nh=int(wm.meta['n_head_faces'])
    with np.load(data/'render_inputs.npz',allow_pickle=True) as d: mesh_np=np.asarray(d['mesh'][a.base_frame],np.float32)
    welded=wm.build_frame(torch.from_numpy(mesh_np).to(dev)[None])[0]
    mesh=Mesh(verts=welded[None],faces=wm.faces,uvs=wm.uvs,uv_faces=wm.uv_faces)
    with torch.no_grad(): gs=avatar.deform(mesh,torch.zeros(1,129,device=dev))
    ring=torch.as_tensor(wm.head_ring,device=dev); neck_y=welded[ring].mean(0)[1]
    drop=(avatar.binding_face_id<nh) & (gs.xyz[0,:,1] < neck_y-float(a.below_margin))
    keep=~drop
    n_keep=int(keep.sum()); print(f'删除 {int(drop.sum())} / {avatar.num_gaussians}，保留 {n_keep}')
    acfg=avatar.config
    binding=Binding(face_id=avatar.binding_face_id[keep].clone(),
                    face_bary=avatar.binding_face_bary[keep].clone(),
                    valid_mask=torch.ones(n_keep,dtype=torch.bool,device=dev))
    new=GaussianAvatar(acfg,binding).to(dev); K=avatar.num_basis
    with torch.no_grad():
        new.xyz=torch.nn.Parameter(avatar.xyz[keep].clone())
        new.rotation=torch.nn.Parameter(avatar.rotation[keep].clone())
        new.scaling=torch.nn.Parameter(avatar.scaling[keep].clone())
        new.opacity=torch.nn.Parameter(avatar.opacity[keep].clone())
        new.color=torch.nn.Parameter(avatar.color[keep].clone())
        new.xyz_b=torch.nn.Parameter(avatar.xyz_b[:,keep].clone())
        new.rotation_b=torch.nn.Parameter(avatar.rotation_b[:,keep].clone())
        new.color_b=torch.nn.Parameter(avatar.color_b[:,keep].clone())
        new.weight_module.load_state_dict(avatar.weight_module.state_dict())
    new.num_gaussians=n_keep; new._binder_cache=None
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); save_ply(new,out)
    for name in ('config.yaml','welded_meta.json'):
        src=a.init_ply.parent/name
        if src.is_file(): shutil.copy2(src,out.parent/name)
    print('输出：',out); return 0
if __name__=='__main__': raise SystemExit(main())
