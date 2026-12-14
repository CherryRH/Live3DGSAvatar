"""`init` 阶段：建 UV 绑定 + 按阶段参数初始化高斯，写 `stages/01-init/model.ply`。

形状（tex/D/K/MLP）来自 `profile.structure`；**初始化方式**（球/盘、尺度、opacity）
来自 fit 阶段参数 `init:`（见 `configs/stages/fit.yaml`）——它是"怎么起步"，
不是"模型长什么样"。

```text
stages/01-init/
├── model.ply      # 零步训练的起点（fit 的 init-ply）
└── init.json      # 数据集指纹、结构、初始化参数
```
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["create_bundle", "run_init"]


def run_init(bundle, *, dataset_dir: Path, cfg, structure: dict,
             init: dict | None = None, device: str = "cuda") -> Path:
    """在 bundle 里生成 `stages/01-init/`，返回其目录（幂等）。"""
    import shutil

    import torch

    from ..core.avatar import AvatarConfig, GaussianAvatar
    from ..core.deform.binding import build_binding
    from ..core.io.ply import save_ply
    from ..core.render.rasterizer import make_glctx
    from ..data.scene import load_scene

    stage_dir = bundle.stages_dir / "01-init"
    stage_dir.mkdir(parents=True, exist_ok=True)
    out_ply = stage_dir / "model.ply"
    if out_ply.is_file():
        return stage_dir

    if not torch.cuda.is_available():
        raise SystemExit("[error] init 阶段需要 CUDA（nvdiffrast 建 UV 绑定）")

    cfg.set("subject", bundle.profile.subject)
    cfg.set("work_name", bundle.root.name)
    scene = load_scene(cfg, frames=1, device=device, data_dir=dataset_dir)
    avatar_cfg = AvatarConfig.from_dict({**dict(structure), **dict(init or {})})
    binding = build_binding(scene.uvs.to(device), scene.uv_faces.to(device),
                            tex_size=avatar_cfg.tex_size,
                            glctx=make_glctx(), device=device)
    avatar = GaussianAvatar(avatar_cfg, binding).to(device)
    save_ply(avatar, out_ply)

    from ..data.artifact import artifact_fingerprint

    (stage_dir / "init.json").write_text(json.dumps({
        "dataset": bundle.profile.payload.get("dataset", {}).get("name"),
        "fingerprint": artifact_fingerprint(dataset_dir),
        "structure": dict(structure),
        "init": dict(init or {}),
        "gaussians": int(avatar.num_gaussians),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[init] {int(avatar.num_gaussians)} 个高斯 → {out_ply}")
    return stage_dir


def create_bundle(avatars_root, *, dataset: str, name: str,
                  subject: str | None = None, config=None,
                  fit_mask: str = "surface", fit_mask_dilate: int = 16,
                  repair_mask: str = "surface", repair_mask_dilate: int = 16,
                  cfg=None, device: str = "cuda"):
    """建 avatar 包 + 写 profile 表单 + 生成 init 起点模型。

    CLI/GUI/批量脚本都调这里；命令行入口只解析参数与打印。
    """
    import json
    from pathlib import Path

    import yaml

    from ..config import load_config
    from ..data.artifact import artifact_fingerprint
    from ..data.datasets import resolve_dataset_dir
    from ..pipeline.stages import load_stage
    from .bundle import Bundle, _runtime_doc, structure_form
    from .profile import SCHEMA, Profile

    cfg = cfg or load_config()
    dataset_dir = resolve_dataset_dir(cfg, dataset)
    subject = subject or dataset
    bundle = Bundle.create(Path(avatars_root), subject=subject, name=name)

    # 形状来自 init 模板；初始化参数来自 fit 模板（`init:` 块）
    structure_path = Path(str(load_stage("init").get("model_config")
                             or "configs/model.yaml"))
    if config is not None:
        structure_path = Path(config)
    raw = yaml.safe_load(structure_path.read_text(encoding="utf-8")) or {}
    structure = structure_form(raw.get("model") or {})
    if not structure:
        raise SystemExit(f"[error] {structure_path} 里没有 model.tex_size 等形状字段")
    init_params = dict(load_stage("fit").get("init") or {})
    masks = {
        "fit": {"kind": str(fit_mask), "dilate": int(fit_mask_dilate)},
        "repair": {"kind": str(repair_mask), "dilate": int(repair_mask_dilate)},
    }
    runtime = _runtime_doc(structure)
    fingerprint = artifact_fingerprint(dataset_dir)

    bundle.profile = Profile.from_dict({
        "schema": SCHEMA,
        "identity": {"subject": subject, "name": bundle.root.name,
                     "requested": name},
        "dataset": {"name": dataset, "fingerprint": fingerprint},
        "structure": structure,
        "masks": masks,
        "runtime": runtime,
        "models": [],
        "selected": "",
        "stages": [{"name": "init", "dir": "stages/01-init"}],
        "extensions": [],
        "provenance": {"dataset": "provenance/dataset.json"},
    })
    bundle.save_profile()
    run_init(bundle, dataset_dir=dataset_dir, cfg=cfg, structure=structure,
             init=init_params, device=device)
    (bundle.provenance_dir / "dataset.json").write_text(
        json.dumps({"name": dataset, "path": str(dataset_dir),
                    "fingerprint": fingerprint}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    bundle.write_checksums()
    return bundle, structure_path
