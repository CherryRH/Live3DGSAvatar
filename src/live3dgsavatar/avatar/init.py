"""自动初始化：为第一次 fit 建 avatar 包、profile 和内部起点模型。

不再有独立的 `init` 阶段/命令；`fit` 是第一个阶段。初始化模型属于 fit 的内部
起点，写在 `stages/00-init/`（不登记进 `profile.stages`）。

形状（tex/D/K/MLP）来自 `configs/fit_template.yaml::structure`（或用户
`--config` 的同名块）；**初始化方式**（球/盘、尺度、opacity）来自 fit 模板的
`init:` 块——它是"怎么起步"，不是"模型长什么样"。

```text
stages/00-init/
├── model.ply      # 零步训练的起点（fit 的 start PLY）
└── init.json      # 数据集指纹、结构、初始化参数
```
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["create_bundle", "fit_structure", "run_init"]


def fit_structure(instance: dict | None = None) -> dict:
    """读取 fit 模板的 `structure`，并应用用户实例的结构覆盖。

    `structure` 是模型形状契约；只有第一次 fit（自动初始化）使用它。
    """
    from ..pipeline.stages import load_stage
    from .bundle import structure_form

    template = load_stage("fit")
    raw = dict(template.get("structure") or {})
    if instance and instance.get("structure"):
        raw.update(dict(instance["structure"] or {}))
    structure = structure_form(raw)
    if not structure or int(structure.get("tex_size", 0) or 0) <= 0:
        raise SystemExit(
            "[error] fit 模板/实例缺少有效的 structure.tex_size；"
            "结构只在首次 fit 初始化时确定")
    return structure


def run_init(bundle, *, dataset_dir: Path, cfg, structure: dict,
             init: dict | None = None, device: str = "cuda") -> Path:
    """在 bundle 里生成内部起点 `stages/00-init/`，返回其目录（幂等）。"""
    import torch

    from ..core.avatar import AvatarConfig, GaussianAvatar
    from ..core.deform.binding import build_binding
    from ..core.io.ply import save_ply
    from ..core.render.rasterizer import make_glctx
    from ..data.scene import load_scene

    stage_dir = bundle.stages_dir / "00-init"
    stage_dir.mkdir(parents=True, exist_ok=True)
    out_ply = stage_dir / "model.ply"
    if out_ply.is_file():
        return stage_dir

    if not torch.cuda.is_available():
        raise SystemExit("[error] avatar 自动初始化需要 CUDA（nvdiffrast 建 UV 绑定）")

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
                  subject: str | None = None,
                  instance: dict | None = None,
                  cfg=None, device: str = "cuda"):
    """为第一次 fit 自动建 avatar 包、profile 和内部起点模型。

    - 结构来自 fit 模板（或实例的 `structure` 覆盖）；
    - 训练 mask 来自 fit/repair 模板的 `supervision.mask`（实例可覆盖
      fit 的 kind/dilate）；
    - 不再生成独立的 `init` profile 阶段；profile.stages 从空开始，随后由 fit 登记。
    """
    import json
    from pathlib import Path

    from ..config import load_config
    from ..data.artifact import artifact_fingerprint
    from ..data.datasets import resolve_dataset_dir
    from ..pipeline.stages import load_stage
    from .bundle import Bundle, _runtime_doc
    from .profile import SCHEMA, Profile

    cfg = cfg or load_config()
    if instance:
        # 直接调用 API 时也走同一张登记表：旧平铺实例必须立即报错，
        # 不能被这里的 mask/init 手工读取静默忽略。
        from ..pipeline.settings import apply_recipe
        apply_recipe(cfg, dict(instance))
    dataset_dir = resolve_dataset_dir(cfg, dataset)
    subject = subject or dataset
    bundle = Bundle.create(Path(avatars_root), subject=subject, name=name)

    from ..data.masks import MaskSpec

    template = load_stage("fit")
    repair_template = load_stage("repair")
    structure = fit_structure(instance)
    fit_mask = dict((template.get("supervision") or {}).get("mask") or {})
    if instance:
        override = dict(((instance.get("supervision") or {}).get("mask")) or {})
        fit_mask.update(override)
    repair_mask = dict(
        (repair_template.get("supervision") or {}).get("mask") or {})
    masks = {
        "fit": MaskSpec.from_dict(fit_mask).to_dict(),
        "repair": MaskSpec.from_dict(repair_mask).to_dict(),
    }
    init_params = dict(template.get("init") or {})
    if instance and instance.get("init"):
        init_params.update(dict(instance["init"] or {}))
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
        "stages": [],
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
    return bundle
