"""阶段训练：`fit` / `repair`（`extend` 随后）。

## 依赖与"填坑式"设计

同一个 avatar 内的阶段是**填坑式**的：`fit` 补上 `init` 之后的位置，`repair` 补上
`fit` 之后的位置；每个阶段只训一次，训练完即只读。要改参数就重训（`--force`）
或拷贝后重训（`copy --reset-from`），不从别的 avatar 借头层。

```text
init ──► fit ──► repair ──► (extend)
（填充式，每格一个只读模型；hotfix 例外，可有多份）
```

## 产物

```text
stages/<NN>-<stage>/      # 训练过程：checkpoints + history.json
models/<stage>/           # 可渲染模型（只读）
data/repairs/             # repair 阶段的修复图（avatar 内单例）
```

阶段参数写进 `profile.stages[].resolved`（profile 只存参数，不存评测）。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

__all__ = ["STAGE_DEPS", "check_stage_ready", "run_stage"]

#: 每个阶段依赖谁（同一 avatar 内）。
STAGE_DEPS: dict[str, tuple[str, ...]] = {
    "fit": ("init",),
    "repair": ("fit",),
}


def check_stage_ready(bundle, stage: str) -> None:
    """依赖检查：不满足时给出可执行的提示（不触碰 GPU/文件）。"""
    if stage not in STAGE_DEPS:
        raise SystemExit(
            f"[error] 目前只支持 {sorted(STAGE_DEPS)} 阶段，实际 {stage!r}")
    for dep in STAGE_DEPS[stage]:
        if dep == "init":
            if not (bundle.stages_dir / "01-init" / "model.ply").is_file():
                raise SystemExit(
                    f"[error] {bundle.root} 缺少 init 阶段；先运行 init 子命令"
                    f"（dataset/name 与这个 avatar 一致）")
        elif not bundle.has_model(dep):
            raise SystemExit(
                f"[error] {stage} 依赖 {dep}，但 {bundle.root} 里没有 "
                f"models/{dep}。同一 avatar 内按阶段顺序训练（填坑式），"
                f"先把 {dep} 训完；要换参数请在该 stage 上重训或 copy 后重训")
    # 修复图不在这里检查：`run_stage` 会在训练前调用 `ensure_repairs`
    # 按需生成；提前拒绝会让"直接训练会自动生成"变成假话。


def _stage_dir(bundle, stage: str) -> Path:
    count = len(bundle.profile.payload.get("stages") or []) + 1
    return bundle.stages_dir / f"{count:02d}-{stage}"


def _settings_doc(job, cfg) -> dict:
    """本次生效的关键参数（profile 只存参数）。"""
    from dataclasses import asdict

    from ..pipeline.job import job_args
    from ..pipeline.settings import build_settings

    settings = build_settings(job_args(job), cfg)
    doc = asdict(settings)
    doc["mask"] = settings.mask.to_dict()

    def _jsonable(value):
        from pathlib import Path as _Path

        if isinstance(value, _Path):
            return str(value)
        if isinstance(value, dict):
            return {str(k): _jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_jsonable(v) for v in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    return _jsonable(doc)


def _apply_profile_mask(bundle, cfg) -> None:
    """把 avatar 建包时的 mask 契约套到训练 cfg 上。

    `init --mask` 写进 profile；阶段模板里的 mask 只是没有 profile 时的兜底。
    合并而不是整块替换，保留模板里的 `outside_alpha` 等生成参数。
    """
    profile_mask = (bundle.profile.payload.get("mask") or {})
    if not profile_mask:
        return
    current = dict(cfg.get("train.pipeline.mask") or {})
    current.update(profile_mask)
    cfg.set("train.pipeline.mask", current)


def run_stage(bundle, *, stage: str, dataset_dir: Path, cfg,
              instance: dict | None = None,
              iterations: int | None = None, device: str = "cuda",
              force: bool = False) -> Path:
    """训练一个阶段并登记为只读模型，返回 `models/<stage>/`。

    Args:
        stage: `fit` / `repair`
        dataset_dir: 数据集目录
        cfg: `load_config()` 的结果（会被就地合并实例参数）
        instance: 配方格式的覆盖项（`None` = 只用仓库配置）
        iterations: 覆盖步数（调试用）
        device: 训练设备
        force: 该阶段已存在时删旧重训（否则拒绝）
    """
    from ..pipeline.job import TrainJob, job_args, run_job
    from ..pipeline.settings import TrainOverrides
    from ..pipeline.stages import apply_stage
    from .bundle import ply_vertex_count, sha256_file
    from .init import run_init

    check_stage_ready(bundle, stage)
    # 设备是运行期事实：训练器读 cfg.runtime.device，init 用同一个值。
    cfg.set("runtime.device", str(device))
    # 参数：代码兜底 < 阶段模板 < 实例覆盖（不再读 configs/train.yaml）
    apply_stage(cfg, stage, instance)
    _apply_profile_mask(bundle, cfg)

    backup = None
    subject = bundle.profile.subject
    if bundle.has_model(stage):
        if not force:
            raise SystemExit(
                f"[error] {bundle.root} 已经有 {stage} 模型（训练完即只读）。\n"
                f"        改参数请二选一：\n"
                f"        1) 保留旧版本：copy 到新目录（序号+1）后重训\n"
                f"        2) 原地重训：加 --force（旧模型/评测/过程移到 trash/）")
        backup = bundle.drop_stage(stage, keep_lineage=True, trash=True)

    # 起点与结构：fit 从 init 来，repair 从 fit 来（填坑式）
    if stage == "fit":
        # 形状来自 profile；初始化参数来自 fit 阶段模板
        structure = dict(bundle.profile.structure)
        init_params = dict(cfg.get("train.pipeline.init", {}) or {})
        init_dir = run_init(bundle, dataset_dir=dataset_dir, cfg=cfg,
                            structure=structure, init=init_params,
                            device=device)
        start_ply = init_dir / "model.ply"
    else:
        fit = bundle.model_entry("fit")
        start_ply = bundle.root / fit["file"]
        structure = dict(bundle.profile.structure)

    # repair：修复图（avatar 内单例）
    repairs_dir: Path | None = None
    if stage == "repair":
        from .repair import ensure_repairs

        repairs_dir = ensure_repairs(bundle, cfg=cfg, dataset_dir=dataset_dir,
                                     base_stage="fit", force=False)

    # 训练器把"最佳模型"写到 models_dir；这里指到 bundle 内暂存，训完再搬。
    staging = bundle.root / ".staging" / "models"
    staging.mkdir(parents=True, exist_ok=True)
    cfg.set("paths.models_dir", str(staging))

    out_dir = _stage_dir(bundle, stage)
    overrides = TrainOverrides({"iterations": iterations}) if iterations else \
        TrainOverrides()
    job = TrainJob(subject=subject, dataset_dir=dataset_dir, out_dir=out_dir,
                   structure=structure, overrides=overrides, cfg=cfg,
                   start_ply=start_ply, repairs_dir=repairs_dir,
                   device=device, name=stage)
    try:
        code = run_job(job)
    except BaseException:
        if backup is not None:
            bundle.restore_trash(backup)
            print("  [rollback] 训练失败：旧模型已从 trash/ 恢复")
        raise
    if code != 0:
        if backup is not None:
            bundle.restore_trash(backup)
            print("  [rollback] 训练失败：旧模型已从 trash/ 恢复")
        raise SystemExit(f"[error] {stage} 训练失败（exit {code}）")

    staged = staging / subject / stage
    if not (staged / "model.ply").is_file():
        raise SystemExit(f"[error] 训练结束但找不到产物：{staged / 'model.ply'}")

    target = bundle.model_path(stage)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(staged / "model.ply", target)
    if (staged / "report.json").is_file():
        shutil.move(str(staged / "report.json"), str(out_dir / "history.json"))


    profile = bundle.profile
    profile.payload["models"] = [m for m in (profile.payload.get("models") or [])
                                if str(m.get("stage")) != stage]
    profile.payload["models"].append({
        "stage": stage,
        "kind": "head",
        "file": f"models/{target.name}",
        "gaussians": ply_vertex_count(target),
        "sha256": sha256_file(target),
    })
    profile.payload["selected"] = stage
    stages = [item for item in (profile.payload.get("stages") or [])
              if str(item.get("name")) != stage]
    stages.append({"name": stage, "dir": f"stages/{out_dir.name}",
                   "from": "init" if stage == "fit" else "fit",
                   "steps": int(iterations) if iterations else None,
                   "resolved": _settings_doc(job, cfg)})
    profile.payload["stages"] = stages
    bundle.save_profile()
    shutil.rmtree(bundle.root / ".staging", ignore_errors=True)
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)
    bundle.freeze_model(stage)
    bundle.write_checksums()
    print(f"[{stage}] → {target}")
    return target
