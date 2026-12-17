"""阶段训练：`fit` / `repair`（`sample` 为非训练阶段，`extend` 随后）。

## 依赖与"填坑式"设计

`fit` 是第一个阶段：avatar 目录不存在时由 fit 自动初始化（不再有独立 init）。
`sample` 依赖同一 avatar 的 `fit`，只做先验采样不训练；`repair` 有 `sample` 时从 `sample` 继续，否则兼容旧包的 `fit`。训练阶段只训一次，训练完即只读。
要改参数就重训（`--force`）或拷贝后重训（`copy --reset-from`），不从别的 avatar 借头层。

```text
fit ──► sample ──► repair ──► (extend)
（sample 不训练；其余每格一个只读模型；hotfix 例外，可有多份）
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
    # fit 是第一个阶段，自动初始化；repair 必须从 fit 顺序开始。
    "fit": (),
    # sample 是非训练阶段，只依赖 fit；repair 若看到 sample 则从它开始。
    "sample": ("fit",),
    "repair": ("fit",),
}


def repair_base_stage(bundle) -> str:
    """repair 的输入头层：有 sample 用它，否则沿用 fit（旧包仍可重训）。"""
    return "sample" if bundle.has_model("sample") else "fit"


def check_stage_ready(bundle, stage: str) -> None:
    """依赖检查：不满足时给出可执行的提示（不触碰 GPU/文件）。"""
    if stage not in STAGE_DEPS:
        raise SystemExit(
            f"[error] 目前只支持 {sorted(STAGE_DEPS)} 阶段，实际 {stage!r}")
    for dep in STAGE_DEPS[stage]:
        if not bundle.has_model(dep):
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


def run_stage(bundle, *, stage: str, dataset_dir: Path, cfg,
              instance: dict | None = None,
              device: str = "cuda", force: bool = False) -> Path:
    """训练一个阶段并登记为只读模型，返回 `models/<stage>/`。

    Args:
        stage: `fit` / `repair`
        dataset_dir: 数据集目录
        cfg: `load_config()` 的结果（会被就地合并实例参数）
        instance: 配方格式的覆盖项（`None` = 只用模板）
        device: 训练设备
        force: 该阶段已存在时删旧重训（否则拒绝）
    """
    from ..pipeline.job import TrainJob, job_args, run_job
    from ..pipeline.stages import apply_stage
    from .bundle import ply_vertex_count, sha256_file
    from .init import fit_structure, run_init

    if stage == "sample":
        raise SystemExit(
            "[error] sample 是非训练阶段，不通过 train 运行；"
            "请运行仓库根的 avatar 脚本 sample 子命令")
    check_stage_ready(bundle, stage)
    # 设备是运行期事实：训练器读 cfg.runtime.device，init 用同一个值。
    cfg.set("runtime.device", str(device))
    # 参数：代码兜底 < 阶段模板 < 实例覆盖（不再读 configs/train.yaml）
    apply_stage(cfg, stage, instance)
    if stage == "fit":
        expected = fit_structure(instance)
        if dict(bundle.profile.structure) != expected:
            raise SystemExit(
                f"[error] {bundle.root} 的 structure 与当前 fit 模板/实例不一致。"
                f"\n        结构只在第一次 fit 初始化时确定；请新建 avatar，"
                f"或用 copy --reset-from fit 后重新训练")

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

    # 起点与结构：fit 自动初始化内部起点，repair 从 fit 来（填坑式）
    if stage == "fit":
        # 形状来自 profile；初始化参数来自 fit 阶段模板
        structure = dict(bundle.profile.structure)
        init_params = dict(cfg.get("train.pipeline.init", {}) or {})
        init_dir = run_init(bundle, dataset_dir=dataset_dir, cfg=cfg,
                            structure=structure, init=init_params,
                            device=device)
        start_ply = init_dir / "model.ply"
    else:
        base_stage = repair_base_stage(bundle)
        base = bundle.model_entry(base_stage)
        start_ply = bundle.root / base["file"]
        structure = dict(bundle.profile.structure)

    # repair：修复图（avatar 内单例）
    repairs_dir: Path | None = None
    if stage == "repair":
        from .repair import ensure_repairs

        repairs_dir = ensure_repairs(bundle, cfg=cfg, dataset_dir=dataset_dir,
                                     base_stage=repair_base_stage(bundle),
                                     force=False)

    # 训练器把"最佳模型"写到 models_dir；这里指到 bundle 内暂存，训完再搬。
    staging = bundle.root / ".staging" / "models"
    staging.mkdir(parents=True, exist_ok=True)
    cfg.set("paths.models_dir", str(staging))

    out_dir = _stage_dir(bundle, stage)
    # 训练 mask / 结构 / 所有超参都从 阶段模板 + 实例(--config) 解析；
    # profile.masks 是训练成功后写入的评测记录，不再作为训练输入。
    job = TrainJob(subject=subject, dataset_dir=dataset_dir, out_dir=out_dir,
                   structure=structure, cfg=cfg,
                   start_ply=start_ply, repairs_dir=repairs_dir,
                   mask=None, device=device, name=stage)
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
    resolved = _settings_doc(job, cfg)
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
                   "from": None if stage == "fit" else repair_base_stage(bundle),
                   "steps": int(resolved["iterations"]),
                   "resolved": resolved})
    profile.payload["stages"] = stages
    # 训练实际使用的 mask 才是评测口径；profile.masks 是结果记录，不是输入源。
    masks = dict(profile.payload.get("masks") or {})
    masks[stage] = dict(resolved["mask"])
    profile.payload["masks"] = masks
    bundle.save_profile()
    shutil.rmtree(bundle.root / ".staging", ignore_errors=True)
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)
    bundle.freeze_model(stage)
    bundle.write_checksums()
    print(f"[{stage}] → {target}")
    return target
