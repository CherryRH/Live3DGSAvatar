"""一次训练 = 一个 `TrainJob`。

这是内核的参数与产物入口：`fit` / `repair` 两个阶段都只构造 job，CLI 不再
把参数拼成 argv。当前 `run_job` 内部的编排仍复用 `train_head.run`（入口胶水还没拆完，
B2 会把它换成真正的 `_prepare/_sources/_plan/...`），但**job 这一层的契约已经稳定**：

```python
job = TrainJob(subject=..., dataset_dir=..., out_dir=..., structure=...,
               overrides=TrainOverrides.from_dict(instance), cfg=cfg)
run_job(job)
```

优先级：命令行开关 > `overrides` > `configs/<stage>_template.yaml` > 代码兜底。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["TrainJob", "run_job"]


@dataclass(frozen=True)
class TrainJob:
    """一次纯头训练所需的全部输入。

    Args:
        subject: 对象名（数据目录与提示用）
        dataset_dir: 数据集目录
        out_dir: 训练过程目录（checkpoints/history/日志）
        structure: 结构；`dict` = avatar 表单（profile.structure），`Path` = 旧入口的 yaml
        overrides: 显式覆盖（实例 yaml / CLI / 测试）
        cfg: `load_config()` 的结果（**已合并阶段模板**）
        start_ply: 热启动模型；`None` = 从 UV 绑定初始化
        repairs_dir: 修复图标签目录（`repair` 阶段）
        mask: 显式 mask 口径（`MaskSpec` / dict / kind 字符串）；`None` = 走阶段配置
        mask_dilate: 仅当 `mask` 只给字符串时使用的外扩像素
        device: 训练设备
    """

    subject: str
    dataset_dir: Path
    out_dir: Path
    structure: dict | Path
    overrides: object = None
    cfg: object = None
    start_ply: Path | None = None
    repairs_dir: Path | None = None
    mask: object = None
    mask_dilate: int | None = None
    device: str = "cuda"
    name: str = "head"
    freeze_xyz: bool | None = None
    freeze_rotation: bool | None = None
    angle_weight: float = 0.0
    flags: dict = field(default_factory=dict)

    def structure_path(self) -> Path:
        """把结构落成 yaml（`train_head` 需要文件路径）。

        `dict` 会写到 `stages/_structure/<stage>.yaml`（派生文件，不是契约；
        放在产物目录外，因为训练会重建产物目录）。
        """
        if isinstance(self.structure, Path):
            return self.structure
        import yaml

        # 放在产物目录**外面**：`train_head` 会清空/重建 `out_dir`，把结构放进去
        # 会被当成"要删除的配置"直接拒绝。
        path = Path(self.out_dir).parent / "_structure" / (
            Path(self.out_dir).name + ".yaml")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump({"model": dict(self.structure)},
                                       sort_keys=False), encoding="utf-8")
        return path


def job_context(job: TrainJob):
    """把 job 装配成 `TrainContext`（`build_settings` 的输入，无 argparse）。"""
    from .context import TrainContext
    from .settings import TrainOverrides

    ctx = TrainContext(
        subject=job.subject,
        data_dir=str(job.dataset_dir),
        work_name=job.name,
        output_dir=str(job.out_dir),
        model_config=job.structure_path(),
        init_ply=job.start_ply,
        repair_dir=job.repairs_dir,
        freeze_xyz=None if job.freeze_xyz is None else bool(job.freeze_xyz),
        freeze_rotation=(None if job.freeze_rotation is None
                         else bool(job.freeze_rotation)),
        angle_weight=float(job.angle_weight),
    )
    for key, value in (job.flags or {}).items():
        setattr(ctx, key, value)
    if job.mask is not None:
        mask = job.mask
        if hasattr(mask, "kind"):
            ctx.mask = str(mask.kind)
            ctx.mask_dilate = int(mask.dilate)
        elif isinstance(mask, dict):
            ctx.mask = str(mask.get("kind", "surface"))
            if mask.get("dilate") is not None:
                ctx.mask_dilate = int(mask["dilate"])
        else:
            ctx.mask = str(mask)
        if job.mask_dilate is not None:
            ctx.mask_dilate = int(job.mask_dilate)
    overrides = job.overrides
    if overrides is None:
        overrides = TrainOverrides()
    elif isinstance(overrides, dict):
        overrides = TrainOverrides.from_dict(overrides)
    overrides.apply_to(ctx)
    return ctx


#: 兼容别名（旧调用点还在用 `job_args`）。
job_args = job_context


def run_job(job: TrainJob) -> int:
    """执行一个 job：`Settings` 直接由 job 解析，不经过任何 CLI。"""
    from ..pipeline import train_head
    from .settings import build_settings

    ctx = job_context(job)
    settings = build_settings(ctx, job.cfg)
    return train_head.run_settings(settings, ctx, job.cfg)
