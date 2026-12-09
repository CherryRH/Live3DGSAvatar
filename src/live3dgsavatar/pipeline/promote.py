"""一次训练跑完之后的三件事：打印摘要、写 `report.json`、装进 `models/`。

与 `data.models.promote_model`（真正搬文件的那层）的分工：那里只管拷三个
文件；这里决定"拷哪一份"（best 还是 final）、报告里记什么、产物目录里留什么。

三个训练入口共用这套收尾，保证 `models/<对象>/<版本>/report.json` 的字段
在纯头层和统一模型之间可比 —— 对比实验要读它。
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from live3dgsavatar.pipeline.checkpoints import METRIC_LABELS


@dataclass(frozen=True)
class RunMeta:
    """写进报告、只与"这次训练怎么跑"有关的字段。"""

    subject: str
    work: str
    stage: str
    metric_name: str
    eval_every: int
    patience: int
    min_delta: float
    early_stop_after: int
    ssim_weight: float
    lpips_weight: float
    lpips_from: int

    @classmethod
    def of(cls, settings, *, metric_name: str | None = None) -> "RunMeta":
        """从训练设置取字段；`metric_name` 允许策略层覆盖早停指标。"""
        return cls(
            subject=settings.subject, work=settings.work, stage=settings.stage,
            metric_name=metric_name or "score",
            eval_every=int(settings.eval_every),
            patience=int(settings.patience),
            min_delta=float(settings.min_delta),
            early_stop_after=int(settings.early_stop_after),
            ssim_weight=float(settings.ssim_weight),
            lpips_weight=float(settings.lpips_weight),
            lpips_from=int(settings.lpips_from))


def summarise_run(meta: RunMeta, report, timing: dict) -> None:
    """打印"训练结束 / 最佳验证 / 早停"三行。"""
    print(f"\n训练结束：{report.iterations} 步，{report.seconds:.1f} s，"
          f"{report.iters_per_s:.2f} it/s")
    if report.best_metric is not None:
        best_secs = timing.get("best")
        suffix = f"，累计 {best_secs:.1f}s" if best_secs is not None else ""
        label = METRIC_LABELS.get(meta.metric_name, meta.metric_name)
        unit = " dB" if meta.metric_name in ("psnr", "psnr_surface") else ""
        print(f"  最佳验证 {label} {report.best_metric:.2f}{unit}"
              f"（第 {report.best_iteration} 步{suffix}）")
    if report.stopped_early:
        print(f"  早停   : 连续 {meta.patience} 次验证提升 < {meta.min_delta:g} dB"
              f"（每 {meta.eval_every} 步验证）")


def write_report(*, out_dir: Path, meta: RunMeta, report, val_hook,
                 timing: dict) -> tuple[Path, float | None]:
    """写 `report.json`，返回 `(路径, best 那一步的真实 PSNR)`。"""
    eval_history = [
        {"iteration": int(it),
         **{k: float(v) for k, v in metrics.items()
            if isinstance(v, (int, float, np.integer, np.floating))}}
        for it, metrics in val_hook.history
    ]
    # best_psnr 必须是"best 那一步真实的 PSNR"，不能塞组合分
    best_psnr = None
    best_metric_values: dict = {}
    for it, metrics in val_hook.history:
        if (report.best_iteration is not None
                and int(it) == int(report.best_iteration)):
            best_metric_values = {k: float(v) for k, v in metrics.items()
                                  if isinstance(v, (int, float, np.integer, np.floating))}
            best_psnr = best_metric_values.get(
                "psnr", best_metric_values.get("psnr_surface"))
            break
    path = Path(out_dir) / "report.json"
    path.write_text(json.dumps({
        "subject": meta.subject, "work_name": meta.work, "stage": meta.stage,
        "iterations": report.iterations, "seconds": report.seconds,
        "best_psnr": best_psnr, "best_iteration": report.best_iteration,
        "best_metric": report.best_metric,
        "best_metric_name": meta.metric_name,
        "best_metric_values": best_metric_values,
        "best_saved": bool(report.best_saved),
        "best_seconds": (round(timing["best"], 1)
                         if timing.get("best") is not None else None),
        "checkpoints": timing.get("saves", []),
        "eval_every": meta.eval_every, "patience": meta.patience,
        "min_delta": meta.min_delta, "early_stop_after": meta.early_stop_after,
        "ssim_weight": meta.ssim_weight, "lpips_weight": meta.lpips_weight,
        "lpips_from": meta.lpips_from,
        "eval_history": eval_history,
        "stopped_early": report.stopped_early,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return path, best_psnr


def promote_run(*, out_dir: Path, report_path: Path, target: Path,
                subject: str, name: str, structure_config: Path,
                extra_files=()) -> Path:
    """把 best（没有就用 final）装进 `models/`，并清掉产物目录里的重复副本。

    最终模型只保留在 `models/`；`output/train` 只留 checkpoint 与报告。

    Raises:
        FileExistsError / FileNotFoundError: 由 `promote_model` 抛出
    """
    from live3dgsavatar.data.models import promote_model

    out_dir = Path(out_dir)
    final_ply = out_dir / "model.ply"
    best_ply = out_dir / "model_best.ply"
    src = best_ply if best_ply.is_file() else final_ply
    print(f"  装入来源：{src.name}")
    promote_model(source_ply=src, structure_config=structure_config,
                  report=report_path, target=target)
    side = src.with_suffix(src.suffix + ".follow.npz")
    if side.is_file():
        shutil.copyfile(side, Path(target) / "model.ply.follow.npz")
    torso_side = src.with_suffix(src.suffix + ".torso.npz")
    if torso_side.is_file():
        shutil.copyfile(torso_side, Path(target) / "model.ply.torso.npz")
    # 复合拓扑的模型目录必须带 `static_mesh.npz`，否则载入时面表对不上。
    # （`promote_model` 是三条路线共用的，只管 ply/config/report 三样。）
    for extra in extra_files:
        shutil.copyfile(extra, Path(target) / Path(extra).name)
    print(f"已装入：{target}")
    for duplicate in (final_ply, best_ply):
        if duplicate.is_file():
            duplicate.unlink()
    print(f"  评测：python scripts/render_test.py --subject {subject} --work-name {name} --frame-mode heldout --frames -1")
    return target
