"""训练中段/收尾装配：存档、验证早停、墙钟统计。

三个入口（纯头层、独立躯干层、统一模型）跑的是同一个训练循环，脚本体里
"每 N 步存一份、验证时刷新 best、结束时报告耗时"这一段完全一样，差别只在
**存进 PLY 的是哪套参数**。这里把它收成一处，脚本只调 `build_hooks()`。

产物命名是约定的一部分（`model_XXXXXX.ply` / `model_best.ply`），渲染、评测、
装入都按它找文件，所以只能在这里改。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from live3dgsavatar.training.schedule import EarlyStopping
from live3dgsavatar.training.trainer import (CheckpointHook, LogHook, Trainer,
                                             ValidationHook)

#: 早停判据指标在各阶段的默认值
DEFAULT_METRIC = {"hard_surface": "psnr_surface"}
#: `psnr` 系指标的打印标签
METRIC_LABELS = {"psnr": "PSNR（mask 内）", "psnr_surface": "表面 PSNR",
                 "score": "score"}


def resolve_metric(stage: str, early_metric: str | None) -> str:
    """早停指标：显式值优先，否则按阶段取默认；顺带挡掉不成立的选择。

    指标必须真的会被算出来，否则 `ValidationHook` 永远不 update，跑满预算
    却没有 best 模型。
    """
    metric = early_metric or DEFAULT_METRIC.get(stage, "score")
    if metric == "psnr_surface" and stage != "hard_surface":
        raise SystemExit(
            "[error] --early-metric psnr_surface 只适用于 --stage hard_surface")
    if metric == "score" and stage == "hard_surface":
        raise SystemExit("[error] --early-metric score 只适用于 base 阶段")
    return metric


class CheckpointManager:
    """定期存档 + 验证/早停钩子，并记录训练墙钟。

    Args:
        avatar: 要存盘的高斯模型
        out_dir: 产物目录（`model_XXXXXX.ply` 写在这里）
        stage: 阶段名（决定 best 打印用的指标标签）
        val_source: 验证数据源
        evaluate: `(source) -> dict[str, float]`
        eval_every / patience / min_delta / early_stop_after: 验证与早停节奏
        save_every: 定期存档间隔
        early_metric: 显式指定的早停指标；`None` 按阶段取默认
        last_eval: 验证器写入的"最近一次指标"，best 打印时读它
        log_every: 日志行间隔
    """

    def __init__(self, *, avatar, out_dir: Path, stage: str, val_source,
                 evaluate: Callable, eval_every: int, patience: int,
                 min_delta: float, early_stop_after: int, save_every: int,
                 early_metric: str | None = None,
                 last_eval: dict[str, float] | None = None,
                 log_every: int = 100) -> None:
        self.avatar = avatar
        self.out_dir = Path(out_dir)
        self.stage = stage
        self.metric_name = resolve_metric(stage, early_metric)
        self.last_eval = last_eval if last_eval is not None else {}
        #: 墙钟：`t0` 在 `start()` 里置位，不把数据加载/预处理算进训练时间
        self.timing: dict = {"t0": None, "best": None, "saves": []}

        def save_best(iteration: int, metric: float) -> None:
            self.save_best(iteration, metric)

        self.val_hook = ValidationHook(
            source=val_source, evaluate=evaluate, every=eval_every,
            early_stop=EarlyStopping(patience=patience, min_delta=min_delta),
            metric=self.metric_name,
            on_improve=save_best, start_after=early_stop_after)
        self.hooks: list = [
            LogHook(every=log_every),
            self.val_hook,
            CheckpointHook(save=self.save, every=save_every),
        ]

    # ------------------------------------------------------------ 墙钟 --
    def start(self) -> None:
        self.timing["t0"] = time.perf_counter()

    def elapsed(self) -> float:
        return (0.0 if self.timing["t0"] is None
                else time.perf_counter() - self.timing["t0"])

    # ------------------------------------------------------------ 存档 --
    def save(self, iteration: int) -> None:
        from live3dgsavatar.core.io.ply import save_ply

        path = self.out_dir / f"model_{iteration:06d}.ply"
        save_ply(self.avatar, path)
        secs = self.elapsed()
        self.timing["saves"].append({"iteration": iteration, "file": path.name,
                                     "seconds": round(secs, 1)})
        print(f"  [save] 第 {iteration} 步 {path.name}（累计 {secs:.1f}s）",
              flush=True)

    def save_best(self, iteration: int, metric: float) -> None:
        """验证指标刷新最好成绩时存一份 —— 后训变差也能拿回好的那份。"""
        from live3dgsavatar.core.io.ply import save_ply

        save_ply(self.avatar, self.out_dir / "model_best.ply")
        secs = self.elapsed()
        self.timing["best"] = secs
        if self.metric_name == "score":
            print(f"  [best] 第 {iteration} 步 score {metric:.2f}"
                  f"（PSNR {self.last_eval.get('psnr', float('nan')):.2f}，"
                  f"SSIM {self.last_eval.get('ssim', float('nan')):.4f}，"
                  f"LPIPS {self.last_eval.get('lpips', float('nan')):.4f}）"
                  f" → model_best.ply（累计 {secs:.1f}s）", flush=True)
            return
        label = METRIC_LABELS.get(self.metric_name, self.metric_name)
        print(f"  [best] 第 {iteration} 步 {label} {metric:.2f} dB"
              f" → model_best.ply（累计 {secs:.1f}s）", flush=True)
