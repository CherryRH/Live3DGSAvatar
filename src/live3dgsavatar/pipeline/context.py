"""训练上下文：一次纯头训练的全部显式输入（**没有 argparse**）。

`TrainJob` 构造它，`build_settings` 用 `getattr` 读取；缺省 `None`/`False`
表示"未指定"。参数优先级仍是：命令行开关 > 覆盖 > 阶段模板 > 代码兜底。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainContext:
    subject: object = None
    #: 显式数据集目录（TrainJob.dataset_dir）；None = 按 subject 从 paths.data_root 推。
    data_dir: object = None
    recipe: object = None
    work_name: object = None
    iterations: object = None
    batch_size: object = None
    blend_start: object = None
    mask_weight: object = None
    ssim_weight: object = None
    no_lpips: bool = False
    lpips_weight: object = None
    lpips_from: object = None
    random_bg: bool = False
    train_split: object = None
    test_ratio: object = None
    eval_every: object = None
    save_every: object = None
    patience: object = None
    min_delta: object = None
    prefetch_workers: object = None
    early_metric: object = None
    eval_frames: object = None
    early_stop_after: object = None
    seed: int = 0
    model_config: object = None
    xyz_lr: object = None
    alpha_weight: object = None
    repair_dir: object = None
    repair_schedule: object = None
    repair_final_weight: object = None
    repair_per_batch: object = None
    repair_alpha_weight: object = None
    mask: object = None
    mask_dilate: object = None
    mask_out: object = None
    territory: object = None
    territory_dilate: object = None
    scale_cap_mm: object = None
    scale_cap_normal_mm: object = None
    angle_weight: float = 0.0
    #: None = 未指定（走 YAML）；不要写 bool 默认，否则会覆盖配置。
    freeze_xyz: object = None
    freeze_rotation: object = None
    densify: bool = False
    densify_every: object = None
    densify_count: object = None
    densify_max: object = None
    densify_prune_opacity: object = None
    densify_split_mode: object = None
    densify_split_jitter: object = None
    init_ply: object = None
    lr_scale: object = None
    force: bool = False
    nv_every: object = None
    nv_hole_weight: object = None
    nv_spill_weight: object = None
    nv_spill_margin: object = None
    nv_alpha_min: object = None
    nv_alpha_max: object = None
    nv_min_px: object = None
    nv_frames: object = None
    nv_yaws: object = None
    no_spill: bool = False
    output_dir: object = None
    promote_name: object = None
    dry_run: bool = False

    def to_dict(self) -> dict:
        return {k: v for k, v in vars(self).items()}
