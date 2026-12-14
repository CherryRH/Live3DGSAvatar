"""生长路线的训练设置。

和统一模型的分工：这里**不做**归属渲染、不做配额加密、不做区域配额 —— 那些
都是"一个集合里混着两类高斯、要靠渲染反推谁是谁"带来的复杂度。生长模型的
两类行从构造上就是分开的（`binding_detached`），所以策略只剩三个开关：

1. 头部几何冻不冻（默认冻：头已经收敛，冻了它才不会再往躯干上长拉丝）；
2. 生出来的躯干能不能动（能动，但有一根"锚"限制漂移半径）；
3. 出生的几何参数（环间距、采样间距、轮廓内缩）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from live3dgsavatar.pipeline.settings import TrainSettings, build_settings

#: 生长路线在配置里的位置
GROWTH_KEY = "train.pipeline.growth"


@dataclass(frozen=True)
class HeadResidualSettings:
    """E6：冻结原头层，在颈根/头顶追加头绑定残差行。"""

    enabled: bool = False
    neck_mm: float = 40.0
    top_quantile: float = 0.75
    back_quantile: float = 0.5
    max_abs_x_mm: float = 0.0
    max_rows: int = 8000
    scale_factor: float = 0.5
    opacity_factor: float = 0.7
    jitter: float = 0.8
    #: E6 显式开启新视角 spill（默认关；--nv-* 只配置权重）
    novel_view: bool = False
    #: E6 残差行的尺度硬上限（毫米；0=不限）
    scale_cap_mm: float = 0.0
    normal_cap_mm: float = 0.0
    #: E6 出生时继承父行基的比例（0=不继承，1=原样复制）
    basis_gain: float = 1.0
    #: E6 残差基能量权重与起始步
    energy: float = 0.0
    energy_start: int = 0
    scale_energy: float = 0.0
    scale_energy_mm: float = 6.0
    #: E6 外侧（肩部）追加小残差行：只 split 已有外侧残差行，不改父行选择
    outer_densify: bool = False
    outer_min_x_mm: float = 80.0
    outer_children: int = 3
    outer_scale: float = 0.25
    outer_opacity: float = 0.7
    outer_jitter: float = 0.6
    outer_max_rows: int = 4000
    #: E13：独立肩部组（不从父行 split；共享一个颈根刚体参考系）
    shoulder: bool = False
    shoulder_opacity: float = 0.7
    shoulder_local: bool = False
    #: E16：从参考帧躯干前景/轮廓自适应补种子（独立 root-follow 小行）
    shoulder_adaptive: bool = False
    shoulder_stride: int = 6
    shoulder_max_rows: int = 6000
    #: E18：独立 torso 小 MLP（root 组局部低频变形）
    torso_mlp: bool = False
    torso_hidden: int = 32
    torso_lr: float = 1e-3
    torso_pose: bool = False
    torso_input: str = "full"   # full | pose | blend
    torso_depth: int = 1
    torso_scale: bool = False
    torso_rotation_basis: bool = False
    torso_color_basis: bool = False
    #: E26：出生时对 root 组边缘行做局部 densify + 局部引力平滑
    shoulder_densify: bool = False
    shoulder_densify_count: int = 2000
    shoulder_gravity: float = 0.0
    shoulder_gravity_iters: int = 2


@dataclass(frozen=True)
class GrowthSettings:
    """一次生长训练的输入。"""

    train: TrainSettings
    #: 出生参数
    ring_step_mm: float = 8.0
    ring_spacing_mm: float = 10.0
    ring_margin_mm: float = 4.0
    max_rings: int = 64
    #: 生出来的高斯的初始不透明度（logit 之前的概率）
    birth_opacity: float = 0.7
    #: 头部（绑定行）是否整块冻结（几何 + 颜色 + 不透明度）。
    #: 头已经收敛，再训只会漂：实测「只冻几何」会掉 0.3 dB。
    freeze_head: bool = True
    #: 生出来的行允许漂移的半径（米）；0 = 不限制
    anchor_mm: float = 10.0
    #: 计算"GT 轮廓/颜色"用多少帧取中位
    ref_frames: int = 8
    #: 尺度上限（毫米，切向 / 法向；0 = 不限制）
    cap_tangent_mm: float = 0.0
    cap_normal_mm: float = 0.0
    #: 尺度上限作用在谁身上：all / neck（头层颈部 + 生出来的行）/ born
    cap_scope: str = "neck"
    #: E6：头绑定残差行（不追加 detached 自由行）
    head_residual: HeadResidualSettings = HeadResidualSettings()


def build_growth_settings(args, cfg) -> GrowthSettings:
    cfg.set("train.family", "growth")
    mask = dict(cfg.get("train.pipeline.mask", {}) or {})
    mask.setdefault("kind", "full")
    cfg.set("train.pipeline.mask", mask)
    train = build_settings(args, cfg)
    cfg.set("work_name", train.work)
    block = cfg.get(GROWTH_KEY, {}) or {}
    res_block = block.get("head_residual", {}) or {}
    head_residual = HeadResidualSettings(
        enabled=bool(getattr(args, "head_residual", False)
                     or res_block.get("enabled", False)),
        neck_mm=float(getattr(args, "residual_neck_mm", None)
                      if getattr(args, "residual_neck_mm", None) is not None
                      else res_block.get("neck_mm", 40.0)),
        top_quantile=float(getattr(args, "residual_top_quantile", None)
                           if getattr(args, "residual_top_quantile", None) is not None
                           else res_block.get("top_quantile", 0.75)),
        back_quantile=float(getattr(args, "residual_back_quantile", None)
                            if getattr(args, "residual_back_quantile", None) is not None
                            else res_block.get("back_quantile", 0.5)),
        max_abs_x_mm=float(getattr(args, "residual_max_abs_x_mm", None)
                           if getattr(args, "residual_max_abs_x_mm", None) is not None
                           else res_block.get("max_abs_x_mm", 0.0)),
        max_rows=int(getattr(args, "residual_rows", None)
                     if getattr(args, "residual_rows", None) is not None
                     else res_block.get("max_rows", 8000)),
        scale_factor=float(getattr(args, "residual_scale", None)
                           if getattr(args, "residual_scale", None) is not None
                           else res_block.get("scale_factor", 0.5)),
        opacity_factor=float(getattr(args, "residual_opacity", None)
                             if getattr(args, "residual_opacity", None) is not None
                             else res_block.get("opacity_factor", 0.7)),
        jitter=float(getattr(args, "residual_jitter", None)
                     if getattr(args, "residual_jitter", None) is not None
                     else res_block.get("jitter", 0.8)),
        novel_view=bool(getattr(args, "residual_novel_view", False)
                        or res_block.get("novel_view", False)),
        scale_cap_mm=float(getattr(args, "residual_scale_cap_mm", None)
                           if getattr(args, "residual_scale_cap_mm", None) is not None
                           else res_block.get("scale_cap_mm", 0.0)),
        normal_cap_mm=float(getattr(args, "residual_normal_cap_mm", None)
                            if getattr(args, "residual_normal_cap_mm", None) is not None
                            else res_block.get("normal_cap_mm", 0.0)),
        basis_gain=float(getattr(args, "residual_basis_gain", None)
                         if getattr(args, "residual_basis_gain", None) is not None
                         else res_block.get("basis_gain", 1.0)),
        energy=float(getattr(args, "residual_energy", None)
                     if getattr(args, "residual_energy", None) is not None
                     else res_block.get("energy", 0.0)),
        energy_start=int(getattr(args, "residual_energy_start", None)
                         if getattr(args, "residual_energy_start", None) is not None
                         else res_block.get("energy_start", 0)),
        scale_energy=float(getattr(args, "residual_scale_energy", None)
                            if getattr(args, "residual_scale_energy", None) is not None
                            else res_block.get("scale_energy", 0.0)),
        scale_energy_mm=float(getattr(args, "residual_scale_energy_mm", None)
                               if getattr(args, "residual_scale_energy_mm", None) is not None
                               else res_block.get("scale_energy_mm", 6.0)),
        outer_densify=bool(getattr(args, "residual_outer_densify", False)
                           or res_block.get("outer_densify", False)),
        outer_min_x_mm=float(getattr(args, "residual_outer_min_x_mm", None)
                             if getattr(args, "residual_outer_min_x_mm", None) is not None
                             else res_block.get("outer_min_x_mm", 80.0)),
        outer_children=int(getattr(args, "residual_outer_children", None)
                           if getattr(args, "residual_outer_children", None) is not None
                           else res_block.get("outer_children", 3)),
        outer_scale=float(getattr(args, "residual_outer_scale", None)
                          if getattr(args, "residual_outer_scale", None) is not None
                          else res_block.get("outer_scale", 0.25)),
        outer_opacity=float(getattr(args, "residual_outer_opacity", None)
                            if getattr(args, "residual_outer_opacity", None) is not None
                            else res_block.get("outer_opacity", 0.7)),
        outer_jitter=float(getattr(args, "residual_outer_jitter", None)
                           if getattr(args, "residual_outer_jitter", None) is not None
                           else res_block.get("outer_jitter", 0.6)),
        outer_max_rows=int(getattr(args, "residual_outer_max_rows", None)
                           if getattr(args, "residual_outer_max_rows", None) is not None
                           else res_block.get("outer_max_rows", 4000)),
        shoulder=bool(getattr(args, "residual_shoulder", False)
                      or res_block.get("shoulder", False)),
        shoulder_opacity=float(getattr(args, "residual_shoulder_opacity", None)
                               if getattr(args, "residual_shoulder_opacity", None) is not None
                               else res_block.get("shoulder_opacity", 0.7)),
        shoulder_local=bool(getattr(args, "residual_shoulder_local", False)
                            or res_block.get("shoulder_local", False)),
        shoulder_adaptive=bool(getattr(args, "residual_shoulder_adaptive", False)
                               or res_block.get("shoulder_adaptive", False)),
        shoulder_stride=int(getattr(args, "residual_shoulder_stride", None)
                            if getattr(args, "residual_shoulder_stride", None) is not None
                            else res_block.get("shoulder_stride", 6)),
        shoulder_max_rows=int(getattr(args, "residual_shoulder_max_rows", None)
                              if getattr(args, "residual_shoulder_max_rows", None) is not None
                              else res_block.get("shoulder_max_rows", 6000)),
        torso_mlp=bool(getattr(args, "residual_torso_mlp", False)
                       or res_block.get("torso_mlp", False)),
        torso_hidden=int(getattr(args, "residual_torso_hidden", None)
                         if getattr(args, "residual_torso_hidden", None) is not None
                         else res_block.get("torso_hidden", 32)),
        torso_lr=float(getattr(args, "residual_torso_lr", None)
                       if getattr(args, "residual_torso_lr", None) is not None
                       else res_block.get("torso_lr", 1e-3)),
        torso_pose=bool(getattr(args, "residual_torso_pose", False)
                        or res_block.get("torso_pose", False)),
        torso_input=str(getattr(args, "residual_torso_input", None)
                        if getattr(args, "residual_torso_input", None) is not None
                        else res_block.get("torso_input", "full")),
        torso_depth=int(getattr(args, "residual_torso_depth", None)
                        if getattr(args, "residual_torso_depth", None) is not None
                        else res_block.get("torso_depth", 1)),
        torso_scale=bool(getattr(args, "residual_torso_scale", False)
                         or res_block.get("torso_scale", False)),
        torso_rotation_basis=bool(getattr(args, "residual_torso_rotation_basis", False)
                                  or res_block.get("torso_rotation_basis", False)),
        torso_color_basis=bool(getattr(args, "residual_torso_color_basis", False)
                               or res_block.get("torso_color_basis", False)),
        shoulder_densify=bool(getattr(args, "residual_shoulder_densify", False)
                              or res_block.get("shoulder_densify", False)),
        shoulder_densify_count=int(getattr(args, "residual_shoulder_densify_count", None)
                                   if getattr(args, "residual_shoulder_densify_count", None) is not None
                                   else res_block.get("shoulder_densify_count", 2000)),
        shoulder_gravity=float(getattr(args, "residual_shoulder_gravity", None)
                               if getattr(args, "residual_shoulder_gravity", None) is not None
                               else res_block.get("shoulder_gravity", 0.0)),
        shoulder_gravity_iters=int(getattr(args, "residual_shoulder_gravity_iters", None)
                                   if getattr(args, "residual_shoulder_gravity_iters", None) is not None
                                   else res_block.get("shoulder_gravity_iters", 2)),
    )
    return GrowthSettings(
        train=train,
        ring_step_mm=float(getattr(args, "ring_step_mm", None)
                           or block.get("ring_step_mm", 8.0)),
        ring_spacing_mm=float(getattr(args, "ring_spacing_mm", None)
                              or block.get("ring_spacing_mm", 10.0)),
        ring_margin_mm=float(getattr(args, "ring_margin_mm", None)
                             or block.get("ring_margin_mm", 4.0)),
        max_rings=int(getattr(args, "max_rings", None)
                      or block.get("max_rings", 64)),
        birth_opacity=float(getattr(args, "birth_opacity", None)
                            or block.get("birth_opacity", 0.7)),
        freeze_head=not bool(getattr(args, "free_head", False)),
        anchor_mm=float(getattr(args, "anchor_mm", None)
                        if getattr(args, "anchor_mm", None) is not None
                        else block.get("anchor_mm", 10.0)),
        ref_frames=int(block.get("ref_frames", 8)),
        cap_tangent_mm=float(getattr(args, "scale_cap_mm", None)
                             if getattr(args, "scale_cap_mm", None) is not None
                             else block.get("scale_cap_mm", 0.0)),
        cap_normal_mm=float(getattr(args, "scale_cap_normal_mm", None)
                            if getattr(args, "scale_cap_normal_mm", None) is not None
                            else block.get("scale_cap_normal_mm", 0.0)),
        cap_scope=str(getattr(args, "scale_cap_scope", None)
                      or block.get("scale_cap_scope", "neck")),
        head_residual=head_residual,
    )


def model_dir(train: TrainSettings) -> Path:
    return Path(train.models_dir) / train.subject / train.work
