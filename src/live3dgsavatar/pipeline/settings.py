"""训练参数解析：**唯一**的"调用方覆盖 > 阶段模板 > YAML > 兜底"落点。

为什么单独一层
--------------
已删除的旧入口 `scripts/train.py` 原来是 1900 行、近百个扁平 flag，每个参数都写一遍
`args.X if args.X is not None else cfg.get("train.pipeline.X", default)`。
于是同一个默认值会散落在：YAML、脚本、三个 `.sh` 入口、文档里，
改一处不生效，也没法在测试里断言"解析出来的到底是什么"。

现在：

- `settings.TrainSettings` 是**唯一**的解析结果（frozen dataclass）；
- 默认值只出现在两处：`configs/*.yaml`（首选）与本文件里带注释的兜底；
- `pipeline/train_head.py` 只做编排，不再自己读 `cfg`；
- 单元测试可以直接喂一个假 Namespace + 假 Config 断言结果。

命令行 flag 只保留"实验时真要临时改"的项；其余一律走配置。
"""

from __future__ import annotations

from typing import Any, Mapping

import shutil
from dataclasses import dataclass
from pathlib import Path

from ..data.masks import MaskSpec
from ..training.plans import ALL_GROUPS, GroupPlan, ParameterPlan

__all__ = ["TrainSettings", "build_settings",
           "resolve_structure_config", "snapshot_structure_config",
           "apply_recipe"]

#: 仓库根（`src/live3dgsavatar/pipeline/settings.py` 上溯 3 层）
REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_structure_config(models_dir: Path, subject: str, work: str,
                             *, explicit: Path | None = None,
                             repo_default: Path | None = None) -> Path:
    """决定训练用哪个"模型结构"配置。

    训练**新模型**时 `<models_dir>/<subject>/<work>/config.yaml` 通常还不存在，
    所以这里按优先级回退：

    1. `--model-config` 显式给出
    2. `<models_dir>/<subject>/<work>/config.yaml`（续训/复现已有模型）
    3. `<models_dir>/<subject>/*/config.yaml`（同对象下任一版本的结构）
    4. 仓库模板 `configs/fit_template.yaml`（`structure` 块）

    Raises:
        FileNotFoundError: 以上都没有 —— 明确报错，而不是让人以为"数据没选对"
    """
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"--model-config 不存在：{path}")
        return path

    direct = Path(models_dir) / subject / work / "config.yaml"
    if direct.is_file():
        return direct

    # ⚠️ 跳过**合并模型的 work**（目录里有 `static_mesh.npz`）：它的结构是为
    # "复合拓扑 + 两层高斯"算出来的（tex 会很大），拿它当新模型的结构会得到
    # 一个小了三倍的 UV 间距、完全不同的初始化（真实踩过：tex 456 的头模型）。
    for candidate in sorted((Path(models_dir) / subject).glob("*/config.yaml")):
        if (candidate.parent / "static_mesh.npz").is_file():
            continue
        return candidate

    if repo_default is not None and Path(repo_default).is_file():
        return Path(repo_default)

    raise FileNotFoundError(
        f"找不到可用的模型结构配置：试过 {direct}、"
        f"{(Path(models_dir) / subject)}/*/config.yaml"
        f"{(', ' + str(repo_default)) if repo_default else ''}。\n"
        "训练新模型时请给一个结构配置（可用 --model-config 指定）。")


def snapshot_structure_config(model_cfg: Path, out_dir: Path) -> Path:
    """把结构配置复制进产物目录，返回快照路径。

    训练期间 `models/<subject>/<version>/` 可能被清理（重训前删旧模型），
    结束时再回头 copy 源文件就会 FileNotFoundError。开训前先留一份。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "config.yaml"
    shutil.copyfile(model_cfg, target)
    return target


@dataclass(frozen=True)
class AvatarDensifySettings:
    """avatar 的可选加密参数（`--densify`）。

    来源：阶段模板的 `densify` 块（由 `apply_recipe` 落到
    `train.pipeline.densify`），调用方逐项覆盖。以前这组值只在 shell 里
    展开成 CLI；直接构造 `TrainJob` 并打开 densify 会拿到代码里的另一套
    字面量 —— 这里收成一份。
    """

    enabled: bool = False
    every: int = 300
    count: int = 500
    max_gaussians: int = 0          # 0 = 初始高斯数的 2 倍
    prune_opacity: float = 0.01
    split_jitter: float = 0.8
    split_mode: str = "copy"
    split_scale: float = 0.7
    split_pattern: str = "random"
    split_hole_weight: float = 0.0
    max_offset: float = 0.08


@dataclass(frozen=True)
class TrainSettings:
    """一次训练的全部解析结果（不可变）。

    字段名与训练编排里的局部变量一一对应，**不再有第二处默认值**。
    """

    # ---- 对象与路径 ----
    subject: str
    work: str
    data_dir: Path
    out_dir: Path
    models_dir: Path
    target_name: str
    model_cfg: Path
    init_path: Path | None
    mask: MaskSpec
    outside_alpha: float

    # ---- 阶段与步数 ----
    iterations: int
    batch_size: int
    blend_start: int
    #: 硬 front-only：前向把背向相机的绑定面高斯 opacity 置 0 并切断背面梯度。
    update_front_only: bool
    #: 软 front-only：前向/梯度按法线与视线夹角平滑衰减，前面垂直=1，反向=0。
    soft_front_only: bool
    #: 位置类学习率的尺度（`ParameterPlan` 用它归一化到场景尺寸）。
    scene_extent: float
    #: 合并/初始化后的 UV 容量（avatar 的 `merge_tex`）；`None` = 用模型结构里的值。
    merge_tex: int | None
    #: avatar 的可选加密；`enabled` 由 `--densify` 决定。
    densify: AvatarDensifySettings
    #: 训练/监控/评测的划分方式：``all``（全部帧训练，默认）或 ``tail``（旧口径）。
    split_mode: str
    #: ``split_mode=all`` 时监控集（只用于选 checkpoint）的帧数。
    monitor_frames: int
    #: ``split_mode=tail`` / ``--frame-mode heldout`` 用的末尾留出比例（旧口径）。
    test_ratio: float
    eval_every: int
    eval_frames: int | None
    save_every: int
    patience: int
    min_delta: float
    workers: int
    lr_scale: float
    seed: int
    early_stop_after: int
    early_metric: str | None

    # ---- 损失权重 ----
    mask_weight: float
    l1_weight: float
    ssim_weight: float
    lpips_weight: float
    lpips_from: int
    alpha_weight: float
    repair_schedule: str
    repair_final_weight: float
    repair_per_batch: int | None
    repair_alpha_weight: float

    # ---- 参数冻结 / 尺度上限 ----
    #: 不进入优化器的参数组；按 `ParameterPlan` 的组名，顺序固定。
    frozen_groups: tuple[str, ...]
    #: 已按 scene_extent / xyz_lr(CLI) / lr_scale / freeze 解析完成的参数计划。
    parameter_plan: ParameterPlan
    #: 尺度硬上限（切向 / 法向，毫米）；0 = 不限制。
    scale_cap_mm: float
    scale_cap_normal_mm: float
    #: 局部偏移硬边界（法向 / 切向，毫米）；0 = 不限制。
    offset_cap_normal_mm: float
    offset_cap_tangent_mm: float

    #: 尺度硬下限（切向 / 法向，毫米）；0 = 不限制。
    scale_min_mm: float = 0.0
    scale_min_normal_mm: float = 0.0
    #: opacity 硬下限（sigmoid 后的概率）；0 = 不限制。
    opacity_min: float = 0.0

    #: xyz 学习率覆盖；`None` = 沿用 `ParameterPlan` 的默认计划。
    xyz_lr: float | None = None

    # ---- 新视角监督 ----
    nv_enabled: bool = False
    nv_every: int = 0
    nv_hole: float = 0.0
    nv_spill: float = 0.0
    nv_margin: int = 12
    nv_alpha_min: float = 0.05
    nv_alpha_max: float = 0.6
    nv_min_px: int = 16
    nv_frames: int = 80
    nv_yaws: tuple[float, ...] = ()

    # ---- 数据与产物 ----
    max_frames: int | None = None
    train_split: str = "train"
    random_bg: bool = False
    output_dir_explicit: bool = False

    # ---- 选模 ----
    sel_ssim: float = 50.0
    sel_lpips: float = 50.0
    sel_frames: int = 240

    # ---- 其它开关 ----
    force: bool = False
    dry_run: bool = False
    #: repair 伪GT来源/运动语义；训练前已由 `resolve_repair_source` 校验。
    repair_source: str = "syncfix"
    repair_external_dir: str | None = None
    repair_motion: str = "head"


class TrainOverrides:
    """一次训练的**显式覆盖**集合（缺省/None = 未指定）。

    这是内核的参数入口：实例 yaml、CLI、测试都转成它，再由 `build_settings`
    解析。优先级：命令行开关 > 覆盖 > 阶段模板 > 代码兜底。
    """

    __slots__ = ("_values",)

    def __init__(self, values=None) -> None:
        self._values = {k: v for k, v in (values or {}).items() if v is not None}

    def get(self, name: str, default=None):
        value = self._values.get(name)
        return default if value is None else value

    def __contains__(self, name: str) -> bool:
        return name in self._values

    def __repr__(self) -> str:
        return f"TrainOverrides({sorted(self._values)})"

    @classmethod
    def from_dict(cls, values=None) -> "TrainOverrides":
        return cls(values)

    def apply_to(self, namespace) -> None:
        """把覆盖值写进 argparse Namespace（`build_settings` 的输入形状）。"""
        for name, value in self._values.items():
            setattr(namespace, name, value)


def _pick(args, name: str, cfg, key: str, default, cast):
    """命令行/覆盖 > 配置 > 兜底。**唯一**的取值函数。

    `args` 是 argparse Namespace（旧入口）或 `run_job` 合成的 Namespace
    （节点内核），覆盖值在进入 `build_settings` 前已写进属性。
    """
    value = getattr(args, name, None)
    if value is None:
        value = cfg.get(key, default)
    return cast(value)




def resolve_repair_source(cfg) -> tuple[str, Path | None]:
    """伪GT来源：`("syncfix", None)` 或 `("external", 绝对目录)`。"""
    block = dict(cfg.get("train.pipeline.repair", {}) or {})
    source = str(block.get("source", "syncfix"))
    if source == "syncfix":
        return "syncfix", None
    if source != "external":
        raise SystemExit(
            f"[error] supervision.repair.source 只能是 syncfix/external，"
            f"实际 {source!r}")
    raw = block.get("external_dir")
    if raw is None or str(raw).strip() == "":
        raise SystemExit(
            "[error] supervision.repair.source=external 时必须给 "
            "supervision.repair.external_dir")
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return "external", path


def resolve_repair_motion(cfg) -> str:
    """伪GT帧的运动语义：head = 转网格头；orbit = 转相机。"""
    block = dict(cfg.get("train.pipeline.repair", {}) or {})
    motion = str(block.get("motion", "head"))
    if motion not in ("head", "orbit"):
        raise SystemExit(
            f"[error] supervision.repair.motion 只能是 head/orbit，"
            f"实际 {motion!r}")
    return motion


#: 新配方（training / supervision / regularization）的叶子 → 内部 cfg 路径。
#: 内部路径保留旧名，避免把参数重组扩散到所有消费者（评测/修复图/UI 仍读
#: `train.pipeline.*`）。**对外可写的键只有这里和 `_RECIPE_BLOCKS` 登记的键**。
_RECIPE_TO_CFG = {
    # ---- training ----
    "training.loop.iterations": "train.pipeline.iterations",
    "training.loop.batch_size": "train.pipeline.batch_size",
    "training.loop.eval_every": "train.pipeline.eval_every",
    "training.loop.eval_frames": "train.pipeline.eval_frames",
    "training.loop.save_every": "train.pipeline.save_every",
    "training.loop.patience": "train.pipeline.patience",
    "training.loop.min_delta": "train.pipeline.min_delta",
    "training.loop.prefetch_workers": "train.pipeline.prefetch_workers",
    "training.loop.max_frames": "train.pipeline.max_frames",
    "training.optimization.scene_extent": "train.pipeline.scene_extent",
    "training.optimization.lr_scale": "train.pipeline.lr_scale",
    "training.optimization.blend_start": "train.pipeline.blend_start",
    "training.optimization.update_front_only": "train.pipeline.update_front_only",
    "training.optimization.soft_front_only": "train.pipeline.soft_front_only",
    "training.optimization.lr.xyz.start": "train.pipeline.lr.xyz.start",
    "training.optimization.lr.xyz.final": "train.pipeline.lr.xyz.final",
    "training.optimization.lr.xyz.steps": "train.pipeline.lr.xyz.steps",
    "training.optimization.lr.xyz_b.start": "train.pipeline.lr.xyz_b.start",
    "training.optimization.lr.xyz_b.final": "train.pipeline.lr.xyz_b.final",
    "training.optimization.lr.xyz_b.steps": "train.pipeline.lr.xyz_b.steps",
    "training.optimization.lr.rotation.start": "train.pipeline.lr.rotation.start",
    "training.optimization.lr.rotation_b.start": "train.pipeline.lr.rotation_b.start",
    "training.optimization.lr.scaling.start": "train.pipeline.lr.scaling.start",
    "training.optimization.lr.opacity.start": "train.pipeline.lr.opacity.start",
    "training.optimization.lr.f_dc.start": "train.pipeline.lr.f_dc.start",
    "training.optimization.lr.f_dc_b.start": "train.pipeline.lr.f_dc_b.start",
    "training.optimization.lr.weight_module.start": "train.pipeline.lr.weight_module.start",
    "training.split.mode": "train.pipeline.split.mode",
    "training.split.monitor_frames": "train.pipeline.split.monitor_frames",
    "training.split.test_ratio": "train.pipeline.test_ratio",
    "training.merge_tex": "train.pipeline.merge_tex",
    # ---- supervision ----
    "supervision.photometric.l1": "train.pipeline.l1",
    "supervision.photometric.ssim": "train.pipeline.ssim_weight",
    "supervision.photometric.lpips": "train.pipeline.lpips_weight",
    "supervision.photometric.lpips_from": "train.pipeline.lpips_from",
    "supervision.photometric.mask_weight": "train.pipeline.mask_weight",
    "supervision.alpha.weight": "train.pipeline.alpha_weight",
    # mask 外的 alpha 权重仍存在旧 mask 块里（MaskSpec 也读它）。
    "supervision.alpha.outside": "train.pipeline.mask.outside_alpha",
    # ---- regularization（公共几何图 + 各参数域）----
    "regularization.shared.loss_start": "train.pipeline.geometry.start",
    "regularization.shared.neighbors": "train.pipeline.geometry.neighbors",
    "regularization.shared.skin_offset_mm": "train.pipeline.geometry.skin_offset_mm",
    "regularization.shared.visibility_frames": "train.pipeline.geometry.visibility_frames",
    "regularization.shared.color_sigma": "train.pipeline.geometry.color_sigma",
    "regularization.position.loss.smooth": "train.pipeline.geometry.offset_smooth",
    "regularization.position.loss.smooth_normal": "train.pipeline.geometry.offset_smooth_normal",
    "regularization.position.loss.smooth_tangent": "train.pipeline.geometry.offset_smooth_tangent",
    "regularization.position.loss.basis_smooth": "train.pipeline.geometry.basis_offset_smooth",
    "regularization.position.constraint.normal_mm": "train.pipeline.offset_cap_normal_mm",
    "regularization.position.constraint.tangent_mm": "train.pipeline.offset_cap_tangent_mm",
    "regularization.rotation.loss.normal_smooth": "train.pipeline.geometry.normal_smooth",
    "regularization.rotation.loss.normal_align": "train.pipeline.geometry.normal_align",
    "regularization.rotation.loss.basis_smooth": "train.pipeline.geometry.basis_rotation_smooth",
    "regularization.scale.loss.smooth": "train.pipeline.geometry.scale_smooth",
    "regularization.scale.loss.soft": "train.pipeline.geometry.scale_soft",
    "regularization.scale.loss.soft_mm": "train.pipeline.geometry.scale_soft_mm",
    "regularization.scale.constraint.tangent_mm": "train.pipeline.scale_cap_mm",
    "regularization.scale.constraint.normal_mm": "train.pipeline.scale_cap_normal_mm",
    "regularization.scale.constraint.min_tangent_mm": "train.pipeline.scale_min_mm",
    "regularization.scale.constraint.min_normal_mm": "train.pipeline.scale_min_normal_mm",
    "regularization.color.loss.smooth": "train.pipeline.geometry.color_smooth",
    "regularization.color.loss.unseen": "train.pipeline.geometry.unseen_color",
    "regularization.shared.diffusion.every": "train.pipeline.geometry.uv_diffuse_every",
    "regularization.shared.diffusion.steps": "train.pipeline.geometry.uv_diffuse_steps",
    "regularization.shared.diffusion.start": "train.pipeline.geometry.uv_diffuse_start",
    "regularization.position.post_step.diffuse": "train.pipeline.geometry.uv_diffuse_position",
    "regularization.scale.post_step.diffuse": "train.pipeline.geometry.uv_diffuse_scale",
    "regularization.opacity.post_step.diffuse": "train.pipeline.geometry.uv_diffuse_opacity",
    "regularization.opacity.constraint.min": "train.pipeline.opacity_min",
    "regularization.color.post_step.diffuse": "train.pipeline.geometry.uv_diffuse",
    "regularization.color.post_step.residual": "train.pipeline.geometry.uv_diffuse_residual",
    "regularization.basis.loss.energy": "train.pipeline.geometry.basis_energy",
    "regularization.basis.loss.rotation": "train.pipeline.geometry.basis_energy_rotation",
    "regularization.basis.loss.color": "train.pipeline.geometry.basis_energy_color",
}

#: 整块配置：支持实例只覆盖块内自己的键（合并而非替换）。
_RECIPE_BLOCKS = {
    "init": ("train.pipeline.init", {
        "init_scaling", "init_opacity", "init_scale_tangent",
        "init_scale_normal"}),
    "training.optimization.freeze": ("train.pipeline.freeze", {
        "xyz", "xyz_b", "rotation", "rotation_b", "scaling", "opacity",
        "f_dc", "f_dc_b", "weight_module"}),
    "training.selection": ("train.pipeline.selection", {
        "ssim", "lpips", "perceptual_frames"}),
    "training.densify": ("train.pipeline.densify", {
        "enabled", "every", "count", "budget", "shares", "max_gaussians",
        "prune_opacity", "split_jitter", "split_mode", "split_scale",
        "split_pattern", "split_hole_weight", "max_offset"}),
    "supervision.mask": ("train.pipeline.mask", {"kind", "dilate"}),
    "supervision.novel_view": ("train.pipeline.novel_view", {
        "every", "spill_weight", "hole_weight", "spill_margin", "alpha_min",
        "alpha_max", "min_px", "frames", "yaws"}),
    "supervision.repair": ("train.pipeline.repair", {
        "source", "external_dir", "motion",
        "schedule", "per_batch", "alpha_weight", "final_weight", "version",
        "base_expression_weight", "auto_quantile", "auto_extrapolate",
        "yaw_only", "step", "min_yaw", "view_bg", "refs_auto", "max_hole_px",
        "max_invented_px", "invented_dilate", "max_consecutive_failures",
        "min_coverage", "mask", "key_threshold", "inpaint", "max_head_black",
        "syncfix_batch", "ref_size", "sharpen", "max_hole_ratio",
        "max_invented_ratio", "edge_key_tol", "retry", "seed"}),
}

#: 配方里不落到 cfg 的说明性字段（`structure` 第一次 fit 单独读取）。
_RECIPE_META = ("recipe", "family", "name", "note", "structure")

_MISSING = object()
#: 这些内部键允许缺省：模板里写 null，或代码本来就有唯一默认。
_NULLABLE_CFG_PATHS = {
    "train.pipeline.merge_tex", "train.pipeline.max_frames",
}


def _check_required(cfg) -> None:
    """阶段模板必须自带这些参数；缺了直接报错，不拿代码默认顶上。"""
    missing = []
    for path in (
            "train.pipeline.iterations", "train.pipeline.batch_size",
            "train.pipeline.blend_start", "train.pipeline.scene_extent",
            "train.pipeline.update_front_only",
            "train.pipeline.test_ratio", "train.pipeline.mask_weight",
            "train.pipeline.l1", "train.pipeline.ssim_weight",
            "train.pipeline.lpips_weight", "train.pipeline.lpips_from",
            "train.pipeline.alpha_weight", "train.pipeline.mask",
            "train.pipeline.split", "train.pipeline.selection",
            "train.pipeline.eval_every", "train.pipeline.eval_frames",
            "train.pipeline.patience", "train.pipeline.min_delta",
            "train.pipeline.save_every", "train.pipeline.prefetch_workers",
            "train.pipeline.max_frames", "train.pipeline.novel_view",
            "train.pipeline.geometry", "train.pipeline.repair",
            "train.pipeline.merge_tex",
            "train.pipeline.freeze", "train.pipeline.scale_cap_mm",
            "train.pipeline.scale_cap_normal_mm",
            "train.pipeline.scale_min_mm",
            "train.pipeline.scale_min_normal_mm",
            "train.pipeline.opacity_min",
            "train.pipeline.offset_cap_normal_mm",
            "train.pipeline.offset_cap_tangent_mm",
            "train.pipeline.lr.xyz.start", "train.pipeline.lr.xyz.final",
            "train.pipeline.lr.xyz.steps", "train.pipeline.lr.xyz_b.start",
            "train.pipeline.lr.xyz_b.final", "train.pipeline.lr.xyz_b.steps",
            "train.pipeline.lr.rotation.start",
            "train.pipeline.lr.rotation_b.start",
            "train.pipeline.lr.scaling.start",
            "train.pipeline.lr.opacity.start",
            "train.pipeline.lr.f_dc.start",
            "train.pipeline.lr.f_dc_b.start",
            "train.pipeline.lr.weight_module.start"):
        if path in _NULLABLE_CFG_PATHS:
            continue
        if cfg.get(path, _MISSING) is _MISSING:
            missing.append(path)
    if missing:
        raise SystemExit(
            "[error] 训练参数缺失：\n        " + "\n        ".join(missing) +
            "\n        阶段模板必须是完整默认值（train 会自动套用）；"
            "不要依赖 config/ 兜底")


def apply_recipe(cfg, recipe: dict) -> None:
    """把配方 YAML 合并进 cfg；CLI 仍可覆盖具体项。

    配方是**参数唯一来源**：新配方按 `training` / `supervision` /
    `regularization` 三个域写；这里只负责把它们投到内部 cfg 路径。未知键、
    未知块、块内未知键都直接报错（拼错的键名不会再被忽略）。
    """
    def walk(node: dict, prefix: str) -> None:
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else key
            if value is None:
                # null = “有意的空值”；cfg 里保留键，消费方用 None 表示未设置。
                if path in _RECIPE_TO_CFG:
                    cfg.set(_RECIPE_TO_CFG[path], None)
                continue
            if path in _RECIPE_BLOCKS:
                target, allowed = _RECIPE_BLOCKS[path]
                if not isinstance(value, dict):
                    raise SystemExit(
                        f"[error] {path} 必须是 mapping，实际 {type(value).__name__}")
                unknown = sorted(set(value) - allowed)
                if unknown:
                    raise SystemExit(
                        f"[error] {path} 里有未登记的键：{unknown}\n"
                        f"        允许：{sorted(allowed)}")
                # 块合并：实例只改自己写到的键，其余保留阶段模板值。
                merged = dict(cfg.get(target, {}) or {})
                merged.update(value)
                cfg.set(target, merged)
                continue
            if isinstance(value, dict):
                if path not in _RECIPE_TO_CFG and not any(
                        p.startswith(path + ".") for p in
                        set(_RECIPE_TO_CFG) | set(_RECIPE_BLOCKS)):
                    raise SystemExit(
                        f"[error] 配方里有未登记的块：{path}\n"
                        "        允许的块见 pipeline/settings.py 的 "
                        "_RECIPE_BLOCKS / _RECIPE_TO_CFG")
                walk(value, path)
                continue
            if path not in _RECIPE_TO_CFG:
                raise SystemExit(
                    f"[error] 配方里有未登记的键：{path}\n"
                    "        新参数需要在 pipeline/settings.py 的 _RECIPE_TO_CFG "
                    "里加一行")
            cfg.set(_RECIPE_TO_CFG[path], value)

    for key, value in recipe.items():
        if key in _RECIPE_META:
            continue
        walk({key: value}, "")

def _optional_int(value) -> int | None:
    """配置里的"可缺省整数"：`None`/空串都当未设置。"""
    if value is None or value == "":
        return None
    return int(value)


def _optional_float(value) -> float | None:
    """配置里的"可缺省数值"：`None`/空串都当未设置。"""
    if value is None or value == "":
        return None
    return float(value)


def _build_parameter_plan(cfg, args, *, scene_extent: float, lr_scale: float,
                          frozen_groups: tuple[str, ...]) -> ParameterPlan:
    """把配置里的逐组学习率计划变成 `ParameterPlan`。

    配置里的 `start`/`final` 是 scene_extent=1 的基准值；位置类（xyz/xyz_b）
    在这里乘一次 `scene_extent`。CLI 的 `xyz_lr` 仍覆盖 xyz（final=0.1×），
    最后统一乘 `lr_scale`，顺序与旧实现一致。
    """
    groups: dict[str, GroupPlan] = {}
    for group in ALL_GROUPS:
        base = f"train.pipeline.lr.{group}"
        start = cfg.get(base + ".start", _MISSING)
        if start is _MISSING or start is None:
            raise SystemExit(
                f"[error] 缺少学习率：{base}.start（阶段模板必须是完整默认值）")
        scale = float(scene_extent) if group in ("xyz", "xyz_b") else 1.0
        final = cfg.get(base + ".final", _MISSING)
        final = None if final is _MISSING or final is None else float(final)
        steps = cfg.get(base + ".steps", _MISSING)
        if final is not None and (steps is _MISSING or steps is None):
            raise SystemExit(
                f"[error] {base}.final 已给但缺少 {base}.steps")
        max_steps = 30000 if steps is _MISSING or steps is None else int(steps)
        groups[group] = GroupPlan(
            lr=float(start) * scale,
            final_lr=None if final is None else final * scale,
            max_steps=max_steps)

    explicit_xyz = getattr(args, "xyz_lr", None)
    if explicit_xyz is not None:
        value = float(explicit_xyz)
        groups["xyz"] = GroupPlan(
            lr=value, final_lr=value * 0.1, max_steps=30000)

    plan = ParameterPlan(groups=groups, scene_extent=float(scene_extent))
    if lr_scale != 1.0:
        plan = plan.scaled(lr_scale)
    if frozen_groups:
        plan = ParameterPlan(
            groups={name: group for name, group in plan.groups.items()
                    if name not in frozen_groups},
            scene_extent=plan.scene_extent)
    return plan


def _parse_densify(args, cfg) -> AvatarDensifySettings:
    """`--densify` 及其子项：命令行 > `train.pipeline.densify` > 代码默认。"""
    block = cfg.get("train.pipeline.densify", {}) or {}

    def pick(name, key, default, cast):
        value = getattr(args, name, None)
        if value is None:
            value = block.get(key, default)
        return cast(value)

    # `--densify` 已删除；开关来自阶段模板（`train.pipeline.densify.enabled`）。
    densify_enabled = bool(getattr(args, "densify", False)) or bool(
        cfg.get("train.pipeline.densify.enabled", False))
    return AvatarDensifySettings(
        enabled=densify_enabled,
        every=pick("densify_every", "every", 300, int),
        count=pick("densify_count", "count", 500, int),
        max_gaussians=pick("densify_max", "max_gaussians", 0, int),
        prune_opacity=pick("densify_prune_opacity", "prune_opacity", 0.01, float),
        split_jitter=pick("densify_split_jitter", "split_jitter", 0.8, float),
        split_mode=pick("densify_split_mode", "split_mode", "copy", str),
        split_scale=pick("split_scale", "split_scale", 0.7, float),
        split_pattern=pick("split_pattern", "split_pattern", "random", str),
        split_hole_weight=pick("split_hole_weight", "split_hole_weight", 0.0,
                               float),
        max_offset=pick("max_offset", "max_offset", 0.08, float),
    )


def build_settings(args, cfg) -> TrainSettings:
    """把 Namespace + Config 解析成 `TrainSettings`。

    Namespace 由 CLI 解析器或 `TrainJob.run_job` 产生；显式覆盖由调用方在
    进入本函数前写进属性（见 `pipeline/job.py`）。

    Raises:
        SystemExit: 参数自相矛盾或缺少必填项（消息可执行）
    """
    from live3dgsavatar.config import resolve_data_dir

    _check_required(cfg)
    if not bool(cfg.get("train.pipeline.enabled", True)):
        raise SystemExit(
            "[error] train.pipeline.enabled=false：训练入口已关闭（configs/train.yaml）")

    subject = args.subject or str(cfg.get("subject") or "").strip()
    work = args.work_name or str(cfg.get("work_name") or "").strip()
    if not subject or not work:
        raise SystemExit("[error] 需要 --subject 与 --work-name")

    # `resolve_model_config` 要求模型已存在；训练新模型时只有产物目录名，
    # 所以走带回退的 `resolve_structure_config`。
    cfg.set("subject", subject)
    cfg.set("work_name", work)
    explicit_data_dir = getattr(args, "data_dir", None)
    data_dir = (Path(explicit_data_dir).expanduser() if explicit_data_dir
                else Path(resolve_data_dir(cfg)))
    models_dir = Path(str(cfg.get("paths.models_dir")))
    out_dir = (Path(args.output_dir).expanduser() if args.output_dir else
               Path(str(cfg.get("paths.output_dir", "output"))) / "train"
               / subject / work)

    init_path = (Path(args.init_ply).expanduser()
                 if args.init_ply is not None else None)
    if init_path is not None and not init_path.is_file():
        raise SystemExit(f"[error] --init-ply 不存在：{init_path}")

    model_cfg = resolve_structure_config(
        models_dir, subject, work, explicit=args.model_config,
        repo_default=REPO_ROOT / "configs" / "fit_template.yaml")
    if init_path is not None and args.model_config is None:
        sibling = init_path.parent / "config.yaml"
        if sibling.is_file():
            model_cfg = sibling

    iterations = int(_pick(args, "iterations", cfg,
                           "train.pipeline.iterations", 50_000, int))
    batch_size = int(_pick(args, "batch_size", cfg,
                           "train.pipeline.batch_size", 10, int))
    blend_start = int(_pick(args, "blend_start", cfg,
                            "train.pipeline.blend_start", 3_000, int))
    scene_extent = float(cfg.get("train.pipeline.scene_extent", 1.0))
    merge_tex = _optional_int(cfg.get("train.pipeline.merge_tex"))
    if not float(scene_extent) > 0:
        raise SystemExit(
            f"[error] train.pipeline.scene_extent 必须为正，实际 {scene_extent}")
    densify = _parse_densify(args, cfg)
    test_ratio = float(_pick(args, "test_ratio", cfg,
                             "train.pipeline.test_ratio", 0.3, float))
    split_mode = str(cfg.get("train.pipeline.split.mode", "all")).strip().lower()
    if split_mode not in ("all", "tail"):
        raise SystemExit(
            f"[error] train.pipeline.split.mode 只能是 all/tail，实际 {split_mode!r}")
    monitor_frames = int(cfg.get("train.pipeline.split.monitor_frames", 64))
    if monitor_frames <= 0:
        raise SystemExit(
            f"[error] train.pipeline.split.monitor_frames 应为正整数，"
            f"实际 {monitor_frames}")
    eval_every = int(_pick(args, "eval_every", cfg,
                           "train.pipeline.eval_every", 500, int))
    eval_frames = _pick(args, "eval_frames", cfg,
                        "train.pipeline.eval_frames", None,
                        lambda v: None if v is None else int(v))
    save_every = int(_pick(args, "save_every", cfg,
                           "train.pipeline.save_every", 5000, int))
    patience = int(_pick(args, "patience", cfg,
                         "train.pipeline.patience", 2, int))
    min_delta = float(_pick(args, "min_delta", cfg,
                            "train.pipeline.min_delta", 0.05, float))
    workers = int(_pick(args, "prefetch_workers", cfg,
                        "train.pipeline.prefetch_workers", 2, int))
    lr_scale = float(_pick(args, "lr_scale", cfg,
                           "train.pipeline.lr_scale", 1.0, float))
    if lr_scale <= 0:
        raise SystemExit(f"[error] --lr-scale 必须为正，实际 {args.lr_scale}")

    sel_cfg = cfg.get("train.pipeline.selection", {}) or {}
    sel_ssim = float(sel_cfg.get("ssim", 50.0))
    sel_lpips = float(sel_cfg.get("lpips", 50.0))
    sel_frames = int(sel_cfg.get("perceptual_frames", 240))

    nv = {
        "every": int(_pick(args, "nv_every", cfg,
                           "train.pipeline.novel_view.every", 0, int)),
        "hole": float(_pick(args, "nv_hole_weight", cfg,
                            "train.pipeline.novel_view.hole_weight", 0.0, float)),
        "spill": float(_pick(args, "nv_spill_weight", cfg,
                             "train.pipeline.novel_view.spill_weight", 0.0, float)),
        "margin": int(_pick(args, "nv_spill_margin", cfg,
                            "train.pipeline.novel_view.spill_margin", 12, int)),
        "alpha_min": float(_pick(args, "nv_alpha_min", cfg,
                                 "train.pipeline.novel_view.alpha_min", 0.05, float)),
        "alpha_max": float(_pick(args, "nv_alpha_max", cfg,
                                 "train.pipeline.novel_view.alpha_max", 0.6, float)),
        "min_px": int(_pick(args, "nv_min_px", cfg,
                            "train.pipeline.novel_view.min_px", 16, int)),
        "frames": int(_pick(args, "nv_frames", cfg,
                            "train.pipeline.novel_view.frames", 80, int)),
    }
    yaws = args.nv_yaws if args.nv_yaws is not None else cfg.get(
        "train.pipeline.novel_view.yaws",
        [-50, -40, -30, -20, -10, 10, 20, 30, 40, 50])
    nv_yaws = tuple(float(v) for v in yaws)
    if args.no_spill:
        nv["spill"] = 0.0

    if args.early_stop_after is not None:
        early_stop_after = max(0, int(args.early_stop_after))
    else:
        early_stop_after = max(0, blend_start + 1000)

    nv_enabled = nv["every"] > 0 and (nv["hole"] > 0 or nv["spill"] > 0)
    if nv_enabled and not nv_yaws:
        raise SystemExit("[error] 新视角监督需要至少一个 --nv-yaws")

    # 修复图混采：命令行 > `train.pipeline.repair`（配方）> 代码默认。
    repair_schedule = str(_pick(args, "repair_schedule", cfg,
                                "train.pipeline.repair.schedule", "none", str))
    if repair_schedule not in ("none", "linear", "cosine", "ratio"):
        raise SystemExit(
            f"[error] repair_schedule 只能是 none/linear/cosine/ratio，"
            f"实际 {repair_schedule!r}")
    repair_final_weight = float(_pick(
        args, "repair_final_weight", cfg,
        "train.pipeline.repair.final_weight", 0.2, float))
    repair_per_batch = _pick(args, "repair_per_batch", cfg,
                             "train.pipeline.repair.per_batch", None,
                             lambda v: None if v is None else int(v))
    repair_alpha_weight = float(_pick(
        args, "repair_alpha_weight", cfg,
        "train.pipeline.repair.alpha_weight", 1.0, float))
    repair_source, repair_external = resolve_repair_source(cfg)
    repair_motion = resolve_repair_motion(cfg)
    if repair_source == "syncfix" and repair_motion != "head":
        raise SystemExit(
            "[error] supervision.repair.source=syncfix 只支持 motion=head；"
            "相机绕转需要 source=external")

    # mask 口径：profile/阶段模板 > 命令行覆盖。头层默认 surface。
    mask_block = cfg.get("train.pipeline.mask", {}) or {}
    mask_default = MaskSpec(kind=str(mask_block.get("kind", "surface")),
                            dilate=int(mask_block.get("dilate", 12)))
    mask_spec = MaskSpec.resolve(args, cfg, default=mask_default)
    outside_alpha = float(
        getattr(args, "mask_out", None)
        if getattr(args, "mask_out", None) is not None
        else mask_block.get("outside_alpha", 0.1))

    mask_weight = float(_pick(args, "mask_weight", cfg,
                              "train.pipeline.mask_weight", 1.0, float))
    ssim_weight = float(_pick(args, "ssim_weight", cfg,
                              "train.pipeline.ssim_weight", 0.0, float))
    lpips_weight = float(_pick(args, "lpips_weight", cfg,
                               "train.pipeline.lpips_weight", 0.0, float))
    if getattr(args, "no_lpips", False):
        lpips_weight = 0.0
    lpips_from = int(_pick(args, "lpips_from", cfg,
                           "train.pipeline.lpips_from", 20_000, int))
    alpha_weight = float(_pick(args, "alpha_weight", cfg,
                               "train.pipeline.alpha_weight", 0.0, float))
    l1_weight = float(_pick(args, "l1_weight", cfg,
                            "train.pipeline.l1", 1.0, float))
    update_front_only = bool(_pick(
        args, "update_front_only", cfg,
        "train.pipeline.update_front_only", False, bool))
    soft_front_only = bool(cfg.get("train.pipeline.soft_front_only", False))
    if update_front_only and soft_front_only:
        raise SystemExit(
            "[error] update_front_only 与 soft_front_only 不能同时启用")

    max_frames = cfg.get("train.pipeline.max_frames", None)
    if max_frames is not None and int(max_frames) <= 0:
        max_frames = None
    train_split = str(args.train_split if args.train_split is not None
                      else cfg.get("train.pipeline.train_split", "train"))

    freeze_block = cfg.get("train.pipeline.freeze", {}) or {}
    frozen = {name for name in ALL_GROUPS if bool(freeze_block.get(name, False))}
    # 兼容调用方显式给的旧 CLI 开关：true/false 都会覆盖对应两个组；
    # 未给（None）时完全以配置的逐组开关为准。
    for arg_name, names in (("freeze_xyz", ("xyz", "xyz_b")),
                            ("freeze_rotation", ("rotation", "rotation_b"))):
        value = getattr(args, arg_name, None)
        if value is None:
            continue
        for name in names:
            if bool(value):
                frozen.add(name)
            else:
                frozen.discard(name)
    frozen_groups = tuple(name for name in ALL_GROUPS if name in frozen)
    scale_cap_mm = float(_pick(args, "scale_cap_mm", cfg,
                               "train.pipeline.scale_cap_mm", 0.0, float))
    scale_cap_normal_mm = float(_pick(args, "scale_cap_normal_mm", cfg,
                                      "train.pipeline.scale_cap_normal_mm", 0.0, float))
    scale_min_mm = float(_pick(args, "scale_min_mm", cfg,
                               "train.pipeline.scale_min_mm", 0.0, float))
    scale_min_normal_mm = float(_pick(
        args, "scale_min_normal_mm", cfg,
        "train.pipeline.scale_min_normal_mm", 0.0, float))
    opacity_min = float(_pick(args, "opacity_min", cfg,
                              "train.pipeline.opacity_min", 0.0, float))
    offset_cap_normal_mm = float(_pick(
        args, "offset_cap_normal_mm", cfg,
        "train.pipeline.offset_cap_normal_mm", 0.0, float))
    offset_cap_tangent_mm = float(_pick(
        args, "offset_cap_tangent_mm", cfg,
        "train.pipeline.offset_cap_tangent_mm", 0.0, float))
    parameter_plan = _build_parameter_plan(
        cfg, args, scene_extent=scene_extent, lr_scale=lr_scale,
        frozen_groups=frozen_groups)
    xyz_lr = getattr(args, "xyz_lr", None)
    xyz_lr = None if xyz_lr is None else float(xyz_lr)

    return TrainSettings(
        subject=subject, work=work, data_dir=data_dir, out_dir=out_dir,
        models_dir=models_dir, target_name=args.promote_name or work,
        model_cfg=model_cfg, init_path=init_path,
        mask=mask_spec, outside_alpha=outside_alpha,
        iterations=iterations, batch_size=batch_size,
        blend_start=blend_start, scene_extent=scene_extent,
        update_front_only=update_front_only,
        soft_front_only=soft_front_only, merge_tex=merge_tex,
        densify=densify,
        split_mode=split_mode,
        monitor_frames=monitor_frames, test_ratio=test_ratio, eval_every=eval_every,
        eval_frames=eval_frames, save_every=save_every, patience=patience,
        min_delta=min_delta, workers=workers, lr_scale=lr_scale,
        seed=int(args.seed), early_stop_after=early_stop_after,
        early_metric=args.early_metric,
        mask_weight=mask_weight, l1_weight=l1_weight,
        ssim_weight=ssim_weight,
        lpips_weight=lpips_weight, lpips_from=lpips_from,
        alpha_weight=alpha_weight, repair_schedule=repair_schedule,
        repair_final_weight=repair_final_weight,
        frozen_groups=frozen_groups,
        parameter_plan=parameter_plan,
        scale_cap_mm=scale_cap_mm, scale_cap_normal_mm=scale_cap_normal_mm,
        scale_min_mm=scale_min_mm,
        scale_min_normal_mm=scale_min_normal_mm,
        opacity_min=opacity_min,
        offset_cap_normal_mm=offset_cap_normal_mm,
        offset_cap_tangent_mm=offset_cap_tangent_mm,
        repair_per_batch=repair_per_batch,
        repair_alpha_weight=repair_alpha_weight,
        repair_source=repair_source,
        repair_external_dir=(None if repair_external is None
                             else str(repair_external)),
        repair_motion=repair_motion,
        xyz_lr=xyz_lr,
        nv_enabled=nv_enabled, nv_every=nv["every"], nv_hole=nv["hole"],
        nv_spill=nv["spill"], nv_margin=nv["margin"],
        nv_alpha_min=nv["alpha_min"], nv_alpha_max=nv["alpha_max"],
        nv_min_px=nv["min_px"], nv_frames=nv["frames"], nv_yaws=nv_yaws,
        max_frames=max_frames, train_split=train_split,
        random_bg=bool(args.random_bg), output_dir_explicit=bool(args.output_dir),
        sel_ssim=sel_ssim, sel_lpips=sel_lpips,
        sel_frames=sel_frames, force=bool(args.force),
        dry_run=bool(args.dry_run),
    )
