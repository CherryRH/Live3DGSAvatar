"""训练参数解析：**唯一**的"命令行 > 环境变量 > YAML > 兜底"落点。

为什么单独一层
--------------
`scripts/train.py` 原来是 1900 行、近百个扁平 flag，每个参数都写一遍
`args.X if args.X is not None else cfg.get("train.pipeline.X", default)`。
于是同一个默认值会散落在：YAML、脚本、三个 `.sh` 入口、文档里，
改一处不生效，也没法在测试里断言"解析出来的到底是什么"。

现在：

- `settings.TrainSettings` 是**唯一**的解析结果（frozen dataclass）；
- 默认值只出现在两处：`configs/*.yaml`（首选）与本文件里带注释的兜底；
- `scripts/train.py` 只做编排，不再自己读 `cfg`；
- 单元测试可以直接喂一个假 Namespace + 假 Config 断言结果。

命令行 flag 只保留"实验时真要临时改"的项；其余一律走配置。
"""

from __future__ import annotations

from typing import Any, Mapping

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ..data.masks import MaskSpec

__all__ = ["TrainSettings", "RegionsSettings", "build_settings",
           "resolve_structure_config", "snapshot_structure_config",
           "load_recipe", "apply_recipe"]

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
    4. 仓库模板 `configs/model.yaml`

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


#: 各层的区域损失权重（head, collar, torso）。纯头层只监督自己的区。
LAYER_REGION_LOSS: dict[str, tuple[float, float, float]] = {
    "head": (1.0, 0.5, 0.0),
}


@dataclass(frozen=True)
class RegionsSettings:
    """头/颈带/躯干区域化（实验路径；默认参数在代码里）。"""

    enabled: bool = False
    #: 本层口径：`head`（FLAME 头）/ `all`（单模型）
    layer: str = "head"
    path: Path | None = None
    band_px: float = 20.0
    loss: tuple[float, float, float] = (1.0, 0.8, 0.6)
    ssim: str = "head"


@dataclass(frozen=True)
class AvatarDensifySettings:
    """avatar 的可选加密参数（`--densify`）。

    来源：`configs/train_<family>.yaml` 的 `densify` 块（由 `apply_recipe`
    落到 `train.pipeline.densify`），命令行逐项覆盖。以前这组值只在 shell 里
    展开成 CLI，直接跑 `scripts/train.py --recipe avatar --densify` 会拿到
    代码里的另一套字面量 —— 这里收成一份。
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

    字段名与 `scripts/train.py` 里的局部变量一一对应，**不再有第二处默认值**。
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
    stage: str
    iterations: int
    batch_size: int
    blend_start: int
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
    ssim_weight: float
    lpips_weight: float
    lpips_from: int
    alpha_weight: float
    repair_schedule: str
    repair_final_weight: float
    repair_per_batch: int | None
    repair_alpha_weight: float

    # ---- 几何初始化（hard_surface）----
    surface_spill: float
    surface_margin: int
    surface_every: int
    surface_point: float
    surface_normal: float
    surface_scale: float
    surface_size: float
    surface_iso: float
    surface_max_scale: float
    surface_outside: float
    surface_bg: float
    init_ply_for_hard: bool = False
    #: 几何初始化阶段的 xyz 学习率；`None` = 沿用主计划。
    hard_xyz_lr: float | None = None
    #: 几何初始化阶段的切空间偏移上限（米，每步投影）。
    hard_max_offset: float = 0.003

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

    # ---- 分层 ----
    #: 纯头层的口径：`all`=单模型（默认，无姿态驱动）/ `head`=FLAME 头
    #: （RDF 头转驱动 + 本层区域 alpha）
    layer: str = "all"

    # ---- 区域化 ----
    regions: RegionsSettings = field(default_factory=RegionsSettings)

    # ---- 选模 ----
    sel_ssim: float = 50.0
    sel_lpips: float = 50.0
    sel_frames: int = 240

    # ---- 其它开关 ----
    force: bool = False
    dry_run: bool = False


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




#: 配方 YAML 的顶层键 → 训练配置点路径。`configs/train_<recipe>.yaml`
#: 是参数唯一来源；配方里的 `geometry` 整块直接覆盖 `train.pipeline.geometry`。
_RECIPE_TO_CFG = {
    "batch_size": "train.pipeline.batch_size",
    "eval_every": "train.pipeline.eval_every",
    "densify": "train.pipeline.densify.enabled",
    "densify_every": "train.pipeline.densify.every",
    "densify_count": "train.pipeline.densify.budget",
    "densify_shares": "train.pipeline.densify.shares",
    "stage": "train.pipeline.stage",
    "ssim_weight": "train.pipeline.ssim_weight",
    "lpips_weight": "train.pipeline.lpips_weight",
    "lpips_from": "train.pipeline.lpips_from",
    "alpha_weight": "train.pipeline.alpha_weight",
    "spill_weight": "train.pipeline.novel_view.spill_weight",
    # avatar 的修复图混采：以前只在 `.sh` 里展开成 CLI，直接跑
    # `scripts/train.py --recipe avatar` 会静默用默认值（schedule=none）。
    "repair_schedule": "train.pipeline.repair.schedule",
    "repair_final_weight": "train.pipeline.repair.final_weight",
    "repair_per_batch": "train.pipeline.repair.per_batch",
    "repair_alpha_weight": "train.pipeline.repair.alpha_weight",
    "repair": "train.pipeline.repair",
    # 步数与学习率（以前只有 `.sh` 展开才生效）
    "iterations": "train.pipeline.iterations",
    "lr_scale": "train.pipeline.lr_scale",
    # 结构/资产参数：训练不直接消费，但 shell 的 init/merge 步骤要用，
    # 所以也必须进 cfg（`show_config --get` 读同一份），不能在 shell 里写死。
    "merge_tex": "train.pipeline.merge_tex",
    "xyz_lr": "train.pipeline.xyz_lr",
    "tex_size": "train.pipeline.tex_size",
    "model_config": "train.pipeline.model_config",
    # 整块配置：几何正则 / mask / 划分 / 选模 / 新视角 / 硬表面 / 模型族参数
    "geometry": "train.pipeline.geometry",
    "mask": "train.pipeline.mask",
    "split": "train.pipeline.split",
    "selection": "train.pipeline.selection",
    "novel_view": "train.pipeline.novel_view",
    "hard_surface": "train.pipeline.hard_surface",
    "init": "train.pipeline.init",
    # 通用训练键：阶段模板（configs/stages/*.yaml）要能完整表达默认值，
    # 不能依赖 configs/train.yaml 兜底（那是 unified/growth 的遗留全局）。
    "blend_start": "train.pipeline.blend_start",
    "scene_extent": "train.pipeline.scene_extent",
    "test_ratio": "train.pipeline.test_ratio",
    "mask_weight": "train.pipeline.mask_weight",
    "eval_frames": "train.pipeline.eval_frames",
    "patience": "train.pipeline.patience",
    "min_delta": "train.pipeline.min_delta",
    "save_every": "train.pipeline.save_every",
    "prefetch_workers": "train.pipeline.prefetch_workers",
    "max_frames": "train.pipeline.max_frames",
    "train_split": "train.pipeline.train_split",
    "layer": "train.pipeline.layer",
}

#: 配方里不落到 cfg 的字段（说明性字段）。
#: 配方里允许出现、但不落 cfg 的元字段（`family` 已从内核移除，
#: 继续接受旧配方/experiments 里的这个键）。
#: `build_settings` 必须有来源的键（阶段模板负责，代码不再给第二套默认值）。
_REQUIRED = (
    "iterations", "batch_size", "blend_start", "scene_extent", "test_ratio",
    "mask_weight", "mask", "split", "selection", "eval_every", "eval_frames",
    "patience", "min_delta", "save_every", "prefetch_workers", "max_frames",
    "ssim_weight", "lpips_weight", "lpips_from", "alpha_weight",
    "novel_view", "geometry", "repair_schedule", "xyz_lr", "merge_tex",
)
_CFG_PATH = {key: path for key, path in _RECIPE_TO_CFG.items() if key in _REQUIRED}
_MISSING = object()
#: 这些键允许在 cfg 里缺省（模板里写 null = 用代码默认）。
_NULLABLE = {"xyz_lr", "merge_tex", "max_frames"}


def _check_required(args, cfg) -> None:
    missing = []
    for name, path in _CFG_PATH.items():
        if name in _NULLABLE:
            continue
        if getattr(args, name, None) is not None:
            continue
        if cfg.get(path, _MISSING) is _MISSING:
            missing.append(f"{name}（{path}）")
    if missing:
        raise SystemExit(
            "[error] 训练参数缺失：\n        " + "\n        ".join(missing) +
            "\n        阶段模板必须是完整默认值（train 会自动套用）；"
            "不要依赖 config/ 兜底")


#: 嵌套配置块允许的键（拼错直接报错，而不是静默忽略）。
_BLOCK_KEYS = {
    "train.pipeline.mask": {"kind", "dilate", "outside_alpha"},
    "train.pipeline.split": {"mode", "monitor_frames"},
    "train.pipeline.selection": {"ssim", "lpips", "perceptual_frames"},
    "train.pipeline.novel_view": {
        "every", "spill_weight", "hole_weight", "spill_margin", "alpha_min",
        "alpha_max", "min_px", "frames", "yaws"},
    "train.pipeline.densify": {
        "enabled", "every", "count", "budget", "shares", "max_gaussians",
        "prune_opacity", "split_jitter", "split_mode", "split_scale",
        "split_pattern", "split_hole_weight", "max_offset"},
    "train.pipeline.repair": {
        "schedule", "per_batch", "alpha_weight", "final_weight", "version",
        "base_expression_weight", "auto_quantile", "auto_extrapolate",
        "yaw_only", "step", "min_yaw", "view_bg", "refs_auto", "max_hole_px",
        "max_invented_px", "invented_dilate", "max_consecutive_failures",
        "min_coverage", "mask", "key_threshold", "inpaint", "max_head_black",
        "syncfix_batch", "ref_size", "sharpen", "max_hole_ratio",
        "max_invented_ratio", "edge_key_tol", "retry", "seed"},
    "train.pipeline.geometry": {
        "enabled", "neighbors", "skin_offset_mm", "color_sigma", "color_smooth",
        "unseen_color", "uv_diffuse", "uv_diffuse_every", "uv_diffuse_steps",
        "uv_diffuse_start", "uv_diffuse_residual", "visibility_frames",
        "offset_smooth", "normal_smooth", "scale_smooth",
        "basis_offset_smooth", "basis_rotation_smooth", "normal_align",
        "scale_soft", "scale_soft_mm", "basis_l2", "start"},
    "train.pipeline.hard_surface": {
        "spill_weight", "margin", "every", "point_weight", "normal_weight",
        "scale_weight", "size_weight", "iso_weight", "max_scale",
        "outside_weight", "bg_weight", "max_offset", "xyz_lr",
        "early_stop_after"},
}

_RECIPE_META = ("recipe", "family", "name", "note")


def load_recipe(name: str) -> dict:
    """读取 `configs/train_<name>.yaml`；入口只传 recipe 名，不传具体参数。"""
    import yaml

    # 内核只读 `configs/`；experiments 用自己的加载器（experiments/apply.py）。
    path = REPO_ROOT / "configs" / f"train_{name}.yaml"
    if not path.is_file():
        raise SystemExit(f"[error] 找不到训练配方：{path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise SystemExit(f"[error] 配方必须是 mapping：{path}")
    return raw


def apply_recipe(cfg, recipe: dict) -> None:
    """把配方 YAML 合并进 cfg；CLI 仍可覆盖具体项。

    配方是**参数唯一来源**：这里必须覆盖 `configs/train_*.yaml` 里出现的每个键，
    否则加参数时只改 YAML 会静默失灵。未知键直接报错（拼错的键名不会再被忽略），
    `tests/unit/test_recipe_mapping.py` 会枚举所有配方文件兜住这条。
    """
    unknown = sorted(set(recipe) - set(_RECIPE_TO_CFG) - set(_RECIPE_META))
    if unknown:
        raise SystemExit(
            f"[error] 配方里有未登记的键：{unknown}\n"
            "        新参数需要在 pipeline/settings.py 的 _RECIPE_TO_CFG 里加一行"
            "（或用 _RECIPE_META 声明为不落 cfg 的字段）")
    for key, path in _RECIPE_TO_CFG.items():
        if key not in recipe or recipe[key] is None:
            continue
        # `densify` 有两种形态：bool（开关）与 dict（avatar 的子配置）。
        # dict 整块落到 `train.pipeline.densify`，由 settings 解析；
        # 以前这里直接跳过，于是 YAML 里的 every/count 只有走 `.sh` 才生效。
        if key == "densify" and isinstance(recipe[key], dict):
            cfg.set("train.pipeline.densify", dict(recipe[key]))
            continue
        # `repair` 是修复图**生成**参数（视角/抠图/阈值），与上面的混采参数
        # 同属 `train.pipeline.repair`；这样 `make_repairs` 也走 load_config，
        # 能吃到 `configs/local.yaml` 的覆盖。
        if isinstance(recipe[key], dict):
            allowed = _BLOCK_KEYS.get(path)
            if allowed is not None:
                unknown = sorted(set(recipe[key]) - allowed)
                if unknown:
                    raise SystemExit(
                        f"[error] {path} 里有未登记的键：{unknown}\n"
                        f"        允许：{sorted(allowed)}")
            # 整块配置**合并**而不是替换：阶段模板 + 实例覆盖（如
            # `mask: {kind: full}`）只改自己写到的键，其余保持模板值。
            merged = dict(cfg.get(path, {}) or {})
            merged.update(recipe[key])
            cfg.set(path, merged)
            continue
        cfg.set(path, recipe[key])

def _optional_int(value) -> int | None:
    """配置里的"可缺省整数"：`None`/空串都当未设置。"""
    if value is None or value == "":
        return None
    return int(value)


def _resolve_xyz_lr(args, cfg, stage: str) -> float | None:
    """xyz 学习率的覆盖值。

    优先级：`--hard-xyz-lr` > 配方里的 `xyz_lr`（任何阶段都生效，avatar 的
    低 lr 就是它）> `hard_surface.xyz_lr`（只在几何初始化阶段生效）。

    以前第一档不看阶段、第二档不存在，于是"配方里的 xyz_lr"只有走 `.sh`
    才生效；把三档合并在这里，行为对 CLI 和配方都一致。
    """
    explicit = getattr(args, "hard_xyz_lr", None)
    if explicit is not None:
        return float(explicit)
    from_recipe = _optional_float(cfg.get("train.pipeline.xyz_lr"))
    if from_recipe is not None:
        return from_recipe
    if stage == "hard_surface":
        return _optional_float(cfg.get("train.pipeline.hard_surface.xyz_lr"))
    return None


def _optional_float(value) -> float | None:
    """配置里的"可缺省数值"：`None`/空串都当未设置。"""
    if value is None or value == "":
        return None
    return float(value)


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

    _check_required(args, cfg)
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
    data_dir = Path(resolve_data_dir(cfg))
    models_dir = Path(str(cfg.get("paths.models_dir")))
    out_dir = (Path(args.output_dir).expanduser() if args.output_dir else
               Path(str(cfg.get("paths.output_dir", "output"))) / "train"
               / subject / work)

    # 本入口只做**纯头层**：all=单模型（默认口径）、head=FLAME 头（姿态驱动 +
    # 本层区域 alpha）。头与上半身合一走 scripts/train_unified.py。
    layer = str(_pick(args, "layer", cfg, "train.pipeline.layer", "all", str))
    if layer not in ("all", "head"):
        raise SystemExit(
            f"[error] --layer 只能是 all/head，实际 {layer!r}（纯头层的两种口径；"
            "头+上半身合一请用 experiments/scripts/train_unified.py）")

    # `stage` 是内核内部的训练相；头层恒为 `base`（hard_surface 随 unified 路线一起隔离）。
    stage = "base"

    init_path = (Path(args.init_ply).expanduser()
                 if args.init_ply is not None else None)
    if init_path is not None and not init_path.is_file():
        raise SystemExit(f"[error] --init-ply 不存在：{init_path}")

    model_cfg = resolve_structure_config(
        models_dir, subject, work, explicit=args.model_config,
        repo_default=REPO_ROOT / "configs" / "model.yaml")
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
    elif stage == "hard_surface":
        early_stop_after = int(cfg.get(
            "train.pipeline.hard_surface.early_stop_after", 200))
    else:
        early_stop_after = max(0, blend_start + 1000)

    surface = {
        "spill": float(_pick(args, "surface_spill_weight", cfg,
                             "train.pipeline.hard_surface.spill_weight", 0.05, float)),
        "margin": int(_pick(args, "surface_margin", cfg,
                            "train.pipeline.hard_surface.margin", 4, int)),
        "every": int(_pick(args, "surface_every", cfg,
                           "train.pipeline.hard_surface.every", 10, int)),
        "point": float(_pick(args, "surface_point_weight", cfg,
                             "train.pipeline.hard_surface.point_weight", 2000.0, float)),
        "normal": float(_pick(args, "surface_normal_weight", cfg,
                              "train.pipeline.hard_surface.normal_weight", 0.10, float)),
        "scale": float(_pick(args, "surface_scale_weight", cfg,
                             "train.pipeline.hard_surface.scale_weight", 0.05, float)),
        "size": float(_pick(args, "surface_size_weight", cfg,
                            "train.pipeline.hard_surface.size_weight", 1.0, float)),
        "iso": float(_pick(args, "surface_iso_weight", cfg,
                           "train.pipeline.hard_surface.iso_weight", 0.1, float)),
        "max_scale": float(_pick(args, "surface_max_scale", cfg,
                                 "train.pipeline.hard_surface.max_scale", 0.0020, float)),
        "outside": float(_pick(args, "surface_outside_weight", cfg,
                               "train.pipeline.hard_surface.outside_weight", 1.0, float)),
        "bg": float(_pick(args, "surface_bg_weight", cfg,
                          "train.pipeline.hard_surface.bg_weight", 1.0, float)),
    }
    if surface["every"] <= 0:
        raise SystemExit("[error] --surface-every 必须为正")
    if stage != "hard_surface":
        # 表面约束只用于几何初始化；其它阶段一律清零（防止误开）
        for key in ("spill", "point", "normal", "scale", "size", "iso",
                    "outside", "bg"):
            surface[key] = 0.0
    else:
        nv["hole"] = nv["spill"] = 0.0   # 该阶段用真实视角的表面约束
    if (stage == "hard_surface" and init_path is not None
            and not args.resume_hard):
        raise SystemExit(
            "[error] hard_surface 阶段默认从 UV/FLAME 初始化；"
            "若要做带几何约束的 refine，请加 --resume-hard")

    nv_enabled = (stage != "hard_surface" and nv["every"] > 0
                  and (nv["hole"] > 0 or nv["spill"] > 0))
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

    max_frames = cfg.get("train.pipeline.max_frames", None)
    if max_frames is not None and int(max_frames) <= 0:
        max_frames = None
    train_split = str(args.train_split if args.train_split is not None
                      else cfg.get("train.pipeline.train_split", "train"))

    # ---- 区域化 ----
    rcfg = cfg.get("regions", {}) or {}
    regions_enabled = (bool(rcfg.get("enabled", False))
                       if args.regions is None else bool(args.regions))
    loss_cfg = rcfg.get("loss", {}) or {}
    region_path = None
    band_px = float(rcfg.get("band_px", 20.0))
    if regions_enabled:
        region_path = (Path(args.region_masks).expanduser() if args.region_masks
                       else data_dir / str(rcfg.get("file", "region_masks.npz")))
        if args.region_band_px is not None:
            band_px = float(args.region_band_px)
    loss = (float(loss_cfg.get("head", 1.0)),
            float(loss_cfg.get("collar", 0.8)),
            float(loss_cfg.get("torso", 0.6)))
    ssim = str(loss_cfg.get("ssim", "head"))
    if layer in LAYER_REGION_LOSS:
        # 头层只监督自己的区域（覆盖配置里的"通用"权重）
        loss = LAYER_REGION_LOSS[layer]
        ssim = "head"
    regions = RegionsSettings(
        enabled=regions_enabled, layer=layer, path=region_path,
        band_px=band_px, loss=loss, ssim=ssim,
    )

    return TrainSettings(
        subject=subject, work=work, data_dir=data_dir, out_dir=out_dir,
        models_dir=models_dir, target_name=args.promote_name or work,
        model_cfg=model_cfg, init_path=init_path,
        mask=mask_spec, outside_alpha=outside_alpha,
        layer=layer,
        stage=stage, iterations=iterations, batch_size=batch_size,
        blend_start=blend_start, scene_extent=scene_extent, merge_tex=merge_tex,
        densify=densify,
        split_mode=split_mode,
        monitor_frames=monitor_frames, test_ratio=test_ratio, eval_every=eval_every,
        eval_frames=eval_frames, save_every=save_every, patience=patience,
        min_delta=min_delta, workers=workers, lr_scale=lr_scale,
        seed=int(args.seed), early_stop_after=early_stop_after,
        early_metric=args.early_metric,
        mask_weight=mask_weight, ssim_weight=ssim_weight,
        lpips_weight=lpips_weight, lpips_from=lpips_from,
        alpha_weight=alpha_weight, repair_schedule=repair_schedule,
        repair_final_weight=repair_final_weight,
        repair_per_batch=repair_per_batch,
        repair_alpha_weight=repair_alpha_weight,
        surface_spill=surface["spill"], surface_margin=surface["margin"],
        surface_every=surface["every"], surface_point=surface["point"],
        surface_normal=surface["normal"], surface_scale=surface["scale"],
        surface_size=surface["size"], surface_iso=surface["iso"],
        surface_max_scale=surface["max_scale"],
        surface_outside=surface["outside"], surface_bg=surface["bg"],
        init_ply_for_hard=bool(args.resume_hard),
        hard_xyz_lr=_resolve_xyz_lr(args, cfg, stage),
        hard_max_offset=float(
            args.hard_offset_cap if args.hard_offset_cap is not None
            else cfg.get("train.pipeline.hard_surface.max_offset", 0.003)),
        nv_enabled=nv_enabled, nv_every=nv["every"], nv_hole=nv["hole"],
        nv_spill=nv["spill"], nv_margin=nv["margin"],
        nv_alpha_min=nv["alpha_min"], nv_alpha_max=nv["alpha_max"],
        nv_min_px=nv["min_px"], nv_frames=nv["frames"], nv_yaws=nv_yaws,
        max_frames=max_frames, train_split=train_split,
        random_bg=bool(args.random_bg), output_dir_explicit=bool(args.output_dir),
        regions=regions, sel_ssim=sel_ssim, sel_lpips=sel_lpips,
        sel_frames=sel_frames, force=bool(args.force),
        dry_run=bool(args.dry_run),
    )
