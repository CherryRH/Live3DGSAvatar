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

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ..data.masks import MaskSpec
from .family import get_family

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
    family: str
    mask: MaskSpec
    outside_alpha: float

    # ---- 阶段与步数 ----
    stage: str
    iterations: int
    batch_size: int
    blend_start: int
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


def _pick(args, name: str, cfg, key: str, default, cast):
    """命令行优先、其次配置、最后兜底。**唯一**的取值函数。"""
    value = getattr(args, name, None)
    if value is None:
        value = cfg.get(key, default)
    return cast(value)




#: 配方 YAML 的顶层键 → 训练配置点路径。`configs/train_<recipe>.yaml`
#: 是参数唯一来源；配方里的 `geometry` 整块直接覆盖 `train.pipeline.geometry`。
_RECIPE_TO_CFG = {
    "family": "train.family",
    "batch_size": "train.pipeline.batch_size",
    "eval_every": "train.pipeline.eval_every",
    "unified": "train.pipeline.unified",
    "densify": "train.pipeline.densify.enabled",
    "densify_every": "train.pipeline.densify.every",
    "densify_count": "train.pipeline.densify.budget",
    "densify_shares": "train.pipeline.densify.shares",
    "growth": "train.pipeline.growth",
    "stage": "train.pipeline.stage",
    "ssim_weight": "train.pipeline.ssim_weight",
    "lpips_weight": "train.pipeline.lpips_weight",
    "lpips_from": "train.pipeline.lpips_from",
    "alpha_weight": "train.pipeline.alpha_weight",
    "spill_weight": "train.pipeline.novel_view.spill_weight",
}


def load_recipe(name: str) -> dict:
    """读取 `configs/train_<name>.yaml`；入口只传 recipe 名，不传具体参数。"""
    import yaml

    path = REPO_ROOT / "configs" / f"train_{name}.yaml"
    if not path.is_file():
        raise SystemExit(f"[error] 找不到训练配方：{path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise SystemExit(f"[error] 配方必须是 mapping：{path}")
    return raw


def apply_recipe(cfg, recipe: dict) -> None:
    """把配方 YAML 合并进 cfg；CLI 仍可覆盖具体项。"""
    for key, path in _RECIPE_TO_CFG.items():
        if key not in recipe or recipe[key] is None:
            continue
        # avatar 的 `densify` 是子配置（由 shell 展开成 CLI），不是开关。
        if key == "densify" and isinstance(recipe[key], dict):
            continue
        cfg.set(path, recipe[key])
    if isinstance(recipe.get("geometry"), dict):
        cfg.set("train.pipeline.geometry", recipe["geometry"])

def build_settings(args, cfg) -> TrainSettings:
    """把 Namespace + Config 解析成 `TrainSettings`。

    Raises:
        SystemExit: 参数自相矛盾或缺少必填项（消息可执行）
    """
    from live3dgsavatar.config import resolve_data_dir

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
            "头+上半身合一请用 scripts/train_unified.py）")

    stage = str(_pick(args, "stage", cfg, "train.pipeline.stage", "base", str))
    if stage not in ("base", "hard_surface"):
        raise SystemExit(f"[error] 未知训练阶段：{stage!r}")

    # 家族是架构事实（拓扑/mask/扩展），不是实验参数；入口只声明名字。
    family_name = str(cfg.get("train.family", "base") or "base")
    family = get_family(family_name)
    if stage == "hard_surface" and not family.head_only:
        raise SystemExit(
            f"[error] {family.name} 是统一模型家族，不接受 --stage hard_surface；"
            "几何初始化只属于纯头层")

    init_path = (Path(args.init_ply).expanduser()
                 if args.init_ply is not None else None)
    if init_path is not None and not init_path.is_file():
        raise SystemExit(f"[error] --init-ply 不存在：{init_path}")

    if stage == "hard_surface" and args.model_config is None:
        # 该阶段从 UV/FLAME 初始化，不从旧 base 目录借结构配置
        model_cfg = REPO_ROOT / "configs" / "model.yaml"
    else:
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
    test_ratio = float(_pick(args, "test_ratio", cfg,
                             "train.pipeline.test_ratio", 0.3, float))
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
    lr_scale = float(args.lr_scale)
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

    avatar_section = cfg.get("train.pipeline.avatar", {}) or {}
    repair_schedule = (args.repair_schedule
                       or avatar_section.get("repair_schedule", "none"))
    repair_final_weight = float(_pick(
        args, "repair_final_weight", avatar_section,
        "repair_final_weight", 0.2, float))

    # mask 口径：家族默认 > 配置覆盖 > 命令行覆盖。统一模型必须 full。
    mask_block = cfg.get("train.pipeline.mask", {}) or {}
    mask_default = MaskSpec(kind=family.mask,
                            dilate=int(mask_block.get("dilate", 12)))
    mask_spec = MaskSpec.resolve(args, cfg, default=mask_default)
    if family.kind == "unified" and mask_spec.kind != "full":
        raise SystemExit(
            f"[error] {family.name} 必须用 full mask：躯干在 FLAME 网格外，"
            "surface 会把它整段排除")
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
        family=family.name, mask=mask_spec, outside_alpha=outside_alpha,
        layer=layer,
        stage=stage, iterations=iterations, batch_size=batch_size,
        blend_start=blend_start, test_ratio=test_ratio, eval_every=eval_every,
        eval_frames=eval_frames, save_every=save_every, patience=patience,
        min_delta=min_delta, workers=workers, lr_scale=lr_scale,
        seed=int(args.seed), early_stop_after=early_stop_after,
        early_metric=args.early_metric,
        mask_weight=mask_weight, ssim_weight=ssim_weight,
        lpips_weight=lpips_weight, lpips_from=lpips_from,
        alpha_weight=alpha_weight, repair_schedule=repair_schedule,
        repair_final_weight=repair_final_weight,
        repair_per_batch=args.repair_per_batch,
        surface_spill=surface["spill"], surface_margin=surface["margin"],
        surface_every=surface["every"], surface_point=surface["point"],
        surface_normal=surface["normal"], surface_scale=surface["scale"],
        surface_size=surface["size"], surface_iso=surface["iso"],
        surface_max_scale=surface["max_scale"],
        surface_outside=surface["outside"], surface_bg=surface["bg"],
        init_ply_for_hard=bool(args.resume_hard),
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
