"""统一模型的训练设置。

**不重写一遍通用参数**：`--iterations`、`--eval-every`、`--ssim-weight` 等在
`pipeline.settings.build_settings` 里只会被解析一次，这里直接拿那份
`TrainSettings`；统一模型额外的只有两类：

1. 静态子网格（`static_mesh.npz`）从哪来
2. 策略开关（归属、区域损失系数、配额加密）

默认值只在 `configs/train.yaml` 的 `train.pipeline.unified` 块里，命令行覆盖。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from live3dgsavatar.pipeline.settings import TrainSettings, build_settings

#: 统一模型策略在配置里的位置
UNIFIED_KEY = "train.pipeline.unified"


@dataclass(frozen=True)
class DensifySettings:
    """区域配额的加密（剪掉没在画的名额 → 分给残差大的区域）。"""

    enabled: bool = False
    every: int = 500
    #: 每轮最多挪动多少个名额
    budget: int = 3000
    #: 目标容量占比 `(头, 躯干)`；None = 按两块归一化损失自动定
    shares: tuple[float, float] | None = None
    #: 自动配额时的指数（`share ∝ loss**alpha`）
    alpha: float = 1.0
    prune_opacity: float = 0.01
    prune_usage_frac: float = 0.05
    mode: str = "copy"
    jitter: float = 0.8
    #: 容量上限；None = 由模型的 `tex_size²` 决定
    capacity: int | None = None


@dataclass(frozen=True)
class UnifiedPolicy:
    """一个集合里"谁属于谁、谁可以动、名额怎么分"。

    Attributes:
        freeze_static: 绑在静态躯干上的行是否只学颜色/不透明度（默认是）。
            关掉（`--no-freeze-static`）用于 A/B：放开几何后管子会被位置类
            学习率推得发毛（肩上一片白色拉丝），所以默认冻结。
        ownership: 归属由**渲染导出**（逐像素）而不是读数据侧掩码。
        ownership_scale: 归属图分辨率比例。
        region_coefs: `(head, collar, torso)` 区域损失系数；collar 恒 0 ——
            没有独立颈带，交界处靠归属概率自己淡出。
        densify: 配额加密设置。
    """

    freeze_static: bool = True
    ownership: bool = True
    ownership_scale: float = 0.5
    region_coefs: tuple[float, float, float] = (1.0, 0.0, 1.0)
    densify: DensifySettings = field(default_factory=DensifySettings)


@dataclass(frozen=True)
class UnifiedSettings:
    """一次统一模型训练的全部输入。"""

    train: TrainSettings
    #: 复合拓扑里的静态子网格（`static_mesh.npz`）；None 表示没找到
    static_mesh: Path | None = None
    policy: UnifiedPolicy = field(default_factory=UnifiedPolicy)

    def require_static_mesh(self) -> Path:
        """没有静态网格就不是"统一模型" —— 明确报错，别静默退化成纯头。"""
        if self.static_mesh is None:
            raise SystemExit(
                "[error] 没找到静态子网格（static_mesh.npz），无法建复合拓扑。\n"
                "         统一模型要从合并模型（如 models/<对象>/layered）出发：\n"
                "           bash scripts/merge_avatar_layers.py --subject <对象>\n"
                "         或显式给 --static-mesh <path>")
        return self.static_mesh


def resolve_static_mesh(*, models_dir: Path, subject: str, work: str,
                        explicit: Path | None = None) -> Path | None:
    """静态子网格：显式路径 > 本次 work 目录里的 `static_mesh.npz`。"""
    from live3dgsavatar.data.static_layer import resolve_static_mesh as _find

    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise SystemExit(f"[error] --static-mesh 不存在：{path}")
        return path
    return _find(Path(models_dir) / subject / work)


def _densify_settings(block: dict, args) -> DensifySettings:
    """`configs/train.yaml` 的 `densify` 块 + 命令行覆盖。"""
    d = block.get("densify", {}) or {}
    shares = d.get("shares")
    if getattr(args, "densify_shares", None):
        shares = tuple(float(v) for v in args.densify_shares)
    enabled = bool(d.get("enabled", False)) or bool(getattr(args, "densify", False))
    if getattr(args, "no_densify", False):
        enabled = False
    return DensifySettings(
        enabled=enabled,
        every=int(getattr(args, "densify_every", None) or d.get("every", 500)),
        budget=int(getattr(args, "densify_count", None) or d.get("budget", 3000)),
        shares=(tuple(float(v) for v in shares) if shares else None),
        alpha=float(getattr(args, "densify_alpha", None) or d.get("alpha", 1.0)),
        prune_opacity=float(getattr(args, "densify_prune_opacity", None)
                            or d.get("prune_opacity", 0.01)),
        prune_usage_frac=float(d.get("prune_usage_frac", 0.05)),
        mode=str(getattr(args, "densify_split_mode", None) or d.get("mode", "copy")),
        jitter=float(getattr(args, "densify_split_jitter", None)
                     or d.get("jitter", 0.8)),
        capacity=(int(args.densify_max) if getattr(args, "densify_max", None)
                  else None))


def build_unified_settings(args, cfg) -> UnifiedSettings:
    """解析设置；把 work 写回 `cfg`，后续 `load_scene` 才认同一个拓扑。"""
    train = build_settings(args, cfg)
    # 场景拓扑必须跟这次训的 work 一致（这里 work 目录本身就带 static_mesh.npz，
    # 模型结构也从它取），不写回去 render/评测侧会按别的 work 载拓扑。
    cfg.set("work_name", train.work)
    block = cfg.get(UNIFIED_KEY, {}) or {}
    mesh = resolve_static_mesh(models_dir=train.models_dir,
                               subject=train.subject, work=train.work,
                               explicit=getattr(args, "static_mesh", None))

    coefs = getattr(args, "region_coefs", None) or block.get("region_coefs")
    ownership = bool(block.get("ownership", True))
    if getattr(args, "no_ownership", False):
        ownership = False
    policy = UnifiedPolicy(
        freeze_static=not bool(getattr(args, "no_freeze_static", False)),
        ownership=ownership,
        ownership_scale=float(getattr(args, "ownership_scale", None)
                              or block.get("ownership_scale", 0.5)),
        region_coefs=(tuple(float(c) for c in coefs) if coefs
                      else (1.0, 0.0, 1.0)),
        densify=_densify_settings(block, args))
    return UnifiedSettings(train=train, static_mesh=mesh, policy=policy)
