"""统一模型的训练设置。

**不重写一遍通用参数**：`--iterations`、`--eval-every`、`--ssim-weight` 等在
`pipeline.settings.build_settings` 里只会被解析一次，这里直接拿那份
`TrainSettings`；统一模型额外的只有两类：

1. 静态子网格（`static_mesh.npz`）从哪来
2. 策略开关（今天只有"静态段能不能动"）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from live3dgsavatar.pipeline.settings import TrainSettings, build_settings


@dataclass(frozen=True)
class UnifiedPolicy:
    """一个集合里"谁属于谁、谁可以动"。

    Attributes:
        freeze_static: 绑在静态躯干上的行是否只学颜色/不透明度（默认是）。
            关掉（`--no-freeze-static`）用于 A/B：放开几何后管子会被位置类
            学习率推得发毛（肩上一片白色拉丝），所以默认冻结。
        static_free: 静态段**保留**梯度的参数名。默认只留 `color/opacity`，
            即"这层已经收敛过，只补外观"。
    """

    freeze_static: bool = True
    static_free: tuple[str, ...] = ("color", "opacity")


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


def build_unified_settings(args, cfg) -> UnifiedSettings:
    """解析设置；把 work 写回 `cfg`，后续 `load_scene` 才认同一个拓扑。"""
    train = build_settings(args, cfg)
    # 场景拓扑必须跟这次训的 work 一致（这里 work 目录本身就带 static_mesh.npz，
    # 模型结构也从它取），不写回去 render/评测侧会按别的 work 载拓扑。
    cfg.set("work_name", train.work)
    mesh = resolve_static_mesh(models_dir=train.models_dir,
                               subject=train.subject, work=train.work,
                               explicit=getattr(args, "static_mesh", None))
    policy = UnifiedPolicy(
        freeze_static=not bool(getattr(args, "no_freeze_static", False)))
    return UnifiedSettings(train=train, static_mesh=mesh, policy=policy)
