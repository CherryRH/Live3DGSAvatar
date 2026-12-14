"""统一模型的训练设置。

**不重写一遍通用参数**：`--iterations`、`--eval-every`、`--ssim-weight` 等在
`pipeline.settings.build_settings` 里只会被解析一次，这里直接拿那份
`TrainSettings`；统一模型额外的只有两类：

1. 静态子网格（`static_mesh.npz`）从哪来
2. 策略开关（归属、区域损失系数、配额加密）

默认值只在 `configs/train.yaml` 的 `train.pipeline.unified` 块里，命令行覆盖。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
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
    #: 分裂候选的偏移上限（米）。**不要**用默认的 8 cm：那等于允许给已经漂到
    #: 轮廓外的高斯再发副本，越分越飘（实测头段 p99 52 → 73 mm）。
    max_offset_m: float = 0.008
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
    #: E1：整块冻结 avatar 初始化来的头（几何/颜色/不透明度/基）。
    head_freeze: bool = False
    #: 训练损失的像素域：full | inside | outside。
    #: outside = 只在 surface 外算颜色，用于 H 冻结、只训 O 的 E1。
    loss_domain: str = "full"
    #: 允许躯干的几何（xyz/scaling/rotation）继续学。形变基仍然冻结 ——
    #: 躯干是静态几何，跟着头姿动就穿帮。用于对比"管子能不能长成更立体的形状"。
    free_static_geometry: bool = False
    ownership: bool = True
    ownership_scale: float = 0.5
    region_coefs: tuple[float, float, float] = (1.0, 0.0, 1.0)
    #: alpha 直接监督的权重（向 GT 前景回归）。统一模型默认 0.1：
    #: 没有它，漂到轮廓外的高斯会被 L1 训练成"画背景"，视觉上是一圈彩色漂浮点。
    alpha_weight: float = 0.1
    #: 每步把切空间偏移拉回该半径（毫米）；0 = 不限制。
    #: 没有上限时偏移会一路漂（纯头模型实测中位数 16 mm），轮廓外的高斯还会
    #: 被训练成"画背景"，视觉上就是一圈彩色漂浮点。
    offset_cap_mm: float = 0.0
    densify: DensifySettings = field(default_factory=DensifySettings)


@dataclass(frozen=True)
class UnifiedMechanisms:
    """统一模型显式启用的机制。

    默认只保留：L1、alpha、ownership、静态段冻结、full mask。
    geometry_reg 是实验开关（只对 O）；novel-view/repair/surface-mask/
    data-region 关闭，避免和 H/O 解耦实验混在一起；`hair` 另见 HairSettings。
    """

    l1: bool = True
    ssim: bool = False
    lpips: bool = False
    alpha: bool = True
    geometry_reg: bool = False
    novel_view: bool = False
    repairs: bool = False
    surface_mask: bool = False
    region_masks: bool = False
    head_turn: bool = False


@dataclass(frozen=True)
class TorsoLossSettings:
    """躯干单独监督：只渲 O，再在 outside 域内算 L1/SSIM。

    与整幅 L1 的区别是梯度不经过头层（H 已冻结，但 O-only 渲染也去掉了
    H 在边缘的 spill）；用于验证"单独监督躯干"是否能改善布料纹理。
    """

    enabled: bool = False
    l1: float = 1.0
    ssim: float = 0.0


@dataclass(frozen=True)
class HairSettings:
    """头发的扩展点（当前只声明，不参与训练）。

    hair 必须跟头姿、但不跟表情基；这需要独立的 head-rigid 绑定，不能复用
    FLAME 绑定（FLAME 绑定会被表情驱动），也不能复用 detached（世界坐标，
    根本不跟头）。在实现之前保持 ``enabled=False``，避免“看起来支持”。
    """

    enabled: bool = False
    mode: str = "rigid"


@dataclass(frozen=True)
class UnifiedSettings:
    """一次统一模型训练的全部输入。"""

    train: TrainSettings
    #: 复合拓扑里的静态子网格（`static_mesh.npz`）；None 表示没找到
    static_mesh: Path | None = None
    policy: UnifiedPolicy = field(default_factory=UnifiedPolicy)
    hair: HairSettings = field(default_factory=HairSettings)
    mechanisms: UnifiedMechanisms = field(default_factory=UnifiedMechanisms)
    torso_loss: TorsoLossSettings = field(default_factory=TorsoLossSettings)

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
    from experiments.torso.static_layer import resolve_static_mesh as _find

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
        max_offset_m=float(d.get("max_offset_mm", 8.0)) / 1000.0,
        mode=str(getattr(args, "densify_split_mode", None) or d.get("mode", "copy")),
        jitter=float(getattr(args, "densify_split_jitter", None)
                     or d.get("jitter", 0.8)),
        capacity=(int(args.densify_max) if getattr(args, "densify_max", None)
                  else None))


def _resolve_alpha(args, block: dict, fallback: float) -> float:
    """alpha 权重：命令行 > 统一模型的配置块 > 通用配置。"""
    if getattr(args, "alpha_weight", None) is not None:
        return float(args.alpha_weight)
    return float(block.get("alpha_weight", fallback))


def build_unified_settings(args, cfg) -> UnifiedSettings:
    """解析设置；把 work 写回 `cfg`，后续 `load_scene` 才认同一个拓扑。"""
    cfg.set("train.family", "unified")
    # 复合拓扑在 FLAME 网格外，surface mask 会把躯干整段排掉；
    # 内核默认不再按 family 给 full，这里显式定口径。
    mask = dict(cfg.get("train.pipeline.mask", {}) or {})
    mask.setdefault("kind", "full")
    cfg.set("train.pipeline.mask", mask)
    train = build_settings(args, cfg)
    # 场景拓扑必须跟这次训的 work 一致（这里 work 目录本身就带 static_mesh.npz，
    # 模型结构也从它取），不写回去 render/评测侧会按别的 work 载拓扑。
    cfg.set("work_name", train.work)
    block = dict(cfg.get(UNIFIED_KEY, {}) or {})
    # 加密参数的顶层块由配方提供（shell 也要读），统一模型只消费它。
    top_dens = cfg.get("train.pipeline.densify", {}) or {}
    if isinstance(top_dens, bool):
        top_dens = {"enabled": top_dens}
    merged_dens = dict(top_dens)
    merged_dens.update(block.get("densify", {}) or {})
    block["densify"] = merged_dens
    mesh = resolve_static_mesh(models_dir=train.models_dir,
                               subject=train.subject, work=train.work,
                               explicit=getattr(args, "static_mesh", None))

    coefs = getattr(args, "region_coefs", None) or block.get("region_coefs")
    ownership = bool(block.get("ownership", True))
    head_freeze = bool(getattr(args, "freeze_head", False)
                       or block.get("head_freeze", False))
    loss_domain = str(getattr(args, "loss_domain", None)
                      or block.get("loss_domain", "full"))
    if loss_domain not in ("full", "inside", "outside"):
        raise SystemExit(
            f"[error] loss_domain 只能是 full/inside/outside，实际 {loss_domain!r}")
    if getattr(args, "no_ownership", False):
        ownership = False
    hair_block = block.get("hair", {}) or {}
    hair = HairSettings(enabled=bool(hair_block.get("enabled", False)),
                       mode=str(hair_block.get("mode", "rigid")))
    if hair.enabled:
        raise SystemExit(
            "[error] hair.enabled=true 目前没有实现：需要 head-rigid 绑定"
            "（跟头姿、不跟表情基），不能复用 FLAME 绑定或 detached")

    mech_block = block.get("mechanisms", {}) or {}
    mech = UnifiedMechanisms(
        l1=bool(mech_block.get("l1", True)),
        ssim=bool(mech_block.get("ssim", False)),
        lpips=bool(mech_block.get("lpips", False)),
        alpha=bool(mech_block.get("alpha", True)),
        geometry_reg=bool(mech_block.get("geometry_reg", False)),
        novel_view=bool(mech_block.get("novel_view", False)),
        repairs=bool(mech_block.get("repairs", False)),
        surface_mask=bool(mech_block.get("surface_mask", False)),
        region_masks=bool(mech_block.get("region_masks", False)),
        head_turn=bool(mech_block.get("head_turn", False)),
    )
    for key in ("ssim", "lpips", "novel_view", "repairs",
                "surface_mask", "region_masks", "head_turn"):
        if bool(getattr(mech, key)):
            raise SystemExit(
                f"[error] unified.mechanisms.{key}=true 当前阶段不启用；"
                "先在 E0/E1 中把 H/O 解耦跑通")
    torso_block = block.get("torso_loss", {}) or {}
    torso_loss = TorsoLossSettings(
        enabled=bool(torso_block.get("enabled", False)),
        l1=float(torso_block.get("l1", 1.0)),
        ssim=float(torso_block.get("ssim", 0.0)))
    if torso_loss.enabled and not (head_freeze and loss_domain == "outside"):
        raise SystemExit(
            "[error] unified.torso_loss 目前只支持 E1（head_freeze=true + "
            "loss_domain=outside）")
    if not mech.l1 or not mech.alpha:
        raise SystemExit(
            "[error] unified 当前必须保留 l1/alpha；"
            "否则实验变量无法和 H/O 解耦区分")
    if train.regions.enabled:
        raise SystemExit(
            "[error] unified 当前不使用数据侧区域掩码（--regions）；"
            "归属由 ownership 提供")
    if train.lpips_weight > 0:
        raise SystemExit(
            "[error] unified 当前不启用 LPIPS；请把 lpips 权重置 0")

    # 关闭旧路径的变量：novel-view/lpips/data-region 一律不进入 unified。
    # 选模仍用组合分（SSIM/LPIPS 只在验证时算，不进入训练梯度）。
    train = replace(train, nv_enabled=False, nv_spill=0.0, nv_hole=0.0,
                    lpips_weight=0.0, ssim_weight=0.0,
                    regions=replace(train.regions, enabled=False))

    policy = UnifiedPolicy(
        freeze_static=not bool(getattr(args, "no_freeze_static", False)),
        head_freeze=head_freeze,
        loss_domain=loss_domain,
        free_static_geometry=bool(getattr(args, "free_static_geometry", False)
                                  or cfg.get("train.pipeline.free_static_geometry",
                                             False)),
        ownership=ownership,
        ownership_scale=float(getattr(args, "ownership_scale", None)
                              or block.get("ownership_scale", 0.5)),
        region_coefs=(tuple(float(c) for c in coefs) if coefs
                      else (1.0, 0.0, 1.0)),
        alpha_weight=_resolve_alpha(args, block, train.alpha_weight),
        offset_cap_mm=float(getattr(args, "offset_cap_mm", None)
                            if getattr(args, "offset_cap_mm", None) is not None
                            else block.get("offset_cap_mm", 0.0)),
        densify=_densify_settings(block, args))
    return UnifiedSettings(train=train, static_mesh=mesh, policy=policy,
                           hair=hair, mechanisms=mech, torso_loss=torso_loss)
