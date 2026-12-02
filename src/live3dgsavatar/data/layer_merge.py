"""把"头层 + 躯干层"两个模型合并成一个（**一份参数、一套复合拓扑**）。

合并规则（只有三条，都是必须的）：

1. **高斯直接拼接**，躯干层在后 —— 高斯没有顺序语义，只有各自的 `face_id`。
2. **躯干层的 `face_id` 加 `n_flame_faces`** —— 因为它原来绑在躯干模板自己的
   面表上（0..1199），而复合拓扑里躯干段从 FLAME 面数之后开始。
3. **躯干层的形变基清零**（`xyz_b` / `rotation_b` / `color_b`）—— 躯干逐帧静止，
   它不需要任何基；留着反而会被头层的权重投影 MLP 驱动（同一个 MLP 服务所有
   高斯），把静态躯干带动起来。

`tex_size` 决定容量上限（`tex_size² ≥ 高斯数`），合并后要放大；除此之外结构
（基数量、MLP、SH 阶数）沿用头层。
"""

from __future__ import annotations

import math

__all__ = ["merge_avatar_pair"]


def merge_avatar_pair(head, torso, *, n_flame_faces: int, tex_size: int | None = None):
    """合并两个 `GaussianAvatar`。

    Args:
        head: 头层（绑 FLAME 拓扑）
        torso: 躯干层（绑静态子网格拓扑）
        n_flame_faces: FLAME 面数；躯干层的 `face_id` 会整体后移这么多
        tex_size: 输出结构的 UV 边长；默认取"能装下总数的最小 4 的倍数"

    Returns:
        新的 `GaussianAvatar`（CPU，`weight_module` 复制自头层）
    """
    import torch  # noqa: PLC0415

    from ..core.avatar import AvatarConfig, GaussianAvatar  # noqa: PLC0415
    from ..core.deform.bind import Binding  # noqa: PLC0415

    n_head = int(head.xyz.shape[0])
    n_torso = int(torso.xyz.shape[0])
    n_total = n_head + n_torso
    if tex_size is None:
        side = int(math.ceil(math.sqrt(n_total)))
        tex_size = int(math.ceil(side / 4.0)) * 4
    if int(tex_size) ** 2 < n_total:
        raise ValueError(
            f"tex_size={tex_size} 容不下 {n_total} 个高斯（上限 {int(tex_size) ** 2}）")
    if (head.config.num_basis_blend != torso.config.num_basis_blend
            or head.config.num_basis_in != torso.config.num_basis_in):
        raise ValueError("两层的基维度不一致，无法共用同一个权重投影 MLP")

    face_id = torch.cat([
        head.binding_face_id.long().cpu(),
        torso.binding_face_id.long().cpu() + int(n_flame_faces),
    ], dim=0)
    bary = torch.cat([head.binding_face_bary.cpu(),
                      torso.binding_face_bary.cpu()], dim=0)
    binding = Binding(face_id=face_id, face_bary=bary,
                      valid_mask=torch.ones(face_id.shape[0], dtype=torch.bool))

    cfg = head.config
    config = AvatarConfig(
        tex_size=int(tex_size),
        num_basis_in=int(cfg.num_basis_in),
        num_basis_blend=int(cfg.num_basis_blend),
        mlp_hidden=tuple(cfg.mlp_hidden),
        use_weight_proj=bool(cfg.use_weight_proj),
        init_opacity=float(cfg.init_opacity),
        init_scaling=float(cfg.init_scaling),
        init_scale_tangent=cfg.init_scale_tangent,
        init_scale_normal=cfg.init_scale_normal,
        sh_degree=int(cfg.sh_degree),
    )
    merged = GaussianAvatar(config, binding)
    with torch.no_grad():
        for name in ("xyz", "opacity", "scaling", "rotation", "color"):
            setattr(merged, name, torch.nn.Parameter(torch.cat(
                [getattr(head, name).detach().cpu(),
                 getattr(torso, name).detach().cpu()], dim=0)))
        for name in ("xyz_b", "rotation_b", "color_b"):
            hb = getattr(head, name).detach().cpu()
            zb = torch.zeros_like(getattr(torso, name).detach().cpu())
            setattr(merged, name, torch.nn.Parameter(torch.cat([hb, zb], dim=1)))
        merged.weight_module.load_state_dict(
            {k: v.cpu() for k, v in head.weight_module.state_dict().items()})
    return merged
