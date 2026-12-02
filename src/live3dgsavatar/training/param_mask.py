"""参数行掩码：按"这一行属于谁"冻结一部分高斯。

一个高斯集里混着多种归属时（统一模型：FLAME 头 + 静态躯干），训练策略要能
**只对某一类高斯生效**。这里提供最底层的三个动作，策略层（`unified.policy`）
在此基础上组合：

- `static_rows`：绑在静态子网格上的行
- `zero_row_grads` / `zero_column_grads`：把某类行的梯度清零
- `RowFreezer`：缓存掩码、每步清零（高斯数变化时自动重建）

⚠️ 冻结用的是"梯度清零"而不是 `requires_grad=False`：加密封裂会给集合追加
行、`prune` 会删行，`Parameter` 对象整个被替换（见 `avatar.split_unified`），
设死的 `requires_grad` 会跟着旧张量一起丢掉。清零梯度在重排后依然成立。
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch

#: 逐高斯的参数：`[N, C]`，行是高斯
ROW_PARAMS: tuple[str, ...] = ("xyz", "scaling", "rotation")
#: 逐高斯 × 形变基的参数：`[K, N, C]`，**列**是高斯
COLUMN_PARAMS: tuple[str, ...] = ("xyz_b", "rotation_b", "color_b")


def static_rows(binding_face_id: torch.Tensor, n_flame_faces: int) -> torch.Tensor:
    """哪些高斯绑在静态子网格上（复合拓扑里排在 FLAME 面之后）。

    Args:
        binding_face_id: `[N]` 每个高斯绑定的三角形下标
        n_flame_faces: FLAME（头）部分的三角形数；其后都是静态段

    Returns:
        `[N]` 的布尔掩码，`True` = 这一行属于静态段
    """
    if int(n_flame_faces) < 0:
        raise ValueError(f"n_flame_faces 不能为负，实际 {n_flame_faces}")
    return binding_face_id >= int(n_flame_faces)


def zero_row_grads(avatar, mask: torch.Tensor,
                   names: Sequence[str] = ROW_PARAMS) -> int:
    """把 `[N, C]` 这类参数在 `mask` 行上的梯度清零。

    Returns:
        实际被清掉梯度的参数个数（梯度为 `None` 的不算）
    """
    touched = 0
    for name in names:
        param = getattr(avatar, name, None)
        grad = getattr(param, "grad", None)
        if grad is None:
            continue
        grad[mask] = 0
        touched += 1
    return touched


def zero_column_grads(avatar, mask: torch.Tensor,
                      names: Sequence[str] = COLUMN_PARAMS) -> int:
    """把 `[K, N, ...]` 这类参数在 `mask` 列上的梯度清零。"""
    touched = 0
    for name in names:
        param = getattr(avatar, name, None)
        grad = getattr(param, "grad", None)
        if grad is None:
            continue
        grad[:, mask] = 0
        touched += 1
    return touched


def freeze_rows(avatar, mask: torch.Tensor,
                row_names: Sequence[str] = ROW_PARAMS,
                column_names: Sequence[str] = COLUMN_PARAMS) -> int:
    """行梯度 + 列梯度一起清零（静态段：几何与形变基都不该动）。"""
    return (zero_row_grads(avatar, mask, row_names)
            + zero_column_grads(avatar, mask, column_names))


class RowFreezer:
    """每步清零某类行的梯度；掩码在高斯数变化时重建。

    加密封裂会改变集合大小（`split_unified` / `prune_unified` 会替换整个
    `Parameter`），所以掩码**不能**在构造时算一次就算完：这里以
    `num_gaussians` 为版本号缓存。

    Args:
        avatar: 高斯模型（读 `num_gaussians` 与参数梯度）
        mask_fn: `(avatar) -> [N] bool`，按当前集合算行掩码
        row_names / column_names: 要清零的参数名
        on_rebuild: 掩码重建时回调 `(mask)`，用于打印统计
    """

    def __init__(self, avatar, mask_fn: Callable[[object], torch.Tensor], *,
                 row_names: Sequence[str] = ROW_PARAMS,
                 column_names: Sequence[str] = COLUMN_PARAMS,
                 on_rebuild: Callable[[torch.Tensor], None] | None = None) -> None:
        self.avatar = avatar
        self.mask_fn = mask_fn
        self.row_names = tuple(row_names)
        self.column_names = tuple(column_names)
        self.on_rebuild = on_rebuild
        self._n = -1
        self._mask: torch.Tensor | None = None

    @property
    def mask(self) -> torch.Tensor:
        n = int(self.avatar.num_gaussians)
        if self._mask is None or n != self._n:
            self._mask = self.mask_fn(self.avatar)
            self._n = n
            if self.on_rebuild is not None:
                self.on_rebuild(self._mask)
        return self._mask

    def __call__(self) -> None:
        freeze_rows(self.avatar, self.mask, self.row_names, self.column_names)

    @property
    def count(self) -> int:
        return int(self.mask.sum())


def chain(*steps: Callable[[], None] | None) -> Callable[[], None] | None:
    """把多个"每步之后"的回调串成一个（`None` 自动跳过）。"""
    live = [s for s in steps if s is not None]
    if not live:
        return None
    if len(live) == 1:
        return live[0]

    def post_step() -> None:
        for step in live:
            step()

    return post_step


class OffsetCap:
    """把切空间偏移投影回半径 `cap` 之内（每步一次）。

    基态位置由绑定面决定，`xyz` 只是**偏移**。没有上限时它会一路漂：落在
    轮廓外的半透明高斯能略微降低背景 L1，于是被奖励着往外跑（实测纯头模型
    偏移中位数 16 mm、最大 161 mm，视觉上就是一圈漂浮的"雾"）。

    `hard_surface` 阶段的 `offset_guard` 是同一件事，这里抽出来给别的阶段复用。

    Args:
        cap: 半径（米）；`<= 0` 表示不限制
        mask: 可选 `[N]` 布尔，只对这批行生效（例如只约束头部）
    """

    def __init__(self, cap: float, mask: torch.Tensor | None = None) -> None:
        self.cap = float(cap)
        self.mask = mask
        self.clipped = 0

    @property
    def enabled(self) -> bool:
        return self.cap > 0

    def __call__(self, avatar) -> None:
        if not self.enabled:
            return
        with torch.no_grad():
            n = avatar.xyz.data.norm(dim=-1, keepdim=True)
            f = (self.cap / n.clamp_min(1e-8)).clamp(max=1.0)
            if self.mask is not None:
                f = torch.where(self.mask.unsqueeze(-1), f,
                                torch.ones_like(f))
                self.clipped = int((self.mask & (f < 1.0).squeeze(-1)).sum())
            else:
                self.clipped = int((f < 1.0).sum())
            avatar.xyz.data.mul_(f)
