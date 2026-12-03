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


class ParamSnapshot:
    """把一批参数**钉死**：构造时拍快照，之后每步写回。

    为什么不是"只清梯度"（`RowFreezer`）：Adam 的动量会把**第一步**的梯度残留
    继续推几百步 —— 实测头部尺度的 log 值能漂 0.5（3 mm 变 5 mm、36 mm 变 60 mm），
    于是"头部冻结"名不副实，卡尺度这类实验会被污染。冻结要的是"一格都不动"。

    Args:
        avatar: 高斯模型
        mask: `[N]` bool（行）或同长布尔（列）
        names: 参数名；`[N,C]` 按行、`[K,N,C]` 按列
        axis: 0 = 行（`[N,C]`），1 = 列（`[K,N,C]`）
    """

    def __init__(self, avatar, mask: torch.Tensor, names: Sequence[str],
                 *, axis: int = 0) -> None:
        self.avatar = avatar
        self.mask = mask.to(torch.bool).clone()
        self.names = tuple(names)
        self.axis = int(axis)
        self.values: dict[str, torch.Tensor] = {}
        for name in self.names:
            param = getattr(avatar, name, None)
            if param is None:
                continue
            data = param.data
            if self.axis == 0:
                self.values[name] = data[self.mask].clone()
            else:
                self.values[name] = data[:, self.mask].clone()

    @property
    def count(self) -> int:
        return int(self.mask.sum())

    def __call__(self, avatar=None) -> None:
        avatar = self.avatar if avatar is None else avatar
        with torch.no_grad():
            for name, value in self.values.items():
                data = getattr(avatar, name).data
                if self.axis == 0:
                    data[self.mask] = value
                else:
                    data[:, self.mask] = value


class ScaleCap:
    """把高斯的**线性尺度**投影回上限；`0` 表示该轴不限制。

    为什么值得卡尺度：大高斯是"用少量参数盖住一片"的偷懒手段 —— 一个 3 cm 的
    盘片能盖住整条领口，代价是在侧视角糊成一团、也学不到纹理。卡住规模之后，
    模型只能靠**更多小高斯**去覆盖，那才是"生长"该有的样子（`docs/GROWTH.md`）。

    作用在**激活后**的尺度上（`exp(scaling)`）；高斯的局部三维是
    （切向 x, 切向 y, 法向 z），所以切向与法向分开给上限。

    Args:
        tangent: 切向（x/y 轴）上限（米）
        normal: 法向上限（米）
        mask: 可选 `[N]` 布尔，只约束这批行
    """

    def __init__(self, tangent: float, normal: float,
                 mask: torch.Tensor | None = None,
                 avatar: object | None = None) -> None:
        self.avatar = avatar
        self.tangent = float(tangent)
        self.normal = float(normal)
        self.mask = mask
        self.clipped = 0

    @property
    def enabled(self) -> bool:
        return self.tangent > 0 or self.normal > 0

    def cap_tensor(self, like: torch.Tensor) -> torch.Tensor:
        """`[3]` 的三轴上界（0 → 不限制，用 inf）。"""
        t = self.tangent if self.tangent > 0 else float("inf")
        n = self.normal if self.normal > 0 else float("inf")
        return torch.tensor([t, t, n], dtype=like.dtype, device=like.device)

    def __call__(self, avatar=None) -> None:
        if not self.enabled:
            return
        avatar = self.avatar if avatar is None else avatar
        if avatar is None:
            raise TypeError("ScaleCap 需要 avatar（构造时给，或调用时传）")
        with torch.no_grad():
            scale = avatar.scaling.data.exp()
            cap = self.cap_tensor(scale)
            new = torch.minimum(scale, cap)
            if self.mask is not None:
                m = self.mask.to(device=scale.device).unsqueeze(-1)
                self.clipped = int((m & (new < scale)).sum())
                new = torch.where(m, new, scale)
            else:
                self.clipped = int((new < scale).any(dim=-1).sum())
            avatar.scaling.data.copy_(new.log())


class NormalOffsetFreeze:
    """把切空间偏移的**法向分量**钉在 0：只允许高斯沿表面滑动。

    `xyz` 是绑在三角形切空间里的偏移 `(x, y, z)`，z 就是离开网格的方向。
    不约束时，高斯会为了压暗轮廓外的背景一路往外漂（实测纯头 base 偏移中位数
    20 mm、最大 271 mm）：正面还像样，视角一转就是一层"雾"，侧面还多出一张
    重影脸。钉住法向之后，几何只能是贴在 FLAME 表面上的一层 —— 这正是"贴片"
    的行为，而且与数据集无关（不依赖尺度上限，也不依赖头发怎么长）。

    只钉 `xyz`；形变基 `xyz_b` 不动（表情变化时仍允许表面细节起伏）。

    Args:
        avatar: 高斯模型
        mask: 可选 `[N]` 布尔，只钉这批行
    """

    def __init__(self, avatar=None, mask: torch.Tensor | None = None) -> None:
        self.avatar = avatar
        self.mask = mask
        self.pinned = 0
        self.max_before = 0.0

    def __call__(self, avatar=None) -> None:
        avatar = self.avatar if avatar is None else avatar
        if avatar is None:
            raise TypeError("NormalOffsetFreeze 需要 avatar（构造时给，或调用时传）")
        with torch.no_grad():
            z = avatar.xyz.data[..., 2]
            if self.mask is not None:
                m = self.mask.to(device=z.device)
                self.pinned = int((m & (z != 0)).sum())
                self.max_before = float(z[m].abs().max()) if bool(m.any()) else 0.0
                z[m] = 0.0
            else:
                self.pinned = int((z != 0).sum())
                self.max_before = float(z.abs().max()) if z.numel() else 0.0
                z.zero_()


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
