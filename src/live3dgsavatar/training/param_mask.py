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
    """把高斯的**线性尺度**投影回上下限；`0` 表示该轴不限制。

    为什么值得卡尺度：大高斯是"用少量参数盖住一片"的偷懒手段 —— 一个 3 cm 的
    盘片能盖住整条领口，代价是在侧视角糊成一团、也学不到纹理。卡住规模之后，
    模型只能靠**更多小高斯**去覆盖，那才是"生长"该有的样子（`docs/GROWTH.md`）。

    作用在**激活后**的尺度上（`exp(scaling)`）；高斯的局部三维是
    （切向 x, 切向 y, 法向 z），所以切向与法向分开给上下限。

    Args:
        tangent: 切向（x/y 轴）上限（米）
        normal: 法向上限（米）
        min_tangent: 切向下限（米；0 = 不限制）
        min_normal: 法向下限（米；0 = 不限制）
        mask: 可选 `[N]` 布尔，只约束这批行
    """

    def __init__(self, tangent: float, normal: float,
                 mask: torch.Tensor | None = None,
                 avatar: object | None = None,
                 min_tangent: float = 0.0,
                 min_normal: float = 0.0) -> None:
        self.avatar = avatar
        self.tangent = float(tangent)
        self.normal = float(normal)
        self.min_tangent = float(min_tangent)
        self.min_normal = float(min_normal)
        if (self.tangent > 0 and self.min_tangent > 0
                and self.min_tangent > self.tangent):
            raise ValueError(
                f"切向下限 {self.min_tangent:g} 大于上限 {self.tangent:g}")
        if (self.normal > 0 and self.min_normal > 0
                and self.min_normal > self.normal):
            raise ValueError(
                f"法向下限 {self.min_normal:g} 大于上限 {self.normal:g}")
        self.mask = mask
        self.clipped = 0
        self.floor_clipped = 0

    @property
    def enabled(self) -> bool:
        return (self.tangent > 0 or self.normal > 0
                or self.min_tangent > 0 or self.min_normal > 0)

    def cap_tensor(self, like: torch.Tensor) -> torch.Tensor:
        """`[3]` 的三轴上界（0 → 不限制，用 inf）。"""
        t = self.tangent if self.tangent > 0 else float("inf")
        n = self.normal if self.normal > 0 else float("inf")
        return torch.tensor([t, t, n], dtype=like.dtype, device=like.device)

    def floor_tensor(self, like: torch.Tensor) -> torch.Tensor:
        """`[3]` 的三轴下界（0 → 不限制，用 0）。"""
        t = self.min_tangent if self.min_tangent > 0 else 0.0
        n = self.min_normal if self.min_normal > 0 else 0.0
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
            floor = self.floor_tensor(scale)
            new = torch.minimum(torch.maximum(scale, floor), cap)
            upper_hit = (scale > cap).any(dim=-1)
            lower_hit = (scale < floor).any(dim=-1)
            if self.mask is not None:
                m = self.mask.to(device=scale.device).unsqueeze(-1)
                self.clipped = int((m & (new < scale)).sum())
                self.floor_clipped = int(
                    (m.squeeze(-1) & lower_hit).sum())
                new = torch.where(m, new, scale)
            else:
                self.clipped = int((new < scale).any(dim=-1).sum())
                self.floor_clipped = int(lower_hit.sum())
            avatar.scaling.data.copy_(new.log())


class OpacityFloor:
    """把高斯的 opacity(logit) 下限投影到 ``minimum``（概率）。

    仅做下界，不做上界；`0` 表示不限制。用于研究梯度把哪些 texel 持续
    压向透明。概率与 logit 的转换在构造时完成，训练中不重复计算。
    """

    def __init__(self, minimum: float, mask: torch.Tensor | None = None,
                 avatar: object | None = None) -> None:
        self.avatar = avatar
        self.mask = mask
        self.minimum = float(minimum)
        if not 0.0 <= self.minimum < 1.0:
            raise ValueError(
                f"opacity 下限必须在 [0,1) 内，实际 {self.minimum:g}")
        if self.minimum > 0:
            p = torch.tensor(self.minimum, dtype=torch.float64)
            self.min_logit = float(torch.log(p / (1.0 - p)))
        else:
            self.min_logit = float("-inf")
        self.clipped = 0

    @property
    def enabled(self) -> bool:
        return self.minimum > 0

    def __call__(self, avatar=None) -> None:
        if not self.enabled:
            return
        avatar = self.avatar if avatar is None else avatar
        if avatar is None:
            raise TypeError("OpacityFloor 需要 avatar（构造时给，或调用时传）")
        with torch.no_grad():
            value = avatar.opacity.data
            new = torch.maximum(value, torch.tensor(
                self.min_logit, dtype=value.dtype, device=value.device))
            hit = (new > value).any(dim=-1)
            if self.mask is not None:
                m = self.mask.to(device=value.device).bool()
                self.clipped = int((m & hit).sum())
                new = torch.where(m.unsqueeze(-1), new, value)
            else:
                self.clipped = int(hit.sum())
            avatar.opacity.data.copy_(new)


class OffsetCap:
    """把切空间偏移投影回半径 `cap` 之内（每步一次）。

    基态位置由绑定面决定，`xyz` 只是**偏移**。没有上限时它会一路漂：落在
    轮廓外的半透明高斯能略微降低背景 L1，于是被奖励着往外跑（实测纯头模型
    偏移中位数 16 mm、最大 161 mm，视觉上就是一圈漂浮的"雾"）。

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

    def __call__(self, avatar=None) -> None:
        if not self.enabled:
            return
        avatar = self.avatar if avatar is None else avatar
        if avatar is None:
            raise TypeError("OffsetBound 需要 avatar（构造时给，或调用时传）")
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


class OffsetBound:
    """按局部切空间的法向/切向给偏移硬边界（每步投影一次）。

    局部偏移 `xyz` 的 `(x, y)` 是面内切向、`z` 是面法向（见
    `core/avatar` 的盘状初始化约定），所以这里不需要读 mesh 就能
    区分法向和切向。`xyz_b` 若存在也按同一规则约束（逐基）。

    Args:
        normal: 法向绝对值上限（米）；`<= 0` 表示不限制。
        tangent: 切向平面内的半径上限（米）；`<= 0` 表示不限制。
        mask: 可选 `[N]` 布尔，只约束这批行。
        basis: 是否同时约束 `xyz_b`（默认是）。

    注意：这是参数空间的硬投影；最终渲染偏移还包含基混合，因此它约束的是
    `xyz` / 每个 `xyz_b` 向量本身，不是某一帧混合后的总偏移。
    """

    def __init__(self, normal: float, tangent: float, *,
                 mask: torch.Tensor | None = None, basis: bool = True,
                 avatar: object | None = None) -> None:
        self.normal = float(normal)
        self.tangent = float(tangent)
        self.mask = mask
        self.basis = bool(basis)
        self.avatar = avatar
        self.clipped = 0

    @property
    def enabled(self) -> bool:
        return self.normal > 0 or self.tangent > 0

    def _clip(self, value: torch.Tensor) -> torch.Tensor:
        clipped = torch.zeros(value.shape[:-1], dtype=torch.bool,
                              device=value.device)
        out = value.clone()
        if self.normal > 0:
            n = out[..., 2]
            clipped |= n.abs() > self.normal
            out[..., 2] = n.clamp(-self.normal, self.normal)
        if self.tangent > 0:
            t = out[..., :2]
            length = t.norm(dim=-1)
            clipped |= length > self.tangent
            f = (self.tangent / length.clamp_min(1e-8)).clamp(max=1.0)
            out[..., :2] = t * f[..., None]
        return out, clipped

    def _apply(self, value: torch.Tensor) -> int:
        if self.mask is None:
            new, clipped = self._clip(value)
            value.copy_(new)
            return int(clipped.sum())
        if value.ndim == 2:
            sel = value[self.mask]
            new, clipped = self._clip(sel)
            value[self.mask] = new
            return int(clipped.sum())
        sel = value[:, self.mask]
        new, clipped = self._clip(sel)
        value[:, self.mask] = new
        return int(clipped.sum())

    def __call__(self, avatar=None) -> None:
        if not self.enabled:
            return
        avatar = self.avatar if avatar is None else avatar
        if avatar is None:
            raise TypeError("OffsetBound 需要 avatar（构造时给，或调用时传）")
        with torch.no_grad():
            self.clipped = self._apply(avatar.xyz.data)
            basis = getattr(avatar, "xyz_b", None)
            if self.basis and basis is not None and basis.numel() > 0:
                self.clipped += self._apply(basis.data)
