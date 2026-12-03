"""归属 → 梯度分配。

两个问题要分开答：

- **归属**：这个高斯属于头，还是属于躯干？
- **梯度分配**：知道归属之后，哪些参数的梯度不该被更新？

今天只有最硬的一种归属 —— **静态附着**：高斯绑在哪个面上，就属于那一段
子网格。复合拓扑把静态段排在 FLAME 面之后，所以
`face_id >= n_flame_faces` 就是躯干。这条路不需要任何逐像素推理，是
Stage 0 已验证的版本（见 `docs/UNIFIED.md`）。

Stage 1 会用**逐像素归属**（从渲染反推 `est_weight`）做区域配额加密与自适应
梯度均衡；那套东西作为新的归属实现接进来，**不改**这里的调用方式：编排层
只认 `post_step` 一个回调。

归属落在**参数层**，不动图像：不改 alpha、不改损失、不改合成权重。因此它是
可关闭的（`--no-freeze-static`），A/B 时两条路走同一份数据与超参。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from live3dgsavatar.training.param_mask import (COLUMN_PARAMS, ROW_PARAMS,
                                                RowFreezer, static_rows)


@dataclass(frozen=True)
class FaceSplit:
    """复合拓扑的面表切分：前 `flame` 个面是 FLAME 头，后面是静态段。"""

    flame: int
    static: int

    @classmethod
    def of(cls, scene, num_faces: int) -> "FaceSplit":
        """由场景的静态段与当前面表长度推出来。

        Raises:
            ValueError: 面表比静态段还短（拓扑没拼上，或拼错了）
        """
        static = 0 if getattr(scene, "static", None) is None else int(
            scene.static.num_faces)
        flame = int(num_faces) - static
        if flame <= 0:
            raise ValueError(
                f"面表 {int(num_faces)} 小于静态段 {static}：复合拓扑没拼上？")
        return cls(flame=flame, static=static)

    @property
    def total(self) -> int:
        return self.flame + self.static


class StaticPolicy:
    """静态段只学颜色/不透明度。

    Args:
        avatar: 高斯模型
        split: 复合拓扑的面表切分
        enabled: `False` 时什么都不做（A/B 基线）
        freeze_geometry: 是否冻结躯干的 `xyz/scaling/rotation`。
            关掉（`--free-static-geometry`）时躯干形状可以继续学 —— 用来看
            "管子能不能被训练成更立体的形状"，配合低 xyz lr 用。
        print_fn: 打印函数（测试里可注入）

    形变基（`xyz_b/rotation_b/color_b`）在 `enabled` 时**始终**冻结：躯干是
    静态几何，跟着头姿动就穿帮了。这和"几何能不能动"是两件事，分开控制。
    """

    def __init__(self, avatar, split: FaceSplit, *, enabled: bool = True,
                 freeze_geometry: bool = True, print_fn=print) -> None:
        self.avatar = avatar
        self.split = split
        self.enabled = bool(enabled)
        self.freeze_geometry = bool(freeze_geometry)
        self._freezer = None
        self._print = print_fn
        if not self.enabled:
            self._print("  静态段 : 不冻结（--no-freeze-static，A/B 基线）")
            return
        # 构造即建一次掩码并打印统计（之后按 num_gaussians 变化重建）
        row_names = ROW_PARAMS if self.freeze_geometry else ()
        self._freezer = RowFreezer(avatar, self._mask_fn,
                                   row_names=row_names,
                                   on_rebuild=self._report)
        self.mask  # noqa: B018  —— 触发首次统计打印

    # ------------------------------------------------------------ 归属 --
    def _mask_fn(self, avatar) -> torch.Tensor:
        return static_rows(avatar.binding_face_id, self.split.flame)

    @property
    def mask(self) -> torch.Tensor:
        """`[N]` 布尔：True = 这一行是躯干。"""
        if self._freezer is not None:
            return self._freezer.mask
        return self._mask_fn(self.avatar)

    @property
    def n_static(self) -> int:
        return int(self.mask.sum())

    def _report(self, mask: torch.Tensor) -> None:
        n = int(self.avatar.num_gaussians)
        k = int(mask.sum())
        if k == 0 and self.split.static > 0:
            self._print(
                f"  [warn] 没有高斯绑在静态段上（{n} 个全在 FLAME 面）—— "
                "初始 PLY 与 static_mesh 不匹配？躯干段这次学不到东西")
            return
        ratio = k / max(n, 1)
        what = "只学颜色/不透明度" if self.freeze_geometry else "几何可动（低 lr）"
        self._print(f"  静态段 : {k}/{n} 个高斯绑在躯干上（{ratio:.0%}，{what}）")

    # ------------------------------------------------------ 梯度分配 --
    def post_step(self):
        """每步优化之后清除静态段梯度；未启用时返回 None。"""
        return None if self._freezer is None else self._freezer

    def describe(self) -> str:
        return (f"归属=静态附着（FLAME {self.split.flame} 面 / "
                f"躯干 {self.split.static} 面，高斯 {self.n_static}"
                f"/{int(self.avatar.num_gaussians)} 在躯干上，"
                f"{'冻结几何' if not self.enabled or self.freeze_geometry else '几何可动'})")


def make_ownership(policy: StaticPolicy, *, scale: float = 0.5):
    """把静态归属做成 `render_fn` 需要的回调（见 `RenderSetup.ownership`）。

    返回的调用签名是 `(avatar, rasterizer, mesh, weight, camera) -> RegionWeights`，
    每次调用都按**当前集合**重新取标签 —— 加密封裂改行数后归属依然正确。
    """
    from live3dgsavatar.unified.ownership import ownership_map, region_weights

    def owner(avatar, rasterizer, mesh, weight, camera):
        labels = policy.mask.to(torch.float32)
        own = ownership_map(avatar, rasterizer, mesh, weight, camera, labels,
                            scale=scale)
        return region_weights(own)

    return owner
