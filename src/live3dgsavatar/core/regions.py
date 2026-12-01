"""领口接缝与区域权重：**全项目唯一**的"头/颈带/躯干"定义。

为什么要有这个模块
------------------
仓库里此前有三处各自实现过"颈线/归属"：

- `core/neck_guard.py` 的 `neck_edge_boundary`（逐列取颈环投影下边界）；
- `core/ownership.py` 的 `neck_rows`/`ownership_weight`（颈环中心投一行，sigmoid）；
- `scripts/train.py` 里 `welded_neck` + 内联的 `head_m`/`body_m` 划分。

三份实现的边界定义、羽化方式、fallback 都不一样，于是"同一帧在不同入口
得到不同颈线"，调参结论互相矛盾。这里把它们统一成一套**纯函数**：

    polyline (屏幕像素)  ──polyline_rows──▶  每列接缝行号 [B,W]
                                              │
                                     weights_from_rows
                                              ▼
                        head / collar / torso 三个互补权重 [B,1,H,W]

约定
----
- 接缝在**躯干空间**定义：调用方传入的 `polyline` 必须是"用躯干变换投影出来的
  一条曲线"。固定相机、静止躯干时它逐帧恒定——这正是"转头不 popping"的来源。
  千万不要用随头旋转的颈根环直接投影（那会让边界跟着头扫过脸颊）。
- 三个权重**逐像素相加恒为 1**：`head + collar + torso == 1`。这样它们既能当
  掩码，也能当合成权重，不会出现"两边都不画"或"两边都画满"。
- 本模块只做张量计算，不做 I/O、不读配置、不依赖 data/training（架构约束）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "RegionWeights",
    "RegionSpec",
    "smoothstep",
    "project_polyline",
    "polyline_rows",
    "weights_from_rows",
    "weights_from_polyline",
    "region_masks_from_weights",
]


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    """`3x²−2x³`，输入先夹到 `[0,1]`。"""
    t = x.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# --------------------------------------------------------------------- 规格 --

@dataclass(frozen=True)
class RegionSpec:
    """区域划分的超参（与配置一一对应，不含 I/O）。

    Attributes:
        band_px: 接缝过渡带**总宽**（像素）。权重在接缝上下各 `band_px/2`
            内完成 0→1 的过渡；`band_px<=0` 时退化为硬边界。
        outside: 接缝折线 x 范围之外的列怎么处理：
            ``"top"``（默认）取折线最高行——把两侧肩部排除在头部之外，
            保留头顶/两侧头发；``"ignore"`` 把那些列标成 collar（不判归属）。
    """

    band_px: float = 20.0
    outside: str = "top"

    def __post_init__(self) -> None:
        if self.band_px < 0:
            raise ValueError(f"band_px 应为非负，实际 {self.band_px}")
        if self.outside not in ("top", "ignore"):
            raise ValueError(f"outside 只能是 top/ignore，实际 {self.outside!r}")


@dataclass
class RegionWeights:
    """逐像素的区域权重，三者相加恒为 1。

    Attributes:
        head:   `[B,1,H,W]` 接缝以上（头部 + 头发）
        collar: `[B,1,H,W]` 过渡带（领口/颈根），峰值在接缝上
        torso:  `[B,1,H,W]` 接缝以下（躯干/衣服）
        covered: `[B,1,W]` 该列是否有接缝点；`outside="ignore"` 时为 False
            的列整体记为 collar
    """

    head: torch.Tensor
    collar: torch.Tensor
    torso: torch.Tensor
    covered: torch.Tensor | None = None

    def __post_init__(self) -> None:
        shapes = {tuple(t.shape) for t in (self.head, self.collar, self.torso)}
        if len(shapes) != 1:
            raise ValueError(f"三个权重的形状必须一致，实际 {sorted(shapes)}")
        head_shape = self.head.shape
        if len(head_shape) != 4 or head_shape[1] != 1:
            raise ValueError(
                f"权重形状应为 [B,1,H,W]，实际 {head_shape}")
        if self.covered is not None:
            want = (head_shape[0], 1, head_shape[3])
            if tuple(self.covered.shape) != want:
                raise ValueError(
                    f"covered 形状应为 {want}，实际 {tuple(self.covered.shape)}")

    # ------------------------------------------------------------ 便捷访问 --
    @property
    def batch_size(self) -> int:
        return int(self.head.shape[0])

    @property
    def height(self) -> int:
        return int(self.head.shape[2])

    @property
    def width(self) -> int:
        return int(self.head.shape[3])

    def to(self, device) -> "RegionWeights":
        return RegionWeights(self.head.to(device), self.collar.to(device),
                             self.torso.to(device),
                             None if self.covered is None else self.covered.to(device))

    def detach(self) -> "RegionWeights":
        return RegionWeights(self.head.detach(), self.collar.detach(),
                             self.torso.detach(),
                             None if self.covered is None else self.covered.detach())

    def scaled(self, other: torch.Tensor) -> "RegionWeights":
        """与另一张逐像素权重（如数据 mask、颈根保护权重）逐元素相乘。

        用于"区域权重 × 前景 mask"这类组合；相乘后三者之和不再为 1
        （等于 `other`），这是有意的——调用方自己知道要叠加的是掩码。
        """
        other = other.to(self.head.dtype)
        return RegionWeights(self.head * other, self.collar * other,
                             self.torso * other, self.covered)

    def __getitem__(self, index) -> "RegionWeights":
        return RegionWeights(self.head[index], self.collar[index],
                             self.torso[index],
                             None if self.covered is None else self.covered[index])

    def index_select(self, index: torch.Tensor) -> "RegionWeights":
        """按 batch 维取子集（`index` 为 long 张量）。"""
        return RegionWeights(
            self.head.index_select(0, index),
            self.collar.index_select(0, index),
            self.torso.index_select(0, index),
            None if self.covered is None else self.covered.index_select(0, index))


def region_masks_from_weights(weights: RegionWeights, *,
                              threshold: float = 0.5) -> dict[str, torch.Tensor]:
    """把软权重转成三个 bool 掩码（互斥，按最大权重归类）。

    用于统计/评测；训练损失应当直接用软权重，不要先二值化。
    """
    stack = torch.cat([weights.head, weights.collar, weights.torso], dim=1)
    pick = stack.argmax(dim=1, keepdim=True)
    names = ("head", "collar", "torso")
    return {name: (pick == i) for i, name in enumerate(names)}


# ----------------------------------------------------------------- 几何计算 --

def project_polyline(points: torch.Tensor, camera, *,
                     height: int | None = None,
                     width: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """把世界空间折线点投到像素坐标。

    Args:
        points: `[B, L, 3]` 世界空间接缝点（同一个 canonical 环变换到当前躯干）
        camera: `Camera`（只用 `K` 与 `w2c`；一次取一个相机广播到 B）

    Returns:
        `(polyline [B,L,2] (x=列, y=行), valid [B,L])`。`valid=False` 表示点在
        相机后方或投影非有限值——这些点不参与折线插值。
    """
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"points 应为 [B,L,3]，实际 {tuple(points.shape)}")
    b = int(points.shape[0])
    w2c = camera.w2c.to(device=points.device, dtype=points.dtype)
    k = camera.K.to(device=points.device, dtype=points.dtype)
    if w2c.shape[0] == 1 and b > 1:
        w2c = w2c.expand(b, -1, -1)
    if k.shape[0] == 1 and b > 1:
        k = k.expand(b, -1, -1)
    if w2c.shape[0] != b:
        raise ValueError(
            f"相机 batch {w2c.shape[0]} 与折线 batch {b} 不一致")

    r, t = w2c[:, :3, :3], w2c[:, :3, 3]
    cam = torch.einsum("bij,blj->bli", r, points) + t[:, None, :]
    z = cam[..., 2]
    valid = torch.isfinite(z) & (z > 1e-6)
    zz = z.clamp_min(1e-6)
    u = k[:, 0, 0][:, None] * cam[..., 0] / zz + k[:, 0, 2][:, None]
    v = k[:, 1, 1][:, None] * cam[..., 1] / zz + k[:, 1, 2][:, None]
    uv = torch.stack([u, v], dim=-1)
    valid = valid & torch.isfinite(uv).all(dim=-1)
    h = camera.height if height is None else height
    w = camera.width if width is None else width
    # 只保留落在图像（略放宽 1/4 幅）内的点：折线插值不应被远处无效点带偏
    valid = (valid
             & (uv[..., 0] >= -0.25 * w) & (uv[..., 0] <= 1.25 * w)
             & (uv[..., 1] >= -0.25 * h) & (uv[..., 1] <= 1.25 * h))
    return uv, valid


def polyline_rows(polyline: torch.Tensor, width: int, *,
                  valid: torch.Tensor | None = None,
                  outside: str = "top") -> tuple[torch.Tensor, torch.Tensor]:
    """折线 → 每个像素列的接缝行号。

    Args:
        polyline: `[B, L, 2]`，`[..., 0]` 是列(x)、`[..., 1]` 是行(y)
        width: 图像宽度
        valid: `[B, L]` bool；`None` 表示全部有效
        outside: `"top"` 时无覆盖列退回折线**最高行**（排除两侧肩部）；
            `"ignore"` 时无覆盖列被标记为本列无接缝

    Returns:
        `(rows [B,W] float, covered [B,1,W] bool)`。`outside="ignore"` 时
        无覆盖列的行号取 `+inf`（等价于"整列都在接缝以下"），由
        `weights_from_rows` 转成 collar。
    """
    if polyline.ndim != 3 or polyline.shape[-1] != 2:
        raise ValueError(f"polyline 应为 [B,L,2]，实际 {tuple(polyline.shape)}")
    if outside not in ("top", "ignore"):
        raise ValueError(f"outside 只能是 top/ignore，实际 {outside!r}")
    b, l = int(polyline.shape[0]), int(polyline.shape[1])
    device, dtype = polyline.device, polyline.dtype
    if valid is None:
        valid = torch.ones(b, l, dtype=torch.bool, device=device)

    xs = polyline[..., 0]                                   # [B,L]
    ys = polyline[..., 1]
    cols = torch.arange(width, device=device, dtype=dtype).view(1, 1, width)

    finite = valid & torch.isfinite(xs) & torch.isfinite(ys)
    # 对每个折线段 [i, i+1] 求其 x 覆盖范围内的行号（线性插值），取"最低"行。
    # 接缝是一条**下边界**：同一列若有多个交点，取更低者——与既有
    # `neck_edge_boundary` 的 max 语义一致，避免头部被提前切断。
    rows = torch.full((b, 1, width), float("-inf"), device=device, dtype=dtype)
    if l >= 2:
        for i in range(l - 1):
            x0, y0 = xs[:, i:i + 1], ys[:, i:i + 1]
            x1, y1 = xs[:, i + 1:i + 2], ys[:, i + 1:i + 2]
            seg_ok = finite[:, i] & finite[:, i + 1]
            lo = torch.minimum(x0, x1)
            hi = torch.maximum(x0, x1)
            inside = (cols >= lo) & (cols <= hi) & seg_ok[:, None]
            dx = x1 - x0
            flat = dx.abs() < 1e-9
            safe = torch.where(flat, torch.ones_like(dx), dx)
            t = (cols - x0) / safe
            t = torch.where(flat, torch.zeros_like(t), t)
            y = y0 + t * (y1 - y0)
            cand = torch.where(inside, y, torch.full_like(y, float("-inf")))
            rows = torch.maximum(rows, cand)

    has = torch.isfinite(rows)
    if outside == "ignore":
        rows = torch.where(has, rows, torch.full_like(rows, float("inf")))
    else:
        # 无覆盖列退回折线最高行（行号最小 = 图像最上方）：把两侧肩部/衣服
        # 排除在头部之外，同时保留头顶与两侧头发。
        top = torch.where(finite, ys, torch.full_like(ys, float("inf"))).amin(dim=1)
        top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
        rows = torch.where(has, rows, top[:, None, None].expand(-1, 1, width))
    return rows.squeeze(1), has


def weights_from_rows(rows: torch.Tensor, height: int, width: int, *,
                      band_px: float = 20.0,
                      covered: torch.Tensor | None = None,
                      outside: str = "top") -> RegionWeights:
    """每列接缝行号 → 三个互补的区域权重 `[B,1,H,W]`。

    权重定义（`t = (rows - y) / band`）：

        w      = smoothstep(0.5 + t)        # 接缝处 0.5，往上→1，往下→0
        collar = 1 - |2w - 1|               # 接缝处 1，过渡带外 0
        head   = w - collar/2
        torso  = (1-w) - collar/2

    三者相加恒为 1。`band_px<=0` 时 `w` 退化为阶梯，`collar` 恒 0。
    """
    if rows.ndim != 2:
        raise ValueError(f"rows 应为 [B,W]，实际 {tuple(rows.shape)}")
    b = int(rows.shape[0])
    if int(rows.shape[1]) != int(width):
        raise ValueError(f"rows 第二维应为 width={width}，实际 {rows.shape[1]}")
    device, dtype = rows.device, rows.dtype
    yy = torch.arange(height, device=device, dtype=dtype).view(1, 1, height, 1)
    band = float(band_px)
    if band <= 0:
        w = (yy < rows.view(b, 1, 1, width)).to(dtype)
    else:
        t = (rows.view(b, 1, 1, width) - yy) / band
        w = smoothstep(0.5 + t)
    collar = 1.0 - (2.0 * w - 1.0).abs()
    head = w - 0.5 * collar
    torso = (1.0 - w) - 0.5 * collar
    if covered is not None and outside == "ignore":
        miss = ~covered.to(torch.bool)
        if bool(miss.any()):
            head = torch.where(miss, torch.zeros_like(head), head)
            torso = torch.where(miss, torch.zeros_like(torso), torso)
            collar = torch.where(miss, torch.ones_like(collar), collar)
    return RegionWeights(head=head, collar=collar, torso=torso, covered=covered)


def weights_from_polyline(polyline: torch.Tensor, height: int, width: int, *,
                          valid: torch.Tensor | None = None,
                          band_px: float = 20.0,
                          outside: str = "top") -> RegionWeights:
    """折线 → 区域权重（`polyline_rows` + `weights_from_rows` 的封装）。"""
    rows, covered = polyline_rows(polyline, width, valid=valid, outside=outside)
    return weights_from_rows(rows, height, width, band_px=band_px,
                             covered=covered, outside=outside)
