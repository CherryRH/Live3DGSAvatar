"""静态躯干层：在「FLAME 颈根环 → 肩/胸」网格上铺贴面高斯。

## 为什么单独一层

头层的高斯绑在 FLAME 的 UV 上，只能覆盖头/颈；肩、胸、衣服在 FLAME 表面
**之外**。躯干层从颈根环挤出静态网格（`scripts/build_torso.py` + `configs/torso.yaml`），
在网格表面按面积铺高斯，逐帧只做「颈根环刚体跟随」——衣服/轮廓由训练帧拟合。

## 与头层对齐的参数化（不是"照抄"，是同一套空间约定）

| 项 | 头层 | 躯干层 |
|---|---|---|
| 位置 | 绑定面 + 切空间偏移 `xyz` | 采样锚点 + 偏移 `xyz`（`max_offset` 夹住） |
| 尺度 | `log` 空间，`exp()` 激活 | 同 |
| 朝向 | 盘状，局部 z = 面法线 | 采样点法线构造旋转，局部 z = 法线 |
| 颜色 | SH DC | SH DC（`rgb2sh0`，可从 base 帧原图取初值） |
| 不透明度 | sigmoid(logit) | 同 |
| 声明式空间 | `space="world"` | 同 |

早期版本（`scripts/train.py` 内联实现）把 `scaling` 当成**线性正数**、`f_dc`
当成 RGB，导致尺度在 `lr=0.025` 下几十步就涨到亚米级、位置漂到躯干外，
既糊又挡住头。本模块把这几项按头层约定重写。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from .avatar import inverse_sigmoid, rgb2sh0
from .deform.bind import matrix_to_quaternion, quaternion_multiply
from .deform.blend import linear_blending
from .deform.rigid import kabsch, kabsch_batch
from .types import GaussianSet


@dataclass(frozen=True)
class BodyConfig:
    """躯干层的高斯初始化/训练参数（对应 `train.pipeline.body`）。

    Attributes:
        enabled: 配置层是否默认启用（命令行 `--body` 也可打开）
        follow: ``kabsch``=颈根环刚体（含几度旋转，领口贴合）；``translate``=只平移
        spacing: 表面采样间距（米）。数量 ≈ 网格面积 / spacing²
        max_gaussians: 采样上限；超过时自动放大 spacing（不静默丢面）
        scale_tangent: 切向尺度 = ``spacing × scale_tangent``（盘半径）
        scale_normal: 法向厚度（米），与头层盘状初始化同量级
        max_scale: 尺度硬上限（米），防止 log 尺度跑飞
        max_offset: 相对采样锚点的最大位移（米），0 = 不限制
        normal: ``smooth``=顶点法线插值；``face``=面法线
        color_init: ``image``=用 base 帧原图投影取色；``neutral``=0.5 中性灰
        init_opacity: 初始不透明度（与头层 `init_opacity` 一致）
        warmup_steps: 前期头层透明的课程长度；0 = 关闭
        lr_scale: 体层学习率相对头层同名组的倍率（1 = 完全对齐）
    """

    enabled: bool = False
    follow: str = "kabsch"
    spacing: float = 0.0025
    max_gaussians: int = 120_000
    scale_tangent: float = 1.0
    scale_normal: float = 0.0004
    max_scale: float = 0.02
    max_offset: float = 0.08
    normal: str = "smooth"
    color_init: str = "image"
    init_opacity: float = 0.5
    warmup_steps: int = 0
    # 头层在「颈根环中心 - 该余量」以下不再绘制（0=关）。躯干层接管颈线以下，
    # 避免头层的漂移高斯与躯干抢同一片衣服梯度（“被头部压制”）。
    head_cut_margin: float = 0.0
    # 连续权重带（米）：>0 时不再硬切头层，而是在颈线上下 `±blend_band/2`
    # 内用 smoothstep 把头层高斯的**运动**从 head 平滑过渡到 body。
    blend_band: float = 0.0
    # 是否同时按权重淡出不透明度（两套层的软分区）。关掉时只混合运动，
    # 两层都完整渲染 —— 不会在交界处产生 alpha 缺口，头层越界高斯直接改跟 body。
    blend_fade: bool = True
    # 体层是否也吃头层的 blendshape 系数（K 个基）。头层只对 xyz/rotation/color
    # 做混合，体层用同一套约定；系数由头层的权重投影给出并 **detach**，
    # 体层不会反过来改头层的表达空间。
    blend_basis: bool = True
    lr_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.follow not in ("kabsch", "translate"):
            raise ValueError(
                f"body.follow 只能是 kabsch/translate，实际 {self.follow!r}")
        if self.normal not in ("smooth", "face"):
            raise ValueError(
                f"body.normal 只能是 smooth/face，实际 {self.normal!r}")
        if self.color_init not in ("image", "neutral"):
            raise ValueError(
                f"body.color_init 只能是 image/neutral，实际 {self.color_init!r}")
        for name in ("spacing", "scale_tangent", "scale_normal", "max_scale"):
            if float(getattr(self, name)) <= 0:
                raise ValueError(f"body.{name} 必须为正，实际 {getattr(self, name)}")
        if int(self.max_gaussians) <= 0:
            raise ValueError(f"body.max_gaussians 必须为正，实际 {self.max_gaussians}")
        if float(self.max_offset) < 0:
            raise ValueError(f"body.max_offset 不能为负，实际 {self.max_offset}")
        if not 0.0 < float(self.init_opacity) < 1.0:
            raise ValueError(
                f"body.init_opacity 应在 (0,1)，实际 {self.init_opacity}")
        if int(self.warmup_steps) < 0:
            raise ValueError(f"body.warmup_steps 不能为负，实际 {self.warmup_steps}")
        if float(self.head_cut_margin) < 0:
            raise ValueError(
                f"body.head_cut_margin 不能为负，实际 {self.head_cut_margin}")
        if float(self.blend_band) < 0:
            raise ValueError(
                f"body.blend_band 不能为负，实际 {self.blend_band}")
        if float(self.lr_scale) <= 0:
            raise ValueError(f"body.lr_scale 必须为正，实际 {self.lr_scale}")

    @classmethod
    def from_dict(cls, raw: dict) -> "BodyConfig":
        """从普通 dict 读（`body_meta.json` 里的 `config` 也走这里）。"""
        raw = raw or {}
        if not isinstance(raw, dict):
            raise ValueError(f"body 配置应为映射，实际 {type(raw).__name__}")
        defaults = cls()
        kwargs = {}
        for name in asdict(defaults):
            if name not in raw:
                continue
            value = raw[name]
            if name in ("enabled", "blend_basis", "blend_fade"):
                kwargs[name] = bool(value)
            elif name in ("max_gaussians", "warmup_steps"):
                kwargs[name] = int(value)
            elif name in ("follow", "normal", "color_init"):
                kwargs[name] = str(value)
            else:
                kwargs[name] = float(value)
        return cls(**kwargs)

    @classmethod
    def from_config(cls, cfg, prefix: str = "train.pipeline.body") -> "BodyConfig":
        """从 `Config` 的点路径读；缺省键用本类默认值。"""
        return cls.from_dict(cfg.get(prefix, {}) or {})


def _stratified_barycentric(count: int) -> torch.Tensor:
    """三角形内的**均匀分层**重心坐标（确定性，无随机）。

    行数取 `ceil(sqrt(2n))`，返回 `rows(rows+1)/2 ≈ n` 个点；点距均匀，
    不会像随机采样那样在低密度区域留洞。
    """
    if count <= 0:
        raise ValueError(f"count 必须为正，实际 {count}")
    rows = max(1, int(math.ceil(math.sqrt(2.0 * count))))
    pts = []
    for i in range(rows):
        for j in range(rows - i):
            pts.append(((i + 1.0 / 3.0) / rows, (j + 1.0 / 3.0) / rows))
    return torch.tensor(pts, dtype=torch.float64)


def vertex_normals(verts: torch.Tensor, tris: torch.Tensor) -> torch.Tensor:
    """面积加权的平滑顶点法线（`[V,3]`）。"""
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)      # 未归一化 → 面积权重
    normals = torch.zeros_like(verts)
    for k in range(3):
        normals.index_add_(0, tris[:, k], fn)
    return F.normalize(normals, dim=-1, eps=1e-12)


def sample_surface(
    verts: torch.Tensor,
    tris: torch.Tensor,
    *,
    spacing: float,
    max_gaussians: int,
    normal: str = "smooth",
) -> tuple[torch.Tensor, torch.Tensor]:
    """按三角面面积铺点，返回 `(xyz [N,3], normals [N,3])`。

    Args:
        verts: `[V,3]`（躯干模板，世界坐标=base 帧）
        tris: `[T,3]` int64；四边形必须先扇形三角化（见 `data/torso.py`）
        spacing: 目标点距（米）
        max_gaussians: 上限；超过时按 `sqrt(总数/上限)` 放大 spacing 重采
        normal: ``smooth`` / ``face``
    """
    if verts.ndim != 2 or verts.shape[-1] != 3:
        raise ValueError(f"verts 应为 [V,3]，实际 {tuple(verts.shape)}")
    if tris.ndim != 2 or tris.shape[-1] != 3:
        raise ValueError(f"tris 应为 [T,3]（四边形请先三角化），实际 {tuple(tris.shape)}")
    if spacing <= 0:
        raise ValueError(f"spacing 必须为正，实际 {spacing}")

    verts = verts.double()
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    areas = 0.5 * torch.cross(v1 - v0, v2 - v0, dim=-1).norm(dim=-1)

    # 上限：放大 spacing 而不是丢掉尾部三角面
    for _ in range(4):
        counts = torch.clamp(torch.round(areas / (spacing * spacing)), min=1).long()
        total = int(counts.sum())
        if total <= int(max_gaussians):
            break
        spacing *= math.sqrt(total / float(max_gaussians))
    else:
        counts = torch.clamp(torch.round(areas / (spacing * spacing)), min=1).long()

    vn = vertex_normals(verts, tris) if normal == "smooth" else None

    bary_cache: dict[int, torch.Tensor] = {}
    positions: list[torch.Tensor] = []
    normals: list[torch.Tensor] = []
    for t in range(int(tris.shape[0])):
        n = int(counts[t])
        if n <= 0:
            continue
        bary = bary_cache.get(n)
        if bary is None:
            bary = _stratified_barycentric(n)
            bary_cache[n] = bary
        a, b = bary[:, 0], bary[:, 1]
        c = 1.0 - a - b
        p = (a[:, None] * v1[t] + b[:, None] * v2[t] + c[:, None] * v0[t])
        positions.append(p)
        if normal == "smooth":
            n_t = (a[:, None] * vn[tris[t, 1]] + b[:, None] * vn[tris[t, 2]]
                   + c[:, None] * vn[tris[t, 0]])
        else:
            n_t = torch.cross(v1[t] - v0[t], v2[t] - v0[t], dim=-1)[None].expand(n, -1)
        normals.append(F.normalize(n_t, dim=-1, eps=1e-12))

    xyz = torch.cat(positions, 0)
    nrm = torch.cat(normals, 0)
    return xyz.float(), nrm.float()


def normals_to_quaternions(normals: torch.Tensor) -> torch.Tensor:
    """把「局部 z = 法线」的旋转写成四元数（WXYZ，与项目一致）。

    切向参考轴优先用世界 y（人体向上）；法线接近 y 时改用 z，避免退化。
    `R = [t, b, n]`（**列为基**），与 `MeshBinder` 的盘状初始化同一约定。
    """
    n = F.normalize(normals, dim=-1, eps=1e-12)
    ref = torch.zeros_like(n)
    ref[:, 1] = 1.0
    alt = torch.zeros_like(n)
    alt[:, 2] = 1.0
    dot = (n * ref).sum(-1, keepdim=True)
    ref = torch.where(dot.abs() > 0.9, alt, ref)
    # 换过参考轴后必须重新投影：上面的 dot 属于旧轴，直接减会得到非正交基。
    proj = (n * ref).sum(-1, keepdim=True)
    t = F.normalize(ref - proj * n, dim=-1, eps=1e-12)
    b = torch.cross(n, t, dim=-1)
    rot = torch.stack([t, b, n], dim=-1)            # 列为基
    return matrix_to_quaternion(rot)


def project_image_colors(
    xyz: torch.Tensor,
    *,
    K: torch.Tensor,
    w2c: torch.Tensor,
    image: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """把 base 帧采样点投到原图上取色（深度感知：同一像素取最近点）。

    Args:
        xyz: `[N,3]` 世界坐标（base 帧）
        K / w2c: 相机（`w2c` 取前 3×4）
        image: `[3,H,W]`，值域 [0,1]（背景已合成也不影响：mask 会筛掉）
        mask: `[H,W]` 或 `[1,H,W]` bool；``None`` 表示全图可见

    Returns:
        `[N,3]` RGB。不可见点用可见点的**中位色**填充（不是 0，避免整片黑）。
    """
    if xyz.ndim != 2 or xyz.shape[-1] != 3:
        raise ValueError(f"xyz 应为 [N,3]，实际 {tuple(xyz.shape)}")
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"image 应为 [3,H,W]，实际 {tuple(image.shape)}")
    w2c = w2c.to(xyz.device, xyz.dtype)
    K = K.to(xyz.device, xyz.dtype)
    if w2c.shape[-2:] != (4, 4) and w2c.shape[-2:] != (3, 4):
        raise ValueError(f"w2c 应为 4×4 或 3×4，实际 {tuple(w2c.shape)}")
    r, t = w2c[:3, :3], w2c[:3, 3]
    cam = xyz @ r.T + t
    z = cam[:, 2]
    uv = cam @ K.T
    u = uv[:, 0] / z.clamp_min(1e-8)
    v = uv[:, 1] / z.clamp_min(1e-8)
    H, W = int(image.shape[1]), int(image.shape[2])
    ui = torch.round(u).long()
    vi = torch.round(v).long()
    valid = (z > 1e-6) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    if mask is not None:
        m = mask.reshape(-1)
        if m.numel() != H * W:
            raise ValueError(f"mask 大小 {m.numel()} 与 {H}×{W} 不符")
        pix_all = (vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1))
        valid = valid & m[pix_all]

    colors = torch.zeros((xyz.shape[0], 3), dtype=xyz.dtype, device=xyz.device)
    if not bool(valid.any()):
        colors.fill_(0.5)
        return colors

    pix = (vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1))
    # 同一像素可能有前后多个采样点：取 z 最小者着色，其余走中位色兜底
    depth = torch.full((H * W,), float("inf"), dtype=xyz.dtype, device=xyz.device)
    depth.scatter_reduce_(0, pix[valid], z[valid], reduce="amin")
    front = valid & (z <= depth[pix] + 1e-6)
    if bool(front.any()):
        flat = image.reshape(3, -1).to(xyz.device, xyz.dtype)
        colors[front] = flat[:, pix[front]].T
        fallback = colors[front].median(dim=0).values
    else:
        fallback = torch.full((3,), 0.5, dtype=xyz.dtype, device=xyz.device)
    colors[~front] = fallback
    return colors


class BodyLayer(torch.nn.Module):
    """静态躯干层参数容器：`gaussians(mesh_verts)` → 世界空间 `GaussianSet`。

    - `xyz` 存**相对采样锚点的偏移**（与头层的"切空间偏移"同语义），
      渲染时 `anchor + xyz`（可选夹到 `max_offset`）；
    - 逐帧只做颈根环刚体变换，不参与 blendshape。
    """

    def __init__(
        self,
        *,
        anchor: torch.Tensor,          # [N,3] base 帧世界坐标
        scaling: torch.Tensor,         # [N,3] 初始正尺度
        rotation: torch.Tensor,        # [N,4] WXYZ
        color: torch.Tensor,           # [N,1,3] SH DC
        opacity: torch.Tensor | None = None,   # [N,1] 初始 [0,1]
        ring_index: torch.Tensor,      # [R] long
        base_ring: torch.Tensor,       # [R,3] base 帧颈根环
        config: BodyConfig,
        num_basis: int = 0,            # 0 = 无 blendshape（静态体层）
    ) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("anchor", anchor.float())
        self.register_buffer("ring_index", ring_index.long())
        self.register_buffer("base_ring", base_ring.float())
        n = int(anchor.shape[0])
        if scaling.shape != (n, 3) or rotation.shape != (n, 4):
            raise ValueError("body scaling/rotation 形状与 anchor 不一致")
        self.xyz = torch.nn.Parameter(torch.zeros(n, 3))
        # 与头层一致：尺度存 log，前向 exp()
        self.scaling = torch.nn.Parameter(scaling.clamp_min(1e-8).log())
        self.rotation = torch.nn.Parameter(rotation)
        op = (torch.full((n, 1), float(config.init_opacity))
              if opacity is None else torch.as_tensor(opacity).float())
        self.opacity = torch.nn.Parameter(torch.logit(op.clamp(1e-6, 1 - 1e-6)))
        # blendshape 基：与头层同形状/同初始化（0），只对 xyz/rotation/color 混合
        k = int(num_basis)
        self.num_basis = k
        if k > 0:
            self.xyz_b = torch.nn.Parameter(torch.zeros(k, n, 3))
            self.rotation_b = torch.nn.Parameter(torch.zeros(k, n, 4))
            self.color_b = torch.nn.Parameter(torch.zeros(k, n, 1, 3))
        else:
            self.register_buffer("xyz_b", torch.zeros(0, n, 3))
            self.register_buffer("rotation_b", torch.zeros(0, n, 4))
            self.register_buffer("color_b", torch.zeros(0, n, 1, 3))
        self.color = torch.nn.Parameter(color)
        self.num_gaussians = n

    # ------------------------------------------------------------ 跟随 --
    @torch.no_grad()
    def transform(self, mesh_verts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`base 帧 → 当前帧` 的颈根环刚体变换，返回 `(R [B,3,3], t [B,3])`。"""
        ring = self.ring_index.to(mesh_verts.device)
        cur = mesh_verts[:, ring].to(torch.float64)
        if self.config.follow == "translate":
            R = torch.eye(3, dtype=torch.float64, device=cur.device).expand(
                cur.shape[0], 3, 3)
            t = cur.mean(1) - self.base_ring.to(torch.float64).mean(0)
        else:
            R, t = kabsch_batch(self.base_ring.to(torch.float64), cur)
        dtype = mesh_verts.dtype
        return R.to(dtype=dtype), t.to(dtype=dtype)

    def _clamped_offset(self) -> torch.Tensor:
        """相对锚点的偏移，按**长度**夹到 `max_offset`（与头层 offset 上限同语义）。"""
        cap = float(self.config.max_offset)
        if cap <= 0:
            return self.xyz
        norm = self.xyz.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return self.xyz * (cap / norm).clamp(max=1.0)

    # ------------------------------------------------------------ 前向 --
    def gaussians(self, mesh_verts: torch.Tensor,
                  weights: torch.Tensor | None = None) -> GaussianSet:
        """`[B,V,3]` 网格（+ 可选 `[B,K]` 驱动系数）→ 世界空间高斯。

        `weights` 是**头层权重投影的输出**（K 维），与头层共用同一套系数；
        `None` 表示只用基态（warm-up / 静态渲染）。体层不对 opacity/scaling
        做混合，与头层的约定一致。
        """
        b = int(mesh_verts.shape[0])
        base = (self.anchor + self._clamped_offset())[None]          # [1,N,3]
        rot_base = self.rotation[None]                               # [1,N,4]
        color = self.color[None]                                     # [1,N,1,3]
        if weights is not None and self.num_basis > 0:
            w = weights.to(base.dtype)
            base = linear_blending(w, base[0], self.xyz_b)
            rot_base = linear_blending(w, self.rotation, self.rotation_b)
            color = linear_blending(w, self.color, self.color_b)
        elif weights is not None and self.num_basis == 0:
            raise ValueError("体层没有 blendshape 基，却收到了驱动系数")
        base = base.expand(b, -1, -1)
        R, t = self.transform(mesh_verts)
        xyz = torch.einsum("b n j,b i j->b n i", base, R) + t[:, None, :]
        q = matrix_to_quaternion(R)                       # [B,4]
        rot = quaternion_multiply(q[:, None, :], rot_base.expand(b, -1, -1))
        rot = F.normalize(rot, dim=-1, eps=1e-8)
        scale = self.scaling.clamp(max=math.log(float(self.config.max_scale))).exp()
        return GaussianSet(
            xyz=xyz,
            rotation=rot,
            scaling=scale[None].expand(b, -1, -1),
            opacity=self.opacity.sigmoid()[None].expand(b, -1, -1),
            color=color.expand(b, -1, -1, -1),
            space="world",
        )

    # ------------------------------------------------------------ 参数 --
    def parameter_groups(self) -> dict[str, torch.nn.Parameter]:
        groups = {
            "body_xyz": self.xyz,
            "body_scaling": self.scaling,
            "body_rotation": self.rotation,
            "body_opacity": self.opacity,
            "body_f_dc": self.color,
        }
        if self.num_basis > 0:
            groups.update({"body_xyz_b": self.xyz_b,
                           "body_rotation_b": self.rotation_b,
                           "body_f_dc_b": self.color_b})
        return groups

    # ------------------------------------------------------------ 存取 --
    def state_dict_for_save(self) -> dict[str, torch.Tensor]:
        """存**激活前**空间：`scaling` 是 log、`opacity` 是 logit、`xyz` 是绝对位置。"""
        with torch.no_grad():
            out = {
                "xyz": (self.anchor + self._clamped_offset()).detach().cpu(),
                "scaling": self.scaling.detach().cpu(),
                "rotation": self.rotation.detach().cpu(),
                "opacity": self.opacity.detach().cpu(),
                "color": self.color.detach().cpu(),
                "base_ring": self.base_ring.detach().cpu(),
                "ring_index": self.ring_index.detach().cpu(),
                "num_basis": torch.tensor(int(self.num_basis)),
            }
            if self.num_basis > 0:
                out.update({"xyz_b": self.xyz_b.detach().cpu(),
                            "rotation_b": self.rotation_b.detach().cpu(),
                            "color_b": self.color_b.detach().cpu()})
            return out

    def save_npz(self, path) -> None:
        import numpy as np

        data = {k: v.numpy() for k, v in self.state_dict_for_save().items()}
        np.savez(path, **data)

    @classmethod
    def load_npz(cls, path, config: BodyConfig) -> "BodyLayer":
        import numpy as np

        with np.load(path) as z:
            missing = [k for k in ("xyz", "scaling", "rotation", "opacity",
                                   "color", "base_ring", "ring_index")
                       if k not in z.files]
            if missing:
                raise ValueError(f"{path} 缺少字段 {missing}")
            has_basis = "xyz_b" in z.files
            k = int(z["xyz_b"].shape[0]) if has_basis else 0
            anchor = torch.from_numpy(z["xyz"])
            scaling = torch.from_numpy(z["scaling"]).exp()
            rotation = torch.from_numpy(z["rotation"])
            opacity = torch.sigmoid(torch.from_numpy(z["opacity"]))
            color = torch.from_numpy(z["color"])
            base_ring = torch.from_numpy(z["base_ring"])
            ring_index = torch.from_numpy(z["ring_index"])
            basis = ({name: torch.from_numpy(z[name].copy())
                      for name in ("xyz_b", "rotation_b", "color_b")}
                     if has_basis else {})
        layer = cls(anchor=anchor, scaling=scaling, rotation=rotation,
                    opacity=opacity, color=color, ring_index=ring_index,
                    base_ring=base_ring, config=config, num_basis=k)
        if has_basis:
            with torch.no_grad():
                layer.xyz_b.copy_(basis["xyz_b"])
                layer.rotation_b.copy_(basis["rotation_b"])
                layer.color_b.copy_(basis["color_b"])
        return layer


class LayeredAvatar:
    """头层 + 静态躯干层的**组合表示**：`deform` 返回两层 concat 后的高斯。

    刻意不是 `nn.Module`：训练/评测只读取它，参数由头层与躯干层各自持有；
    同时避免 `nn.Module.__getattr__` 与"把未知属性代理给头层"互相递归。

    其它属性（`binding_face_id`、`num_gaussians` 等）原样代理给头层，
    所以 `render_frame` / `forward_avatar` 不需要知道有躯干层。
    """

    def __init__(self, head, body, *, base_verts=None, faces=None,
                 uv_faces=None) -> None:
        self.head = head
        self.body = body
        self.head_off = False
        self._rest_tbn = None
        self._rest_base = None
        if base_verts is not None and faces is not None and uv_faces is not None:
            self.attach_rest(base_verts, faces, uv_faces)

    def attach_rest(self, base_verts, faces, uv_faces) -> None:
        """预计算头层高斯的 **base 帧静止位置**，用于连续运动权重。

        `rest = bary·base_verts[face] + TBN_base @ xyz_tangent`；`xyz_tangent`
        每帧随驱动参数变化，所以这里只缓存 TBN 与静止面点。
        """
        from .deform.tbn import compute_face_tbn

        dev = self.head.xyz.device
        base_verts = torch.as_tensor(base_verts, dtype=torch.float32, device=dev)
        faces = torch.as_tensor(faces, dtype=torch.long, device=dev)
        uv_faces = torch.as_tensor(uv_faces, dtype=torch.float32, device=dev)
        face = self.head.binding_face_id.long().to(dev).clamp_min(0)
        bary = self.head.binding_face_bary.float().to(dev)
        tri_all = base_verts[faces]                          # [F,3,3]
        tbn_all = compute_face_tbn(tri_all[None], uv_faces)[0]  # [F,3,3]
        tri = tri_all[face]                                  # [N,3,3]
        self._rest_base = (bary[..., None] * tri).sum(1)     # [N,3]
        self._rest_tbn = tbn_all[face]                       # [N,3,3]（列为基）

    def _smooth(self, y, lo, hi):
        x = ((y - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "head"), name)

    @property
    def num_gaussians(self) -> int:
        """两层合计（报告/显存/性能口径），不是只头层。"""
        return int(self.head.num_gaussians) + int(self.body.num_gaussians)

    def body_gaussians(self, mesh):
        verts = mesh.verts if hasattr(mesh, "verts") else mesh
        return self.body.gaussians(verts)

    def deform(self, mesh, weight):
        gs = self.head.deform(mesh, weight)
        if self.head_off:
            gs = type(gs)(xyz=gs.xyz, rotation=gs.rotation, scaling=gs.scaling,
                          opacity=gs.opacity * 0.0, color=gs.color, space=gs.space)
        weights = None
        if self.body.num_basis > 0 and weight is not None:
            # 与头层共用同一套 K 维系数；detach 保证体层不会反向改头层的表达空间。
            weights = self.head.weight_module(weight).detach()
        bg = self.body.gaussians(mesh.verts, weights)

        band = float(self.body.config.blend_band)
        margin = float(self.body.config.head_cut_margin)
        if band > 0:
            # 连续权重：颈线上下各 band/2 内 smoothstep。**位置也做混合**：
            # 头层高斯按静止 y 从 head 形变平滑过渡到 body 刚体（否则边界高斯
            # 仍跟头走，只在透明度上淡出，会在过渡带留下重影/漂移）。
            R, t = self.body.transform(mesh.verts)
            y0 = self.body.base_ring.mean(0)[1]              # base 帧颈根 y
            lo, hi = y0 - 0.5 * band, y0 + 0.5 * band
            fade = bool(self.body.config.blend_fade)
            if self._rest_tbn is not None:
                # 头层切空间偏移 → base 帧静止位置
                if (self.head.config.use_weight_proj and weight is not None):
                    wb = self.head.weight_module(weight)
                elif weight is not None:
                    wb = weight[:, :self.head.num_basis]
                else:
                    wb = None
                xyz_t = self.head.xyz[None].expand(int(mesh.verts.shape[0]), -1, -1)
                if wb is not None:
                    xyz_t = xyz_t + torch.einsum("bk,knj->bnj", wb,
                                                 self.head.xyz_b)
                rest = self._rest_base[None] + torch.einsum(
                    "nij,bnj->bni", self._rest_tbn, xyz_t)
                p_body = torch.einsum("bnj,bij->bni", rest, R) + t[:, None, :]
                w_head = self._smooth(rest[..., 1], lo, hi)   # [B,N]
                gs = type(gs)(
                    xyz=(w_head[..., None] * gs.xyz
                         + (1.0 - w_head)[..., None] * p_body),
                    rotation=gs.rotation, scaling=gs.scaling,
                    opacity=(gs.opacity * w_head[..., None] if fade
                             else gs.opacity),
                    color=gs.color, space=gs.space)
            else:
                # 没有 base 网格时退化为只淡出（旧原型）
                centre = (self.body.base_ring @ R.transpose(1, 2)
                          + t[:, None, :]).mean(1)
                lo2 = centre[:, 1] - 0.5 * band
                hi2 = centre[:, 1] + 0.5 * band
                w_head = self._smooth(gs.xyz[..., 1], lo2[:, None], hi2[:, None])
                gs = type(gs)(xyz=gs.xyz, rotation=gs.rotation,
                              scaling=gs.scaling,
                              opacity=(gs.opacity * w_head[..., None] if fade
                                       else gs.opacity),
                              color=gs.color, space=gs.space)
            # 体层按自己的静止 y 淡入（下方 1，上方 0）
            body_y = (self.body.anchor + self.body._clamped_offset())[..., 1]
            w_body = self._smooth(body_y, lo, hi)[None]
            bg = type(bg)(xyz=bg.xyz, rotation=bg.rotation, scaling=bg.scaling,
                          opacity=(bg.opacity * (1.0 - w_body)[..., None] if fade
                                   else bg.opacity),
                          color=bg.color, space=bg.space)
        elif margin > 0:
            # 硬切：头层在颈根环以下不绘制（旧的对照）。
            R, t = self.body.transform(mesh.verts)
            centre = (self.body.base_ring @ R.transpose(1, 2)
                      + t[:, None, :]).mean(1)
            cut = centre[:, 1] - margin
            keep = (gs.xyz[..., 1] > cut[:, None]).to(gs.opacity.dtype)
            gs = type(gs)(xyz=gs.xyz, rotation=gs.rotation, scaling=gs.scaling,
                          opacity=gs.opacity * keep[..., None],
                          color=gs.color, space=gs.space)
        return GaussianSet(
            xyz=torch.cat([gs.xyz, bg.xyz], 1),
            rotation=torch.cat([gs.rotation, bg.rotation], 1),
            scaling=torch.cat([gs.scaling, bg.scaling], 1),
            opacity=torch.cat([gs.opacity, bg.opacity], 1),
            color=torch.cat([gs.color, bg.color], 1),
            space="world")


def build_body_layer(
    verts: torch.Tensor,
    tris: torch.Tensor,
    *,
    ring_index: torch.Tensor,
    base_ring: torch.Tensor,
    config: BodyConfig,
    K: torch.Tensor | None = None,
    w2c: torch.Tensor | None = None,
    image: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    num_basis: int = 0,
) -> BodyLayer:
    """按配置采样躯干网格并构造 `BodyLayer`。

    `color_init="image"` 时必须给 `K/w2c/image`（base 帧的相机与原图）。
    """
    xyz, normals = sample_surface(
        verts, tris, spacing=float(config.spacing),
        max_gaussians=int(config.max_gaussians), normal=config.normal)
    rotation = normals_to_quaternions(normals)
    tangent = float(config.spacing) * float(config.scale_tangent)
    scaling = torch.tensor([tangent, tangent, float(config.scale_normal)])
    scaling = scaling[None].expand(xyz.shape[0], -1).clone()

    if config.color_init == "image":
        if K is None or w2c is None or image is None:
            raise ValueError("body.color_init=image 需要 K/w2c/image")
        rgb = project_image_colors(xyz, K=K, w2c=w2c, image=image, mask=mask)
        color = rgb2sh0(rgb)[:, None, :]
    else:
        color = torch.zeros(xyz.shape[0], 1, 3)

    return BodyLayer(
        anchor=xyz, scaling=scaling, rotation=rotation, color=color,
        ring_index=torch.as_tensor(ring_index).long(),
        base_ring=torch.as_tensor(base_ring).float(),
        config=config,
        num_basis=int(num_basis),
    )
