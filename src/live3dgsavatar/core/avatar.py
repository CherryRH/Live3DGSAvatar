"""高斯 avatar 的参数容器。

职责边界：
- **只持有参数与绑定**，不持有优化器、不做渲染、不做 I/O 之外的副作用；
- 序列化只做「参数 ↔ PLY」的映射，模型定义（层数/维度）由 `AvatarConfig` 显式给出。

参数形状（N = 高斯数，K = 约简基数量）::

    xyz      [N, 3]        opacity [N, 1]（logit）    scaling [N, 3]（log）
    rotation [N, 4]        color   [N, 1, 3]（SH DC）
    xyz_b      [K, N, 3]      rotation_b [K, N, 4]      color_b [K, N, 1, 3]

⚠️ 只对 **xyz / rotation / color** 做 blendshape 混合；
**opacity 与 scaling 不参与**（参照实现亦然，是约简高斯 blendshape 的关键设计）。
"""

from __future__ import annotations

from pathlib import Path as Path_type

import math
from dataclasses import dataclass, field
from typing import Sequence

import torch
from torch import nn

from .deform.bind import Binding, MeshBinder, matrix_to_quaternion
from .deform.blend import GaussianBlendField
from .types import GaussianSet, Mesh

# SH 0 阶归一化常数；rgb2sh0/shh0_2rgb 与之互逆
SH_C0 = 0.28209479177387814


def _opt_float(value) -> float | None:
    """yaml 里的可选浮点：缺失/None 保持 None。"""
    return None if value is None else float(value)


@dataclass
class AvatarConfig:
    """模型结构定义。**必须完整描述网络**，否则 PLY 中的 `weight_module` 无法还原。

    Attributes:
        tex_size: UV 图边长，决定高斯数量（有效 texel 数）
        num_basis_in: 驱动参数维度 D（离线 FLAME 为 129，NeRSemble 为 100）
        num_basis_blend: 约简后的基数量 K
        mlp_hidden: 权重投影 MLP 的隐藏层宽度；空元组表示单层线性映射
        use_weight_proj: 是否启用权重投影；False 时直接用前 K 维驱动参数
        init_opacity / init_scaling: 初始化值（激活前空间由 `inverse_*` 处理）
        init_scale_tangent / init_scale_normal: 盘状初始化。给了就按
            (切向, 切向, 法向) 逐轴设尺度，高斯一开始就是贴在绑定面上的小圆片；
            缺省（None）沿用 `init_scaling` 的各向同性球。UV 网格的 texel 间距
            决定了切向下限：圆片比 texel 还小就会在网格上留下条纹/空洞，
            所以盘状初始化应该给到 texel 间距量级（256² 头上约 2.2 mm）。
    """

    tex_size: int = 256
    num_basis_in: int = 129
    num_basis_blend: int = 20
    mlp_hidden: tuple[int, ...] = (128, 128)
    use_weight_proj: bool = True
    init_opacity: float = 0.5
    init_scaling: float = 0.0008
    init_scale_tangent: float | None = None
    init_scale_normal: float | None = None
    sh_degree: int = 0

    def __post_init__(self) -> None:
        if self.tex_size <= 0:
            raise ValueError(f"tex_size 必须为正，实际 {self.tex_size}")
        if self.num_basis_blend <= 0:
            raise ValueError(f"num_basis_blend 必须为正，实际 {self.num_basis_blend}")
        if self.use_weight_proj and self.num_basis_in <= 0:
            raise ValueError("启用 use_weight_proj 时 num_basis_in 必须为正")
        for name in ("init_scale_tangent", "init_scale_normal"):
            value = getattr(self, name)
            if value is not None and float(value) <= 0:
                raise ValueError(f"{name} 必须为正，实际 {value}")

    @classmethod
    def from_yaml(cls, path, *, section: str = "model") -> "AvatarConfig":
        """从（RGBAvatar 格式的）模型 `config.yaml` 读结构。

        兼容点：
        - 键名直接沿用 RGBAvatar（`tex_size` / `num_basis_in` / `num_basis_blend`
          / `init_opacity` / `init_scaling` / `use_weight_proj`）
        - `use_blend` / `use_mlp_proj` 这两个旧开关：`use_blend=False` 等价于
          不做权重投影（直接用前 K 维），`use_mlp_proj=False` 等价于单层线性映射
        - 缺的键用本类默认值，不报错 —— 老 config 可能没有 `mlp_hidden`

        Args:
            path: yaml 路径
            section: 取哪一节（默认 `model`；缺省时兼容 `structure`）
        """
        import yaml

        raw = yaml.safe_load(Path_type(path).read_text(encoding="utf-8")) or {}
        sec = raw.get(section) or {}
        # 阶段模板把结构放在 `structure` 下（例如 configs/fit_template.yaml）；
        # 旧模型 config.yaml 仍使用 `model`。两者只需有一个。
        if not sec and section == "model":
            sec = raw.get("structure") or {}
        if not isinstance(sec, dict):
            raise ValueError(f"{path} 的 {section!r} 节不是映射")

        tex_size = int(sec.get("tex_size", cls.tex_size))
        num_basis_in = int(sec.get("num_basis_in", cls.num_basis_in))
        num_basis_blend = int(sec.get("num_basis_blend", cls.num_basis_blend))
        use_weight_proj = bool(sec.get(
            "use_weight_proj", sec.get("use_blend", cls.use_weight_proj)))
        use_mlp_proj = bool(sec.get("use_mlp_proj", True))
        hidden = sec.get("mlp_hidden")
        mlp_hidden = tuple(int(v) for v in hidden) if hidden is not None else (
            cls.mlp_hidden if use_mlp_proj else ())
        return cls(
            tex_size=tex_size,
            num_basis_in=num_basis_in,
            num_basis_blend=num_basis_blend,
            mlp_hidden=mlp_hidden,
            use_weight_proj=use_weight_proj,
            init_opacity=float(sec.get("init_opacity", cls.init_opacity)),
            init_scaling=float(sec.get("init_scaling", cls.init_scaling)),
            init_scale_tangent=_opt_float(sec.get("init_scale_tangent")),
            init_scale_normal=_opt_float(sec.get("init_scale_normal")),
            sh_degree=int(sec.get("sh_degree", cls.sh_degree)),
        )

    @classmethod
    def from_dict(cls, section: dict) -> "AvatarConfig":
        """从"形状"字典构造（`profile.structure` 的形态）。

        与 `from_yaml` 同一套键与兼容规则；`section` 直接是 `model:` 块的内容。
        """
        sec = dict(section or {})
        if not isinstance(sec, dict):
            raise ValueError("structure 不是映射")
        use_weight_proj = bool(sec.get(
            "use_weight_proj", sec.get("use_blend", cls.use_weight_proj)))
        use_mlp_proj = bool(sec.get("use_mlp_proj", True))
        hidden = sec.get("mlp_hidden")
        mlp_hidden = tuple(int(v) for v in hidden) if hidden is not None else (
            cls.mlp_hidden if use_mlp_proj else ())
        return cls(
            tex_size=int(sec.get("tex_size", cls.tex_size)),
            num_basis_in=int(sec.get("num_basis_in", cls.num_basis_in)),
            num_basis_blend=int(sec.get("num_basis_blend", cls.num_basis_blend)),
            mlp_hidden=mlp_hidden,
            use_weight_proj=use_weight_proj,
            init_opacity=float(sec.get("init_opacity", cls.init_opacity)),
            init_scaling=float(sec.get("init_scaling", cls.init_scaling)),
            init_scale_tangent=_opt_float(sec.get("init_scale_tangent")),
            init_scale_normal=_opt_float(sec.get("init_scale_normal")),
            sh_degree=int(sec.get("sh_degree", cls.sh_degree)),
        )

    @property
    def num_basis(self) -> int:
        """实际参与线性混合的基数量。"""
        return self.num_basis_blend if self.use_weight_proj else self.num_basis_in

    def build_weight_module(self) -> nn.Module:
        """按配置构造 `D → K` 的权重投影模块。"""
        if not self.use_weight_proj:
            return nn.Identity()
        layers: list[nn.Module] = []
        prev = self.num_basis_in
        for hidden in self.mlp_hidden:
            layers += [nn.Linear(prev, hidden), nn.ReLU()]
            prev = hidden
        layers.append(nn.Linear(prev, self.num_basis_blend))
        return nn.Sequential(*layers)


def inverse_sigmoid(x: float) -> float:
    return math.log(x / (1.0 - x))


def rgb2sh0(rgb: torch.Tensor) -> torch.Tensor:
    """`[0,1]` 颜色 → SH DC 系数。"""
    return (rgb - 0.5) / SH_C0


def sh0_to_rgb(sh: torch.Tensor) -> torch.Tensor:
    """SH DC 系数 → `[0,1]` 颜色（`rgb2sh0` 的逆）。"""
    return sh * SH_C0 + 0.5


class GaussianAvatar(nn.Module):
    """约简高斯 blendshape avatar 的参数容器。

    参数以 `nn.Parameter` 持有，可直接交给优化器；未启用训练时也可只做前向。
    """

    def __init__(self, config: AvatarConfig, binding: Binding) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("binding_face_id", binding.face_id.to(torch.long))
        self.register_buffer("binding_face_bary", binding.face_bary.to(torch.float32))
        self.register_buffer("valid_binding_mask", binding.valid_mask.to(torch.bool))

        n = int(self.binding_face_id.shape[0])
        k = config.num_basis
        self.register_buffer(
            "binding_detached",
            (torch.zeros(n, dtype=torch.bool) if binding.detached is None
             else binding.detached.to(torch.bool)))
        # E13 root-follow 组：detached 行为世界 rest 坐标，逐帧乘一个全局 T_root。
        self.register_buffer("follow_root", torch.zeros(n, dtype=torch.bool))
        self.register_buffer("follow_rest_xyz", torch.zeros(n, 3))
        self.register_buffer("follow_rest_rotation",
                             torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1))
        self.register_buffer("root_vertex_ids", torch.empty(0, dtype=torch.long))
        self.register_buffer("root_rest_verts", torch.zeros(0, 3))
        self.num_gaussians = n
        self.num_basis = k
        # `valid_binding_mask` 有两种语义：
        #   - UV 绑定：长度 tex_size²，是"哪些 texel 有效"（给 uv_texture 用）
        #   - 合并后的统一集合：长度 == 高斯数，是"哪些高斯有效"
        # 只有后者能跟着 split/prune 一起索引；前者保持不动。
        self._mask_per_gaussian = (
            int(self.valid_binding_mask.numel()) == int(self.num_gaussians))

        # 基态：位置为 0（真实位置由绑定面决定），颜色为 0（由 fast_forward 或训练填充）
        self.xyz = nn.Parameter(torch.zeros(n, 3))
        self.opacity = nn.Parameter(
            torch.full((n, 1), inverse_sigmoid(config.init_opacity)))
        if (config.init_scale_tangent is None
                and config.init_scale_normal is None):
            self.scaling = nn.Parameter(
                torch.full((n, 3), math.log(config.init_scaling)))
        else:
            # 盘状初始化：切空间 (x, y) 是面内两轴、z 是法向。单位旋转下
            # 局部 z 轴正好落在绑定面法线上，所以只压 z 就能得到贴面小圆片。
            st = float(config.init_scale_tangent if config.init_scale_tangent
                       is not None else config.init_scaling)
            sn = float(config.init_scale_normal if config.init_scale_normal
                       is not None else config.init_scaling)
            scale = torch.tensor([st, st, sn]).log()
            self.scaling = nn.Parameter(scale.repeat(n, 1))
        self.rotation = nn.Parameter(
            torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1))
        self.color = nn.Parameter(torch.zeros(n, 1, 3))

        # 基：初始化为 0，残差由训练学习
        self.xyz_b = nn.Parameter(torch.zeros(k, n, 3))
        self.rotation_b = nn.Parameter(torch.zeros(k, n, 4))
        self.color_b = nn.Parameter(torch.zeros(k, n, 1, 3))

        self.weight_module = config.build_weight_module()
        # E18：root-follow torso 行独立的小 MLP（与头 MLP 解耦）。
        self.torso_mlp: nn.Module | None = None
        self.torso_pose = False
        self.torso_input_dim = 0
        self.torso_input_mode = "blend"
        self.torso_depth = 0
        self.torso_rotation_basis = False
        self.torso_color_basis = False

    def enable_torso_mlp(self, hidden: int = 32, pose: bool = False,
                         input_mode: str | None = None, depth: int = 1,
                         rotation_basis: bool = False,
                         color_basis: bool = False) -> None:
        """创建独立的 torso MLP：输入 full(D+9)/pose(9)/blend(D) → hidden → K。"""
        if self.torso_mlp is not None:
            return
        mode = str(input_mode or ("full" if pose else "blend"))
        if mode not in ("full", "pose", "blend"):
            raise ValueError(f"torso input mode 只能是 full/pose/blend，实际 {mode!r}")
        d = {"full": int(self.config.num_basis_in) + 9,
             "pose": 9, "blend": int(self.config.num_basis_in)}[mode]
        k = int(self.num_basis)
        self.torso_pose = mode in ("full", "pose")
        self.torso_input_mode = mode
        self.torso_input_dim = int(d)
        self.torso_depth = int(depth)
        self.torso_rotation_basis = bool(rotation_basis)
        self.torso_color_basis = bool(color_basis)
        layers: list[nn.Module] = []
        prev = int(d)
        for _ in range(max(1, int(depth))):
            layers += [nn.Linear(prev, int(hidden)), nn.ReLU()]
            prev = int(hidden)
        layers.append(nn.Linear(prev, k))
        self.torso_mlp = nn.Sequential(*layers).to(self.xyz.device)

    # ------------------------------------------------------------ 属性分组 --
    def parameter_groups(self) -> dict[str, nn.Parameter]:
        """按语义分组，供优化器分别设置学习率。"""
        return {
            "xyz": self.xyz,
            "opacity": self.opacity,
            "scaling": self.scaling,
            "rotation": self.rotation,
            "f_dc": self.color,
            "xyz_b": self.xyz_b,
            "rotation_b": self.rotation_b,
            "f_dc_b": self.color_b,
            # 权重投影 MLP：训练时要单独给学习率（RGBAvatar 的 weight_module_lr），
            # 它不属于上面的基，但优化器必须能单独配置它。
            **({"weight_module": self.weight_module} if
               self.config.use_weight_proj else {}),
            **({"torso_mlp": self.torso_mlp} if self.torso_mlp is not None else {}),
        }

    def to_binding(self) -> Binding:
        return Binding(
            face_id=self.binding_face_id,
            face_bary=self.binding_face_bary,
            valid_mask=self.valid_binding_mask,
            detached=self.binding_detached,
        )

    @property
    def detached_rows(self) -> torch.Tensor:
        """`[N]` bool，True = 未绑定（世界坐标、不参与形变）的行。"""
        return self.binding_detached

    @property
    def num_detached(self) -> int:
        return int(self.binding_detached.sum())

    def build_blend_field(self, use_cuda_kernel: bool = False) -> GaussianBlendField:
        """构造 `BlendField`：驱动参数 → 切空间高斯。"""
        wm = self.weight_module if self.config.use_weight_proj else None
        return GaussianBlendField(
            base_xyz=self.xyz,
            base_rotation=self.rotation,
            base_color=self.color,
            base_opacity=self.opacity,
            base_scaling=self.scaling,
            basis_xyz=self.xyz_b,
            basis_rotation=self.rotation_b,
            basis_color=self.color_b,
            weight_module=wm,
            num_basis_in=self.config.num_basis_in,
            use_cuda_kernel=use_cuda_kernel,
        )

    def build_binder(self) -> MeshBinder:
        """返回绑定器。

        **同一实例会被复用**：`MeshBinder` 内部缓存了「去重后的绑定面 + 反查索引」
        （纯模板依赖）。若每次调用都新建实例，该缓存每帧都会失效，
        `torch.unique` 就会每帧重跑一次（CPU 上约 2 ms）—— 那比不做优化还慢。
        `deform()` 每帧都会取一次 binder，因此这里必须缓存。
        """
        cached = getattr(self, "_binder_cache", None)
        if cached is None:
            cached = MeshBinder(self.to_binding())
            self._binder_cache = cached                 # type: ignore[attr-defined]
        return cached

    # ---------------------------------------------------------------- 前向 --
    def deform(
        self,
        mesh: Mesh,
        blend_weight: torch.Tensor | None = None,
        use_cuda_kernel: bool = False,
    ) -> GaussianSet:
        """网格 + 驱动参数 → 世界空间高斯。

        Args:
            mesh: `[B, V, 3]`（须与 `blend_weight` 的 batch 一致，且拓扑与模板相同）
            blend_weight: `[B, D]`；``None`` 表示只用基态（不做混合）
        """
        field = self.build_blend_field(use_cuda_kernel=use_cuda_kernel)
        # blend_weight=None → 只用基态（对应参照 blend_start_iter 之前的行为）
        tangent = field(blend_weight, batch_size=mesh.batch_size)
        tangent = tangent.to(mesh.verts.device)
        out = self.build_binder().bind(tangent, mesh)
        return self._apply_root_follow(out, mesh, blend_weight)

    def set_root_follow(self, rows: torch.Tensor, rest_xyz: torch.Tensor,
                        rest_rotation: torch.Tensor,
                        root_vertex_ids: torch.Tensor,
                        root_rest_verts: torch.Tensor) -> int:
        """把一批 detached 行标记为 root-follow：逐帧共享一个 T_root。"""
        rows = rows.to(self.xyz.device).bool()
        k = int(rows.sum())
        if k == 0:
            return 0
        with torch.no_grad():
            self.follow_root[rows] = True
            self.follow_rest_xyz[rows] = rest_xyz.to(
                device=self.xyz.device, dtype=self.xyz.dtype)
            self.follow_rest_rotation[rows] = rest_rotation.to(
                device=self.xyz.device, dtype=self.xyz.dtype)
            self.root_vertex_ids = root_vertex_ids.to(
                device=self.xyz.device, dtype=torch.long)
            self.root_rest_verts = root_rest_verts.to(
                device=self.xyz.device, dtype=self.xyz.dtype)
        return k

    def _root_transform(self, mesh: Mesh) -> tuple[torch.Tensor, torch.Tensor]:
        """颈根顶点 Kabsch：返回每 batch 的 R [B,3,3] 与 t [B,3]。"""
        ids = self.root_vertex_ids
        rest = self.root_rest_verts
        if ids.numel() == 0:
            raise RuntimeError("follow_root 行存在，但没有 root_vertex_ids")
        cur = mesh.verts[:, ids]                                # [B,V,3]
        rest_mean = rest.mean(dim=0, keepdim=True)
        cur_mean = cur.mean(dim=1, keepdim=True)
        A = rest - rest_mean
        B = cur - cur_mean
        H = A.transpose(0, 1) @ B                               # [B,3,3]
        U, _, Vt = torch.linalg.svd(H)
        R = Vt.transpose(-1, -2) @ U.transpose(-1, -2)
        det = torch.linalg.det(R)
        fix = torch.ones((R.shape[0], 3), device=R.device, dtype=R.dtype)
        fix[:, 2] = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
        # 用 Vt 的最后一列翻转修正镜像
        Vt = Vt.clone()
        Vt[:, -1, :] = Vt[:, -1, :] * fix[:, 2:3]
        R = Vt.transpose(-1, -2) @ U.transpose(-1, -2)
        t = cur_mean[:, 0] - (R @ rest_mean[0].unsqueeze(-1)).squeeze(-1)
        return R, t

    def _apply_root_follow(self, gaussians: GaussianSet, mesh: Mesh,
                           blend_weight: torch.Tensor | None = None) -> GaussianSet:
        if not bool(self.follow_root.any()):
            return gaussians
        R, t = self._root_transform(mesh)                       # [B,3,3]/[B,3]
        rest = self.follow_rest_xyz                             # [N,3]
        local = rest[None].expand(mesh.batch_size, -1, -1)
        w = None
        if self.torso_mlp is not None:
            # 小 MLP 只在 root 局部空间输出低频变形；不碰 head 的冻结 MLP。
            bw = (torch.zeros(mesh.batch_size, self.config.num_basis_in,
                              device=mesh.verts.device, dtype=self.xyz.dtype)
                  if blend_weight is None
                  else blend_weight.to(device=mesh.verts.device,
                                       dtype=self.xyz.dtype))
            rot6 = R[:, :, :2].reshape(R.shape[0], 6)
            if self.torso_input_mode == "full":
                bw = torch.cat([bw, rot6, t], dim=-1)
            elif self.torso_input_mode == "pose":
                bw = torch.cat([rot6, t], dim=-1)
            w = self.torso_mlp(bw)                              # [B,K]
            rows = self.follow_root
            delta = torch.einsum("bk,knc->bnc", w, self.xyz_b[:, rows])
            local = local.clone()
            local[:, rows] = local[:, rows] + delta
        world = (local @ R.transpose(-1, -2)) + t[:, None, :]
        qR = matrix_to_quaternion(R)                            # [B,4]
        from .deform.bind import quaternion_multiply
        rot = quaternion_multiply(qR[:, None, :],
                                  self.follow_rest_rotation[None])
        color = gaussians.color
        if w is not None and self.torso_rotation_basis:
            rows = self.follow_root
            dr = torch.einsum("bk,knc->bnc", w, self.rotation_b[:, rows])
            norm = dr.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            eye = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dr.device,
                               dtype=dr.dtype).view(1, 1, 4)
            qd = torch.where(norm > 1e-7, dr / norm, eye.expand_as(dr))
            rot = rot.clone()
            rot[:, rows] = quaternion_multiply(rot[:, rows], qd)
        if w is not None and self.torso_color_basis:
            rows = self.follow_root
            dc = torch.einsum("bk,knqc->bnqc", w, self.color_b[:, rows])
            color = color.clone()
            color[:, rows] = color[:, rows] + dc
        keep = self.follow_root.view(1, -1, 1)
        xyz = torch.where(keep, world, gaussians.xyz)
        rotation = torch.where(keep, rot, gaussians.rotation)
        return GaussianSet(xyz=xyz, rotation=rotation,
                           scaling=gaussians.scaling,
                           opacity=gaussians.opacity,
                           color=color, space="world")

    def split_unified(self, indices: torch.Tensor, *,
                      scale_factor: float = 0.5,
                      opacity_factor: float = 0.5,
                      jitter: float = 0.8,
                      pattern: str = "random",
                      phase: int = 0,
                      mode: str = "copy") -> int:
        """统一集合分裂：含 blendshape 基。

        Args:
            indices: 要分裂的高斯（按残差挑出来的"欠重建"位置）。
            scale_factor / opacity_factor: 副本的尺度/不透明度倍率。
            jitter: 位移倍数（单位：1σ）。**必须 > 0**：原地复制会得到
                两个完全重合的高斯，既不增加覆盖，又让后续 split 反复选中
                同一批位置。
            pattern: `random` 随机方向；`quad` 切平面 4 方向轮转。
            phase: quad 方向的轮转相位（每轮 45°）。
            mode:
                ``copy``      父高斯不动，追加一个"更小更淡"的副本。总量增加，
                              画面偏软（历史默认）。
                ``subdivide`` 父高斯替换成**两个**子高斯：两者都缩到
                              `scale_factor`、**透明度不变**，位置沿 ±方向
                              分开。radiance 总量近似不变，但等效分辨率翻倍 ——
                              用来补精细纹理。
        """
        idx = indices.to(self.xyz.device).long()
        if idx.numel() == 0:
            return 0
        total = int(self.num_gaussians + idx.numel())
        if total > int(self.config.tex_size) ** 2:
            raise RuntimeError(
                f"分裂后 {total} 超过 tex_size={self.config.tex_size} 容量")
        def cat(a, b):
            return torch.cat([a, b], dim=0)
        # 副本位置 = 父位置 + 方向 × 父尺度 × jitter（切空间内，
        # 与 `xyz` 同一坐标系，绑定变换会把它一起带到世界空间）。
        #
        # pattern:
        #   random  随机方向（探索，但同一 texel 多次分裂方向不固定）
        #   quad    切平面内 4 个正交方向轮转，phase 每轮转 45°
        #           —— 相当于把一个 texel 细分成 4 个子格，适合补高频纹理
        base_xyz = self.xyz.data[idx]
        base_scaling = self.scaling.data[idx]
        base_opacity = self.opacity.data[idx]
        if float(jitter) > 0:
            sigma = torch.exp(base_scaling) * float(jitter)
            if pattern == "quad":
                k = torch.arange(idx.numel(), device=base_xyz.device)
                ang = (k % 4).to(base_xyz.dtype) * (math.pi / 2)
                ang = ang + float(phase) * (math.pi / 4)
                zero = torch.zeros_like(ang)
                direction = torch.stack([torch.cos(ang), torch.sin(ang), zero],
                                        dim=-1)
                offset = direction * sigma
            else:
                offset = torch.randn_like(base_xyz) * sigma
        else:
            offset = torch.zeros_like(base_xyz)

        if mode == "subdivide":
            # 父 -> 两个子：都缩到 scale_factor，透明度不变，位置沿 ± 分开
            child_xyz = base_xyz - offset
            parent_xyz = base_xyz + offset
            child_scaling = base_scaling + math.log(float(scale_factor))
            child_opacity = base_opacity
            new_xyz = child_xyz
            new_scaling = child_scaling
            new_opacity = child_opacity
            # 原地改父（先复制，避免之后 concat 时别名）
            xyz_all = self.xyz.data.clone()
            scaling_all = self.scaling.data.clone()
            xyz_all[idx] = parent_xyz
            scaling_all[idx] = child_scaling
            opacity_all = self.opacity.data
        else:
            new_xyz = base_xyz + offset
            new_scaling = base_scaling + math.log(float(scale_factor))
            new_opacity = base_opacity + math.log(float(opacity_factor))
            xyz_all = self.xyz.data
            scaling_all = self.scaling.data
            opacity_all = self.opacity.data
        self.binding_face_id = cat(self.binding_face_id, self.binding_face_id[idx])
        self.binding_face_bary = cat(self.binding_face_bary, self.binding_face_bary[idx])
        self.binding_detached = cat(self.binding_detached,
                                    self.binding_detached[idx])
        if getattr(self, "_mask_per_gaussian", False):
            self.valid_binding_mask = cat(self.valid_binding_mask,
                                          self.valid_binding_mask[idx])
        self.xyz = nn.Parameter(cat(xyz_all, new_xyz))
        self.opacity = nn.Parameter(cat(opacity_all, new_opacity))
        self.scaling = nn.Parameter(cat(scaling_all, new_scaling))
        self.rotation = nn.Parameter(cat(self.rotation.data, self.rotation.data[idx]))
        self.color = nn.Parameter(cat(self.color.data, self.color.data[idx]))
        self.xyz_b = nn.Parameter(torch.cat(
            [self.xyz_b.data, self.xyz_b.data[:, idx]], dim=1))
        self.rotation_b = nn.Parameter(torch.cat(
            [self.rotation_b.data, self.rotation_b.data[:, idx]], dim=1))
        self.color_b = nn.Parameter(torch.cat(
            [self.color_b.data, self.color_b.data[:, idx]], dim=1))
        self.follow_root = cat(self.follow_root, self.follow_root[idx])
        self.follow_rest_xyz = cat(self.follow_rest_xyz,
                                   self.follow_rest_xyz[idx])
        self.follow_rest_rotation = cat(self.follow_rest_rotation,
                                        self.follow_rest_rotation[idx])
        # root-follow 行分裂后，子行的 rest 必须用**新位置**，否则会与父行
        # 完全重合（rest 是 root 组的真实世界位置，不是切空间 offset）。
        n_new = int(idx.numel())
        if n_new > 0:
            fol = self.follow_root[-n_new:]
            if bool(fol.any()):
                rest_new = self.follow_rest_xyz[-n_new:].clone()
                rest_new[fol] = new_xyz[fol]
                self.follow_rest_xyz[-n_new:] = rest_new
        self.num_gaussians = total
        self._binder_cache = None
        return int(idx.numel())

    def prune_unified(self, keep: torch.Tensor) -> int:
        """按 bool mask 剪枝。"""
        keep = keep.to(self.xyz.device).bool()
        removed = int((~keep).sum())
        if removed == 0:
            return 0
        if int(keep.sum()) == 0:
            raise RuntimeError("剪枝后模型为空")
        self.binding_face_id = self.binding_face_id[keep].clone()
        self.binding_face_bary = self.binding_face_bary[keep].clone()
        self.binding_detached = self.binding_detached[keep].clone()
        if getattr(self, "_mask_per_gaussian", False):
            self.valid_binding_mask = self.valid_binding_mask[keep].clone()
        for name in ("xyz", "opacity", "scaling", "rotation", "color"):
            setattr(self, name, nn.Parameter(getattr(self, name).data[keep].clone()))
        self.xyz_b = nn.Parameter(self.xyz_b.data[:, keep].clone())
        self.rotation_b = nn.Parameter(self.rotation_b.data[:, keep].clone())
        self.color_b = nn.Parameter(self.color_b.data[:, keep].clone())
        self.follow_root = self.follow_root[keep].clone()
        self.follow_rest_xyz = self.follow_rest_xyz[keep].clone()
        self.follow_rest_rotation = self.follow_rest_rotation[keep].clone()
        self.num_gaussians = int(keep.sum())
        self._binder_cache = None
        return removed

    # ------------------------------------------------------- 自由高斯（生长） --
    def append_free(self, xyz: torch.Tensor, color: torch.Tensor,
                    scaling: torch.Tensor, rotation: torch.Tensor,
                    opacity: torch.Tensor) -> int:
        """追加一批**未绑定**的高斯（生长路线的"出生"）。

        与 `split_unified` 的分工：那个是"复制已有高斯"（继承父行的面/基），
        这个是从**图像证据**造新行 —— 它不属于任何三角面，`xyz` 直接是
        **世界坐标**，形变基为零且永远冻结（`detach` 语义）。所以出生不需要
        拓扑、不受 texel 容量约束，也不会跟着头动。

        Args:
            xyz: `[M, 3]` 世界坐标
            color: `[M, 1, 3]` SH DC 系数（用 `rgb2sh0` 从 [0,1] 颜色转）
            scaling: `[M, 3]` **线性**尺度（米），内部转 log
            rotation: `[M, 4]` 四元数 WXYZ
            opacity: `[M, 1]` **logit**（用 `inverse_sigmoid`）

        Returns:
            实际追加的行数
        """
        m = int(xyz.shape[0])
        if m == 0:
            return 0
        for name, t, shape in (("color", color, (m, 1, 3)),
                               ("scaling", scaling, (m, 3)),
                               ("rotation", rotation, (m, 4)),
                               ("opacity", opacity, (m, 1))):
            if tuple(t.shape) != shape:
                raise ValueError(
                    f"append_free: {name} 形状应为 {shape}，实际 {tuple(t.shape)}")
        dev = self.xyz.device
        dt = self.xyz.dtype
        cat = torch.cat

        def grow(param, rows):
            return nn.Parameter(cat([param.data, rows.to(device=dev, dtype=dt)],
                                    dim=0))

        self.xyz = grow(self.xyz, xyz)
        self.opacity = grow(self.opacity, opacity)
        self.scaling = grow(self.scaling, torch.log(scaling.clamp_min(1e-6)))
        self.rotation = grow(self.rotation, rotation)
        self.color = grow(self.color, color)
        self.binding_face_id = cat([self.binding_face_id,
                                    torch.full((m,), -1, dtype=torch.long,
                                               device=dev)])
        self.binding_face_bary = cat([
            self.binding_face_bary,
            torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32)
            .repeat(m, 1)])
        self.binding_detached = cat([
            self.binding_detached,
            torch.ones(m, dtype=torch.bool, device=dev)])
        if getattr(self, "_mask_per_gaussian", False):
            self.valid_binding_mask = cat([
                self.valid_binding_mask,
                torch.ones(m, dtype=torch.bool, device=dev)])

        zeros = torch.zeros(self.num_basis, m, 3, device=dev, dtype=dt)
        self.xyz_b = nn.Parameter(cat([self.xyz_b.data, zeros], dim=1))
        self.rotation_b = nn.Parameter(cat(
            [self.rotation_b.data, torch.zeros(self.num_basis, m, 4,
                                              device=dev, dtype=dt)], dim=1))
        self.color_b = nn.Parameter(cat(
            [self.color_b.data, torch.zeros(self.num_basis, m, 1, 3,
                                            device=dev, dtype=dt)], dim=1))
        self.follow_root = cat([self.follow_root,
                                torch.zeros(m, dtype=torch.bool, device=dev)])
        self.follow_rest_xyz = cat([self.follow_rest_xyz,
                                    torch.zeros(m, 3, device=dev, dtype=dt)])
        self.follow_rest_rotation = cat([
            self.follow_rest_rotation,
            torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev, dtype=dt).repeat(m, 1)])
        self.num_gaussians = int(self.num_gaussians) + m
        self._binder_cache = None
        return m

    def detach_rows(self, mask: torch.Tensor,
                    world_xyz: torch.Tensor | None = None) -> int:
        """把绑定行改成"自由"行（**毕业**）：烘位置、清形变基。

        生长路线里"头层长出来的高斯一旦进入躯干区就不再属于头" —— 这里就是
        那一步。`xyz` 从"切空间偏移"改成"世界坐标"，形变基清零并且之后由
        `RowFreezer` 的列掩码永久冻结。

        Args:
            mask: `[N]` bool，要毕业的行
            world_xyz: `[N, 3]` 这些行在**参考姿态**下的世界坐标；``None`` 表示
                调用方已经写过 `xyz`（少见，留作测试）

        Returns:
            实际转换的行数
        """
        mask = mask.to(device=self.xyz.device, dtype=torch.bool)
        k = int(mask.sum())
        if k == 0:
            return 0
        with torch.no_grad():
            if world_xyz is not None:
                self.xyz.data[mask] = world_xyz.to(device=self.xyz.device,
                                                   dtype=self.xyz.dtype)[mask]
            self.xyz_b.data[:, mask] = 0.0
            self.rotation_b.data[:, mask] = 0.0
            self.color_b.data[:, mask] = 0.0
            self.binding_face_id[mask] = -1
            self.binding_face_bary[mask] = torch.tensor(
                [0.0, 0.0, 1.0], device=self.xyz.device, dtype=torch.float32)
            self.binding_detached[mask] = True
        self._binder_cache = None
        return k

    def residual_indices(self, face_score: torch.Tensor, count: int, *,
                         min_opacity: float = 0.01,
                         max_offset: float = 0.08) -> torch.Tensor:
        """按绑定面残差为统一集合选择分裂候选。"""
        score = face_score.to(self.binding_face_id.device)[self.binding_face_id]
        with torch.no_grad():
            op = torch.sigmoid(self.opacity).squeeze(-1)
            off = self.xyz.norm(dim=-1)
            ok = (op >= min_opacity) & (off <= max_offset)
            score = torch.where(ok, score, torch.zeros_like(score))
            k = min(int(count), int(ok.sum()))
            if k <= 0:
                return torch.empty(0, dtype=torch.long, device=self.xyz.device)
        return torch.topk(score, k).indices

    # ------------------------------------------------------------ 纹理视图 --
    def extract_texture(self) -> torch.Tensor:
        """把高斯颜色铺回 UV 图，返回 `[tex_size, tex_size, 3]`。

        对应参照实现的 `BindingModel.extract_texture`：`_feature_dc` 存的是 SH 系数，
        先转成 `[0,1]` 颜色再写入有效 texel。

        ⚠️ **仅当绑定来自 UV 光栅化时可用**（此时 `valid_binding_mask` 是
        `[tex_size²]`，每个高斯对应一个已知 texel）。从 `.ply` 加载时文件里
        只存了有效 texel（`N` 个高斯），**原始 texel 位置信息不在文件里**，
        因此无法重建 UV 图 —— 此时显式报错，而不是画出一张错位的纹理图。
        """
        size = self.config.tex_size
        n_texel = size * size
        mask = self.valid_binding_mask
        if int(mask.numel()) != n_texel:
            raise RuntimeError(
                f"无法重建 UV 纹理图：valid_binding_mask 有 {int(mask.numel())} 项，"
                f"应为 tex_size²={n_texel}。\n"
                "从 .ply 加载时只保留了有效 texel，原始 UV 位置未存盘。"
                "若确需纹理图，请在构建绑定的那一侧（UV 光栅化时）调用本方法，"
                "或把 texel 索引一并写进 .ply。")
        flat = torch.zeros(n_texel, 3, dtype=self.color.dtype, device=self.color.device)
        flat[mask] = sh0_to_rgb(self.color.squeeze(1))
        return flat.reshape(size, size, 3)

    # -------------------------------------------------------------- 设备 --
    def to(self, *args, **kwargs):  # type: ignore[override]
        module = super().to(*args, **kwargs)
        self.binding_face_id = self.binding_face_id.to(
            module.binding_face_bary.device)
        return module
