"""fit 与 repair 之间的非训练先验采样阶段。

这个阶段只做统计与采样，不做梯度更新：

1. 用 351 个训练帧的 frontface/face id 可见性，标出 fit 已观测的头部高斯；
2. 对已观测且不透明度足够高的高斯做颜色聚类（默认 3 个 Lab/颜色模式；
   这里用 RGB，最简单且不引入额外依赖），最暗的一簇作为 hair-like，
   其余作为 skin。这样胡须、眉毛会和头发落在同一簇，不做单独处理；
3. 用 FLAME 语义区域（`data/flame_regions.py`）分组：每组已观测样本的
   hair/skin 计数作类别先验，组内 UV 最近邻作局部证据，得到 hair/skin
   先验及置信度；组内没有观测样本时才回退全局 kNN，并在 analysis 里记录；
4. 分别从已观测 hair/skin 类的经验分布采样 base 参数：颜色、不透明度、
   尺度、旋转、位移。各字段独立采样，保留向量字段内部的联合分布；
   形变基（color_b/xyz_b/rotation_b）保持原值（未观测行通常为 0）。

不训练、不反传，也不改动已观测行。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Any

import numpy as np
import torch

__all__ = [
    "SampleSettings", "run_sample", "fit_color_modes", "uv_class_prior",
    "uv_class_prior_by_group", "sample_base_fields",
]


# ------------------------------------------------------------------ 配置 --


@dataclass(frozen=True)
class SampleSettings:
    """`configs/sample_template.yaml` 的解析结果。"""

    seed: int = 0
    visibility_frames: int | None = None
    color_modes: int = 3
    uv_neighbors: int = 8
    min_opacity: float = 0.5

    def __post_init__(self) -> None:
        if int(self.seed) < 0:
            raise ValueError(f"sample.seed 不能为负：{self.seed}")
        if self.visibility_frames is not None and int(self.visibility_frames) <= 0:
            raise ValueError(
                f"sample.visibility_frames 必须为正或 null：{self.visibility_frames}")
        if int(self.color_modes) < 2:
            raise ValueError(f"sample.color_modes 至少为 2：{self.color_modes}")
        if int(self.uv_neighbors) < 1:
            raise ValueError(f"sample.uv_neighbors 至少为 1：{self.uv_neighbors}")
        if not 0.0 <= float(self.min_opacity) <= 1.0:
            raise ValueError(
                f"sample.min_opacity 必须在 [0,1]：{self.min_opacity}")

    @classmethod
    def from_cfg(cls, cfg) -> "SampleSettings":
        def need(name: str):
            value = cfg.get(f"sample.{name}", None)
            if value is None and name != "visibility_frames":
                raise SystemExit(
                    f"[error] 缺少 sample.{name}；阶段模板应该是完整默认值")
            return value

        return cls(
            seed=int(need("seed")),
            visibility_frames=(None if need("visibility_frames") is None
                               else int(need("visibility_frames"))),
            color_modes=int(need("color_modes")),
            uv_neighbors=int(need("uv_neighbors")),
            min_opacity=float(need("min_opacity")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "visibility_frames": (None if self.visibility_frames is None
                                  else int(self.visibility_frames)),
            "color_modes": int(self.color_modes),
            "uv_neighbors": int(self.uv_neighbors),
            "min_opacity": float(self.min_opacity),
        }


# --------------------------------------------------------------- 纯计算 --


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def _kmeans(RGB: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """小型 k-means++；返回按亮度升序重排后的 labels/centers。

    必须固定 seed 且不依赖第三方聚类包，避免同一输入生成不可复现的补全。
    """
    x = np.asarray(RGB, dtype=np.float64)
    n = int(x.shape[0])
    if n < k:
        raise ValueError(f"颜色聚类需要至少 {k} 个样本，实际 {n}")
    rng = np.random.default_rng(int(seed))
    centers = [x[int(rng.integers(n))]]
    for _ in range(1, k):
        d2 = np.min(
            ((x[:, None, :] - np.asarray(centers)[None]) ** 2).sum(-1), axis=1)
        total = float(d2.sum())
        prob = d2 / total if total > 0 else np.full(n, 1.0 / n)
        centers.append(x[int(rng.choice(n, p=prob))])
    C = np.asarray(centers, dtype=np.float64)

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(100):
        dist = ((x[:, None, :] - C[None]) ** 2).sum(-1)
        labels = dist.argmin(axis=1)
        moved = False
        for j in range(k):
            members = x[labels == j]
            if members.size == 0:
                # 空簇：放到离当前中心最远的样本上（常见 k-means++ 修补）。
                far = int(np.argmax(dist.min(axis=1)))
                C[j] = x[far]
                moved = True
            else:
                new = members.mean(axis=0)
                if not np.allclose(new, C[j]):
                    C[j] = new
                    moved = True
        if not moved:
            break

    # 稳定重排：最暗 = hair-like；保证 hair 类别号固定为 0。
    order = np.argsort(_luminance(C))
    remap = np.empty(k, dtype=np.int64)
    remap[order] = np.arange(k)
    return remap[labels], C[order].astype(np.float32)


def fit_color_modes(rgb: np.ndarray, k: int, seed: int
                    ) -> tuple[np.ndarray, np.ndarray]:
    """把已观测颜色分为 k 个模式；返回 `(binary_labels, centers_rgb)`。

    labels 中 0 = hair-like（最暗模式），1 = skin（其余模式）。
    """
    labels, centers = _kmeans(rgb, k, seed)
    return (labels != 0).astype(np.int8), centers


def _uv_inputs(observed_uv: np.ndarray, query_uv: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
    obs_uv = np.asarray(observed_uv, dtype=np.float64)
    query = np.asarray(query_uv, dtype=np.float64)
    if obs_uv.ndim != 2 or obs_uv.shape[1] != 2:
        raise ValueError(f"observed_uv 应为 [n,2]，实际 {obs_uv.shape}")
    if query.ndim != 2 or query.shape[1] != 2:
        raise ValueError(f"query_uv 应为 [n,2]，实际 {query.shape}")
    if not len(obs_uv):
        raise ValueError("没有可用于 UV 推断的已观测高斯")
    return obs_uv, query


def _knn_class_vote(observed_uv: np.ndarray, observed_class: np.ndarray,
                    query_uv: np.ndarray, neighbors: int
                    ) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree

    obs_uv, query = _uv_inputs(observed_uv, query_uv)
    cls = np.asarray(observed_class, dtype=np.int8)
    if len(cls) != len(obs_uv):
        raise ValueError(
            f"observed_class 行数 {len(cls)} 与 observed_uv {len(obs_uv)} 不一致")
    if int(neighbors) < 1:
        raise ValueError(f"UV 邻居数必须为正：{neighbors}")
    if not len(query):
        return np.empty(0, dtype=np.int8), np.empty(0, dtype=np.float32)
    k = min(int(neighbors), len(obs_uv))
    tree = cKDTree(obs_uv)
    # workers=-1 在本机 scipy 上可用；不依赖它时退化为单线程。
    try:
        dist, idx = tree.query(query, k=k, workers=-1)
    except TypeError:                                  # pragma: no cover - 旧 scipy
        dist, idx = tree.query(query, k=k)
    if k == 1:
        dist = np.asarray(dist)[:, None]
        idx = np.asarray(idx)[:, None]
    w = 1.0 / (np.asarray(dist, dtype=np.float64) + 1e-8)
    cls_n = cls[idx]
    hair_w = (w * (cls_n == 0)).sum(axis=1)
    total = w.sum(axis=1)
    p_hair = hair_w / np.maximum(total, 1e-12)
    out = (p_hair < 0.5).astype(np.int8)   # p_hair>=0.5 -> hair
    return out, np.maximum(p_hair, 1.0 - p_hair).astype(np.float32)


def uv_class_prior(observed_uv: np.ndarray, observed_class: np.ndarray,
                   query_uv: np.ndarray, neighbors: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """UV 最近邻投票；返回 `(binary_class, confidence)`。

    class 0 = hair-like，1 = skin；confidence 是选中类别的距离加权票数占比。
    """
    return _knn_class_vote(observed_uv, observed_class, query_uv, neighbors)


def uv_class_prior_by_group(
    observed_uv: np.ndarray, observed_class: np.ndarray,
    observed_group: np.ndarray, query_uv: np.ndarray, query_group: np.ndarray,
    neighbors: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """语义组先验 + 组内 UV 最近邻，返回 `(class, confidence, fallback)`。

    每组已观测样本的类别计数作为先验（每个观测样本一票），组内 UV 邻居
    作为 `k=min(uv_neighbors, 观测数)` 票的证据；某组完全没有观测样本时，
    该组查询回退全局 kNN，`fallback` 记录这些行，调用方必须写进分析结果。
    这样后脑（scalp）不会因为 UV 上贴着边缘肤色就被整体判成皮肤。
    """
    obs_uv = np.asarray(observed_uv, dtype=np.float64)
    query = np.asarray(query_uv, dtype=np.float64)
    cls_src = np.asarray(observed_class, dtype=np.int8)
    obs_group = np.asarray(observed_group)
    query_group_arr = np.asarray(query_group)
    if obs_group.ndim != 1 or len(obs_group) != len(obs_uv):
        raise ValueError(
            f"observed_group 应为 [{len(obs_uv)}]，实际 {obs_group.shape}")
    if query_group_arr.ndim != 1 or len(query_group_arr) != len(query):
        raise ValueError(
            f"query_group 应为 [{len(query)}]，实际 {query_group_arr.shape}")
    if len(cls_src) != len(obs_uv):
        raise ValueError(
            f"observed_class 行数 {len(cls_src)} 与 observed_uv {len(obs_uv)} 不一致")
    obs_uv, query = _uv_inputs(obs_uv, query)

    out = np.empty(len(query), dtype=np.int8)
    confidence = np.empty(len(query), dtype=np.float32)
    fallback = np.zeros(len(query), dtype=bool)
    for g in np.unique(query_group_arr):
        query_mask = query_group_arr == g
        observed_mask = obs_group == g
        if not bool(observed_mask.any()):
            fallback[query_mask] = True
            continue
        local_class, local_conf = _knn_class_vote(
            obs_uv[observed_mask], cls_src[observed_mask],
            query[query_mask], neighbors)
        observed_cls = cls_src[observed_mask]
        n_group = int(observed_cls.size)
        n_hair = int((observed_cls == 0).sum())
        local_p_hair = np.where(local_class == 0, local_conf, 1.0 - local_conf)
        k = min(int(neighbors), n_group)
        posterior_hair = (n_hair + k * local_p_hair) / (n_group + k)
        out[query_mask] = (posterior_hair < 0.5).astype(np.int8)
        confidence[query_mask] = np.maximum(
            posterior_hair, 1.0 - posterior_hair)
    if bool(fallback.any()):
        out[fallback], confidence[fallback] = _knn_class_vote(
            obs_uv, cls_src, query[fallback], neighbors)
    return out, confidence, fallback


def sample_base_fields(
    *,
    observed: np.ndarray,
    labels: np.ndarray,
    query_class: np.ndarray,
    color: np.ndarray,
    opacity: np.ndarray,
    scaling: np.ndarray,
    rotation: np.ndarray,
    xyz: np.ndarray,
    seed: int,
) -> dict[str, np.ndarray]:
    """从观测高斯按类别的经验分布独立采样 base 字段。

    `color` 是 SH DC、`opacity` 是 sigmoid 后的概率、`scaling` 是 log-scale、
    `rotation` 是四元数、`xyz` 是切空间局部位移。返回与 query 等长的字典。
    颜色/尺度/旋转/位移按向量采样，保留向量内部相关性；不同字段独立。
    """
    obs = np.asarray(observed, dtype=bool)
    labels = np.asarray(labels, dtype=np.int8)
    query_class = np.asarray(query_class, dtype=np.int8)
    n = len(query_class)
    rng = np.random.default_rng(int(seed))
    fields = {
        "color": np.asarray(color, dtype=np.float32),
        "opacity": np.asarray(opacity, dtype=np.float32),
        "scaling": np.asarray(scaling, dtype=np.float32),
        "rotation": np.asarray(rotation, dtype=np.float32),
        "xyz": np.asarray(xyz, dtype=np.float32),
    }
    out = {name: np.zeros((n,) + arr.shape[1:], dtype=np.float32)
           for name, arr in fields.items()}
    for c in (0, 1):
        source = obs & (labels == c)
        if not bool(source.any()):
            raise ValueError(f"hair/skin 类 {c} 没有观测样本，无法采样")
        idx = np.flatnonzero(source)
        q = np.flatnonzero(query_class == c)
        if not len(q):
            continue
        for name, arr in fields.items():
            pick = idx[rng.integers(0, len(idx), size=len(q))]
            vals = arr[pick]
            if name == "rotation":
                norm = np.linalg.norm(vals, axis=1, keepdims=True)
                vals = vals / np.maximum(norm, 1e-8)
            out[name][q] = vals
    return out


# --------------------------------------------------------------- 可见性 --


def _observed_heads(avatar, scene, dataset_dir: Path, cfg, device: torch.device,
                    frames: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 `(head_mask, observed_mask, observed_face_union)`（逐高斯/逐面）。"""
    from ..core.render import make_glctx
    from ..core.render.faceid import face_id_map
    from ..core.types import Camera
    from ..data.flame_head import head_face_mask
    from ..data.masks import head_ring

    faces = scene.faces.to(device)
    camera = Camera.from_intrinsics_extrinsics(
        K=scene.K, R=scene.R, T=scene.T, width=scene.width, height=scene.height
    ).to(device)
    with np.load(Path(dataset_dir) / "render_inputs.npz", allow_pickle=True) as d:
        meshes = np.asarray(d["mesh"], dtype=np.float32)
    n_all = int(meshes.shape[0])
    if frames is None or int(frames) >= n_all:
        idx = np.arange(n_all, dtype=int)
    else:
        idx = np.linspace(0, n_all - 1, int(frames)).round().astype(int)
    keep = np.asarray(head_face_mask(
        Path(str(cfg.get("paths.flame_dir"))), head_ring(cfg)), dtype=bool)
    keep_t = torch.from_numpy(keep).to(device)
    glctx = make_glctx()
    visible = torch.zeros(len(keep), dtype=torch.bool, device=device)
    front = torch.zeros(len(keep), dtype=torch.bool, device=device)
    cam_pos = camera.position[0].to(device)
    with torch.no_grad():
        for i in idx:
            mesh = torch.from_numpy(meshes[int(i)][None]).to(device)
            ids = face_id_map(mesh, faces, camera, glctx, flip_y=False)
            ok = ids >= 0
            if bool(ok.any()):
                visible[ids[ok].long()] = True
            tri = mesh[0, faces]
            normal = torch.cross(tri[:, 1] - tri[:, 0],
                                 tri[:, 2] - tri[:, 0], dim=-1)
            centre = tri.mean(dim=1)
            front |= ((normal * (cam_pos[None] - centre)).sum(-1) > 0)
    observed_face = visible & front & keep_t
    fid = avatar.binding_face_id
    valid = fid >= 0
    safe = torch.where(valid, fid, torch.zeros_like(fid))
    head = keep_t[safe] & valid
    observed = head & observed_face[safe]
    return (head.detach().cpu().numpy(), observed.detach().cpu().numpy(),
            (visible & front & keep_t).detach().cpu().numpy())


# --------------------------------------------------------------- 统计摘要 --


def _summary(values: np.ndarray) -> dict[str, Any]:
    a = np.asarray(values, dtype=np.float64)
    q = np.quantile(a, [0.01, 0.1, 0.5, 0.9, 0.99], axis=0)
    return {
        "mean": np.mean(a, axis=0).tolist(),
        "std": np.std(a, axis=0).tolist(),
        "quantiles_01_10_50_90_99": q.tolist(),
    }


# ------------------------------------------------------------- 阶段入口 --


def _next_stage_dir(bundle, stage: str) -> Path:
    count = len(bundle.profile.payload.get("stages") or []) + 1
    return bundle.stages_dir / f"{count:02d}-{stage}"


def run_sample(bundle, *, dataset_dir: Path, cfg, device: str = "cuda",
               instance: dict | None = None, force: bool = False) -> Path:
    """分析 fit 模型、采样未观测头部高斯，登记 `models/model_sample.ply`。"""
    from ..pipeline.stages import apply_stage

    if not torch.cuda.is_available():
        raise SystemExit("[error] sample 需要 CUDA（nvdiffrast 可见性统计）")
    apply_stage(cfg, "sample", instance)
    settings = SampleSettings.from_cfg(cfg)
    if not bundle.has_model("fit"):
        raise SystemExit("[error] sample 依赖 fit：先训练 fit 阶段")
    if bundle.has_model("sample") and not force:
        raise SystemExit(
            f"[error] {bundle.root} 已经有 sample 模型；重跑请加 --force（先备份）")

    backup = None
    if bundle.has_model("sample") and force:
        backup = bundle.drop_stage("sample", keep_lineage=True, trash=True)
    try:
        return _run_sample_impl(
            bundle, dataset_dir=Path(dataset_dir), cfg=cfg,
            settings=settings, device=device)
    except BaseException:
        if backup is not None:
            bundle.restore_trash(backup)
            print("  [rollback] sample 失败：旧 sample 模型已恢复")
        raise


def _run_sample_impl(bundle, *, dataset_dir: Path, cfg, settings: SampleSettings,
                     device: str) -> Path:
    from ..core.avatar import AvatarConfig, SH_C0
    from ..core.io import load_ply, save_ply
    from ..data import flame_regions
    from ..data.scene import load_scene

    dev = torch.device(device)
    fit = bundle.model_entry("fit")
    fit_ply = bundle.root / str(fit["file"])
    config = AvatarConfig.from_dict(bundle.profile.structure)
    avatar = load_ply(fit_ply, config=config, device=device)
    scene = load_scene(cfg, frames=1, data_dir=dataset_dir, device=device)
    head, observed, observed_face = _observed_heads(
        avatar, scene, dataset_dir, cfg, dev, settings.visibility_frames)

    # 只统计真正参与过 fit 前向、且在头部的前向可见高斯。
    with torch.no_grad():
        opacity_p = torch.sigmoid(avatar.opacity)[:, 0].detach().cpu().numpy()
        rgb = (avatar.color[:, 0, :].detach().cpu().numpy() * SH_C0 + 0.5)
        rgb = np.clip(rgb, 0.0, 1.0)
        log_scale = avatar.scaling.detach().cpu().numpy()
        rotation = avatar.rotation.detach().cpu().numpy()
        xyz = avatar.xyz.detach().cpu().numpy()
        color_sh = avatar.color[:, 0, :].detach().cpu().numpy()

    eligible = observed & head & (opacity_p >= float(settings.min_opacity))
    unobserved = head & ~observed
    if not bool(eligible.any()):
        raise SystemExit(
            f"[error] sample：没有 opacity>={settings.min_opacity:g} 的已观测头部高斯")
    if not bool(unobserved.any()):
        raise SystemExit("[error] sample：头部没有未观测高斯，无需补全")

    # 颜色模式（labelled by darkest cluster）。
    labels_bin, centers = fit_color_modes(
        rgb[eligible], settings.color_modes, settings.seed)
    class_id = np.full(len(rgb), -1, dtype=np.int8)
    class_id[eligible] = labels_bin

    # UV 位置。为了无副作用的阶段，UV 只由 binding face/bary 还原。
    with torch.no_grad():
        fid = avatar.binding_face_id.to(dev)
        valid = fid >= 0
        safe = torch.where(valid, fid, torch.zeros_like(fid))
        uv_tri = scene.uvs.to(dev)[scene.uv_faces.to(dev)[safe]]
        bary = avatar.binding_face_bary.to(dev)
        uv = (bary[..., None] * uv_tri).sum(dim=1).detach().cpu().numpy()
        uv = uv[valid.detach().cpu().numpy()]
    if len(uv) != int(valid.sum().item()):
        raise RuntimeError("UV 重建行数与绑定行数不一致")
    # 上面的 uv 只包含有效绑定行；这里按有效行重新索引。
    valid_np = valid.detach().cpu().numpy()
    uv_all = np.zeros((len(valid_np), 2), dtype=np.float32)
    uv_all[valid_np] = uv
    flame_dir = Path(str(cfg.get("paths.flame_dir")))
    regions = flame_regions.load(flame_dir)
    fid_np = fid.detach().cpu().numpy()
    face_group = regions.face_groups()
    region_group = np.full(len(fid_np), -1, dtype=np.int16)
    region_group[valid_np] = face_group[fid_np[valid_np]]
    obs_sel = eligible & valid_np
    unobs_sel = unobserved & valid_np
    query_class, confidence, region_fallback = uv_class_prior_by_group(
        uv_all[obs_sel], class_id[obs_sel], region_group[obs_sel],
        uv_all[unobs_sel], region_group[unobs_sel], settings.uv_neighbors)
    query_full = np.full(len(head), -1, dtype=np.int8)
    query_full[unobs_sel] = query_class
    fallback_full = np.zeros(len(head), dtype=bool)
    fallback_full[unobs_sel] = region_fallback
    semantic = _semantic_region_summary(
        regions=regions, region_group=region_group, eligible=eligible,
        unobserved=unobserved, observed_class=class_id,
        query_class=query_full,
        fallback=fallback_full,
        asset=str(flame_regions.asset_path(flame_dir)))

    # 采样字段（独立字段、向量字段内部联合）。
    sampled = sample_base_fields(
        observed=obs_sel, labels=class_id,
        query_class=query_class,
        color=color_sh, opacity=opacity_p, scaling=log_scale,
        rotation=rotation, xyz=xyz, seed=settings.seed)

    # 只改未观测头部行；已观测行原样保留。
    sel = np.flatnonzero(unobs_sel)
    color_sh_u = color_sh.copy()
    opacity_p_u = opacity_p.copy()
    log_scale_u = log_scale.copy()
    rotation_u = rotation.copy()
    xyz_u = xyz.copy()
    color_sh_u[sel] = sampled["color"]
    opacity_p_u[sel] = sampled["opacity"]
    log_scale_u[sel] = sampled["scaling"]
    rotation_u[sel] = sampled["rotation"]
    xyz_u[sel] = sampled["xyz"]

    with torch.no_grad():
        avatar.color[:, 0, :].copy_(torch.from_numpy(color_sh_u).to(
            avatar.color.device, avatar.color.dtype))
        avatar.opacity.copy_(torch.from_numpy(_logit(opacity_p_u)).to(
            avatar.opacity.device, avatar.opacity.dtype)[:, None])
        avatar.scaling.copy_(torch.from_numpy(log_scale_u).to(
            avatar.scaling.device, avatar.scaling.dtype))
        rotation_t = torch.from_numpy(rotation_u).to(avatar.rotation.device,
                                                     avatar.rotation.dtype)
        avatar.rotation.copy_(rotation_t / rotation_t.norm(dim=1, keepdim=True).clamp_min(1e-8))
        avatar.xyz.copy_(torch.from_numpy(xyz_u).to(
            avatar.xyz.device, avatar.xyz.dtype))

    stage_dir = _next_stage_dir(bundle, "sample")
    stage_dir.mkdir(parents=True, exist_ok=True)
    target = bundle.model_path("sample")
    # 先写模型到临时位置，再移动；失败时不会留下半截 PLY。
    tmp_model = stage_dir / "model_sample.ply.tmp"
    save_ply(avatar, tmp_model)
    if target.exists():
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_model.replace(target)

    analysis = _analysis(
        settings=settings, head=head, observed=observed, eligible=eligible,
        labels=class_id, centers=centers, unobserved=unobserved,
        query_class=query_class, confidence=confidence, opacity=opacity_p,
        rgb=rgb, log_scale=log_scale, rotation=rotation, xyz=xyz,
        observed_face=observed_face, unobs_sel=unobs_sel,
        semantic=semantic)
    (stage_dir / "analysis.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(stage_dir / "sample.npz", head=head, observed=observed,
             eligible=eligible, class_id=class_id, unobserved=unobserved,
             uv_confidence=confidence, query_class=query_class,
             observed_face=observed_face, region_group=region_group,
             region_fallback=fallback_full)

    profile = bundle.profile
    profile.payload["models"] = [
        m for m in (profile.payload.get("models") or [])
        if str(m.get("stage")) != "sample"
    ]
    profile.payload["models"].append({
        "stage": "sample", "kind": "head", "file": f"models/{target.name}",
        "gaussians": int(avatar.num_gaussians),
        "sha256": _sha256(target),
        "source_stage": "fit",
    })
    profile.payload["selected"] = "sample"
    from .bundle import stage_rank

    stages = [s for s in (profile.payload.get("stages") or [])
              if str(s.get("name")) != "sample"]
    stages.append({
        "name": "sample", "dir": f"stages/{stage_dir.name}", "from": "fit",
        "steps": 0, "resolved": settings.to_dict(),
    })
    stages.sort(key=lambda s: stage_rank(str(s.get("name"))))
    profile.payload["stages"] = stages
    masks = dict(profile.payload.get("masks") or {})
    masks["sample"] = dict(profile.mask_for("fit"))
    profile.payload["masks"] = masks
    bundle.save_profile()
    bundle.freeze_model("sample")
    bundle.write_checksums()
    print(f"[sample] {len(sel)} 个未观测头部高斯完成采样 → {target}")
    print(f"        观测头部 {int((observed & head).sum())}，"
          f"参与统计 {int(eligible.sum())}（opacity≥{settings.min_opacity:g}）")
    print(f"        语义组先验 + 组内 UV；全局回退 "
          f"{int(region_fallback.sum())} 行（同组无观测样本）")
    return target


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(q / (1.0 - q)).astype(np.float32)


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _analysis(*, settings: SampleSettings, head: np.ndarray, observed: np.ndarray,
              eligible: np.ndarray, labels: np.ndarray,
              centers: np.ndarray, unobserved: np.ndarray,
              query_class: np.ndarray, confidence: np.ndarray,
              opacity: np.ndarray, rgb: np.ndarray, log_scale: np.ndarray,
              rotation: np.ndarray, xyz: np.ndarray,
              observed_face: np.ndarray,
              unobs_sel: np.ndarray,
              semantic: dict[str, Any]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for c, name in ((0, "hair"), (1, "skin")):
        m = eligible & (labels == c)
        if not bool(m.any()):
            continue
        fields[name] = {
            "count": int(m.sum()),
            "color_rgb": _summary(rgb[m]),
            "opacity": _summary(opacity[m]),
            "scale_mm": _summary(np.exp(log_scale[m]) * 1000.0),
            "rotation": _summary(rotation[m]),
            "xyz_mm": _summary(xyz[m] * 1000.0),
        }
    return {
        "stage": "sample",
        "source": "fit",
        "settings": settings.to_dict(),
        "counts": {
            "all": int(len(head)),
            "head": int(head.sum()),
            "observed_head": int((observed & head).sum()),
            "eligible": int(eligible.sum()),
            "unobserved_head": int(unobserved.sum()),
            "sampled": int(unobs_sel.sum()),
            "observed_head_faces": int(observed_face.sum()),
        },
        "color_modes": {
            "k": int(settings.color_modes),
            "hair_cluster": 0,
            "centers_rgb": centers.tolist(),
            "note": "最暗簇 = hair-like（含胡须/眉毛等近似分布）；其余 = skin",
        },
        "fields": fields,
        "uv_prior": {
            "neighbors": int(settings.uv_neighbors),
            "chosen_hair": int((query_class == 0).sum()),
            "chosen_skin": int((query_class == 1).sum()),
            "confidence_quantiles_01_10_50_90_99":
                np.quantile(confidence, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist(),
            "low_confidence_lt_0.6": int((confidence < 0.6).sum()),
        },
        "sampling": {
            "fields": ["color", "opacity", "scale", "rotation", "xyz"],
            "method": "per-field empirical bootstrap; basis untouched",
            "joint_fields": False,
        },
        "semantic_regions": semantic,
    }


def _semantic_region_summary(
    *, regions, region_group: np.ndarray, eligible: np.ndarray,
    unobserved: np.ndarray, observed_class: np.ndarray,
    query_class: np.ndarray,
    fallback: np.ndarray, asset: str,
) -> dict[str, Any]:
    """把按语义组的先验/采样结果整理进 analysis.json。"""
    by_group: dict[str, Any] = {}
    for gid, name in enumerate(regions.group_names):
        mask = region_group == gid
        unobs = mask & unobserved
        observed = mask & eligible
        if not bool((mask & (eligible | unobserved)).any()):
            continue
        by_group[str(name)] = {
            "eligible_observed": int(observed.sum()),
            "observed_hair": int((observed & (observed_class == 0)).sum()),
            "observed_skin": int((observed & (observed_class == 1)).sum()),
            "unobserved": int(unobs.sum()),
            "chosen_hair": int((unobs & (query_class == 0)).sum()),
            "chosen_skin": int((unobs & (query_class == 1)).sum()),
            "global_fallback": int((unobs & fallback).sum()),
        }
    return {
        "asset": asset,
        "fingerprint": regions.fingerprint,
        "source_sha256": regions.source_sha256,
        "group_names": list(regions.group_names),
        "method": (
            "每组已观测 hair/skin 计数作类别先验，组内 UV 最近邻作局部证据；"
            "组内无观测时回退全局 kNN"
        ),
        "by_group": by_group,
        "global_fallback_queries": int(fallback.sum()),
    }
