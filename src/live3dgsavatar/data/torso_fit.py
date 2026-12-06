"""躯干形状拟合：把通用肩/胸管拟合到人物的多帧轮廓上。

为什么需要这一层
----------------
`TorsoAsset` 是**通用模板**：肩宽、胸宽、前后深度是全局参数，通常来自单帧。
统一模型把躯干精确冻结后，模板误差就会变成系统性的漏光/错位；而自由高斯在
只有正面数据时又不可辨识。

这里只估计**每环的低维参数**（半宽、前后深度、中心偏移），不碰拓扑、不碰 UV、
不碰高斯；拟合结果重新生成 `TorsoAsset`，训练/渲染仍走原来的静态网格。

拟合原则
--------
- 只使用有 `region_masks` 的帧；躯干 mask = 前景 ∩ 躯干区域；
- 每环按投影行取轮廓宽度，多帧取中位数；
- 宽度夹在模板的 `[min_scale, max_scale]`，防止把手臂/袖口当成躯干；
- 未观测到的环用最近的已观测环外推；环 0（颈口）保持模板不动，避免接缝；
- 前后深度在正面单目下不可观测，按宽度比例缩放模板深度，并做同样夹紧。

最终产物是 `TorsoAsset`，由 `scripts/init_torso.py` 保存到对应 work。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["TorsoFitSettings", "fit_torso_asset"]


@dataclass(frozen=True)
class TorsoFitSettings:
    """躯干拟合的配置（来自 `configs/torso.yaml` 的 `torso.fit`）。"""

    enabled: bool = False
    #: 抽样帧数；实际会按数据集长度等间隔取
    frames: int = 96
    #: 一个环至少要有多少帧观测才采用中位数
    min_frames: int = 8
    #: 躯干 mask 至少多少像素才参与
    min_pixels: int = 256
    #: 行带半高（像素）：减少单行锯齿
    band_px: int = 2
    #: 环间平滑 sigma（0 = 不平滑）
    smooth: float = 0.5
    #: 轮廓取法：full = 整行（含肩/袖），component = 离投影中心最近的连通块
    mode: str = "full"
    #: 宽度相对模板的夹紧范围
    min_scale: float = 0.5
    max_scale: float = 1.35
    #: 前后深度相对模板的夹紧范围
    depth_scale_min: float = 0.7
    depth_scale_max: float = 1.3
    #: 中心 x 相对模板的最大偏移（米）
    max_center_m: float = 0.08
    #: 单帧 component 模式下，连通块离投影中心超过多少像素就丢弃
    max_offset_px: int = 60

    @classmethod
    def from_config(cls, cfg) -> "TorsoFitSettings":
        block = cfg.get("torso.fit", None)
        if block is None:
            return cls(enabled=False)
        block = dict(block or {})
        mode = str(block.get("mode", "full"))
        if mode not in ("full", "component"):
            raise ValueError(f"torso.fit.mode 只能是 full/component，实际 {mode!r}")
        return cls(
            enabled=bool(block.get("enabled", True)),
            frames=int(block.get("frames", 96)),
            min_frames=int(block.get("min_frames", 8)),
            min_pixels=int(block.get("min_pixels", 256)),
            band_px=int(block.get("band_px", 2)),
            smooth=float(block.get("smooth", 0.5)),
            mode=mode,
            min_scale=float(block.get("min_scale", 0.5)),
            max_scale=float(block.get("max_scale", 1.35)),
            depth_scale_min=float(block.get("depth_scale_min", 0.7)),
            depth_scale_max=float(block.get("depth_scale_max", 1.3)),
            max_center_m=float(block.get("max_center_m", 0.08)),
            max_offset_px=int(block.get("max_offset_px", 60)),
        )


def _project(verts: np.ndarray, K: np.ndarray, R: np.ndarray,
             T: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cam = verts @ R.T + T
    z = np.clip(cam[:, 2], 1e-6, None)
    u = K[0, 0] * cam[:, 0] / z + K[0, 2]
    v = K[1, 1] * cam[:, 1] / z + K[1, 2]
    return u, v, cam[:, 2]


def _torso_mask(fg: np.ndarray, index: int, region, data_dir: Path,
                height: int, width: int) -> np.ndarray:
    """前景 ∩ 躯干区域；没有区域 mask 时退回"去掉 FLAME 表面"。"""
    if region is not None:
        w = region.weights([int(index)], int(height), int(width)).torso
        return fg & (w[0, 0].numpy() > 0.5)
    path = Path(data_dir) / "surface_masks.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"没有 region_masks.npz / surface_masks.npz，无法分离躯干：{data_dir}")
    with np.load(path) as d:
        key = f"{int(index):05d}"
        if key not in d.files:
            key = sorted(d.files)[int(index)]
        head = np.asarray(d[key], bool)
    return fg & ~head


def _row_component(mask: np.ndarray, u: float,
                   max_offset: float) -> tuple[float, float] | None:
    """取离投影中心最近的横向连通块；返回 (left, right)。"""
    from scipy import ndimage

    lab, num = ndimage.label(mask)
    if num == 0:
        return None
    best = None
    best_d = float("inf")
    for k in range(1, num + 1):
        cols = np.where(lab == k)[0]
        if cols.size < 3:
            continue
        d = float(np.min(np.abs(cols - float(u))))
        if d < best_d:
            best_d, best = d, cols
    if best is None or best_d > float(max_offset):
        return None
    return float(best.min()), float(best.max())


def _smooth(values: np.ndarray, sigma: float, *, keep_first: bool = True
            ) -> np.ndarray:
    if float(sigma) <= 0:
        return values
    from scipy.ndimage import gaussian_filter1d

    out = gaussian_filter1d(values.astype(np.float64), float(sigma))
    if keep_first and out.size:
        out[0] = values[0]
    return out


def fit_torso_asset(asset, data_dir: Path, cfg, *,
                    settings: TorsoFitSettings | None = None,
                    print_fn=print):
    """按多帧轮廓拟合每环参数，返回 `(新 TorsoAsset, report)`。

    只改顶点；拓扑、UV、`ring_n/rings` 全部保留。环 0 是颈口，保持原样。
    """
    settings = settings or TorsoFitSettings.from_config(cfg)
    if not settings.enabled:
        return asset, {"enabled": False}
    from PIL import Image
    from live3dgsavatar.data.rgba import composite_rgba

    data_dir = Path(data_dir)
    rings = int(asset.rings)
    ring_n = int(asset.ring_n)
    template = np.asarray(asset.verts, np.float64).reshape(rings + 1, ring_n, 3)
    centers = template.mean(axis=1)
    template_half = np.abs(template[:, :, 0] - centers[:, 0:1]).max(axis=1)
    template_front = (template[:, :, 2] - centers[:, 2:3]).max(axis=1)
    template_back = (centers[:, 2:3] - template[:, :, 2]).min(axis=1)
    template_front = np.maximum(template_front, 1e-4)
    template_back = np.maximum(template_back, 1e-4)

    with np.load(data_dir / "render_inputs.npz", allow_pickle=True) as d:
        names = ([str(n) for n in d["names"]] if "names" in d.files
                 else [f"{i:05d}" for i in range(int(d["mesh"].shape[0]))])
        K = np.asarray(d["K"], np.float64)
        w2v = np.asarray(d["w2v"], np.float64)
        height, width = int(d["height"]), int(d["width"])
    R, T = w2v[:3, :3], w2v[:3, 3]

    region = None
    region_path = data_dir / "region_masks.npz"
    if region_path.is_file():
        from live3dgsavatar.data.region_masks import RegionMasks

        region = RegionMasks.load(region_path)

    # 等间隔抽样；有区域 mask 时只用 valid 帧
    n_all = len(names)
    if n_all == 0:
        raise ValueError(f"{data_dir} 没有帧")
    take = max(1, min(int(settings.frames), n_all))
    idx = np.linspace(0, n_all - 1, take).astype(np.int64)
    if region is not None:
        idx = np.asarray([i for i in idx if bool(region.valid[int(i)])],
                         np.int64)
    if idx.size == 0:
        raise ValueError("没有可用的有效帧（region_masks.valid 全为 False）")

    # 每环的投影中心（基于初始模板）
    cu, cv, cdepth = _project(centers, K, R, T)
    half_obs: list[list[float]] = [[] for _ in range(rings + 1)]
    center_obs: list[list[float]] = [[] for _ in range(rings + 1)]
    used = 0
    for i in idx:
        i = int(i)
        path = data_dir / "images" / f"{names[i]}.png"
        if not path.is_file():
            continue
        arr = np.asarray(Image.open(path).convert("RGBA"))
        _, fg = composite_rgba(arr, np.zeros(3, np.float32))
        torso = _torso_mask(fg, i, region, data_dir, height, width)
        if int(torso.sum()) < int(settings.min_pixels):
            continue
        frame_used = False
        for r in range(1, rings + 1):
            y = int(round(float(cv[r])))
            if y < 0 or y >= height:
                continue
            y0 = max(0, y - int(settings.band_px))
            y1 = min(height, y + int(settings.band_px) + 1)
            band = torso[y0:y1].any(axis=0)
            if settings.mode == "component":
                run = _row_component(band, float(cu[r]), settings.max_offset_px)
                if run is None:
                    continue
                left, right = run
            else:
                cols = np.where(band)[0]
                if cols.size < 6:
                    continue
                left, right = float(cols.min()), float(cols.max())
            half_px = (right - left + 1.0) / 2.0
            center_px = (right + left) / 2.0
            scale = float(cdepth[r]) / float(K[0, 0])
            half = half_px * scale
            half = float(np.clip(half, template_half[r] * settings.min_scale,
                                 template_half[r] * settings.max_scale))
            denom = float(R[0, 0]) if abs(float(R[0, 0])) > 0.2 else 1.0
            dx = (center_px - float(cu[r])) * scale / denom
            cx = float(centers[r, 0] + dx)
            cx = float(np.clip(cx, centers[r, 0] - settings.max_center_m,
                               centers[r, 0] + settings.max_center_m))
            half_obs[r].append(half)
            center_obs[r].append(cx)
            frame_used = True
        if frame_used:
            used += 1

    if used == 0:
        raise ValueError("躯干轮廓拟合没有拿到任何有效观测；检查 region_masks")

    half = np.asarray(template_half, np.float64).copy()
    cx = np.asarray(centers[:, 0], np.float64).copy()
    coverage = np.zeros(rings + 1, np.int64)
    for r in range(1, rings + 1):
        coverage[r] = len(half_obs[r])
        if coverage[r] >= int(settings.min_frames):
            half[r] = float(np.median(half_obs[r]))
            cx[r] = float(np.median(center_obs[r]))
        elif r > 1:
            # 没观测到的环沿用上一环，保持下半身连续；不向模板跳回
            half[r] = half[r - 1]
            cx[r] = cx[r - 1]
    half[0] = template_half[0]
    cx[0] = centers[0, 0]
    half = _smooth(half, settings.smooth, keep_first=True)
    cx = _smooth(cx, settings.smooth, keep_first=True)
    half = np.clip(half, template_half * settings.min_scale,
                   template_half * settings.max_scale)
    half[0] = template_half[0]
    cx[0] = centers[0, 0]

    depth_scale = np.clip(half / np.maximum(template_half, 1e-9),
                          settings.depth_scale_min,
                          settings.depth_scale_max)
    front = template_front * depth_scale
    back = template_back * depth_scale
    front[0] = template_front[0]
    back[0] = template_back[0]

    theta = np.arctan2(template[0, :, 2] - centers[0, 2],
                       template[0, :, 0] - centers[0, 0])
    verts = template.copy()
    for r in range(1, rings + 1):
        sin = np.sin(theta)
        verts[r, :, 0] = cx[r] + half[r] * np.cos(theta)
        verts[r, :, 2] = (centers[r, 2]
                          + np.where(sin >= 0, front[r], back[r]) * sin)
        # y 保持模板的完整上半身高度

    from live3dgsavatar.data.torso_asset import TorsoAsset

    meta = dict(asset.meta or {})
    report = {
        "enabled": True,
        "mode": settings.mode,
        "frames_requested": int(take),
        "frames_valid": int(idx.size),
        "frames_used": int(used),
        "rings": rings,
        "ring_n": ring_n,
        "coverage": [int(v) for v in coverage],
        "half_width_mm": [round(float(v) * 1000.0, 3) for v in half],
        "center_x_mm": [round(float(v) * 1000.0, 3) for v in cx],
        "front_depth_mm": [round(float(v) * 1000.0, 3) for v in front],
        "back_depth_mm": [round(float(v) * 1000.0, 3) for v in back],
        "template_half_width_mm": [round(float(v) * 1000.0, 3)
                                   for v in template_half],
    }
    meta["fit"] = {k: report[k] for k in (
        "mode", "frames_used", "half_width_mm", "center_x_mm",
        "front_depth_mm", "back_depth_mm")}
    meta["fit"]["source"] = str(data_dir)
    fitted = TorsoAsset.from_grid(verts.reshape(-1, 3), ring_n=ring_n,
                                  rings=rings, meta=meta)
    print_fn(f"躯干拟合：{used}/{idx.size} 帧，{settings.mode}，"
             f"环 1–{rings} 覆盖 "
             f"{int((coverage[1:] > 0).sum())}/{rings}")
    return fitted, report
