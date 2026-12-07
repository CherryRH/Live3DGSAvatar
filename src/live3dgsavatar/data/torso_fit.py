"""躯干形状拟合：把通用肩/胸管拟合到人物的多帧轮廓上。

为什么需要这一层
----------------
`TorsoAsset` 是**通用模板**：肩宽、胸宽、前后深度是全局参数，通常来自单帧。
统一模型把躯干精确冻结后，模板误差就会变成系统性的漏光/错位；而自由高斯在
只有正面数据时又不可辨识。

这里只估计**每环的低维参数**（左右半宽、前后深度、中心偏移），不碰拓扑、不碰
UV、不碰高斯；拟合结果重新生成 `TorsoAsset`，训练/渲染仍走原来的静态网格。

形体约定
--------
- 环 0 是 FLAME 底环，必须保持原样；环 1..R 用水平环（同一环 y 相同），
  通过 `blend_rings` 从颈环的倾斜/不规则形状平滑过渡到水平管，避免颈肩硬折点；
- 中心线默认沿用模板（`centerline: template`）：颈环 y 倾斜按 `blend_rings`
  过渡到水平环，x/z 按 `blend_shape_rings` 进入拟合截面；`vertical` 是实验项，
  强制所有环回到颈环中心 z 会让管子前移，可能遮挡胸/颈；
- 左右半宽分别拟合；环上的 x 用平滑的非对称半径 `(L+R)/2 + (R-L)/2·cos`
  再乘 `cos`，在 `cos≈0` 处不会出现折点；
- 未观测环用最近的已观测环外推，环 0 保持模板；
- 前后深度在正面单目下不可观测，按宽度比例缩放模板深度并夹紧。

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
    #: 左右半宽是否分别拟合；False 时取平均
    asymmetric: bool = True
    #: 中心线：vertical = 颈环中心 x/z 竖直向下；template = 沿用模板中心
    centerline: str = "template"
    #: 颈环 y 倾斜到水平环的过渡环数（0 = 从第 1 环起就是水平环）
    blend_rings: int = 4
    #: 颈环 x/z 形状到管截面的过渡环数；1 = 第 1 环就到达拟合宽度，
    #: 避免把肩部收得太窄（覆盖比“完全渐变”更重要）
    blend_shape_rings: int = 1
    #: 宽度相对模板的夹紧范围（左右分别）
    min_scale: float = 0.5
    max_scale: float = 1.35
    #: 前后深度相对模板的夹紧范围
    depth_scale_min: float = 0.7
    depth_scale_max: float = 1.3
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
        centerline = str(block.get("centerline", "template"))
        if centerline not in ("vertical", "template"):
            raise ValueError(
                f"torso.fit.centerline 只能是 vertical/template，实际 {centerline!r}")
        return cls(
            enabled=bool(block.get("enabled", True)),
            frames=int(block.get("frames", 96)),
            min_frames=int(block.get("min_frames", 8)),
            min_pixels=int(block.get("min_pixels", 256)),
            band_px=int(block.get("band_px", 2)),
            smooth=float(block.get("smooth", 0.5)),
            mode=mode,
            asymmetric=bool(block.get("asymmetric", True)),
            centerline=centerline,
            blend_rings=max(0, int(block.get("blend_rings", 4))),
            blend_shape_rings=max(0, int(block.get("blend_shape_rings", 1))),
            min_scale=float(block.get("min_scale", 0.5)),
            max_scale=float(block.get("max_scale", 1.35)),
            depth_scale_min=float(block.get("depth_scale_min", 0.7)),
            depth_scale_max=float(block.get("depth_scale_max", 1.3)),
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
    """前景 ∩ 躯干区域；没有区域 mask 时退回“去掉 FLAME 表面”。"""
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


def _smooth_series(values: np.ndarray, sigma: float) -> np.ndarray:
    if float(sigma) <= 0:
        return values.astype(np.float64)
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(values.astype(np.float64), float(sigma))


def _spline(values: np.ndarray, s: np.ndarray) -> np.ndarray:
    """PCHIP：不过冲的 C1 分段三次，适合宽度/中心这类单调性敏感的量。"""
    from scipy.interpolate import PchipInterpolator

    return np.asarray(PchipInterpolator(s, values)(s), np.float64)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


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
    # 左右模板半宽
    template_left = np.maximum(centers[:, 0] - template[:, :, 0].min(axis=1), 1e-4)
    template_right = np.maximum(template[:, :, 0].max(axis=1) - centers[:, 0], 1e-4)
    template_front = (template[:, :, 2] - centers[:, 2:3]).max(axis=1)
    # 后背深度取“中心到最靠后顶点”的正距离；旧实现用了 min，把最靠前的
    # 负值当成后背深度并夹到 0，导致整根管子没有后表面（侧视是一张纸）。
    template_back = (centers[:, 2:3] - template[:, :, 2]).max(axis=1)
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

    cu, cv, cdepth = _project(centers, K, R, T)
    left_obs: list[list[float]] = [[] for _ in range(rings + 1)]
    right_obs: list[list[float]] = [[] for _ in range(rings + 1)]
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
            scale = float(cdepth[r]) / float(K[0, 0])
            # 左右半径相对**投影中心**分别取，不先归一到行中点：
            # 这样 GT 的左右不对称不会被中点抹平。
            lw = (float(cu[r]) - left) * scale
            rw = (right - float(cu[r])) * scale
            lw = float(np.clip(lw, template_left[r] * settings.min_scale,
                               template_left[r] * settings.max_scale))
            rw = float(np.clip(rw, template_right[r] * settings.min_scale,
                               template_right[r] * settings.max_scale))
            left_obs[r].append(lw)
            right_obs[r].append(rw)
            frame_used = True
        if frame_used:
            used += 1

    if used == 0:
        raise ValueError("躯干轮廓拟合没有拿到任何有效观测；检查 region_masks")

    left = np.asarray(template_left, np.float64).copy()
    right = np.asarray(template_right, np.float64).copy()
    cx = np.asarray(centers[:, 0], np.float64).copy()
    coverage = np.zeros(rings + 1, np.int64)
    for r in range(1, rings + 1):
        coverage[r] = min(len(left_obs[r]), len(right_obs[r]))
        if coverage[r] >= int(settings.min_frames):
            left[r] = float(np.median(left_obs[r]))
            right[r] = float(np.median(right_obs[r]))
        elif r > 1:
            left[r], right[r] = left[r - 1], right[r - 1]
    # 中心线 x 先保持模板；左右半径已经相对投影中心分别拟合。
    # 人物整体左右平移交给后续的 per-frame 对齐，不在形状拟合里混变量。
    cx[0] = centers[0, 0]

    if not settings.asymmetric:
        avg = 0.5 * (left + right)
        left, right = avg.copy(), avg.copy()

    left = np.clip(_smooth_series(left, settings.smooth),
                   template_left * settings.min_scale,
                   template_left * settings.max_scale)
    right = np.clip(_smooth_series(right, settings.smooth),
                    template_right * settings.min_scale,
                    template_right * settings.max_scale)
    cx = _smooth_series(cx, settings.smooth)
    left[0], right[0], cx[0] = template_left[0], template_right[0], centers[0, 0]

    s = np.arange(rings + 1, dtype=np.float64) / max(rings, 1)
    left_s = _spline(left, s)
    right_s = _spline(right, s)
    cx_s = _spline(cx, s)

    # 中心线：默认竖直向下；y 用模板首尾的均匀下降。
    cy_s = np.linspace(centers[0, 1], centers[-1, 1], rings + 1)
    if settings.centerline == "vertical":
        # 取模板中心线的中位深度，而不是颈环深度：颈环在最前，直接拉过去
        # 会把整根管子推到胸口/脸前。中位深度让上下各让一半，管子竖直。
        target_z = float(np.median(centers[1:, 2]))
        t = np.arange(rings + 1, dtype=np.float64) / max(rings, 1)
        blend_s = max(1, int(settings.blend_rings)) / max(rings, 1)
        ramp = _smoothstep(np.minimum(1.0, t / max(blend_s, 1e-6)))
        cz_s = centers[0, 2] + (target_z - centers[0, 2]) * ramp
    else:
        cz_s = _spline(
            _smooth_series(centers[:, 2], settings.smooth), s)

    width_scale = (left_s + right_s) / np.maximum(
        template_left + template_right, 1e-9)
    depth_scale = np.clip(width_scale, settings.depth_scale_min,
                          settings.depth_scale_max)
    front_s = _spline(
        _smooth_series(template_front * depth_scale, settings.smooth), s)
    back_s = _spline(
        _smooth_series(template_back * depth_scale, settings.smooth), s)

    theta = np.arctan2(template[0, :, 2] - centers[0, 2],
                       template[0, :, 0] - centers[0, 0])
    cos, sin = np.cos(theta), np.sin(theta)
    verts = template.copy()
    blend = max(0, int(settings.blend_rings))
    blend_shape = max(0, int(settings.blend_shape_rings))
    for r in range(1, rings + 1):
        w = 1.0 if blend <= 0 else float(_smoothstep(r / float(blend)))
        w_shape = (1.0 if blend_shape <= 0
                   else float(_smoothstep(r / float(blend_shape))))
        # 平滑非对称 x：avg*cos + diff*cos²，在 cos=0 处 C1。
        avg = 0.5 * (left_s[r] + right_s[r])
        diff = 0.5 * (right_s[r] - left_s[r])
        x_off = (avg + diff * cos) * cos
        x_off = x_off - x_off.mean()      # 保证环中心 = cx
        z_off = np.where(sin >= 0, front_s[r], back_s[r]) * sin
        if settings.centerline == "vertical":
            z_off = z_off - z_off.mean()  # 强制环中心 = 颈环中心 z
        x_ell = cx_s[r] + x_off
        z_ell = cz_s[r] + z_off
        y_flat = cy_s[r]
        # 颈环的倾斜/不规则形状只在前几环保留，再平滑过渡到水平管。
        y_neck = template[0, :, 1] + (y_flat - centers[0, 1])
        verts[r, :, 0] = ((1.0 - w_shape) * template[0, :, 0]
                          + w_shape * x_ell)
        verts[r, :, 1] = (1.0 - w) * y_neck + w * y_flat
        verts[r, :, 2] = ((1.0 - w_shape) * template[0, :, 2]
                          + w_shape * z_ell)

    from live3dgsavatar.data.torso_asset import TorsoAsset

    actual = verts.mean(axis=1)
    meta = dict(asset.meta or {})
    report = {
        "enabled": True,
        "mode": settings.mode,
        "centerline": settings.centerline,
        "asymmetric": bool(settings.asymmetric),
        "blend_rings": blend,
        "blend_shape_rings": blend_shape,
        "frames_requested": int(take),
        "frames_valid": int(idx.size),
        "frames_used": int(used),
        "rings": rings,
        "ring_n": ring_n,
        "coverage": [int(v) for v in coverage],
        "left_width_mm": [round(float(v) * 1000.0, 3) for v in left_s],
        "right_width_mm": [round(float(v) * 1000.0, 3) for v in right_s],
        "half_width_mm": [round(float(0.5 * (a + b)) * 1000.0, 3)
                          for a, b in zip(left_s, right_s)],
        "center_x_mm": [round(float(v) * 1000.0, 3) for v in actual[:, 0]],
        "center_y_mm": [round(float(v) * 1000.0, 3) for v in actual[:, 1]],
        "center_z_mm": [round(float(v) * 1000.0, 3) for v in actual[:, 2]],
        "front_depth_mm": [round(float(v) * 1000.0, 3) for v in front_s],
        "back_depth_mm": [round(float(v) * 1000.0, 3) for v in back_s],
        "template_left_width_mm": [round(float(v) * 1000.0, 3)
                                   for v in template_left],
        "template_right_width_mm": [round(float(v) * 1000.0, 3)
                                    for v in template_right],
    }
    meta["fit"] = {k: report[k] for k in (
        "mode", "centerline", "asymmetric", "blend_rings",
        "blend_shape_rings", "frames_used",
        "left_width_mm", "right_width_mm", "center_x_mm", "center_y_mm",
        "center_z_mm", "front_depth_mm", "back_depth_mm")}
    meta["fit"]["source"] = str(data_dir)
    fitted = TorsoAsset.from_grid(verts.reshape(-1, 3), ring_n=ring_n,
                                  rings=rings, meta=meta)
    print_fn(f"躯干拟合：{used}/{idx.size} 帧，{settings.mode}，"
             f"中心线 {settings.centerline}，左右{'分别' if settings.asymmetric else '平均'}，"
             f"环 1–{rings} 覆盖 {int((coverage[1:] > 0).sum())}/{rings}")
    return fitted, report
