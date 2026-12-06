"""躯干逐帧对齐：估计人物轻微晃动，给静态段一个低维 per-frame 变换。

为什么不让高斯自己学
--------------------
躯干只有正面数据，自由高斯的 per-frame 运动不可辨识；但人物确实会轻微左右/
前后晃。若静态段完全固定在参考帧，纹理就会把多帧不同位置平均掉。这里只估计
**一个二维相似变换**（相对参考帧的中心、尺度、平移），再转成以躯干中心为 pivot
的世界空间仿射矩阵。它不改变规范形状，也不改变高斯归属。

约定
----
- 变换以参考帧为 identity；参考帧默认取 `torso_asset.meta["frame"]`（模板/拟合来源）；
- 只估计 x/y 的缩放和平移，z 保持参考帧深度（单目下 z 不可观测）；
- 平滑后的结果存 `torso_pose.npz`，由 `StaticLayer` 按帧应用。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["TorsoAlignSettings", "estimate_torso_pose"]


@dataclass(frozen=True)
class TorsoAlignSettings:
    enabled: bool = False
    reference_frame: int | None = None
    min_area: int = 256
    #: 时间轴中值/高斯平滑窗口（帧）；0 = 不平滑
    smooth: int = 9
    #: 允许的尺度偏离（相对参考帧）
    max_scale_delta: float = 0.08
    #: 允许的平移（像素）
    max_shift_px: float = 40.0

    @classmethod
    def from_config(cls, cfg) -> "TorsoAlignSettings":
        block = cfg.get("torso.align", None)
        if block is None:
            return cls(enabled=False)
        block = dict(block or {})
        ref = block.get("reference_frame", None)
        return cls(
            enabled=bool(block.get("enabled", True)),
            reference_frame=None if ref is None else int(ref),
            min_area=int(block.get("min_area", 256)),
            smooth=int(block.get("smooth", 9)),
            max_scale_delta=float(block.get("max_scale_delta", 0.08)),
            max_shift_px=float(block.get("max_shift_px", 40.0)),
        )


def _torso_stats(mask: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """返回 (area, cx, cy, width, height)；空 mask 返回 None。"""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return (float(xs.size), float(xs.mean()), float(ys.mean()),
            float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1))


def _fill_invalid(values: np.ndarray, valid: np.ndarray,
                  fallback: float) -> np.ndarray:
    out = values.astype(np.float64).copy()
    if not bool(valid.any()):
        out.fill(fallback)
        return out
    idx = np.arange(out.size)
    out[~valid] = np.interp(idx[~valid], idx[valid], out[valid])
    return out


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    if int(window) <= 1:
        return values
    from scipy.ndimage import gaussian_filter1d, median_filter

    k = int(window) | 1
    out = median_filter(values, size=k, mode="nearest")
    return gaussian_filter1d(out, sigma=max(1.0, k / 6.0), mode="nearest")


def estimate_torso_pose(asset, data_dir: Path, cfg, *,
                        settings: TorsoAlignSettings | None = None,
                        print_fn=print):
    """估计每帧躯干 2D 相似变换，返回 `(matrices [N,4,4], report)`。"""
    settings = settings or TorsoAlignSettings.from_config(cfg)
    if not settings.enabled:
        return None, {"enabled": False}
    from PIL import Image

    from live3dgsavatar.data.region_masks import RegionMasks
    from live3dgsavatar.data.rgba import composite_rgba

    data_dir = Path(data_dir)
    with np.load(data_dir / "render_inputs.npz", allow_pickle=True) as d:
        names = ([str(n) for n in d["names"]] if "names" in d.files
                 else [f"{i:05d}" for i in range(int(d["mesh"].shape[0]))])
        K = np.asarray(d["K"], np.float64)
        w2v = np.asarray(d["w2v"], np.float64)
        height, width = int(d["height"]), int(d["width"])
    R, T = w2v[:3, :3], w2v[:3, 3]

    region = None
    rp = data_dir / "region_masks.npz"
    if rp.is_file():
        region = RegionMasks.load(rp)
    if region is None:
        raise FileNotFoundError(
            f"躯干对齐需要 region_masks.npz：{rp}")

    n = len(names)
    ref = settings.reference_frame
    if ref is None:
        ref = int((asset.meta or {}).get("frame", 0))
    ref = int(np.clip(ref, 0, n - 1))

    def mask_at(i: int) -> np.ndarray:
        arr = np.asarray(Image.open(data_dir / "images" / f"{names[i]}.png")
                         .convert("RGBA"))
        _, fg = composite_rgba(arr, np.zeros(3, np.float32))
        w = region.weights([int(i)], height, width).torso
        return fg & (w[0, 0].numpy() > 0.5)

    ref_stats = _torso_stats(mask_at(ref))
    if ref_stats is None:
        raise ValueError(f"参考帧 {ref} 的躯干 mask 为空，无法对齐")
    area0, cx0, cy0, w0, h0 = ref_stats

    raw_s = np.ones(n, np.float64)
    raw_tx = np.zeros(n, np.float64)
    raw_ty = np.zeros(n, np.float64)
    valid = np.zeros(n, bool)
    for i in range(n):
        st = _torso_stats(mask_at(i))
        if st is None or st[0] < float(settings.min_area):
            continue
        area, cx, cy, w, h = st
        # 面积和宽高各给一个尺度估计，取中位；比单一面积稳。
        s = float(np.median([np.sqrt(area / max(area0, 1.0)),
                             w / max(w0, 1.0), h / max(h0, 1.0)]))
        s = float(np.clip(s, 1.0 - settings.max_scale_delta,
                          1.0 + settings.max_scale_delta))
        tx = float(np.clip(cx - s * cx0, -settings.max_shift_px,
                           settings.max_shift_px))
        ty = float(np.clip(cy - s * cy0, -settings.max_shift_px,
                           settings.max_shift_px))
        raw_s[i], raw_tx[i], raw_ty[i] = s, tx, ty
        valid[i] = True
    if not bool(valid.any()):
        raise ValueError("躯干对齐没有拿到有效帧")

    s = _fill_invalid(_smooth(_fill_invalid(raw_s, valid, 1.0),
                              settings.smooth), valid, 1.0)
    tx = _fill_invalid(_smooth(_fill_invalid(raw_tx, valid, 0.0),
                               settings.smooth), valid, 0.0)
    ty = _fill_invalid(_smooth(_fill_invalid(raw_ty, valid, 0.0),
                               settings.smooth), valid, 0.0)
    # 参考帧强制 identity，避免平滑把参考帧本身推走。
    s[ref], tx[ref], ty[ref] = 1.0, 0.0, 0.0

    pivot = np.asarray(asset.verts, np.float64).mean(axis=0)
    pivot_cam = R @ pivot + T
    z0 = float(max(pivot_cam[2], 1e-6))
    fx = float(K[0, 0]) if abs(float(K[0, 0])) > 1e-9 else 1.0
    fy = float(K[1, 1]) if abs(float(K[1, 1])) > 1e-9 else 1.0
    # 图像 v 向下，camera y 向上；把像素平移换成 pivot 深度处的相机位移。
    dcam = np.stack([tx * z0 / fx, -ty * z0 / fy,
                     np.zeros(n, np.float64)], axis=1)
    matrices = np.zeros((n, 4, 4), np.float64)
    matrices[:, 3, 3] = 1.0
    for i in range(n):
        ai = R.T @ np.diag([s[i], s[i], 1.0]) @ R
        bi = pivot - ai @ pivot + R.T @ dcam[i]
        matrices[i, :3, :3] = ai
        matrices[i, :3, 3] = bi

    report = {
        "enabled": True,
        "reference_frame": int(ref),
        "frames": int(n),
        "valid_frames": int(valid.sum()),
        "scale_min": float(s.min()), "scale_max": float(s.max()),
        "tx_px_min": float(tx.min()), "tx_px_max": float(tx.max()),
        "ty_px_min": float(ty.min()), "ty_px_max": float(ty.max()),
    }
    print_fn(f"躯干对齐：参考帧 {ref}，有效 {int(valid.sum())}/{n}，"
             f"scale {s.min():.4f}–{s.max():.4f}，"
             f"shift x {tx.min():.1f}–{tx.max():.1f}px / "
             f"y {ty.min():.1f}–{ty.max():.1f}px")
    return matrices, report
