"""评估协议：把"渲染结果 vs 真值"整理成统一的报告。

两种模式：

- **有真值**（`summarize_quality`）：PSNR（全图 / 掩码内）、max|Δ|。
  用于留出集、真实姿态、以及任何有对应原图的场合。
- **无真值**（`summarize_no_reference`）：只统计图像自身的可信度代理——
  前景占比、锐度（平均梯度）、饱和比例、色彩偏离。用于新视角：
  那里没有 GT，但这些量能抓住"糊 / 空 / 过曝"这类明显退化。

两者都只接收 **CPU numpy 图像**，因此在没有 GPU 的测试里可以直接验证。
渲染与落盘留给调用方（脚本 / GUI / 训练钩子），这样这一层不依赖 CUDA 扩展。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..core.metrics import (Accum, max_abs_diff, psnr, psnr_masked,
                            sharpness, ssim)

__all__ = ["EvaluationReport", "summarize_quality", "summarize_no_reference",
           "summarize_regions", "summarize_by_yaw", "DEFAULT_YAW_EDGES",
           "frame_metrics", "evaluate_sequence", "SequenceAccumulator",
           "lpips_score"]

#: 按 |yaw| 分桶的默认边界（度）。分桶的用途：修复图只影响大角度，正脸指标
#: 会把它的效果平均掉；同一张表里混表面/全图口径又会误导。
#: 15/30/45/60 这四刀对应"正脸 / 数据主区间 / 边缘 / 大角度 / 超覆盖"。
DEFAULT_YAW_EDGES: tuple[float, ...] = (15.0, 30.0, 45.0, 60.0)


def _frame_stats(image: np.ndarray, ref_rgb: np.ndarray,
                 ref_mask: np.ndarray | None) -> dict:
    """单帧的全部标量指标（未舍入）；形状不一致时返回空字典。

    逐帧只算一次，`summarize_quality` / `summarize_by_yaw` 与逐帧表
    （`evaluate_sequence`）共用同一份结果，避免同一张图算三遍。
    """
    if image.shape != ref_rgb.shape:
        return {}
    stats = {
        "psnr_full": psnr(image, ref_rgb),
        "psnr_masked": psnr_masked(image, ref_rgb, ref_mask),
        "max_abs_diff": max_abs_diff(image, ref_rgb),
        "ssim": ssim(image, ref_rgb, ref_mask),
    }
    # 锐度：只在掩码内统计平均梯度。PSNR 会奖励"更平滑"，必须同时看它，
    # 否则"PSNR 涨了但细节糊了"这种退化会被漏掉（踩过）。
    if ref_mask is not None and bool(ref_mask.any()):
        stats["sharp_render"] = _mean_gradient(image, ref_mask)
        stats["sharp_gt"] = _mean_gradient(ref_rgb, ref_mask)
    return stats


class _QualityAccums:
    """整体质量的累加器：`add(_frame_stats 的结果)` → `summary()`。"""

    def __init__(self) -> None:
        self.full = Accum()
        self.masked = Accum()
        self.mad = Accum()
        self.struct = Accum()
        self.sharp_r = Accum()
        self.sharp_g = Accum()

    def add(self, rec: dict) -> None:
        self.full.add(rec["psnr_full"])
        self.masked.add(rec["psnr_masked"])
        self.mad.add(rec["max_abs_diff"])
        self.struct.add(rec["ssim"])
        self.sharp_r.add(rec.get("sharp_render"))
        self.sharp_g.add(rec.get("sharp_gt"))

    def summary(self) -> dict:
        out: dict = {"psnr_full": self.full.summary(),
                     "psnr_masked": self.masked.summary(),
                     "max_abs_diff": self.mad.summary(),
                     "ssim": self.struct.summary()}
        sr, sg = self.sharp_r.summary(), self.sharp_g.summary()
        if sr and sg and sg["median"] > 0:
            out["sharpness"] = {"render": sr, "gt": sg,
                                "ratio": round(sr["median"] / sg["median"], 3)}
        return {k: v for k, v in out.items() if v is not None}


class _YawBins:
    """按 |yaw| 分桶的累加器（边界/标签/正负计数与旧实现一致）。"""

    def __init__(self, yaws, edges: tuple[float, ...]) -> None:
        self.y = np.asarray(yaws, dtype=np.float64).reshape(-1)
        self.bounds = [float(e) for e in edges]
        labels: list[str] = []
        prev = 0.0
        for bound in self.bounds:
            labels.append(f"{prev:g}-{bound:g}")
            prev = bound
        labels.append(f">={prev:g}")
        self.labels = labels
        self.acc = {lab: {"psnr": Accum(), "ssim": Accum(),
                          "n_pos": 0, "n_neg": 0} for lab in labels}

    def add(self, index: int, rec: dict) -> None:
        if not 0 <= int(index) < self.y.size:
            return
        value = float(self.y[int(index)])
        pos = int(np.searchsorted(self.bounds, abs(value), side="right"))
        entry = self.acc[self.labels[pos]]
        entry["psnr"].add(rec["psnr_masked"])
        entry["ssim"].add(rec["ssim"])
        if value >= 0:
            entry["n_pos"] += 1
        else:
            entry["n_neg"] += 1

    def summary(self) -> dict | None:
        bins: dict = {}
        for lab in self.labels:
            entry = self.acc[lab]
            ps, ss = entry["psnr"].summary(), entry["ssim"].summary()
            if not ps:
                continue
            bins[lab] = {"psnr_masked": ps, "ssim": ss, "n": int(ps["n"]),
                         "n_pos": entry["n_pos"], "n_neg": entry["n_neg"]}
        if not bins:
            return None
        return {"edges": self.bounds, "bins": bins}


def summarize_quality(images: dict[int, np.ndarray],
                      gt: dict[int, tuple[np.ndarray, np.ndarray]], *,
                      stats: dict[int, dict] | None = None) -> dict:
    """逐帧与真值比对，返回 `{psnr_full, psnr_masked, max_abs_diff}`。

    Args:
        images: `{帧号: HxWx3 uint8 渲染图}`
        gt: `{帧号: (HxWx3 uint8 原图, HxW bool 掩码)}`；缺帧会被跳过
        stats: 已算好的逐帧指标（`_frame_stats`）；给出时不重复计算

    Returns:
        每项都是 `Accum.summary()` 的结果（`median/min/max/mean/n`）；
        没有可比对的帧时返回空字典。
    """
    acc = _QualityAccums()
    for index, image in images.items():
        item = gt.get(index)
        if item is None:
            continue
        ref_rgb, ref_mask = item
        rec = stats.get(index) if stats is not None else None
        if rec is None:
            rec = _frame_stats(image, ref_rgb, ref_mask)
        if not rec:
            continue
        acc.add(rec)
    return acc.summary()


def summarize_regions(images: dict[int, np.ndarray],
                      gt: dict[int, tuple[np.ndarray, np.ndarray]],
                      region_masks) -> dict:
    """按区域汇总 PSNR/SSIM（掩码 = 前景 mask ∩ 区域 mask）。

    这是"带肩数据有没有把头部带坏"的直接判据：全图 PSNR 会被衣服面积主导，
    必须分区看。口径与 `summarize_quality` 完全一致（同样的 `psnr_masked`
    与 `Accum` 中位数），只是把掩码换掉，避免出现"报告里两套 PSNR"。

    区域掩码**逐帧现算**，不缓存整份（512²×N 的 bool 图会占掉几百 MB）。

    Args:
        images: `{帧号: HxWx3 uint8}`
        gt: `{帧号: (原图, 前景 mask)}`
        region_masks: `data.region_masks.RegionMasks`

    Returns:
        `{区域: {"psnr_masked": summary, "ssim": summary, "n": int}}`；
        某个区域一帧都没有时省略该区域。
    """
    out: dict = {}
    for name in ("head", "collar", "torso"):
        psnr_acc, ssim_acc = Accum(), Accum()
        for index, image in images.items():
            item = gt.get(index)
            if item is None:
                continue
            ref_rgb, ref_mask = item
            if image.shape != ref_rgb.shape:
                continue
            h, w = int(ref_rgb.shape[0]), int(ref_rgb.shape[1])
            if int(region_masks.width) != w:
                raise ValueError(
                    f"区域掩码宽度 {region_masks.width} 与图像宽度 {w} 不一致")
            weights = region_masks.weights([int(index)], height=h, width=w)
            stack = torch.cat([weights.head, weights.collar, weights.torso], dim=1)
            pick = stack.argmax(dim=1)[0].numpy()
            region = pick == ("head", "collar", "torso").index(name)
            combined = region & ref_mask
            # 颈带在 512² 上只有十几行；小图/裁剪上会更少。阈值取 16：
            # 再低 PSNR 的样本噪声会盖过信号，再高会把颈带整块丢掉。
            if int(combined.sum()) < 16:
                continue
            psnr_acc.add(psnr_masked(image, ref_rgb, combined))
            ssim_acc.add(ssim(image, ref_rgb, combined))
        ps, ss = psnr_acc.summary(), ssim_acc.summary()
        if ps:
            out[name] = {"psnr_masked": ps, "ssim": ss, "n": int(ps["n"])}
    return out


def summarize_by_yaw(images: dict[int, np.ndarray],
                     gt: dict[int, tuple[np.ndarray, np.ndarray]],
                     yaws: np.ndarray | None, *,
                     edges: tuple[float, ...] = DEFAULT_YAW_EDGES,
                     stats: dict[int, dict] | None = None) -> dict | None:
    """按 |yaw| 分桶汇总 PSNR/SSIM（口径与 `summarize_quality` 完全一致）。

    为什么需要分桶：`surface` 模型的整体指标由正脸帧主导（留出集几乎全正脸），
    而修复图/大角度补全只影响 |yaw| 大的帧，整体中位数会把效果平均掉。
    `n_pos/n_neg` 用于暴露**方向性不对称**：修复图按侧停时，一侧可能完全没有
    监督，整体 PSNR 看不出来，分桶的帧数看一眼就知道。

    Args:
        images: `{帧号: HxWx3 uint8 渲染图}`
        gt: `{帧号: (原图, 前景 mask)}`
        yaws: `[N]` 逐帧 yaw（度，带符号）；`None` 或越界的帧计入不了桶
        edges: 升序边界；`(15,30,45,60)` → `<15 / 15-30 / 30-45 / 45-60 / >=60`
        stats: 已算好的逐帧指标（`_frame_stats`）；给出时不重复计算

    Returns:
        `{"edges": [...], "bins": {标签: {"psnr_masked", "ssim", "n", "n_pos",
        "n_neg"}}}`；一个桶都没有时返回 `None`。
    """
    if yaws is None:
        return None
    if np.asarray(yaws).size == 0:
        return None
    bins = _YawBins(yaws, edges)
    for index, image in images.items():
        item = gt.get(index)
        if item is None:
            continue
        ref_rgb, ref_mask = item
        rec = stats.get(index) if stats is not None else None
        if rec is None:
            rec = _frame_stats(image, ref_rgb, ref_mask)
        if rec:
            bins.add(index, rec)
    return bins.summary()


class SequenceAccumulator:
    """逐批喂帧的指标累加器（流式 eval 用）。

    `add()` 每帧调用一次，`finish()` 产出与 `evaluate_sequence` 完全相同的
    `(quality, per_frame)`。逐帧指标仍只算一次；`lpips_indices` 由调用方
    按已选帧预先给出（`None` = 每帧都算，空集 = 不算）。
    """

    def __init__(self, *, yaws=None, edges: tuple[float, ...] = DEFAULT_YAW_EDGES,
                 no_lpips: bool = False,
                 lpips_indices: set[int] | None = None) -> None:
        self._quality = _QualityAccums()
        self._bins = None
        if yaws is not None and np.asarray(yaws).size:
            self._bins = _YawBins(yaws, edges)
        self._no_lpips = bool(no_lpips)
        self._lpips_indices = lpips_indices
        self._lpips = Accum()
        self.per_frame: dict[int, dict] = {}

    def add(self, index: int, image: np.ndarray, ref_rgb: np.ndarray,
            ref_mask: np.ndarray | None) -> None:
        rec = _frame_stats(image, ref_rgb, ref_mask)
        if not rec:
            return
        index = int(index)
        self._quality.add(rec)
        if self._bins is not None:
            self._bins.add(index, rec)
        with_lpips = (not self._no_lpips
                      and (self._lpips_indices is None
                           or index in self._lpips_indices))
        lp = (lpips_score(image, ref_rgb, ref_mask) if with_lpips else None)
        self._lpips.add(lp)
        value = rec["psnr_masked"]
        if value is None:
            value = rec["psnr_full"]
        self.per_frame[index] = {
            "frame": index,
            "psnr": round(float(value), 2) if value is not None else None,
            "ssim": (round(float(rec["ssim"]), 4)
                     if rec["ssim"] is not None else None),
            "lpips": round(float(lp), 4) if lp is not None else None,
        }

    def finish(self) -> tuple[dict, dict[int, dict]]:
        quality = self._quality.summary()
        if not quality:
            return {}, {}
        if self._bins is not None:
            by_yaw = self._bins.summary()
            if by_yaw is not None:
                quality["by_yaw"] = by_yaw
        lp = self._lpips.summary()
        if lp:
            quality["lpips"] = {"median": round(lp["median"], 4),
                                "min": round(lp["min"], 4),
                                "max": round(lp["max"], 4),
                                "mean": round(lp["mean"], 4),
                                "n": int(lp["n"])}
        return quality, self.per_frame


def evaluate_sequence(images: dict[int, np.ndarray],
                      gt: dict[int, tuple[np.ndarray, np.ndarray]], *,
                      yaws: np.ndarray | None = None,
                      edges: tuple[float, ...] = DEFAULT_YAW_EDGES,
                      no_lpips: bool = False,
                      lpips_frames: int | None = None
                      ) -> tuple[dict, dict[int, dict]]:
    """一次遍历算完整体质量、按 yaw 分桶与逐帧表。

    以前报告先调 `summarize_quality`、再调 `summarize_by_yaw`、最后逐帧
    `frame_metrics`，同一帧的 mask PSNR/SSIM 要算三遍。这里每帧只算一次
    （`_frame_stats`），三份输出共用。流式场景用 `SequenceAccumulator`。

    Args:
        yaws: 逐帧 yaw（度）；给出时额外产出 `quality["by_yaw"]`
        no_lpips: 关掉 LPIPS（权重/依赖不可用时调用方传 True）
        lpips_frames: 只在这些帧上算 LPIPS（`None` = 全部；0 = 不算）

    Returns:
        `(quality, per_frame)`：`quality` 键与 `summarize_quality` 一致
        （多 `by_yaw` / `lpips`），`per_frame` 键与 `frame_metrics` 一致。
        没有可比对的帧时返回 `({}, {})`。
    """
    keys = [int(i) for i in sorted(images)
            if gt.get(i) is not None and images[i].shape == gt[i][0].shape]
    lpips_set = None
    if not no_lpips and lpips_frames is not None:
        n = int(lpips_frames)
        lpips_set = (set() if n == 0
                     else set(keys[::max(1, len(keys) // n)][:n]))
    acc = SequenceAccumulator(yaws=yaws, edges=edges, no_lpips=no_lpips,
                              lpips_indices=lpips_set)
    for index in keys:
        acc.add(index, images[index], *gt[index])
    return acc.finish()


def frame_metrics(image: np.ndarray, ref_rgb: np.ndarray,
                  ref_mask: np.ndarray | None, *,
                  with_lpips: bool = True) -> dict:
    """单帧的 PSNR / SSIM / LPIPS；算不出的项为 `None`。

    视频叠加、报告与逐帧对比都走这一个函数，避免各处口径漂移。

    Args:
        with_lpips: 关掉时不计算 LPIPS（`--no-lpips` 会传 False），
            对应字段为 None，报告里的 `params.render.lpips` 也写 false。
    """
    if image.shape != ref_rgb.shape:
        return {"psnr": None, "ssim": None, "lpips": None}
    value = psnr_masked(image, ref_rgb, ref_mask)
    if value is None:
        value = psnr(image, ref_rgb)
    return {
        "psnr": round(float(value), 2),
        "ssim": (lambda v: round(float(v), 4) if v is not None else None)(
            ssim(image, ref_rgb, ref_mask)),
        "lpips": ((lambda v: round(float(v), 4) if v is not None else None)(
            lpips_score(image, ref_rgb, ref_mask)) if with_lpips else None),
    }


_LPIPS_MODEL = None
_LPIPS_FAILED = False


def lpips_score(image: np.ndarray, ref_rgb: np.ndarray,
                mask: np.ndarray | None = None) -> float | None:
    """LPIPS（AlexNet backbone），越低越像；不可用时返回 ``None``。

    依赖 `lpips` 包与首次运行时的权重下载。失败只降级，不影响其他指标。
    输入按 0–255 的 NHWC uint8 处理（与其他指标同口径）。

    Args:
        mask: 给出时先把 mask 外置 0 再比。感知指标对大面积非监督区域
            特别敏感 —— 衣服不被训练时，全图 LPIPS 量的是"没画"，不是"画得差"。
    """
    global _LPIPS_MODEL, _LPIPS_FAILED
    if _LPIPS_FAILED:
        return None
    try:
        import torch
        import lpips as lpips_lib
    except Exception:                                  # pragma: no cover
        _LPIPS_FAILED = True
        return None
    try:
        if _LPIPS_MODEL is None:
            _LPIPS_MODEL = lpips_lib.LPIPS(net="alex", verbose=False)
            _LPIPS_MODEL.eval()
            if torch.cuda.is_available():
                _LPIPS_MODEL = _LPIPS_MODEL.cuda()
        src = np.asarray(image, np.float32)
        ref = np.asarray(ref_rgb, np.float32)
        if mask is not None:
            keep = np.asarray(mask, bool)[..., None]
            src = src * keep
            ref = ref * keep
        a = torch.from_numpy(src / 127.5 - 1.0)
        b = torch.from_numpy(ref / 127.5 - 1.0)
        a = a.permute(2, 0, 1).unsqueeze(0)
        b = b.permute(2, 0, 1).unsqueeze(0)
        device = next(_LPIPS_MODEL.parameters()).device
        with torch.no_grad():
            value = _LPIPS_MODEL(a.to(device), b.to(device))
        return float(value.item())
    except Exception:                                  # pragma: no cover
        _LPIPS_FAILED = True
        return None


def _mean_gradient(image: np.ndarray, mask: np.ndarray) -> float:
    """掩码内的平均梯度（0–255 尺度）；越小越糊。

    唯一实现在 `core.metrics.sharpness`，这里只做空掩码兜底。
    """
    value = sharpness(image, mask)
    return 0.0 if value is None else value


def summarize_no_reference(images: dict[int, np.ndarray],
                           masks: dict[int, np.ndarray] | None = None) -> dict:
    """无真值时的图像代理量（全部是"越大越正常"，除了 `clip_ratio`）。

    Args:
        images: `{帧号: HxWx3 uint8}`
        masks: 可选的 `{帧号: HxW bool}` 前景；缺省时用"非纯白/非纯黑"近似

    Returns:
        `{foreground, sharpness, saturation, clip_ratio}`，每项为
        `Accum.summary()`（没有可用帧时为 `None`）
    """
    fg, sharp, sat, clip = Accum(), Accum(), Accum(), Accum()
    for index, image in images.items():
        rgb = np.asarray(image, dtype=np.float32)
        mask = None if masks is None else masks.get(index)
        if mask is None:
            mask = rgb.max(axis=-1) > 8          # 近似前景：非全黑
        if not bool(mask.any()):
            continue

        grey = rgb.mean(axis=-1)
        gy, gx = np.gradient(grey)
        value = sharpness(rgb.astype(np.uint8), mask)
        sharp.add(0.0 if value is None else value)
        fg.add(float(mask.mean()))

        px = rgb[mask]
        sat.add(float((px.max(axis=1) - px.min(axis=1)).mean()))
        clip.add(float(((px <= 1).all(axis=1) | (px >= 254).all(axis=1)).mean()))

    out = {"foreground": fg.summary(), "sharpness": sharp.summary(),
           "saturation": sat.summary(), "clip_ratio": clip.summary()}
    return {k: v for k, v in out.items() if v is not None}


@dataclass
class EvaluationReport:
    """一次评估的完整结果（可直接序列化成 `report.json`）。

    `quality` 为空表示这次没有真值，只做了无真值统计。
    """

    subject: str
    work_name: str
    dataset: str
    num_frames: int
    dataset_frames: int
    width: int
    height: int
    quality: dict = field(default_factory=dict)
    no_reference: dict = field(default_factory=dict)
    perf: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    @property
    def has_reference(self) -> bool:
        return bool(self.quality)

    def to_dict(self) -> dict:
        out: dict = {
            "subject": self.subject,
            "work_name": self.work_name,
            "dataset": self.dataset,
            "num_frames": int(self.num_frames),
            "dataset_frames": int(self.dataset_frames),
            "width": int(self.width),
            "height": int(self.height),
        }
        if self.quality:
            out["quality"] = self.quality
        if self.no_reference:
            out["no_reference"] = self.no_reference
        if self.perf:
            out["perf"] = self.perf
        if self.params:
            out["params"] = self.params
        if self.extra:
            out["extra"] = self.extra
        return out
