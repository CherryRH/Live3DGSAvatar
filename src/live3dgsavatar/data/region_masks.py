"""区域掩码数据集：把"领口接缝"固化成每帧一行数据。

设计要点
--------
1. **只加掩码，不动数据**。不切网格、不改 alpha、不改 `render_inputs.npz`。
   历史教训：按几何位置改绑/删除高斯（`prune_head_cloth.py` 等）会破坏数据，
   因为高斯的规范位置不等于语义归属。
2. **接缝是躯干空间的一条曲线**。当前数据集都是固定相机，所以直接存
   "每列接缝行号" `rows [N,W]`；运行时用 `core.regions.weights_from_rows`
   变成三个互补区域权重。相机移动时需要改存 3D 环 + 逐帧躯干变换，
   接口留在 `RegionMasks.from_rows` 之外（见 docs/EVALUATION.md）。
3. 估算只依赖 `data.garment` 的衣服掩码，不做任何逐帧手工干预；估不出来
   的帧标记 `valid=False`，运行时退化为"整帧都算头"（宁可少切，不乱切）。
4. **几何依托的 support 优先**：`data/region_support.head_support` 给出逐帧的
   "头/hair 掩码"，存成 `support`。有它时 `head`/`torso` 直接用这张二值掩码
   （不再有过渡带），`rows` 只作为诊断与回退。理由见 `region_support.py`。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..core.regions import RegionWeights, weights_from_rows

__all__ = ["RegionMasks", "rows_from_cloth", "rows_from_tops",
           "weights_from_support", "DEFAULT_BAND_PX"]


def weights_from_support(support: torch.Tensor) -> RegionWeights:
    """二值 support `[B,1,H,W]` → 互补的 head/torso 权重（collar 恒 0）。

    与 `weights_from_rows` 的区别：这里没有过渡带。support 本身就是"头的几何
    覆盖到哪儿"，而过渡带只会在带里制造"两层各画一半"（合成覆盖率 < 1）。
    """
    head = support.to(torch.float32).clamp(0.0, 1.0)
    torso = 1.0 - head
    collar = torch.zeros_like(head)
    return RegionWeights(head=head, collar=collar, torso=torso)

#: 默认过渡带宽（像素）；区域损失实验的默认值
DEFAULT_BAND_PX = 20.0


def _smooth_along_x(rows: np.ndarray, width: int) -> np.ndarray:
    """沿列方向做盒式平滑（边界复制），不引第三方滤波库。

    `rows` `[N,W]`；`width<=1` 时原样返回。
    """
    if width <= 1:
        return rows
    k = int(width)
    pad = k // 2
    # 用"复制边界"的滑动平均，避免两端被拉向 0
    padded = np.pad(rows, ((0, 0), (pad, k - 1 - pad)), mode="edge")
    csum = np.cumsum(padded, axis=1, dtype=np.float64)
    csum = np.concatenate([np.zeros((csum.shape[0], 1)), csum], axis=1)
    out = (csum[:, k:] - csum[:, :-k]) / float(k)
    return out.astype(rows.dtype)


def _fill_holes(row: np.ndarray, valid_col: np.ndarray) -> np.ndarray:
    """把无衣服列的行号用最近的有效列线性插值补齐。"""
    out = row.astype(np.float64).copy()
    if not bool(valid_col.any()):
        out[:] = -1.0
        return out.astype(np.float32)
    idx = np.nonzero(valid_col)[0]
    xs = np.arange(out.shape[0])
    out = np.interp(xs, idx, out[idx])
    return out.astype(np.float32)


def rows_from_tops(tops: np.ndarray, counts: np.ndarray,
                   *, height: int, smooth_px: int = 9,
                   max_dev_frac: float = 0.18,
                   min_cloth_px: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """逐列衣服最高行 + 该帧衣服像素数 → 每列接缝行号（流式友好）。

    生成脚本不需要把整份衣服掩码留在内存里：每帧只要 `argmax` 与 `sum`
    （`tops [N,W]` int16 + `counts [N]`），这里负责后续的稳健化与平滑。

    Args:
        tops: `[N,W]` int；每列衣服的最高行号，`-1` 表示该列没有衣服
        counts: `[N]`；该帧衣服像素总数
        height: 图像高度（用于 `max_dev_frac` 与裁剪）
        smooth_px / max_dev_frac / min_cloth_px: 见 `rows_from_cloth`

    Returns:
        `(rows [N,W] float32, valid [N] bool)`。`valid=False` 的帧 `rows=-1`。
    """
    tops = np.asarray(tops)
    counts = np.asarray(counts)
    if tops.ndim != 2:
        raise ValueError(f"tops 应为 [N,W]，实际 {tops.shape}")
    if counts.shape != (tops.shape[0],):
        raise ValueError(
            f"counts 形状应为 ({tops.shape[0]},)，实际 {counts.shape}")
    n, w = tops.shape
    h = int(height)
    rows = np.full((n, w), -1.0, dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    if h <= 0 or w <= 0:
        return rows, valid
    max_dev = max(1.0, float(max_dev_frac) * h)

    for i in range(n):
        if int(counts[i]) < int(min_cloth_px):
            continue
        top = np.asarray(tops[i], dtype=np.float32).copy()
        has = top >= 0
        if not bool(has.any()):
            continue
        med = float(np.median(top[has]))
        ok = has & (np.abs(top - med) <= max_dev)
        if not bool(ok.any()):
            ok = has
        filled = _fill_holes(top, ok)
        filled = _smooth_along_x(filled[None], int(smooth_px))[0]
        rows[i] = np.clip(filled, 0.0, float(h - 1))
        valid[i] = True
    return rows, valid


def rows_from_cloth(cloth: np.ndarray, *, smooth_px: int = 9,
                    max_dev_frac: float = 0.18,
                    min_cloth_px: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """衣服掩码 → 每列接缝行号。

    Args:
        cloth: `[N,H,W]` bool（True = 衣服）
        smooth_px: 沿列平滑的窗口（像素）；抑制分割锯齿
        max_dev_frac: 单列行号相对"中位行"的最大偏离（占图像高度的比例）。
            超过的列视为分割错误（头发/手臂误判），按无效列处理。
        min_cloth_px: 一帧里衣服像素少于此值就认为"没有躯干"，整帧无效

    Returns:
        `(rows [N,W] float32, valid [N] bool)`。`valid=False` 的帧 `rows=-1`。
    """
    cloth = np.asarray(cloth, dtype=bool)
    if cloth.ndim != 3:
        raise ValueError(f"cloth 应为 [N,H,W]，实际 {cloth.shape}")
    n, h, w = cloth.shape
    tops = np.full((n, w), -1, dtype=np.int32)
    counts = np.zeros(n, dtype=np.int64)
    for i in range(n):
        frame = cloth[i]
        has = frame.any(axis=0)
        if bool(has.any()):
            tops[i] = np.where(has, frame.argmax(axis=0), -1)
        counts[i] = int(frame.sum())
    return rows_from_tops(tops, counts, height=h, smooth_px=smooth_px,
                          max_dev_frac=max_dev_frac,
                          min_cloth_px=min_cloth_px)


@dataclass
class RegionMasks:
    """每帧的接缝行号 + 区域超参。

    Attributes:
        rows: `[N,W]` float32；每列接缝行号（`-1` 表示该帧无效）
        valid: `[N]` bool
        band_px: 过渡带总宽（像素）
        outside: `top` / `ignore`。**只在没有逐列行号时才有意义**
            （`weights_from_polyline` 的折线 x 范围之外）；本类存的是逐列
            行号，生成时已经把两侧列插值补齐，所以这里通常不起作用。
            保留字段是为了"以后改成 3D 环 + 逐帧投影"时不用改文件格式。
        support: `[N,H,W]` bool；几何依托的头区 support。给了就**优先用**它，
            `rows` 只作诊断/回退。区域归属（损失/指标）用它的二值形态。
        weight: `[N,H,W]` uint8；support 的羽化版（边界 ±band_px/2 过渡），
            **只用于 alpha 目标**：二值目标会让交界处两层都"必须完全不透明"，
            合并成单次渲染时近的那层会盖住另一层。
        meta: 生成信息（来源目录、模型、中位接缝高度等）
    """

    rows: np.ndarray
    valid: np.ndarray
    band_px: float = DEFAULT_BAND_PX
    outside: str = "top"
    meta: dict = field(default_factory=dict)
    support: np.ndarray | None = None
    weight: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.rows = np.asarray(self.rows, dtype=np.float32)
        self.valid = np.asarray(self.valid, dtype=bool)
        if self.rows.ndim != 2:
            raise ValueError(f"rows 应为 [N,W]，实际 {self.rows.shape}")
        if self.valid.shape != (self.rows.shape[0],):
            raise ValueError(
                f"valid 形状应为 ({self.rows.shape[0]},)，实际 {self.valid.shape}")
        if self.band_px < 0:
            raise ValueError(f"band_px 应为非负，实际 {self.band_px}")
        if self.outside not in ("top", "ignore"):
            raise ValueError(f"outside 只能是 top/ignore，实际 {self.outside!r}")
        if self.weight is not None:
            self.weight = np.asarray(self.weight, dtype=np.uint8)
            if self.weight.ndim != 3:
                raise ValueError(f"weight 应为 [N,H,W]，实际 {self.weight.shape}")
            if int(self.weight.shape[0]) != int(self.rows.shape[0]):
                raise ValueError(
                    f"weight 帧数 {self.weight.shape[0]} 与 rows "
                    f"{self.rows.shape[0]} 不一致")
        if self.support is not None:
            self.support = np.asarray(self.support, dtype=bool)
            if self.support.ndim != 3:
                raise ValueError(
                    f"support 应为 [N,H,W]，实际 {self.support.shape}")
            if int(self.support.shape[0]) != int(self.rows.shape[0]):
                raise ValueError(
                    f"support 帧数 {self.support.shape[0]} 与 rows "
                    f"{self.rows.shape[0]} 不一致")

    # ------------------------------------------------------------ 基本属性 --
    def __len__(self) -> int:
        return int(self.rows.shape[0])

    @property
    def width(self) -> int:
        return int(self.rows.shape[1])

    @property
    def valid_ratio(self) -> float:
        return float(self.valid.mean()) if len(self) else 0.0

    def seam_row_median(self) -> float | None:
        """有效帧的中位接缝行号（诊断用；None 表示没有有效帧）。"""
        if not bool(self.valid.any()):
            return None
        return float(np.median(self.rows[self.valid]))

    # ---------------------------------------------------------------- 取值 --
    def rows_for(self, indices) -> torch.Tensor:
        """按帧号取行号 `[B,W]`。

        无效帧（没估出领口）整行填 `+inf`：接缝被推到图像外，区域权重退化为
        "整帧都是头"。这是有意的保守策略——估不出领口时**不切**，而不是
        在错误的位置切一刀（那会把真实的颈部/下颌教成透明）。这条规则
        **不受 `outside` 影响**。
        """
        idx = np.asarray(indices, dtype=np.int64)
        r = self.rows[idx].astype(np.float32, copy=True)
        bad = ~self.valid[idx]
        if bool(bad.any()):
            r[bad] = np.inf
        return torch.from_numpy(r)

    def weights(self, indices, height: int, width: int, *,
                device=None, dtype=torch.float32) -> RegionWeights:
        """按帧号取三个区域权重 `[B,1,H,W]`。"""
        if self.support is not None:
            return self.support_weights(indices, height, width,
                                        device=device, dtype=dtype)
        rows = self.rows_for(indices)
        if int(rows.shape[1]) != int(width):
            raise ValueError(
                f"区域掩码宽度 {rows.shape[1]} 与图像宽度 {width} 不一致："
                "数据集分辨率变了，需要重新生成 region_masks.npz")
        w = weights_from_rows(rows.to(dtype=dtype), int(height), int(width),
                              band_px=self.band_px, outside=self.outside)
        return w.to(device) if device is not None else w

    def support_weights(self, indices, height: int, width: int, *,
                        device=None, dtype=torch.float32) -> RegionWeights:
        """按帧号取几何 support 权重 `[B,1,H,W]`（head/torso 二值互补）。"""
        if self.support is None:
            raise ValueError("这份区域掩码没有 support（用 --geometric 重新生成）")
        idx = np.asarray(indices, dtype=np.int64)
        mask = self.support[idx]
        if tuple(mask.shape[1:]) != (int(height), int(width)):
            raise ValueError(
                f"support 分辨率 {tuple(mask.shape[1:])} 与请求的 "
                f"{(int(height), int(width))} 不一致")
        if self.weight is not None:
            soft = self.weight[idx].astype(np.float32) / 255.0
            head = torch.from_numpy(soft).unsqueeze(1).to(dtype)
            torso = 1.0 - head
            w = RegionWeights(head=head, collar=torch.zeros_like(head),
                              torso=torso)
        else:
            w = weights_from_support(
                torch.from_numpy(mask).unsqueeze(1).to(dtype))
        return w.to(device) if device is not None else w

    def alpha_weights(self, indices, height: int, width: int, *,
                      device=None, dtype=torch.float32) -> RegionWeights:
        """alpha 目标专用：羽化 support（`weight`）。与 `weights()` 的区别只在带内。

        分层训练里 `alpha_target = mask × 本层 alpha 权重`：区域归属用二值
        `weights()` 的 head 掩码，alpha 用这张带过渡的权重。
        """
        if self.weight is None:
            return self.weights(indices, height, width, device=device, dtype=dtype)
        idx = np.asarray(indices, dtype=np.int64)
        soft = self.weight[idx].astype(np.float32) / 255.0
        if tuple(soft.shape[1:]) != (int(height), int(width)):
            raise ValueError(
                f"weight 分辨率 {tuple(soft.shape[1:])} 与请求的 "
                f"{(int(height), int(width))} 不一致")
        head = torch.from_numpy(soft).unsqueeze(1).to(dtype)
        w = RegionWeights(head=head, collar=torch.zeros_like(head),
                          torso=1.0 - head)
        return w.to(device) if device is not None else w

    def subset(self, indices) -> "RegionMasks":
        idx = np.asarray(indices, dtype=np.int64)
        return RegionMasks(
            rows=self.rows[idx].copy(), valid=self.valid[idx].copy(),
            band_px=self.band_px, outside=self.outside, meta=dict(self.meta),
            support=None if self.support is None else self.support[idx].copy(),
            weight=None if self.weight is None else self.weight[idx].copy())

    # ----------------------------------------------------------- 构造/存取 --
    @classmethod
    def from_support(cls, support, rows, *, valid=None,
                     band_px: float = DEFAULT_BAND_PX, outside: str = "top",
                     meta: dict | None = None) -> "RegionMasks":
        """几何 support + （仅诊断用的）接缝行号。"""
        out = cls.from_rows(rows, valid=valid, band_px=band_px,
                            outside=outside, meta=meta)
        out.support = np.asarray(support, dtype=bool)
        return cls(rows=out.rows, valid=out.valid, band_px=out.band_px,
                   outside=out.outside, meta=out.meta, support=out.support)

    @classmethod
    def from_rows(cls, rows, *, valid=None, band_px: float = DEFAULT_BAND_PX,
                  outside: str = "top", meta: dict | None = None) -> "RegionMasks":
        rows = np.asarray(rows, dtype=np.float32)
        if valid is None:
            valid = np.isfinite(rows).all(axis=1) if rows.ndim == 2 else np.zeros(0)
        return cls(rows=rows, valid=valid, band_px=band_px, outside=outside,
                   meta=dict(meta or {}))

    @classmethod
    def build(cls, cloth: np.ndarray, *, band_px: float = DEFAULT_BAND_PX,
              outside: str = "top", smooth_px: int = 9,
              max_dev_frac: float = 0.18, min_cloth_px: int = 64,
              meta: dict | None = None) -> "RegionMasks":
        """由衣服掩码 `[N,H,W]` 估算接缝（生成脚本的主入口）。"""
        rows, valid = rows_from_cloth(cloth, smooth_px=smooth_px,
                                      max_dev_frac=max_dev_frac,
                                      min_cloth_px=min_cloth_px)
        out = cls.from_rows(rows, valid=valid, band_px=band_px,
                            outside=outside, meta=meta)
        out.meta.setdefault("source", "garment")
        out.meta.setdefault("smooth_px", int(smooth_px))
        out.meta.setdefault("max_dev_frac", float(max_dev_frac))
        out.meta.setdefault("valid_ratio", out.valid_ratio)
        med = out.seam_row_median()
        out.meta.setdefault("seam_row_median", None if med is None else float(med))
        return out

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            rows=self.rows.astype(np.float32),
            valid=self.valid.astype(bool),
            band_px=np.float32(self.band_px),
            outside=np.array(self.outside),
            meta=np.array(json.dumps(self.meta)),
        )
        if self.support is not None:
            # bool 逐帧压缩约 2.6 KB；3333 帧 ≈ 9 MB
            payload["support"] = self.support.astype(bool)
        if self.weight is not None:
            payload["weight"] = self.weight.astype(np.uint8)
        from .artifact import (ARTIFACT_FINGERPRINT_KEY,
                               fingerprint_if_dataset_dir)

        fingerprint = fingerprint_if_dataset_dir(
            path.parent, params={"kind": "region_masks"})
        if fingerprint is not None:
            payload[ARTIFACT_FINGERPRINT_KEY] = np.asarray(
                json.dumps(fingerprint, sort_keys=True))
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def load(cls, path: Path | str) -> "RegionMasks":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"找不到区域掩码：{path}\n"
                "重新运行 python scripts/build_dataset.py 生成")
        from .artifact import validate_next_to_dataset

        validate_next_to_dataset(path, params={"kind": "region_masks"},
                                 what="区域掩码")
        with np.load(path, allow_pickle=False) as d:
            missing = [k for k in ("rows", "valid") if k not in d.files]
            if missing:
                raise ValueError(f"{path} 缺少字段 {missing}")
            meta_raw = d["meta"] if "meta" in d.files else "{}"
            meta = json.loads(str(meta_raw))
            return cls(rows=d["rows"], valid=d["valid"],
                       band_px=float(d["band_px"]) if "band_px" in d.files
                       else DEFAULT_BAND_PX,
                       outside=str(d["outside"]) if "outside" in d.files else "top",
                       meta=meta,
                       support=d["support"] if "support" in d.files else None,
                       weight=d["weight"] if "weight" in d.files else None)
