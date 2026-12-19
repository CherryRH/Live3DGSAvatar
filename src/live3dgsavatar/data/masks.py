"""逐帧 mask 的**唯一**规范：怎么定义、怎么生成、谁在用。

为什么要有这一层
----------------
"只在 FLAME 网格内算损失"这件事一旦开起来，它会同时出现在四个地方：训练损失、
训练期验证、`render_test.py`。任何一处忘了同步，就会出现
"训练按 mask、指标按全图"——PSNR 掉到 11 dB、早停选错模型，而模型本身没问题。
所以 mask 必须是一个**可序列化、可复现、随模型一起存**的对象：

- `MaskSpec`：`kind`（`full` / `surface` / `head` / `fg`）+ `dilate`。训练时解析一次，
  写进 `models/<对象>/<版本>/mask.json`；评估脚本读同一个文件，不再猜。
- `FrameMasks`：`datasets/<对象>/<kind>_masks.npz` 的按帧访问（外扩在读取时做，
  所以一份未膨胀的 mask 能配任意 `dilate`，不用为每个半径存一份）。
- `build_surface_masks` / `build_head_masks` / `build_fg_masks`：生成入口（建数据集时自动补齐 /
  训练前 ensure）。

数据侧约定（`datasets/<对象>/`）：

| 文件 | 内容 | 用途 |
|---|---|---|
| `surface_masks.npz` | 每帧 FLAME 可见表面（`%05d`，原始未外扩） | `kind=surface` 的底 |
| `head_masks.npz` | FLAME 可见表面 ∩ 颈部环以上（`mask.kind=head`） | 头壳/颈部的训练与评测域 |
| `fg_masks.npz` | 从 GT 图像 alpha 读取的前景（`mask.kind=fg`） | 以数据为准的前景域 |
| `repair/masks/*.png` | 修复图的 alpha | 只给修复图用 |

原则：**mask 只在数据侧生成一次，训练/评估只读不写**；外扩半径这种策略参数
属于模型（`MaskSpec`），不属于数据。
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

__all__ = ["MASK_FULL", "MASK_SURFACE", "MASK_HEAD", "MASK_FG", "MaskSpec", "FrameMasks",
           "SURFACE_MASKS_FILE", "HEAD_MASKS_FILE", "FG_MASKS_FILE", "mask_filename",
           "build_surface_masks", "build_head_masks", "build_fg_masks",
           "write_mask_record", "read_mask_record"]

MASK_FULL = "full"
MASK_SURFACE = "surface"
MASK_HEAD = "head"
MASK_FG = "fg"
_KINDS = (MASK_FULL, MASK_SURFACE, MASK_HEAD, MASK_FG)

#: `surface_masks.npz` 的文件名（数据侧约定，不要改）
SURFACE_MASKS_FILE = "surface_masks.npz"
#: `head_masks.npz` 的文件名（FLAME 颈部环以上的头区域）
HEAD_MASKS_FILE = "head_masks.npz"
FG_MASKS_FILE = "fg_masks.npz"
_MASK_FILES = {MASK_SURFACE: SURFACE_MASKS_FILE, MASK_HEAD: HEAD_MASKS_FILE,
               MASK_FG: FG_MASKS_FILE}
#: 各口径未显式给 dilate 时的默认（head 精确覆盖，不加膨胀）。
_DEFAULT_DILATE = {MASK_SURFACE: 12, MASK_HEAD: 0, MASK_FG: 0,
                   MASK_FULL: 12}

#: 头部切环的配置键（`dataset.masks.head_ring`）
HEAD_RING_KEY = "dataset.masks.head_ring"
#: 模型侧记录 mask 口径的文件名
MASK_RECORD_FILE = "mask.json"


@dataclass(frozen=True)
class MaskSpec:
    """一次训练/评估用的 mask 口径（可序列化）。

    Args:
        kind: `surface` = FLAME 可见表面；`head` = 颈部顶点环以上的 FLAME
            头部表面（不含肩胸裙边）；`fg` = GT 图像 alpha 前景（不依赖
            FLAME/RDF 几何）；`full` = 全图。
        dilate: `surface` / `head` 的外扩像素（0 = 不外扩）。
    """

    kind: str = MASK_SURFACE
    dilate: int = 12

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"mask.kind 只能是 {_KINDS}，实际 {self.kind!r}")
        if int(self.dilate) < 0:
            raise ValueError(f"mask.dilate 不能为负，实际 {self.dilate}")

    @property
    def enabled(self) -> bool:
        """是否真的在收窄损失范围。"""
        return self.kind in (MASK_SURFACE, MASK_HEAD, MASK_FG)

    def describe(self) -> str:
        if not self.enabled:
            return "全图前景"
        if self.kind == MASK_HEAD:
            base = "FLAME 头区域"
        elif self.kind == MASK_FG:
            base = "GT 前景"
        else:
            base = "FLAME 支撑面"
        if int(self.dilate) <= 0:
            return base
        return f"{base} +{int(self.dilate)}px"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "dilate": int(self.dilate)}

    @classmethod
    def from_dict(cls, data: dict | None) -> "MaskSpec":
        data = dict(data or {})
        kind = str(data.get("kind", MASK_SURFACE))
        default = _DEFAULT_DILATE.get(kind, 12)
        return cls(kind=kind, dilate=int(data.get("dilate", default)))

    @classmethod
    def resolve(cls, args=None, cfg=None, *, default: "MaskSpec | None" = None
                ) -> "MaskSpec":
        """命令行 > 配置 > 兜底。

        两种写法都认：`--mask surface|full` 是现在的名字，`--territory
        surface|off` 是旧名字（保留给已有脚本/肌肉记忆），两者语义相同。
        """
        base = default or cls()
        # 1) 命令行
        for name in ("mask", "territory"):
            value = getattr(args, name, None) if args is not None else None
            if value is not None:
                text = str(value)
                if text == "surface":
                    kind = MASK_SURFACE
                elif text == "head":
                    kind = MASK_HEAD
                elif text in ("fg", "foreground"):
                    kind = MASK_FG
                elif text in ("full", "off"):
                    kind = MASK_FULL
                else:
                    raise ValueError(
                        f"mask 只能是 surface/head/fg/full/off，实际 {text!r}")
                dilate = base.dilate if kind == base.kind else _DEFAULT_DILATE[kind]
                raw = (getattr(args, "mask_dilate", None)
                       if getattr(args, "mask_dilate", None) is not None
                       else getattr(args, "territory_dilate", None))
                if raw is not None:
                    dilate = int(raw)
                return cls(kind=kind, dilate=dilate)
        # 2) 配置
        if cfg is not None:
            block = cfg.get("train.pipeline.mask", {}) or {}
            if block:
                # `kind` 缺省时沿用家族给的默认，不能被 `from_dict` 的
                # surface 兜底悄悄改掉（rgb 的 full、unified 的 full 都靠这条）。
                kind = str(block.get("kind", base.kind))
                default = base.dilate if kind == base.kind else _DEFAULT_DILATE[kind]
                spec = cls(kind=kind,
                           dilate=int(block.get("dilate", default)))
                raw = getattr(args, "mask_dilate", None) if args is not None else None
                if raw is not None:
                    spec = cls(kind=spec.kind, dilate=int(raw))
                return spec
        return base


def mask_filename(kind: str) -> str:
    """mask kind → 数据侧文件名。`full` 没有文件（读图前景即可）。"""
    if kind not in _MASK_FILES:
        raise ValueError(f"mask kind {kind!r} 没有数据文件；可用 {sorted(_MASK_FILES)}")
    return _MASK_FILES[kind]


def head_ring(cfg=None) -> int:
    """读取 `dataset.masks.head_ring`（唯一来源：configs/dataset.yaml）。"""
    if cfg is None:
        from ..config import load_config
        cfg = load_config()
    value = cfg.get(HEAD_RING_KEY, None)
    if value is None:
        raise SystemExit(
            f"[error] 缺少 {HEAD_RING_KEY}；head mask 需要 FLAME 颈部环编号")
    ring = int(value)
    if ring < 0:
        raise SystemExit(f"[error] {HEAD_RING_KEY} 不能为负，实际 {ring}")
    return ring


def _dilate(mask: torch.Tensor, k: int) -> torch.Tensor:
    """`[1,1,H,W]` bool 的方形外扩（`k` = 半径像素）。

    用**积分图**而不是 `max_pool2d`：边长 25 的方形核在 512² 上一帧要
    1.6 G 次比较，CPU 上每帧近 1 秒（验证要过 1000 帧 → 分钟级）。积分图
    是 O(HW)，整批验证的 mask 开销降到毫秒级。
    """
    if k <= 0:
        return mask
    k = int(k)
    arr = mask[0, 0].numpy()
    h, w = arr.shape
    full = np.zeros((h + 1, w + 1), np.int32)
    full[1:, 1:] = arr.astype(np.int32)
    integ = full.cumsum(0).cumsum(1)
    hh, ww = h, w
    y0 = np.clip(np.arange(hh) - k, 0, hh)
    y1 = np.clip(np.arange(hh) + k + 1, 0, hh)
    x0 = np.clip(np.arange(ww) - k, 0, ww)
    x1 = np.clip(np.arange(ww) + k + 1, 0, ww)
    total = (integ[np.ix_(y1, x1)] - integ[np.ix_(y0, x1)]
             - integ[np.ix_(y1, x0)] + integ[np.ix_(y0, x0)])
    return torch.from_numpy(total > 0).bool()[None, None]


class FrameMasks:
    """`<kind>_masks.npz` 的按帧读取器（带小容量缓存）。

    Args:
        path: npz 路径
        spec: 口径（`dilate` 在读取时应用）
        cache: 缓存多少帧（`dilate` 后的 bool 图，512²×64 ≈ 16 MB）
    """

    def __init__(self, path: Path, spec: MaskSpec, cache: int = 64) -> None:
        self.path = Path(path)
        self.spec = spec
        self._cache: OrderedDict[tuple[int, int], torch.Tensor] = OrderedDict()
        self._cache_max = int(cache)
        # 常驻一个 NpzFile：每次重新 np.load 都会扫一遍 3000+ 个成员的目录，
        # 单帧要 10 ms 量级（1000 帧验证就是 10 s）。
        from .artifact import (ARTIFACT_FINGERPRINT_KEY, artifact_fingerprint,
                               describe_mismatch, load_artifact_fingerprint)

        self._zip = np.load(self.path)
        # 指纹键不是帧：读取时必须跳过，否则帧数会多 1、按键取帧会错位。
        self.keys = tuple(sorted(
            k for k in self._zip.files if k != ARTIFACT_FINGERPRINT_KEY))
        if not self.keys:
            raise ValueError(f"{self.path} 里没有帧（只有指纹）")
        first = np.asarray(self._zip[self.keys[0]])
        self.height, self.width = int(first.shape[0]), int(first.shape[1])
        stored = load_artifact_fingerprint(self.path)
        if stored is None:
            print(f"      [hint] {self.path.name} 没有指纹（旧文件）；"
                  f"重建数据集可自动带上", flush=True)
        else:
            # 读写两侧共用同一套 params：写侧把 {"kind","size"} 存进指纹，
            # 读侧原来传 None 会让 describe_mismatch 报 params 不一致
            # （新建数据集第一次训练就 SystemExit，评审 2.5）。
            expected = artifact_fingerprint(
                self.path.parent, params=(stored.get("params") or None))
            diff = describe_mismatch(stored, expected)
            if diff:
                raise SystemExit(
                    f"[error] {self.path.name} 与当前数据集不一致：{diff}\n"
                    f"        这是重建数据集后的旧缓存。删除后重跑：\n"
                    f"        rm {self.path} && python scripts/build_dataset.py "
                    f"--from {self.path.parent} --out {self.path.parent} --force")

    def __len__(self) -> int:
        return len(self.keys)

    @classmethod
    def open(cls, data_dir: Path, spec: MaskSpec) -> "FrameMasks | None":
        """口径为 `full` 或数据里没有 mask 时返回 `None`。"""
        if not spec.enabled:
            return None
        path = Path(data_dir) / mask_filename(spec.kind)
        if not path.is_file():
            return None
        return cls(path, spec)

    @classmethod
    def ensure(cls, data_dir: Path, spec: MaskSpec, *,
               size: int = 256) -> "FrameMasks | None":
        """缺 `<kind>_masks.npz` 时**自动生成**，然后返回读取器。"""
        if not spec.enabled:
            return None
        path = Path(data_dir) / mask_filename(spec.kind)
        if not path.is_file():
            if spec.kind == MASK_HEAD:
                build_head_masks(Path(data_dir), size=size, force=False)
            elif spec.kind == MASK_FG:
                build_fg_masks(Path(data_dir), force=False)
            else:
                build_surface_masks(Path(data_dir), size=size, force=False)
        return cls(path, spec)

    def _load(self, index: int) -> torch.Tensor:
        arr = np.asarray(self._zip[self.keys[int(index)]])
        return torch.from_numpy(arr).bool()[None, None]

    def raw(self, index: int) -> torch.Tensor:
        """未外扩的 `[1,1,H,W]` bool。"""
        hit = self._cache.get((int(index), -1))
        if hit is None:
            hit = self._load(index)
            self._remember((int(index), -1), hit)
        return hit

    def mask(self, index: int) -> torch.Tensor:
        """外扩后的 `[1,1,H,W]` bool（CPU）。"""
        key = (int(index), int(self.spec.dilate))
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        out = _dilate(self.raw(index), int(self.spec.dilate))
        self._remember(key, out)
        return out

    def _remember(self, key: tuple[int, int], value: torch.Tensor) -> None:
        self._cache[key] = value
        while len(self._cache) > self._cache_max:
            self._cache.popitem(last=False)

    def stack(self, indices, device=None) -> torch.Tensor:
        """一组帧号的 `[B,1,H,W]` bool，按需搬到 `device`。"""
        idx = [int(i) for i in indices]
        out = torch.cat([self.mask(i) for i in idx], dim=0)
        return out.to(device) if device is not None else out


def _build_masks(data_dir: Path, out: Path, *, kind: str,
                 size: int = 256, force: bool = False,
                 device: str = "cuda", face_keep=None,
                 extra_params: dict | None = None) -> Path:
    """`build_surface_masks` / `build_head_masks` 共用的光栅化循环。"""
    data_dir = Path(data_dir)
    if not (data_dir / "render_inputs.npz").is_file():
        raise FileNotFoundError(f"不是数据集目录（缺 render_inputs.npz）：{data_dir}")
    out = Path(out)
    if out.is_file() and not force:
        return out

    from ..config import load_config
    from ..core.render.faceid import face_id_map
    from ..core.types import Camera
    from ..data.scene import load_scene

    cfg = load_config()
    scene = load_scene(cfg, frames=-1, data_dir=data_dir, device=device)
    faces = scene.faces.to(device)
    keep = None
    if face_keep is not None:
        keep = torch.as_tensor(face_keep, device=device, dtype=torch.bool)
        if int(keep.numel()) != int(faces.shape[0]):
            raise ValueError(
                f"face_keep 长度 {int(keep.numel())} 与网格面数 "
                f"{int(faces.shape[0])} 不一致")
    k = _mask_intrinsics(scene.K, scene.width, scene.height, size)
    w2c = torch.eye(4, device=device)
    w2c[:3, :3] = scene.R
    w2c[:3, 3] = scene.T
    cam = Camera(K=k, w2c=w2c.unsqueeze(0), width=size, height=size).to(device)
    per_frame = scene.K_list is not None and scene.w2c_list is not None
    from ..core.render.rasterizer import make_glctx
    glctx = make_glctx()

    from .artifact import artifact_fingerprint, save_npz

    masks: dict[str, np.ndarray] = {}
    n = int(scene.num_frames)
    label = "head_mask" if kind == MASK_HEAD else "surface_mask"
    for i in range(n):
        verts = scene.frames[i]["mesh"].unsqueeze(0).to(device)
        cam_i = cam
        if per_frame:
            cam_i = Camera(
                K=_mask_intrinsics(scene.K_list[i], scene.width,
                                   scene.height, size).unsqueeze(0),
                w2c=scene.w2c_list[i].unsqueeze(0),
                width=size, height=size).to(device)
        ids = face_id_map(verts, faces, cam_i, glctx, flip_y=False)
        valid = ids >= 0
        if keep is not None:
            valid = valid & keep[ids.clamp_min(0)]
        s = valid.float()[None, None]
        s = torch.nn.functional.interpolate(
            s, size=(scene.height, scene.width), mode="nearest")
        masks[f"{i:05d}"] = (s[0, 0] > 0.5).cpu().numpy()
        if (i + 1) % 500 == 0 or i + 1 == n:
            print(f"  {label} {i + 1}/{n}", flush=True)
    params = {"kind": kind, "size": int(size)}
    if extra_params:
        params.update(extra_params)
    # 指纹含生成参数（size / ring）：改了参数就不能复用旧 mask。
    save_npz(out, masks, fingerprint=artifact_fingerprint(
        data_dir, params=params))
    return out


def _mask_intrinsics(K: torch.Tensor, width: int, height: int,
                     size: int) -> torch.Tensor:
    """把原图内参缩放到 `size×size` 的光栅缓冲。

    光栅缓冲固定是方图；非方图（如 NeRSemble 550×802）必须 x/y 分别按
    宽高缩放，否则垂直视场会被压弯，head/surface mask 就会错位。
    """
    k = K.clone()
    k[0, :] *= float(size) / float(width)
    k[1, :] *= float(size) / float(height)
    return k


def build_surface_masks(data_dir: Path, *, size: int = 256,
                        force: bool = False, device: str = "cuda") -> Path:
    """生成 `datasets/<对象>/surface_masks.npz`（每帧 FLAME 可见表面）。

    用半分辨率光栅化再最近邻上采样：全分辨率的逐帧面 id 太贵，而 mask 只需要
    "大致覆盖"，外扩半径本来就是策略参数，这点误差远小于 `dilate`。
    """
    data_dir = Path(data_dir)
    return _build_masks(data_dir, data_dir / SURFACE_MASKS_FILE, kind=MASK_SURFACE,
                        size=size, force=force, device=device)


def build_head_masks(data_dir: Path, *, ring: int | None = None,
                     size: int = 256, force: bool = False,
                     device: str = "cuda") -> Path:
    """生成 `datasets/<对象>/head_masks.npz`（FLAME 头部，颈部环以上）。

    环编号来自 `dataset.masks.head_ring`（默认 5）；不切拓扑、不改 UV/牙齿。
    """
    data_dir = Path(data_dir)
    from ..config import load_config
    cfg = load_config()
    if ring is None:
        ring = head_ring(cfg)
    ring = int(ring)
    if not (data_dir / "render_inputs.npz").is_file():
        raise FileNotFoundError(f"不是数据集目录（缺 render_inputs.npz）：{data_dir}")
    out = data_dir / HEAD_MASKS_FILE
    if out.is_file() and not force:
        return out
    from .flame_head import head_face_mask
    flame_dir = Path(str(cfg.get("paths.flame_dir")))
    face_keep = head_face_mask(flame_dir, ring)
    return _build_masks(data_dir, out, kind=MASK_HEAD, size=size, force=force,
                        device=device, face_keep=face_keep,
                        extra_params={"ring": ring})


def build_fg_masks(data_dir: Path, *, force: bool = False) -> Path:
    """从 GT 图像的 alpha 生成 `fg_masks.npz`（`mask.kind=fg`）。

    这条口径不经过 FLAME/RDF 几何：它忠实于数据集自己的前景 alpha。
    NeRSemble 的 `fg_mask`（经 dataset 的 RGBA alpha 保存）就是唯一来源。
    """
    data_dir = Path(data_dir)
    if not (data_dir / "render_inputs.npz").is_file():
        raise FileNotFoundError(f"不是数据集目录（缺 render_inputs.npz）：{data_dir}")
    out = data_dir / FG_MASKS_FILE
    if out.is_file() and not force:
        return out
    from PIL import Image

    from .artifact import artifact_fingerprint, save_npz
    from .rgba import FG_ALPHA

    with np.load(data_dir / "render_inputs.npz", allow_pickle=True) as d:
        names = ([str(n) for n in d["names"]] if "names" in d.files
                 else [f"{i:05d}" for i in range(int(d["mesh"].shape[0]))])
    masks: dict[str, np.ndarray] = {}
    for i, name in enumerate(names):
        stem = name[:-4] if name.lower().endswith(".png") else name
        path = data_dir / "images" / f"{stem}.png"
        with Image.open(path) as im:
            if "A" not in im.getbands():
                raise ValueError(f"fg mask 需要图像带 alpha：{path}")
            alpha = np.asarray(im.getchannel("A"))
        masks[f"{i:05d}"] = alpha > int(round(float(FG_ALPHA) * 255.0))
    save_npz(out, masks, fingerprint=artifact_fingerprint(
        data_dir, params={"kind": MASK_FG, "threshold": float(FG_ALPHA)}))
    print(f"  fg_mask {len(masks)}/{len(names)}", flush=True)
    return out


def write_mask_record(model_dir: Path, spec: MaskSpec, *,
                      dataset: str | None = None) -> Path:
    """把 mask 口径写进模型目录（评估脚本据此复现同一把尺子）。"""
    import json

    model_dir = Path(model_dir)
    path = model_dir / MASK_RECORD_FILE
    payload = {"version": 1, **spec.to_dict()}
    if dataset is not None:
        payload["dataset"] = str(dataset)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    return path


def read_mask_record(model_dir: Path) -> MaskSpec | None:
    """读模型目录里的 mask 口径；没有记录返回 `None`（老模型）。"""
    import json

    path = Path(model_dir) / MASK_RECORD_FILE
    if not path.is_file():
        return None
    try:
        return MaskSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return None
