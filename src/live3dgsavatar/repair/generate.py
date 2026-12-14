#!/usr/bin/env python
"""一次性生成修复图：按固定 yaw 渲染当前模型 -> SyncFix -> unsharp -> 输出目录。

按固定间隔（如 5°）逐个视角渲染、修复，供加密管线做**初始化**监督。
视角是"头转"（`tracking.pose_drive`），不是绕头心转相机。

产物（syncfix_label 需要的 defects 目录结构）::

    <out>/views/yaw+45_pitch+0_roll+0_frame02104.png   # 待修复的渲染图
    <out>/refs/*.png                                    # 身份参考图（真实帧）
    <out>/selected.json                                 # 本次视角清单
    <out>/syncfix/*.png                                 # SyncFix 输出
    --out-dir/*.png                                     # unsharp 后的最终标签

2026-12-13 收进内核（原 `scripts/make_repairs.py`）：入口是 `main(argv)`，
由 `avatar/repair.py` 在进程内调用；`python -m live3dgsavatar.repair.generate`
仍可单独调试。
"""


from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

#: 仓库根（`syncfix_label.py` 等外部脚本与默认配置路径用）。
REPO_ROOT = Path(__file__).resolve().parents[3]


def parse_args(argv=None, cfg=None):
    """命令行只留"跑哪个对象/哪一版/输出到哪"；调参项全部走 config。

    `cfg` 由调用方（`avatar/repair.py` 的 `ensure_repairs`）传入时，必须已经合并过
    阶段模板与实例覆盖（例如 `repair.mask: matte`）；不传才自己 load+apply。
    """
    p = argparse.ArgumentParser(description="按固定头姿渲染 + SyncFix 生成修复图")
    p.add_argument("--subject", default=None)
    p.add_argument("--work-name", default=None,
                   help="要渲染的模型版本名（models/<subject>/<work-name>）")
    p.add_argument("--model", type=Path, default=None,
                   help="直接给 model.ply；给定时忽略 --work-name")
    p.add_argument("--dataset", default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="只打印角度与标签，不渲染/不修复")
    p.add_argument("--ensure", action="store_true",
                   help="先判断修复图是否已是最新：是最新就直接退出（0），"
                        "否则继续生成。配合 --auto 用，入口脚本只需调一次")
    p.add_argument("--auto", action="store_true",
                   help="按训练段分位数自动排角度（推荐）；给了就忽略 --yaws/--pitches")
    p.add_argument("--yaws", default="",
                   help="逗号分隔的相对 yaw（度），如 45,-45；只做 pitch 时给 0")
    p.add_argument("--pitches", default="0",
                   help="逗号分隔的相对 pitch（度），如 -30,...,30；与 yaws 做叉积")
    p.add_argument("--base-frame", default="auto",
                   help="基帧：auto=训练段里头姿正 + 表情中性最好的帧；first="
                        "训练段第一帧；或直接给帧号")
    p.add_argument("--base-expression-weight", type=float, default=None,
                   help="auto 选帧时表情项的权重（0=只看头姿；默认取 "
                        "train.pipeline.repair.base_expression_weight）")
    p.add_argument("--refs", type=Path, default=None,
                   help="参考图目录（真实帧）；缺省用 datasets/<obj>/repair/refs")
    p.add_argument("--out", type=Path, required=True,
                   help="中间目录（views/ refs/ selected.json syncfix/）")
    p.add_argument("--repair-root", type=Path, default=None,
                   help="同时恢复数据集的 repair/ 结构：views/ refs/ masks/ repairs/ + manifest")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="最终修复图目录（unsharp 后）；缺省 <out>/final")
    args = p.parse_args(argv)

    from live3dgsavatar.config import load_config
    from live3dgsavatar.pipeline.stages import apply_stage

    # 走同一套配置合并：阶段模板 → cfg，于是 `configs/local.yaml` 也能覆盖。
    # ⚠️ 别再读旧配方（`train_avatar.yaml` 等已删），静默回退会让这里全部吃默认值
    # （mask=key、refs_auto=2、无比例判据）。
    if cfg is None:
        cfg = load_config()
        try:
            apply_stage(cfg, "repair")
        except SystemExit as exc:                 # 模板缺失时不应阻断修复图
            print(f"[warn] 读不到 repair 阶段模板：{exc}", file=sys.stderr)
    rcfg: dict = cfg.get("train.pipeline.repair", {}) or {}
    sxf = cfg.get("syncfix", {}) or {}
    # 调参项：config 为唯一来源（脚本不再挂这些命令）
    args.auto_quantile = float(rcfg.get("auto_quantile", 90.0))
    args.auto_extrapolate = float(rcfg.get("auto_extrapolate", 60.0))
    args.auto_yaw_only = bool(rcfg.get("yaw_only", True))
    args.angle_step = float(rcfg.get("step", 5.0))
    args.min_yaw = float(rcfg.get("min_yaw", 0.0))
    args.view_bg = float(rcfg.get("view_bg", 0.8))
    args.refs_auto = int(rcfg.get("refs_auto", 2))
    args.max_hole_px = int(rcfg.get("max_hole_px", 0))          # 0 = 关（用比例）
    args.max_invented_px = int(rcfg.get("max_invented_px", 0))
    args.max_hole_ratio = float(rcfg.get("max_hole_ratio", 0.02))
    args.max_invented_ratio = float(rcfg.get("max_invented_ratio", 0.03))
    args.retry = max(0, int(rcfg.get("retry", 1)))
    args.seed = int(rcfg.get("seed", 42))
    args.edge_key_tol = int(rcfg.get("edge_key_tol", 16))
    args.invented_dilate = int(rcfg.get("invented_dilate", 8))
    args.max_head_black = float(rcfg.get("max_head_black", 0.0))  # 旧比例判据，默认关
    args.repair_version = int(rcfg.get("version", 0))
    args.min_coverage = float(rcfg.get("min_coverage", 0.65))
    args.mask_mode = str(rcfg.get("mask", "key"))
    args.key_threshold = int(rcfg.get("key_threshold", 18))
    args.no_inpaint = not bool(rcfg.get("inpaint", True))
    args.syncfix_batch = int(rcfg.get("syncfix_batch", 4))
    args.ref_size = max(int(rcfg.get("ref_size", 3)),
                        max(3, int(rcfg.get("refs_auto", 3))))
    args.sharpen = float(rcfg.get("sharpen", 0.35))
    from live3dgsavatar.config import repo_root

    def _syncfix_path(key: str, default: str) -> Path:
        raw = Path(str(sxf.get(key, default) or default)).expanduser()
        return raw if raw.is_absolute() else repo_root() / raw

    # SyncFix 以 fork 的 submodule 形式放在仓库内；权重不进 git（见 .gitignore）
    args.syncfix_repo = _syncfix_path("repo", "submodules/SyncFix")
    args.syncfix_python = str(sxf.get("python", "syncfix"))
    args.syncfix_model = _syncfix_path("model", "submodules/SyncFix/models/paper")
    # 把**已合并配方**的 cfg 交给 main：再 `load_config()` 一次会丢掉
    # `train.pipeline.repair.*`，`--ensure` 就会误判成"版本过期"。
    args._merged_cfg = cfg
    return args


def _supervised_end(total: int, cfg) -> int:
    """参与训练的最后一帧（不含）。修复图只应参考**训练用到的帧**。

    切分口径唯一来源是 `data.sources.supervised_end`（`ManifestSource`
    与修复图缓存的基帧判定共用），这里只负责从 cfg 取参数。
    """
    from live3dgsavatar.data.sources import supervised_end

    return supervised_end(
        total,
        split_mode=str(cfg.get("train.pipeline.split.mode", "all")),
        test_ratio=float(cfg.get("train.pipeline.test_ratio", 0.3)))


def _auto_angles(data_dir, train_end: int, step: float = 5.0,
                 max_yaw: float = 90.0, max_pitch: float = 45.0,
                 quantile: float = 90.0, extrapolate: float = 45.0,
                 min_yaw: float = 0.0):
    """按训练段四个方向的分位数（默认 p90）往外排修复角度。

    修复图最初是补**数据里没有**的角度，所以默认从 p90 往外走。
    但实际观察发现：模型在 p50 附近就开始出瑕疵，修复图在 6:2 里起的是
    "锚定+修轮廓"的作用——想让修复图覆盖到 p50，就把 quantile 调低。
    """
    import numpy as _np

    from live3dgsavatar.data.pose import head_pitch, head_yaw

    with np.load(Path(data_dir) / "render_inputs.npz", allow_pickle=True) as d:
        w = np.asarray(d["blend_weight"][:max(1, int(train_end))], dtype=np.float32)
    yaw = head_yaw(w)
    pitch = head_pitch(w)

    def _side(values, positive: bool, top: float) -> list[float]:
        v = values if positive else -values
        v = v[v > 0]
        pct = float(_np.percentile(v, quantile)) if v.size else 0.0
        start = float(_np.ceil(pct / step) * step)
        # 只外推到 p90 + extrapolate：再往外 base 纯属瞎猜，修复图只会教坏模型
        stop = min(float(top), pct + float(extrapolate))
        return [float(s) for s in _np.arange(start, stop + 1e-6, step)]

    yaw_pos = _side(yaw, True, max_yaw)
    yaw_neg = [-v for v in _side(yaw, False, max_yaw)]
    pitch_pos = _side(pitch, True, max_pitch)
    pitch_neg = [-v for v in _side(pitch, False, max_pitch)]
    if min_yaw > 0:
        # 分位数在单侧分布高度偏斜时不稳定：正侧 90% 的帧都挤在 0–8°，
        # p90 会让修复图从 10° 就开始，白花 SyncFix 的成本。
        yaw_pos = [a for a in yaw_pos if a >= float(min_yaw)]
        yaw_neg = [a for a in yaw_neg if abs(a) >= float(min_yaw)]
    return yaw_pos + yaw_neg, pitch_pos + pitch_neg


def _pick_ref_frames(yaw_signed: np.ndarray, train_end: int, base_idx: int,
                     count: int) -> list[int]:
    """在**训练集 yaw 区间**内挑 `count` 张参考帧。

    中（基帧）由调用方单独加入；这里负责：
      - 左/右：训练集 yaw 的最小值、最大值各一张；
      - 若还需要更多（ref 总数 > 3），在 [min, max] 上按等分点补：
        4 张 → 1 个中点，5 张 → 2 个三等分点，依此类推。

    ⚠️ 所有候选帧都只取 `[:train_end]`（训练用到的帧）。全量训练时就是
    全部帧；`split.mode: tail` 时才排除末尾留出段。
    """
    yaw = np.asarray(yaw_signed, dtype=np.float64)[:int(train_end)]
    if yaw.size == 0 or count <= 0:
        return []
    lo, hi = float(yaw.min()), float(yaw.max())
    targets: list[float] = [lo, hi]
    extra = int(count) - 2
    if extra > 0:
        if hi > lo:
            targets += [lo + (hi - lo) * i / (extra + 1)
                        for i in range(1, extra + 1)]
        else:
            targets += [lo] * extra
    picked: list[int] = []
    for target in targets:
        cand = np.abs(yaw - float(target))
        for idx in np.argsort(cand)[:16]:
            idx = int(idx)
            if idx == base_idx or idx in picked:
                continue
            picked.append(idx)
            break
        if len(picked) >= int(count):
            break
    return picked


def _head_hole_px(out: Path, label: str, matte_path: Path,
                  y_ratio: float = 0.6) -> tuple[int, float]:
    """FLAME 可见头部区里"最大的一块没被 mask 覆盖"的像素数 + 占比。"""
    from PIL import Image
    from scipy import ndimage

    surf_path = out / "flame_surface" / f"{label}.png"
    if not surf_path.is_file():
        return 0, 0.0
    surf = np.asarray(Image.open(surf_path)) > 127
    head = surf.copy()
    head[int(y_ratio * head.shape[0]):, :] = False
    if not bool(head.any()):
        return 0, 0.0
    im = np.asarray(Image.open(matte_path).convert("RGBA"))
    miss = head & ~(im[..., 3] > 127)
    if not bool(miss.any()):
        return 0, 0.0
    lab, n = ndimage.label(miss)
    biggest = int(ndimage.sum(miss, lab, range(1, n + 1)).max()) if n else 0
    return biggest, float(miss.sum()) / float(head.sum())


def _key_rgba(src_dir: Path, dst_dir: Path, *, threshold: int = 18) -> int:
    """按背景色键控出 alpha，不跑 BiRefNet。

    背景是我们自己渲染的灰底，SyncFix 基本会保留它，所以用"与背景色的
    最大通道差"就能把人物抠出来；极端角度下比人像 matting 稳得多。
    不做 10px 边缘带/内缩：那是针对特定 SyncFix 版本的经验技巧，换对象
    或换模型容易把发丝/颈部一起削掉。
    """
    from PIL import Image
    from scipy import ndimage

    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src_dir.glob("*.png")):
        rgb = np.asarray(Image.open(p).convert("RGB"))
        # 背景色取四条边的中位数，抵消 SyncFix 的整体色调偏移
        border = np.concatenate([
            rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]])
        bg = np.median(border, axis=0)
        fg = np.abs(rgb.astype(np.int16) - bg).max(axis=-1) > int(threshold)
        fg = ndimage.binary_fill_holes(fg)
        lab, k = ndimage.label(fg)
        if k > 1:
            sizes = ndimage.sum(fg, lab, range(1, k + 1))
            fg = lab == (int(np.argmax(sizes)) + 1)
        fg = ndimage.binary_closing(fg, iterations=1)
        fg = ndimage.binary_fill_holes(fg)
        # 边界像素用最近的内部颜色替换，去掉残留的背景染色。
        # 不做边缘带/内缩：只保留这一道颜色替换，不动 alpha 轮廓。
        rgb_out = rgb.copy()
        interior = ndimage.binary_erosion(fg, iterations=2)
        if bool(interior.any()):
            idx = ndimage.distance_transform_edt(
                ~interior, return_distances=False, return_indices=True)
            rim = fg & ~interior
            rgb_out[rim] = rgb[idx[0], idx[1]][rim]
        alpha = (fg.astype(np.uint8) * 255)
        out = np.dstack([rgb_out, alpha])
        out[alpha == 0, :3] = 0
        Image.fromarray(out).save(dst_dir / p.name)
        n += 1
    return n


def _surface_rgba(src_dir: Path, dst_dir: Path, out: Path) -> int:
    """不跑 matte：alpha = FLAME 可见表面 ∩ base 渲染 alpha，RGB 原样保留。

    这是 `mask: none/surface` 的可选路径；默认 `key` 仍走背景色键控。
    训练侧还会再与头转后的 FLAME 表面相交，所以肩部/远处背景不会进监督。
    """
    from PIL import Image

    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src_dir.glob("*.png")):
        rgb = np.asarray(Image.open(p).convert("RGB"), np.uint8)
        surf_path = out / "flame_surface" / f"{p.stem}.png"
        ra_path = out / "render_alpha" / f"{p.stem}.png"
        if surf_path.is_file():
            valid = np.asarray(Image.open(surf_path)) > 127
        else:
            valid = np.ones(rgb.shape[:2], bool)
        # 只用 base 实际画过的区域作为"颜色有效区"：SyncFix 在灰底上没补到的
        # 颈部/背景虽然落在 FLAME 表面内，但 RGB 仍是灰底，不能拿来训练。
        # 这不是 matte（不按颜色抠图），只是 base 渲染 alpha 与表面的交。
        if ra_path.is_file():
            valid &= np.asarray(Image.open(ra_path)) > 127
        alpha = valid.astype(np.uint8) * 255
        Image.fromarray(np.dstack([rgb, alpha])).save(dst_dir / p.name)
        n += 1
    return n


def _render_rgba(src_dir: Path, dst_dir: Path, out: Path,
                 *, view_bg: float = 0.8, edge_key_tol: int = 16) -> int:
    """`mask: render`：软 alpha + **去背景混色**（un-composite），不做 matte。

    修复图边缘的灰边来自合成：渲染在轮廓处是半覆盖像素（`I = a·F + (1-a)·bg`），
    SyncFix 又把灰底原样画回来；如果只按 127 阈值切成硬 alpha，这些灰就留在
    前景里被当成"真实颜色"学进模型。这里用渲染的**连续 alpha** 反解前景：

        F = (I − (1−a)·bg) / max(a, ε)

    bg 用 SyncFix 输出里 `a≈0` 的像素中位数估计（它可能把灰底重画成略不同的灰）。
    只影响半透明边缘；内部（a≈1）颜色不动。这样既不需要 matte（不会啃衣领），
    也不需要在 SyncFix 里加 alpha 通道。
    """
    from PIL import Image

    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    eps = 1e-3
    for p in sorted(src_dir.glob("*.png")):
        rgb = np.asarray(Image.open(p).convert("RGB"), np.float32)
        ra_path = out / "render_alpha" / f"{p.stem}.png"
        if ra_path.is_file():
            a = np.asarray(Image.open(ra_path), np.float32) / 255.0
        else:                                   # 没有渲染 alpha 时不裁（交给训练侧 mask）
            a = np.ones(rgb.shape[:2], np.float32)
        a = np.clip(a, 0.0, 1.0)

        # 用背景像素估计 SyncFix 实际用的底灰（逐通道，抵消色调漂移）
        bg_px = rgb[a < 0.02]
        if bg_px.size:
            bg = np.median(bg_px, axis=0)
        else:
            bg = np.full(3, float(view_bg) * 255.0, np.float32)

        # 边缘 2px 内、颜色≈背景的像素判为背景：SyncFix 不知道 alpha，轮廓处
        # 常把灰底原样画回来；只按几何 alpha 保留会形成灰色描边（被模型学进去）。
        # 只在边缘带里做，不动内部（白衣领等内部像素不受影响）。
        from scipy import ndimage

        fg = a > 0.5
        if int(edge_key_tol) > 0 and bool(fg.any()):
            edge = fg & ndimage.binary_dilation(~fg, iterations=2)
            dist_bg = np.abs(rgb - bg[None, None, :]).max(axis=-1)
            remove = edge & (dist_bg < float(edge_key_tol))
            a = np.where(remove, 0.0, a)

        safe = np.maximum(a, eps)[..., None]
        fg = (rgb - (1.0 - a)[..., None] * bg[None, None, :]) / safe
        fg = np.clip(fg, 0, 255)
        # 极低覆盖像素不要残留颜色（alpha≈0 的地方训练不监督）
        fg[a < 0.02] = 0
        out_arr = np.dstack([fg, a * 255.0]).round().astype(np.uint8)
        Image.fromarray(out_arr).save(dst_dir / p.name)
        n += 1
    return n


def _invented_px(out: Path, label: str, matte_path: Path,
                 dilate: int = 8) -> tuple[int, float]:
    """修复图在"渲染轮廓之外"凭空造出的像素数（SyncFix 幻觉检测）。

    极端角度下 SyncFix 会补出不存在的结构（biden +70 起的"第二只耳朵"）。
    渲染里根本没有的东西，修复图却实心画了出来——这就是幻觉。
    """
    from PIL import Image
    from scipy import ndimage

    ap = out / "render_alpha" / f"{label}.png"
    if not ap.is_file():
        return 0
    ref = np.asarray(Image.open(ap)) > 127
    ref = ndimage.binary_dilation(ref, iterations=int(dilate))
    m = np.asarray(Image.open(matte_path).convert("RGBA"))[..., 3] > 127
    invented = int((m & ~ref).sum())
    # 分母用渲染 alpha 面积（不是整图）：跨分辨率时比例才稳定。
    ra_path = out / "render_alpha" / f"{label}.png"
    denom = (int((np.asarray(Image.open(ra_path)) > 127).sum())
             if ra_path.is_file() else int(m.size))
    return invented, float(invented) / float(max(denom, 1))


def _head_black_fraction(out: Path, label: str, matte_path: Path,
                         y_ratio: float = 0.6) -> float:
    """该视角在 FLAME 可见头部区里"有轮廓但没内容"的比例。

    `matte` 是 BiRefNet 在修复图上的结果；纯黑像素会被它判成背景，所以
    修复图没补出内容的地方就表现为"FLAME 该有、mask 没有、RGB 全黑"。
    """
    from PIL import Image

    surf_path = out / "flame_surface" / f"{label}.png"
    if not surf_path.is_file():
        return 0.0
    surf = np.asarray(Image.open(surf_path)) > 127
    head = surf.copy()
    head[int(y_ratio * head.shape[0]):, :] = False
    if not bool(head.any()):
        return 0.0
    im = np.asarray(Image.open(matte_path).convert("RGBA"))
    black = (im[..., :3].max(axis=-1) <= 12) & ~(im[..., 3] > 127)
    return float((black & head).sum()) / float(head.sum())


def _fill_dark_holes(rgb: np.ndarray, alpha: np.ndarray,
                     thresh: int = 12, radius: int = 4) -> np.ndarray:
    """把 mask 内的纯黑块用周围颜色补上。

    SyncFix 在极端视角会把某些区域留成纯黑（大角度后脑/发顶常见），BiRefNet
    又把它判成前景，最终表现为"修复图上有个黑洞"。直接抠掉会在头上打洞，
    所以按周围颜色修补更稳。
    """
    import cv2

    m = np.asarray(alpha) > 127
    dark = m & (np.asarray(rgb).max(axis=-1) <= int(thresh))
    if not bool(dark.any()):
        return np.asarray(rgb, np.uint8).copy()
    return cv2.inpaint(np.ascontiguousarray(np.asarray(rgb, np.uint8)),
                       dark.astype(np.uint8), int(radius), cv2.INPAINT_TELEA)


def _clean_alpha(alpha: np.ndarray) -> np.ndarray:
    """清理抠图：只保留最大连通域、填内洞、闭运算补 1–2 px 缺口。

    BiRefNet 在头转视角上偶尔会漏判一小块（脖子侧、发梢），直接用会污染
    修复图的 mask，进而污染训练。
    """
    from scipy import ndimage

    if alpha.ndim != 2:
        return alpha
    m = alpha > 127
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (int(np.argmax(sizes)) + 1)
    m = ndimage.binary_fill_holes(m)
    m = ndimage.binary_closing(m, iterations=1)
    m = ndimage.binary_fill_holes(m)
    # 拓扑按二值清理，但**边缘保留原始软值**：硬切会重新引入灰边。
    out = np.zeros_like(alpha)
    out[m] = alpha[m]
    return out



def _ordered_refs(refs_dir: Path, work: Path, *, limit: int = 4) -> Path:
    """把参考图复制成**有序**名字（`00_base…`、`01_…`）。

    SyncFix 侧按字典序取前 `ref_size` 张；原来的 `auto_*`/`base_*` 混排会让
    用户丢进来的真实参考图把 base 身份锚点挤掉。这里统一重命名，base 永远第一。
    """
    import shutil as _shutil

    dst = work / "refs_ordered"
    if dst.is_dir():
        _shutil.rmtree(dst)
    dst.mkdir(parents=True)
    files = sorted(refs_dir.glob("*.png"))
    base = [f for f in files if f.stem.startswith("base_")]
    others = [f for f in files if f not in base]
    picked = (base + others)[:max(1, int(limit))]
    for i, f in enumerate(picked):
        _shutil.copyfile(f, dst / f"{i:02d}_{f.stem}.png")
    return dst


def _run_syncfix(work: Path, n_views: int, args) -> None:
    """一次 SyncFix forward（一个侧/一次重试），模型只加载一次。"""
    import subprocess

    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "syncfix_label.py"),
           "--defects", str(work), "--out", str(work / "fix"),
           "--repo", str(args.syncfix_repo),
           "--python", str(args.syncfix_python),
           "--model", str(args.syncfix_model),
           "--ref-size", str(sum(1 for _ in (work / "refs").glob("*.png"))),
           "--n-per-pass", str(min(4, max(1, int(n_views)))),
           "--seed", str(int(args.seed))]
    subprocess.run(cmd, check=True)


def _apply_mask(src_dir: Path, dst_dir: Path, out: Path, args) -> None:
    """把 SyncFix 输出变成训练用 RGBA（`mask` 决定 alpha 口径）。"""
    import subprocess

    if args.mask_mode in ("none", "surface"):
        _surface_rgba(src_dir, dst_dir, out)
    elif args.mask_mode == "render":
        _render_rgba(src_dir, dst_dir, out, view_bg=args.view_bg,
                     edge_key_tol=args.edge_key_tol)
    elif args.mask_mode == "key":
        _key_rgba(src_dir, dst_dir, threshold=args.key_threshold)
    else:
        subprocess.run([
            sys.executable, "-m", "live3dgsavatar.commands.matte",
            "--input", str(src_dir), "--out", str(dst_dir), "--force",
        ], check=True)
        if args.mask_mode == "auto":
            key_dir = dst_dir.parent / "matte_key"
            _key_rgba(src_dir, key_dir, threshold=args.key_threshold)
            from PIL import Image

            for kp in key_dir.glob("*.png"):
                bp = dst_dir / kp.name
                if not bp.is_file():
                    import shutil as _shutil
                    _shutil.copyfile(kp, bp)
                    continue
                # `np.asarray(PIL)` 在部分 Pillow 版本里是只读视图，下面要改 alpha
                b = np.array(Image.open(bp).convert("RGBA"), copy=True)
                k2 = np.array(Image.open(kp).convert("RGBA"), copy=True)
                b[..., 3] = np.maximum(b[..., 3], k2[..., 3])
                Image.fromarray(b).save(bp)


def _accept(label: str, matte_dir: Path, out: Path, args) -> tuple[bool, str, dict]:
    """判定一张修复图是否可用；返回 `(ok, 原因, 指标)`。

    比例判据是主判据（跨分辨率自洽），绝对像素只作兜底（0 = 关）。
    `mask: render/surface/none` 下 alpha 来自几何，"破洞/幻觉"判据不适用。
    """
    if args.mask_mode in ("none", "surface", "render"):
        return True, "", {"mask": args.mask_mode}
    src = matte_dir / f"{label}.png"
    biggest, frac = _head_hole_px(out, label, src)
    invented, invented_frac = _invented_px(out, label, src,
                                           dilate=args.invented_dilate)
    metrics = {"hole_px": biggest, "hole_ratio": round(frac, 4),
               "invented_px": invented,
               "invented_ratio": round(invented_frac, 4)}
    hole_bad = ((args.max_hole_px > 0 and biggest > int(args.max_hole_px))
                or (args.max_hole_ratio > 0 and frac > float(args.max_hole_ratio)))
    invented_bad = ((args.max_invented_px > 0 and invented > int(args.max_invented_px))
                    or (args.max_invented_ratio > 0
                        and invented_frac > float(args.max_invented_ratio)))
    if hole_bad:
        return False, (f"破洞 {biggest}px（{frac:.1%}）> 阈值"), metrics
    if invented_bad:
        return False, (f"幻觉 {invented}px（{invented_frac:.1%}）> 阈值"), metrics
    return True, "", metrics


def main(argv=None, cfg=None) -> int:
    args = parse_args(argv, cfg)
    import torch
    from PIL import Image

    from live3dgsavatar.config import load_config, resolve_model_ply
    from live3dgsavatar.core.avatar import AvatarConfig
    from live3dgsavatar.core.camera import orbit_w2c_matrix, rotation_y
    from live3dgsavatar.core.io import load_ply
    from live3dgsavatar.core.render import SimpleRasterizer, render_frame
    from live3dgsavatar.core.types import Camera, Mesh
    from live3dgsavatar.data.datasets import resolve_dataset_dir
    from live3dgsavatar.data.pose import (expression_strength, frontal_index,
                                          head_pitch, head_yaw,
                                          rot6d_to_matrix)
    from live3dgsavatar.data.scene import load_scene

    cfg = getattr(args, "_merged_cfg", None) or load_config()
    subject = args.subject or str(cfg.get("subject") or "")
    if not subject:
        raise SystemExit("[error] 需要 --subject 或配置里的 subject")
    cfg.set("subject", subject)
    work = args.work_name or str(cfg.get("work_name") or "")
    if work:
        cfg.set("work_name", work)
    data_dir = resolve_dataset_dir(cfg, args.dataset or subject)
    ply = args.model.expanduser() if args.model is not None else resolve_model_ply(cfg)
    if not Path(ply).is_file():
        raise SystemExit(f"[error] 找不到模型：{ply}")

    if args.ensure:
        # 新鲜度判定从 shell 搬进 src（data/repair_cache）：基帧/算法版本/
        # base mtime 三项都在一处，且有单测。
        from live3dgsavatar.data.repair_cache import manifest_of, stale_reason

        if args.repair_root is None:
            raise SystemExit("[error] --ensure 需要 --repair-root")
        reason = stale_reason(manifest_of(args.repair_root),
                              repair_root=args.repair_root,
                              data_dir=data_dir, cfg=cfg, base_ply=Path(ply))
        if reason is None:
            print(f"  修复图   : 已是最新（{args.repair_root}），跳过生成")
            return 0
        print(f"  修复图   : 需要重建 —— {reason}")

    # 角度在读到数据后再确定（--auto 需要训练段的 p90）

    with np.load(data_dir / "render_inputs.npz", allow_pickle=True) as d:
        meshes = torch.from_numpy(d["mesh"].copy()).float()
        weights = torch.from_numpy(d["blend_weight"].copy()).float()
    total = int(meshes.shape[0])

    yaw_all = head_yaw(weights.numpy())
    pitch_all = head_pitch(weights.numpy())
    train_end = _supervised_end(total, cfg)
    expr_w = (float(args.base_expression_weight)
              if args.base_expression_weight is not None
              else float((cfg.get("train.pipeline.repair", {}) or {}).get(
                  "base_expression_weight", 1.0)))
    mode = str(args.base_frame).lower()
    if mode == "auto":
        # 不能只看 yaw：正脸帧里眯眼/张嘴很常见，选到了就把表情带进修复图。
        base_idx = frontal_index(weights.numpy(), train_end,
                                 expression_weight=expr_w)
    elif mode == "first":
        base_idx = 0
    else:
        base_idx = int(args.base_frame)
    expr = expression_strength(weights.numpy())[base_idx]
    print(f"  数据集 : {data_dir}（{total} 帧，训练段 {train_end}）")
    print(f"  模型   : {ply}")
    print(f"  基帧   : {base_idx:05d}"
          f"（yaw {yaw_all[base_idx]:+.1f}°, pitch {pitch_all[base_idx]:+.1f}°, "
          f"表情强度 {expr:.2f}）")
    if args.auto:
        yaws, pitches = _auto_angles(
            data_dir, train_end, step=float(args.angle_step),
            quantile=float(args.auto_quantile),
            extrapolate=float(args.auto_extrapolate),
            min_yaw=float(args.min_yaw))
        if args.auto_yaw_only:
            pitches = []
        print(f"  角度   : auto  yaw {yaws}  pitch {pitches}")
    else:
        yaws = [float(v) for v in str(args.yaws).split(",") if str(v).strip()]
        pitches = [float(v) for v in str(args.pitches).split(",")
                   if str(v).strip()]
    if not yaws:
        raise SystemExit("[error] --yaws 为空")

    # 只做"十字"：yaw 扇 + pitch 扇，而不是 yaw×pitch 全网格
    # （全网格会让 22×12 张里大部分是重复的斜向角，SyncFix 成本翻倍）。
    views = [(y, 0.0) for y in yaws]
    views += [(0.0, p) for p in pitches if abs(p) > 1e-9]
    labels = [f"yaw{yaw:+.0f}_pitch{pitch:+.0f}_roll+0_frame{base_idx:05d}"
              for yaw, pitch in views]
    if args.dry_run:
        # dry-run 只回答"会生成哪些角度"：不加载模型、不需要 GPU。
        for label in labels:
            print(f"  [dry-run] {label}")
        print(f"  [dry-run] 共 {len(labels)} 个视角；"
              f"参考图目标 ≥{max(3, int(args.refs_auto))} 张")
        return 0

    device = "cuda"
    if not torch.cuda.is_available():
        raise SystemExit("[error] 需要 GPU（nvdiffrast）")
    scene = load_scene(cfg, frames=1, data_dir=data_dir)
    avatar = load_ply(Path(ply),
                      config=AvatarConfig.from_yaml(Path(ply).parent / "config.yaml"),
                      device=device)
    rasterizer = SimpleRasterizer()

    # 头转（pose 驱动）：语义与 GT 一致；没有 RDF 跟踪结果时退回相机绕转
    cam_fixed = Camera.from_intrinsics_extrinsics(
        K=scene.K, R=scene.R, T=scene.T,
        width=scene.width, height=scene.height).to(device)
    try:
        from live3dgsavatar.tracking.pose_drive import PoseDriver
        driver = PoseDriver(data_dir, device=device)
        print("  视角   : FLAME 头姿驱动（头转、胸不动）")
    except Exception as exc:
        driver = None
        print(f"  视角   : 相机绕转（pose 驱动不可用：{exc}）")

    w2c = torch.eye(4, dtype=torch.float32)
    w2c[:3, :3] = torch.as_tensor(scene.R).detach().cpu()
    w2c[:3, 3] = torch.as_tensor(scene.T).detach().cpu()
    base_verts = meshes[base_idx:base_idx + 1].to(device)
    weight0 = weights[base_idx:base_idx + 1].to(device)
    center = base_verts[0].mean(dim=0).detach().cpu()
    head_R = torch.from_numpy(
        rot6d_to_matrix(weights[base_idx:base_idx + 1, 100:106].numpy())[0]).float()

    out = args.out
    views_dir = out / "views"
    alpha_dir = out / "render_alpha"
    refs_dir = out / "refs"
    if not args.dry_run:
        views_dir.mkdir(parents=True, exist_ok=True)
        refs_dir.mkdir(parents=True, exist_ok=True)
        for stale in list(views_dir.glob("*.png")) + list(alpha_dir.glob("*.png")):
            stale.unlink()
        # 中间产物也必须清空：否则上一轮的角度会作为"孤児标签"混进最终目录
        for sub in ("syncfix", "matte", "final", "flame_surface"):
            d = out / sub
            if d.is_dir():
                for stale in d.glob("*.png"):
                    stale.unlink()

    bg = torch.full((1, 3, 1, 1), float(args.view_bg), device=device)
    from live3dgsavatar.core.render.faceid import face_id_map
    from live3dgsavatar.core.render.rasterizer import make_glctx
    glctx = make_glctx()
    for (yaw, pitch), label in zip(views, labels):
        if driver is not None:
            turned = driver.turn(base_idx, yaw, pitch)
            cam = cam_fixed
            verts = turned.mesh.unsqueeze(0)
            weight = turned.weight.unsqueeze(0)
        else:
            R_target = rotation_y(yaw)[:3, :3]
            view = orbit_w2c_matrix(w2c, center, R_target @ head_R.T)
            cam = Camera(K=scene.K, w2c=view.unsqueeze(0).to(device),
                         width=scene.width, height=scene.height).to(device)
            verts, weight = base_verts, weight0
        mesh = Mesh(verts=verts, faces=scene.faces.to(device),
                    uvs=scene.uvs.to(device), uv_faces=scene.uv_faces.to(device))
        with torch.no_grad():
            res = render_frame(avatar, rasterizer, mesh, weight, cam, bg)
        img = (res.color[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0
               ).astype(np.uint8)
        # base 在该角度有没有画出东西：覆盖率太低时修复图只会留洞，直接跳过
        with torch.no_grad():
            ids = face_id_map(verts, scene.faces.to(device), cam, glctx,
                              flip_y=False)
        ids = ids[0] if ids.ndim == 3 else ids
        surf = (ids >= 0).cpu().numpy()
        cov = float((res.alpha[0, 0].cpu().numpy()[surf] > 0.5).mean()) \
            if surf.any() else 0.0
        if cov < float(args.min_coverage):
            print(f"  {label}  跳过（覆盖率 {cov:.2f} < {args.min_coverage}）")
            labels.pop()
            continue
        (out / "flame_surface").mkdir(parents=True, exist_ok=True)
        Image.fromarray((surf.astype(np.uint8) * 255)).save(
            out / "flame_surface" / f"{label}.png")
        Image.fromarray(img).save(views_dir / f"{label}.png")
        # 渲染 alpha 作为抠图先验：修复图只能保留"渲染里真的有的东西"，
        # 避免 BiRefNet 把背景/漂浮高斯误判成前景（B 站里那块黑斑就是这么来的）。
        amask = (res.alpha[0, 0].clamp(0, 1).cpu().numpy() * 255.0
                 ).astype(np.uint8)
        alpha_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(amask).save(alpha_dir / f"{label}.png")
        print(f"  {label}  (yaw {yaw:+.1f}°, pitch {pitch:+.1f}°)")

    # 参考图：至少 3 张（中/左/右），refs_auto 更大时继续加
    if not args.dry_run:
        from live3dgsavatar.data.pose import head_yaw

        refs_src = args.refs or (data_dir / "repair" / "refs")
        # 旧 refs 里可能还有上一版 base_00845.png；SyncFix 会把它当成身份参考，
        # 基帧改了也会被旧图带回去。只在来源不是本目录时清空，避免自删。
        if Path(refs_src).resolve() != refs_dir.resolve():
            for stale in refs_dir.glob("*.png"):
                stale.unlink()
        copied = 0
        if Path(refs_src).is_dir():
            for p in sorted(Path(refs_src).glob("*.png")):
                # base_*/auto_* 是本脚本生成的，不是用户提供的真实参考图。
                if p.name.startswith(("base_", "auto_")):
                    continue
                shutil.copyfile(p, refs_dir / p.name)
                copied += 1
        target_refs = max(3, int(args.refs_auto))

        def _save_ref(frame_idx: int, name: str) -> None:
            arr = np.asarray(Image.open(data_dir / "images" / f"{frame_idx:05d}.png")
                             .convert("RGBA"))
            rgb = arr[..., :3].astype(np.float32)
            rgb[arr[..., 3] <= 127] = float(args.view_bg) * 255.0
            Image.fromarray(rgb.astype(np.uint8)).save(refs_dir / name)

        # 中：基帧（始终作为身份参考）
        base_ref = refs_dir / f"base_{base_idx:05d}.png"
        if not base_ref.is_file() and copied < target_refs:
            _save_ref(base_idx, base_ref.name)
            copied += 1

        # 左/右（及更多）：按目标 |yaw| 从真实帧里挑，左右交替
        picked: list[int] = []
        if copied < target_refs:
            yaw = head_yaw(np.asarray(
                np.load(data_dir / "render_inputs.npz",
                        allow_pickle=True)["blend_weight"], dtype=np.float32))
            # 与上面同一个口径（曾经这里用 int() 截断、上面用 round，
            # 两个 train_end 可能差一帧）
            train_end = _supervised_end(len(yaw), cfg)
            # 中（基帧）已单独加入；这里在训练段 yaw 区间里挑左/右 + 等分点
            picked = _pick_ref_frames(yaw, train_end, base_idx,
                                      max(0, target_refs - 1))
            added: list[int] = []
            for idx in picked:
                if copied >= target_refs:
                    break
                _save_ref(idx, f"auto_{idx:05d}.png")
                copied += 1
                added.append(idx)
            if added:
                print(f"  参考图 : 追加 {len(added)} 张真实帧 "
                      f"{['%05d' % i for i in added]}")
        print(f"  参考图 : {copied} 张（目标 ≥{target_refs}）-> {refs_dir}")
        (out / "selected.json").write_text(json.dumps({
            "subject": subject, "model": str(ply), "base_frame": base_idx,
            "base_yaw": float(yaw_all[base_idx]),
            "base_pitch": float(pitch_all[base_idx]),
            "yaws": yaws, "views": labels, "refs": copied,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  输出   : {views_dir}")

        # ---- SyncFix：每侧一次 forward；失败视角重试 `retry` 次 ----
        from live3dgsavatar.evaluation.views import parse_view_label

        rgb_dir = out / "syncfix"
        rgb_dir.mkdir(parents=True, exist_ok=True)
        matte_dir = out / "matte"
        matte_dir.mkdir(parents=True, exist_ok=True)
        labels = sorted(p.stem for p in views_dir.glob("*.png"))
        yaw_of = {lab: float(parse_view_label(lab)["yaw"]) for lab in labels}
        sides = {
            "pos": sorted([v for v in labels if yaw_of[v] > 0],
                          key=lambda v: abs(yaw_of[v])),
            "neg": sorted([v for v in labels if yaw_of[v] < 0],
                          key=lambda v: abs(yaw_of[v])),
            "zero": [v for v in labels if abs(yaw_of[v]) < 1e-9],
        }
        refs_ordered = _ordered_refs(refs_dir, out)
        kept: list[str] = []
        rejected: dict[str, str] = {}
        view_metrics: dict[str, dict] = {}
        # 目标：修复图**越多越好**。某张被判坏 → 单独重试 `--retry` 次，
        # 从不因一张失败而放弃同侧后续角度。
        for side, labs in sides.items():
            pending = list(labs)
            for attempt in range(0, int(args.retry) + 1):
                if not pending:
                    break
                work = out / f"_sxf_{side}_{attempt}"
                (work / "views").mkdir(parents=True, exist_ok=True)
                for lab in pending:
                    shutil.copyfile(views_dir / f"{lab}.png",
                                    work / "views" / f"{lab}.png")
                if (work / "refs").is_dir():
                    shutil.rmtree(work / "refs")
                shutil.copytree(refs_ordered, work / "refs")
                _run_syncfix(work, len(pending), args)
                for f in sorted((work / "fix").glob("*.png")):
                    shutil.copyfile(f, rgb_dir / f.name)
                _apply_mask(work / "fix", work / "matte", out, args)
                still: list[str] = []
                for lab in pending:
                    src = work / "matte" / f"{lab}.png"
                    if not src.is_file():
                        rejected[lab] = "SyncFix 没有输出"
                        still.append(lab)
                        continue
                    ok, reason, metrics = _accept(lab, work / "matte", out, args)
                    view_metrics[lab] = {**metrics, "attempt": attempt}
                    if ok:
                        shutil.copyfile(src, matte_dir / f"{lab}.png")
                        kept.append(lab)
                    else:
                        rejected[lab] = reason
                        still.append(lab)
                if still and attempt < int(args.retry):
                    print(f"  {side} 侧重试 {len(still)} 张（第 {attempt + 1} 次）")
                pending = still
            for lab in pending:
                print(f"  {lab}  放弃：{rejected.get(lab, '未知原因')}")
            # 过程目录只留最终证据：重试次数/原因已写进 manifest。
            for stale in out.glob(f"_sxf_{side}_*"):
                shutil.rmtree(stale, ignore_errors=True)
        if not kept:
            raise SystemExit("[error] 所有角度都被判为不可用")
        final_src = matte_dir

        # ---- unsharp + 输出到 --out-dir（有 alpha 就保留）----
        final = args.out_dir or (out / "final")
        final.mkdir(parents=True, exist_ok=True)
        from PIL import ImageFilter
        n = 0
        for p in sorted(final_src.glob("*.png")):
            rgb = Image.open(p).convert("RGB")
            if args.sharpen > 0:
                arr = np.asarray(rgb, np.float32)
                blur = np.asarray(rgb.filter(ImageFilter.GaussianBlur(radius=1.0)),
                                  np.float32)
                rgb = Image.fromarray(np.clip(arr + args.sharpen * (arr - blur),
                                              0, 255).astype(np.uint8))
            surf_path = out / "flame_surface" / f"{p.stem}.png"
            if surf_path.is_file() and args.max_head_black > 0:
                surf_px = np.asarray(Image.open(surf_path)) > 127
                head = surf_px.copy()
                head[int(0.6 * head.shape[0]):, :] = False
                if head.any():
                    rgb_now = np.asarray(rgb, np.uint8)
                    black = (rgb_now.max(-1) <= 12) & head
                    frac = float(black.sum()) / float(head.sum())
                    if frac > float(args.max_head_black):
                        print(f"  {p.stem}  跳过（头部黑洞 {frac:.1%} "
                              f"> {args.max_head_black:.0%}）")
                        continue
            alpha_np = _clean_alpha(
                np.asarray(Image.open(p).getchannel("A"), np.uint8))
            if not args.no_inpaint:
                rgb = Image.fromarray(_fill_dark_holes(
                    np.asarray(rgb, np.uint8), alpha_np))
            alpha = Image.fromarray(alpha_np)
            out_im = rgb.convert("RGBA")
            out_im.putalpha(alpha)
            # alpha 外的 RGB 置 0，与数据集约定一致
            a = np.array(out_im, dtype=np.uint8, copy=True)
            a[a[..., 3] <= 127, :3] = 0
            out_im = Image.fromarray(a)
            out_im.save(final / p.name)
            n += 1
        print(f"  修复图 : {n} 张（mask={args.mask_mode}）-> {final}")

        if args.repair_root is not None:
            root = Path(args.repair_root)
            for sub in ("views", "refs", "masks", "repairs"):
                (root / sub).mkdir(parents=True, exist_ok=True)
            # 先清掉上一轮的标签，避免角度改了之后留下孤儿文件。
            # ⚠️ `repairs/` 可能就是 --out-dir，不能整个删掉；只删不在本次集合里的。
            # 只保留"渲染过且通过破洞判定"的标签；被破洞拦下的也要从数据集里清掉
            cur = {q.stem for q in views_dir.glob("*.png")} & set(kept)
            for sub in ("views", "masks", "repairs"):
                for stale in (root / sub).glob("*.png"):
                    if stale.stem not in cur:
                        stale.unlink()
            for p in views_dir.glob("*.png"):
                shutil.copyfile(p, root / "views" / p.name)
            cur_refs = {p.name for p in refs_dir.glob("*.png")}
            for stale in (root / "refs").glob("*.png"):
                if stale.name not in cur_refs:
                    stale.unlink()
            for p in refs_dir.glob("*.png"):
                shutil.copyfile(p, root / "refs" / p.name)
            # masks/ 直接取最终 RGBA 的 alpha（已做渲染先验 + 去暗块），
            # 保证 masks/ 与 repairs/ 完全一致
            for p in final.glob("*.png"):
                if p.stem not in cur:
                    continue
                im = Image.open(p)
                if im.mode == "RGBA":
                    im.getchannel("A").save(root / "masks" / p.name)
            for p in final.glob("*.png"):
                if p.stem not in cur:
                    continue
                dst = root / "repairs" / p.name
                if p.resolve() != dst.resolve():   # --out-dir 可能就是 root/repairs
                    shutil.copyfile(p, dst)
            base_ply = Path(ply)
            from live3dgsavatar.data.repair_cache import params_digest

            params = {
                "mask": args.mask_mode, "key_threshold": args.key_threshold,
                "max_hole_ratio": args.max_hole_ratio,
                "max_invented_ratio": args.max_invented_ratio,
                "max_hole_px": args.max_hole_px,
                "max_invented_px": args.max_invented_px,
                "invented_dilate": args.invented_dilate,
                "refs_auto": args.refs_auto, "ref_size": args.ref_size,
                "min_coverage": args.min_coverage, "view_bg": args.view_bg,
                "sharpen": args.sharpen, "retry": args.retry,
                "seed": args.seed,
                "syncfix_repo": str(args.syncfix_repo),
                "syncfix_model": str(args.syncfix_model),
            }
            (root / "manifest.json").write_text(json.dumps({
                "subject": subject, "base_frame": base_idx, "yaws": yaws,
                "base_yaw": float(yaw_all[base_idx]),
                "base_pitch": float(pitch_all[base_idx]),
                "pitches": pitches,
                # base 模型换了以后修复图必须重生成；修复图缓存用这两项判断。
                "base_model": str(base_ply),
                "base_model_mtime": float(base_ply.stat().st_mtime),
                "base_model_size": int(base_ply.stat().st_size),
                "repair_version": int(args.repair_version),
                "params_digest": params_digest(cfg),
                "params": params,
                "refs": sorted(p.name for p in refs_dir.glob("*.png")),
                "views": view_metrics,
                "rejected": rejected,
                "source": f"SyncFix (single pass per side, retry={args.retry}), "
                          f"alpha={args.mask_mode}",
                "files": {"views": "views/", "repairs": "repairs/",
                          "masks": "masks/", "refs": "refs/"},
            }, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  repair/ 结构：{root}")
    return 0


if __name__ == "__main__":  # pragma: no cover - 调试入口
    raise SystemExit(main())
