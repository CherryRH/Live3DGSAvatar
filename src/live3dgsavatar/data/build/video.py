"""视频预处理：抽帧、稳定裁头、抠图（`prepare_video` 的实现）。

CLI 在 `live3dgsavatar.commands.prepare_video`。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

#: Automatic head-and-shoulders framing.  The face box gives a stable
#: anatomical scale independent of hair volume / clothing:
#: top margin above the head, chin-to-bottom "collarbone" distance, and a
#: shoulder-width prior (face width × ratio) that must fit inside the crop.
AUTO_TOP_MARGIN = 0.08          # × face box height
AUTO_CHIN_BELOW = 0.25          # × face box height
AUTO_SHOULDER_RATIO = 1.9       # shoulder width / face width
AUTO_SHOULDER_COVER = 0.80      # crop side / estimated shoulder width

def resolve_video(path: Path) -> Path:
    path = path.expanduser()
    if path.is_file():
        return path
    if not path.exists():
        for ext in (".mp4", ".mov", ".mkv", ".avi"):
            alt = path.with_suffix(ext)
            if alt.is_file():
                return alt
    if path.is_dir():
        videos = sorted(p for p in path.iterdir()
                        if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".avi"))
        if len(videos) == 1:
            return videos[0]
        if not videos:
            raise SystemExit(f"[error] 目录里没有视频：{path}")
        raise SystemExit("[error] 目录里有多个视频，请直接指定文件：\n  " +
                         "\n  ".join(str(v) for v in videos))
    raise SystemExit(f"[error] 视频不存在：{path}")


def extract_frames(video: Path, raw: Path, fps: float, limit: int) -> list[Path]:
    import imageio_ffmpeg

    raw.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(video),
           "-vf", f"fps={fps:g}", "-start_number", "0"]
    if limit > 0:
        cmd += ["-frames:v", str(limit)]
    cmd.append(str(raw / "%05d.png"))
    subprocess.run(cmd, check=True)
    files = sorted(raw.glob("*.png"))
    if not files:
        raise SystemExit("[error] ffmpeg 没有抽出任何帧")
    return files


def _largest_component(mask: np.ndarray) -> np.ndarray:
    from scipy.ndimage import label

    lab, n = label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(sizes.argmax())


def person_stats(alpha: np.ndarray) -> dict:
    """从 U2Net alpha 估头顶、头宽和头心。"""
    m = _largest_component(alpha > 0.5)
    ys, xs = np.where(m)
    if xs.size == 0:
        return {"top": 0.0, "center": alpha.shape[1] / 2.0, "head_width": 0.0,
                "person_height": 0.0}
    top, bottom = int(ys.min()), int(ys.max())
    h = max(1, bottom - top)
    # 头顶到人像高度 10% 的横带里，头/发/眼镜最宽；再往下会混入肩。
    band = m[top:top + max(4, int(0.10 * h))]
    widths = [int(band[y].sum()) for y in range(band.shape[0]) if band[y].any()]
    widths = widths or [int(xs.max() - xs.min() + 1)]
    head_width = float(np.percentile(widths, 80))
    # 头心用同一横带的中位数，避免把肩宽算进去
    ys_b, xs_b = np.where(band)
    center = float(np.median(xs_b)) if xs_b.size else float(np.median(xs))
    return {"top": float(top), "center": center,
            "head_width": head_width, "person_height": float(h)}


def face_stats(rgb: np.ndarray, face_app) -> dict:
    """Estimate face box landmarks for head-and-shoulders framing.

    Returns NaN when no face is detected; the caller interpolates across
    sparse stat frames and falls back to the legacy head-width crop if the
    whole clip has no usable face.
    """
    import cv2

    faces = face_app.get(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))
    if not faces:
        return {"face_center": np.nan, "face_bottom": np.nan,
                "face_width": np.nan, "face_height": np.nan}
    face = max(faces, key=lambda f: float(
        max(0.0, f.bbox[2] - f.bbox[0]) * max(0.0, f.bbox[3] - f.bbox[1])))
    x0, y0, x1, y1 = (float(v) for v in face.bbox)
    return {"face_center": (x0 + x1) / 2.0, "face_bottom": y1,
            "face_width": max(1.0, x1 - x0),
            "face_height": max(1.0, y1 - y0)}


def smooth_stats(stats: list[dict], step: int, n: int,
                 keys: tuple[str, ...] = ("top", "center", "head_width")
                 ) -> tuple[np.ndarray, ...]:
    """把稀疏统计线性插值 + 中值平滑到每帧。

    Face-derived keys may contain NaN for frames where detection failed;
    they are interpolated from the valid samples.  If a key is entirely
    missing, its output is all-NaN so the caller can fall back.
    """
    from scipy.ndimage import median_filter

    xs = np.arange(len(stats)) * step
    xs = np.minimum(xs, n - 1)
    out = []
    for k in keys:
        v = np.asarray([s.get(k, np.nan) for s in stats], np.float64)
        xi = np.arange(n)
        valid = np.isfinite(v)
        if not bool(valid.any()):
            out.append(np.full(n, np.nan))
            continue
        arr = np.interp(xi, xs[valid], v[valid])
        arr = median_filter(arr, size=5, mode="nearest")
        out.append(arr)
    return tuple(out)


def clean_alpha(rgba: np.ndarray, *, erode: int, feather: float,
                model: str = "u2net", session=None,
                band: int = 8, bright: int = 185,
                upper: float = 0.72) -> np.ndarray:
    """从 rembg 结果得到干净训练用 RGBA。"""
    from scipy.ndimage import (binary_erosion, binary_fill_holes, gaussian_filter,
                               label)

    from rembg import new_session, remove

    if session is None:
        session = new_session(model)
    rgb = rgba[..., :3]
    out = np.asarray(remove(Image.fromarray(rgb), session=session))
    a = out[..., 3].astype(np.float32) / 255.0
    m = _largest_component(a > 0.5)
    m = binary_fill_holes(m)
    # 去掉边缘白边：内缩后硬掩码；旧数据也几乎是硬 alpha
    if erode > 0:
        m = binary_erosion(m, iterations=erode)
    # 只清轮廓外带：去掉头发/背景交界处的高亮背景像素，
    # 不碰眼/嘴/耳朵内部的高光。
    edge = m & ~binary_erosion(m, iterations=max(1, int(band)))
    yy = np.arange(m.shape[0])[:, None]
    edge &= yy < float(upper) * m.shape[0]
    m[edge & (rgb.min(axis=-1) > int(bright))] = False
    # 背景色估计：只取 alpha≈0 的像素；没有就退回白色
    bg_px = rgb[a < 0.05]
    bg = (np.median(bg_px, axis=0) if bg_px.size >= 48
          else np.array([232, 232, 230], np.float32))
    af = gaussian_filter(m.astype(np.float32), feather)
    af = np.clip(af, 0.0, 1.0)
    # I = aF + (1-a)B  →  F = (I - (1-a)B)/a；边缘不再把白背景带进 RGB
    F = (rgb.astype(np.float32) - (1.0 - af[..., None]) * bg) / np.maximum(
        af[..., None], 0.08)
    F = np.clip(F, 0, 255)
    F[af < 0.03] = 0
    rgba = np.concatenate([F, af[..., None] * 255.0], axis=-1).astype(np.uint8)
    # 和 BiRefNet 路径共用同一份"软边 RGB 取最近不透明前景"的清理，
    # 避免两条 matting 路径产生不同的边缘约定。
    from live3dgsavatar.data.rgba import clean_edge_rgb
    return clean_edge_rgb(rgba)


_WORKER_SESSION = None


def _init_worker(model: str, skip_images: bool = False) -> None:
    global _WORKER_SESSION
    if skip_images:
        _WORKER_SESSION = None
        return
    from rembg import new_session

    _WORKER_SESSION = new_session(model)


def _crop_matte_task(task: tuple) -> dict:
    """子进程任务：裁一帧并抠图。"""
    (raw_path, inp_path, img_path, size, side, left, top,
     erode, feather, model, band, bright, upper, skip_images,
     source_idx, head_top, head_width) = task
    im = Image.open(raw_path).convert("RGB")
    w, h = im.size
    left = max(-side + 1, min(left, w - 1))
    top = max(-side + 1, min(top, h - 1))
    sx0, sy0 = max(0, left), max(0, top)
    sx1, sy1 = min(w, left + side), min(h, top + side)
    crop_im = Image.new("RGB", (side, side), (232, 232, 230))
    crop_im.paste(im.crop((sx0, sy0, sx1, sy1)), (sx0 - left, sy0 - top))
    crop_im = crop_im.resize((size, size), Image.LANCZOS)
    crop_im.save(inp_path)
    if not skip_images:
        rgba = clean_alpha(np.asarray(crop_im), erode=erode, feather=feather,
                           model=model, session=_WORKER_SESSION,
                           band=band, bright=bright, upper=upper)
        Image.fromarray(rgba).save(img_path)
    return {"frame": source_idx, "name": Path(img_path).name,
            "box": [sx0, sy0, sx1, sy1],
            "pad_box": [left, top, left + side, top + side],
            "head_top": float(head_top), "head_width": float(head_width)}


def run(args) -> int:
    video = resolve_video(args.video)
    out = args.out
    if out.exists() and not args.force:
        raise SystemExit(f"[error] 输出目录已存在：{out}（确认覆盖加 --force）")
    if out.exists():
        shutil.rmtree(out)
    raw, inp, images = out / "raw", out / "input", out / "images"
    masks = out / "masks"
    for d in (raw, inp, images, masks):
        d.mkdir(parents=True, exist_ok=True)

    print(f"视频：{video}")
    files = extract_frames(video, raw, args.fps, args.limit)
    print(f"抽帧：{len(files)} 帧（{args.fps:g} fps）", flush=True)
    take = list(range(0, len(files), max(1, args.stride)))
    if args.limit > 0:
        take = take[: args.limit]

    # ---- 1) 稀疏统计人像尺度 ----
    from rembg import new_session, remove

    session = new_session(args.matte_model)
    use_auto = args.head_factor is None and args.top_margin is None
    face_app = None
    if use_auto:
        from insightface.app import FaceAnalysis

        face_app = FaceAnalysis(name="buffalo_l",
                                providers=["CPUExecutionProvider"])
        face_app.prepare(ctx_id=-1, det_size=(640, 640))
    stats = []
    for j, i in enumerate(take[::max(1, args.stat_stride)]):
        im = Image.open(files[i]).convert("RGB")
        scale = 0.5
        small = im.resize((max(1, int(im.width * scale)),
                           max(1, int(im.height * scale))), Image.BILINEAR)
        a = np.asarray(remove(small, session=session))[..., 3]
        a = np.asarray(Image.fromarray(a).resize(im.size, Image.BILINEAR))
        st = person_stats(a.astype(np.float32) / 255.0)
        if face_app is not None:
            st.update(face_stats(np.asarray(im), face_app))
        stats.append(st)
        total_stats = len(range(0, len(take), args.stat_stride))
        if (j + 1) % 50 == 0 or (j + 1) == total_stats:
            print(f"  统计 {j + 1}/{total_stats}", flush=True)
    if not stats:
        raise SystemExit("[error] 没有可统计的帧")
    top_s, center_s, width_s = smooth_stats(
        stats, max(1, args.stat_stride), len(take))
    face_center_s, face_bottom_s, face_width_s, face_height_s = smooth_stats(
        stats, max(1, args.stat_stride), len(take),
        keys=("face_center", "face_bottom", "face_width", "face_height"))

    # 全片稳定裁剪尺度。自适应模式用脸框定义“头肩构图”：
    # 头顶留 AUTO_TOP_MARGIN 个脸高；下沿到下巴以下 AUTO_CHIN_BELOW 个脸高；
    # 左右至少覆盖 80% 肩宽（肩宽用 1.9×脸宽估计，避免 U2Net 漏掉衣服肩部）。
    # side 取全片 p90，避免转头时逐帧变焦；top/center 仍逐帧跟随。
    face_ok = (bool(np.isfinite(face_height_s).all())
               and bool((face_height_s > 0).all()))
    head_ref = float(np.percentile(width_s, 90))
    if use_auto and face_ok:
        req = []
        for j in range(len(take)):
            top_j = top_s[j] - AUTO_TOP_MARGIN * face_height_s[j]
            bottom_j = face_bottom_s[j] + AUTO_CHIN_BELOW * face_height_s[j]
            vertical = bottom_j - top_j
            shoulder = (AUTO_SHOULDER_RATIO * face_width_s[j]
                        / AUTO_SHOULDER_COVER)
            req.append(max(512.0, vertical, shoulder))
        side = max(512, int(round(float(np.percentile(req, 90)))))
        crop_mode = "auto"
        print(f"裁剪：自适应头肩 {side}px 方形（原图宽 {im.width}），"
              f"头顶 {AUTO_TOP_MARGIN:.0%} 脸高，下巴下 "
              f"{AUTO_CHIN_BELOW:.0%} 脸高，肩宽 {AUTO_SHOULDER_RATIO:.1f}×脸宽 / "
              f"覆盖 {AUTO_SHOULDER_COVER:.0%}", flush=True)
    elif use_auto:
        # No usable face (e.g. back-facing clip): keep a conservative
        # head-and-shoulders crop.  Do not silently fall back to the old
        # tight 2.75 recipe.
        side = max(512, int(round(2.0 * head_ref)))
        crop_mode = "fallback"
        print(f"[warn] 未检测到人脸，回退头宽裁剪：head_factor=2.0，"
              f"top_margin=0.06（原图宽 {im.width}）", flush=True)
    else:
        head_factor = (args.head_factor if args.head_factor is not None
                       else 2.75)
        side = max(512, int(round(head_factor * head_ref)))
        crop_mode = "manual"
        top_margin = (args.top_margin if args.top_margin is not None
                      else 0.08)
        print(f"裁剪：{side}px 方形（原图宽 {im.width}），"
              f"头宽参考 {head_ref:.0f}px，顶部 margin "
              f"{top_margin:.0%}", flush=True)

    tasks = []
    for j, i in enumerate(take):
        if crop_mode == "auto":
            cx = int(round(face_center_s[j]))
            top = int(round(top_s[j] - AUTO_TOP_MARGIN * face_height_s[j]))
        elif crop_mode == "fallback":
            cx = int(round(center_s[j]))
            top = int(round(top_s[j] - 0.06 * side))
        else:
            cx = int(round(center_s[j]))
            top = int(round(top_s[j] - top_margin * side))
        top = max(-side + 1, min(top, 4096))  # 源高度这里只用于 pad 坐标
        left = int(round(cx - side / 2))
        tasks.append((str(files[i]), str(inp / f"{j:05d}.png"),
                      str(images / f"{j:05d}.png"), args.size, side, left, top,
                      args.matte_erode, args.matte_feather, args.matte_model,
                      args.matte_band, args.matte_bright, args.matte_upper,
                      bool(args.skip_images),
                      i, float(top_s[j]), float(width_s[j])))
    records = []
    workers = max(1, int(args.workers))
    print(f"并行{'裁图' if args.skip_images else '抠图'}：{workers} 进程",
          flush=True)
    if workers == 1:
        _init_worker(args.matte_model, bool(args.skip_images))
        for k, task in enumerate(tasks, 1):
            records.append(_crop_matte_task(task))
            if k % 500 == 0 or k == len(tasks):
                print(f"  裁图/抠图 {k}/{len(tasks)}", flush=True)
    else:
        with ProcessPoolExecutor(
                max_workers=workers, initializer=_init_worker,
                initargs=(args.matte_model, bool(args.skip_images))) as ex:
            for k, rec in enumerate(ex.map(_crop_matte_task, tasks, chunksize=8), 1):
                records.append(rec)
                if k % 500 == 0 or k == len(tasks):
                    print(f"  裁图/抠图 {k}/{len(tasks)}", flush=True)

    (out / "crop_stats.json").write_text(
        json.dumps({"video": str(video), "fps": args.fps, "size": args.size,
                    "crop": side, "head_factor": args.head_factor,
                    "top_margin": args.top_margin, "crop_mode": crop_mode,
                    "auto": {"top_margin_face": AUTO_TOP_MARGIN,
                             "chin_below_face": AUTO_CHIN_BELOW,
                             "shoulder_ratio": AUTO_SHOULDER_RATIO,
                             "shoulder_cover": AUTO_SHOULDER_COVER},
                    "frames": records},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    if not args.keep_raw:
        shutil.rmtree(raw)
    print(f"\n产物：{out}")
    print(f"  input/   {len(take)} 张 RGB（RDF 跟踪用）")
    if args.skip_images:
        print("  images/  已跳过（后续 matting 生成）")
    else:
        print(f"  images/  {len(take)} 张 RGBA（训练用）")
    print(f"  crop_stats.json")
    return 0
