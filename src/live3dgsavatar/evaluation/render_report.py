"""渲染测试实现：批量渲染、指标、对比视频与展示拼图。

CLI 在 `live3dgsavatar.commands.render_test`；入口 `scripts/render_test.py`。
"""

from __future__ import annotations

import gc
import json
import copy
import io
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from ..config import resolve_data_dir

#: 多相机测试集约定：`<dataset>/test/<camera>/`，每个相机是标准单相机数据集。
MULTICAM_TEST_DIR = "test"

def clean_previous_outputs(out_root: Path, share_dir: Path | None) -> int:
    """清掉上一次运行留下的旧产物（`images/`、旧视频）。

    产物目录按"对象/版本/数据集"复用，但**帧数会变**（换 `--frames`、换数据集）。
    实测踩过一次：先跑 2863 帧中途中断，再跑 212 帧，`images/` 里留下 1025 张
    新旧混杂的图，统计与肉眼检查都会被污染。视频同理（旧文件会看起来像新结果）。

    Returns:
        删除的文件数
    """
    removed = 0
    dirs = [d for d in (share_dir, Path(out_root) / "images") if d is not None]
    for sub in dirs:
        if not Path(sub).is_dir():
            continue
        for path in Path(sub).rglob("*.png"):
            path.unlink()
            removed += 1
    for pattern in ("report.json", "compare.mp4", "compare.webp",
                    "showcase.mp4", "showcase.webp", "showcase.png",
                    "showcase_head_turn.png"):
        path = Path(out_root) / pattern
        if path.is_file():
            path.unlink()
            removed += 1
    for path in Path(out_root).glob("showcase_head_turn_*.png"):
        path.unlink()
        removed += 1
    return removed


class _ImageSaver:
    """后台线程写 `--save-images` 的 PNG。

    默认压缩等级 6 在 512² 上约 35–38 ms/帧，比渲染本身（约 2 ms）贵一个
    数量级。这里用 `compress_level=1`（实测 9–12 ms，体积只大 ~15%），并在
    后台线程里写：4 线程实测约 2 ms/帧，能跟渲染重叠。队列有上限
    （`workers*2`），避免渲染比写盘快时把整段图堆在内存里。
    """

    def __init__(self, directory: Path, workers: int = 4) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._executor = ThreadPoolExecutor(max_workers=workers)
        self._pending: list = []
        self._limit = max(1, int(workers)) * 2

    @staticmethod
    def _write(path: Path, image: np.ndarray) -> None:
        from PIL import Image

        Image.fromarray(np.ascontiguousarray(image)).save(path,
                                                          compress_level=1)

    def submit(self, index: int, image: np.ndarray) -> None:
        self._pending.append(self._executor.submit(
            self._write, self.directory / f"{int(index):05d}.png", image))
        while len(self._pending) > self._limit:
            self._pending.pop(0).result()

    def close(self) -> None:
        for future in self._pending:
            future.result()
        self._pending.clear()
        self._executor.shutdown()


def _images_have_alpha(directory: Path) -> bool:
    """抽一张图看是否有 alpha 通道（决定对比时的背景色）。"""
    from PIL import Image

    for path in sorted(Path(directory).glob("*.png"))[:1]:
        with Image.open(path) as im:
            return im.mode in ("RGBA", "LA") or "transparency" in im.info
    return False

# --------------------------------------------------------------- 指标 --
# 口径与 GUI/在线更新一致：图像度量来自 `core.metrics`，
#: 指标口径版本：口径一变就必须改这个串（报告里可追溯）。
METRIC_VERSION = "2026-11-20.pose-headturn.mask-ssim"


def _provenance(models: list[dict], *, background=(0, 0, 0),
                mask_note: str | None = None) -> dict:
    """报告溯源：commit / 模型哈希 / 口径版本 / mask 与阈值定义。"""
    import hashlib
    import subprocess

    def _git(*args: str):
        try:
            out = subprocess.run(["git", *args], capture_output=True,
                                 text=True, timeout=5)
            return out.stdout.strip() if out.returncode == 0 else None
        except Exception:
            return None

    files: dict[str, dict] = {}
    for m in models:
        path = Path(m["model_path"])
        digest = None
        try:
            h = hashlib.sha256()
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            digest = h.hexdigest()[:16]
        except OSError:
            pass
        cfg_path = m.get("model_config")
        cfg_digest = None
        if cfg_path:
            try:
                ch = hashlib.sha256()
                with Path(cfg_path).open("rb") as fh:
                    ch.update(fh.read())
                cfg_digest = ch.hexdigest()[:16]
            except OSError:
                cfg_digest = None
        files[m["work_name"]] = {"path": str(path), "sha256": digest,
                                 "config": cfg_path,
                                 "config_sha256": cfg_digest}
    try:
        import lpips as _lpips
        lpips_version = getattr(_lpips, "__version__", None)
    except Exception:
        lpips_version = None
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "model_files": files,
        "metric_version": METRIC_VERSION,
        "mask": (f"人像 alpha>0.5 ∩ {mask_note}（masked PSNR/SSIM/LPIPS）"
                 if mask_note else "数据集人像 alpha>0.5（masked PSNR/SSIM）"),
        "hole_threshold": __import__(
            "live3dgsavatar.evaluation",
            fromlist=["HOLE_THRESHOLD"]).HOLE_THRESHOLD,
        "sharpness": "mask 内平均梯度幅值（0–255，core.metrics.sharpness）",
        "ssim": "mask 外置 0 后的局部 SSIM（背景无关）",
        "lpips_scope": "full-image（两侧都合成到同一 metrics 背景）",
        "by_yaw": "按 |yaw| 分桶（边界 15/30/45/60°）；n_pos/n_neg 为桶内"
                  "左右转头帧数，用来暴露方向性不对称",
        "metric_background": list(background),
        "large_angle_views": "render_test --large-angle-yaws（默认 ±45°）",
        "lpips": {"backbone": "alex", "version": lpips_version},
    }


# 聚合与报告结构来自 `evaluation.protocol`。

from live3dgsavatar.core.metrics import psnr  # noqa: E402
from live3dgsavatar.evaluation import (  # noqa: E402
    EvaluationReport, summarize_no_reference)
from live3dgsavatar.evaluation.protocol import (  # noqa: E402
    DEFAULT_YAW_EDGES, evaluate_sequence)


# ------------------------------------------------------------- 渲染 --

def _mesh_from_head(scene, verts, index=None):
    """头/牙齿顶点 → 渲染用 Mesh（拓扑/UV 来自数据集）。

    合并模型（复合拓扑）没有躯干顶点就索引越界，所以先补上静态段。
    """
    from live3dgsavatar.core.types import Mesh
    verts = scene.append_static(verts, index=index)
    return Mesh(verts=verts, faces=scene.faces, uvs=scene.uvs,
                uv_faces=scene.uv_faces)


def _faces(scene):
    return scene.faces


def _frontal_frame(scene, frames: list[int]) -> int:
    """选已加载数据里 ``|yaw| + |pitch|`` 最小的帧做 showcase 基帧。

    只搜评测帧不够：留出段可能没有真正正脸的帧（user1 的 2380 仍有 1.9°
    pitch），而训练段里可能有 0.1°/0.1° 的帧。showcase 读 GT 不受 split 限制。
    """
    from live3dgsavatar.data.pose import frontal_index

    loaded = int(getattr(scene, "num_frames", 0))
    cand = (list(range(loaded))
            if loaded > max(frames, default=-1) else list(frames))
    w = scene.weights_tensor(cand, device="cpu").detach().cpu().numpy()
    return int(cand[frontal_index(w)])


#: 传参哨兵：``_AUTO`` = 函数自己构造；``None`` = 已经确认不可用。
_AUTO = object()


def _camera_orbit_metrics(avatar, scene, args, driver=_AUTO) -> dict | None:
    """相机绕转的**无参考**指标：固定 pose，只动相机。

    和 `_large_angle_metrics` 的头转不是一回事：
    - 头转测的是 pose-conditioned 外观/形变；
    - 相机绕转测的是静态 3D 一致性。
    没有 GT，所以只报 coverage/hole/outside/haze/spike/锐度，不报 PSNR/SSIM/LPIPS。
    """
    import numpy as np
    import torch

    try:
        from live3dgsavatar.core.render import render_frame
        from live3dgsavatar.core.render.faceid import face_id_map
        from live3dgsavatar.core.types import Camera
        from live3dgsavatar.tracking import view_turn
        from live3dgsavatar.core.render import make_glctx

        if view_turn.is_body_rotation(scene):
            return None
        if driver is _AUTO:
            from live3dgsavatar.tracking.pose_drive import PoseDriver
            driver = PoseDriver(Path(args.data), device="cpu", neck_skin=False)
        elif driver is None:
            return None
        glctx = make_glctx()
        camera = Camera.from_intrinsics_extrinsics(
            K=scene.K, R=scene.R, T=scene.T,
            width=scene.width, height=scene.height).to("cuda")
    except Exception:
        return None
    n = driver.frames
    held = int(round(n * float(args.test_ratio)))
    base = driver.base_index(train_only=n - held)
    pose = driver.turn(base, 0.0, 0.0)
    verts = pose.mesh.unsqueeze(0).cuda()
    weight = pose.weight.unsqueeze(0).cuda()
    base_w2c = camera.w2c[0].detach().cpu()
    yaws = [float(v) for v in str(args.camera_orbit_yaws).split(",")
            if str(v).strip()]
    from live3dgsavatar.config import load_config
    from live3dgsavatar.data.flame_head import head_face_mask
    from live3dgsavatar.data.masks import head_ring
    _cfg = load_config()
    head_keep = head_face_mask(Path(str(_cfg.get("paths.flame_dir"))),
                               head_ring(_cfg))
    from live3dgsavatar.core.metrics import sharpness as _sharpness
    from live3dgsavatar.core.silhouette import silhouette_spike_pct
    from live3dgsavatar.evaluation import HOLE_THRESHOLD

    out: dict[str, dict] = {}
    ref_sharp = None
    for yaw in [0.0] + yaws:
        cam = view_turn.orbit_camera(scene, verts[0], base_w2c, yaw, 0.0,
                                     device="cuda")
        mesh = _mesh_from_head(scene, verts)
        with torch.no_grad():
            res = render_frame(avatar, avatar_rasterizer[0], mesh, weight, cam,
                               torch.zeros(1, 3, 1, 1, device="cuda"))
            ids = face_id_map(verts, _faces(scene), cam, glctx, flip_y=False)
        ids = ids[0] if ids.ndim == 3 else ids
        surf = (ids >= 0).cpu().numpy()
        ids_np = ids.detach().cpu().numpy()
        head_surf = np.zeros_like(surf)
        head_surf[surf] = head_keep[ids_np[surf]]
        alpha = res.alpha[0, 0].cpu().numpy()
        with torch.no_grad():
            front = render_frame(avatar, avatar_rasterizer[0], mesh, weight, cam,
                                 torch.zeros(1, 3, 1, 1, device="cuda"),
                                 frontface=True)
        alpha_front = front.alpha[0, 0].cpu().numpy()
        color = res.color[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        white = color + (1.0 - alpha[..., None])
        filled = alpha > HOLE_THRESHOLD
        sharp = float(_sharpness(color * 255.0, surf) or 0.0)
        if yaw == 0.0:
            ref_sharp = sharp
        out[f"{yaw:+.0f}"] = {
            "coverage": (float((alpha[surf] > HOLE_THRESHOLD).mean())
                         if surf.any() else 0.0),
            "hole": (float((alpha[surf] < HOLE_THRESHOLD).mean())
                     if surf.any() else 0.0),
            "hole_front": (float((alpha_front[surf] < HOLE_THRESHOLD).mean())
                           if surf.any() else 0.0),
            "back_comp": (float((alpha_front[surf] < HOLE_THRESHOLD).mean()
                                - (alpha[surf] < HOLE_THRESHOLD).mean())
                          if surf.any() else 0.0),
            "hole_head": (float((alpha[head_surf] < HOLE_THRESHOLD).mean())
                          if head_surf.any() else 0.0),
            "hole_head_front": (float((alpha_front[head_surf] < HOLE_THRESHOLD).mean())
                                if head_surf.any() else 0.0),
            "back_comp_head": (float((alpha_front[head_surf] < HOLE_THRESHOLD).mean()
                                     - (alpha[head_surf] < HOLE_THRESHOLD).mean())
                               if head_surf.any() else 0.0),
            "outside": float((filled & ~surf).sum()) / max(1, int(filled.sum())),
            "haze": float(((alpha > 0.05) & (alpha < 0.9)
                           & (white.mean(-1) < 0.9)).mean()),
            "spike": float(silhouette_spike_pct(res.alpha).mean()),
            "sharp": sharp,
            "sharp_rel": (sharp / ref_sharp) if ref_sharp else None,
            "area": int(filled.sum()),
        }
    return out


def _large_angle_metrics(avatar, scene, args, driver=_AUTO) -> dict | None:
    """大角度质量：±45° 视角变化，在**没有 GT** 的情况下量化几何/锐度/薄雾。

    这些量与留出集 PSNR 互补：留出集几乎全是正脸，看不出大角度退化。
    """
    import numpy as np
    import torch

    try:
        from live3dgsavatar.core.render import render_frame
        from live3dgsavatar.core.render.faceid import face_id_map
        from live3dgsavatar.core.types import Camera, Mesh
        from live3dgsavatar.core.render import make_glctx

        if driver is _AUTO:
            from live3dgsavatar.tracking.pose_drive import PoseDriver
            driver = PoseDriver(Path(args.data), device="cpu", neck_skin=False)
        elif driver is None:
            return None
        glctx = make_glctx()
        camera = Camera.from_intrinsics_extrinsics(
            K=scene.K, R=scene.R, T=scene.T,
            width=scene.width, height=scene.height).to("cuda")
    except Exception:
        return None
    n = driver.frames
    held = int(round(n * float(args.test_ratio)))
    base = driver.base_index(train_only=n - held)
    yaws = [float(v) for v in str(args.large_angle_yaws).split(",")
            if str(v).strip()]
    from live3dgsavatar.config import load_config
    from live3dgsavatar.data.flame_head import head_face_mask
    from live3dgsavatar.data.masks import head_ring
    _cfg = load_config()
    head_keep = head_face_mask(Path(str(_cfg.get("paths.flame_dir"))),
                               head_ring(_cfg))
    from live3dgsavatar.tracking import view_turn

    # 纯头：头转（与 GT 同语义）。复合拓扑：整体旋转（相机绕模型中心转），
    # 否则躯干留在原地，量的不是"模型侧面"。
    body = view_turn.is_body_rotation(scene)
    base_w2c = camera.w2c[0].detach().cpu()
    out: dict[str, dict] = {}
    ref_sharp = None
    for yaw in [0.0] + yaws:
        if body:
            pose = driver.turn(base, 0.0, 0.0)      # 恒等：拿基帧网格与权重
            verts = scene.append_static(pose.mesh.unsqueeze(0).cuda(), index=base)
            weight = pose.weight.unsqueeze(0).cuda()
            cam = view_turn.orbit_camera(scene, verts[0], base_w2c, yaw, 0.0,
                                         device="cuda")
        else:
            pose = driver.turn(base, yaw, 0.0)
            verts = scene.append_static(pose.mesh.unsqueeze(0).cuda(), index=base)
            weight = pose.weight.unsqueeze(0).cuda()
            cam = camera
        mesh = _mesh_from_head(scene, verts)
        with torch.no_grad():
            res = render_frame(avatar, avatar_rasterizer[0], mesh, weight, cam,
                               torch.zeros(1, 3, 1, 1, device="cuda"))
            ids = face_id_map(verts, _faces(scene), cam, glctx, flip_y=False)
        ids = ids[0] if ids.ndim == 3 else ids
        surf = (ids >= 0).cpu().numpy()
        ids_np = ids.detach().cpu().numpy()
        head_surf = np.zeros_like(surf)
        head_surf[surf] = head_keep[ids_np[surf]]
        alpha = res.alpha[0, 0].cpu().numpy()
        with torch.no_grad():
            front = render_frame(avatar, avatar_rasterizer[0], mesh, weight, cam,
                                 torch.zeros(1, 3, 1, 1, device="cuda"),
                                 frontface=True)
        alpha_front = front.alpha[0, 0].cpu().numpy()
        color = res.color[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        white = color + (1.0 - alpha[..., None])
        from live3dgsavatar.evaluation import HOLE_THRESHOLD
        filled = alpha > HOLE_THRESHOLD
        from live3dgsavatar.core.metrics import sharpness as _sharpness
        from live3dgsavatar.core.silhouette import silhouette_spike_pct
        sharp = float(_sharpness(color * 255.0, surf) or 0.0)
        if yaw == 0.0:
            ref_sharp = sharp
        out[f"{yaw:+.0f}"] = {
            "coverage": (float((alpha[surf] > HOLE_THRESHOLD).mean())
                         if surf.any() else 0.0),
            "hole": (float((alpha[surf] < HOLE_THRESHOLD).mean())
                     if surf.any() else 0.0),
            "hole_front": (float((alpha_front[surf] < HOLE_THRESHOLD).mean())
                           if surf.any() else 0.0),
            "back_comp": (float((alpha_front[surf] < HOLE_THRESHOLD).mean()
                                - (alpha[surf] < HOLE_THRESHOLD).mean())
                          if surf.any() else 0.0),
            "hole_head": (float((alpha[head_surf] < HOLE_THRESHOLD).mean())
                          if head_surf.any() else 0.0),
            "hole_head_front": (float((alpha_front[head_surf] < HOLE_THRESHOLD).mean())
                                if head_surf.any() else 0.0),
            "back_comp_head": (float((alpha_front[head_surf] < HOLE_THRESHOLD).mean()
                                     - (alpha[head_surf] < HOLE_THRESHOLD).mean())
                               if head_surf.any() else 0.0),
            "outside": float((filled & ~surf).sum()) / max(1, int(filled.sum())),
            "haze": float(((alpha > 0.05) & (alpha < 0.9)
                           & (white.mean(-1) < 0.9)).mean()),
            "spike": float(silhouette_spike_pct(res.alpha).mean()),
            "sharp": sharp,
            "sharp_rel": (sharp / ref_sharp) if ref_sharp else None,
            "area": int(filled.sum()),
        }
    return out


# 单模型渲染共用一个光栅化器（大角度指标复用）
avatar_rasterizer: list = [None]


def render_core(args, scene, frames: list[int], out_dir: Path,
                share_dir: Path | None = None, *, ply: Path | None = None,
                draw_angle: bool = True, consumer=None):
    """用本项目 `core/` 渲染一个模型。

    Args:
        ply: 要加载的 PLY；``None`` 时用 ``args.ply``（单模型兼容路径）。
        share_dir: 非 ``None`` 时额外落盘 PNG。图像总是留在内存里（拼视频用）。
        draw_angle: 单模型 showcase 时把角度写在图上；多模型由拼图标签统一写。
        consumer: 非 ``None`` 时每渲染完一批就调用
            `consumer(chunk, arr)`（`arr` 是 `[B,H,W,3] uint8`），并且**不保留**
            整段渲染图 —— 流式评估用（指标/视频在回调里做完就丢）。
    """
    import torch

    from live3dgsavatar.core.avatar import AvatarConfig
    from live3dgsavatar.core.io import load_ply
    from live3dgsavatar.core.render import (SimpleRasterizer, render_frame,
                                            render_gaussians)
    from live3dgsavatar.core.types import Camera, Mesh

    # 结构优先级：命令行显式 > PLY 内嵌的自描述 > 配置/默认值。
    # 训练产出的 PLY 自带 `gaussian_config`；参照实现写出的文件没有，
    # 这时回退到 `--tex-size` 等参数（默认取 configs/）。
    from live3dgsavatar.core.io.ply import read_embedded_config

    ply = Path(ply) if ply is not None else Path(args.ply)
    explicit = (args._explicit_tex_size or args._explicit_basis_in
                or args._explicit_basis_blend or args._explicit_mlp_hidden
                or args.no_weight_proj)
    embedded = None if explicit else read_embedded_config(ply)
    if embedded is not None:
        print(f"  结构  : 来自 PLY 内嵌（tex {embedded.tex_size}, "
              f"D {embedded.num_basis_in}, K {embedded.num_basis_blend}）")
        avatar = load_ply(ply, config=embedded, device="cuda")
        from live3dgsavatar.tracking.view_turn import mark_body
        mark_body(scene, avatar)
    else:
        if not explicit:
            print("  结构  : 该 PLY 未内嵌结构，回退到配置/默认值")
        cfg = AvatarConfig(tex_size=args.tex_size, num_basis_in=args.num_basis_in,
                           num_basis_blend=args.num_basis_blend,
                           mlp_hidden=tuple(args.mlp_hidden),
                           use_weight_proj=args.use_weight_proj)
        avatar = load_ply(ply, config=cfg, device="cuda")
    print(f"  结构  : tex {avatar.config.tex_size}  D {avatar.config.num_basis_in}  "
          f"K {avatar.config.num_basis_blend}  "
          f"hidden {avatar.config.mlp_hidden}  "
          f"proj {avatar.config.use_weight_proj}")
    w2c = torch.eye(4, dtype=torch.float32)
    w2c[:3, :3] = scene.R
    w2c[:3, 3] = scene.T
    w2c = w2c.unsqueeze(0)
    per_frame_w2c = getattr(scene, "w2c_list", None) is not None
    bg = torch.tensor(args.background, dtype=torch.float32, device="cuda")
    rasterizer = SimpleRasterizer()

    stages: dict[str, list[float]] = {"deform": [], "rasterize": []}
    haze_vals: list[float] = []
    spike_vals: list[float] = []

    def run_batch(idx: list[int]):
        mesh = _mesh_from_head(scene, scene.frames_tensor(idx, device="cuda"),
                               index=idx[0])
        # 逐帧内参/外参（多相机单目训练集）；单相机数据继续走全局广播。
        K = scene.intrinsics(idx, device="cuda")
        if per_frame_w2c:
            w2c_i = torch.stack(
                [scene.w2c_list[i].to("cuda") for i in idx], dim=0)
        else:
            w2c_i = w2c.expand(len(idx), 4, 4).contiguous()
        camera = Camera(K=K, w2c=w2c_i,
                        width=scene.width, height=scene.height).to("cuda")
        weight = scene.weights_tensor(idx, device="cuda")
        timings: dict[str, float] = {}
        if args.frontface:
            from live3dgsavatar.core.render.frontface import frontface_gaussians
            from live3dgsavatar.core.render import render_gaussians
            _t0 = time.perf_counter()
            with torch.no_grad():
                gs = avatar.deform(mesh, weight)
            _t1 = time.perf_counter()
            with torch.no_grad():
                gs = frontface_gaussians(gs, camera, mesh,
                                         avatar.binding_face_id)
                out = render_gaussians(gs, rasterizer, camera, bg)
            if args.profile:
                # 这条分支不经过 render_frame，timings 要自己填（评审四的
                # `--profile --frontface` KeyError）。
                timings["deform"] = _t1 - _t0
                timings["rasterize"] = time.perf_counter() - _t1
        else:
            out = render_frame(avatar, rasterizer, mesh, weight, camera, bg,
                               timings=timings if args.profile else None,
                               sync=bool(args.profile))
        if args.profile:
            stages["deform"].append(timings["deform"] / len(idx))
            stages["rasterize"].append(timings["rasterize"] / len(idx))
        # 白底可见暗雾：半透明（0.05<α<0.9）且叠到白底后仍偏暗的像素占比。
        # 这是"轮廓发虚/黑色薄雾"的正式量化（评审 A5），随报告一起落盘。
        with torch.no_grad():
            alpha = out.alpha[:, 0]
            gray = out.color.mean(dim=1)
            haze = ((alpha > 0.05) & (alpha < 0.9)
                    & (gray + (1.0 - alpha) < 0.9))
            for b in range(int(alpha.shape[0])):
                haze_vals.append(float(haze[b].float().mean()))
            from live3dgsavatar.core.silhouette import silhouette_spike_pct
            for v in silhouette_spike_pct(alpha):
                spike_vals.append(float(v))
        return out

    run_batch(frames[:1])                       # 预热
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    images: dict[int, np.ndarray] = {}
    per_frame_ms: list[float] = []
    total_frames = len(frames)
    # 进度：不打印的话，几百帧的渲染在终端里看起来就是"卡住"。
    # 每 10% 打一次，且随总帧数自适应（少帧时每帧都打太吵）。
    step = max(1, total_frames // 10)
    saver = _ImageSaver(share_dir) if share_dir is not None else None
    try:
        for start in range(0, len(frames), args.batch_size):
            if start % step == 0:
                print(f"  [render] {start}/{total_frames}", flush=True)
            chunk = frames[start:start + args.batch_size]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = run_batch(chunk)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            per_frame_ms.extend([dt / len(chunk)] * len(chunk))

            arr = (out.color.clamp(0, 1).permute(0, 2, 3, 1)
                   * 255).byte().cpu().numpy()
            for j, i in enumerate(chunk):
                if saver is not None:
                    saver.submit(i, arr[j])
                if consumer is None:
                    images[i] = arr[j]
            if consumer is not None:
                consumer(chunk, arr)
    finally:
        if saver is not None:
            saver.close()

    print(f"  [render] {total_frames}/{total_frames} 完成", flush=True)
    _fps = 1000.0 / np.asarray(per_frame_ms, dtype=np.float64).clip(min=1e-6)

    # PoseDriver 每次构造要 np.load 整个 196 MiB 跟踪文件（实测 0.93 s）。
    # 大角度/相机绕转/两套 showcase 共用同一个实例，失败只尝试一次。
    _driver: list = []

    def pose_driver():
        if not _driver:
            try:
                from live3dgsavatar.tracking.pose_drive import PoseDriver
                _driver.append(PoseDriver(Path(args.data), device="cpu",
                                          neck_skin=False))
            except Exception:
                _driver.append(None)
        return _driver[0]

    if args.large_angle:
        avatar_rasterizer[0] = rasterizer
        try:
            perf_large = _large_angle_metrics(avatar, scene, args,
                                              driver=pose_driver())
        except Exception as exc:                       # noqa: BLE001
            print(f"      [warn] 大角度指标跳过：{type(exc).__name__}: {exc}")
            perf_large = None
    else:
        perf_large = None
    if args.camera_orbit:
        try:
            perf_cam = _camera_orbit_metrics(avatar, scene, args,
                                             driver=pose_driver())
        except Exception as exc:                       # noqa: BLE001
            print(f"      [warn] 相机绕转指标跳过：{type(exc).__name__}: {exc}")
            perf_cam = None
    else:
        perf_cam = None
    perf = {
        "haze": (float(np.median(haze_vals)) if haze_vals else None),
        "spike": (float(np.median(spike_vals)) if spike_vals else None),
        "mean_ms_per_frame": float(np.mean(per_frame_ms)),
        "median_ms_per_frame": float(np.median(per_frame_ms)),
        "fps": 1000.0 / float(np.mean(per_frame_ms)),
        # 单次运行内的离散度；跨运行波动（GPU 频率/独占）不在其中（评审 C）
        "fps_median": float(np.median(_fps)),
        "fps_std": float(np.std(_fps)),
        "timing_note": "单次渲染遍历；warmup=1 帧；fps_std 是帧间离散度",
        "large_angle": perf_large,
        "camera_orbit": perf_cam,
        "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20,
        "batch_size": args.batch_size,
        "num_gaussian": int(avatar.num_gaussians),
        # 报告里写**实际加载**的结构，而不是 CLI 默认值（评审 A4）
        "structure": {
            "tex_size": int(avatar.config.tex_size),
            "num_basis_in": int(avatar.config.num_basis_in),
            "num_basis_blend": int(avatar.config.num_basis_blend),
            "mlp_hidden": list(avatar.config.mlp_hidden or ()),
            "use_weight_proj": bool(avatar.config.use_weight_proj),
        },
    }
    if args.profile:
        perf["stages_ms"] = {k: float(np.mean(v)) for k, v in stages.items() if v}
    showcase = None
    showcase_head = None
    if args.showcase:
        base = (int(args.showcase_frame) if args.showcase_frame is not None
                else _frontal_frame(scene, frames))
        args._showcase_frame_used = base
        from live3dgsavatar.tracking import view_turn

        if view_turn.is_body_rotation(scene):
            # 复合拓扑：相机绕模型转 与 头相对躯干转 是两张不同的图。
            showcase = render_showcase(
                args, scene, avatar, rasterizer, bg, base,
                draw_angle=draw_angle, turn_mode="camera",
                driver=pose_driver())
            showcase_head = render_showcase(
                args, scene, avatar, rasterizer, bg, base,
                draw_angle=draw_angle, turn_mode="head",
                driver=pose_driver())
        else:
            # 纯头：两个 turn_mode 都走 `driver.turn`，渲染结果逐像素相同，
            # 只有标签条不同 —— 只渲一次（head yaw），不再产出重复的拼图。
            showcase = render_showcase(
                args, scene, avatar, rasterizer, bg, base,
                draw_angle=draw_angle, turn_mode="head",
                driver=pose_driver())
            showcase_head = None
    return images, perf, showcase, showcase_head


def showcase_poses(n: int = 30) -> list[tuple[float, float]]:
    """展示轨迹：0 yaw → +40 → -40 → 0 → pitch +20 → -20。

    关键帧精确落在采样点上；段内用 smoothstep 缓动（每段起步/收尾都变慢）。
    返回 `(yaw, pitch)`。
    """
    keys = [(0.0, 0.0), (40.0, 0.0), (-40.0, 0.0), (0.0, 0.0),
            (0.0, 20.0), (0.0, -20.0), (0.0, 0.0)]
    n = max(len(keys), int(n))
    nseg = len(keys) - 1
    # 关键帧的帧号，例如 n=30 → [0, 6, 12, 18, 24, 29]
    idx = [round(j * (n - 1) / nseg) for j in range(nseg + 1)]
    out = []
    j = 0
    for i in range(n):
        while j < nseg - 1 and i > idx[j + 1]:
            j += 1
        span = max(1, idx[j + 1] - idx[j])
        f = (i - idx[j]) / span
        f = max(0.0, min(1.0, f))
        f = f * f * (3.0 - 2.0 * f)      # smoothstep：每段缓入缓出
        y0, p0 = keys[j]
        y1, p1 = keys[j + 1]
        out.append((y0 + (y1 - y0) * f, p0 + (p1 - p0) * f))
    return out

def render_showcase(args, scene, avatar, rasterizer, bg,
                    frame_idx: int, *, draw_angle: bool = True,
                    turn_mode: str = "camera",
                    driver=_AUTO) -> np.ndarray:
    """固定 10 个视角的 2x5 展示拼图（GT + 9 个 yaw）。

    第一排：GT、-15、-30、-45、-60
    第二排：0、+15、+30、+45、+60（上下按绝对值对齐）
    只渲染 9 张，不生成视频。

    `turn_mode="camera"` 是相机角度；`"head"` 是同一组 yaw 的**转头**，
    使用 `PoseDriver.turn(neck_skin=False)` 修改 blend 的 `[100:106]` rot6d，
    与 GT 驱动语义一致，不使用颈部 LBS。
    旧版参数用于 GT 头区 mask，必须与模型的 sidecar 一致。
    """
    import torch
    from PIL import Image, ImageDraw

    from live3dgsavatar.core.camera import (orbit_w2c_matrix, rotation_x,
                                            rotation_y)
    from live3dgsavatar.core.render import render_gaussians
    from live3dgsavatar.core.types import Camera, Mesh
    from live3dgsavatar.data.pose import rot6d_to_matrix

    mesh = _mesh_from_head(scene, scene.frames_tensor([frame_idx], device="cuda"))
    weight = scene.weights_tensor([frame_idx], device="cuda")
    K = scene.intrinsics([frame_idx], device="cuda")
    w2c_data = torch.eye(4, dtype=torch.float32)
    w2c_data[:3, :3] = scene.R
    w2c_data[:3, 3] = scene.T
    center = mesh.verts[0].mean(dim=0).detach().cpu()
    head_R = torch.from_numpy(
        rot6d_to_matrix(weight.detach().cpu().numpy()[:, 100:106])[0]).float()
    with torch.no_grad():
        gs = avatar.deform(mesh, weight)

    # 纯头模型：有 RDF 跟踪结果就按"头转"渲染（与 GT 语义一致）。
    # 复合拓扑模型：**整体旋转**（相机绕模型中心转），躯干跟着一起转 ——
    # 这是 GUI/showcase 的 3D 质量检查。unified 的渲染过程（头相对躯干）
    # 用 --head-turn：骨骼 neck LBS，躯干保持不动。
    from live3dgsavatar.tracking import view_turn

    head_turn = (turn_mode == "head")
    body = view_turn.is_body_rotation(scene) and not head_turn
    if driver is _AUTO:
        driver = None
        data_dir = getattr(args, "data", None)
        if data_dir is not None and (head_turn or not body):
            from live3dgsavatar.tracking.pose_drive import PoseDriver
            try:
                # head showcase 必须用 blend 的 rot6d/整头转；不用 neck LBS。
                driver = PoseDriver(Path(data_dir), neck_skin=False)
            except Exception:
                driver = None

    # 相机/转头两张图使用**同一组 yaw 值**，只改运动来源。
    yaws = (15.0, 30.0, 45.0, 60.0, 0.0, -15.0, -30.0, -45.0, -60.0)
    images = []
    for yaw in yaws:
        draw_gs = gs
        mesh_use = mesh
        if driver is not None:
            turned = driver.turn(frame_idx, yaw)
            # 头转只返回 FLAME 顶点；_mesh_from_head 内部补一次静态躯干。
            mesh_t = _mesh_from_head(
                scene, turned.mesh.unsqueeze(0).cuda(), index=frame_idx)
            mesh_use = mesh_t
            with torch.no_grad():
                draw_gs = avatar.deform(mesh_t, turned.weight.unsqueeze(0).cuda())
            cam = Camera(K=K, w2c=w2c_data.unsqueeze(0),
                         width=scene.width, height=scene.height).to("cuda")
        elif body:
            # 整体旋转：模型绕自身中心转，不与基帧头姿做任何补偿
            view = orbit_w2c_matrix(w2c_data, center, rotation_y(yaw))
            cam = Camera(K=K, w2c=view.unsqueeze(0),
                         width=scene.width, height=scene.height).to("cuda")
        else:
            # 纯头但没有 RDF：用"绝对头姿"抵消基帧头姿，避免残留 roll
            R_target = (rotation_x(0.0) @ rotation_y(yaw))[:3, :3]
            view = orbit_w2c_matrix(w2c_data, center, R_target @ head_R.T)
            cam = Camera(K=K, w2c=view.unsqueeze(0),
                         width=scene.width, height=scene.height).to("cuda")
        if getattr(args, "frontface", False):
            from live3dgsavatar.core.render.frontface import frontface_gaussians
            draw_gs = frontface_gaussians(draw_gs, cam, mesh_use,
                                          avatar.binding_face_id)
        out = render_gaussians(draw_gs, rasterizer, cam, bg)
        arr = (out.color.clamp(0, 1).permute(0, 2, 3, 1) * 255).byte()
        images.append(np.asarray(Image.fromarray(arr[0].cpu().numpy())))

    # GT 使用与评测相同的 alpha 合成背景，避免把采集白墙带进拼图。
    gt = load_gt(args, [frame_idx])
    if gt is not None and frame_idx in gt:
        gt_rgb, _ = gt[frame_idx]
        gt_img = gt_rgb.astype(np.uint8)
    else:
        gt_img = np.zeros((scene.height, scene.width, 3), np.uint8)
    prefix = "head yaw" if head_turn else "camera yaw"
    tiles = [(f"GT {frame_idx:05d}", gt_img)] + [
        (f"{prefix} {yaw:+.0f}", img) for yaw, img in zip(yaws, images)]

    # 相机绕转：5x2 拼图；头转（--head-turn）：GT + 0/30/60/90 一行。
    cols = 5 if len(tiles) == 10 else len(tiles)
    rows = (len(tiles) + cols - 1) // cols
    order = list(range(len(tiles)))
    from PIL import Image as _Image, ImageDraw as _ImageDraw
    tile_w, tile_h = scene.width, scene.height
    gap = 4
    from live3dgsavatar.evaluation.annotate import label_font
    font = label_font()
    label_h = 34
    canvas = _Image.new("RGB", (tile_w * cols + gap * (cols - 1),
                                (tile_h + label_h) * rows + gap * (rows - 1)),
                        (10, 11, 14))
    draw = _ImageDraw.Draw(canvas)
    for n, idx in enumerate(order):
        row, col = divmod(n, cols)
        x = col * (tile_w + gap)
        y = row * (tile_h + label_h + gap)
        label, img = tiles[idx]
        draw.text((x + 6, y + 4), label, fill=(232, 234, 240), font=font)
        canvas.paste(_Image.fromarray(img), (x, y + label_h))
    return np.asarray(canvas)



def stratified_indices(yaws, budget: int | None, *,
                       edges: tuple[float, ...] = DEFAULT_YAW_EDGES
                       ) -> list[int]:
    """按 `(|yaw| 分桶 × 正负)` 分层取帧，返回**升序全局帧号**。

    训练用全量帧之后，评测要回答的不再是"留出集上好不好"，而是"各个角度
    分别好不好"。均匀抽样会让样本多的小角度主导结果，所以这里按格均衡：

    - 每个非空格先给 `budget / 格数` 个名额（不超过该格帧数）；
    - 预算有余时按格顺序补满；
    - 预算 < 格数时在格序列上等距挑，保证覆盖大角度而不是只取正脸。

    整格全取时返回该格全部帧，因此 `budget >= 总帧数` 等价于全量。
    """
    import numpy as np

    y = np.asarray(yaws, dtype=np.float64).reshape(-1)
    total = int(y.size)
    if total == 0:
        return []
    budget = total if budget is None or int(budget) < 0 else min(int(budget), total)
    if budget >= total:
        return list(range(total))
    bounds = [float(e) for e in edges]
    cells: dict[tuple[int, int], list[int]] = {}
    signed = y >= 0
    for i in range(total):
        key = (int(np.searchsorted(bounds, abs(float(y[i])), side="right")),
               0 if signed[i] else 1)          # 0 = 正侧，1 = 负侧
        cells.setdefault(key, []).append(i)
    keys = sorted(cells)
    if not keys:
        return []
    if budget < len(keys):
        # 预算比格数还少：在格序列上等距挑，避免只覆盖小角度。
        pick = np.linspace(0, len(keys) - 1, budget).round().astype(int)
        return sorted(int(cells[keys[j]][0]) for j in sorted(set(pick.tolist())))

    quota = max(1, budget // len(keys))
    chosen: list[int] = []
    taken: set[int] = set()
    for key in keys:
        idx = cells[key]
        take = min(len(idx), quota)
        if take >= len(idx):
            picked = idx
        else:
            pos = np.linspace(0, len(idx) - 1, take).round().astype(int)
            picked = [idx[p] for p in sorted(set(pos.tolist()))]
        for i in picked:
            if i not in taken:
                taken.add(i)
                chosen.append(i)
    # 预算没用满（小角度格塞不下）：按格顺序补，格内仍等距。
    for key in keys:
        if len(chosen) >= budget:
            break
        idx = [i for i in cells[key] if i not in taken]
        need = min(budget - len(chosen), len(idx))
        if need <= 0:
            continue
        pos = np.linspace(0, len(idx) - 1, need).round().astype(int)
        for p in sorted(set(pos.tolist())):
            taken.add(idx[p])
            chosen.append(idx[p])
    return sorted(chosen)


def select_indices(total: int, frames: int | None, mode: str, *,
                   seed: int = 0, offset: int = 0,
                   test_ratio: float = 0.3,
                   yaws=None) -> list[int]:
    """按取帧方式返回**全局帧号**列表。

    - `all`（默认）：全部帧；`frames` 限定时沿时间轴等距取（覆盖整段）
    - `stratified`：按 `(|yaw| 桶 × 正负)` 分层（见 `stratified_indices`），
      需要 `yaws`；缺 `yaws` 时退回 `all`
    - `head`   ：从 `offset` 开始连续取（`--frame-offset` 只在这里生效）
    - `tail`   ：取最后 n 帧
    - `random` ：全片随机取 n 帧（`seed` 固定则可复现）
    - `heldout`：旧口径，取末尾 `test_ratio`（全量训练后不再代表泛化）

    `frames` 为 ``None`` 或 `-1` 时表示全部。
    """
    import numpy as np

    total = int(total)
    n = total if frames is None or int(frames) < 0 else min(int(frames), total)
    if mode == "stratified" and yaws is not None:
        return stratified_indices(yaws, n)
    if mode in ("all", "stratified"):
        # `stratified` 但拿不到头姿：退回按时间轴等距（不是"返回全部帧"，
        # 否则 `--frames` 会静默失效；也不是退回 head，那会只评开头一段）。
        if n >= total:
            return list(range(total))
        pos = np.linspace(0, total - 1, n).round().astype(int)
        return sorted({int(i) for i in pos})
    if mode == "heldout":
        ratio = float(test_ratio)
        if not 0.0 <= ratio < 1.0:
            raise ValueError(f"test_ratio 应在 [0,1)，实际 {ratio}")
        k = int(round(total * ratio))
        if ratio > 0 and k == 0 and total > 1:
            k = 1
        k = min(k, total - 1) if total > 1 else 0
        start = total - k
        return list(range(start, start + min(n, k)))
    if mode == "tail":
        return list(range(total - n, total))
    if mode == "random":
        rng = np.random.default_rng(int(seed))
        return sorted(int(i) for i in rng.choice(total, size=n, replace=False))
    start = max(0, min(int(offset), total))
    return list(range(start, min(total, start + n)))


def load_gt(args, frames: list[int], offset: int = 0, *, files=None):
    """读取数据集原图（RGBA）。返回 `{i: (rgb HxWx3, mask HxW bool)}`。

    `frames` 是**场景内的下标**（0..n-1），`offset` 是它们在数据集里的起始
    帧号。GT 文件必须按 `offset + i` 取，否则 `--frame-offset` 会把
    "渲染第 2513 帧"和"原图第 0 帧"相比。
    """
    from PIL import Image

    from live3dgsavatar.data.rgba import composite_rgba_uint8

    if not args.gt_dir.is_dir():
        return None
    if files is None:
        files = sorted(args.gt_dir.iterdir())
    out = {}
    for i in frames:
        gid = int(offset) + int(i)
        if gid < 0 or gid >= len(files):
            continue
        arr = np.array(Image.open(files[gid]))
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[2] == 4:
            # 与训练/前端共用同一份 alpha 合成；软边保留发丝。
            rgb, mask = composite_rgba_uint8(
                arr, getattr(args, "background", [0, 0, 0]))
            out[i] = (rgb, mask)
        else:
            # 白底图没有 alpha：把"接近纯白"的像素当背景。
            # 这不是完美的抠图，但足以把 PSNR 限制在前景区域。
            fg = arr[..., :3].min(axis=-1) < 250
            out[i] = (arr[..., :3], fg)
    return out or None


def _metric_mask_spec(args, models, cfg):
    """指标的 mask 口径：命令行 > 模型记录 > 默认 surface。"""
    from live3dgsavatar.data.masks import MaskSpec, read_mask_record

    if getattr(args, "mask", None) is not None:
        kind = str(args.mask)
        default = 0 if kind == "head" else 12
        return MaskSpec(kind=kind,
                        dilate=int(args.mask_dilate if args.mask_dilate is not None
                                   else default))
    models_dir = Path(str(cfg.get("paths.models_dir", "models")))
    for m in models:
        work = m.get("work_name")
        if work:
            work_dir = models_dir / str(cfg.get("subject", "")) / work
            # 复合拓扑（static_mesh）必须看全图；旧模型没有 mask.json 时靠这条。
            if (work_dir / "static_mesh.npz").is_file():
                return MaskSpec(kind="full", dilate=12)
            record = read_mask_record(work_dir)
            if record is not None:
                dilate = (int(args.mask_dilate) if getattr(args, "mask_dilate", None)
                          else record.dilate)
                return MaskSpec(kind=record.kind, dilate=dilate)
    return MaskSpec()


def _metric_masker(args, models, cfg):
    """指标 mask 的逐帧读取器；返回 `(masker 或 None, 说明)`。

    `masker=None` 表示退回全图前景（未启用或数据缺 mask）。流式 eval 在
    渲染前建一次，逐批 `_mask_gt`；非流式路径直接用它。
    """
    from live3dgsavatar.data.masks import FrameMasks, mask_filename

    spec = _metric_mask_spec(args, models, cfg)
    if not spec.enabled:
        return None, "全图前景"
    data_dir = Path(getattr(args, "data", "") or "")
    masker = FrameMasks.open(data_dir, spec)
    if masker is None:
        print(f"      [warn] 缺 {data_dir / mask_filename(spec.kind)}，"
              f"指标退回全图前景；先跑 python scripts/build_dataset.py "
              f"--from {data_dir}", flush=True)
        return None, "全图前景"
    return masker, spec.describe()


def _mask_gt(gt, masker):
    """把指标 mask（训练同源）∩ 到 GT 前景上；`masker=None` 原样返回。"""
    if masker is None or gt is None:
        return gt
    out = {}
    for index, (rgb, mask) in gt.items():
        if 0 <= int(index) < len(masker):
            mask = mask & masker.mask(int(index))[0, 0].numpy()
        out[int(index)] = (rgb, mask)
    return out


def _frame_yaws(scene) -> np.ndarray | None:
    """`[N]` 逐帧 yaw（度，带符号）；缺驱动参数时返回 `None`（只跳过按角度分桶）。

    与 `data.pose.head_yaw` 同一份定义（训练/修复图/评测共用），这里不重推。
    失败**不报错**：分桶是附加指标，不该让整次评测失败。
    """
    try:
        from live3dgsavatar.data.pose import head_yaw

        total = int(scene.total_frames)
        loaded = len(getattr(scene, "frames", ()) or ())
        if loaded < total:
            # 帧下标按全局帧号索引，只载入前几帧时无法对齐 → 宁可降级。
            print(f"      [warn] 场景只载入 {loaded}/{total} 帧，"
                  f"跳过按角度分桶与分层取帧", flush=True)
            return None
        weights = scene.weights_tensor(list(range(total)), device="cpu")
        return head_yaw(weights.numpy())
    except Exception as exc:                          # noqa: BLE001
        print(f"      [warn] 算不出帧头姿，跳过按角度分桶："
              f"{type(exc).__name__}: {exc}", flush=True)
        return None


def _evaluate_images(images: dict[int, np.ndarray], gt, args, yaws=None):
    """单个模型：汇总质量 + 逐帧指标（视频标签用）。

    `yaws` 给出时额外按 |yaw| 分桶（修复图/大角度补全只看得到这一栏）。
    """
    if gt is None:
        return None, None
    quality, per_frame = evaluate_sequence(
        images, gt, yaws=yaws,
        no_lpips=bool(getattr(args, "no_lpips", False)),
        lpips_frames=getattr(args, "lpips_frames", None))
    if per_frame:
        quality["per_frame"] = [per_frame[i] for i in sorted(per_frame)]
    if not args.no_lpips and "lpips" not in quality:
        print("      [warn] LPIPS 不可用（缺 lpips 或权重），已跳过",
              flush=True)
    return quality, per_frame


# ----------------------------------------------------------------- 主流程 --


class _VideoSink:
    """流式对比视频：渲染/评估逐批推进，不在内存里攒整段帧。

    imageio 可用时逐帧 append（mp4/H.264）；不可用时退回内存缓冲 + WebP
    （旧行为，帧数很大时这里仍会占内存，但没有更好的无损降级）。
    """

    def __init__(self, path: Path, fps: float) -> None:
        self.path = Path(path)
        self.fps = max(1.0, float(fps))
        try:
            import imageio.v2 as iio
        except Exception:                               # noqa: BLE001
            iio = None
        self._iio = iio
        self._writer = None
        self._frames: list[np.ndarray] = []
        self.count = 0

    def append(self, frame) -> None:
        if self._iio is not None and self._writer is None:
            real = self.path.with_suffix(".mp4")
            real.parent.mkdir(parents=True, exist_ok=True)
            try:
                self._writer = self._iio.get_writer(
                    str(real), fps=self.fps, codec="libx264", quality=8,
                    macro_block_size=1)
            except Exception:                           # noqa: BLE001
                self._iio = None
        if self._writer is not None:
            self._writer.append_data(frame)
        else:
            self._frames.append(frame)
        self.count += 1

    def close(self) -> Path | None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
            return self.path.with_suffix(".mp4") if self.count else None
        if not self._frames:
            return None
        from PIL import Image

        real = self.path.with_suffix(".webp")
        real.parent.mkdir(parents=True, exist_ok=True)
        images = [Image.fromarray(np.ascontiguousarray(f)) for f in self._frames]
        images[0].save(real, save_all=True, append_images=images[1:],
                       duration=int(1000 / self.fps), loop=0, quality=90)
        self._frames.clear()
        return real


def _multicam_cameras(data_dir: Path) -> tuple[Path, list[Path]] | None:
    """发现 `<dataset>/test/<camera>/`；没有 test 或多相机目录返回 None。"""
    root = Path(data_dir) / MULTICAM_TEST_DIR
    if not root.is_dir():
        return None
    dirs = [p for p in sorted(root.iterdir(), key=lambda q: q.name)
            if p.is_dir() and (p / "render_inputs.npz").is_file()]
    if not dirs:
        return None
    return root, dirs


def _multicam_aggregate(reports: list[dict]) -> dict:
    """把每台相机 report 的 per_frame 指标合成一个全相机总览。"""
    works: list[str] = []
    for rep in reports:
        for m in rep.get("models") or []:
            name = str(m.get("work_name"))
            if name not in works:
                works.append(name)
    out: dict = {}
    for work in works:
        values: dict[str, list[float]] = {"psnr": [], "ssim": [], "lpips": []}
        for rep in reports:
            for m in rep.get("models") or []:
                if str(m.get("work_name")) != work:
                    continue
                q = m.get("quality") or {}
                for fr in q.get("per_frame") or []:
                    for key in ("psnr", "ssim", "lpips"):
                        value = fr.get(key)
                        if value is not None:
                            values[key].append(float(value))
        entry = {}
        for key, vals in values.items():
            if vals:
                entry[key] = {
                    "median": round(float(np.median(vals)), 4),
                    "mean": round(float(np.mean(vals)), 4),
                    "n": len(vals),
                }
        out[work] = entry
    return out


def _print_multicam_table(cameras: list[dict], aggregate: dict) -> None:
    """在终端末尾打印紧凑的逐相机结果，避免在长日志里翻找。"""
    frames = sum(int(c.get("frames", 0)) for c in cameras)
    for work in aggregate:
        print(f"\n[多相机测试集] {work}（{len(cameras)} 台，共 {frames} 帧）")
        print(f"  {'相机':<8s} {'帧':>4s} {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>7s}")
        for cam in cameras:
            m = (cam.get("metrics") or {}).get(work) or {}
            ps = (m.get("psnr_masked") or {}).get("median")
            ss = (m.get("ssim") or {}).get("median")
            lp = (m.get("lpips") or {}).get("median")
            def fmt(value, digits):
                return "-" if value is None else f"{float(value):.{digits}f}"
            print(f"  {cam.get('name', '?'):<8s} "
                  f"{int(cam.get('frames', 0)):>4d} "
                  f"{fmt(ps, 2):>7s} {fmt(ss, 4):>7s} {fmt(lp, 4):>7s}")
        q = aggregate.get(work) or {}
        for label, key in (("中位", "median"), ("均值", "mean")):
            ps = (q.get("psnr") or {}).get(key)
            ss = (q.get("ssim") or {}).get(key)
            lp = (q.get("lpips") or {}).get(key)
            print(f"  {label:<8s} {'':>4s} "
                  f"{fmt(ps, 2):>7s} {fmt(ss, 4):>7s} {fmt(lp, 4):>7s}")


def _run_multicam(args, cfg, out_root: Path) -> dict | None:
    """若 `<dataset>/test/` 存在，逐相机全量评测（相机内 frame_mode=all）。"""
    if getattr(args, "_skip_multicam", False) or not getattr(args, "multicam", True):
        return None
    found = _multicam_cameras(args.data)
    if found is None:
        return None
    test_root, dirs = found
    meta: dict[str, dict] = {}
    manifest = test_root / "manifest.json"
    if manifest.is_file():
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            meta = {str(c.get("name")): c for c in payload.get("cameras", [])
                    if c.get("name")}
        except (OSError, ValueError):
            meta = {}
    print(f"\n[multicam] 发现多相机测试集：{test_root}（{len(dirs)} 台相机）",
          flush=True)
    reports: list[dict] = []
    cameras: list[dict] = []
    for cam_dir in dirs:
        sub = copy.copy(args)
        sub.data = cam_dir
        sub.gt_dir = cam_dir / str(cfg.get("paths.image_subdir", "images"))
        sub.dataset = f"{args.dataset}/{MULTICAM_TEST_DIR}/{cam_dir.name}"
        sub.output_dir = out_root / "multicam" / cam_dir.name
        # 和训练 root 使用同一取帧规则/预算（默认 stratified），不强制全量。
        for key in ("frames", "frame_mode", "frame_offset",
                    "test_ratio", "seed"):
            setattr(sub, key, getattr(args, key))
        # 多相机测试只做逐帧重建指标：不重复跑大角度/相机绕转/视频。
        sub.large_angle = False
        sub.camera_orbit = False
        sub.showcase = False
        sub.save_video = False
        sub.save_images = False
        sub.profile = False
        sub.multicam = False
        sub._skip_multicam = True
        # 多相机子评测的完整报告已经写盘；终端只保留一行摘要 + 末尾总表。
        sub_out = io.StringIO()
        with redirect_stdout(sub_out):
            code = run(sub, cfg)
        if code != 0:
            tail = "\n".join(sub_out.getvalue().splitlines()[-8:])
            if tail:
                print(tail, file=sys.stderr)
            print(f"  [multicam] {cam_dir.name} 失败（exit {code}）",
                  file=sys.stderr)
        report_path = sub.output_dir / "report.json"
        rep = {}
        if report_path.is_file():
            try:
                rep = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                rep = {}
        if rep:
            reports.append(rep)
        metrics = {}
        for m in rep.get("models") or []:
            q = m.get("quality") or {}
            metrics[str(m.get("work_name"))] = {
                key: q.get(key) for key in ("psnr_masked", "ssim", "lpips")
                if q.get(key) is not None
            }
        cm = meta.get(cam_dir.name, {})
        if rep:
            q0 = (rep.get("models") or [{}])[0].get("quality") or {}
            ps = (q0.get("psnr_masked") or {}).get("median")
            ss = (q0.get("ssim") or {}).get("median")
            lp = (q0.get("lpips") or {}).get("median")
            def _fmt(value, digits):
                return "-" if value is None else f"{float(value):.{digits}f}"
            print(f"  [multicam] {cam_dir.name}: {rep.get('num_frames', 0)} 帧  "
                  f"PSNR {_fmt(ps, 2)}  SSIM {_fmt(ss, 4)}  "
                  f"LPIPS {_fmt(lp, 4)}", flush=True)
        cameras.append({
            "name": cam_dir.name,
            "camera_index": cm.get("camera_index"),
            "camera_id": cm.get("camera_id"),
            "frames": int(rep.get("num_frames", 0)) if rep else 0,
            "exit": int(code),
            "report": str(report_path.relative_to(out_root)) if rep else None,
            "metrics": metrics,
        })
    aggregate = _multicam_aggregate(reports)
    print(f"[multicam] {len(cameras)} 台相机完成；"
          f"逐相机 report 在 {out_root / 'multicam'}/<camera>/report.json",
          flush=True)
    return {
        "test_dir": str(test_root),
        "num_cameras": len(cameras),
        "cameras": cameras,
        "aggregate": aggregate,
    }


def run(args, cfg) -> int:
    print(f"渲染测试 —— {args.subject}/{args.work_name}")
    print(f"  model = {args.ply}")
    print(f"  data  = {args.data}")
    print(f"  数据集: {args.dataset}")
    frames_text = "全部" if args.frames < 0 else f"{args.frames} 帧"
    offset_note = (f"起始 {args.frame_offset}" if args.frame_mode == "head"
                   else f"{args.frame_mode}，frame-offset 仅 head 生效")
    print(f"  配置  : {frames_text}（{offset_note}）, "
          f"batch={args.batch_size}, {args.tex_size} tex, "
          f"D={args.num_basis_in}, K={args.num_basis_blend}")
    print(f"  产物  : {args.output_dir}")

    if args.dry_run:
        return _dry_run(args)

    import torch

    if not torch.cuda.is_available():
        print("[error] 渲染需要 GPU。可用 --dry-run 做无 GPU 自检。", file=sys.stderr)
        return 1
    t_start = time.perf_counter()

    from live3dgsavatar.data.scene import load_scene

    # 静态躯干（复合拓扑）已隔离到 experiments/torso；纯头 avatar 没有这一段。
    def resolve_static_mesh(_path):
        return None

    # ⚠️ 必须显式传 `data_dir`：`--dataset` 选的数据集与模型所属对象的
    # subject 不一定同名，而 `load_scene(cfg)` 只按 cfg 的 subject 找数据集 ——
    # 漏了这个参数就会"显示的是 A 数据集，实际渲染 B 数据集"。
    # 统一整段载入：三种取帧方式用同一套**全局下标**，GT 与渲染不会错位。
    # 帧数据很小（2863 帧约 175 MB），不值得为 head 模式单独优化。
    scene = load_scene(cfg, frames=-1, data_dir=args.data)
    total = scene.total_frames
    if (args.showcase_frame is not None
            and not 0 <= int(args.showcase_frame) < total):
        print(f"[error] --showcase-frame 越界：{args.showcase_frame}"
              f"（数据集共 {total} 帧）", file=sys.stderr)
        return 1
    # 逐帧头姿：既是分层取帧的输入，也用于分桶指标。与训练/修复图同一份定义，
    # 取不到时只降级（stratified→all、by_yaw 跳过），不中断评测。
    frame_yaws = _frame_yaws(scene)
    indices = select_indices(total, args.frames, args.frame_mode,
                             seed=args.seed, offset=args.frame_offset,
                             test_ratio=args.test_ratio, yaws=frame_yaws)
    n = len(indices)
    rng = (f"，范围 {indices[0]}–{indices[-1]}" if indices else "")
    print(f"  数据集: 共 {total} 帧，取 {n} 帧（{args.frame_mode}{rng}）",
          flush=True)

    # 背景按图像本身判定：带 alpha 的是实拍（用配置的黑底），
    # 纯 RGB 的多为白底合成图（用白底，否则 PSNR 全被背景吃掉）。
    if not args._explicit_background and not _images_have_alpha(args.gt_dir):
        args.background = [1.0, 1.0, 1.0]

    out_root = args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    share_dir = out_root / "images" if args.save_images else None
    if share_dir is not None:
        share_dir.mkdir(parents=True, exist_ok=True)
    stale = clean_previous_outputs(out_root, share_dir)
    if stale:
        print(f"  清理旧产物：{stale} 张", flush=True)

    # 指标 mask 口径与训练同源（模型记录 > 命令行 > 默认 surface）。
    # 提前建一次：流式与非流式共用，`mask_note` 写进报告。
    model_stubs = [{"work_name": w} for w in args.work_names]
    metric_masker, mask_note = _metric_masker(args, model_stubs, cfg)

    # 流式评估（单模型 + 有 GT）：渲染一批 → 解码同批 GT →
    # 算指标/拼视频 → 丢弃，内存不随帧数增长。多模型要同帧对比，
    # 仍走全量图像的路径。
    streaming = (not args._multi and args.gt_dir.is_dir())
    stream_acc = None
    video_sink = None
    gt_files = None
    consume = None
    if streaming:
        from live3dgsavatar.evaluation import SequenceAccumulator

        gt_files = sorted(args.gt_dir.iterdir())
        usable = [int(i) for i in indices if 0 <= int(i) < len(gt_files)]
        lpips_set = None
        lpips_n = getattr(args, "lpips_frames", None)
        if not args.no_lpips and lpips_n is not None:
            m = int(lpips_n)
            lpips_set = (set() if m == 0
                         else set(usable[::max(1, len(usable) // m)][:m]))
        stream_acc = SequenceAccumulator(yaws=frame_yaws,
                                         no_lpips=bool(args.no_lpips),
                                         lpips_indices=lpips_set)
        if args.save_video:
            video_sink = _VideoSink(out_root / "compare", args.video_fps)

        def consume(chunk, arr):
            gt_batch = load_gt(args, list(chunk), files=gt_files)
            gt_batch = _mask_gt(gt_batch, metric_masker)
            if not gt_batch:
                return
            for j, i in enumerate(chunk):
                item = gt_batch.get(int(i))
                if item is None:
                    continue
                stream_acc.add(int(i), arr[j], *item)
                if video_sink is None:
                    continue
                stats = stream_acc.per_frame.get(int(i), {})
                parts = []
                if stats.get("psnr") is not None:
                    parts.append(f"PSNR {stats['psnr']:.2f}")
                if stats.get("ssim") is not None:
                    parts.append(f"SSIM {stats['ssim']:.4f}")
                if stats.get("lpips") is not None:
                    parts.append(f"LPIPS {stats['lpips']:.4f}")
                video_sink.append(compose_pair(
                    item[0], arr[j], f"target {int(i):05d}",
                    f"render {int(i):05d} | " + " | ".join(parts)))

    # 逐个模型渲染。一次只把一套模型放上 GPU，渲染完释放显存；
    # 图像留在内存里，后面统一做指标、拼视频。
    models: list[dict] = []
    images_root = out_root / "images" if share_dir is not None else None
    for k, name in enumerate(args.work_names):
        print(f"\n  [model {k + 1}/{len(args.work_names)}] {name}", flush=True)
        model_share = None
        if images_root is not None:
            model_share = (images_root / name) if args._multi else images_root
            model_share.mkdir(parents=True, exist_ok=True)
        draw_angle = not args._multi
        # 每个 work 的复合拓扑可能不同（躯干环数/拟合版本不同）；不能复用
        # 主模型的 scene。只有静态段面数一致时才复用，否则按本 work 重载。
        scene_model = scene
        static_path = resolve_static_mesh(Path(args.plies[k]).parent)
        cur_static = scene.static
        cur_faces = 0 if cur_static is None else int(cur_static.num_faces)
        want_faces = 0
        if static_path is not None:
            raise SystemExit(
                "[error] 复合拓扑（static_mesh）已隔离到 experiments/torso；"
                "纯头 avatar 不支持该模型")
        if (static_path is None) != (cur_static is None) or cur_faces != want_faces:
            cfg.set("work_name", name)
            scene_model = load_scene(cfg, frames=-1, data_dir=args.data,
                                     static_mesh=static_path)
        model_images, model_perf, model_showcase, model_showcase_head = render_core(
            args, scene_model, indices, out_root, model_share,
            ply=args.plies[k], draw_angle=draw_angle,
            consumer=(consume if (streaming and k == 0) else None))
        if scene_model is not scene:
            del scene_model
        models.append({
            "work_name": name,
            "model_path": str(args.plies[k]),
            "model_config": (str(args.model_configs[k])
                             if args.model_configs[k] else None),
            "images": model_images,
            "perf": model_perf,
            "showcase": model_showcase,
            "showcase_head": model_showcase_head,
        })
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    primary = models[0]
    perf = primary["perf"]
    env = {"python": sys.version.split()[0], "torch": torch.__version__,
           "cuda": torch.version.cuda}
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
    model_params = [{
        "work_name": m["work_name"],
        "model_path": m["model_path"],
        "model_config": m["model_config"],
    } for m in models]
    params = {
        "command": args._command,
        "model_path": primary["model_path"],
        "model_config": primary["model_config"],
        "models": model_params,
        # 实际加载的结构（每个模型一份），CLI 默认值不再冒充
        "model_structure": primary["perf"].get("structure", {}),
        "model_structure_per_model": [
            {"work_name": m["work_name"],
             "num_gaussian": m["perf"].get("num_gaussian"),
             **m["perf"].get("structure", {})} for m in models],
        # 溯源：报告必须能落回具体 commit / 文件 / 口径版本（评审 A3/A4/C）
        "provenance": _provenance(
            models, background=args.background, mask_note=mask_note),
        # 评测口径：留出集同时用于选模型和报数，必须写明（评审 A1）
        "evaluation": {
            "test_split": f"last {args.test_ratio:.0%} (heldout)",
            "selection_split": (f"last {args.test_ratio:.0%} (same frames; "
                                "early-stop / model_best)"),
            "selection_metric": "score = PSNR + 50*SSIM + 50*(1-LPIPS)"
                                "（训练期监控集：全量帧里的等间隔抽样，"
                                "不代表泛化；三个训练入口一致）",
            "note": "训练用全量帧，评测按 --frame-mode 取帧；整体指标只覆盖"
                    "本次评测的 frames.count 帧，逐角度看 quality.by_yaw。"
                    "配置间比较请用同一取帧方式、同一选择规则与同一指标版本",
        },
        "dataset_dir": str(args.data),
        "gt_dir": str(args.gt_dir),
        "frames": {
            "mode": args.frame_mode,
            "count": n,
            "indices": indices,
            "range": ([indices[0], indices[-1]] if indices else []),
            "test_ratio": args.test_ratio,
            "seed": args.seed,
            "offset": args.frame_offset,
        },
        "render": {
            "background": args.background,
            "batch_size": args.batch_size,
            "video_fps": args.video_fps,
            "lpips": bool(not args.no_lpips and (
                args.lpips_frames is None or int(args.lpips_frames) > 0)),
            "lpips_frames": args.lpips_frames,
            "multi_model": bool(args._multi),
            "frontface": bool(args.frontface),
            "showcase": primary["showcase"] is not None,
            "showcase_head": primary["showcase_head"] is not None,
            "showcase_frame": getattr(args, "_showcase_frame_used", None),
            "showcase_frames": args.showcase_frames,
            "showcase_fps": args.showcase_fps,
        },
        "config": cfg.resolved(),
        "environment": env,
    }
    result = EvaluationReport(
        subject=args.subject, work_name=args.work_name, dataset=args.dataset,
        num_frames=n, dataset_frames=total,
        width=scene.width, height=scene.height,
        perf=perf, params=params,
        extra={"model_path": primary["model_path"],
               "model_count": len(models),
               "models": [m["work_name"] for m in models],
               "frame_mode": args.frame_mode,
               "frame_range": ([indices[0], indices[-1]]
                               if indices else []),
               "test_ratio": args.test_ratio,
               "showcase_frames": 8 if primary["showcase"] is not None else 0})
    report: dict = result.to_dict()

    video_path = None
    if streaming:
        quality, per_frame = stream_acc.finish()
        if quality:
            quality["haze"] = {"median": models[0]["perf"].get("haze")}
            quality["spike"] = {"median": models[0]["perf"].get("spike")}
            if per_frame:
                quality["per_frame"] = [per_frame[i] for i in sorted(per_frame)]
        models[0]["quality"] = quality
        models[0]["per_frame"] = per_frame
        if not args.no_lpips and (not quality or "lpips" not in quality):
            print("      [warn] LPIPS 不可用（缺 lpips 或权重），已跳过",
                  flush=True)
        if video_sink is not None:
            video_path = video_sink.close()
            if video_path is not None:
                print(f"\n  对比视频：{video_path}（{video_sink.count} 帧，"
                      f"{args.video_fps:.0f} FPS；主模型均值 "
                      f"{models[0]['perf']['fps']:.0f} FPS）")
        print(f"  指标：逐批流式计算（{n} 帧，渲染图/GT 不驻留内存）",
              flush=True)
    else:
        print(f"  读取原图：{n} 张（解码 512² PNG，"
              f"约 {n * 14 / 1000:.0f} s）…", flush=True)
        gt = load_gt(args, indices)
        if gt is not None:
            gt = _mask_gt(gt, metric_masker)
            print(f"  原图就绪：{len(gt)} 张  mask: {mask_note or '全图前景'}",
                  flush=True)

        for m in models:
            quality, per_frame = _evaluate_images(m["images"], gt, args,
                                                  yaws=frame_yaws)
            if quality is not None:
                quality["haze"] = {"median": m["perf"].get("haze")}
                quality["spike"] = {"median": m["perf"].get("spike")}
            m["quality"] = quality
            m["per_frame"] = per_frame
            if gt is None:
                m["no_reference"] = summarize_no_reference(m["images"])
    report["models"] = [{
        "work_name": m["work_name"],
        "model_path": m["model_path"],
        "quality": m.get("quality"),
        "no_reference": m.get("no_reference"),
        "perf": m["perf"],
    } for m in models]
    if models[0].get("quality") is not None:
        report["quality"] = models[0]["quality"]
    else:
        report["no_reference"] = models[0].get("no_reference")

    if not streaming and gt is not None and args.save_video:
        # 对比视频：原图 | 模型1 | 模型2 | …；单模型保持原来的两格布局。
        # 逐帧拼、逐帧写（`write_video` 流式消费），不在内存里攒一整段视频。
        produced = 0

        def compare_frames():
            nonlocal produced
            for i in sorted(gt):
                ref_rgb, _ = gt[i]
                if args._multi:
                    panels = [(f"target {i:05d}", ref_rgb)]
                    for m in models:
                        item = (m.get("per_frame") or {}).get(i)
                        if item is None:
                            continue
                        parts = []
                        if item.get("psnr") is not None:
                            parts.append(f"PSNR {item['psnr']:.2f}")
                        if item.get("ssim") is not None:
                            parts.append(f"SSIM {item['ssim']:.4f}")
                        if item.get("lpips") is not None:
                            parts.append(f"LPIPS {item['lpips']:.4f}")
                        panels.append((f"{m['work_name']} | "
                                       + " | ".join(parts), m["images"][i]))
                    if len(panels) > 1:
                        produced += 1
                        yield compose_panels(panels)
                else:
                    item = (models[0].get("per_frame") or {}).get(i)
                    img = models[0]["images"].get(i)
                    if item is None or img is None:
                        continue
                    parts = [f"PSNR {item['psnr']:.2f}"]
                    if item["ssim"] is not None:
                        parts.append(f"SSIM {item['ssim']:.4f}")
                    if item["lpips"] is not None:
                        parts.append(f"LPIPS {item['lpips']:.4f}")
                    produced += 1
                    yield compose_pair(
                        ref_rgb, img, f"target {i:05d}",
                        f"render {i:05d} | " + " | ".join(parts))

        video_path = write_video(out_root / "compare", compare_frames,
                                 args.video_fps)
        if produced:
            print(f"\n  对比视频：{video_path}（{produced} 帧，"
                  f"{args.video_fps:.0f} FPS；主模型均值 {perf['fps']:.0f} FPS）")

    from PIL import Image
    showcase_path = None
    showcase_head_path = None
    showcase_grids = [(m["work_name"], m["showcase"]) for m in models
                      if m.get("showcase") is not None]
    head_grids = [(m["work_name"], m["showcase_head"]) for m in models
                  if m.get("showcase_head") is not None]
    if showcase_grids:
        paths = []
        if args._multi:
            for name, grid in showcase_grids:
                path = out_root / f"showcase_{name}.png"
                Image.fromarray(grid).save(path)
                paths.append(path)
            showcase_path = paths[0]
        else:
            showcase_path = out_root / "showcase.png"
            Image.fromarray(showcase_grids[0][1]).save(showcase_path)
        print(f"  展示拼图：{showcase_path}")
    if head_grids:
        paths = []
        if args._multi:
            for name, grid in head_grids:
                path = out_root / f"showcase_head_turn_{name}.png"
                Image.fromarray(grid).save(path)
                paths.append(path)
            showcase_head_path = paths[0]
        else:
            showcase_head_path = out_root / "showcase_head_turn.png"
            Image.fromarray(head_grids[0][1]).save(showcase_head_path)
        print(f"  展示拼图（转头角度）：{showcase_head_path}")

    report_path = out_root / "report.json"
    wall_s = time.perf_counter() - t_start
    perf["wall_s"] = float(wall_s)
    perf["end_to_end_fps"] = float(
        int(report["num_frames"]) * max(1, len(models)) / max(wall_s, 1e-6))
    if not getattr(args, "_skip_multicam", False):
        multicam = _run_multicam(args, cfg, out_root)
        if multicam is not None:
            report["multicam"] = multicam
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    _print_summary(report)
    _print_multi_summary(report)
    multicam = report.get("multicam")
    if multicam:
        _print_multicam_table(multicam.get("cameras", []),
                              multicam.get("aggregate", {}))
    print(f"\n  产物：{out_root}")
    print(f"    report.json  指标")
    if video_path is not None:
        print(f"    {video_path.name}  对比视频（原图 | 渲染，带逐帧指标）")
    if showcase_path is not None:
        print(f"    {showcase_path.name}  展示拼图")
    if showcase_head_path is not None:
        print(f"    {showcase_head_path.name}  转头角度展示拼图")
    if share_dir is not None:
        count = n * len(models)
        extra = "，按版本分子目录" if args._multi else ""
        print(f"    images/      渲染图（{count} 张{extra}）")
    return 0


def _print_summary(report: dict) -> None:
    sep = "=" * 78
    print(f"\n{sep}")
    head = f"{report['subject']}/{report['work_name']}"
    frames_info = (report.get("params") or {}).get("frames") or {}
    print(f"渲染测试报告 —— {head}，"
          f"{report['num_frames']} 帧，{report['width']}x{report['height']}")
    if frames_info:
        print(f"  取帧：{frames_info.get('mode')}，本次评测 "
              f"{frames_info.get('count')} 帧（数据集共 "
              f"{report.get('dataset_frames', '?')} 帧）"
              f"——整体指标只覆盖这 {frames_info.get('count')} 帧")
    print(sep)

    q = report.get("quality")
    if q:
        print("\n[重建质量]  vs 数据集原图")
        for label, key in (("PSNR（全图，参考）", "psnr_full"),
                           ("PSNR（mask 内）", "psnr_masked")):
            s = q.get(key)
            if s:
                print(f"  {label:24s} 中位 {s['median']:.2f} dB  "
                      f"最小 {s['min']:.2f} dB  (n={s['n']})")
        s = q.get("ssim")
        if s:
            print(f"  {'SSIM（mask 内）':24s} 中位 {s['median']:.4f}  "
                  f"最小 {s['min']:.4f}  (n={s['n']})")
        s = q.get("lpips")
        if s:
            print(f"  {'LPIPS（越低越好）':24s} 中位 {s['median']:.4f}  "
                  f"最大 {s['max']:.4f}  (n={s['n']})")
        s = q.get("max_abs_diff")
        if s:
            print(f"  {'max|Δ| (0-255)':24s} 中位 {s['median']:.0f}  "
                  f"最大 {s['max']:.0f}")
        sharp = q.get("sharpness")
        if sharp:
            r, g = sharp["render"], sharp["gt"]
            print(f"  {'锐度（梯度, 掩码内）':24s} 渲染 {r['median']:.2f} / "
                  f"原图 {g['median']:.2f}（比值 {sharp['ratio']:.2f}）")
        yaw_bins = q.get("by_yaw")
        if yaw_bins:
            print(f"  [按 |yaw| 分桶] 边界 {yaw_bins['edges']}°；"
                  f"括号内 +/− 为左右转头帧数")
            for label, item in yaw_bins["bins"].items():
                ps, ss = item.get("psnr_masked"), item.get("ssim")
                if not ps or not ss:
                    continue
                print(f"    {label:>7s}°  PSNR {ps['median']:.2f} dB  "
                      f"SSIM {ss['median']:.4f}  n={item['n']}"
                      f"  (+{item['n_pos']}/-{item['n_neg']})")
    else:
        nr = report.get("no_reference") or {}
        print("\n[无真值统计]  缺少数据集原图，只给出图像自身指标")
        for label, key, unit in (("前景占比", "foreground", "%.3f"),
                                 ("锐度（梯度）", "sharpness", "%.2f"),
                                 ("饱和度", "saturation", "%.1f"),
                                 ("截断比例", "clip_ratio", "%.3f")):
            s = nr.get(key)
            if s:
                print(f"  {label:24s} 中位 {unit % s['median']}  (n={s['n']})")

    p = report["perf"]
    print("\n[性能]")
    print(f"  {'平均耗时 (ms/帧)':28s} {p['mean_ms_per_frame']:.2f}")
    print(f"  {'中位耗时 (ms/帧)':28s} {p['median_ms_per_frame']:.2f}")
    print(f"  {'渲染吞吐 (FPS)':28s} {p['fps']:.1f}   "
          f"（只计 run_batch）")
    if p.get("end_to_end_fps") is not None:
        print(f"  {'端到端 (帧/s)':28s} {p['end_to_end_fps']:.2f}   "
              f"（含载入/解码/指标/视频，wall {p['wall_s']:.1f}s）")
    print(f"  {'峰值显存 (MiB)':28s} {p['peak_memory_mib']:.0f}")
    print(f"  {'批大小':28s} {p['batch_size']}")
    print(f"  {'高斯数':28s} {p['num_gaussian']}")
    stages = p.get("stages_ms")
    if stages:
        print("  [分阶段] ms/帧")
        for key, value in stages.items():
            print(f"    {key:26s} {value:.2f}")
    print()


def _print_multi_summary(report: dict) -> None:
    models = report.get("models") or []
    if len(models) < 2:
        return
    print("[多模型对比]  mask 内中位指标")
    print(f"  {'版本':28s} {'PSNR':>7s} {'SSIM':>8s} {'LPIPS':>8s} {'锐度比':>7s}")
    for m in models:
        q = m.get("quality") or {}
        psnr = q.get("psnr_masked") or q.get("psnr_full") or {}
        ssim = q.get("ssim") or {}
        lpips = q.get("lpips") or {}
        sharp = q.get("sharpness") or {}
        print(f"  {m['work_name']:28s} "
              f"{psnr.get('median', float('nan')):7.2f} "
              f"{ssim.get('median', float('nan')):8.4f} "
              f"{lpips.get('median', float('nan')):8.4f} "
              f"{sharp.get('ratio', float('nan')):7.3f}")
    print()


def _label_strip(width: int, text: str, height: int = 20):
    """面板上方的深色标签条（ASCII，避免字体依赖）。"""
    from PIL import Image, ImageDraw

    from live3dgsavatar.evaluation.annotate import label_font
    strip = Image.new("RGB", (width, height), (24, 26, 32))
    ImageDraw.Draw(strip).text((6, 4), text, fill=(230, 232, 238),
                               font=label_font())
    return strip


def compose_panels(panels: list[tuple[str, np.ndarray]],
                   strip_h: int = 34, gap: int = 4) -> np.ndarray:
    """任意多图横排：`[(标签, HxWx3 uint8)]`，每格上方带标签。"""
    from PIL import Image, ImageDraw

    if not panels:
        raise ValueError("compose_panels 需要至少一个 panel")
    tiles = [Image.fromarray(np.ascontiguousarray(img)) for _, img in panels]
    w, h = tiles[0].size
    canvas = Image.new("RGB", (w * len(tiles) + gap * (len(tiles) - 1),
                               h + strip_h), (10, 11, 14))
    from live3dgsavatar.evaluation.annotate import label_font
    draw = ImageDraw.Draw(canvas)
    for i, (tile, (label, _)) in enumerate(zip(tiles, panels)):
        x = i * (w + gap)
        draw.text((x + 6, 4), label, fill=(232, 234, 240), font=label_font())
        canvas.paste(tile, (x, strip_h))
    return np.asarray(canvas)


def compose_pair(left: np.ndarray, right: np.ndarray,
                 left_label: str, right_label: str,
                 strip_h: int = 34, gap: int = 4) -> np.ndarray:
    """左=原图、右=渲染，一格一条标签，返回 `HxWx3` uint8（拼视频用）。"""
    from PIL import Image, ImageDraw

    tiles = [Image.fromarray(np.ascontiguousarray(x)) for x in (left, right)]
    w, h = tiles[0].size
    from live3dgsavatar.evaluation.annotate import label_font
    canvas = Image.new("RGB", (w * 2 + gap, h + strip_h), (10, 11, 14))
    draw = ImageDraw.Draw(canvas)
    for i, (tile, text) in enumerate(zip(tiles, (left_label, right_label))):
        x = i * (w + gap)
        draw.text((x + 6, 4), text, fill=(232, 234, 240), font=label_font())
        canvas.paste(tile, (x, strip_h))
    return np.asarray(canvas)


def write_video(path: Path, frames, fps: float) -> Path:
    """把拼好的帧写成视频。

    `frames` 可以是列表，也可以是**返回可迭代对象的函数**（流式：一次只
    持一帧，失败时能重新取一遍）。优先 `imageio`（mp4/H.264）；没装或编码
    失败时退化为**动图 WebP**（PIL 直接写，浏览器可播放）。
    """
    def source():
        return frames() if callable(frames) else frames

    if not callable(frames) and not frames:
        return path
    fps = max(1.0, float(fps))
    try:
        import imageio.v2 as iio
    except Exception:                                   # noqa: BLE001
        iio = None
    if iio is not None:
        real = path.with_suffix(".mp4")
        real.parent.mkdir(parents=True, exist_ok=True)
        writer = None
        wrote = 0
        try:
            writer = iio.get_writer(str(real), fps=fps, codec="libx264",
                                    quality=8, macro_block_size=1)
            for frame in source():
                writer.append_data(frame)
                wrote += 1
            writer.close()
            writer = None
            if wrote:
                return real
            real.unlink(missing_ok=True)                # 空视频不留文件
            return path
        except Exception:                               # noqa: BLE001
            if writer is not None:
                try:
                    writer.close()
                except Exception:                       # noqa: BLE001
                    pass
            real.unlink(missing_ok=True)

    from PIL import Image

    real = path.with_suffix(".webp")
    real.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(np.ascontiguousarray(f)) for f in source()]
    if not images:
        return path
    images[0].save(real, save_all=True, append_images=images[1:],
                   duration=int(1000 / fps), loop=0, quality=90)
    return real


def write_comparison(path: Path, panels) -> None:
    """一排多图：`[(标签, HxWx3 uint8)]`，每格上方带标签。

    用于"原图 | 模型1 | 模型2 | …"，标签里写模型名与它的 PSNR，
    一眼能看出哪个模型在哪一帧更好。
    """
    from PIL import Image

    if not panels:
        return
    tiles = [Image.fromarray(np.ascontiguousarray(img)) for _, img in panels]
    w, h = tiles[0].size
    gap, strip_h = 4, 20
    total_w = w * len(tiles) + gap * (len(tiles) - 1)
    canvas = Image.new("RGB", (total_w, h + strip_h), (10, 11, 14))
    x = 0
    for tile, (label, _) in zip(tiles, panels):
        canvas.paste(_label_strip(w, label, strip_h), (x, 0))
        canvas.paste(tile, (x, strip_h))
        x += w + gap
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _dry_run(args) -> int:
    """CPU 自检：用真实模型 + 合成帧验证 core 链路的形状与约定。"""
    import torch

    from live3dgsavatar.core.avatar import AvatarConfig
    from live3dgsavatar.core.io import load_ply
    from live3dgsavatar.core.render import SimpleRasterizer, to_kernel_matrix
    from live3dgsavatar.core.types import Camera, Mesh

    print("\n[dry-run] 只验证 core/ 链路与指标函数，不需要 GPU。")

    if not args.ply.exists():
        print(f"[error] 模型不存在：{args.ply}")
        return 1

    cfg = AvatarConfig(tex_size=args.tex_size, num_basis_in=args.num_basis_in,
                       num_basis_blend=args.num_basis_blend,
                       mlp_hidden=tuple(args.mlp_hidden),
                       use_weight_proj=args.use_weight_proj)
    avatar = load_ply(args.ply, config=cfg, device="cpu")
    print(f"  avatar      N={avatar.num_gaussians}, K={avatar.num_basis}")

    n_faces = int(avatar.binding_face_id.max()) + 1
    n_verts = int(avatar.binding_face_id.numel())
    torch.manual_seed(0)
    faces = torch.stack(
        [torch.arange(0, n_faces * 3, 3, dtype=torch.int32) % n_verts,
         torch.arange(1, n_faces * 3 + 1, 3, dtype=torch.int32) % n_verts,
         torch.arange(2, n_faces * 3 + 2, 3, dtype=torch.int32) % n_verts], dim=1)
    mesh = Mesh(verts=torch.randn(1, n_verts, 3) * 0.1, faces=faces,
                uvs=torch.rand(n_verts, 2), uv_faces=faces)
    gs = avatar.deform(mesh, torch.randn(1, cfg.num_basis_in) * 0.1)
    print(f"  deform      xyz={tuple(gs.xyz.shape)} 有限={bool(torch.isfinite(gs.xyz).all())}")

    K = torch.tensor([[400.0, 0, 256], [0, 400.0, 256], [0, 0, 1]])
    cam = Camera.from_intrinsics_extrinsics(
        K=K, R=torch.eye(3), T=torch.tensor([0.0, 0.0, -0.5]), width=512, height=512)
    km = to_kernel_matrix(cam.full_proj[0])
    print(f"  camera      kernel 矩阵连续={km.is_contiguous()}")

    r = SimpleRasterizer()
    print(f"  指标函数    psnr 相同={psnr(np.zeros((4,4,3),np.uint8), np.zeros((4,4,3),np.uint8))}")
    print("\n  [ok] 链路自检通过（渲染本身需要 GPU）")
    return 0
