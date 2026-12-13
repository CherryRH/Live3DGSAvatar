"""把 RDF 跟踪结果整理成标准数据集（`images/` + `render_inputs.npz`）。

实现从 `scripts/build_dataset.py` 迁入；CLI 在
`live3dgsavatar.commands.build_dataset`。
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

#: 标准数据集必须有的字段
MANIFEST_KEYS = ("mesh", "blend_weight", "K", "w2v", "width", "height", "names")


def camera_from_dump(dump_path: Path) -> tuple:
    """没有基础数据集时，从 RDF dump 里的虚拟相机推 K / w2v。

    RDF 的相机是 fov_y、位于 `(0,0,d)`、`rot=diag(1,-1,-1)` —— 与数据集的
    虚拟相机等价，所以新数据集可以直接由它定出内参与视图变换。
    """
    import numpy as np

    with np.load(dump_path, allow_pickle=True) as d:
        width = int(np.asarray(d["image_width"]).reshape(-1)[0])
        height = int(np.asarray(d["image_height"]).reshape(-1)[0])
        fov_y = float(np.asarray(d["camera_fov_y"]).reshape(-1)[0])
        rot = np.asarray(d["camera_rot"], dtype=np.float32).reshape(3, 3)
        pos = np.asarray(d["camera_pos"], dtype=np.float32).reshape(3)
    f = 0.5 * height / np.tan(np.radians(fov_y) * 0.5)
    K = np.array([[f, 0.0, (width - 1) / 2.0],
                  [0.0, f, (height - 1) / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float32)
    # w2v：把世界坐标转到相机坐标（RDF 用 rot 与相机位置）
    w2v = np.eye(4, dtype=np.float32)
    w2v[:3, :3] = rot
    w2v[:3, 3] = -rot @ pos
    return K, w2v, width, height


def place_image(src: Path, dst: Path, *, keep_images: bool = False) -> str:
    """把一张图放到数据集里，返回动作：`skip` / `copy` / `move`。

    - 源与目标是同一个文件 → `skip`（重复运行不会报错）；
    - `keep_images` → 复制；否则**移动**（源目录里的图像被搬走，省一份空间）。
    """
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if keep_images:
        shutil.copyfile(src, dst)
        return "copy"
    try:
        shutil.move(str(src), str(dst))
    except OSError:            # 跨设备等：退回复制 + 删除
        shutil.copyfile(src, dst)
        src.unlink()
    return "move"


def check_destination(out_dir: Path, source: Path, *,
                      force: bool = False) -> str:
    """检查目标目录，返回动作：`proceed` / `bake_in_place` / `already_ready`。

    - 目标与来源是同一目录、且 npz 已是 baked：`already_ready`（不必重做）；
    - 目标与来源是同一目录、npz 是 rdf：`bake_in_place`（允许原地烘焙）；
    - 目标已有 npz 但来源是别处：抛 `FileExistsError`（覆盖需 `--force`）。

    Raises:
        FileExistsError: 会覆盖别的数据集
    """
    from live3dgsavatar.tracking.tracked import frames_schema

    out_dir, source = Path(out_dir), Path(source)
    npz = out_dir / "render_inputs.npz"
    if force or not npz.is_file():
        return "proceed"
    if out_dir.resolve() == source.resolve():
        return ("already_ready" if frames_schema(npz) == "baked"
                else "bake_in_place")
    raise FileExistsError(f"{out_dir} 已有数据集；确认覆盖请加 --force")


def build(*, source: Path, out_dir: Path, flame_dir: Path,
          base_dataset: Path | None = None, limit: int = 0,
          force: bool = False, images_dir: Path | None = None,
          keep_images: bool = False) -> Path:
    """把 `source` 整理进 `out_dir`（images/ + render_inputs.npz）。"""
    import numpy as np
    from PIL import Image

    from live3dgsavatar.tracking.tracked import (find_frames_file, frames_schema,
                                            load_frames_dir)

    source = Path(source)
    action = check_destination(out_dir, source, force=force)
    if action == "already_ready":
        print(f"{out_dir} 已是标准数据集，跳过")
        return out_dir
    if action == "bake_in_place":
        # 原始 dump 会在写 baked 之前自动复制为 rdf_tracking.npz
        print("原地烘焙：原始 RDF dump 会自动保留为 rdf_tracking.npz")

    dump_path = find_frames_file(source)
    schema = frames_schema(dump_path)
    print(f"来源：{source}（schema={schema}）")

    frames = load_frames_dir(source, flame_dir, device="cpu")
    if limit > 0:
        frames = frames[:limit]
    if not frames:
        raise ValueError("没有可用的帧")
    num_verts = int(frames[0]["mesh"].numel() // 3)

    # 相机与尺寸：优先沿用基础数据集（保证与已有模型同一套相机）
    if base_dataset is not None:
        with np.load(base_dataset / "render_inputs.npz", allow_pickle=True) as d:
            K = np.asarray(d["K"], np.float32)
            w2v = np.asarray(d["w2v"], np.float32)
            width, height = int(d["width"]), int(d["height"])
        print(f"相机：沿用数据集 {base_dataset.name}")
    elif schema == "baked":
        # 来源已经是标准格式：相机直接沿用，不做推断
        with np.load(dump_path, allow_pickle=True) as d:
            K = np.asarray(d["K"], np.float32)
            w2v = np.asarray(d["w2v"], np.float32)
            width, height = int(d["width"]), int(d["height"])
        print(f"相机：沿用来源（{width}x{height}）")
    else:
        K, w2v, width, height = camera_from_dump(dump_path)
        print(f"相机：由 RDF 虚拟相机推出（{width}x{height}）")

    # 图像一律重命名为 `00000.png …`：帧序与 npz 的行序严格一致，
    # 不依赖来源目录的命名（可能是 00000.png，也可能是 1.png）。
    images_out = out_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    meshes, weights = [], []
    src_images = Path(images_dir) if images_dir is not None else (source / "images")
    for i, frame in enumerate(frames):
        name = f"{i:05d}"
        src = src_images / f"{frame.get('name', name)}.png"
        if not src.is_file():
            src = src_images / f"{name}.png"
        if not src.is_file():
            # 图像与跟踪结果必须一一对应，缺一张就停
            raise FileNotFoundError(
                f"缺少第 {i} 帧的图像：{src}（source/images 与帧数据必须对齐）")
        dst = images_out / f"{name}.png"
        if not dst.exists() or force:
            place_image(src, dst, keep_images=keep_images)
        names.append(name)
        meshes.append(frame["mesh"].numpy())
        weights.append(frame["blend_weight"].numpy())

    # RDF 来源：先保留原始 dump（转头支点/复核用），再写烘焙结果。
    # 原地烘焙时 dump_path 就是 out_dir/render_inputs.npz；必须在覆盖前复制，
    # 否则 rdf_tracking.npz 会被写成的 baked 格式。
    if schema == "rdf":
        shutil.copyfile(dump_path, out_dir / "rdf_tracking.npz")

    np.savez_compressed(
        out_dir / "render_inputs.npz",
        mesh=np.stack(meshes).astype(np.float32),
        blend_weight=np.stack(weights).astype(np.float32),
        K=np.asarray(K, np.float32), w2v=np.asarray(w2v, np.float32),
        width=np.int64(width), height=np.int64(height),
        names=np.array(names),
    )

    # 命名自检：必须是 `00000.png …` 且与帧数一致，否则下游会按字典序错位
    expected = {f"{i:05d}.png" for i in range(len(names))}
    actual = {p.name for p in images_out.glob("*.png")}
    if actual != expected:
        extra = sorted(actual - expected)[:3]
        missing = sorted(expected - actual)[:3]
        raise ValueError(
            f"{images_out} 里的图像命名不符合 00000.png 规范或数量不符"
            f"（多出 {extra}，缺少 {missing}）")

    # 自检：形状、图像尺寸、字段齐全
    with np.load(out_dir / "render_inputs.npz", allow_pickle=True) as d:
        missing = [k for k in MANIFEST_KEYS if k not in d.files]
        if missing:
            raise ValueError(f"写出的 npz 缺少字段：{missing}（内部错误）")
        n = int(d["mesh"].shape[0])
        if int(d["mesh"].shape[1]) != num_verts:
            raise ValueError("补牙后的顶点数与第一帧不一致")
    for name in names[:3]:
        arr = np.asarray(Image.open(images_out / f"{name}.png"))
        if (arr.shape[1], arr.shape[0]) != (width, height):
            raise ValueError(
                f"{name}.png 尺寸 {arr.shape[1]}x{arr.shape[0]} 与声明的 "
                f"{width}x{height} 不一致")
    print(f"写出：{out_dir}（{n} 帧，{width}x{height}）")
    return out_dir


def _cfg(args, cfg, name: str, key: str, default):
    value = getattr(args, name, None)
    if value is None:
        value = cfg.get(f"dataset.build.{key}", default)
    return value


def _module_env() -> dict:
    import os

    from live3dgsavatar.config import repo_root

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root() / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return env


def _run_module(module: str, argv: list[str]) -> int:
    import subprocess
    import sys

    return subprocess.call([sys.executable, "-m", module, *argv],
                           env=_module_env())


def _run_rdf(images: Path, out: Path, *, rdf_env: str,
             limit: int, stride: int) -> int:
    import shutil
    import subprocess
    import sys

    from live3dgsavatar.config import repo_root

    conda = shutil.which("conda")
    if conda is None:
        print("[error] 找不到 conda；RDF 跟踪需要独立环境", file=sys.stderr)
        return 1
    cmd = [conda, "run", "-n", rdf_env, "--no-capture-output", "python",
           str(repo_root() / "scripts" / "rdf_dump.py"),
           "--images", str(images), "--out", str(out)]
    if int(limit) > 0:
        cmd += ["--limit", str(int(limit))]
    if int(stride) > 1:
        cmd += ["--stride", str(int(stride))]
    return subprocess.call(cmd)


def _input_has_alpha(paths: list[Path], *, sample: int = 20) -> bool:
    """抽样判断输入帧是否已经抠好（存在透明像素）。"""
    import numpy as np
    from PIL import Image

    for path in paths[:sample]:
        try:
            with Image.open(path) as im:
                if "A" not in im.getbands():
                    continue
                alpha = np.asarray(im.getchannel("A"))
                if (alpha < 250).mean() > 0.01:
                    return True
        except OSError:
            continue
    return False


def _run_video(args, cfg) -> int:
    import shutil
    import sys

    from live3dgsavatar.config import repo_root

    if not args.name:
        print("[error] --video 需要 --name（数据集名）", file=sys.stderr)
        return 1
    video = Path(args.video).expanduser()
    stage = repo_root() / "output" / "build" / args.name
    fps = float(_cfg(args, cfg, "fps", "fps", 30.0))
    limit = int(_cfg(args, cfg, "limit", "limit", 0))
    stride = int(_cfg(args, cfg, "stride", "stride", 1))
    force = bool(_cfg(args, cfg, "force", "force", False))

    print(f"[build_dataset] 视频预处理：{video} → {stage}", flush=True)
    argv = ["--video", str(video), "--out", str(stage),
            "--fps", str(fps), "--limit", str(limit),
            "--stride", str(stride), "--skip-images"]
    if args.size is not None:
        argv += ["--size", str(int(args.size))]
    if args.head_factor is not None:
        argv += ["--head-factor", str(float(args.head_factor))]
    if args.top_margin is not None:
        argv += ["--top-margin", str(float(args.top_margin))]
    if force:
        argv.append("--force")
    if _run_module("live3dgsavatar.commands.prepare_video", argv) != 0:
        return 1

    # 输入帧已经带 alpha（调用方先抠过）时不再跑 BiRefNet：
    # 对"已经抠好的图"再 matte 一次既慢，又会把衣领/发丝啃掉。
    input_pngs = sorted((stage / "input").glob("*.png"))
    pre_matted = _input_has_alpha(input_pngs) if input_pngs else False
    if getattr(args, "no_matte", False) or pre_matted:
        print(f"[build_dataset] 跳过 BiRefNet：输入已带 alpha"
              f"{'（--no-matte）' if getattr(args, 'no_matte', False) else '（自动检测）'}",
              flush=True)
        if (stage / "images").is_dir():
            shutil.rmtree(stage / "images")
        (stage / "images").mkdir(parents=True, exist_ok=True)
        for p in input_pngs:
            # 输入可能是 RGB（--no-matte 强制但没 alpha）：补不透明 alpha，
            # 由调用方自己保证背景已去掉；否则后续 GT mask 会全 0。
            im = Image.open(p).convert("RGBA")
            im.save(stage / "images" / p.name)
        keep_clothes = True
    else:
        if getattr(args, "remove_clothes", False):
            keep_clothes = False
        else:
            keep_clothes = bool(_cfg(args, cfg, "keep_clothes", "keep_clothes", True))
        print(f"[build_dataset] BiRefNet 抠图"
              f"{'（保留衣服）' if keep_clothes else ' + 去衣服'}", flush=True)
        matte_argv = ["--input", str(stage / "input"),
                      "--out", str(stage / "images_birefnet"),
                      "--model", str(repo_root() / "data" / "matting" / "birefnet_portrait"),
                      "--clothes-model", str(repo_root() / "data" / "matting" / "clothes_seg"),
                      "--force"]
        if keep_clothes:
            matte_argv.append("--keep-clothes")
        if _run_module("live3dgsavatar.commands.matte", matte_argv) != 0:
            return 1
        shutil.rmtree(stage / "images", ignore_errors=True)
        (stage / "images_birefnet").rename(stage / "images")

    rdf_env = str(_cfg(args, cfg, "rdf_env", "rdf_env", "realdenseface"))
    print(f"[build_dataset] RDF 跟踪（{rdf_env}）", flush=True)
    if _run_rdf(stage / "input", stage, rdf_env=rdf_env,
                limit=limit, stride=stride) != 0:
        return 1

    out_dir = repo_root() / str(cfg.get("paths.data_root", "datasets")) / args.name
    print(f"[build_dataset] 整理为标准数据集：{out_dir}", flush=True)
    try:
        build(source=stage, out_dir=out_dir, flame_dir=Path(str(cfg.get("paths.flame_dir"))),
              base_dataset=None, limit=0, force=force,
              images_dir=stage / "images", keep_images=False)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    # input/ 与构图统计随数据集保留；训练只读 images/ + npz。
    (out_dir / "input").mkdir(parents=True, exist_ok=True)
    for src in sorted((stage / "input").glob("*.png")):
        shutil.copyfile(src, out_dir / "input" / src.name)
    stats = stage / "crop_stats.json"
    if stats.is_file():
        shutil.copyfile(stats, out_dir / "crop_stats.json")
    if not bool(_cfg(args, cfg, "keep_stage", "keep_stage", False)):
        shutil.rmtree(stage, ignore_errors=True)

    if bool(_cfg(args, cfg, "force", "force", False)):
        dropped = _drop_derived(out_dir)
        if dropped:
            print("[build_dataset] --force：丢弃旧派生缓存 "
                  + ", ".join(dropped), flush=True)
    _ensure(args, cfg, out_dir)
    print(f"[build_dataset] 完成：{out_dir}")
    return 0


#: `--force` 重建时必须一起丢掉的派生缓存（都依赖帧数/分辨率/裁切）。
DERIVED_ASSETS = ("surface_masks.npz", "region_masks.npz", "images.npy",
                  "images.npy.json", "masks.json", "torso_asset.npz")


def _drop_derived(out_dir: Path) -> list[str]:
    """删除上一版数据集的派生缓存；返回实际删掉的文件名。

    不删的话，重建后训练会静默复用旧 mask / 旧图像缓存：帧数变少时
    `masks[i]` 直接 IndexError，帧数不变时更糟——用错 mask 训练，指标正常。
    """
    dropped: list[str] = []
    for name in DERIVED_ASSETS:
        path = Path(out_dir) / name
        if path.is_file():
            path.unlink()
            dropped.append(name)
    return dropped


def _ensure(args, cfg, out_dir: Path) -> None:
    if bool(getattr(args, "no_assets", False)):
        return
    enabled = bool(cfg.get("dataset.build.assets", True))
    if not enabled:
        return
    from live3dgsavatar.data.build.ensure import ensure_dataset_assets

    print("[build_dataset] 补全轻资产（surface/region）", flush=True)
    # `force` 必须透传：否则 `--force` 重建了数据、派生缓存却照旧复用
    # （帧数变少会让训练在取 mask 时 IndexError）。
    produced = ensure_dataset_assets(
        out_dir, force=bool(_cfg(args, cfg, "force", "force", False)),
        cache=bool(cfg.get("dataset.build.image_cache", False)))
    for name, file in produced.items():
        print(f"  {name:8s} {file}")


def run(args) -> int:
    from live3dgsavatar.config import load_config, repo_root

    cfg = load_config()
    flame_dir = Path(str(cfg.get("paths.flame_dir")))

    if getattr(args, "video", None) is not None:
        return _run_video(args, cfg)

    source = getattr(args, "source", None)
    if source is None:
        print("[error] 需要 --video 或 --from（已跟踪目录）", file=sys.stderr)
        return 1
    source = Path(source).expanduser().resolve()
    datasets_root = repo_root() / str(cfg.get("paths.data_root", "datasets"))
    limit = int(_cfg(args, cfg, "limit", "limit", 0))
    stride = int(_cfg(args, cfg, "stride", "stride", 1))
    force = bool(_cfg(args, cfg, "force", "force", False))

    # 追踪结果不在时先补 RDF（目录入口默认用 images/，视频入口已跑过）。
    if not ((source / "render_inputs.npz").is_file()
            or (source / "rdf.npz").is_file()):
        rdf_env = str(_cfg(args, cfg, "rdf_env", "rdf_env", "realdenseface"))
        print(f"[build_dataset] RDF 跟踪（{rdf_env}）", flush=True)
        if _run_rdf(source / "images", source, rdf_env=rdf_env,
                    limit=limit, stride=stride) != 0:
            return 1

    if args.out is not None:
        out_dir = args.out.expanduser()
    elif args.name is not None:
        out_dir = datasets_root / args.name
    else:
        print("[error] 需要 --name（新数据集）或 --out（指定目录）",
              file=sys.stderr)
        return 1

    try:
        build(source=source, out_dir=out_dir, flame_dir=flame_dir,
              base_dataset=None, limit=limit, force=force,
              images_dir=(args.images.expanduser().resolve()
                          if args.images is not None else None),
              keep_images=bool(_cfg(args, cfg, "keep_images", "keep_images", False)))
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    _ensure(args, cfg, out_dir)
    print(f"提示：python scripts/train_base.py --subject {out_dir.name} --work-name <版本>")
    return 0
