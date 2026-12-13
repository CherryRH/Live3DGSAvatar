"""图像缓存：把数据集图像打包成 `images.npy`（`cache_images` 的实现）。"""

from __future__ import annotations

import sys
from pathlib import Path

def build_cache(data_dir: Path, out: Path) -> Path:
    """读 `<data_dir>/images/` 下的图，按 `names` 顺序写成 uint8 数组。"""
    import numpy as np
    from PIL import Image

    manifest = data_dir / "render_inputs.npz"
    if not manifest.is_file():
        raise FileNotFoundError(f"找不到 {manifest}")
    with np.load(manifest, allow_pickle=True) as d:
        if "names" not in d.files:
            raise ValueError(f"{manifest} 缺少 names 字段（无法对齐图像顺序）")
        names = [str(n) for n in d["names"]]

    # 预分配后逐张填：以前先 list 再 np.stack，峰值是数据集的 2 倍
    # （3.3 GiB 数据集要 6.6 GiB）。现在只多出当前这一张图。
    stack = None
    for index, name in enumerate(names):
        path = data_dir / "images" / f"{name}.png"
        if not path.is_file():
            path = data_dir / "images" / name
        if not path.is_file():
            raise FileNotFoundError(f"缺少图像：{path}")
        arr = np.array(Image.open(path))
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if stack is None:
            stack = np.empty((len(names),) + arr.shape, dtype=np.uint8)
        elif arr.shape != stack.shape[1:]:
            raise ValueError(
                f"图像尺寸不一致，无法打包：{(stack.shape[1:], arr.shape)}")
        stack[index] = arr
    if stack is None:
        raise ValueError("没有可打包的图像")
    # 指纹（含帧数/尺寸/manifest mtime）写在同名 sidecar，读取侧可判过期。
    from ..artifact import artifact_fingerprint, save_npy

    save_npy(out, stack, fingerprint=artifact_fingerprint(
        data_dir, params={"kind": "images_cache"}))
    return out


def run(args) -> int:
    from live3dgsavatar.config import load_config, resolve_data_dir

    cfg = load_config()
    if args.data is not None:
        data_dir = Path(args.data).expanduser().resolve()
    else:
        subject = args.subject or str(cfg.get("subject") or "").strip()
        if not subject:
            raise SystemExit("[error] 需要 --subject 或 --data")
        cfg.set("subject", subject)
        data_dir = resolve_data_dir(cfg)

    out = args.out or (data_dir / "images.npy")
    if out.exists() and not args.force:
        print(f"[error] {out} 已存在；确认覆盖请加 --force")
        return 1

    print(f"打包 {data_dir} → {out}")
    path = build_cache(data_dir, out)
    import numpy as np

    arr = np.load(path, mmap_mode="r")
    size_mib = path.stat().st_size / 2 ** 20
    print(f"完成：{arr.shape} {arr.dtype}  {size_mib:.0f} MiB")
