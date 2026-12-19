"""建数据集后自动补全轻资产。

对象：`surface_masks.npz`（FLAME 支撑面）、`head_masks.npz`（颈部环以上的
头区域）、`images.npy`（图像缓存）与 `masks.json` 清单。缺失时补齐，已存在则
跳过；`force=True` 重算。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _warn(message: str) -> None:
    print(f"[warn] {message}", file=sys.stderr)


def ensure_dataset_assets(
    data_dir: Path,
    *,
    force: bool = False,
    surface: bool = True,
    head: bool = True,
    fg: bool = True,
    cache: bool = True,
) -> dict:
    """补齐数据集的轻资产，返回已生成的文件名。

    失败只降级（打印 warning），不中断数据集构建：mask 可以稍后重跑。
    """
    from ...data.masks import (build_fg_masks, build_head_masks, build_surface_masks,
                               head_ring as resolve_head_ring)

    data_dir = Path(data_dir)
    manifest_path = data_dir / "masks.json"
    manifest: dict = {"version": 1, "dataset": data_dir.name, "masks": {}}

    if surface:
        try:
            path = build_surface_masks(data_dir, force=force)
            manifest["masks"]["surface"] = {
                "file": path.name,
                "frames": _count_frames(path),
                "note": "FLAME 可见表面；外扩半径由模型 mask.json 决定",
            }
        except Exception as exc:                      # noqa: BLE001
            _warn(f"surface mask 生成失败：{type(exc).__name__}: {exc}")

    if head:
        try:
            ring = resolve_head_ring()
            path = build_head_masks(data_dir, ring=ring, force=force)
            manifest["masks"]["head"] = {
                "file": path.name,
                "frames": _count_frames(path),
                "ring": int(ring),
                "note": "FLAME 头区域（颈部顶点环 ring 以上，未外扩）",
            }
        except Exception as exc:                      # noqa: BLE001
            _warn(f"head mask 生成失败：{type(exc).__name__}: {exc}")

    if fg:
        try:
            path = build_fg_masks(data_dir, force=force)
            manifest["masks"]["fg"] = {
                "file": path.name,
                "frames": _count_frames(path),
                "note": "GT 图像 alpha 前景（不依赖 FLAME/RDF 几何）",
            }
        except Exception as exc:                      # noqa: BLE001
            _warn(f"fg mask 生成失败：{type(exc).__name__}: {exc}")

    cache_path = data_dir / "images.npy"
    if cache and (force or not cache_path.is_file()):
        try:
            from .cache import build_cache
            build_cache(data_dir, cache_path)
            manifest["masks"]["cache"] = {
                "file": cache_path.name,
                "note": "图像 memmap 缓存；图像更新后需重建",
            }
        except Exception as exc:                      # noqa: BLE001
            _warn(f"图像缓存生成失败：{type(exc).__name__}: {exc}")
    elif cache_path.is_file():
        manifest["masks"]["cache"] = {
            "file": cache_path.name,
            "note": "图像 memmap 缓存；图像更新后需重建",
        }

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {k: v.get("file") for k, v in manifest["masks"].items()}


def _count_frames(path: Path) -> int:
    """帧数 = npz 成员数减去指纹键（`artifact.save_npz` 会写一个）。"""
    import numpy as np

    from ...data.artifact import ARTIFACT_FINGERPRINT_KEY

    try:
        with np.load(path) as d:
            return sum(1 for k in d.files if k != ARTIFACT_FINGERPRINT_KEY)
    except Exception:                                 # noqa: BLE001
        return 0
