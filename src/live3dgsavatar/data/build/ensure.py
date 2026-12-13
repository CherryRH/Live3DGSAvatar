"""建数据集后自动补全轻资产。

对象：`surface_masks.npz`（FLAME 支撑面）、`region_masks.npz`（领口接缝）、
`images.npy`（图像缓存）与 `masks.json` 清单。缺失时补齐，已存在则跳过；
`force=True` 重算。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from ...config import repo_root


def _warn(message: str) -> None:
    print(f"[warn] {message}", file=sys.stderr)


def ensure_dataset_assets(
    data_dir: Path,
    *,
    force: bool = False,
    surface: bool = True,
    regions: bool = True,
    cache: bool = True,
) -> dict:
    """补齐数据集的轻资产，返回已生成的文件名。

    失败只降级（打印 warning），不中断数据集构建：mask 可以稍后重跑。
    """
    from ...data.masks import build_surface_masks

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

    region_path = data_dir / "region_masks.npz"
    if regions and (force or not region_path.is_file()):
        cmd = [sys.executable, "-m", "live3dgsavatar.commands.build_regions",
               "--data-dir", str(data_dir)]
        if force:
            cmd.append("--force")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(repo_root() / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        rc = subprocess.call(cmd, env=env)
        if rc != 0:
            _warn(f"region mask 生成失败（exit {rc}）；分区损失/指标不可用")
    if region_path.is_file():
        manifest["masks"]["regions"] = {
            "file": region_path.name,
            "note": "头/颈带/躯干权重（growth 训练与区域指标）",
        }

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
