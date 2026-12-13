"""数据集派生产物的统一读写：**原子写 + 指纹校验**。

`surface_masks.npz`、`region_masks.npz`、`images.npy`、`torso_asset.npz`、
`static_mesh.npz` 都是"从数据集 + 参数算出来的缓存"。它们以前各自手写 save/load，
没有版本也没有指纹，于是：

- `build_dataset --force` 重建了数据（帧数/尺寸/裁切变了），旧缓存被静默复用；
- 帧数变少时 `masks[i]` 直接 `IndexError`（训练中途才炸），
  帧数不变但内容变了时更糟 —— 用错 mask 训练，指标看起来完全正常。

这里只提供两件事：写文件时把**输入指纹**塞进去；读文件时比对，不一致就给一条
能执行的错误。指纹是"输入变了就变"的字典，不是内容哈希（不读全部帧，成本 O(1)）。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

__all__ = ["ARTIFACT_FINGERPRINT_KEY", "artifact_fingerprint",
           "describe_mismatch", "load_artifact_fingerprint", "save_npz",
           "save_npy", "validate_next_to_dataset", "fingerprint_if_dataset_dir"]

#: npz/npy 里存指纹的键/文件名后缀。选双下划线是为了和数据集自身的
#: `frames`/`meta` 这类字段不冲突。
ARTIFACT_FINGERPRINT_KEY = "__fingerprint__"
#: `.npy` 不支持自定义字段，指纹写在同名 sidecar（`images.npy.json`）。
_SIDECAR_SUFFIX = ".json"


def artifact_fingerprint(data_dir: Path, *, params: dict | None = None) -> dict:
    """数据集派生产物的输入指纹。

    只读 npz 头与文件元信息（不解码图像），因此可以在每次加载时调用。

    Args:
        data_dir: 数据集目录（含 `render_inputs.npz` 与 `images/`）
        params: 影响产物的业务参数（如 mask 的 `size`、区域的 `band_px`），
            会原样放进指纹；**调用方必须把自己用到的参数全部传进来**，
            否则改参数不会触发失效
    """
    data_dir = Path(data_dir)
    manifest = data_dir / "render_inputs.npz"
    if not manifest.is_file():
        raise FileNotFoundError(f"不是数据集目录（缺 render_inputs.npz）：{data_dir}")
    stat = manifest.stat()
    frames = width = height = -1
    with np.load(manifest, allow_pickle=True) as d:
        if "mesh" in d.files:
            frames = int(np.asarray(d["mesh"]).shape[0])
        if "width" in d.files:
            width = int(np.asarray(d["width"]).item())
        if "height" in d.files:
            height = int(np.asarray(d["height"]).item())
    images_dir = data_dir / "images"
    images = sum(1 for _ in images_dir.glob("*.png")) if images_dir.is_dir() else 0
    return {
        "frames": frames,
        "width": width,
        "height": height,
        # 用 size+mtime 而不是内容哈希：重建一定改 mtime，成本 O(1)。
        "manifest_size": int(stat.st_size),
        "manifest_mtime": round(float(stat.st_mtime), 3),
        "images": images,
        "params": dict(params or {}),
    }


def fingerprint_if_dataset_dir(data_dir: Path, *,
                              params: dict | None = None) -> dict | None:
    """有数据集就返回指纹，否则 `None`（测试/临时目录不写指纹）。"""
    data_dir = Path(data_dir)
    if not (data_dir / "render_inputs.npz").is_file():
        return None
    return artifact_fingerprint(data_dir, params=params)


def save_npz(path: Path, arrays: dict, *, fingerprint: dict | None) -> Path:
    """原子写 `.npz`：先写 `.tmp` 再 `os.replace`，并附带指纹。

    中断/断电不会留下"半个文件还被当成有效缓存"。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(arrays)
    if fingerprint is not None:
        payload[ARTIFACT_FINGERPRINT_KEY] = np.asarray(
            json.dumps(fingerprint, sort_keys=True))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:              # os.replace 需要同目录
        np.savez_compressed(fh, **payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def save_npy(path: Path, array: np.ndarray, *, fingerprint: dict | None) -> Path:
    """原子写 `.npy`；指纹写到 sidecar（`.npy.json`）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, np.asarray(array))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    if fingerprint is not None:
        side = path.with_suffix(path.suffix + _SIDECAR_SUFFIX)
        tmp_side = side.with_suffix(side.suffix + ".tmp")
        tmp_side.write_text(json.dumps(fingerprint, sort_keys=True),
                            encoding="utf-8")
        os.replace(tmp_side, side)
    return path


def load_artifact_fingerprint(path: Path) -> dict | None:
    """读回指纹；老文件（没有指纹）返回 `None`。"""
    path = Path(path)
    if path.suffix == ".npy":
        side = path.with_suffix(path.suffix + _SIDECAR_SUFFIX)
        if not side.is_file():
            return None
        try:
            return json.loads(side.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    try:
        with np.load(path, allow_pickle=True) as d:
            if ARTIFACT_FINGERPRINT_KEY not in d.files:
                return None
            return json.loads(str(d[ARTIFACT_FINGERPRINT_KEY]))
    except (OSError, ValueError):
        return None


def validate_next_to_dataset(path: Path, *, params: dict | None = None,
                             what: str = "缓存") -> None:
    """校验"放在数据集目录里"的产物指纹；老文件（无指纹）直接放行。

    这些产物（`region_masks.npz`、`torso_asset.npz`…）都是 `render_inputs.npz`
    的函数。重建数据集后如果没有失效判定，它们会被静默复用：帧数变少 →
    `IndexError`；帧数不变 → 用错的分区 mask 训练，指标看起来完全正常。
    """
    path = Path(path)
    data_dir = path.parent
    if not (data_dir / "render_inputs.npz").is_file():
        return                     # 测试/临时目录：没有数据集可对，跳过
    expected = artifact_fingerprint(data_dir, params=params)
    diff = describe_mismatch(load_artifact_fingerprint(path), expected)
    if diff:
        raise SystemExit(
            f"[error] {path.name} 与当前数据集不一致（{what}）：{diff}\n"
            f"        删掉它后重跑：rm {path} && "
            f"python scripts/build_dataset.py --from {data_dir} "
            f"--name {data_dir.name} --force")


def describe_mismatch(stored: dict | None, expected: dict) -> str | None:
    """比对指纹；一致返回 `None`，否则返回人话差异（字段级）。"""
    if stored is None:
        return None
    diffs: list[str] = []
    for key in ("frames", "width", "height", "images", "manifest_size"):
        if key in expected and stored.get(key) != expected.get(key):
            diffs.append(f"{key}: {stored.get(key)} → {expected.get(key)}")
    stored_params = stored.get("params") or {}
    expected_params = expected.get("params") or {}
    for key in sorted(set(stored_params) | set(expected_params)):
        if stored_params.get(key) != expected_params.get(key):
            diffs.append(f"params.{key}: {stored_params.get(key)} → "
                         f"{expected_params.get(key)}")
    if not diffs:
        # mtime 单独比：内容重建但帧数/尺寸都没变时，只有它变化。
        if (stored.get("manifest_mtime") is not None
                and expected.get("manifest_mtime") is not None
                and float(stored["manifest_mtime"]) != float(expected["manifest_mtime"])):
            diffs.append(
                f"manifest_mtime: {stored['manifest_mtime']} → "
                f"{expected['manifest_mtime']}（数据集已重建）")
    return "; ".join(diffs) if diffs else None
