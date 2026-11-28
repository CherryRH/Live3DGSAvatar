"""躯干模板（`datasets/<对象>/torso.obj`）的读取与三角化。

`build_torso.py` 写出的 OBJ 是**四边形**面（一圈 30 个点 → 600 个 quad）。
训练侧必须先做扇形三角化：早期内联实现只取 quad 的前 3 个顶点，等于只覆盖
半个网格面（实测体层 alpha 覆盖衣服像素约 58%，与此吻合）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TorsoMesh:
    """静态躯干网格（世界坐标 = `base_frame` 那一帧）。"""

    verts: np.ndarray        # [V,3] float32
    tris: np.ndarray         # [T,3] int64
    ring_index: list[int]    # 颈根环在 FLAME 网格里的顶点下标
    base_frame: int          # 躯干模板对应的数据集帧号
    meta: dict


def load_obj(path: Path) -> tuple[np.ndarray, list[list[int]]]:
    """读 OBJ 的 `v` 与 `f`；面保留原始多边形（可能是四边形）。"""
    path = Path(path)
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = []
            for token in line.split()[1:]:
                idx.append(int(token.split("/")[0]) - 1)
            if len(idx) >= 3:
                faces.append(idx)
    if not verts or not faces:
        raise ValueError(f"{path} 不是有效的 OBJ（v={len(verts)}, f={len(faces)}）")
    return np.asarray(verts, np.float32), faces


def triangulate_polygons(faces: list[list[int]] | np.ndarray) -> np.ndarray:
    """把多边形面扇形三角化（`v0, vi, vi+1`）。

    - 三角形原样保留；
    - 四边形/更多边形：以首顶点为中心扇形拆分（torso 是凸四边形，安全）；
    - 跳过退化（重复顶点）与越界以外的非法输入不做静默修正。
    """
    out: list[list[int]] = []
    for face in faces:
        idx = [int(v) for v in face]
        if len(idx) < 3:
            continue
        for k in range(1, len(idx) - 1):
            tri = [idx[0], idx[k], idx[k + 1]]
            if len(set(tri)) == 3:
                out.append(tri)
    if not out:
        raise ValueError("三角化后没有有效面")
    return np.asarray(out, np.int64)


def load_torso(data_dir: Path) -> TorsoMesh:
    """读 `<data_dir>/torso.obj` + `torso_meta.json`。

    Raises:
        FileNotFoundError: 还没跑 `scripts/build_torso.py`
    """
    data_dir = Path(data_dir)
    obj = data_dir / "torso.obj"
    meta_path = data_dir / "torso_meta.json"
    if not obj.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"缺少躯干模板：{obj} / {meta_path}\n"
            f"        先跑 python scripts/build_torso.py --subject {data_dir.name}")
    verts, polygons = load_obj(obj)
    tris = triangulate_polygons(polygons)
    if int(tris.max()) >= int(verts.shape[0]):
        raise ValueError(
            f"torso.obj 面索引越界：max={int(tris.max())}，顶点数={verts.shape[0]}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ring = [int(i) for i in meta["neck_ring_indices"]]
    if not ring:
        raise ValueError(f"{meta_path} 的 neck_ring_indices 为空")
    return TorsoMesh(verts=verts, tris=tris, ring_index=ring,
                     base_frame=int(meta["frame"]), meta=meta)


def load_body_for_model(model_dir: Path):
    """加载模型目录里的躯干层（没有就返回 ``None``）。

    `body.npz` 的 `format: 2` 由 `core.body.BodyLayer.save_npz` 写出；旧版
    （2026-11-26 之前）的 `body.npz` 没有 `base_ring/ring_index`，直接返回
    ``None`` 并提示 —— 旧体层的参数化本身是坏的，不值得兼容。
    """
    from ..core.body import BodyConfig, BodyLayer

    model_dir = Path(model_dir)
    npz = model_dir / "body.npz"
    if not npz.is_file():
        return None
    meta_path = model_dir / "body_meta.json"
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    try:
        cfg = BodyConfig.from_dict(meta.get("config") or {})
        layer = BodyLayer.load_npz(npz, cfg)
        layer.base_frame = int(meta.get("base_frame", 0))
        return layer
    except (ValueError, KeyError) as exc:
        print(f"[warn] 躯干层格式不兼容（{npz}）：{exc}；只渲染头层")
        return None
