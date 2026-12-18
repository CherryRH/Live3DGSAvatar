"""FLAME 语义区域：官方顶点 mask → 无重叠的顶点/面/UV 分区。

## 来源

官方 `FLAME_masks.pkl`（从 FLAME 官网 `FLAME_masks.zip` 解压）给出
`eye_region` / `neck` / `left_eyeball` / `right_eyeball` / `left_ear` /
`right_ear` / `forehead` / `lips` / `nose` / `scalp` / `boundary` / `face`
等顶点索引集合。它们是**有重叠**的（`face` 包含眼、鼻、嘴、额头），
也不是一套互斥分区。

本模块把它变成可复用的分区资产：

1. 按固定优先级解决官方 mask 的重叠（细粒度区域优先于 `face`）；
2. 把 `scalp` 按模板坐标再分成 `scalp_top` / `scalp_back` / `scalp_side`。
   官方没有“头顶/后脑”的独立 mask，这是本项目加的几何派生区域；
3. 补齐官方 mask 没覆盖的 200 个隐藏顶点：眼窝内壁并入 `eye_region`，
   口腔内壁为 `mouth_inside`，耳内小凹并入左右耳；
4. 追加拓扑的 60 个牙齿顶点/56 个面标成 `teeth`；
5. 面标签 = 三个顶点标签的多数票（平票按 `REGION_NAMES` 的顺序），
   `face_purity` 记录多数票数（1–3）。UV 面与网格面一一对应；
   UV 顶点标签由面角映射得到。

`REGION_GROUPS` 是粗粒度分组：`scalp_top/back/side` 属于 `scalp`，
`neck_base` 属于 `neck`，左右眼/耳分别属于 `eyeball`/`ear`。采样器按组
做 UV 邻域限制，避免后脑从正面皮肤借颜色。

## 缓存资产

结果保存到 `paths.flame_dir/flame_regions.npz`（与 `flame_uv.npz` 同级）。
文件带 `REGION_VERSION` + FLAME 拓扑指纹；官方 mask 或模板一变就重建。
有资产、没有官方 mask 时也能直接读资产；要重建必须有官方 `FLAME_masks.pkl`。
"""

from __future__ import annotations

import hashlib
import logging
import pickle
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ⚠️ 与 flame_topology / flame_model 一样，读取前必须先施加 chumpy 补丁。
from .. import compat  # noqa: F401, E402
from . import flame_topology

__all__ = [
    "REGION_VERSION", "REGION_NAMES", "REGION_GROUPS", "SOURCE_URL",
    "FlameRegions", "asset_path", "build", "fingerprint", "load",
]

_log = logging.getLogger(__name__)

#: 分区规则变了就加一；会写进资产指纹，旧缓存自动失效。
REGION_VERSION = 1

SOURCE_URL = "https://files.is.tue.mpg.de/tbolkart/FLAME/FLAME_masks.zip"
_MASKS_FILE = "FLAME_masks.pkl"

#: 顺序即平票优先级：越靠前越具体，面标签平票时选靠前的。
REGION_NAMES = (
    "left_eyeball", "right_eyeball",
    "left_ear", "right_ear",
    "eye_region",
    "lips", "nose", "forehead",
    "scalp_top", "scalp_back", "scalp_side",
    "face",
    "neck_base", "neck",
    "mouth_inside",
    "teeth",
)

#: 与 REGION_NAMES 一一对应的粗粒度组。
REGION_GROUPS = (
    "eyeball", "eyeball",
    "ear", "ear",
    "eye_region",
    "lips", "nose", "forehead",
    "scalp", "scalp", "scalp",
    "face",
    "neck", "neck",
    "mouth_inside",
    "teeth",
)

_REGION_ID = {name: i for i, name in enumerate(REGION_NAMES)}
_GROUP_NAMES = tuple(dict.fromkeys(REGION_GROUPS))
_REGION_TO_GROUP = np.asarray(
    [_GROUP_NAMES.index(g) for g in REGION_GROUPS], dtype=np.int16)

#: 官方文件必须包含的 key（左右眼子区域目前不参与分区，但仍用于自检）。
_REQUIRED_MASKS = (
    "eye_region", "neck", "left_eyeball", "right_eyeball",
    "left_ear", "right_ear", "left_eye_region", "right_eye_region",
    "forehead", "lips", "nose", "scalp", "boundary", "face",
)

#: 后面的 mask 覆盖前面的 mask；scalp 在最后单独拆分。
_MASK_ASSIGNMENTS = (
    ("neck", "neck"),
    ("boundary", "neck_base"),
    ("face", "face"),
    ("forehead", "forehead"),
    ("nose", "nose"),
    ("lips", "lips"),
    ("eye_region", "eye_region"),
    ("left_ear", "left_ear"),
    ("right_ear", "right_ear"),
    ("left_eyeball", "left_eyeball"),
    ("right_eyeball", "right_eyeball"),
)

#: scalp 的几何派生切分：高于耳上水平面为头顶，其余位于耳后冠状面后方为后脑，
#: 剩下的是侧面。FLAME 规范空间：y 向上、z 向前，单位米。
_SCALP_TOP_Y = 0.06
_SCALP_BACK_Z = -0.06


@dataclass(frozen=True)
class FlameRegions:
    """不可变的分区表；数组下标是 FLAME 顶点/面/UV 的下标。"""

    names: tuple[str, ...]
    groups: tuple[str, ...]
    group_names: tuple[str, ...]
    #: 每个 region id 对应的 group id。
    region_to_group: np.ndarray
    #: 基础 FLAME 顶点 + 牙齿顶点的 region id。
    vertex_region: np.ndarray
    #: 全部拓扑面的 region id（基础 9976 + 牙齿 56）。
    face_region: np.ndarray
    #: 每个面三个顶点里，与 face_region 一致的数量（1–3）。
    face_purity: np.ndarray
    #: 全部 UV 顶点 / UV 面的 region id。
    uv_vertex_region: np.ndarray
    uv_face_region: np.ndarray
    fingerprint: str
    source_sha256: str

    def vertex_groups(self) -> np.ndarray:
        """每个 FLAME 顶点所属的粗粒度组 id。"""
        return self.region_to_group[self.vertex_region]

    def face_groups(self) -> np.ndarray:
        """每个网格面所属的粗粒度组 id。"""
        return self.region_to_group[self.face_region]

    def uv_vertex_groups(self) -> np.ndarray:
        """每个 UV 顶点所属的粗粒度组 id。"""
        return self.region_to_group[self.uv_vertex_region]

    def uv_face_groups(self) -> np.ndarray:
        """每个 UV 面所属的粗粒度组 id。"""
        return self.region_to_group[self.uv_face_region]


def asset_path(flame_dir: Path | str) -> Path:
    """`flame_regions.npz` 的固定位置（与 FLAME 资产同级）。"""
    return Path(flame_dir) / "flame_regions.npz"


def fingerprint(flame_dir: Path | str) -> str:
    """资产指纹：分区版本 + FLAME 几何/UV/牙齿拓扑。"""
    return (f"regions-v{REGION_VERSION}|"
            f"{flame_topology.fingerprint(Path(flame_dir))}")


def _masks_path(flame_dir: Path) -> Path:
    return Path(flame_dir) / _MASKS_FILE


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _missing_masks_message(path: Path) -> str:
    return (
        f"缺少 FLAME 语义 mask：{path}\n"
        f"从 {SOURCE_URL} 下载 FLAME_masks.zip，解压后把 "
        f"{_MASKS_FILE} 放到 {path.parent}"
    )


def _load_masks(path: Path, n_verts: int) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(_missing_masks_message(path))
    with path.open("rb") as fh:
        data = pickle.load(fh, encoding="latin1")
    if not isinstance(data, dict):
        raise ValueError(f"{path} 不是 FLAME_masks.pkl 预期的 dict")
    missing = [key for key in _REQUIRED_MASKS if key not in data]
    if missing:
        raise KeyError(
            f"{path} 缺少 mask：{', '.join(missing)}；需要官方 FLAME_masks.pkl")

    masks: dict[str, np.ndarray] = {}
    for key in _REQUIRED_MASKS:
        raw = np.asarray(data[key])
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(
                f"{path} 的 {key} 应为整数一维数组，实际 shape={raw.shape} "
                f"dtype={raw.dtype}")
        # 官方 lips 里有重复下标（1590 出现两次）；语义集合按集合处理。
        idx = np.unique(raw.astype(np.int64))
        if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n_verts):
            raise ValueError(
                f"{path} 的 {key} 含越界下标："
                f"min={int(idx.min())} max={int(idx.max())}，顶点数 {n_verts}")
        masks[key] = idx
    return masks


def _vertex_regions(vertices: np.ndarray, masks: dict[str, np.ndarray]
                    ) -> np.ndarray:
    """把有重叠的官方 mask 标成一个互斥顶点分区（先不含未覆盖补全）。"""
    labels = np.full(len(vertices), -1, dtype=np.int16)
    for mask_name, region_name in _MASK_ASSIGNMENTS:
        labels[masks[mask_name]] = _REGION_ID[region_name]

    # 头发区最后覆盖：官方 scalp 与 face/forehead/neck 有交界重叠，
    # 交界按“头发区”处理，后脑/发际线才不会落成皮肤。
    scalp = masks["scalp"]
    y = vertices[scalp, 1]
    z = vertices[scalp, 2]
    labels[scalp] = _REGION_ID["scalp_side"]
    labels[scalp[y > _SCALP_TOP_Y]] = _REGION_ID["scalp_top"]
    labels[scalp[(y <= _SCALP_TOP_Y) & (z < _SCALP_BACK_Z)]] = \
        _REGION_ID["scalp_back"]
    return labels


def _fill_uncovered(labels: np.ndarray, vertices: np.ndarray,
                    faces: np.ndarray) -> np.ndarray:
    """官方 mask 漏掉的独立连通块：按邻接语义并入最近的分区。

    这些顶点都在被遮挡的内壁，官方语义 mask 没有覆盖：
    - 口腔内壁（邻接 lips）→ `mouth_inside`；
    - 眼窝内壁（邻接 eye_region）→ `eye_region`；
    - 耳内小凹（邻接左右耳）→ 按 x 符号归入左右耳；
    - 其余按邻接标签多数。
    """
    adjacency: dict[int, set[int]] = defaultdict(set)
    for face in faces:
        a, b, c = (int(face[0]), int(face[1]), int(face[2]))
        for u, v in ((a, b), (b, c), (c, a)):
            adjacency[u].add(v)
            adjacency[v].add(u)

    remaining = set(np.flatnonzero(labels < 0).tolist())
    while remaining:
        start = remaining.pop()
        component = [start]
        stack = [start]
        while stack:
            u = stack.pop()
            for w in adjacency[u]:
                if w in remaining:
                    remaining.remove(w)
                    stack.append(w)
                    component.append(w)
        neighbors: set[int] = set()
        for v in component:
            neighbors.update(adjacency[v])
        neighbors.difference_update(component)
        regions = {int(labels[w]) for w in neighbors if labels[w] >= 0}

        if _REGION_ID["lips"] in regions:
            new = _REGION_ID["mouth_inside"]
        elif _REGION_ID["eye_region"] in regions:
            new = _REGION_ID["eye_region"]
        elif regions & {_REGION_ID["left_ear"], _REGION_ID["right_ear"]}:
            new = (_REGION_ID["left_ear"]
                   if float(vertices[component, 0].mean()) > 0
                   else _REGION_ID["right_ear"])
        else:
            counts = Counter(
                int(labels[w]) for w in neighbors if labels[w] >= 0)
            if not counts:
                raise ValueError(
                    f"FLAME 顶点连通块 {component[:5]} 没有已标注的邻接区域，"
                    "无法补齐语义分区")
            new = counts.most_common(1)[0][0]
        labels[component] = new
    return labels


def _face_regions(vertex_labels: np.ndarray, faces: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    face_region = np.zeros(len(faces), dtype=np.int16)
    purity = np.zeros(len(faces), dtype=np.uint8)
    for i, face in enumerate(faces):
        counts = np.bincount(
            vertex_labels[face], minlength=len(REGION_NAMES))
        # REGION_NAMES 已按“越具体越靠前”排好；argmax 平票取第一个。
        chosen = int(np.argmax(counts))
        face_region[i] = chosen
        purity[i] = int(counts[chosen])
    return face_region, purity


def _uv_vertex_regions(vertex_labels: np.ndarray, faces: np.ndarray,
                       uv_faces: np.ndarray, n_uvs: int) -> np.ndarray:
    if uv_faces.shape != faces.shape:
        raise ValueError(
            f"UV 面表与网格面表不一致：{uv_faces.shape} vs {faces.shape}")
    out = np.full(n_uvs, -1, dtype=np.int16)
    conflicts = 0
    for face, uv_face in zip(faces, uv_faces):
        for k in range(3):
            ui = int(uv_face[k])
            label = int(vertex_labels[face[k]])
            if out[ui] < 0:
                out[ui] = label
            elif out[ui] != label:
                conflicts += 1
    if conflicts:
        raise ValueError(
            f"UV 顶点映射冲突 {conflicts} 次：UV 面与网格面没有一一对应")
    if bool((out < 0).any()):
        raise ValueError(
            f"有 {int((out < 0).sum())} 个 UV 顶点没有映射到网格顶点")
    return out


def _check_topology_alignment(base_faces: np.ndarray, base_verts: int,
                             full_faces: np.ndarray) -> int:
    """确认追加拓扑（牙齿）与基础 FLAME 面表一致，返回全顶点数。"""
    if full_faces.shape[0] < base_faces.shape[0] or not np.array_equal(
            full_faces[:len(base_faces)], base_faces):
        raise ValueError("flame_topology 的网格面表与 FLAME 基础面表不一致")
    n_total = int(full_faces.max()) + 1
    n_expected = int(base_verts) + flame_topology.NUM_TEETH_VERTS
    if n_total != n_expected:
        raise ValueError(
            f"拓扑追加了 {n_total - int(base_verts)} 个顶点，"
            f"与牙齿扩展 {flame_topology.NUM_TEETH_VERTS} 不等；"
            "语义区域资产需要先适配该扩展")
    return n_total


def build(flame_dir: Path | str,
          masks_path: Path | str | None = None) -> FlameRegions:
    """从 FLAME 模板和官方 masks 构建分区（不读写缓存资产）。"""
    flame_dir = Path(flame_dir)
    vertices, base_faces = flame_topology.load_template(flame_dir)
    masks_file = (Path(masks_path) if masks_path is not None
                  else _masks_path(flame_dir))
    masks = _load_masks(masks_file, len(vertices))

    labels = _vertex_regions(vertices, masks)
    labels = _fill_uncovered(labels, vertices, base_faces)
    if bool((labels < 0).any()):
        raise ValueError("语义分区仍有未标注顶点")

    topo = flame_topology.build(flame_dir)
    faces = topo["faces"].numpy().astype(np.int64, copy=False)
    uv_faces = topo["uv_faces"].numpy().astype(np.int64, copy=False)
    uvs = topo["uvs"].numpy()
    n_total = _check_topology_alignment(base_faces, len(vertices), faces)

    vertex_labels = np.full(n_total, _REGION_ID["teeth"], dtype=np.int16)
    vertex_labels[:len(labels)] = labels
    face_region, purity = _face_regions(vertex_labels, faces)
    uv_vertex_region = _uv_vertex_regions(
        vertex_labels, faces, uv_faces, len(uvs))
    return FlameRegions(
        names=REGION_NAMES,
        groups=REGION_GROUPS,
        group_names=_GROUP_NAMES,
        region_to_group=_REGION_TO_GROUP.copy(),
        vertex_region=vertex_labels,
        face_region=face_region,
        face_purity=purity,
        uv_vertex_region=uv_vertex_region,
        uv_face_region=face_region.copy(),
        fingerprint=fingerprint(flame_dir),
        source_sha256=_sha256(masks_file),
    )


def _validate_asset(table: FlameRegions) -> None:
    if table.names != REGION_NAMES or table.groups != REGION_GROUPS:
        raise ValueError("语义区域资产的分区表与当前代码版本不一致")
    if len(table.region_to_group) != len(REGION_NAMES):
        raise ValueError("语义区域资产的 region_to_group 长度不一致")
    if len(table.group_names) != len(_GROUP_NAMES):
        raise ValueError("语义区域资产的 group_names 长度不一致")
    n_regions = len(REGION_NAMES)
    arrays = {
        "vertex_region": table.vertex_region,
        "face_region": table.face_region,
        "uv_face_region": table.uv_face_region,
        "uv_vertex_region": table.uv_vertex_region,
    }
    for name, arr in arrays.items():
        if arr.ndim != 1:
            raise ValueError(f"语义区域资产的 {name} 不是一维数组")
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= n_regions):
            raise ValueError(f"语义区域资产的 {name} 含非法 region id")
    if table.face_purity.shape != table.face_region.shape:
        raise ValueError("语义区域资产的 face_purity 与 face_region 长度不一致")
    if table.face_purity.size and (
            int(table.face_purity.min()) < 1
            or int(table.face_purity.max()) > 3):
        raise ValueError("语义区域资产的 face_purity 必须在 1..3")


def _read_asset(path: Path) -> FlameRegions:
    with np.load(path, allow_pickle=False) as data:
        table = FlameRegions(
            names=tuple(str(v) for v in data["names"]),
            groups=tuple(str(v) for v in data["groups"]),
            group_names=tuple(str(v) for v in data["group_names"]),
            region_to_group=np.asarray(
                data["region_to_group"], dtype=np.int16),
            vertex_region=np.asarray(data["vertex_region"], dtype=np.int16),
            face_region=np.asarray(data["face_region"], dtype=np.int16),
            face_purity=np.asarray(data["face_purity"], dtype=np.uint8),
            uv_vertex_region=np.asarray(
                data["uv_vertex_region"], dtype=np.int16),
            uv_face_region=np.asarray(
                data["uv_face_region"], dtype=np.int16),
            fingerprint=str(data["fingerprint"].item()),
            source_sha256=str(data["source_sha256"].item()),
        )
    _validate_asset(table)
    return table


def _write_asset(path: Path, table: FlameRegions) -> None:
    payload = {
        "fingerprint": np.asarray(table.fingerprint),
        "source_sha256": np.asarray(table.source_sha256),
        "names": np.asarray(table.names),
        "groups": np.asarray(table.groups),
        "group_names": np.asarray(table.group_names),
        "region_to_group": table.region_to_group,
        "vertex_region": table.vertex_region,
        "face_region": table.face_region,
        "face_purity": table.face_purity,
        "uv_vertex_region": table.uv_vertex_region,
        "uv_face_region": table.uv_face_region,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as fh:
            np.savez(fh, **payload)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load(flame_dir: Path | str, *, save: bool = True) -> FlameRegions:
    """取语义区域资产：有效缓存 → 内存构建并写回。

    资产有效时不需要官方 `FLAME_masks.pkl`；要重建时缺失会给出下载地址。
    `save=False` 只构建不落盘（测试/只读目录用）。
    """
    flame_dir = Path(flame_dir)
    path = asset_path(flame_dir)
    current = fingerprint(flame_dir)
    masks_file = _masks_path(flame_dir)
    source_sha = _sha256(masks_file) if masks_file.is_file() else None

    if path.is_file():
        try:
            table = _read_asset(path)
        except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile) as e:
            _log.info("语义区域资产不可用（%s），重新构建", e)
        else:
            if table.fingerprint == current and (
                    source_sha is None or table.source_sha256 == source_sha):
                return table

    if source_sha is None:
        raise FileNotFoundError(_missing_masks_message(masks_file))
    table = build(flame_dir, masks_path=masks_file)
    if save:
        try:
            _write_asset(path, table)
        except OSError as e:
            _log.warning(
                "语义区域资产写不进去（%s）；本次使用内存结果，"
                "下次仍会重建", e)
    return table
