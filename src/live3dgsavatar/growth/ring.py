"""生长路线：从颈根环往下"长出"躯干表面（**不依赖任何躯干资产**）。

统一模型的躯干是从 `torso_asset` 的 UV 初始化出来的 —— 那套几何是**手写参数**
（`shoulder_width: 0.215`、`drop: 0.42`、`profile: smooth`），对任何人都一样，
而且有一半落在画面外。生长路线换一个来源：**颈根环**。

颈根环是 FLAME 网格的真实边界（`build_torso.py` 用的也是它），它逐帧跟着头动，
所以"头 → 身体"的接缝天然连续。躯干的每一环由它往下铺：

1. **深度连续**：环的前后厚度按颈根环自己的前后比缩放（不重新猜一个数），
   截面中心跟着颈根环走。
2. **宽度由图像给**：每一环的半宽 = 该行 GT 前景的左右极值换算成米，
   相邻环之间的宽度变化受斜率上限约束（防抖）。这是和资产最大的区别：
   资产写死肩宽，这里量的是这个人。
3. **只在看得见的地方出生**：该行在 GT 里没有前景、或出了画面就停。

生出来的高斯**出生即自由**（`detached`，世界坐标、无形变基）：它们属于躯干，
不该跟着头动。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["GrownSurface", "build_surface", "boundary_loops", "neck_ring"]


# --------------------------------------------------------------- 颈根环 --
def boundary_loops(faces: np.ndarray) -> list[np.ndarray]:
    """网格的边界环（只被一个三角面使用的边连成的闭合环）。"""
    f = np.asarray(faces, dtype=np.int64)
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"faces 应为 [F,3]，实际 {f.shape}")
    edge = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]),
                   axis=1)
    uniq, counts = np.unique(edge, axis=0, return_counts=True)
    bnd = uniq[counts == 1]

    adj: dict[int, list[int]] = {}
    for a, b in bnd:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))

    loops: list[np.ndarray] = []
    seen: set[int] = set()
    for start in adj:
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        prev, cur = None, start
        while True:
            nxt = [n for n in adj[cur] if n != prev]
            if not nxt:
                break
            step = nxt[0]
            if step == loop[0] or step in seen:
                break
            loop.append(step)
            seen.add(step)
            prev, cur = cur, step
        if len(loop) >= 8:
            loops.append(np.asarray(loop, dtype=np.int64))
    loops.sort(key=len, reverse=True)
    return loops


def neck_ring(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """颈根环的顶点下标，按绕 y 轴的方位角排好序（环序单调，不会扭转）。

    Args:
        verts: `[V,3]` **参考姿态**下的顶点（世界坐标）
        faces: `[F,3]`

    Returns:
        `[K]` 有序下标
    """
    v = np.asarray(verts, dtype=np.float64)
    loops = boundary_loops(faces)
    if not loops:
        raise ValueError("网格没有边界环：无法定位颈根")
    # 脖子环是 y 最低的那个（其余是嘴/眼窝）
    ring = min(loops, key=lambda lp: float(v[lp, 1].mean()))
    p = v[ring]
    ang = np.arctan2(p[:, 2] - p[:, 2].mean(), p[:, 0] - p[:, 0].mean())
    order = np.argsort(ang)
    return ring[order]


# ------------------------------------------------------------- 投影工具 --
def _project(pts: np.ndarray, K: np.ndarray, R: np.ndarray,
             T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cam = pts @ R.T + T
    z = cam[:, 2]
    uv = cam @ K.T
    return uv[:, :2] / np.clip(z[:, None], 1e-6, None), z


def _unproject(uv: np.ndarray, depth: np.ndarray, K: np.ndarray, R: np.ndarray,
               T: np.ndarray) -> np.ndarray:
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    d = np.asarray(depth, dtype=np.float64).reshape(-1)
    if d.size == 1:
        d = np.repeat(d, uv.shape[0])
    cam = np.stack([(uv[:, 0] - cx) / fx * d,
                    (uv[:, 1] - cy) / fy * d, d], axis=1)
    return (cam - T) @ R


# ----------------------------------------------------------------- 表面 --
@dataclass
class GrownSurface:
    """一次生长出的躯干表面（世界坐标，出生即自由）。"""

    xyz: np.ndarray        # [M,3]
    rotation: np.ndarray   # [M,4] 四元数 WXYZ
    scaling: np.ndarray    # [M,3] 线性（米），切向/竖向/法向
    color: np.ndarray      # [M,3] [0,1]
    rings: int
    samples: int
    height_m: float

    @property
    def count(self) -> int:
        return int(self.xyz.shape[0])


def _median_rgb(image: np.ndarray, uv: np.ndarray) -> np.ndarray | None:
    """在 `uv` 处取 3×3 中位色（越界返回 None）。"""
    h, w = image.shape[:2]
    x = int(round(float(uv[0])))
    y = int(round(float(uv[1])))
    if x < 1 or y < 1 or x >= w - 1 or y >= h - 1:
        return None
    patch = image[y - 1:y + 2, x - 1:x + 2].reshape(-1, image.shape[2])
    return np.median(patch, axis=0)


def build_surface(ring_pts: np.ndarray, *, K: np.ndarray, R: np.ndarray,
                  T: np.ndarray, mask: np.ndarray, image: np.ndarray,
                  step: float = 0.008, spacing: float = 0.009,
                  margin: float = 0.004, max_rings: int = 64,
                  max_slope: float = 0.6,
                  normal_scale: float = 0.0004,
                  arc_deg: float = 360.0) -> GrownSurface:
    """从颈根环往下铺出躯干表面。

    Args:
        ring_pts: `[K,3]` 颈根环顶点（参考姿态，世界坐标）
        K / R / T: 相机（`scene.K` 等）
        mask: `[H,W]` bool，参考帧的 GT 前景（**身体**轮廓，不含背景）
        image: `[H,W,3]` float `[0,1]`，参考帧原图（取颜色）
        step: 环间距（米）
        spacing: 环上采样间距（米），每环的采样数按周长自适应
        margin: 相对 GT 轮廓内缩（米），避免出生在轮廓边上
        max_rings: 最多铺多少环
        max_slope: 相邻环半宽的相对变化上限（`|Δhx| ≤ max_slope·step`）
        normal_scale: 法向厚度（米）
        arc_deg: 环采样弧段（度）；360=整圈，<360 只铺前向布面

    Returns:
        `GrownSurface`
    """
    v = np.asarray(ring_pts, dtype=np.float64)
    c0 = v.mean(axis=0)
    hx0 = float(np.abs(v[:, 0] - c0[0]).max())
    hz0 = float(np.abs(v[:, 2] - c0[2]).max())
    if hx0 <= 1e-4 or hz0 <= 1e-4:
        raise ValueError(f"颈根环退化：hx={hx0:.4f} hz={hz0:.4f}")
    ratio = hz0 / hx0

    f = float(K[0, 0])
    h, w = mask.shape
    rows: list[dict] = []
    last_rgb = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    hx_prev = hx0
    for r in range(1, int(max_rings) + 1):
        y = c0[1] - r * step
        probe = np.array([[c0[0], y, c0[2]]])
        uv, z = _project(probe, K, R, T)
        depth = float(z[0])
        row = int(round(float(uv[0, 1])))
        if depth <= 0 or row < 0 or row >= h:
            break
        cols = np.nonzero(mask[row])[0]
        if cols.size < 8:
            break
        left, right = int(cols.min()), int(cols.max())
        if right - left < 8:
            break
        # 轮廓左右极值 → 米：用**该行的深度**换算
        uvl = np.array([[left + 0.5, row + 0.5]])
        uvr = np.array([[right + 0.5, row + 0.5]])
        xl = float(_unproject(uvl, depth, K, R, T)[0, 0])
        xr = float(_unproject(uvr, depth, K, R, T)[0, 0])
        cx = 0.5 * (xl + xr)
        hx = max(0.5 * (xr - xl) - margin, 1e-3)
        # 斜率限制：不让宽度在相邻环之间跳（GT 轮廓在手臂处会有台阶）
        lim = max_slope * step
        hx = float(np.clip(hx, hx_prev - lim, hx_prev + lim))
        hx = max(hx, 0.35 * hx_prev)
        hz = max(ratio * hx, 1e-3)

        arc = float(np.clip(arc_deg, 30.0, 360.0)) * np.pi / 180.0
        n = int(max(12, round(arc * np.sqrt(0.5 * (hx * hx + hz * hz))
                              / spacing)))
        if arc >= 2 * np.pi - 1e-6:
            ang = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        else:
            ang = np.linspace(-0.5 * arc, 0.5 * arc, n, endpoint=True)
        px = cx + hx * np.sin(ang)
        pz = c0[2] + hz * np.cos(ang)
        pts = np.stack([px, np.full(n, y), pz], axis=1)
        # 椭圆外法向：((x-cx)/hx², 0, (z-cz)/hz²) 归一化
        nrm = np.stack([np.sin(ang) / hx, np.zeros(n), np.cos(ang) / hz], axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        # 环向切向
        tan = np.stack([np.cos(ang) * hx, np.zeros(n), -np.sin(ang) * hz], axis=1)
        tan /= np.clip(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9, None)

        uv, _ = _project(pts, K, R, T)
        cols_p = np.round(uv[:, 0]).astype(int)
        rows_p = np.round(uv[:, 1]).astype(int)
        inside = (cols_p >= 0) & (cols_p < w) & (rows_p >= 0) & (rows_p < h)
        rgbs = np.empty((n, 3), dtype=np.float64)
        for k in range(n):
            rgb = None
            if inside[k] and mask[rows_p[k], cols_p[k]]:
                rgb = _median_rgb(image, uv[k])
            if rgb is None:
                rgb = last_rgb
            else:
                last_rgb = rgb
            rgbs[k] = rgb

        arc = 2 * np.pi * np.sqrt(0.5 * (hx * hx + hz * hz)) / n
        sig_t = max(0.6 * arc, 0.4 * spacing)
        sig_v = max(0.6 * step, 0.4 * spacing)
        rows.append({
            "pts": pts, "nrm": nrm, "tan": tan, "rgb": rgbs,
            "scale": np.tile([sig_t, sig_v, normal_scale], (n, 1)),
        })
        hx_prev = hx

    if not rows:
        raise RuntimeError("生长失败：颈根环下方没有任何有效行（检查 GT 掩码/相机）")

    pts = np.concatenate([r["pts"] for r in rows])
    nrm = np.concatenate([r["nrm"] for r in rows])
    tan = np.concatenate([r["tan"] for r in rows])
    rgb = np.concatenate([r["rgb"] for r in rows])
    scale = np.concatenate([r["scale"] for r in rows])

    # 高斯的局部轴：x = 环向切向，y = 向下，z = 外法向
    down = np.array([0.0, -1.0, 0.0])
    v = np.cross(nrm, tan)                       # 与 (tan, nrm) 正交的"向下"轴
    flip = (v @ down) < 0
    v[flip] *= -1.0
    v /= np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)
    # 重新正交化 tan，保证 (tan, v, n) 右手系
    tan = np.cross(v, nrm)
    tan /= np.clip(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9, None)

    m = np.stack([tan, v, nrm], axis=2)          # [M,3,3]，列为基
    quat = _matrix_to_quat(m)
    return GrownSurface(xyz=pts, rotation=quat, scaling=scale, color=rgb,
                        rings=len(rows), samples=len(rows[0]["pts"]),
                        height_m=len(rows) * step)


def _matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """`[M,3,3]` 旋转矩阵 → `[M,4]` 四元数 WXYZ（与 `deform.bind` 同约定）。"""
    q = np.empty((m.shape[0], 4), dtype=np.float64)
    for i, r in enumerate(m):
        t = float(r[0, 0] + r[1, 1] + r[2, 2])
        if t > 0.0:
            s = np.sqrt(t + 1.0) * 2.0
            q[i] = [0.25 * s, (r[2, 1] - r[1, 2]) / s,
                    (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            q[i] = [(r[2, 1] - r[1, 2]) / s, 0.25 * s,
                    (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            q[i] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s,
                    0.25 * s, (r[1, 2] + r[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            q[i] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s,
                    (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q /= np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-9, None)
    return q
