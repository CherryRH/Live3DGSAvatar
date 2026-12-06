#!/usr/bin/env python
"""只用 FLAME 头网格对比「整头刚性转」和「真正的颈部蒙皮」。

结论先行：

- 扩展 rig 的 **bone0 是 FLAME 的 root**（颈根，J=(0,-0.146,-0.082)），
  **bone1 才是 neck**（J=(0,-0.009,-0.054)）。转 bone0 等于整颗头绕颈根
  刚性旋转，和 `PoseDriver.turn` 逐位一致（max |Δ| ≈ 1.8e-8），所以看不到
  任何脖子扭转。
- 扩展 rig 的父节点被写成了 `[5,0,0,0,0,-1]`，把 jaw/eyes 挂到了 root 上；
  FLAME 原树是 `[-1,0,1,1,1]`（jaw/eyes 是 neck 的子节点）。所以只转 bone1
  时下巴和眼睛不跟着走，脸会被撕开。
- 把父节点改回 `[5,0,1,1,1,-1]` 再转 bone1，就是 FLAME 原生的转头：
  头（含 jaw/eyes）刚性转，颈根不动，颈段出现 3°→44° 的扭转。
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

SIZE = 560
PAD = 34
CHART_W = 430
FLAT = np_ = None  # placeholder, set in main


def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _twist_color(t: float):
    t = float(min(1.0, max(0.0, t)))
    return (int(40 + 195 * t), int(95 - 45 * t), int(225 - 190 * t))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--rig", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/flame2023_extended.pkl")
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "output/diag/flame_neck_turn.png")
    args = p.parse_args(argv)
    import numpy as np
    import cv2
    from PIL import Image, ImageDraw

    with open(args.rig, "rb") as f:
        rig = pickle.load(f)
    n = int(rig["n_head"])
    V = np.asarray(rig["v_template"], np.float64)[:n]
    W = np.asarray(rig["weights"], np.float64)[:n]
    F = np.asarray(rig["f"], np.int64)
    F = F[np.all(F < n, axis=1)]
    J = np.asarray(rig["J_regressor"], np.float64) @ \
        np.asarray(rig["v_template"], np.float64)
    stored = np.asarray(rig["parents"], np.int64).copy()
    fixed = np.array([5, 0, 1, 1, 1, -1], np.int64)
    print("stored parents", stored, "fixed parents", fixed)

    assert W[:, 5].max() < 1e-6, "head verts carry torso weight"

    def lbs(rot: dict[int, float], parents: np.ndarray) -> np.ndarray:
        rots = np.tile(np.eye(3), (6, 1, 1))
        for b, ang in rot.items():
            a = np.deg2rad(ang)
            rots[b] = np.array([[np.cos(a), 0, np.sin(a)],
                                [0, 1, 0],
                                [-np.sin(a), 0, np.cos(a)]])
        Ms = np.tile(np.eye(4), (6, 1, 1))
        for j in range(6):
            Tj = np.eye(4); Tj[:3, 3] = J[j]
            Tji = np.eye(4); Tji[:3, 3] = -J[j]
            R = np.eye(4); R[:3, :3] = rots[j]
            loc = Tj @ R @ Tji
            par = int(parents[j])
            Ms[j] = (Ms[par] @ loc) if par >= 0 else loc
        vh = np.c_[V, np.ones(len(V))]
        out = np.zeros_like(V)
        for j in range(6):
            w = W[:, j]
            if np.any(w > 1e-4):
                out += w[:, None] * (vh @ Ms[j].T)[:, :3]
        return out

    def rigid(angle: float) -> np.ndarray:
        a = np.deg2rad(angle)
        R = np.array([[np.cos(a), 0, np.sin(a)],
                      [0, 1, 0],
                      [-np.sin(a), 0, np.cos(a)]])
        return (V - J[0]) @ R.T + J[0]

    def twist(verts: np.ndarray) -> np.ndarray:
        """相对 rest 绕 neck 轴（J1）的偏航角。"""
        q = verts - J[1]
        q0 = V - J[1]
        ang = np.degrees(np.arctan2(q[:, 2], q[:, 0]) -
                         np.arctan2(q0[:, 2], q0[:, 0]))
        return (ang + 180.0) % 360.0 - 180.0

    view_yaw = 25.0
    a = np.deg2rad(view_yaw)
    Rv = np.array([[np.cos(a), 0, np.sin(a)],
                   [0, 1, 0],
                   [-np.sin(a), 0, np.cos(a)]])
    rest_view = V @ Rv.T

    neck_m = (V[:, 1] >= -0.20) & (V[:, 1] <= -0.03)
    nc = rest_view[neck_m].mean(0)

    def crop_for(mode: str):
        if mode == "full":
            return (-0.175, 0.175, -0.31, 0.15)
        hw, hh = 0.115, 0.105
        return (nc[0] - hw, nc[0] + hw, nc[1] - hh, nc[1] + hh)

    def render(verts, crop, colors=None):
        vv = verts @ Rv.T
        x0, x1, y0, y1 = crop
        sc = min((SIZE - 36) / (x1 - x0), (SIZE - 36) / (y1 - y0))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        pts = np.stack([SIZE / 2 + (vv[:, 0] - cx) * sc,
                        SIZE / 2 - (vv[:, 1] - cy) * sc], 1)
        img = np.full((SIZE, SIZE, 3), 248, np.uint8)
        tri = vv[F]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
        light = np.array([0.25, 0.55, 0.80]); light /= np.linalg.norm(light)
        shade = 0.30 + 0.70 * np.abs(nrm @ light)
        depth = tri[:, :, 2].mean(1)
        for fi in np.argsort(depth):
            f = F[fi]
            pp = pts[f].astype(np.int32)
            if colors is None:
                c = int(200 * shade[fi])
                col = (c, c, min(255, c + 4))
            else:
                col = _twist_color(np.abs(colors[f]).mean() / 45.0)
            cv2.fillPoly(img, [pp], col)
            cv2.polylines(img, [pp], True, (120, 120, 120), 1)
        return img

    variants = [
        ("rest", V),
        ("whole-head rigid +45\n(= PoseDriver.turn)", rigid(45)),
        ("bone0 root +45\n(= rigid, no twist)", lbs({0: 45}, stored)),
        ("bone1 neck +45\n(parents as stored)", lbs({1: 45}, stored)),
        ("bone1 neck +45\n(parents = FLAME tree)", lbs({1: 45}, fixed)),
    ]

    rows = []
    for mode in ("full", "neck"):
        rows.append([(render(v, crop_for(mode)), lab) for lab, v in variants])
    rows.append([(render(v, crop_for("neck"), colors=twist(v)), lab)
                 for lab, v in variants])

    rad = np.linalg.norm(V[:, [0, 2]] - J[1][[0, 2]], axis=1)

    def profile_chart():
        h, w = SIZE, CHART_W
        img = np.full((h, w, 3), 255, np.uint8)
        y_lo, y_hi = -0.20, 0.05
        ang_hi = 50.0
        ml, mr, mt, mb = 78, 24, 46, 58

        def px(ang):
            return int(ml + (w - ml - mr) * ang / ang_hi)

        def py(y):
            return int(mt + (h - mt - mb) * (y_hi - y) / (y_hi - y_lo))

        for yy in np.arange(-0.20, 0.051, 0.05):
            cv2.line(img, (ml, py(yy)), (w - mr, py(yy)), (228, 228, 228), 1)
        for aa in range(0, 51, 10):
            cv2.line(img, (px(aa), mt), (px(aa), h - mb), (228, 228, 228), 1)
        cv2.line(img, (ml, mt), (ml, h - mb), (40, 40, 40), 2)
        cv2.line(img, (ml, h - mb), (w - mr, h - mb), (40, 40, 40), 2)
        for aa in range(0, 51, 10):
            cv2.putText(img, str(aa), (px(aa) - 8, h - mb + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 40), 1)
        for yy in np.arange(-0.20, 0.051, 0.05):
            cv2.putText(img, f"{yy:.2f}", (ml - 46, py(yy) + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 40), 1)
        cv2.putText(img, "twist angle (deg)", (w // 2 - 70, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
        cv2.putText(img, "height y", (8, mt - 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (40, 40, 40), 1)

        curves = [
            ("rigid / bone0 root", variants[1][1], (40, 60, 220)),
            ("bone1, stored parents", variants[3][1], (30, 140, 40)),
            ("bone1, FLAME parents", variants[4][1], (200, 90, 30)),
        ]
        ys = V[:, 1]
        centers = np.arange(-0.18, 0.041, 0.01)
        for lab, verts, col in curves:
            t = np.abs(twist(verts))
            pts = []
            for c in centers:
                m = (np.abs(ys - c) < 0.01) & (rad > 0.03)
                if m.any():
                    pts.append((px(float(t[m].mean())), py(float(c))))
            for p0, p1 in zip(pts[:-1], pts[1:]):
                cv2.line(img, p0, p1, col, 2)
        for i, (lab, _, col) in enumerate(curves):
            yy = mt + 8 + i * 18
            cv2.line(img, (ml + 8, yy), (ml + 32, yy), col, 3)
            cv2.putText(img, lab, (ml + 38, yy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (40, 40, 40), 1)
        return img

    chart = profile_chart()

    W_img = SIZE * len(variants) + CHART_W
    H_img = (SIZE + PAD) * len(rows) + 78
    sheet = Image.new("RGB", (W_img, H_img), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    f_t = _font(17)
    titles = ["FLAME only, front 3/4",
              "FLAME only, neck close-up",
              "neck close-up, colour = |twist| (blue 0 -> red 45)"]
    for r, row in enumerate(rows):
        y = r * (SIZE + PAD)
        d.text((8, y + 2), titles[r], fill=(20, 20, 20), font=f_t)
        for c, (img, label) in enumerate(row):
            pim = Image.fromarray(img)
            pd = ImageDraw.Draw(pim)
            pd.multiline_text((10, 8), label, fill=(0, 0, 0), font=f_t,
                              spacing=2)
            sheet.paste(pim, (c * SIZE, y + PAD - 4))
    chart_y = (SIZE + PAD) * (len(rows) - 1) + PAD - 4
    sheet.paste(Image.fromarray(chart), (SIZE * len(variants), chart_y))
    d = ImageDraw.Draw(sheet)
    d.text((SIZE * len(variants) + 8, chart_y - 24),
           "twist vs height", fill=(20, 20, 20), font=f_t)

    by = (SIZE + PAD) * len(rows) + 6
    bar = np.zeros((18, 240, 3), np.uint8)
    for i in range(240):
        bar[:, i] = _twist_color(i / 239.0)
    sheet.paste(Image.fromarray(bar), (60, by))
    for ang in (0, 15, 30, 45):
        x = 60 + int(240 * ang / 45.0)
        d.line([(x, by - 3), (x, by + 18)], fill=(30, 30, 30))
        d.text((x - 7, by + 20), f"{ang}", fill=(30, 30, 30), font=_font(13))
    d.text((60 + 250, by + 2), "twist deg", fill=(30, 30, 30), font=_font(14))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print("saved", args.out)

    ys = V[:, 1]
    print(f"\n{'band':>18} {'rigid':>8} {'bone0':>8} {'flat':>8} {'fixed':>8}")
    ang = {lbl: twist(v) for lbl, v in variants[1:]}
    for lo, hi in [(-0.14, -0.11), (-0.11, -0.09), (-0.09, -0.07),
                   (-0.07, -0.05), (-0.05, -0.03), (-0.03, -0.01)]:
        m = (ys >= lo) & (ys < hi) & (rad > 0.03)
        if not m.any():
            continue
        print(f"y[{lo:+.2f},{hi:+.2f})  " +
              " ".join(f"{ang[lbl][m].mean():8.1f}" for lbl, _ in variants[1:]))
    print("\nmax |rigid - bone0| =",
          float(np.abs(variants[1][1] - variants[2][1]).max()))
    for i, (lab, _) in enumerate(variants[1:], start=1):
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        l0 = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
        l1 = np.linalg.norm(variants[i][1][e[:, 0]] -
                            variants[i][1][e[:, 1]], axis=1)
        r = l1 / np.maximum(l0, 1e-9)
        print(f"stretch {lab.splitlines()[0]:>18}: {r.min():.2f} .. {r.max():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
