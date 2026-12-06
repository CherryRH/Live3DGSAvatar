#!/usr/bin/env python
"""把焊接管网格（FLAME 头 + 躯干管）套到 user1 的原始帧上，只看网格拟合。

不训练、不生成高斯：逐帧取数据集的 FLAME 重建（头部），躯干管保持
`flame2023_welded.npz` 里的静态世界坐标（和统一模型训练时一致），用同一
台相机投影，叠在原图上。

输出三行：原图 / 叠加（绿=躯干轮廓，黄=人物 alpha 轮廓）/ 纯网格。
同时打印躯干带（胸口）的宽度覆盖，方便判断"管"够不够宽。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

TILE = 512


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--subject", default="user1")
    p.add_argument("--mesh", type=Path,
                   default=REPO_ROOT / "data/shoulder_mesh/flame2023_welded.npz")
    p.add_argument("--frames", default="0,800,1600,2302,3000")
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "output/diag/weld_fit_user1.png")
    args = p.parse_args(argv)
    import numpy as np
    import cv2
    from PIL import Image, ImageDraw

    data = REPO_ROOT / "datasets" / args.subject
    with np.load(data / "render_inputs.npz", allow_pickle=True) as d:
        meshes = np.asarray(d["mesh"], np.float64)
        K = np.asarray(d["K"], np.float64)
        w2v = np.asarray(d["w2v"], np.float64)
        names = np.asarray(d["names"])
    with np.load(args.mesh) as z:
        Vt = np.asarray(z["verts"], np.float64)
        Ft = np.asarray(z["faces"], np.int64)
        n_head = int(z["n_head"])
        ring_n = int(z["torso_ring_count"])
        band_rings = int(z["band_rings"]) if "band_rings" in z.files else 1
        head_ring = np.asarray(z["head_ring"], np.int64)
    R, t = w2v[:3, :3], w2v[:3, 3]
    # 躯干 = 所有含躯干顶点的面（含焊带），纯头面不算
    torso_f = Ft[Ft.max(1) >= n_head]
    n_band = (band_rings - 1) * ring_n
    kn = band_rings - 1

    def compose(fi):
        """头逐帧，焊带跟着当帧颈环重建，躯干静态。"""
        head = meshes[fi]
        if kn <= 0:
            return np.concatenate([head, Vt[n_head:]], 0)
        p_neck = head[head_ring]
        p_tube = Vt[n_head + n_band:n_head + n_band + ring_n]
        band = np.stack([(1 - t) * p_neck + t * p_tube
                         for t in np.arange(1, kn + 1) / (kn + 1)], 0)
        return np.concatenate([head, band.reshape(-1, 3),
                               Vt[n_head + n_band:]], 0)
    print("head faces", np.sum(np.all(Ft < n_head, axis=1)),
          "torso faces", len(torso_f))

    def project(V):
        cam = V @ R.T + t
        uv = cam @ K.T
        return uv[:, :2] / np.clip(cam[:, 2:3], 1e-6, None), cam[:, 2]

    def raster(uv, faces, size=TILE):
        m = np.zeros((size, size), np.uint8)
        for f in uv[faces]:
            cv2.fillPoly(m, [np.round(f).astype(np.int32)], 1)
        return m.astype(bool)

    def shaded(V, uv, depth, faces):
        img = np.full((TILE, TILE, 3), 255, np.uint8)
        tri = V[faces]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
        light = np.array([0.3, 0.6, 0.75]); light /= np.linalg.norm(light)
        sh = 0.25 + 0.75 * np.abs(nrm @ light)
        order = np.argsort(depth[faces].mean(1))[::-1]
        for i in order:
            f = faces[i]
            c = int(235 * sh[i])
            cv2.fillPoly(img, [np.round(uv[f]).astype(np.int32)],
                         (c, c, min(255, c + 5)))
            cv2.polylines(img, [np.round(uv[f]).astype(np.int32)], True,
                          (170, 170, 170), 1)
        return img

    frames = [int(x) for x in args.frames.split(",") if x.strip()]
    cols = []
    print(f"\n{'frame':>5} {'torso cov':>9} {'mesh w':>7} {'person w':>8} "
          f"{'ratio':>6}")
    for fi in frames:
        name = str(names[fi])
        rgba = np.array(Image.open(data / "images" / f"{name}.png"))
        img = rgba[:, :, :3]
        alpha = rgba[:, :, 3] > 128
        V = compose(fi)
        uv, depth = project(V)
        m_all = raster(uv, Ft)
        m_torso = raster(uv, torso_f)
        gt = img.copy()
        ov = img.copy()
        # 躯干：半透明绿 + 绿轮廓；人物：黄轮廓
        ov[m_torso] = (0.45 * ov[m_torso] + 0.55 * np.array([80, 210, 120])
                       ).astype(np.uint8)
        cs, _ = cv2.findContours(m_torso.astype(np.uint8), cv2.RETR_LIST,
                                 cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cs, -1, (0, 150, 40), 2)
        cs2, _ = cv2.findContours(alpha.astype(np.uint8), cv2.RETR_LIST,
                                  cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cs2, -1, (255, 210, 40), 1)
        mesh_img = shaded(V, uv, depth, Ft)
        cols.append((gt, ov, mesh_img))

        band = np.zeros((TILE, TILE), bool)
        band[400:470] = True
        pa = alpha & band
        pm = m_torso & band
        cov = (pa & pm).sum() / max(pa.sum(), 1)
        if pa.any() and pm.any():
            xs = np.nonzero(pa)[1]
            xs2 = np.nonzero(pm)[1]
            pw = np.percentile(xs, 98) - np.percentile(xs, 2)
            mw = np.percentile(xs2, 98) - np.percentile(xs2, 2)
        else:
            pw = mw = float("nan")
        print(f"{fi:5d} {cov:9.3f} {mw:7.1f} {pw:8.1f} {mw / pw:6.2f}")
        if fi == frames[0]:
            top = int(np.nonzero(m_torso.any(1))[0].min())
            print(f"  tube top row {top}; per-row widths:")
            for row in (400, 440, 480):
                pa = np.nonzero(alpha[row])[0]
                pm = np.nonzero(m_torso[row])[0]
                print(f"    row {row}: person {pa.max() - pa.min():3d}px, "
                      f"tube {pm.max() - pm.min():3d}px")

    h, w = TILE, TILE
    sheet = Image.new("RGB", (w * len(cols), h * 3 + 46), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    titles = ["GT", "GT + tube (green) / person alpha (yellow)", "mesh only"]
    for r, title in enumerate(titles):
        d.text((8, r * (h + 16) + 2), title, fill=(20, 20, 20))
    for c, (gt, ov, mi) in enumerate(cols):
        for r, im in enumerate((gt, ov, mi)):
            sheet.paste(Image.fromarray(im), (c * w, r * (h + 16) + 16))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
