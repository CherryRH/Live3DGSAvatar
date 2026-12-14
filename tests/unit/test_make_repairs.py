"""修复图参考帧选择的纯 CPU 测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def test_pick_ref_frames_uses_training_range_and_splits() -> None:
    """左右取训练段极值；ref=4 再加区间中点，ref=5 加两个三等分点。"""
    from live3dgsavatar.repair.generate import _pick_ref_frames

    yaw = np.array([-10.0, 0.0, 10.0, -30.0, 40.0, 5.0, 100.0])
    # 训练段只到前 6 帧 → 区间 [-30, 40]，最后那个 100° 的留出帧不能选
    picked2 = _pick_ref_frames(yaw, 6, base_idx=1, count=2)
    assert [round(float(yaw[i])) for i in picked2] == [-30, 40]
    picked3 = _pick_ref_frames(yaw, 6, base_idx=1, count=3)
    assert sorted(round(float(yaw[i])) for i in picked3) == [-30, 5, 40]
    picked4 = _pick_ref_frames(yaw, 6, base_idx=1, count=4)
    assert 100.0 not in [float(yaw[i]) for i in picked4]
    assert len(picked4) == 4


def test_pick_ref_frames_skips_base_and_duplicates() -> None:
    from live3dgsavatar.repair.generate import _pick_ref_frames

    yaw = np.array([0.0, 20.0, -20.0])
    picked = _pick_ref_frames(yaw, len(yaw), base_idx=0, count=2)
    assert sorted(picked) == [1, 2]


# ------------------------------------------------- 角度下限（min_yaw） --

def _rot6d_yaw(deg: float) -> np.ndarray:
    """绕 y 轴旋转 `deg` 的 rot6d（`blend_weight[100:106]` 的约定）。"""
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.concatenate([R[0], R[1]])


def _write_yaw_dataset(root, yaws) -> None:
    root.mkdir(parents=True, exist_ok=True)
    weight = np.zeros((len(yaws), 129), np.float32)
    for i, deg in enumerate(yaws):
        weight[i, 100:106] = _rot6d_yaw(float(deg))
    np.savez(root / "render_inputs.npz", blend_weight=weight)


def test_auto_angles_applies_min_yaw_floor(tmp_path) -> None:
    """分位数起点太低时用 `min_yaw` 兜住：近正脸不生成修复图。

    单侧分布高度偏斜时 p90 会落在很小角度（user1 正侧 p90=8°），
    没有下限会让修复图从 10° 就开始，白花 SyncFix 预算。
    """
    from live3dgsavatar.repair.generate import _auto_angles

    # 正侧：200 个 0.5–3° 的"几乎正脸" + 一条 40–90 的长尾（p90 落在小角度）；
    # 负侧：只有 40–90 的均匀分布（p90 落在 85°）。两侧分布刻意不对称。
    yaws = (list(np.linspace(0.5, 3.0, 200))
            + list(np.arange(40, 91, 5))
            + [-float(v) for v in np.arange(40, 91, 5)])
    root = tmp_path / "ds"
    _write_yaw_dataset(root, yaws)

    yaw_auto, _ = _auto_angles(root, len(yaws), step=5.0, quantile=90.0,
                               extrapolate=90.0)
    assert yaw_auto and min(abs(v) for v in yaw_auto) < 25

    yaw_floor, _ = _auto_angles(root, len(yaws), step=5.0, quantile=90.0,
                                extrapolate=90.0, min_yaw=25.0)
    assert yaw_floor, "下限不应把角度清空"
    assert all(abs(v) >= 25.0 for v in yaw_floor), yaw_floor
    # 两侧都要保留（只裁掉近正脸，不是砍掉一整侧）
    assert any(v > 0 for v in yaw_floor) and any(v < 0 for v in yaw_floor)

def test_ordered_refs_puts_base_first(tmp_path) -> None:
    """参考图必须有序：base 永远第一（SyncFix 按字典序取前 N 张）。"""
    from PIL import Image

    from live3dgsavatar.repair.generate import _ordered_refs

    refs = tmp_path / "refs"
    refs.mkdir()
    for name in ("auto_00010.png", "base_00292.png", "auto_00005.png"):
        Image.new("RGB", (4, 4), (128, 128, 128)).save(refs / name)
    ordered = _ordered_refs(refs, tmp_path / "work")
    names = sorted(p.name for p in ordered.glob("*.png"))
    assert names[0].startswith("00_base_")
    assert len(names) == 3


def test_render_alpha_crops_only_background(tmp_path) -> None:
    """`mask: render` 只按渲染 alpha 去背景，不做颜色抠图。"""
    import numpy as np
    from PIL import Image

    from live3dgsavatar.repair.generate import _render_rgba

    src = tmp_path / "syncfix"
    src.mkdir()
    arr = np.full((6, 6, 3), 128, np.uint8)
    arr[2:5, 2:5] = 250                      # 白色衣领：不能被当成背景
    Image.fromarray(arr).save(src / "a.png")
    out = tmp_path
    (out / "render_alpha").mkdir()
    alpha = np.zeros((6, 6), np.uint8)
    alpha[1:6, 1:6] = 255
    Image.fromarray(alpha).save(out / "render_alpha" / "a.png")
    dst = tmp_path / "matte"
    _render_rgba(src, dst, out)
    got = np.asarray(Image.open(dst / "a.png").convert("RGBA"))
    assert got[3, 3, 3] == 255, "衣领必须保留 alpha"
    assert got[0, 0, 3] == 0, "背景必须被去掉"
    assert tuple(got[3, 3, :3]) == (250, 250, 250), "RGB 不应被 matte 改写"


def test_accept_uses_ratio_thresholds(tmp_path) -> None:
    """判据用比例；同样的破洞比例在不同分辨率下结论一致。"""
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace

    from live3dgsavatar.repair.generate import _accept

    out = tmp_path / "work"
    (out / "flame_surface").mkdir(parents=True)
    (out / "render_alpha").mkdir()
    (out / "matte").mkdir()
    surf = np.zeros((200, 200), np.uint8)
    surf[50:150, 50:150] = 255
    Image.fromarray(surf).save(out / "flame_surface" / "x.png")
    ra = np.ones((200, 200), np.uint8) * 255
    Image.fromarray(ra).save(out / "render_alpha" / "x.png")
    im = np.zeros((200, 200, 4), np.uint8)
    im[50:150, 50:145, 3] = 255               # 右侧 5px 缺失 = 5%
    Image.fromarray(im).save(out / "matte" / "x.png")
    args = SimpleNamespace(mask_mode="key", max_hole_px=0, max_hole_ratio=0.02,
                           max_invented_px=0, max_invented_ratio=0.03,
                           invented_dilate=8)
    ok, reason, metrics = _accept("x", out / "matte", out, args)
    assert not ok and "破洞" in reason
    assert metrics["hole_ratio"] == pytest.approx(0.05, abs=0.01)

    args.max_hole_ratio = 0.10
    assert _accept("x", out / "matte", out, args)[0] is True

def test_render_alpha_removes_background_fringe_on_edges(tmp_path) -> None:
    """边缘带里颜色≈背景的像素要被判成背景（去灰边），内部不受影响。"""
    import numpy as np
    from PIL import Image

    from live3dgsavatar.repair.generate import _render_rgba

    src = tmp_path / "syncfix"
    src.mkdir()
    bg = 204
    rgb = np.full((20, 20, 3), bg, np.uint8)
    rgb[5:15, 5:15] = (30, 25, 20)            # 主体（头发）
    rgb[5:7, 5:15] = bg                       # 主体内部上沿被 SyncFix 画成背景色
    rgb[10:12, 10:12] = (250, 250, 250)       # 内部白衣领
    Image.fromarray(rgb).save(src / "x.png")
    out = tmp_path
    (out / "render_alpha").mkdir()
    alpha = np.zeros((20, 20), np.uint8)
    alpha[5:15, 5:15] = 255
    Image.fromarray(alpha).save(out / "render_alpha" / "x.png")
    dst = tmp_path / "matte"
    _render_rgba(src, dst, out, view_bg=0.8, edge_key_tol=16)
    got = np.asarray(Image.open(dst / "x.png").convert("RGBA"))
    assert got[6, 10, 3] == 0, "边缘灰带必须去掉"
    assert got[11, 11, 3] == 255, "内部白衣领必须保留"
    assert tuple(got[11, 11, :3]) == (250, 250, 250)


def test_parse_args_uses_caller_config(tmp_path) -> None:
    """实例/阶段合并后的 cfg 必须生效（此前 generate 自己 load，覆盖被丢）。"""
    from live3dgsavatar.config import load_config
    from live3dgsavatar.repair.generate import parse_args

    cfg = load_config()
    cfg.set("train.pipeline.repair.mask", "matte")
    args = parse_args(["--out", str(tmp_path)], cfg=cfg)
    assert args.mask_mode == "matte"
