"""PoseDriver：头转必须与烘焙数据闭环，且是整头绕颈根的刚性旋转。

评审 A2 的黄金测试：`turn(idx, 0)` 必须逐位等于数据集里的 mesh；大角度时
所有顶点一起绕颈根转，两两距离不变（与 RDF 的 global 整头语义一致）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from live3dgsavatar.tracking.pose_drive import PoseDriver

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET = REPO_ROOT / "datasets" / "bala"


def _flame_dir() -> Path | None:
    """本机可用的 FLAME 资产：优先 2020，其次仓库里的 2023。"""
    for name, files in (("FLAME2020", ("generic_model.pkl",)),
                        ("FLAME2023", ("generic_model.pkl", "flame2023.pkl"))):
        path = REPO_ROOT / "data" / name
        if any((path / f).is_file() for f in files):
            return path
    return None


def _driver(neck_skin: bool = True) -> PoseDriver:
    flame = _flame_dir()
    if not (DATASET / "render_inputs.npz").is_file():
        pytest.skip("缺少 datasets/bala（仅本地可用）")
    if flame is None:
        pytest.skip("缺少 FLAME 资产")
    return PoseDriver(DATASET, flame_dir=flame, neck_skin=neck_skin)


def test_turn_zero_is_identity() -> None:
    """dyaw=dpitch=0 时必须与烘焙 mesh 逐位一致（评审 A2 的闭环）。"""
    driver = _driver()
    with np.load(DATASET / "render_inputs.npz", allow_pickle=True) as d:
        mesh = np.asarray(d["mesh"], dtype=np.float32)
        weight = np.asarray(d["blend_weight"], dtype=np.float32)
    for idx in (0, min(500, driver.frames - 1)):
        turned = driver.turn(idx, 0.0, 0.0)
        err = float((turned.mesh - mesh[idx]).abs().max())
        assert err == 0.0, f"frame {idx}: turn(0) 与烘焙 mesh 差 {err:.3e} m"
        assert np.array_equal(turned.weight.numpy(), weight[idx]), \
            f"frame {idx}: turn(0) 不应改驱动参数"


def test_turn_is_rigid_about_neck_root() -> None:
    """整头绕颈根刚性旋转：不是颈椎蒙皮，也不是只转头骨。

    - 所有顶点一起转，任意两点的距离保持不变；
    - 颈根带也随整头转，位移与头骨同量级（不是蒙皮那样≈0）；
    - 头骨顶点整体转出去。
    """
    driver = _driver(neck_skin=False)
    idx = driver.base_index()
    mesh = driver.mesh[idx]
    turned = driver.turn(idx, 60.0, 0.0)
    w = driver.head_weight
    root = w < 0.2
    head = w > 0.99

    root_move = float((turned.mesh[root] - mesh[root]).norm(dim=-1).mean())
    head_move = float((turned.mesh[head] - mesh[head]).norm(dim=-1).mean())
    assert head_move > 0.05, f"头骨移动 {head_move:.3f} m"
    assert root_move > 0.5 * head_move, (
        f"颈根移动 {root_move:.3f} m，头骨 {head_move:.3f} m："
        "颈根没有跟着整头刚性转（疑似仍在做颈椎蒙皮）")

    sample = torch.tensor([0, 100, 1000, 3000, 5082])
    before = (mesh[sample][:, None] - mesh[sample][None]).norm(dim=-1)
    after = (turned.mesh[sample][:, None]
             - turned.mesh[sample][None]).norm(dim=-1)
    assert torch.allclose(before, after, atol=1e-4), "头转不是刚体变换"


def test_body_transform_is_translation_not_head_yaw() -> None:
    """躯干只跟身体平移，不能把头转当成身体旋转（否则肩膀跟着头转）。

    旧实现对颈根带做 Kabsch：颈根环会绕自身中心随头转，Kabsch 于是得到
    50–60° 的"身体旋转"，肩膀被带着转。现在只取质心平移。
    """
    driver = _driver()
    base = driver.base_index()
    idx = min(driver.frames - 1, base + 400)
    R, t = driver.body_transform(idx, base=base)
    assert torch.allclose(R, torch.eye(3), atol=1e-6), "body_transform 不应含旋转"
    band = driver.head_weight < 0.2
    c0 = driver.mesh[base][band].mean(dim=0)
    c1 = driver.mesh[idx][band].mean(dim=0)
    err = float((c0.double() + t.double() - c1.double()).norm())
    assert err < 1e-4, f"质心没对齐：{err:.4f} m"


def test_turn_is_cached() -> None:
    """同样参数第二次调用应命中缓存（同一对象）。"""
    driver = _driver()
    a = driver.turn(0, 30.0, 0.0)
    b = driver.turn(0, 30.0, 0.0)
    assert a is b


def test_head_weight_covers_teeth() -> None:
    """头骨权重覆盖 60 个牙齿顶点（支点/身体带判断仍会用到）。"""
    driver = _driver()
    assert driver.head_weight.shape[0] == 5083
    teeth = driver.head_weight[-60:]
    assert float(teeth.min()) > 0.5


def test_neck_lbs_keeps_root_fixed_and_chin_rigid() -> None:
    """FLAME 原生 neck LBS：root 不动、头/下巴/眼睛刚性，且≈forward(neck=R)。"""
    driver = _driver(neck_skin=True)
    idx = driver.base_index()
    mesh = driver.mesh[idx]
    turned = driver.turn(idx, 60.0, 0.0)
    w = driver.head_weight
    root = w < 0.2          # 颈根/胸
    head = w > 0.99         # 脸/下巴/眼睛/头
    root_move = float((turned.mesh[root] - mesh[root]).norm(dim=-1).mean())
    head_move = float((turned.mesh[head] - mesh[head]).norm(dim=-1).mean())
    assert root_move < 0.015, f"颈根移动 {root_move:.4f} m（应≈0）"
    assert head_move > 0.05, f"头/脸移动 {head_move:.3f} m"

    # 与原生 FlameModel.forward(neck=R) 对比（差异只应来自 posedirs）。
    # 没有 RDF 的资产走 rest→baked Kabsch 兜底，跳过原生对比。
    if driver._x is None:
        return
    from live3dgsavatar.core.deform.rigid import kabsch
    from live3dgsavatar.tracking.param_map import (rotvec_to_matrix,
                                                   split_pose)
    flame = driver.flame
    x = driver._x[idx:idx + 1].float()
    p = split_pose(x)
    nk = rotvec_to_matrix(p["neck"].double())
    g = rotvec_to_matrix(p["global"].double())
    jw = rotvec_to_matrix(p["jaw"].double())
    el = rotvec_to_matrix(p["eye_l"].double())
    er = rotvec_to_matrix(p["eye_r"].double())
    v = flame.forward(
        driver._identity[None].double(), x[:, :100].double(), nk,
        jw, torch.stack([el, er], dim=1), None, g)[0].float()
    R, t = kabsch(v[:5023], mesh[:5023])
    native = (v[:5023] @ R.T + t)
    diff = (turned.mesh[:5023] - native).norm(dim=-1)
    assert float(diff.mean()) < 0.002, f"与原生 neck 转头平均差 {float(diff.mean()):.4f} m"
    assert float(diff.max()) < 0.01
