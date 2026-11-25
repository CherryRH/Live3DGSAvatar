"""PoseDriver：头转必须与烘焙数据闭环，且只转头、不动胸。

评审 A2 的黄金测试：`turn(idx, 0)` 必须逐位等于数据集里的 mesh；大角度时
根权重高的颈根几乎不动，头骨顶点整体转动。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from live3dgsavatar.tracking.pose_drive import PoseDriver

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET = REPO_ROOT / "datasets" / "bala"
FLAME = REPO_ROOT / "data" / "FLAME2020"


def _driver() -> PoseDriver:
    if not (DATASET / "render_inputs.npz").is_file():
        pytest.skip("缺少 datasets/bala（仅本地可用）")
    if not (FLAME / "generic_model.pkl").is_file():
        pytest.skip("缺少 FLAME 资产")
    return PoseDriver(DATASET, flame_dir=FLAME)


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


def test_turn_rotates_whole_head_about_neck_root() -> None:
    """头转与 RDF/烘焙数据一致：整头绕颈根刚性旋转。

    - 颈根带的**质心**几乎不动（支点在脖子底，不是颅骨中心）；
    - 头骨顶点明显移动；
    - 不再用 1-root 权重混合（否则颈根带不动、脖子中段扭一圈，和数据不一致）。
    """
    driver = _driver()
    idx = driver.base_index()
    mesh = driver.mesh[idx]
    turned = driver.turn(idx, 60.0, 0.0)
    w = driver.head_weight
    root = w < 0.2
    head = w > 0.99
    root_move = float((turned.mesh[root].mean(dim=0)
                       - mesh[root].mean(dim=0)).norm())
    head_move = float((turned.mesh[head] - mesh[head]).norm(dim=-1).mean())
    assert root_move < 0.04, f"颈根质心移动 {root_move:.3f} m"
    assert head_move > 0.03, f"头骨移动 {head_move:.3f} m"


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
    """补牙后的 60 个牙齿顶点也必须跟随头转（权重来自 FLAME 的 LBS）。"""
    driver = _driver()
    assert driver.head_weight.shape[0] == 5083
    teeth = driver.head_weight[-60:]
    assert float(teeth.min()) > 0.5
