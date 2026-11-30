"""PoseDriver：头转必须与烘焙数据闭环，且只转头、不动胸。

评审 A2 的黄金测试：`turn(idx, 0)` 必须逐位等于数据集里的 mesh；大角度时
根权重高的颈根几乎不动，头骨顶点整体转动。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from live3dgsavatar.data.pose import rot6d_to_matrix
from live3dgsavatar.tracking.pose_drive import PoseDriver, _kabsch

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET = REPO_ROOT / "datasets" / "bala"
USER1 = REPO_ROOT / "datasets" / "user1"


def _flame_dir() -> Path | None:
    """本机可用的 FLAME 资产：优先 2020，其次仓库里的 2023。"""
    for name, files in (("FLAME2020", ("generic_model.pkl",)),
                        ("FLAME2023", ("generic_model.pkl", "flame2023.pkl"))):
        path = REPO_ROOT / "data" / name
        if any((path / f).is_file() for f in files):
            return path
    return None


def _driver() -> PoseDriver:
    flame = _flame_dir()
    if not (DATASET / "render_inputs.npz").is_file():
        pytest.skip("缺少 datasets/bala（仅本地可用）")
    if flame is None:
        pytest.skip("缺少 FLAME 资产")
    return PoseDriver(DATASET, flame_dir=flame)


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


def test_turn_skins_head_and_keeps_neck_root() -> None:
    """头转是颈椎蒙皮：颈根带几乎不动、头骨随头转。

    权重是 FLAME LBS 的 `1 - root`（与 `cervicalize_dir` 重烘焙时一致）：
    - `w≈1` 的头骨/牙齿随 D 转；
    - `w≈0` 的颈根几乎不动（支点在颈根，且权重为 0）；
    - 中间带按权重过渡，**不是**整头刚性旋转。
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
    assert root_move < 0.02, f"颈根质心移动 {root_move:.3f} m"
    assert head_move > 0.08, f"头骨移动 {head_move:.3f} m"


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


def _matrix_angle(R: torch.Tensor) -> float:
    cos = ((torch.trace(R.double()) - 1.0) / 2.0).clamp(-1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cos)))


def test_user1_baked_mesh_is_cervicalized() -> None:
    """数据侧：user1 的烘焙 mesh 必须是颈椎蒙皮，而不是整头刚性转。

    用头骨/颈根两圈做 Kabsch：user1 颈根只跟着身体轻微动（≪头骨），
    而未重建的旧数据集颈根几乎和头骨转一样多。这条测试锁的是**数据**，
    不是 `turn()` 的代码行为。
    """
    flame = _flame_dir()
    if not (USER1 / "render_inputs.npz").is_file():
        pytest.skip("缺少 datasets/user1")
    if flame is None:
        pytest.skip("缺少 FLAME 资产")
    driver = PoseDriver(USER1, flame_dir=flame)
    base = driver.base_index()
    w = driver.head_weight
    head, root = w > 0.99, w < 0.2
    Hb = rot6d_to_matrix(driver.weight[base:base + 1, 100:106].numpy())[0]

    best = (0.0, base)
    for idx in range(0, driver.frames, 25):
        H = rot6d_to_matrix(driver.weight[idx:idx + 1, 100:106].numpy())[0]
        angle = _matrix_angle(torch.from_numpy(H @ Hb.T))
        if angle > best[0]:
            best = (angle, idx)
    head_angle, idx = best
    R_head, _ = _kabsch(driver.mesh[base][head].double(),
                        driver.mesh[idx][head].double())
    R_root, _ = _kabsch(driver.mesh[base][root].double(),
                        driver.mesh[idx][root].double())
    root_angle = _matrix_angle(R_root)
    assert head_angle > 45.0, f"user1 的最大头转只有 {head_angle:.1f}°"
    assert root_angle < 0.25 * head_angle, (
        f"第 {idx} 帧头骨 {head_angle:.1f}°，颈根 {root_angle:.1f}°："
        "颈根仍随头转，数据不是颈椎蒙皮")
