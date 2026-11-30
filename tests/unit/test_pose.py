"""头姿角度提取：后训练视角补偿依赖这里。"""

from __future__ import annotations

import numpy as np

from live3dgsavatar.data.pose import frontal_index, head_pitch, head_yaw


def _blend_weight(R: np.ndarray) -> np.ndarray:
    w = np.zeros((1, 129), np.float32)
    w[0, 100:106] = R[:2].reshape(-1)
    return w


def test_head_yaw_and_pitch_from_rotation() -> None:
    cy, sy = np.cos(np.radians(30)), np.sin(np.radians(30))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float64)
    assert abs(float(head_yaw(_blend_weight(Ry))[0]) - 30.0) < 1e-4

    cp, sp = np.cos(np.radians(10)), np.sin(np.radians(10))
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float64)
    assert abs(float(head_pitch(_blend_weight(Rx))[0]) - 10.0) < 1e-4


def test_frontal_index_uses_pitch_as_well_as_yaw() -> None:
    """基帧不能只看 yaw：yaw=0 但 pitch=20° 的帧必须让位给 yaw=5°/pitch=0。"""
    cy, sy = np.cos(np.radians(20)), np.sin(np.radians(20))
    Rx = np.array([[1, 0, 0], [0, cy, -sy], [0, sy, cy]], np.float64)
    y5 = np.radians(5.0)
    Ry = np.array([[np.cos(y5), 0, np.sin(y5)], [0, 1, 0],
                   [-np.sin(y5), 0, np.cos(y5)]], np.float64)
    w = np.zeros((2, 129), np.float32)
    w[0, 100:106] = Rx[:2].reshape(-1)
    w[1, 100:106] = Ry[:2].reshape(-1)
    assert frontal_index(w) == 1
    assert frontal_index(w, limit=1) == 0
