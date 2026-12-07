"""视角标签解析（训练与评估共用）。"""

from __future__ import annotations

import re

LABEL_RE = re.compile(r"yaw([+-]\d+)_pitch([+-]\d+)_roll([+-]\d+)_(.+)")


def parse_view_label(label: str) -> dict:
    """把候选标签拆成 `{yaw, pitch, roll, expr}`（角度为 float）。"""
    m = LABEL_RE.match(str(label))
    if m is None:
        raise ValueError(f"无法解析候选标签：{label!r}")
    return {"yaw": float(m.group(1)), "pitch": float(m.group(2)),
            "roll": float(m.group(3)), "expr": m.group(4)}
