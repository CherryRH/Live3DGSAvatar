"""修复图缓存的新鲜度判定：**修复图什么时候必须重生成**。

这套逻辑原先写在 `train_avatar.sh` 的三段 heredoc 里（基帧变了 / 算法版本变了 /
base 模型被重训），既没法单测，也和 `make_repairs.py` 里的实现各写一遍。
现在只在这里定义一次，shell 与 Python 都调它。

判定项（全部来自 manifest.json 与当前配置）：

| 项 | 失效条件 |
|---|---|
| 基帧 | `base_frame` 与当前口径算出的不同（头姿/表情/切分变了） |
| 算法版本 | `repair_version` 与 `configs/train_avatar.yaml` 的 `repair.version` 不同 |
| 来源模型 | `base_model_mtime` 早于当前 `model.ply`（base 重训/覆盖过） |
| 产物 | `repairs/` 为空或缺失 |
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["expected_base_frame", "manifest_of", "params_digest",
           "stale_reason"]


def params_digest(cfg) -> str:
    """影响修复图结果的参数摘要（用于失效判定，替代手工 `version`）。

    只包含"会改变图像"的项：mask 口径、阈值、参考图数量、SyncFix 身份。
    """
    import hashlib
    import json

    repair = dict(cfg.get("train.pipeline.repair", {}) or {})
    syncfix = dict(cfg.get("syncfix", {}) or {})
    keys = ("mask", "key_threshold", "max_hole_ratio", "max_invented_ratio",
            "max_hole_px", "max_invented_px", "invented_dilate", "refs_auto",
            "ref_size", "min_coverage", "view_bg", "sharpen", "retry",
            "base_expression_weight", "auto_quantile", "auto_extrapolate",
            "yaw_only", "step", "min_yaw")
    payload = {key: repair.get(key) for key in keys}
    payload["syncfix_repo"] = str(syncfix.get("repo", ""))
    payload["syncfix_model"] = str(syncfix.get("model", ""))
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def expected_base_frame(cfg, data_dir: Path, *, frames: int | None = None) -> int:
    """按当前口径算基帧：头姿最正且表情最中性，只在**参与训练的帧**里找。"""
    import numpy as np

    from .pose import frontal_index
    from .sources import supervised_end

    data_dir = Path(data_dir)
    with np.load(data_dir / "render_inputs.npz", allow_pickle=True) as d:
        weight = np.asarray(d["blend_weight"], np.float32)
    total = int(weight.shape[0]) if frames is None else int(frames)
    limit = supervised_end(
        total,
        split_mode=str(cfg.get("train.pipeline.split.mode", "all")),
        test_ratio=float(cfg.get("train.pipeline.test_ratio", 0.3)))
    expr_w = float((cfg.get("train.pipeline.repair", {}) or {}).get(
        "base_expression_weight", 1.0))
    return int(frontal_index(weight, limit, expression_weight=expr_w))


def manifest_of(repair_root: Path) -> dict | None:
    """读 `datasets/<对象>/repair/manifest.json`；没有/损坏返回 `None`。"""
    path = Path(repair_root) / "manifest.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def stale_reason(manifest: dict | None, *, repair_root: Path, data_dir: Path,
                 cfg, base_ply: Path) -> str | None:
    """`None` = 修复图仍有效；否则返回一句人话原因。

    Args:
        manifest: `manifest_of()` 的结果
        repair_root: `datasets/<对象>/repair`
        data_dir: 数据集目录（算基帧用）
        cfg: 合并后的配置
        base_ply: 生成修复图用的纯头模型
    """
    repair_root = Path(repair_root)
    if manifest is None:
        return "缺少 manifest.json"
    repairs = repair_root / "repairs"
    if not repairs.is_dir() or not any(repairs.glob("*.png")):
        return "缺少修复图"
    try:
        expected = expected_base_frame(cfg, data_dir)
    except Exception as exc:                          # noqa: BLE001
        return f"算不出基帧（{type(exc).__name__}: {exc}）"
    current = manifest.get("base_frame")
    if current != expected:
        return f"基帧过期（当前 {current}，应为 {expected}）"
    stored_digest = manifest.get("params_digest")
    if stored_digest:
        current = params_digest(cfg)
        if stored_digest != current:
            return f"生成参数变了（{stored_digest} → {current}）"
    want_version = int((cfg.get("train.pipeline.repair", {}) or {}).get(
        "version", 0))
    current_version = manifest.get("repair_version")
    if current_version != want_version:
        return f"算法版本过期（当前 {current_version}，应为 {want_version}）"
    base_ply = Path(base_ply)
    recorded = manifest.get("base_model_mtime")
    if base_ply.is_file() and recorded is not None:
        if float(base_ply.stat().st_mtime) > float(recorded) + 1.0:
            return "修复图来自旧 base（base 模型已更新）"
    return None
