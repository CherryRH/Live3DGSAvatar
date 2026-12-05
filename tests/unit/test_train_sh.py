"""训练入口：`train_base.sh` 只做基础训练，不掺后训练/加密流程。"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SH = REPO_ROOT / "train_base.sh"


def _run(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(script), *args], cwd=str(REPO_ROOT),
                          capture_output=True, text=True, check=False)


def test_train_sh_is_base_only() -> None:
    p = _run(TRAIN_SH, "--help")
    assert p.returncode == 0
    assert "--post-train" not in p.stdout
    assert "post_train" not in p.stdout
    # base 是"各向同性 + 高 lr + spill/alpha + UV 正则"的 RGBAvatar 风格配方；
    # 加密/修复图只在 train_avatar.sh 里
    body = TRAIN_SH.read_text()
    assert "--densify" not in body
    assert "--recipe base" in body
    recipe = (REPO_ROOT / "configs" / "train_base.yaml").read_text()
    assert "model_rgb.yaml" in recipe
    assert "repair" not in body


def test_train_avatar_accepts_base_model() -> None:
    body = (REPO_ROOT / "train_avatar.sh").read_text()
    assert "--base|--base-name" in body
    assert '--work-name "$BASE_NAME"' in body
    assert '$MODELS/$BASE_NAME/model.ply' in body
