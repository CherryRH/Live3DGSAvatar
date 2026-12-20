#!/usr/bin/env bash
# Qwen-Image-Edit-2511 补全入口。推理环境与训练环境分开（见 docs/INPAINT.md）。
#
# 用法：
#   ./qwen_inpaint.sh --source SRC.png --mask MASK.png --out OUT.png
#   ./qwen_inpaint.sh --source SRC.png --mask MASK.png \
#       --reference front.png --reference left.png --mode edit --out OUT.png
#
# 默认解释器：$HOME/.venvs/qwen-image/bin/python；可用 INPAINT_PYTHON 覆盖。
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${INPAINT_PYTHON:-$HOME/.venvs/qwen-image/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
    echo "[qwen] 找不到推理解释器：$PYTHON" >&2
    echo "       先按 docs/INPAINT.md 建立 ~/.venvs/qwen-image，或用 INPAINT_PYTHON 指向它。" >&2
    exit 2
fi
exec "$PYTHON" "$REPO_ROOT/scripts/qwen_inpaint.py" "$@"
