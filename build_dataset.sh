#!/usr/bin/env bash
# 数据集构建入口：视频/目录 → 标准数据集（内含裁图、抠图、RDF、烘焙、mask）。
#
# 实际流程由 `scripts/build_dataset.py` 编排；本脚本只负责 conda 环境与转发。
#
# 用法：
#   bash build_dataset.sh --video videos/<对象>.mp4 --name <对象>
#   bash build_dataset.sh --video videos/<对象>.mp4 --name <对象> --remove-clothes
#   bash build_dataset.sh <已跟踪目录> --name <对象>
#   bash build_dataset.sh --help
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
MAIN_ENV="${MAIN_ENV:-live3dgs}"
exec conda run -n "$MAIN_ENV" --no-capture-output python scripts/build_dataset.py "$@"
