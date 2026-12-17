#!/usr/bin/env bash
# avatar 包入口：一个目录 = 一个可执行产物。
#
# 用法：
#   ./avatar.sh train avatars/user1/name                  # 自动初始化 + 默认阶段 fit
#   ./avatar.sh train avatars/user1/name --stage fit --config /tmp/my_fit.yaml
#   ./avatar.sh sample avatars/user1/name                # fit→repair 之间的非训练先验采样
#   ./avatar.sh train avatars/user1/name --stage repair  # 有 sample 从 sample 起步
#   ./avatar.sh import models/user1/avatar --name avatar   # 旧模型 → avatar 包
#   ./avatar.sh ls                                        # 列出所有 avatar
#   ./avatar.sh inspect avatars/user1/avatar              # 同 info
#   ./avatar.sh verify avatars/user1/avatar
#   ./avatar.sh eval avatars/user1/avatar --stage repair
#   ./avatar.sh gc avatars/user1/avatar --keep-checkpoints 2 --drop-cache
#
# 阶段：fit → sample(非训练) → repair；extend/hotfix 尚未接入。首次 fit 自动初始化 avatar。
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN_ENV="${MAIN_ENV:-live3dgs}"
exec conda run -n "$MAIN_ENV" --no-capture-output python \
  "$REPO_ROOT/scripts/avatar.py" "$@"
