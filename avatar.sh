#!/usr/bin/env bash
# avatar 包入口：一个目录 = 一个可执行产物。
#
# 用法：
#   ./avatar.sh import models/user1/avatar --name avatar   # 旧模型 → avatar 包
#   ./avatar.sh ls                                        # 列出所有 avatar
#   ./avatar.sh inspect avatars/user1/avatar              # 同 info
#   ./avatar.sh verify avatars/user1/avatar
#   ./avatar.sh eval avatars/user1/avatar --stage repair
#   ./avatar.sh gc avatars/user1/avatar --keep-stages final --drop-cache
#
# 训练类子命令（init/fit/repair/extend）在 P1 接入阶段链后开放。
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN_ENV="${MAIN_ENV:-live3dgs}"
exec conda run -n "$MAIN_ENV" --no-capture-output python \
  "$REPO_ROOT/scripts/avatar.py" "$@"
