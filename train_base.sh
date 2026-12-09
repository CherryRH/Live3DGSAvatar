#!/usr/bin/env bash
# 基础模型入口 = 各向同性初始化 + 高 xyz 学习率 + spill/alpha（“优化版 RGBAvatar”）。
#
# 与 `train_rgb.sh` 的差别（base 的默认改进项）：
#   1) nv_spill 0.05 + alpha 0.2；
#   2) skin_offset_mm=12 + offset_smooth=1e-4 的 UV 邻域 offset 平滑；
#   3) 未观测颜色扩散（uv_diffuse=1，含 color_b，96 帧可见性）。
# 与 `avatar` 的差别是整套配方：各向同性 + 高 lr + 无修复图，
# 而 avatar 是盘状 + 低 lr + 修复图。
#
# 它同时是修复图的来源（先训 base，再用它渲染修复图）。
#
# 用法：
#   bash train_base.sh --subject biden                 # work-name 默认 base
#   bash train_base.sh --subject biden --force
#   bash train_base.sh --subject biden --disc               # 圆盘初始化（configs/model.yaml）
#   bash train_base.sh --subject biden -- --iterations 8000
#
# 产物：models/<对象>/base/
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

MAIN_ENV="${MAIN_ENV:-live3dgs}"
PY_RUN=(conda run -n "$MAIN_ENV" --no-capture-output python)

usage() { sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }

SUBJECT=""
WORK="base"
DISC=0
FORCE=0
RUN_EVAL=1
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --subject)   SUBJECT="${2:-}"; shift 2 ;;
    --work-name|--promote-name) WORK="${2:-}"; shift 2 ;;
    --disc)      DISC=1; shift ;;
    --force)     FORCE=1; shift ;;
    --no-eval)   RUN_EVAL=0; shift ;;
    -h|--help)   usage ;;
    --)          shift; EXTRA=("$@"); break ;;
    *)           echo "[error] 未知参数：$1" >&2; exit 2 ;;
  esac
done
[[ -n "$SUBJECT" ]] || { echo "[error] 需要 --subject" >&2; exit 2; }

MODEL_ARGS=()
(( DISC )) && MODEL_ARGS=(--model-config configs/model.yaml)
echo "[base] 优化版 RGBAvatar：$SUBJECT/$WORK（配方 configs/train_base.yaml；disc $DISC）"
"${PY_RUN[@]}" scripts/train.py \
  --subject "$SUBJECT" --work-name "$WORK" --stage base --recipe base \
  "${MODEL_ARGS[@]}" \
  $( (( FORCE )) && echo "--force" ) "${EXTRA[@]}"

echo "[base] 完成：models/$SUBJECT/$WORK"
echo "[base] 评测：python scripts/render_test.py --subject $SUBJECT --work-name $WORK"

if (( RUN_EVAL )) && [[ -f "$REPO_ROOT/models/$SUBJECT/$WORK/model.ply" ]]; then
  echo "[eval] 评测：python scripts/render_test.py --subject $SUBJECT --work-name $WORK"
  echo "[eval] 输出：output/render_test/$SUBJECT/$WORK"
  "${PY_RUN[@]}" scripts/render_test.py --subject "$SUBJECT" --work-name "$WORK" --frame-mode heldout --frames -1 --lpips-frames 30
fi
