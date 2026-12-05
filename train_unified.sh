#!/usr/bin/env bash
# 统一模型入口：**一个**高斯集同时画头和上半身（复合拓扑，一次渲染）。
#
# 三步一条命令做完：
#   1. 合并「纯头模型 + 独立躯干层」→ models/<对象>/<work>_init（复合拓扑）
#   2. 在复合拓扑上续训（逐像素归属 + 区域配额加密 + alpha 监督）
#   3. 装入 models/<对象>/<work>
#
# 头层默认用 `base`（仓库基准纯头配方，也是修复图与 avatar 的来源）；
# 想换就 `--head-work <版本>`。
#
# 用法：
#   bash train_unified.sh --subject user1                 # work-name 默认 unified
#   bash train_unified.sh --subject user1 --work-name u1
#   bash train_unified.sh --subject user1 --head-work rgb_a --torso-work torso_regions
#   bash train_unified.sh --subject user1 --force -- --seed 1
#   bash train_unified.sh --subject user1 -- --no-densify   # 关掉配额加密
#
# 产物：models/<对象>/<work>/（+ <work>_init/ 保留合并后的初始权重，便于 A/B）
# 配方：configs/train_unified.yaml（步数、加密参数、默认头/躯干层）
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

MAIN_ENV="${MAIN_ENV:-live3dgs}"
PY_RUN=(conda run -n "$MAIN_ENV" --no-capture-output python)

usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }

SUBJECT=""
WORK="unified"
HEAD_WORK=""
TORSO_WORK=""
FORCE=0
RUN_EVAL=1
PASSTHRU=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --subject)    SUBJECT="${2:-}"; shift 2 ;;
    --work-name|--promote-name) WORK="${2:-}"; shift 2 ;;
    --head-work)  HEAD_WORK="${2:-}"; shift 2 ;;
    --torso-work) TORSO_WORK="${2:-}"; shift 2 ;;
    --force)      FORCE=1; shift ;;
    --no-eval)    RUN_EVAL=0; shift ;;
    -h|--help)    usage ;;
    --)           shift; PASSTHRU=("$@"); break ;;
    *) echo "[error] 未知参数：$1" >&2; exit 2 ;;
  esac
done
[[ -n "$SUBJECT" ]] || { echo "[error] 需要 --subject" >&2; exit 2; }

eval "$("${PY_RUN[@]}" scripts/show_recipe.py --name unified --shell)"
HEAD_WORK="${HEAD_WORK:-$RECIPE_HEAD_WORK}"
TORSO_WORK="${TORSO_WORK:-$RECIPE_TORSO_WORK}"
INIT_WORK="${WORK}${RECIPE_INIT_SUFFIX}"
INIT_DIR="models/$SUBJECT/$INIT_WORK"

info() { echo "[unified] $*"; }

[[ -f "models/$SUBJECT/$HEAD_WORK/model.ply" ]] || {
  echo "[error] 头层模型不存在：models/$SUBJECT/$HEAD_WORK" >&2
  echo "        先训练它：bash train_${HEAD_WORK}.sh --subject $SUBJECT" >&2
  exit 2
}
[[ -f "models/$SUBJECT/$TORSO_WORK/model.ply" ]] || {
  echo "[error] 躯干层模型不存在：models/$SUBJECT/$TORSO_WORK" >&2
  echo "        配方见 docs/REGIONS.md §3.6" >&2
  exit 2
}

# ---- 1) 合并成复合拓扑（幂等：已存在就复用）----
if [[ ! -f "$INIT_DIR/model.ply" ]] || (( FORCE )); then
  info "合并 $HEAD_WORK + $TORSO_WORK → $INIT_DIR"
  MERGE_ARGS=(--subject "$SUBJECT" --head-work "$HEAD_WORK"
              --torso-work "$TORSO_WORK" --out "$INIT_DIR")
  (( FORCE )) && MERGE_ARGS+=(--force)
  "${PY_RUN[@]}" scripts/merge_avatar_layers.py "${MERGE_ARGS[@]}"
else
  info "复用已有的合并模型：$INIT_DIR"
fi

# ---- 2) 在复合拓扑上续训 ----
GEOM_ARGS=()
if [[ "${RECIPE_FREE_STATIC_GEOMETRY:-false}" == "true" ]]; then
  GEOM_ARGS+=(--free-static-geometry)
fi

DENSIFY_ARGS=()
if [[ "$RECIPE_DENSIFY" == "true" ]]; then
  DENSIFY_ARGS=(--densify --densify-every "$RECIPE_DENSIFY_EVERY"
                --densify-count "$RECIPE_DENSIFY_COUNT")
  # shellcheck disable=SC2206  # 配方里的列表按空格展开
  DENSIFY_ARGS+=(--densify-shares $RECIPE_DENSIFY_SHARES)
fi
info "续训：$INIT_DIR → models/$SUBJECT/$WORK（$RECIPE_ITERATIONS 步）"
TRAIN_ARGS=(--subject "$SUBJECT" --work-name "$WORK"
            --init-ply "$INIT_DIR/model.ply"
            --model-config "$INIT_DIR/config.yaml"
            --static-mesh "$INIT_DIR/static_mesh.npz"
            --iterations "$RECIPE_ITERATIONS"
            --lr-scale "${RECIPE_LR_SCALE:-1.0}")
(( FORCE )) && TRAIN_ARGS+=(--force)
"${PY_RUN[@]}" scripts/train_unified.py "${TRAIN_ARGS[@]}" \
    "${GEOM_ARGS[@]}" "${DENSIFY_ARGS[@]}" "${PASSTHRU[@]}"

info "完成：models/$SUBJECT/$WORK"
info "评测：python scripts/eval_work.py --subject $SUBJECT --work $WORK"
info "      bash eval.sh --subject $SUBJECT --work-name $WORK   # ±45° 整体旋转与 showcase"

if (( RUN_EVAL )) && [[ -f "$REPO_ROOT/models/$SUBJECT/$WORK/model.ply" ]]; then
  "${PY_RUN[@]}" scripts/eval_work.py --subject "$SUBJECT" --work "$WORK"
fi
