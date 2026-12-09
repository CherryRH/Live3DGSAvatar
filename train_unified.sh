#!/usr/bin/env bash
# 统一模型入口：**一个**高斯集同时画头和上半身（复合拓扑，一次渲染）。
#
# 三步一条命令做完：
#   1. 合并「纯头模型 + 独立躯干层」→ models/<对象>/<work>_init（复合拓扑）
#   2. 在复合拓扑上续训（逐像素归属 + 精确静态冻结 + alpha 监督）
#   3. 装入 models/<对象>/<work>
#
# 头层默认用 `avatar`（surface mask 内训练好的纯头模型）；
# 躯干层默认由 `scripts/init_torso.py` 从 `torso_asset.npz` 现场初始化。
#
# 用法：
#   bash train_unified.sh --subject user1                 # work-name 默认 unified
#   bash train_unified.sh --subject user1 --work-name u1
#   bash train_unified.sh --subject user1 --head-work avatar --torso-work torso_init
#   bash train_unified.sh --subject user1 --force -- --seed 1
#   bash train_unified.sh --subject user1 -- --no-densify   # 显式关掉 E2 加密
#
# 产物：models/<对象>/<work>/（+ <work>_init/ 保留合并后的初始权重，便于 A/B）
# 配方：configs/train_unified.yaml（步数、densify/策略、默认头/躯干层）
set -euo pipefail

cat >&2 <<'EOF'
[note] unified 为参考实现，决策见 docs/ISSUES.md。
EOF
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

MAIN_ENV="${MAIN_ENV:-live3dgs}"
PY_RUN=(conda run -n "$MAIN_ENV" --no-capture-output python)

usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }

SUBJECT=""
WORK="unified"
HEAD_WORK=""
TORSO_WORK=""
TORSO_EXPLICIT=0
FORCE=0
RUN_EVAL=1
PASSTHRU=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --subject)    SUBJECT="${2:-}"; shift 2 ;;
    --work-name|--promote-name) WORK="${2:-}"; shift 2 ;;
    --head-work)  HEAD_WORK="${2:-}"; shift 2 ;;
    --torso-work) TORSO_WORK="${2:-}"; TORSO_EXPLICIT=1; shift 2 ;;
    --force)      FORCE=1; shift ;;
    --no-eval)    RUN_EVAL=0; shift ;;
    -h|--help)    usage ;;
    --)           shift; PASSTHRU=("$@"); break ;;
    *) echo "[error] 未知参数：$1" >&2; exit 2 ;;
  esac
done
[[ -n "$SUBJECT" ]] || { echo "[error] 需要 --subject" >&2; exit 2; }

eval "$("${PY_RUN[@]}" scripts/show_recipe.py --name unified --shell)"
eval "$("${PY_RUN[@]}" scripts/show_family.py --name unified --shell)"
HEAD_WORK="${HEAD_WORK:-$FAMILY_HEAD}"
TORSO_WORK="${TORSO_WORK:-${RECIPE_TORSO_WORK:-${WORK}_torso}}"
TORSO_RINGS="${TORSO_RINGS:-${RECIPE_TORSO_RINGS:-0}}"
TORSO_TEX="${TORSO_TEX:-${RECIPE_TORSO_TEX:-256}}"
TORSO_FIT="${TORSO_FIT:-${RECIPE_TORSO_FIT:-true}}"
TEX_SIZE="${TEX_SIZE:-${RECIPE_TEX_SIZE:-384}}"
INIT_WORK="${WORK}${RECIPE_INIT_SUFFIX}"
INIT_DIR="models/$SUBJECT/$INIT_WORK"

info() { echo "[unified] $*"; }

[[ -f "models/$SUBJECT/$HEAD_WORK/model.ply" ]] || {
  echo "[error] 头层模型不存在：models/$SUBJECT/$HEAD_WORK" >&2
  echo "        先训练它：bash train_${HEAD_WORK}.sh --subject $SUBJECT" >&2
  exit 2
}
# 躯干资产：从 datasets + configs/torso.yaml 程序化生成（不依赖固定资产）
if (( ! TORSO_EXPLICIT )); then
  info "生成躯干资产：datasets/$SUBJECT/torso_asset.npz（configs/torso.yaml）"
  "${PY_RUN[@]}" scripts/build_torso.py --subject "$SUBJECT"
fi

# 躯干初始化：默认 work 由配方参数确定性生成（覆盖同名生成物）；
# 显式 --torso-work 视为用户提供的成品，缺失时直接报错。
if (( TORSO_EXPLICIT )); then
  [[ -f "models/$SUBJECT/$TORSO_WORK/model.ply" ]] || {
    echo "[error] 躯干层模型不存在：models/$SUBJECT/$TORSO_WORK" >&2
    exit 2
  }
else
  FIT_ARGS=(--fit)
  [[ "$TORSO_FIT" == "true" ]] || FIT_ARGS=(--no-fit)
  info "初始化躯干：$TORSO_WORK（rings $TORSO_RINGS, tex $TORSO_TEX, fit $TORSO_FIT）"
  "${PY_RUN[@]}" scripts/init_torso.py --subject "$SUBJECT" \
    --out "models/$SUBJECT/$TORSO_WORK" --rings "$TORSO_RINGS" \
    --tex "$TORSO_TEX" "${FIT_ARGS[@]}"
fi

TORSO_ASSET="models/$SUBJECT/$TORSO_WORK/torso_asset.npz"
[[ -f "$TORSO_ASSET" ]] || TORSO_ASSET="datasets/$SUBJECT/torso_asset.npz"

# ---- 1) 合并成复合拓扑 ----
# 默认躯干由配方确定性生成，因此默认每次重建 init（避免 torso_rings 改了
# 还复用旧合并）；显式 --torso-work 视为成品，已存在就复用，--force 重建。
if [[ ! -f "$INIT_DIR/model.ply" ]] || (( FORCE )) || (( ! TORSO_EXPLICIT )); then
  info "合并 $HEAD_WORK + $TORSO_WORK → $INIT_DIR"
  MERGE_ARGS=(--subject "$SUBJECT" --head-work "$HEAD_WORK"
              --torso-work "$TORSO_WORK" --out "$INIT_DIR"
              --torso-asset "$TORSO_ASSET" --tex-size "$TEX_SIZE" --force)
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
TRAIN_ARGS=(--subject "$SUBJECT" --work-name "$WORK" --recipe unified
            --init-ply "$INIT_DIR/model.ply"
            --model-config "$INIT_DIR/config.yaml"
            --static-mesh "$INIT_DIR/static_mesh.npz"
            --iterations "$RECIPE_ITERATIONS"
            --lr-scale "${RECIPE_LR_SCALE:-1.0}")
(( FORCE )) && TRAIN_ARGS+=(--force)
"${PY_RUN[@]}" scripts/train_unified.py "${TRAIN_ARGS[@]}" \
    "${GEOM_ARGS[@]}" "${DENSIFY_ARGS[@]}" "${PASSTHRU[@]}"

info "完成：models/$SUBJECT/$WORK"
info "评测：python scripts/render_test.py --subject $SUBJECT --work-name $WORK --frame-mode heldout --frames -1"

if (( RUN_EVAL )) && [[ -f "$REPO_ROOT/models/$SUBJECT/$WORK/model.ply" ]]; then
  info "评测输出：output/render_test/$SUBJECT/$WORK（report.json + 两张 showcase）"
  "${PY_RUN[@]}" scripts/render_test.py --subject "$SUBJECT" --work-name "$WORK" \
    --frame-mode heldout --frames -1 --lpips-frames 30
fi
