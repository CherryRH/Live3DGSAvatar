#!/usr/bin/env bash
# 生长模型入口：**从纯头模型长出躯干**（一个模型，一次渲染）。
#
# 与 `train_unified.sh` 的区别：躯干不是从 `torso_asset` 的 UV 初始化出来的，
# 而是从**颈根环**按图像逐环铺出来的"自由高斯"（不属于任何三角面、不参与形变）。
# 设计见 docs/GROWTH.md。
#
# 用法：
#   bash train_growth.sh --subject user1                      # work-name 默认 growth
#   bash train_growth.sh --subject user1 --work-name g1
#   bash train_growth.sh --subject user1 --init-work avatar --iterations 3000
#   bash train_growth.sh --subject user1 --force -- --seed 1
#   bash train_growth.sh --subject user1 -- --anchor-mm 6 --ring-step-mm 6
#
# 产物：models/<对象>/<work>/（没有 static_mesh.npz —— 躯干在模型里，不在网格里）
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

MAIN_ENV="${MAIN_ENV:-live3dgs}"
PY_RUN=(conda run -n "$MAIN_ENV" --no-capture-output python)

usage() { sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }

SUBJECT=""
WORK="growth"
INIT_WORK=""
ITER="${ITER:-}"
FORCE=0
RUN_EVAL=1
PASSTHRU=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --subject)   SUBJECT="${2:-}"; shift 2 ;;
    --work-name|--promote-name) WORK="${2:-}"; shift 2 ;;
    --init-work) INIT_WORK="${2:-}"; shift 2 ;;
    --iterations) ITER="${2:-}"; shift 2 ;;
    --force)     FORCE=1; shift ;;
    --no-eval)   RUN_EVAL=0; shift ;;
    -h|--help)   usage ;;
    --)          shift; PASSTHRU=("$@"); break ;;
    *) echo "[error] 未知参数：$1" >&2; exit 2 ;;
  esac
done
[[ -n "$SUBJECT" ]] || { echo "[error] 需要 --subject" >&2; exit 2; }
eval "$("${PY_RUN[@]}" scripts/show_recipe.py --name growth --shell)"
eval "$("${PY_RUN[@]}" scripts/show_family.py --name growth --shell)"
INIT_WORK="${INIT_WORK:-$FAMILY_HEAD}"
ITER="${ITER:-$RECIPE_ITERATIONS}"

INIT_DIR="models/$SUBJECT/$INIT_WORK"
[[ -f "$INIT_DIR/model.ply" ]] || {
  echo "[error] 头层模型不存在：$INIT_DIR" >&2
  echo "        生长路线从**纯头**模型出发：先训练 avatar 或 base" >&2
  exit 2
}
[[ -f "$INIT_DIR/static_mesh.npz" ]] && {
  echo "[error] $INIT_DIR 是复合模型（带 static_mesh.npz），生长路线不接受" >&2
  exit 2
}

info() { echo "[growth] $*"; }
info "生长：$INIT_DIR → models/$SUBJECT/$WORK（$ITER 步）"
ARGS=(--subject "$SUBJECT" --work-name "$WORK" --recipe growth
      --init-ply "$INIT_DIR/model.ply"
      --model-config "$INIT_DIR/config.yaml"
      --iterations "$ITER"
      --regions)
(( FORCE )) && ARGS+=(--force)
"${PY_RUN[@]}" scripts/train_growth.py "${ARGS[@]}" "${PASSTHRU[@]}"

info "完成：models/$SUBJECT/$WORK"
info "评测：python scripts/render_test.py --subject $SUBJECT --work-name $WORK --frame-mode heldout --frames -1"
if (( RUN_EVAL )) && [[ -f "models/$SUBJECT/$WORK/model.ply" ]]; then
  info "评测输出：output/render_test/$SUBJECT/$WORK（report.json + 两张 showcase）"
  "${PY_RUN[@]}" scripts/render_test.py --subject "$SUBJECT" --work-name "$WORK" \
    --frame-mode heldout --frames -1 --lpips-frames 30
fi
