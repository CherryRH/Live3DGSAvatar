#!/usr/bin/env bash
# 单阶段头像重建（可挂加密）。
#
# 流程：
#   1) 初始化：UV 绑定高斯（各向同性球/盘状由 configs/model.yaml 决定）
#      → 合并成配方指定 tex 的统一集合（形变基从一开始就可用）
#   2) 训练：每批混入配方指定数量的修复图；L1 + SSIM +（可选）LPIPS；
#      可选挂载加密（残差驱动 split）
#
# 修复图来自一个**纯头模型**（默认 models/<对象>/base；用 --repair-work 指定）。
# 它只负责渲染修复图，不是本模型的初始化权重；本模型仍从 UV 从零开始训。
# 缺修复图时本脚本会用该模型自动生成；缺 surface_masks.npz 时自动缓存。
#
# 用法：
#   bash train_avatar.sh --subject bala                     # 默认不加密
#   bash train_avatar.sh --subject bala --densify           # 挂上加密
#   bash train_avatar.sh --subject bala --lpips             # 额外开 LPIPS 损失
#   bash train_avatar.sh --subject bala --no-repairs        # 无修复图
#   bash train_avatar.sh --subject bala --plan              # 只打印命令
#   bash train_avatar.sh --subject bala --eval              # 训练后自动评测
#   bash train_avatar.sh --subject bala --repair-work base  # 指定修复图来源
#   bash train_avatar.sh --subject bala --init-work base    # 从已有纯头模型续训（不再二次初始化）
#
# 环境变量：AVATAR_* 覆盖修复/学习率，DENS_* 覆盖加密子项；
# 完整默认值见 configs/train.yaml 与 configs/train_avatar.yaml。
# 产物：models/<对象>/<名字>（默认 avatar）。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

MAIN_ENV="${MAIN_ENV:-live3dgs}"
PY_RUN=(conda run -n "$MAIN_ENV" --no-capture-output python)

die() { echo "[error] $*" >&2; exit 2; }
info() { echo "[avatar] $*"; }
usage() { sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }

SUBJECT=""
NAME="avatar"
REPAIR_WORK="${AVATAR_REPAIR_WORK:-base}"
INIT_WORK=""
DENSIFY=0
USE_LPIPS=0
NO_REPAIRS=0
PLAN=0
RUN_EVAL=1
FORCE=0
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --subject)     SUBJECT="${2:-}"; shift 2 ;;
    --work-name|--promote-name) NAME="${2:-}"; shift 2 ;;
    --repair-work|--base|--base-name) REPAIR_WORK="${2:-}"; shift 2 ;;
    --init-work)   INIT_WORK="${2:-}"; shift 2 ;;
    --densify)     DENSIFY=1; shift ;;
    --lpips)       USE_LPIPS=1; shift ;;
    --no-repairs)  NO_REPAIRS=1; shift ;;
    --plan|--show-plan) PLAN=1; shift ;;
    --eval)        RUN_EVAL=1; shift ;;
    --no-eval)     RUN_EVAL=0; shift ;;
    --force)       FORCE=1; shift ;;
    --)            shift; EXTRA=("$@"); break ;;
    -h|--help)     usage ;;
    *)             die "未知参数：$1" ;;
  esac
done

[[ -n "$SUBJECT" ]] || die "需要 --subject（例如 --subject bala）"
DATA="datasets/$SUBJECT"
[[ -d "$DATA" ]] || die "数据集不存在：$DATA"
MODELS="models/$SUBJECT"

# 配方参数（configs/train_avatar.yaml）；步数/早停等通用项在 train.yaml
recipe_shell="$("${PY_RUN[@]}" scripts/show_recipe.py --name avatar --shell)" || \
  die "读取 configs/train_avatar.yaml 失败"
eval "$recipe_shell"

# 数值全部来自 configs/train_avatar.yaml；环境变量只做临时覆盖。
REPAIR="${AVATAR_REPAIR:-${RECIPE_REPAIR_PER_BATCH:?}}"
REPAIR_ALPHA_W="${AVATAR_REPAIR_ALPHA_WEIGHT:-${RECIPE_REPAIR_ALPHA_WEIGHT:?}}"
XYZ_LR="${AVATAR_XYZ_LR:-${RECIPE_XYZ_LR:?}}"
# 默认不把 LPIPS 放进损失（保持与其他对照单一变量）；--lpips 才启用
LPIPS=0
(( USE_LPIPS )) && LPIPS="${AVATAR_LPIPS_WEIGHT:-${RECIPE_LPIPS_WEIGHT:?}}"
LPIPS_FROM="${AVATAR_LPIPS_FROM:-${RECIPE_LPIPS_FROM:?}}"
TEX="${AVATAR_TEX_SIZE:-${RECIPE_MERGE_TEX:?}}"

SCHEDULE="${AVATAR_REPAIR_SCHEDULE:-${RECIPE_REPAIR_SCHEDULE:?}}"
FINAL_W="${AVATAR_REPAIR_FINAL_WEIGHT:-${RECIPE_REPAIR_FINAL_WEIGHT:?}}"

EVERY="${DENS_EVERY:-${RECIPE_DENSIFY_EVERY:?}}"
COUNT="${DENS_COUNT:-${RECIPE_DENSIFY_COUNT:?}}"
MAX_GAUSS="${DENS_MAX:-${RECIPE_DENSIFY_MAX_GAUSSIANS:?}}"
PRUNE_OP="${DENS_PRUNE_OPACITY:-${RECIPE_DENSIFY_PRUNE_OPACITY:?}}"
JITTER="${DENS_SPLIT_JITTER:-${RECIPE_DENSIFY_SPLIT_JITTER:?}}"

FORCE_FLAG=()
(( FORCE )) && FORCE_FLAG=(--force)
run() {
  echo
  echo "\$ $*"
  (( PLAN )) || "$@"
}

echo "=============================================================="
echo "单阶段头像重建：$SUBJECT / $NAME"
echo "  训练 : 步数/batch/早停取 configs/train.yaml；repair $REPAIR_WORK  repair-per-batch $REPAIR（alpha $REPAIR_ALPHA_W）  lpips $LPIPS  退火 $SCHEDULE"
echo "  结构 : tex $TEX  xyz_lr $XYZ_LR（盘状初始化配套）  加密 $([[ "$DENSIFY" == 1 ]] && echo "开（every $EVERY count $COUNT）" || echo "关")"
echo "  产物 : $MODELS/$NAME"
(( PLAN )) && echo "  --plan : 只打印命令，不执行"
echo "=============================================================="

# ---- 依赖：修复图（缺失或基帧过期时用 base 自动生成）----
REPAIRS="$DATA/repair/repairs"

generate_repairs() {
  if [[ -f "$MODELS/$REPAIR_WORK/model.ply" ]]; then
    info "用 $MODELS/$REPAIR_WORK 生成修复图（auto 基帧：|yaw|+|pitch| 最小）"
    run "${PY_RUN[@]}" scripts/make_repairs.py --subject "$SUBJECT" \
      --work-name "$REPAIR_WORK" --auto \
      --out "output/repair/$SUBJECT" --out-dir "$REPAIRS" \
      --repair-root "$DATA/repair"
  elif (( PLAN )); then
    info "缺少修复图，将用 $MODELS/$REPAIR_WORK 自动生成（plan 模式只打印）"
  else
    die "缺少修复图且没有 $MODELS/$REPAIR_WORK：先训练一个纯头模型（如 bash train_base.sh --subject $SUBJECT）"
  fi
}

if (( NO_REPAIRS )); then
  info "不使用修复图（对照 base）：跳过生成与 surface_masks"
else
  need_repairs=0
  repair_reason=""
  if [[ ! -d "$REPAIRS" ]] || [[ -z "$(ls -A "$REPAIRS" 2>/dev/null)" ]]; then
    need_repairs=1
    repair_reason="缺少修复图"
  else
    # 旧版只按 |yaw| 选基帧，user1 会选中 yaw=0 但 pitch=-23.8° 的 00845。
    # 基帧规则改了以后必须重生成，否则 train_avatar 会一直吃旧的仰头修复图。
    expected_base="$("${PY_RUN[@]}" - "$DATA" <<'INNER'
import sys
import numpy as np
import yaml
from live3dgsavatar.data.pose import frontal_index
data = sys.argv[1]
cfg = yaml.safe_load(open("configs/train.yaml", encoding="utf-8"))
ratio = float(cfg["train"]["pipeline"].get("test_ratio", 0.3))
avatar_cfg = yaml.safe_load(open("configs/train_avatar.yaml", encoding="utf-8")) or {}
expr_w = float((avatar_cfg.get("repair") or {}).get("base_expression_weight", 1.0))
with np.load(f"{data}/render_inputs.npz", allow_pickle=True) as d:
    w = np.asarray(d["blend_weight"], np.float32)
n = len(w)
held = max(1, int(round(n * ratio)))
print(frontal_index(w, n - held, expression_weight=expr_w))
INNER
)"
    manifest="$DATA/repair/manifest.json"
    current_base=""
    [[ -f "$manifest" ]] && current_base="$("${PY_RUN[@]}" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("base_frame", ""))' "$manifest" 2>/dev/null || true)"
    if [[ -z "$current_base" || "$current_base" != "$expected_base" ]]; then
      need_repairs=1
      repair_reason="修复图基帧过期（当前 ${current_base:-无}，应为 $expected_base）"
    fi
    # 抠图/边缘算法改了也要作废旧修复图（manifest 里的 repair_version）。
    if (( ! need_repairs )); then
      expected_rv="$("${PY_RUN[@]}" - <<'INNER'
import yaml
cfg = yaml.safe_load(open("configs/train_avatar.yaml", encoding="utf-8")) or {}
print(int((cfg.get("repair") or {}).get("version", 0)))
INNER
)"
      current_rv=""
      [[ -f "$manifest" ]] && current_rv="$("${PY_RUN[@]}" -c 'import json,sys; print(int(json.load(open(sys.argv[1])).get("repair_version", 0)))' "$manifest" 2>/dev/null || true)"
      if [[ "$current_rv" != "$expected_rv" ]]; then
        need_repairs=1
        repair_reason="修复图算法版本过期（当前 ${current_rv:-无}，应为 $expected_rv）"
      fi
    fi
    # base 模型换了（重训/覆盖）但基帧没变时，旧修复图仍然会一直复用；
    # manifest 记了 base 的 mtime，这里主动判一次。
    if (( ! need_repairs )) && [[ -f "$MODELS/$REPAIR_WORK/model.ply" ]]; then
      base_stale="$("${PY_RUN[@]}" - "$MODELS/$REPAIR_WORK/model.ply" "$manifest" <<'INNER'
import json, os, sys
try:
    m = float(json.load(open(sys.argv[2], encoding="utf-8")).get(
        "base_model_mtime", 0.0))
except Exception:
    m = 0.0
print(1 if os.path.getmtime(sys.argv[1]) > m + 1.0 else 0)
INNER
)"
      if [[ "$base_stale" == "1" ]]; then
        need_repairs=1
        repair_reason="修复图来自旧 base（base 模型已更新）"
      fi
    fi
  fi
  if (( need_repairs )); then
    info "$repair_reason"
    generate_repairs
  fi
fi
if (( ! NO_REPAIRS && ! PLAN )); then
  [[ -d "$REPAIRS" ]] || die "修复图生成失败：$REPAIRS"
fi

# ---- 依赖：surface_masks.npz（缺失时自动缓存）----
if (( ! NO_REPAIRS && ! PLAN )) && [[ ! -f "$DATA/surface_masks.npz" ]]; then
  info "缺少 surface_masks.npz，自动生成（训练混合修复帧需要）"
  run "${PY_RUN[@]}" scripts/cache_surface_masks.py --data-dir "$DATA"
fi

# ---- 初始化：默认从 UV 新建；--init-work 则从已有纯头模型续训 ----
INIT_DIR="tmp/${SUBJECT}_${NAME}_init"
UNIFIED="tmp/${SUBJECT}_${NAME}_unified.ply"
UNIFIED_CFG="tmp/${SUBJECT}_${NAME}_unified.yaml"
if [[ -n "$INIT_WORK" ]]; then
  INIT_SRC="$MODELS/$INIT_WORK/model.ply"
  INIT_CFG="$MODELS/$INIT_WORK/config.yaml"
  [[ -f "$INIT_SRC" ]] || die "续训头层不存在：$INIT_SRC"
  [[ -f "$INIT_CFG" ]] || die "续训头层缺少结构配置：$INIT_CFG"
  info "续训：从 $MODELS/$INIT_WORK 初始化（不再二次初始化）"
else
  INIT_SRC="$UNIFIED"
  INIT_CFG="$UNIFIED_CFG"
  info "初始化：UV 绑定高斯（未训练）"
  run "${PY_RUN[@]}" scripts/init_uv.py --subject "$SUBJECT" --out-dir "$INIT_DIR" \
    --model-config "${RECIPE_MODEL_CONFIG:-configs/model.yaml}"
  run "${PY_RUN[@]}" - "$INIT_DIR" "$UNIFIED_CFG" "$TEX" <<'PY'
import re
import sys
from pathlib import Path

init_dir, out_cfg, tex = sys.argv[1:]
src = Path(init_dir) / "config.yaml"
text = src.read_text(encoding="utf-8")
text, n = re.subn(r"tex_size:\s*\d+", f"tex_size: {tex}", text, count=1)
if n != 1:
    raise SystemExit(f"[error] 无法在 {src} 里替换 tex_size")
Path(out_cfg).parent.mkdir(parents=True, exist_ok=True)
Path(out_cfg).write_text(text, encoding="utf-8")
print(f"结构配置：{src} -> {out_cfg}（tex {tex}）")
PY
  run "${PY_RUN[@]}" scripts/merge_layers.py \
    --hard "$INIT_DIR/model.ply" --out "$UNIFIED" --tex-size "$TEX"
fi

# ---- 训练 ----
DENSIFY_ARGS=()
if (( DENSIFY )); then
  DENSIFY_ARGS=(--densify --densify-every "$EVERY" --densify-count "$COUNT"
                --densify-max "$MAX_GAUSS" --densify-prune-opacity "$PRUNE_OP"
                --densify-split-jitter "$JITTER")
fi
REPAIR_ARGS=()
(( NO_REPAIRS )) || REPAIR_ARGS=(--repair-dir "$REPAIRS" --repair-per-batch "$REPAIR"
                                --repair-alpha-weight "$REPAIR_ALPHA_W")
run "${PY_RUN[@]}" scripts/train.py \
  --subject "$SUBJECT" --work-name "$NAME" --stage base \
  --init-ply "$INIT_SRC" --model-config "$INIT_CFG" \
  "${REPAIR_ARGS[@]}" --recipe avatar \
  --hard-xyz-lr "$XYZ_LR" \
  --lpips-weight "$LPIPS" --lpips-from "$LPIPS_FROM" \
  --repair-schedule "$SCHEDULE" --repair-final-weight "$FINAL_W" \
  "${DENSIFY_ARGS[@]}" "${FORCE_FLAG[@]}" "${EXTRA[@]}"

info "完成：$MODELS/$NAME"
(( RUN_EVAL )) && bash eval.sh --subject "$SUBJECT" --work-name "$NAME"
info "评测：bash eval.sh --subject $SUBJECT --work-name $NAME"
