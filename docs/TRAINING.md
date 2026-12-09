# 训练

## 0. 入口与家族

| 入口 | 家族 | 实现 |
|---|---|---|
| `train_rgb.sh` | `rgb` | 全图纯头对照：各向同性、黑底、无 spill/alpha/修复图 |
| `train_base.sh` | `base` | 纯头基准：spill/alpha + 近表面 offset / UV 颜色扩散 |
| `train_avatar.sh` | `avatar` | surface 内纯头 + 修复图；`unified`/`growth` 的默认头层 |
| `train_unified.sh` | `unified` | 头 + 静态躯干：合并 → 续训 |
| `train_growth.sh` | `growth` | 纯头 + 自由肩/衣领壳（2.5D） |

家族（拓扑、默认 mask、扩展能力）在 `configs/models.yaml` 定义，入口只负责传
对象、版本名和少量运行参数。不在 shell 里写第二份数值默认值。

## 1. 参数流

```text
train_*.sh
  → scripts/train*.py
  → apply_recipe(configs/train_<family>.yaml)
  → pipeline.settings.build_settings()
  → TrainSettings（含 family / mask / 损失 / 训练循环参数）
```

- 命令行 > `configs/local.yaml` > `configs/train.yaml` / 配方 > 代码兜底；
- 模型结构从模型目录的 `config.yaml` 读，没有则用 `configs/model.yaml`；
- 训练参数只在 `TrainSettings` 解析一次，脚本不再重复读 `cfg`。

## 2. mask

| 家族 | 默认 mask | 原因 |
|---|---|---|
| `rgb` | full | 最简全图对照 |
| `base` / `avatar` | surface | 纯头只对 FLAME 支撑面负责 |
| `unified` / `growth` | full | 躯干在 FLAME 外，必须看到衣服 |

`surface` = FLAME 可见表面外扩 `train.pipeline.mask.dilate` 像素 ∩ 前景；
`full` = 全图前景。训练结束把口径写进 `models/<对象>/<版本>/mask.json`，
验证/评测读同一份。

`train.pipeline.mask.outside_alpha` 只在 surface 下生效：mask 内 alpha 目标为 1，
mask 外压向 0；颜色损失在 mask 外不看。

## 3. 纯头：rgb / base / avatar

三者都是 FLAME 头，不含躯干或头发扩展。

- `rgb`：各向同性初始化、黑底、L1+SSIM，无 spill/alpha/修复图；
- `base`：`rgb` + `nv_spill`、`alpha`、近表面 offset / UV 颜色扩散；
  `--disc` 可换成 `configs/model.yaml` 的圆盘点初始化；
- `avatar`：盘状初始化、低 xyz lr、`surface` mask、SyncFix 修复图混采，
  可选加密。`--init-work <work>` 可从已有纯头模型续训，跳过 UV 二次初始化。

修复图（`train_avatar.sh`）：

1. 用一个纯头模型渲染目标头姿（`--repair-work`，默认 `base`；不是初始化权重）；
2. SyncFix 修复，背景色键控；
3. 训练时每个 batch 混入修复帧，alpha 目标 = `surface ∩ 修复图 alpha`；
4. 修复图过期（基帧、算法版本、来源模型 mtime）时自动重建。

## 4. 统一模型

```bash
bash train_unified.sh --subject <对象>
# 默认头层取 models.yaml 的 unified.head（avatar）；torso 由 torso_asset 初始化
```

前置：无需固定资产。`train_unified.sh` 启动时会调用
`scripts/build_torso.py`，从当前数据集的正脸帧与 `configs/torso.yaml`
程序化生成 `datasets/<对象>/torso_asset.npz`（默认 20 环，不拟合）。

流程：

1. 头层：`models/<对象>/<head_work>`；
2. 躯干资产：`scripts/build_torso.py` 从数据集正脸帧 + `configs/torso_template.npz`
   的共享轮廓生成 `torso_asset.npz`（20 环，按当前颈环对齐；拟合默认关闭）；
   `init_torso.py` 用它初始化 `models/<对象>/<work>_torso`（256²）；显式
   `--torso-work` 则使用成品；
3. `merge_avatar_layers.py` 合并成复合拓扑，写 `static_mesh.npz` 和
   `torso_asset.npz`/`torso_fit.json`；
4. `train_unified.py` 续训：默认 `head_freeze: true` + `loss_domain: outside`，
   只训 surface 外的 O；H 的几何/颜色/不透明度/基与共享 MLP 都冻结；O 的几何
   精确冻结（`ParamSnapshot`），densify 默认关闭；
5. 产物写 `mask.json`（`full`）、`static_mesh.npz`、`torso_asset.npz`、
   `torso_fit.json` 与 `report.json`。

常用覆盖：

```bash
bash train_unified.sh --subject user1 --head-work avatar
bash train_unified.sh --subject user1 --torso-work torso_init
bash train_unified.sh --subject user1 -- --no-densify
```

`--free-static-geometry` 只用于实验；默认冻结躯干几何。

## 5. 生长模型

当前主线配置与最新结果见 [`GROWTH_STATUS.md`](GROWTH_STATUS.md)。

```bash
bash train_growth.sh --subject <对象> --init-work avatar
```

前置：`datasets/<对象>/region_masks.npz`。入口固定传 `--regions`；缺失时训练
会自动调用 `data/build/ensure.py` 补全（需要 `data/matting/clothes_seg`）。

行为（早期自由高斯分支）：

- 头部整块冻结；
- 躯干是世界坐标、无绑定、无形变；
- 不做归属推理，也不做配额加密；
- 区域损失读数据侧 `region_masks.npz`；
- 视角按整体旋转。

当前主线（E18+）改用 no-neck root-follow + 独立 torso MLP，行为见
[`GROWTH_STATUS.md`](GROWTH_STATUS.md)：基础跟随由 `T_root` 提供，局部由
独立 MLP/基提供，不再使用旧自由行。

E6 可选 `--head-residual`：不追加自由行，改为在原头层做 append-only 残差行；
原头 base/基列/MLP 冻结，新行仍是 FLAME 绑定、跟随头动；视角按头转。
参数见 `configs/train_growth.yaml` 的 `growth.head_residual`。

实现与限制见 [`GROWTH.md`](GROWTH.md)。

## 6. 损失与训练循环

`Objective` 组合：

- L1（mask 内；surface 外权重 0）；
- SSIM（可选，权重相对 L1）；
- LPIPS（可选，按步数延迟开启）；
- alpha（surface 外压透明 / 统一模型压背景）；
- 新视角 spill（纯头；在 FLAME 表面外罚半透明溢出）；
- 区域 L1（头 / 颈带 / 躯干各自归一化）；
- 几何正则（仅 base 配方启用；配置见 `train.pipeline.geometry`）。

验证/早停使用组合分 `PSNR + ssim·SSIM + lpips·(1−LPIPS)`；`unified` 的训练
损失不含 SSIM/LPIPS，但选 checkpoint 仍用组合分。选择规则与报告字段见
[`EVALUATION.md`](EVALUATION.md)。

## 7. 视角语义

- 纯头模型：头转。相机不动，顶点绕颈关节旋转；与数据集的“头动、肩不动”一致。
- 复合拓扑 / 自由躯干：整体旋转。相机绕模型中心转，否则躯干留在原地。
- 判据只在 `tracking/view_turn.py`，GUI / `render_test` / 新视角监督共用。

## 8. 产物与覆盖

训练先写 `output/train/<对象>/<版本>/`（checkpoint、报告、结构快照），收尾装入
`models/<对象>/<版本>/`（`model.ply` + `config.yaml` + `report.json`；
复合拓扑另有 `static_mesh.npz` 和 `mask.json`）。同名版本直接覆盖，换名字就是
换版本；没有 promote/force 流程。
