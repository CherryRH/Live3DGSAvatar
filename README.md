# Live3DGSAvatar

面向视频通话/实时驱动的 3DGS 头部与上半身重建。输入单目视频或 RDF 跟踪结果，
训练可驱动高斯模型，支持留出集评测、大角度检查、浏览器预览与实时驱动。

## 模型家族

| 家族 | 拓扑 | mask | 用途 |
|---|---|---|---|
| `rgb` | 纯 FLAME 头 | full | 最简全图纯头对照 |
| `base` | 纯 FLAME 头 | surface | 纯头基准、修复图来源 |
| `avatar` | 纯 FLAME 头 | surface | surface 内高质量头 + 修复图；growth 的默认头层 |
| `unified` | 头 + 静态躯干 | full | 冻结参考：3D 对照，不进入主线 |
| `growth` | 头 + 自由肩壳 | full | 主线：从颈根环补肩/衣领（2.5D） |

“纯头”不包含躯干、头发体积或衣服。当前分支以 `growth` 为主线；`unified`
保留为 3D 参考，不再作为默认交付。决策见
[`docs/ROUTE_DECISION.md`](docs/ROUTE_DECISION.md)。

## 快速开始

```bash
bash setup_env.sh
conda activate live3dgs

# 数据
bash build_dataset.sh --video videos/<对象> --name <对象>
python scripts/make_masks.py --data-dir datasets/<对象>

# 纯头
bash train_base.sh --subject <对象>       # 基准 / 修复图来源
bash train_base.sh --subject <对象> --work-name base_disc --disc  # 圆盘初始化对照
bash train_avatar.sh --subject <对象>     # surface 头 + 修复图；growth 的默认头层
bash train_avatar.sh --subject <对象> --init-work base  # 从 base 续训，跳过二次初始化
bash train_rgb.sh --subject <对象>        # 最简全图对照

# growth 主线：从 avatar 出发，补自由肩/衣领壳
bash train_growth.sh --subject <对象> --init-work avatar

# unified 参考（可选，冻结）：需要 3D 静态躯干对照时再运行
# python scripts/build_torso.py --subject <对象>
# python scripts/prepare_torso_asset.py --subject <对象>
# bash train_unified.sh --subject <对象>

# 评测
bash eval.sh --subject <对象> --work-name <版本>
python scripts/eval_work.py --subject <对象> --work <版本>
```

`growth` 从 `avatar` 出发，冻结头层后补肩/衣领自由高斯；目标见
[`docs/GROWTH.md`](docs/GROWTH.md)。`unified` 的躯干资产/合并/续训流程仍保留，
但只作为 3D 参考，不再作为主线入口。

## 训练入口

| 脚本 | 家族 | 说明 |
|---|---|---|
| `train_rgb.sh` | rgb | 各向同性、黑底、无 spill/alpha/修复图 |
| `train_base.sh` | base | spill/alpha + 近表面 offset / UV 颜色扩散 |
| `train_avatar.sh` | avatar | 盘状初始化、低 lr、surface mask、SyncFix 修复图、可选加密 |
| `train_unified.sh` | unified | 冻结参考：合并头 + 静态躯干 |
| `train_growth.sh` | growth | 主线：从纯头模型长自由肩/衣领壳 |

修复图由**纯头模型**渲染（默认 `base`），只决定修复图来源，不是初始化权重。
`avatar` 的初始化仍从 UV 开始；`unified` 参考版的头层用 `--head-work`。

## 配置

取值顺序：命令行 > `configs/local.yaml` > 仓库配置 > 代码兜底。

| 文件 | 内容 |
|---|---|
| `configs/models.yaml` | 家族、拓扑、默认 mask、扩展能力 |
| `configs/train.yaml` | 所有家族共用的训练参数 |
| `configs/train_<family>.yaml` | 家族特有参数 |
| `configs/train_unified.yaml` | 参考：躯干来源、步数、densify/策略；不再作为主线 |
| `configs/system.yaml` / `render.yaml` | 路径/设备/渲染 |

完整字段说明见 [`docs/CONFIG.md`](docs/CONFIG.md)。

## 文档

- [`docs/MODELS.md`](docs/MODELS.md)：模型家族、头/头发/躯干语义、当前阶段目标
- [`docs/TRAINING.md`](docs/TRAINING.md)：训练入口、mask、损失、视角、产物
- [`docs/ROUTE_DECISION.md`](docs/ROUTE_DECISION.md)：unified 冻结、growth 主线的决策
- [`docs/UNIFIED.md`](docs/UNIFIED.md)：统一模型实现（冻结参考）
- [`docs/EVALUATION.md`](docs/EVALUATION.md)：评测协议与区域指标
- [`docs/GROWTH.md`](docs/GROWTH.md)：growth 主线与 2.5D 边界
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)：代码分层与模块
- [`docs/ISSUES.md`](docs/ISSUES.md)：仍然生效的设计决策
- `docs/APP.md` / `docs/TRACKING.md` / `docs/DATA.md` / `docs/CORE.md`：子系统

## 目录

```text
src/live3dgsavatar/
  core/        高斯、形变、绑定、相机、光栅化
  data/        数据集、场景、样本源、拓扑、mask
  training/    训练循环、损失、参数计划
  pipeline/    参数解析、家族、渲染入口、评测/存档
  unified/     统一模型策略与编排（冻结参考）
  growth/      生长模型（主线）
  evaluation/  缺陷、视角、指标
  app/         GUI 后端
  tracking/    RDF 实时驱动桥
scripts/       各步骤实现与工具
configs/       配置
web/           前端
models/        模型产物（不入库）
datasets/      数据（不入库）
output/        训练/评测产物（不入库）
```

## 测试

```bash
python tests/run_tests.py
```
