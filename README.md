# Live3DGSAvatar

面向视频通话/实时驱动的 3DGS 头部与上半身重建。输入单目视频或 RDF 跟踪结果，
训练可驱动高斯模型，支持留出集评测、大角度检查、浏览器预览与实时驱动。

## 模型家族

| 家族 | 拓扑 | mask | 用途 |
|---|---|---|---|
| `rgb` | 纯 FLAME 头 | full | 最简全图纯头对照 |
| `base` | 纯 FLAME 头 | surface | 纯头基准、修复图来源 |
| `avatar` | 纯 FLAME 头 | surface | surface 内高质量头 + 修复图；unified 的默认头层 |
| `unified` | 头 + 静态躯干 | full | 主线：一个高斯集、一次渲染 |
| `growth` | 头 + 自由躯干 | full | 实验：从颈根环长出躯干 |

“纯头”不包含躯干、头发体积或衣服；“统一”额外扩展躯干，并为头发保留
head-rigid 接口。架构与阶段目标见 [`docs/MODELS.md`](docs/MODELS.md)。

## 快速开始

```bash
bash setup_env.sh
conda activate live3dgs

# 数据
bash build_dataset.sh --video videos/<对象> --name <对象>
python scripts/make_masks.py --data-dir datasets/<对象>

# 统一模型的躯干资产（只需一次）
python scripts/build_torso.py --subject <对象>
python scripts/prepare_torso_asset.py --subject <对象>

# 纯头
bash train_base.sh --subject <对象>       # 基准 / 修复图来源
bash train_base.sh --subject <对象> --work-name base_disc --disc  # 圆盘初始化对照
bash train_avatar.sh --subject <对象>     # surface 头 + 修复图；unified 初始头层
bash train_avatar.sh --subject <对象> --init-work base  # 从 base 续训，跳过二次初始化
bash train_rgb.sh --subject <对象>        # 最简全图对照

# 统一模型：avatar 头 + 自动拟合躯干，一条命令完成拟合/合并/续训
bash train_unified.sh --subject <对象>

# 评测
bash eval.sh --subject <对象> --work-name <版本>
python scripts/eval_work.py --subject <对象> --work <版本>
```

`train_unified.sh` 默认 `head_work=avatar`。躯干由 `scripts/init_torso.py --fit`
从 `datasets/<对象>/torso_asset.npz` 自动拟合每环形状，256²、完整上半身，
产物在 `models/<对象>/<work>_torso`；合并后 `static_mesh.npz`/`torso_asset.npz`/
`torso_fit.json` 随最终 work 保存，渲染直接读 `static_mesh.npz`。

## 训练入口

| 脚本 | 家族 | 说明 |
|---|---|---|
| `train_rgb.sh` | rgb | 各向同性、黑底、无 spill/alpha/修复图 |
| `train_base.sh` | base | spill/alpha + 近表面 offset / UV 颜色扩散 |
| `train_avatar.sh` | avatar | 盘状初始化、低 lr、surface mask、SyncFix 修复图、可选加密 |
| `train_unified.sh` | unified | 合并头 + 躯干，复合拓扑续训 |
| `train_growth.sh` | growth | 从纯头模型长自由躯干（实验） |

修复图由**纯头模型**渲染（默认 `base`），只决定修复图来源，不是初始化权重。
`avatar` 的初始化仍从 UV 开始；unified 的头层用 `--head-work`。

## 配置

取值顺序：命令行 > `configs/local.yaml` > 仓库配置 > 代码兜底。

| 文件 | 内容 |
|---|---|
| `configs/models.yaml` | 家族、拓扑、默认 mask、扩展能力 |
| `configs/train.yaml` | 所有家族共用的训练参数 |
| `configs/train_<family>.yaml` | 家族特有参数 |
| `configs/train_unified.yaml` | 躯干来源、步数、densify/策略、hair 接口；头层默认在 `models.yaml` |
| `configs/system.yaml` / `render.yaml` | 路径/设备/渲染 |

完整字段说明见 [`docs/CONFIG.md`](docs/CONFIG.md)。

## 文档

- [`docs/MODELS.md`](docs/MODELS.md)：模型家族、头/头发/躯干语义、当前阶段目标
- [`docs/TRAINING.md`](docs/TRAINING.md)：训练入口、mask、损失、视角、产物
- [`docs/UNIFIED.md`](docs/UNIFIED.md)：统一模型实现与头发扩展
- [`docs/EVALUATION.md`](docs/EVALUATION.md)：评测协议与区域指标
- [`docs/GROWTH.md`](docs/GROWTH.md)：生长路线（实验）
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
  unified/     统一模型策略与编排
  growth/      生长模型（实验）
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
