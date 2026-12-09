# Live3DGSAvatar

面向视频通话/实时驱动的 3DGS 头部与上半身重建。输入单目视频或 RDF 跟踪结果，
训练可驱动高斯模型，支持留出集评测、大角度检查、浏览器预览与实时驱动。

## 模型家族

| 家族 | 拓扑 | mask | 初始权重 | 入口 |
|---|---|---|---|---|
| `rgb` | 纯 FLAME 头 | full | UV 从零 | `train_rgb.sh` |
| `base` | 纯 FLAME 头 | surface | UV 从零 | `train_base.sh` |
| `avatar` | 纯 FLAME 头 | surface | UV 从零 + 修复图 | `train_avatar.sh` |
| `unified` | FLAME 头 + 静态躯干 | full | `avatar` 头 + 躯干资产 | `train_unified.sh` |
| `growth` | FLAME 头 + 自由肩壳 | full | 纯头模型 + 颈根环出生 | `train_growth.sh` |

家族定义在 `configs/models.yaml`；拓扑、mask、扩展能力不在入口重复。

## 快速开始

```bash
bash setup_env.sh
conda activate live3dgs

# 数据：视频 → input/ + images/ + render_inputs.npz，并自动生成
# surface mask、region mask、images.npy 缓存
bash build_dataset.sh --video videos/<对象> --name <对象>
# 默认保留上衣；去衣是显式可选项（SegFormer 效果不稳定）
bash build_dataset.sh --video videos/<对象> --name <对象>
bash build_dataset.sh --video videos/<对象> --name <对象> --remove-clothes

# 纯头
bash train_base.sh --subject <对象>
bash train_avatar.sh --subject <对象>
bash train_rgb.sh --subject <对象>

# 带躯干
bash train_growth.sh --subject <对象> --init-work avatar
bash train_unified.sh --subject <对象>

# 评测
python scripts/render_test.py --subject <对象> --work-name <版本> --frame-mode heldout --frames -1
# 产物：output/render_test/<对象>/<版本>/{report.json, showcase.png, showcase_head_turn.png}
```

修复图由纯头模型渲染（默认 `base`），只决定修复图来源，不是初始化权重；
`unified` 的头层用 `--head-work`。数据集的 surface/region mask 与图像缓存由
`build_dataset.py` 自动生成；缺失时训练/评测会自动补全。

## 训练入口

| 脚本 | 家族 | 实现 |
|---|---|---|
| `train_rgb.sh` | rgb | 各向同性、黑底、无 spill/alpha/修复图 |
| `train_base.sh` | base | spill/alpha + 近表面 offset / UV 颜色扩散 |
| `train_avatar.sh` | avatar | 盘状初始化、低 lr、surface mask、修复图、可选加密 |
| `train_unified.sh` | unified | 合并头 + 静态躯干，复合拓扑续训 |
| `train_growth.sh` | growth | 从纯头模型出生自由肩壳（2.5D） |

## 配置

取值顺序：命令行 > `configs/local.yaml` > 仓库配置 > 代码兜底。

| 文件 | 内容 |
|---|---|
| `configs/models.yaml` | 家族、拓扑、默认 mask、扩展能力 |
| `configs/train.yaml` | 所有家族共用的训练参数 |
| `configs/train_<family>.yaml` | 家族特有参数 |
| `configs/system.yaml` / `render.yaml` | 路径、设备、渲染、模型结构 |

完整字段说明见 [`docs/CONFIG.md`](docs/CONFIG.md)。

## 文档

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)：分层、模块、数据流
- [`docs/CORE.md`](docs/CORE.md)：高斯、形变、渲染、PLY
- [`docs/DATA.md`](docs/DATA.md)：数据集、场景、样本源、FLAME
- [`docs/TRAINING.md`](docs/TRAINING.md)：入口、mask、损失、视角、产物
- [`docs/MODELS.md`](docs/MODELS.md)：模型家族、头/头发/躯干语义
- [`docs/CONFIG.md`](docs/CONFIG.md)：全部配置项
- [`docs/EVALUATION.md`](docs/EVALUATION.md)：指标口径与报告
- [`docs/GROWTH.md`](docs/GROWTH.md)：自由高斯生长实现
- [`docs/UNIFIED.md`](docs/UNIFIED.md)：复合拓扑实现
- [`docs/APP.md`](docs/APP.md) / [`docs/TRACKING.md`](docs/TRACKING.md)：GUI 与实时驱动
- [`docs/ISSUES.md`](docs/ISSUES.md)：决策、历史、已知问题

## 目录

```text
src/live3dgsavatar/
  core/        高斯、形变、绑定、相机、光栅化
  data/        数据集、场景、样本源、拓扑、mask、torso 资产
  data/build/  数据构建（视频、抠图、mask、区域、缓存）
  training/    训练循环、损失、参数计划、几何正则
  pipeline/    设置、模型家族、数据源组合、render_fn、评测、存档
  commands/    命令行入口（解析参数并调用 src）
  unified/     复合拓扑策略与编排
  growth/      自由高斯生长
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

## 贡献

自动化 agent 与协作者先读 [`AGENT.md`](AGENT.md)：参数来源、scripts 边界、
文档口径与验证要求都在其中。
