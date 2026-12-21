# Live3DGSAvatar

面向视频通话/实时驱动的 3DGS 头部重建。输入单目视频或 RDF 跟踪结果，
训练可驱动高斯模型，支持按角度分层的全量评测、大角度检查、浏览器预览与实时驱动。

## 训练分阶段

头层按 `fit → repair` 两个阶段训练，产物是一个 **avatar 包**：

| 阶段 | 做什么 | 产物 |
|---|---|---|
| `fit` | 自动初始化 avatar + 稳定头壳（head mask = FLAME 颈部环以上）；novel-view 监督默认关闭 | `models/model_fit.ply` |
| `repair` | 在 fit 上补大角度（修复图混采） | `models/model_repair.ply` |

形状（tex/D/K/MLP）来自 `configs/fit_template.yaml` 的 `structure`，在第一次 fit
自动写进 `profile.yaml`；初始化方式（球/盘）也在 fit 模板里。

### 当前稳定版本（2026-12-21）

- **base**：`configs/{fit,repair}_template.yaml` 的干净基线，`update_front_only=false`，正则权重为 0。
- **front**：`configs/{fit,repair}_front.yaml`；只保留 `update_front_only=true` 与既有正则，novel-view 关闭。
- novel-view 的代码保留在训练路径中，但配置统一 `novel_view.every: 0`，不再启用。
- 2D inpainting 路线已移除。
- 当前主要方向是 repair / SyncFix 的数据约束与伪 GT 质量，而不是继续增加视角门控。

两条扩展路线（`unified` 静态躯干、`growth` 自由肩壳）已隔离到 `experiments/`，
不参与内核重构；需要时再整合。

## 产物：avatar 包

一个目录 = 一个训练产物的完整个体：`avatars/<对象>/<名字>/` 里放
`profile.yaml`（唯一契约：形状/mask/runtime/阶段参数）、`models/model_<stage>.ply`
（可渲染模型）、`stages/`（训练过程）、`data/`（缓存）、`eval/`（评测证据）。
详见 [`docs/AVATAR.md`](docs/AVATAR.md)。

```bash
./avatar.sh train avatars/user1/avatar --stage fit         # 自动建包 + 初始化 + fit
./avatar.sh train avatars/user1/avatar --stage repair       # repair（依赖 fit）
./avatar.sh eval  avatars/user1/avatar --stage repair --frames 200
./avatar.sh ls                                             # 一行一个模型清单
./avatar.sh verify avatars/user1/avatar                    # 契约/校验和检查
./avatar.sh import models/user1/avatar                     # 历史模型迁入（不重训）
```

## 快速开始

外部源码用 git submodule 固定（首次检出/换机器先补齐）：

```bash
git clone --recurse-submodules <repo>
# 或者已有 checkout：
git submodule update --init --recursive
```

`submodules/` 里：`SyncFix/`（修复图）、`RealDenseFace/`（RDF 追踪）、
`nersemble-data/`（NeRSemble v2 下载器）、`nvdiffrast/`（v0.4.0）、
`fused-ssim/`（1.0.0）。`diff-gaussian-rasterization/` 仍是 vendored：
RGBAvatar 的改版没有独立上游仓库，无法用标准 submodule 固定（原因见
[`submodules/ATTRIBUTION.md`](submodules/ATTRIBUTION.md)）。

```bash
bash setup_env.sh
conda activate live3dgs

# 数据：视频 → input/ + images/ + render_inputs.npz，并自动生成
# surface mask、head mask、images.npy 缓存
bash build_dataset.sh --video videos/<对象> --name <对象>
# 默认保留上衣；去衣是显式可选项（SegFormer 效果不稳定）
bash build_dataset.sh --video videos/<对象> --name <对象>
bash build_dataset.sh --video videos/<对象> --name <对象> --remove-clothes

# 头层两阶段（产物进 avatars/<对象>/<名字>/；路径不存在时自动建包）
./avatar.sh train avatars/<对象>/<名字> --stage fit
./avatar.sh train avatars/<对象>/<名字> --stage repair

# 稳定 front 版本：硬 front-only + 既有正则；novel-view 关闭
./avatar.sh train avatars/<对象>/<名字> --stage fit --config configs/fit_front.yaml
./avatar.sh train avatars/<对象>/<名字> --stage repair --config configs/repair_front.yaml

# 评测：默认按 |yaw| 分层抽样 200 帧，报告里同时给整体指标与分桶指标
./avatar.sh eval avatars/<对象>/<名字> --stage repair --frames 200
# 出最终报告时评全部帧（量大）
python scripts/render_test.py --subject <对象> --work-name <版本> --frame-mode all
# 产物：output/render_test/<对象>/<版本>/{report.json, showcase.png, showcase_head_turn.png}
```

修复图由 `repair` 阶段用 fit 模型渲染生成，存在 avatar 内（`data/repairs/`），
不再写 `datasets/<对象>/repair/`。数据集的 surface/head mask 与图像缓存由
`build_dataset.py` 自动生成；缺失时训练/评测会自动补全。

## 入口

| 命令 | 作用 |
|---|---|
| `./avatar.sh` | 唯一训练/评测入口（fit/repair、eval、import、copy、verify、gc） |
| `python scripts/render_test.py` | 直接评测某个 PLY（旧模型对照/临时实验） |
| `python scripts/build_dataset.py` | 构建数据集（视频 → 帧/mask/缓存） |

## 配置

训练参数：`configs/<stage>_template.yaml` < 用户 `--config` 文件。
`avatar train` 不给 `--stage` 时用 `configs/system.yaml` 的 `avatar.default_stage`（fit）。

| 文件 | 内容 |
|---|---|
| `configs/{fit,repair}_template.yaml` | 两个阶段的**完整默认参数**（fit 含 `structure`）；干净 base 基线 |
| `configs/{fit,repair}_front.yaml` | 稳定 front 配方：`update_front_only=true` + 正则；novel-view 关闭 |
| `configs/instances/*.yaml` | 其他用户变体/覆盖（--config） |
| `configs/system.yaml` / `render.yaml` | 路径、设备、渲染、默认训练阶段 |

完整字段说明见 [`docs/CONFIG.md`](docs/CONFIG.md)。

## 文档

- [`docs/AVATAR.md`](docs/AVATAR.md)：avatar 包（目录、契约、命令、不变量）
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)：分层、模块、数据流
- [`docs/CORE.md`](docs/CORE.md)：高斯、形变、渲染、PLY
- [`docs/DATA.md`](docs/DATA.md)：数据集、场景、样本源、FLAME
- [`docs/TRAINING.md`](docs/TRAINING.md)：入口、mask、损失、视角、产物
- [`docs/MODELS.md`](docs/MODELS.md)：模型家族、头/头发/躯干语义
- [`docs/CONFIG.md`](docs/CONFIG.md)：全部配置项
- [`docs/EVALUATION.md`](docs/EVALUATION.md)：指标口径与报告
- [`experiments/docs/GROWTH.md`](experiments/docs/GROWTH.md)：自由高斯生长（已隔离）
- [`experiments/docs/UNIFIED.md`](experiments/docs/UNIFIED.md)：复合拓扑（已隔离）
- [`docs/APP.md`](docs/APP.md) / [`docs/TRACKING.md`](docs/TRACKING.md)：GUI 与实时驱动
- [`docs/ISSUES.md`](docs/ISSUES.md)：决策、历史、已知问题

## 目录

```text
src/live3dgsavatar/
  core/        高斯、形变、绑定、相机、光栅化
  data/        数据集、场景、样本源、拓扑、mask、torso 资产
  data/build/  数据构建（视频、抠图、mask、缓存）
  training/    训练循环、损失、参数计划、几何正则
  pipeline/    设置、数据源组合、render_fn、评测、存档
  commands/    命令行入口（解析参数并调用 src）
  experiments/unified/  复合拓扑策略与编排（已隔离）
  experiments/growth/   自由高斯生长（已隔离）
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

自动化 agent 与协作者先读 [`AGENTS.md`](AGENTS.md)：参数来源、scripts 边界、
文档口径与验证要求都在其中。
