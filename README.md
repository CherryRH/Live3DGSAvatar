# Live3DGSAvatar

面向视频通话的 3DGS 头部重建：从单目视频 / RDF 跟踪结果训练可驱动高斯头像，
支持留出集评测、大角度头转指标、可选加密、浏览器预览和实时驱动。

| 模块 | 职责 |
|---|---|
| `core/` | 高斯表示、FLAME 形变与绑定、相机、光栅化；不依赖上层 |
| `data/` | 数据集读取、场景、样本源、姿态/头姿 |
| `evaluation/` | 缺陷检测、候选视图、PSNR/SSIM/LPIPS |
| `app/` | GUI 后端、协议、会话、设置 |
| `tracking/` | RDF 实时驱动桥 |
| `scripts/` | 各步骤实现和独立工具 |
| `configs/` | 系统、渲染、模型、训练配置 |

## 训练方法

**表示**：每个模型绑定 FLAME 网格与 UV 拓扑，高斯存在 UV texel 上（数量随
tex 分辨率变化，默认几万级）。每帧由 129 维驱动参数生成切空间变换，再绑定回
世界空间；高斯属性包括位置、旋转、尺度、不透明度和 SH DC 颜色。

**三组配方**（组内只差一个变量，便于归因）：

| | `rgb`（参照） | `base` | `avatar` |
|---|---|---|---|
| 初始化 | 各向同性球（0.8 mm） | 各向同性球（0.8 mm） | 盘状（2.2 / 0.4 mm） |
| 集合 | UV tex 256 直接绑定 | UV tex 256 直接绑定 | 合并 tex 512 统一集合 |
| xyz 学习率 | 8e-4 | 8e-4 | 2e-4 |
| 损失 | L1 + SSIM 0.1 | L1 + SSIM 0.1 | L1 + SSIM 0.1 |
| 额外监督 | — | `nv_spill` 0.05 + `alpha` 0.2 + **UV 扩散/近表面 offset** | `nv_spill` 0.05 + `alpha` 0.2 |
| mask 口径 | 全图（`--mask full`，保留参照口径） | **FLAME 网格内**（+12 px，默认） | 同左 |
| 训练数据 | 真实帧 | 真实帧 | 真实帧 + **修复图 2 张/批**（默认退火：前 50% 步 2 张，之后 1 张） |
| 背景 | 黑底 | 黑底 | 黑底 |
| 加密 | — | — | 可选（默认关） |
| 步数/早停/选模 | 20k / patience 4 / 组合分 | 同左 | 同左 |

训练统一为 L1 + SSIM 0.1、黑底、20k 步上限、每 500 步验证、组合分
（`PSNR + 50·SSIM + 50·(1−LPIPS)`）选模、patience 4 早停；LPIPS 默认不进损失
（`--lpips` 可选）。`avatar_norep` 是 `avatar` 关掉修复图的对照。

**修复图**：由 `base` 模型按目标头姿渲染 → SyncFix 修复 → 背景色键控
（`repair.mask: key`，只做背景色判定 + 填洞 + 最大连通域；**不做** 10px
边缘带/内缩）。训练时修复帧的 mask 再与头转后的 FLAME 表面相交，所以
肩部/远处背景不会进入监督。`none`/`surface`/`birefnet` 保留作对照。

**大角度语义**：数据集里的"转头"是头动、肩胸不动，所以**纯头模型**的视角按
头转渲染（驱动 FLAME 头姿，与 GT 一致）；**带躯干的统一模型**按整体旋转
（相机绕整模型中心转），否则躯干留在原地、看不到模型侧面。判断只有一处
（`tracking/view_turn.py`），GUI / `render_test` / 新视角监督共用。

## 环境

```bash
bash setup_env.sh
conda activate live3dgs
```

## 区域划分：头 / 颈带 / 躯干（带肩数据的标准做法）

带肩/带衣服的数据（如 `user1`）**只加掩码、不动数据**——按几何位置给高斯
硬指派归属会切到颈部皮肤、并让边界跳变：

```bash
python scripts/make_region_masks.py --subject user1   # 写 datasets/user1/region_masks.npz
bash train_base.sh --subject user1 --regions          # 头/颈带/躯干各自归一化
bash eval.sh --subject user1 --work-name <版本> -- --regions   # 输出 quality.regions
```

- 接缝在**躯干空间**固定、落在真实领口线上（不是解剖颈根：整头刚性转头时
  FLAME 颈口环 60° 会滑移 9.2 cm，任何"颈根缝合"都必然被拉开）；
- 三块权重逐像素相加恒为 1，训练损失**各自归一化**，所以衣服面积再大也不会稀释头部；
- 分层合成走 `core/render/composite.py` 的唯一实现（加权混合 + alpha 夹紧）。

语义、限制与新数据集检查清单见 [`docs/REGIONS.md`](docs/REGIONS.md)。

## 头转语义：整头旋转（与 RDF 一致）

RDF 的 `x` 分段是 `[exp100][global3][neck3][jaw3][eye_l3][eye_r3][trans3]`，
其 `global` 用 FLAME LBS 旋转整头（颈根环也跟着转）。本项目**不做颈椎蒙皮
重烘焙**，所有转头路径都与 RDF 的整头语义保持一致：

- `build_dataset` 的 `mesh` 直接来自 `rdf.verts`（只补 60 个牙齿顶点、映射参数）；
- `PoseDriver.turn` 是绕颈关节的整头刚性旋转 `v' = D·(v−J)+J`；
- `blend_weight` 的头姿段仍是 `global @ neck` 的复合值，不拆分；
- `live` 模式直接使用 RDF 返回的 `verts`，与离线数据集同语义。

不做蒙皮是因为数据本身就是整头语义：RDF 把转头记在 `global` 上，颈根环跟着
一起转，任何按 `1−root` 权重的二次蒙皮都会与数据打架。

## SyncFix 配置

修复图由仓库外的 [SyncFix](https://syncfix.github.io/) 生成：它需要**单独的
conda 环境**和官方权重，不在本仓库里。三处路径在 `configs/local.yaml` 配置：

```yaml
syncfix:
  repo: /path/to/SyncFix          # SyncFix 仓库根目录（含 inference.py）
  python: syncfix                 # 跑 SyncFix 的 conda 环境名
  model: /path/to/SyncFix/models/paper   # 官方权重目录
```

`train_avatar.sh` 在缺修复图时会自动调用 `scripts/make_repairs.py`
（内部通过 `scripts/syncfix_label.py` 启动 `syncfix` 环境的 `inference.py`）。
`make_repairs` 的角度/参考图/破洞阈值等参数都在 `configs/train.yaml` 的
`train.pipeline.repair`，命令行只留对象与输出路径：

```bash
python scripts/make_repairs.py --subject <对象> --work-name base --auto \
  --out output/repair/<对象> --out-dir datasets/<对象>/repair/repairs \
  --repair-root datasets/<对象>/repair
```

## 快速开始

```bash
bash build_dataset.sh <图像目录> --name <对象>
bash build_dataset.sh --video videos/<对象> --name <对象>   # 从视频直接构建
bash build_dataset.sh --video videos/<对象> --name <对象> --keep-clothes  # 只去背景，保留衣服
python scripts/make_masks.py --data-dir datasets/<对象>   # 逐帧 mask（训练默认要用，见 docs/TRAINING.md §8.7）
bash train_base.sh --subject <对象>                    # 修复图的来源（work-name 默认 base）
python scripts/make_region_masks.py --subject user1    # 带肩数据：先生成区域掩码（不动原数据）
bash train_base.sh --subject user1 --regions           # 按头/颈带/躯干分区训练（见 docs/REGIONS.md）
# 统一模型：头 + 上半身一个高斯集（合并 → 续训，一条命令）
bash train_base.sh --subject user1        # 纯头基准（也是修复图的来源）
bash train_unified.sh --subject user1     # 合并 base + torso_regions → 续训 → models/user1/unified
# → 一次渲染两层；models/user1/unified_init 保留合并后的初始权重，便于 A/B
bash train_growth.sh --subject user1      # 从 base 的颈根环"长出"躯干 → models/user1/growth
# → 躯干是不参与形变的自由高斯；参数量约为统一模型的 1/3（见 docs/GROWTH.md）
bash train_rgb.sh --subject <对象>                     # RGBAvatar 风格参照（work-name 默认 rgb）
# 修复图（缺省时 train_avatar.sh 会用 base 自动生成；SyncFix 路径见 configs/local.yaml）
bash train_avatar.sh --subject <对象>                    # 盘状 + 修复图 + 退火，默认不加密
# 三个入口训练完成后会自动跑 eval（--no-eval 可关）
bash train_avatar.sh --subject <对象> --densify          # 挂上加密
bash eval.sh --subject <对象> --work-name avatar
# 多版本对比：原图 + N 个渲染并排，showcase 为 N 图并列
bash eval.sh --subject <对象> --work-name base -- \
  --work-names base <版本2> <版本3> <版本4>
bash run_gui.sh --subject <对象> --work-name base
```

## 脚本

| 脚本 | 用途 | 主要产物 |
|---|---|---|
| `setup_env.sh` | 创建 conda 环境、编译本地 CUDA 扩展 | `live3dgs` 环境 |
| `build_dataset.sh` | 跟踪、对齐并烘焙训练数据 | `datasets/<对象>/` |
| `train_base.sh` | 基础模型（`--recipe base`：各向同性 + 高 lr + spill/alpha + UV 扩散，修复图来源） | `models/<对象>/base/` |
| `train_avatar.sh` | 盘状初始化 + 低 lr + 修复图（默认退火 2/8→1/8），可选挂加密 | `models/<对象>/<版本>/` |
| `train_rgb.sh` | RGBAvatar 风格参照（各向同性球、L1+SSIM 0.1、黑底、无 spill/alpha/修复图） | `models/<对象>/rgb/` |
| `make_region_masks.py` | 从人像解析估领口、写 `region_masks.npz`（只加掩码） | `datasets/<对象>/region_masks.npz` |
| `prepare_torso_asset.py` | 躯干模板 → 训练资产（三角化 + 柱面 UV） | `datasets/<对象>/torso_asset.npz` |
| `eval_layered.py` | 头/躯干两个模型分层合成评测（分区指标 + showcase） | `output/render_test/<对象>/<头>+<躯干>/` |
| `eval_work.py` | 单个 work 的留出集评测（uint8 + 中位数，与分层同一把尺子） | 终端打印 / `--json` |
| `merge_avatar_layers.py` | 头层 + 躯干层合并成**一个**模型 work（复合拓扑，一次渲染） | `models/<对象>/layered/` |
| `train_unified.sh` | 统一模型：合并「纯头(base) + 躯干层」→ 复合拓扑续训（归属/配额/alpha） | `models/<对象>/<版本>/`（+ `<版本>_init/`） |
| `train_unified.py` | 上者的训练入口（在已有合并 work 上续训，见 `docs/UNIFIED.md`） | `models/<对象>/<版本>/` |
| `train_growth.sh` | 生长模型：从纯头模型的颈根环按图像铺出躯干（自由高斯，不参与形变） | `models/<对象>/<版本>/` |
| `train_growth.py` | 上者的训练入口（`docs/GROWTH.md`） | `models/<对象>/<版本>/` |
| `eval.sh` | 留出集评测 + ±45° 大角度指标（默认只出报告/showcase，`--save-video` 才写视频） | `report.json`、`showcase.png`（2x5，±60°） |
| `run_gui.sh` | 浏览器预览与实时驱动 | 本地 Web 页面 |
| `run_tracking.sh` | 启动 RDF 实时追踪服务 | 追踪 sidecar |

常用参数：

```bash
# 训练（三个入口共用 20k 上限 / patience 4 / 组合分选模）
bash train_base.sh --subject <对象> -- --iterations 8000
bash train_base.sh --subject <对象> --work-name <版本> -- --no-spill

# 头像重建
bash train_avatar.sh --subject <对象>            # 默认：修复图 + 退火，不加密
bash train_avatar.sh --subject <对象> --densify  # 挂上加密
bash train_avatar.sh --subject <对象> --lpips    # 额外开 LPIPS（更慢）
bash train_avatar.sh --subject <对象> --no-repairs   # 无修复图对照
bash train_avatar.sh --subject <对象> --base base_uv # 指定修复图来源

# 评测（默认末尾留出集全部；--frames 可只测前 N 帧）
bash eval.sh --subject <对象> --work-name <版本> --frames 200
bash eval.sh --subject <对象> --work-name <版本> --base-work <基线版本>
# 带肩数据的头部质量看 quality.regions.head（全图 PSNR 会被衣服面积主导）
```

## 产物

```text
output/
  train/<对象>/<版本>/          训练 checkpoint、报告、结构快照
  render_test/<对象>/<版本>/      评测报告/对比视频/展示图（分层合成用 <头>+<躯干>）
  compare_defects/<对象>/<版本>/  与基线的缺陷对比
  analyze/<对象>/<版本>/          解剖与统计
  repair/<对象>/                  修复图生成的中间产物（views/syncfix/matte/final，可删）
  cache/                          可重建缓存（FLAME 拓扑等）
models/<对象>/<版本>/            最终 model.ply + config.yaml + report.json
                                 （分层的合并模型：+ static_mesh.npz）
```

评测其它数据集时，上述路径末尾追加 `/<数据集>`，避免不同数据集覆盖；多版本
评测默认落在 `render_test/<对象>/<主版本>_multi/`。最终模型只保留在 `models/`，
`output/train/` 只留 checkpoint。训练结果**直接写进** `models/<对象>/<work-name>`，
同名版本直接覆盖（没有 promote/`--force` 流程；换名字就是换版本）。

## 配置

分三层，越靠后优先级越高：

| 层 | 文件 | 改法 |
|---|---|---|
| 1. 仓库默认 | `configs/system.yaml`（路径/设备）、`render.yaml`（渲染/结构）、`train.yaml`（三入口共用训练参数） | 一般不动 |
| 2. 配方 | `configs/train_rgb.yaml` / `train_base.yaml` / `train_avatar.yaml` | 调某个训练配方时直接改并提交；`avatar` 的修复图参数在 `train_avatar.yaml` 的 `repair:` 块 |
| 3. 本机 | `configs/local.yaml`（**不入库**） | 复制 `configs/local.example.yaml` 后手改；`setup_env.sh` 在缺文件时会自动复制并提示 |

`local.yaml` 只放跟机器相关的项，模板里已列好：

```yaml
paths:   {data_root: datasets, output_dir: output, models_dir: models, flame_dir: null}
syncfix: {repo: /path/to/SyncFix, python: syncfix, model: /path/to/SyncFix/models/paper}
runtime: {device: cuda}
app:     {host: localhost, port: 8000}
tracking:{host: 127.0.0.1, port: 8980}
```

**临时覆盖**不用改文件，用环境变量即可（CLI > env > yaml > 内置兜底）：

| 变量 | 对应键 |
|---|---|
| `LIVE3DGS_DATA_ROOT` / `LIVE3DGS_OUTPUT_DIR` / `LIVE3DGS_MODELS_DIR` | `paths.*` |
| `LIVE3DGS_FLAME_DIR` | `paths.flame_dir` |
| `LIVE3DGS_SYNCFIX_REPO` / `_PYTHON` / `_MODEL` | `syncfix.*` |
| `LIVE3DGS_SUBJECT` / `LIVE3DGS_WORK_NAME` | 当前对象/版本 |
| `LIVE3DGS_DEVICE` | `runtime.device` |
| `LIVE3DGS_HOST` / `LIVE3DGS_PORT` | `app.*` |

查看生效值：`python scripts/show_config.py`（`--sources` 看各文件是否加载）。

GUI 设置面板**只影响本次运行**（背景/缩放等渲染参数），不写任何文件，重启恢复
`configs/render.yaml` 的默认值；路径类配置请改 `configs/local.yaml`。

## 目录

```text
src/live3dgsavatar/
  core/       高斯、形变、绑定、相机、光栅化、区域/合成
  data/       数据集、场景、样本源、姿态
  training/   训练循环、损失、参数计划
  evaluation/ 缺陷检测、视图候选、指标
  app/        GUI 后端、协议、会话
  tracking/   RDF 实时驱动桥
web/          前端（原生 ES modules）
scripts/      各步骤实现与独立工具
configs/      配置
tests/        后端单测
submodules/   本地 CUDA 扩展
models/       模型（不入库）
datasets/     数据（不入库）
output/       训练/评测产物（不入库）
```

## 测试

```bash
python tests/run_tests.py
node web/tests/all.mjs
```

## 致谢

渲染管线参考 [RGBAvatar](https://github.com/gapszju/RGBAvatar)，
修复图使用 [SyncFix](https://syncfix.github.io/)
（*Fixing 3D Reconstructions via Multi-View Synchronization*），并使用
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)、
[fused-ssim](https://github.com/rahul-goel/fused-ssim)、
[nvdiffrast](https://github.com/NVlabs/nvdiffrast) 等开源工作。

本项目采用 MIT 许可证；`submodules/` 下的第三方源码受各自许可约束，
详见 [`submodules/ATTRIBUTION.md`](submodules/ATTRIBUTION.md)。
