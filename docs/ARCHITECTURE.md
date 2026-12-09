# 架构

## 1. 数据流

```text
视频/帧
  → build_dataset：RDF 跟踪 → FLAME 网格、blend_weight、相机
  → datasets/<对象>/render_inputs.npz + images/ + masks
  → 训练：GaussianAvatar 参数（model.ply）
  → 评测：留出集指标 + showcase
  → app：浏览器预览/实时驱动
```

## 2. 分层

```text
core/        高斯、形变、绑定、相机、光栅化
data/        数据集、场景、样本源、FLAME、拓扑、mask、torso 资产
training/    Trainer、损失、参数计划、几何正则
pipeline/    设置、模型家族、数据源组合、render_fn、评测、存档
commands/    命令行入口：参数解析、配置合并（实现调用 src 子模块）
unified/     复合拓扑策略：归属、配额、编排
growth/      自由高斯生长：出生、锚、编排
evaluation/  缺陷、视角、指标
app/         GUI 后端
tracking/    RDF 实时驱动桥
```

依赖方向单向：`app/tracking/scripts → pipeline → evaluation/training/data → core`。
`core/` 不依赖上层，也不读文件（`core/io` 的序列化除外）。边界由
`tests/unit/test_architecture.py` 静态检查固化。

## 3. 模型家族与入口

家族定义在 `configs/models.yaml`，`pipeline/family.py` 读取；`pipeline/settings.py`
解析成 `TrainSettings`（含 `family` 与 `mask`）。入口只声明家族名，不重复判断
拓扑与 mask。

| 入口 | 家族 | 实现 |
|---|---|---|
| `scripts/train.py` | rgb / base / avatar | 纯头：FLAME 绑定、UV 初始化、可选修复图 |
| `scripts/train_unified.py` | unified | 复合拓扑：头 + 静态躯干，归属与配额 |
| `scripts/train_growth.py` | growth | 自由高斯：颈根环出生 + 冻结头层 |

## 4. 目录

```text
src/live3dgsavatar/
  core/
    avatar.py          AvatarConfig / GaussianAvatar
    deform/            权重投影、TBN、绑定
    render/            光栅化、合成、face id
    regions.py         区域权重类型
  data/
    build/             数据构建：视频、抠图、区域掩码、缓存、自动补全
    scene.py           数据集 → 渲染结构（可拼静态子网格）
    sources.py         样本源
    masks.py           mask 口径与记录
    static_layer.py    静态子网格拼接
    layer_merge.py     头 + 躯干合并
    torso_asset.py     躯干模板资产
    torso_fit.py       躯干每环轮廓拟合
  training/
    trainer.py         训练循环
    objectives.py      损失组合
    param_mask.py      行/列冻结、尺度/偏移上限
    geometry_reg.py    几何正则
  commands/
    render_test.py     渲染测试 CLI（实现见 evaluation/render_report.py）
    train.py           纯头训练 CLI（实现见 pipeline/train_head.py）
    build_dataset.py   数据集构建 CLI
    prepare_video.py   视频预处理 CLI
    matte.py           BiRefNet 抠图 CLI
    build_regions.py   区域掩码（内部调用，供自动补全）
  pipeline/
    build_dataset.py   数据集构建实现（RDF → 烘焙格式）
    train_head.py      纯头训练编排（rgb/base/avatar）
    family.py          模型家族
    settings.py        参数解析唯一落点
    render.py          训练渲染入口
    evaluate.py        验证
    checkpoints.py     存档/早停
    promote.py         报告/装入
  evaluation/
    render_report.py   渲染测试实现（渲染、指标、视频、拼图）
  unified/
    settings.py        策略参数
    policy.py          归属 → 梯度分配
    ownership.py       逐像素归属
    densify.py         区域配额
    pipeline.py        编排
  growth/
    ring.py            颈根环出生
    settings.py        生长参数
    pipeline.py        编排
```

## 5. 入口

| 入口 | 作用 |
|---|---|
| `build_dataset.sh` | 视频/目录 → 数据集（实现 `scripts/build_dataset.py`，自动补齐 mask） |
| `train_rgb.sh` / `train_base.sh` / `train_avatar.sh` | 纯头家族 |
| `train_unified.sh` | 头 + 静态躯干 |
| `train_growth.sh` | 头 + 自由肩壳 |
| `scripts/render_test.py` | 评测（指标、report、camera/head showcase） |
| `run_gui.sh` / `run_tracking.sh` | GUI / 实时驱动 |

## 6. 核心接口

```text
GaussianAvatar.deform(mesh, blend_weight) -> GaussianSet
render_frame(avatar, rasterizer, mesh, blend_weight, camera, bg) -> RenderOutput
load_ply(path, config=None) -> GaussianAvatar
save_ply(avatar, path)
load_scene(cfg, frames=..., static_mesh=...) -> Scene
ManifestSource(...).batch(indices) -> Batch
Trainer(source, plan, objective, render_fn).run() -> TrainReport
```

推理侧接口只有 `model.ply` + `[B,D]` 驱动参数；拓扑由 `config.yaml` 与可选的
`static_mesh.npz` 决定。

## 7. 模块边界与扩展

- **参数解析唯一**：所有训练参数在 `pipeline/settings.py` 解析一次；脚本与
  业务函数不再读 `cfg` 或写默认值。
- **入口薄、实现厚**：CLI 在 `src/.../commands/`，`scripts/*.py` 只转发；
  业务逻辑、分支和数值默认值放在 `src/` 的功能模块。
- **新功能路径**：`configs/*.yaml` 增加参数 → `src/` 增加模块/函数 →
  入口只传参 → 单元测试 → 文档更新。
- **兼容入口**：旧的 shell 管线保持可运行；新增能力优先扩展既有入口，而不是
  另起独立脚本。
- **静态检查**：分层、未定义名、签名不匹配、脚本入口守卫等由
  `tests/unit/test_architecture.py` 覆盖。
