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
data/        数据集、场景、样本源、FLAME、拓扑、mask、torso asset
training/    Trainer、损失、参数计划、几何正则
pipeline/    设置、模型家族、数据源组合、render_fn、评测、存档
unified/     统一模型：归属、配额、编排（冻结参考）
growth/      生长模型（主线，2.5D 肩壳）
evaluation/  缺陷、视角、指标
app/         GUI 后端
tracking/    RDF 实时驱动桥
```

依赖方向单向：`app/tracking/scripts → pipeline → evaluation/training/data → core`。
`core/` 不依赖上层，也不读文件（`core/io` 的序列化除外）。

## 3. 模型家族

家族定义在 `configs/models.yaml`，`pipeline/family.py` 读取；`pipeline/settings.py`
解析成 `TrainSettings`（含 `family` 与 `mask`）。入口不再各自判断“该用什么 mask”。

- `scripts/train.py`：纯头家族（rgb/base/avatar）；
- `scripts/train_unified.py`：统一模型（头 + 静态躯干，冻结参考）；
- `scripts/train_growth.py`：生长模型（主线）。

## 4. 目录

```text
src/live3dgsavatar/
  core/
    avatar.py          AvatarConfig / GaussianAvatar
    deform/            权重投影、TBN、绑定
    render/            光栅化、合成、face id
    regions.py         区域权重类型
  data/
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
  pipeline/
    family.py          模型家族
    settings.py        参数解析唯一落点
    render.py          训练渲染入口
    evaluate.py        验证
    checkpoints.py     存档/早停
    promote.py         报告/装入
  unified/               冻结参考
    settings.py        统一模型策略参数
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
| `build_dataset.sh` | 跟踪、对齐、烘焙数据集 |
| `train_rgb.sh` / `train_base.sh` / `train_avatar.sh` | 纯头家族 |
| `train_unified.sh` | 统一模型（冻结参考） |
| `train_growth.sh` | 生长模型（主线） |
| `eval.sh` / `scripts/eval_work.py` | 评测 |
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

模型对推理侧的接口只有 `model.ply` + `[B,D]` 驱动参数；拓扑由 `config.yaml`
与可选的 `static_mesh.npz` 决定。
