# 架构

## 1. 分层

```text
core/          数学与数据容器：高斯、形变、渲染、PLY、相机（不读文件、不解析参数）
data/          数据集/场景/样本源/FLAME/缓存
training/      损失、参数计划、Trainer
pipeline/      参数解析（settings/context/job）、训练编排（train_head）、产物落点（promote）
evaluation/    评测与报告
avatar/        产品层：avatar 包（profile/目录/阶段/加载）
repair/        修复图生成（原 scripts/make_repairs.py）
inpaint/       Qwen-Image-Edit-2511 图像补全（独立 venv/权重；不进入训练/评测路径）
app/ tracking/ GUI 与实时驱动
commands/      argparse 薄壳（avatar / render_test / build_dataset …）
```

依赖单向：`app → avatar → pipeline → data/training/evaluation → core`。
侧链：`avatar → repair → pipeline`（修复图生成）、`evaluation → tracking`（视角/驱动）、
`inpaint`（独立生成环境，只读配置）、
`config/`（路径与配置读取，被各层只读使用）。
`core/` 禁止 import 上层、禁止文件 IO（由 `tests/unit/test_architecture.py` 强制）。

## 2. 一次训练怎么走

```text
./avatar.sh train <dir> --stage fit
  commands/avatar.py        argparse + load_config + 自动初始化/阶段依赖检查
  avatar/train.py           起点模型/结构/修复图 → TrainJob
  pipeline/job.py           TrainContext + build_settings
  pipeline/train_head.py    run_settings：场景/样本/计划/损失/hooks/Trainer
  pipeline/promote.py       把 best 模型装进 avatar 的 models/
```

产物由 **avatar 包**决定：`models/model_<stage>.ply`（可渲染、只读）、
`stages/<NN>-<stage>/`（过程）、`data/repairs/`（修复图单例）、
`eval/<stage>/<run>/`（评测）。契约见 [`AVATAR.md`](AVATAR.md)。

## 3. 参数唯一路径

```text
configs/system.yaml + render.yaml + dataset.yaml + local.yaml
  → 阶段模板 configs/<stage>_template.yaml（完整默认）
  → 用户 --config 文件（复制模板后修改）
  → pipeline/settings.py（未登记键直接报错）→ TrainSettings
```

没有 family、没有 `train.yaml`、没有命令行展开。`TrainContext` 只承载运行开关
（seed/device/输出目录等），业务函数只吃 `TrainSettings`。

## 4. 目录速览

| 目录 | 说明 |
|---|---|
| `src/live3dgsavatar/{core,data,training,pipeline,evaluation}` | 内核 |
| `src/live3dgsavatar/avatar` | avatar 包（阶段、契约、加载） |
| `src/live3dgsavatar/repair` | 修复图生成 |
| `src/live3dgsavatar/inpaint` | Qwen-Image-Edit-2511 补全（独立环境） |
| `src/live3dgsavatar/app` | GUI/实时服务（已接 avatar 目录） |
| `configs` `configs/instances` | 训练参数模板/用户覆盖 |
| `experiments/` | 已隔离：unified、growth、torso 及其配置/文档/测试 |
| `tests/unit` | 内核单测（`tests/run_tests.py`，不是 pytest） |
