# 配置

## 1. 文件

| 文件 | 内容 |
|---|---|
| `configs/system.yaml` | 路径、设备、默认训练阶段（`avatar.default_stage`）、SyncFix、tracking、GUI |
| `configs/render.yaml` | 渲染默认值 |
| `configs/dataset.yaml` | 数据集构建口径 |
| `configs/fit_template.yaml` | fit 阶段**完整默认参数** + `structure`（首次 fit 写入 profile） |
| `configs/repair_template.yaml` | repair 阶段**完整默认参数**；结构继承 fit |
| `configs/instances/*.yaml` | 用户复制模板后的覆盖（`--config`；含 mask/structure/训练参数） |
| `configs/local.yaml` | 本机覆盖（不入库） |

`experiments/configs/` 存放已隔离路线的配置，内核不读。
`configs/system.yaml` 的 `avatar.default_stage` 决定 `avatar train` 未给 `--stage`
时的默认阶段（当前 `fit`）。

## 2. 取值顺序

```text
configs/<stage>_template.yaml（完整默认）
  < 用户 --config 文件（复制模板后修改）
  → pipeline/settings.py（未登记键报错）→ TrainSettings
```

- 阶段模板必须自足：清空仓库默认值后仍产出同样的 `TrainSettings`
  （`tests/unit/test_stage_templates.py` 守着）。
- 整块配置（`mask`/`split`/`novel_view`/`geometry`/`repair`/`densify`/`structure`）
  按**合并**语义覆盖：实例只改自己写到的键；`structure` 只允许 fit 首次初始化使用。
- `profile.structure`/`profile.masks` 是首次 fit / 训练成功后写出的记录；训练输入
  不读它们。`avatar train` 不给 `--stage` 时用 `configs/system.yaml` 的
  `avatar.default_stage`（当前 fit）。
- 未登记的键直接报错（`pipeline/settings.py::apply_recipe`）。

## 3. 阶段模板字段（fit 为例）

| 键 | 含义 |
|---|---|
| `init.init_scaling` / `init.init_opacity` | 球状初始化；盘状改用 `init_scale_tangent/normal` |
| `iterations` / `batch_size` / `xyz_lr` | 步数、批、位置学习率（`null`=默认） |
| `structure` | 仅 fit：模型形状（tex/D/K/MLP/SH）；首次 fit 自动初始化时写入 `profile.structure`，之后固定；实例可在首次 fit 覆盖 |
| `mask` | 阶段损失的 mask；`kind/dilate` 与 `outside_alpha` 都由模板/实例决定。训练成功后实际值回写 `profile.masks[stage]`，作为 `avatar eval` 口径；profile 不再是训练输入源 |
| `freeze_xyz` / `freeze_rotation` | 冻结 `xyz/xyz_b`、`rotation/rotation_b`（几何消融；默认 false） |
| `scale_cap_mm` / `scale_cap_normal_mm` | 高斯尺度硬上限（切向/法向毫米，0=不限；每步投影） |
| `offset_cap_normal_mm` / `offset_cap_tangent_mm` | 局部偏移硬边界（法向/切向毫米，0=不限；每步投影 `xyz` 与 `xyz_b`） |
| `geometry.offset_smooth_normal` / `geometry.offset_smooth_tangent` | 只平滑偏移的法向/切向分量的权重（0/未设为关闭） |
| `split` | 训练/监控划分（默认 `all`） |
| `novel_view` | 新视角 spill/hole 监督 |
| `geometry` | 近表面 offset / UV 颜色扩散 |
| `ssim_weight` / `lpips_weight` / `alpha_weight` | 损失权重 |
| `patience` / `min_delta` / `eval_every` / `save_every` | 验证与早停 |
| `densify` | 可选加密（repair 默认开） |

repair 模板额外有 `repair.schedule/per_batch/alpha_weight` 与修复图生成参数
（`version`、`auto_quantile`、`max_invented_px` 等）。
