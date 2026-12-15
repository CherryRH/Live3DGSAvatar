# 配置

## 1. 文件

| 文件 | 内容 |
|---|---|
| `configs/system.yaml` | 路径、设备、SyncFix（submodule + 权重路径）、tracking、GUI |
| `configs/render.yaml` | 渲染默认值 |
| `configs/dataset.yaml` | 数据集构建口径 |
| `configs/model.yaml` | 模型**形状**（init 时写进 profile） |
| `configs/stages/{init,fit,repair}.yaml` | 三阶段的**完整默认参数** |
| `configs/instances/*.yaml` | 实例覆盖（变体实验） |
| `configs/local.yaml` | 本机覆盖（不入库） |

`experiments/configs/` 存放已隔离路线的配置，内核不读。

## 2. 取值顺序

```text
代码兜底 < 阶段模板 < 实例覆盖（--config） < 命令行开关
```

- 阶段模板必须自足：清空仓库默认值后仍产出同样的 `TrainSettings`
  （`tests/unit/test_stage_templates.py` 守着）。
- 整块配置（`mask`/`split`/`novel_view`/`geometry`/`repair`/`densify`）按**合并**
  语义覆盖：实例只改自己写到的键。
- 未登记的键直接报错（`pipeline/settings.py::apply_recipe`）。

## 3. 阶段模板字段（fit 为例）

| 键 | 含义 |
|---|---|
| `init.init_scaling` / `init.init_opacity` | 球状初始化；盘状改用 `init_scale_tangent/normal` |
| `iterations` / `batch_size` / `xyz_lr` | 步数、批、位置学习率（`null`=默认） |
| `mask` | 阶段损失 mask。**`kind/dilate` 的权威来源是 `profile.masks[stage]`**（`init` 的 `--fit-mask/--fit-mask-dilate`、`--repair-mask/--repair-mask-dilate` 写入；fit/repair 各一份）；阶段模板里的 `kind/dilate` 只是旧入口/无 profile 时的 fallback，实例里的 `mask.kind/dilate` 不覆盖 profile。`outside_alpha` 仍是训练超参，可由模板/实例覆盖 |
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
