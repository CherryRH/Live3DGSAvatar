# 配置

## 1. 文件

| 文件 | 内容 |
|---|---|
| `configs/system.yaml` | 路径、设备、默认训练阶段（`avatar.default_stage`）、SyncFix、tracking、GUI |
| `configs/render.yaml` | 渲染默认值 |
| `configs/dataset.yaml` | 数据集构建口径 |
| `configs/fit_template.yaml` | fit 阶段**完整默认参数** + `structure`（首次 fit 写入 profile） |
| `configs/repair_template.yaml` | repair 阶段**完整默认参数**；结构继承 fit |
| `configs/instances/*.yaml` | 用户变体/覆盖（`--config`） |
| `configs/local.yaml` | 本机覆盖（不入库） |

`experiments/configs/` 存放已隔离路线的配置，内核不读。
`configs/system.yaml` 的 `avatar.default_stage` 决定 `avatar train` 未给 `--stage`
时的默认阶段（当前 `fit`）。

## 2. 取值顺序与合并

```text
configs/<stage>_template.yaml（完整默认）
  < 用户 --config 文件（复制模板后修改）
  → pipeline/settings.py（未登记键报错）→ TrainSettings
```

- 阶段模板必须自足；清空仓库默认值后仍产出同样的 `TrainSettings`
  （`tests/unit/test_stage_templates.py` 守着）。
- 实例覆盖是**合并**：只改自己写到的键，其余沿用模板。`structure` 只允许 fit 首次
  初始化使用；`repair` 声明或覆盖 `structure` 直接报错。
- `profile.structure` / `profile.masks` 是首次 fit / 训练成功后写出的记录；训练
  输入不读它们。`avatar train` 不给 `--stage` 时用
  `configs/system.yaml::avatar.default_stage`。
- 未登记的键、未登记的块、块拼错的键都直接报错（`pipeline/settings.py::apply_recipe`）。

## 3. 顶层结构

```text
recipe / structure / init      说明、模型形状、初始化
training                       训练循环、优化、划分、加密
supervision                    渲染结果产生的损失（会反传梯度）
regularization                 参数域正则/约束/后处理
  geometry.<parameter-group>.loss        软正则，进入 autograd
  geometry.<parameter-group>.constraint  硬投影，每步后执行，无梯度
  geometry.<parameter-group>.post_step  原地更新，无梯度
```

`structure` 是形状契约（tex/D/K/MLP/SH），只允许 fit 声明；`init` 是“怎么起步”
（球/盘、尺度、opacity），不是模型形状。

`training`：

| 路径 | 含义 |
|---|---|
| `training.loop.iterations` / `batch_size` | 步数、批大小 |
| `training.loop.eval_every` / `eval_frames` / `save_every` | 验证/存档节奏 |
| `training.loop.patience` / `min_delta` | 早停 |
| `training.loop.prefetch_workers` / `max_frames` | 取数 |
| `training.optimization.scene_extent` | 位置类学习率的场景尺度 |
| `training.optimization.lr_scale` / `blend_start` | 全组 lr 缩放、基混合起点 |
| `training.optimization.update_front_only` | 训练时只让朝向相机的绑定面高斯接收梯度；渲染仍用全部高斯（默认 false） |
| `training.optimization.lr.<group>.start` / `.final` / `.steps` | 逐组初始 lr、衰减终点、衰减步数（`.final: null`=常数；给了非空 `.final` 必须给 `.steps`） |
| `training.optimization.freeze.<group>` | 按 `ParameterPlan` 参数组冻结；true=不进优化器 |
| `training.split.mode` / `monitor_frames` / `test_ratio` | 训练/监控划分 |
| `training.selection.ssim` / `lpips` / `perceptual_frames` | 选 checkpoint 的权重与帧 |
| `training.merge_tex` | 合并后的 UV 容量；`null`=结构值 |
| `training.densify.*` | 可选加密；repair 模板提供参数，`enabled` 默认 false |

`freeze` 的组名与 `training/plans.py::ALL_GROUPS` 一致：
`xyz` / `xyz_b` / `rotation` / `rotation_b` / `scaling` / `opacity` / `f_dc` /
`f_dc_b` / `weight_module`。旧的 `freeze_xyz` / `freeze_rotation` 是调用方快捷开关：
显式给 true/false 时分别作用于 `xyz+xyz_b` / `rotation+rotation_b`。

`lr` 覆盖全部 9 个组；`xyz`/`xyz_b` 的模板值按 `scene_extent` 缩放，最后统一乘
`lr_scale`。调用方仍可用 `--xyz-lr`（`TrainContext.xyz_lr`）临时覆盖 `xyz`
（final=0.1×，沿用旧行为），它优先于模板的 `lr.xyz`。

`supervision`：

| 路径 | 含义 |
|---|---|
| `supervision.photometric.l1` / `ssim` / `lpips` | 像素/感知损失权重 |
| `supervision.photometric.lpips_from` | 第几步启用 LPIPS |
| `supervision.photometric.mask_weight` | mask 外的光度权重（0=不看背景） |
| `supervision.mask.kind` / `dilate` | 训练损失的 mask 域；成功后写 `profile.masks[stage]` |
| `supervision.alpha.weight` | alpha 监督权重；`outside` 压 mask 外 alpha |
| `supervision.novel_view.*` | 新视角 spill/hole 监督 |
| `supervision.repair.*` | 修复图混采（`schedule`/`per_batch`/`final_weight`/`alpha_weight`）与生成参数 |

`regularization.geometry`：

| 路径 | 含义 |
|---|---|
| `geometry.start` / `neighbors` | 起始步、UV 邻接数 |
| `geometry.skin_offset_mm` | 近表面门限（毫米；只约束离表面近的高斯） |
| `geometry.visibility_frames` | 可见性统计帧数（unseen 先验/扩散） |
| `geometry.color_sigma` | 邻域权重由颜色差调制（所有 UV 邻域平滑项共用；0=不调制） |
| `geometry.diffusion.every` / `steps` / `start` | 未观测区域扩散的共享调度 |
| `geometry.position.loss.smooth` / `smooth_normal` / `smooth_tangent` | 偏移平滑（总/法向/切向）；抑制凹凸主要用法向 `smooth_normal` |
| `geometry.position.loss.basis_smooth` | 位置基 `xyz_b` 的 UV 平滑 |
| `geometry.position.constraint.normal_mm` / `tangent_mm` | 偏移硬边界；每步投影 `xyz` 与 `xyz_b` |
| `geometry.position.post_step.diffuse` | 未观测 `xyz` 的 UV 扩散（`xyz_b` 不扩散） |
| `geometry.rotation.loss.normal_smooth` / `normal_align` | 法向平滑/贴合法向 |
| `geometry.rotation.loss.basis_smooth` | 旋转基 `rotation_b` 的 UV 平滑 |
| `geometry.scale.loss.smooth` | UV 邻域 `log(scaling)` 平滑权重；只要求相邻接近，不设绝对大小居中 |
| `geometry.scale.loss.soft` / `soft_mm` | 切向尺度的**软**上界：`soft` 是权重，`soft_mm` 是阈值（mm）；只罚超过阈值的部分，`soft=0` 时 `soft_mm` 无作用 |
| `geometry.scale.constraint.tangent_mm` / `normal_mm` | 尺度硬上限（毫米）；每步投影 |
| `geometry.scale.constraint.min_tangent_mm` / `min_normal_mm` | 尺度硬下限（毫米；0=不限）；每步投影 |
| `geometry.scale.post_step.diffuse` | 未观测 `log(scaling)` 的 UV 扩散 |
| `geometry.opacity.constraint.min` | opacity 硬下限（sigmoid 后的概率；0=不限）；每步投影 |
| `geometry.opacity.post_step.diffuse` | 未观测 `opacity(logit)` 的 UV 扩散 |
| `geometry.color.loss.smooth` / `unseen` | 全局 RGB 邻域平滑、未观测颜色拉向已知均值；**预测侧有梯度** |
| `geometry.color.post_step.diffuse` / `residual` | 未观测颜色扩散；`residual=false` 时只扩散 base，不扩散 `color_b` |
| `geometry.basis.loss.energy` / `rotation` / `color` | opacity 加权的残差能量；位置按尺度归一化，`color` 是颜色基权重 |

`loss` 项进入 autograd；`constraint` 由 `ScaleCap` / `OffsetBound` / `OpacityFloor`
每步硬投影；
各参数域的 `post_step.diffuse` 在渲染前沿 UV 邻接图原地扩散未观测 texel，
不产生梯度；扩散后立刻重新执行位置/尺度 cap。残差基（`xyz_b/rotation_b/color_b`）
暂不扩散。`color_smooth` / `unseen_color` 的预测侧不再 `detach`；`unseen_color`
的参照均值按当前已观测颜色计算但作为固定参照，梯度只落到未观测颜色。

> **注意 `geometry` 是历史名，不是纯几何层。** 它同时包含共享 UV 图、
> position/rotation/scale、opacity、color、basis 和 diffusion。作用域并不
> 完全相同：`skin_offset_mm` 只 gate 邻域 loss/`scale_soft`，不 gate
> `opacity.constraint.min`、颜色扩散、`unseen_color` 或 `basis_energy`；
> `geometry.start` 只 gate loss，constraint 每步执行；`geometry.enabled=false`
> 也不会关闭 `ScaleCap`/`OpacityFloor`。配置时分清 `loss` / `constraint` /
> `post_step`，不要用 `skin_offset_mm` 或 head mask 去推断全局 alpha/扩散的
> 范围。是否拆分见 `docs/ISSUES.md` 的
> `I-2026-12-16-regularization-geometry-scope`。

## 4. repair 额外

repair 模板额外有 `training.densify`（默认 `enabled: false`）与
`supervision.repair` 的完整生成/混采 block：
`schedule`、`per_batch`、`alpha_weight`、`final_weight`、`version`、
`auto_quantile`、`max_invented_px` 等。`supervision.repair.schedule` 在 fit 里也有
（默认 `none`），所以阶段模板始终自足。
