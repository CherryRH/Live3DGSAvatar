# 配置

## 1. 文件

| 文件 | 内容 |
|---|---|
| `configs/system.yaml` | 路径、设备、默认训练阶段（`avatar.default_stage`）、SyncFix、tracking、GUI |
| `configs/render.yaml` | 渲染默认值 |
| `configs/dataset.yaml` | 数据集构建口径 |
| `configs/fit_template.yaml` | fit 阶段**完整默认参数** + `structure`（首次 fit 写入 profile） |
| `configs/repair_template.yaml` | repair 阶段**完整默认参数**；结构继承 fit |
| `configs/sample_template.yaml` | sample 非训练阶段参数（分布采样与 UV 先验） |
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
  shared.*                      共享 UV 图/门控/扩散调度
  <parameter-group>.loss        软正则，进入 autograd
  <parameter-group>.constraint  硬投影，每步后执行，无梯度
  <parameter-group>.post_step   原地更新，无梯度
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
| `training.optimization.update_front_only` | 训练半头壳：前向只保留朝向相机的高斯（背面 opacity=0），训练/验证都不再由背面补洞（默认 true；`fit_template`） |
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

`regularization` 的层级约定：

```text
regularization
  shared                         共享 UV 图/门控/调度，不属于某个参数域
    loss_start / neighbors
    skin_offset_mm / visibility_frames / color_sigma
    diffusion.every / steps / start
  position / rotation / scale / opacity / color / basis
    loss / constraint / post_step
```

- `shared` 只放跨参数域共享的设置；新的参数域提到 `regularization` 直属。
- 每个参数域只使用三类操作：`loss`（进入 autograd）、`constraint`（每步硬投影，无梯度）、
  `post_step`（原地更新，无梯度）。
- `shared.loss_start` 只 gate `.loss`；`.constraint` 每步执行；
  `post_step` 使用 `shared.diffusion.start`。`shared.skin_offset_mm` 只 gate
  邻域 loss/`scale_soft`，不 gate `opacity.constraint.min`、颜色扩散、
  `unseen_color`、`basis_energy`。不要用 head mask 或 `skin_offset_mm`
  推断全局 alpha/扩散的范围。
- 没有公开的 `geometry.enabled`；要关闭某个 loss 把权重设 0。
  `ScaleCap` / `OffsetBound` / `OpacityFloor` 属于各自域的 `constraint`，每步执行。

| 路径 | 含义 |
|---|---|
| `shared.loss_start` / `neighbors` | loss 起始步、UV 邻接数 |
| `shared.skin_offset_mm` | 近表面门限（毫米；只约束离表面近的高斯） |
| `shared.visibility_frames` | 可见性统计帧数（unseen 先验/扩散） |
| `shared.color_sigma` | 邻域权重由颜色差调制（所有 UV 邻域平滑项共用；0=不调制） |
| `shared.diffusion.every` / `steps` / `start` | 未观测区域扩散的共享调度 |
| `position.loss.smooth` / `smooth_normal` / `smooth_tangent` | 偏移平滑（总/法向/切向）；抑制凹凸主要用法向 `smooth_normal` |
| `position.loss.basis_smooth` | 位置基 `xyz_b` 的 UV 平滑 |
| `position.constraint.normal_mm` / `tangent_mm` | 偏移硬边界；每步投影 `xyz` 与 `xyz_b` |
| `position.post_step.diffuse` | 未观测 `xyz` 的 UV 扩散（`xyz_b` 不扩散） |
| `rotation.loss.normal_smooth` / `normal_align` | 法向平滑/贴合法向 |
| `rotation.loss.basis_smooth` | 旋转基 `rotation_b` 的 UV 平滑 |
| `scale.loss.smooth` | UV 邻域 `log(scaling)` 平滑权重；只要求相邻接近，不设绝对大小居中 |
| `scale.loss.soft` / `soft_mm` | 切向尺度的**软**上界：`soft` 是权重，`soft_mm` 是阈值（mm）；只罚超过阈值的部分，`soft=0` 时 `soft_mm` 无作用 |
| `scale.constraint.tangent_mm` / `normal_mm` | 尺度硬上限（毫米）；每步投影 |
| `scale.constraint.min_tangent_mm` / `min_normal_mm` | 尺度硬下限（毫米；0=不限）；每步投影 |
| `scale.post_step.diffuse` | 未观测 `log(scaling)` 的 UV 扩散 |
| `opacity.constraint.min` | opacity 硬下限（sigmoid 后的概率；0=不限）；每步投影 |
| `opacity.post_step.diffuse` | 未观测 `opacity(logit)` 的 UV 扩散 |
| `color.loss.smooth` / `unseen` | 全局 RGB 邻域平滑、未观测颜色拉向已知均值；**预测侧有梯度** |
| `color.post_step.diffuse` / `residual` | 未观测颜色扩散；`residual=false` 时只扩散 base，不扩散 `color_b` |
| `basis.loss.energy` / `rotation` / `color` | opacity 加权的残差能量；位置按尺度归一化，`color` 是颜色基权重 |

`loss` 项进入 autograd；`constraint` 由 `ScaleCap` / `OffsetBound` / `OpacityFloor`
每步硬投影；各参数域的 `post_step.diffuse` 在渲染前沿 UV 邻接图原地扩散
未观测 texel，不产生梯度；扩散后立刻重新执行位置/尺度 cap。残差基
（`xyz_b/rotation_b/color_b`）暂不扩散。`color_smooth` / `unseen_color` 的
预测侧不再 `detach`；`unseen_color` 的参照均值按当前已观测颜色计算但作为
固定参照，梯度只落到未观测颜色。

旧公开路径 `regularization.geometry.*` 已在 2026-12-16 迁移到
`regularization.shared.*` + `regularization.<domain>.*`；配置文件需同步更新。

## 4. sample（非训练阶段，fit→repair 之间）

`sample_template.yaml` 只含 `sample` 块；它不调用训练器、不反传：

| 路径 | 含义 |
|---|---|
| `sample.seed` | 颜色 k-means 与采样的随机种子 |
| `sample.visibility_frames` | 统计可见性用的训练帧数；`null`=全部帧 |
| `sample.color_modes` | 观测颜色聚类数；最暗簇 = hair-like，其余 = skin |
| `sample.uv_neighbors` | 未观测 texel 在同一语义组内做 UV 投票的邻居数 |
| `sample.min_opacity` | 参与统计的观测高斯最低不透明度（0=不过滤） |

阶段先标出 fit 前向可见的头部高斯，并按颜色把观测高斯分到 hair-like/skin 两类；
未观测头部 texel 用**语义组先验 + 组内 UV 最近邻**选择类别（语义分区来自
`data/flame_regions.py` + 官方 `FLAME_masks.pkl`，见 [`docs/DATA.md`](DATA.md)）：
每组已观测样本的 hair/skin 计数作为类别先验，组内 UV 邻居作为局部证据，
避免后脑因为 UV 贴着皮肤边缘而被整体判成皮肤。某组当前没有观测样本时才回退
全局 kNN，回退行数写入
`analysis.json` 的 `semantic_regions.global_fallback_queries`。
然后从该类的经验分布采样 base 颜色、不透明度、尺度、旋转、位移
（形变基暂不采样）。
产物写入 `models/model_sample.ply` 和
`stages/<NN>-sample/{analysis.json,sample.npz}`；`repair` 若看到 sample 会自动
从它起步。

## 5. repair 额外

repair 模板额外有 `training.densify`（默认 `enabled: false`）与
`supervision.repair` 的完整生成/混采 block：
`schedule`、`per_batch`、`alpha_weight`、`final_weight`、`version`、
`auto_quantile`、`max_invented_px` 等。`supervision.repair.schedule` 在 fit 里也有
（默认 `none`），所以阶段模板始终自足。
