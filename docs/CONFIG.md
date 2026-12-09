# 配置

取值顺序：**命令行 > `configs/local.yaml` > 仓库配置 > 代码兜底**。
`configs/local.yaml` 只放机器相关项（路径、SyncFix、设备、端口），不入库。

配置文件按职责分层：

| 文件 | 内容 |
|---|---|
| `configs/system.yaml` | 路径、设备、GUI/tracking 地址 |
| `configs/render.yaml` | 渲染默认值、模型结构 |
| `configs/models.yaml` | 模型家族：拓扑、默认 mask、扩展能力 |
| `configs/train.yaml` | 所有家族共用的训练参数 |
| `configs/train_<family>.yaml` | 家族特有参数与默认 work/config |

## 1. models.yaml

每个家族：

```yaml
families:
  avatar:
    kind: head          # head | unified
    mask: surface       # full | surface
    torso: none         # none | static | free
    hair: none          # none | optional
    head: null          # unified 的默认头层
```

| 家族 | kind | mask | torso | hair | head |
|---|---|---|---|---|---|
| rgb | head | full | none | none | — |
| base | head | surface | none | none | — |
| avatar | head | surface | none | none | — |
| unified | unified | full | static | optional | avatar |
| growth | unified | full | free | none | avatar |

`mask` 是架构默认，不是实验参数。命令行 `--mask` 只用于临时对照；统一模型
不接受 `surface`。

## 2. train.yaml（共用）

`train.pipeline`：

| 键 | 含义 | 怎么调 |
|---|---|---|
| `enabled` | 总开关；false 时入口报错 | 保持 true |
| `iterations` | 最大步数 | 从零训纯头用默认；统一模型在配方里覆盖 |
| `batch_size` | 批大小 | 显存不足时降低 |
| `blend_start` | 第几步启用形变基 | 默认 0；只拟合静态外观时设大 |
| `scene_extent` | 位置学习率尺度 | 头部约 0.2 m 时保持 1 |
| `test_ratio` | 末尾留出比例 | 所有入口共用，改了就不可跨版本比 |
| `mask_weight` | 背景损失权重 | 纯头 surface 下实际为 0；full 时保持 1 |
| `mask.dilate` | surface 外扩像素 | 给发梢/颈部留余量；太大会吃进衣服 |
| `mask.outside_alpha` | surface 外 alpha 压 0 的权重 | 有漂浮/尖刺时调高，通常 0.05–0.2 |
| `ssim_weight` | SSIM 权重（相对 L1） | 0.05–0.15；过高会糊 |
| `lpips_weight` | LPIPS 权重（相对 L1） | 默认 0；后训练再开 0.01–0.03 |
| `lpips_from` | 第几步开始 LPIPS | 后训练用；从零训保持较大 |
| `eval_every` | 验证间隔 | 影响早停粒度/耗时 |
| `patience` | 连续多少次验证无提升就停 | 默认 2 |
| `min_delta` | 视为提升的最小 dB | 默认 0.05 |
| `save_every` | 定期存档间隔 | 只影响 output/train |
| `prefetch_workers` | 取数线程 | PNG 解码瓶颈时调高 |
| `max_frames` | 只取前 N 帧 | 调试用；null=全部 |

### 公共项一致性（2026-12-09）

各 family 共用 `configs/train.yaml`；配方只覆盖真正 family-specific 的项。
当前公共值：

| 键 | 值 | 说明 |
|---|---:|---|
| `batch_size` | 8 | 所有入口一致；6 GB 显存 OOM 时统一降 |
| `eval_every` | 500 | 所有入口一致 |
| `eval_frames` | 240 | 验证抽样一致 |
| `prefetch_workers` | 4 | 所有入口一致 |
| `test_ratio` | 0.3 | 留出集口径一致 |
| `patience` | 2 | 早停一致 |
| `scene_extent` | 1.0 | 尺度一致 |

`iterations` 是 family-specific：纯头 20,000；growth 3,000；unified 5,000
（续训）。`ssim_weight/lpips_weight` 也按 family 语义保留差异，不做强行统一。

`train.pipeline.selection`：`ssim/lpips/perceptual_frames` 控制组合分。
组合分 = `PSNR + ssim·SSIM + lpips·(1−LPIPS)`；权重全 0 时退化为 PSNR。
`perceptual_frames=0` 时验证不计算 SSIM/LPIPS（也跳过 LPIPS 模型加载）。

`train.pipeline.geometry`：UV 邻域几何正则，默认关闭。base 配方启用：

| 键 | 作用 |
|---|---|
| `enabled` | 总开关 |
| `neighbors` | UV 邻接数 |
| `skin_offset_mm` | 只正则离 FLAME 表面近的高斯 |
| `offset_smooth` | 切空间 offset 的邻域平滑 |
| `uv_diffuse` | 未观测 texel 的颜色扩散强度 |
| `uv_diffuse_every/steps/start` | 扩散节奏 |
| `uv_diffuse_residual` | 同时扩散 pose 颜色残差 |
| `visibility_frames` | 可见性统计帧数 |

unified 通过 `unified.mechanisms.geometry_reg=true` 复用此块，但 `rows` 只取
静态段 O；它是几何先验实验，不替代精确静态冻结。

`configs/torso.yaml` 的 `torso.fit` 是躯干形状拟合参数（帧数、轮廓取法、
宽度/深度夹紧、环间平滑）；默认关闭，只影响可选的 `init_torso --fit`，不进入训练循环。
键：`enabled/frames/min_frames/min_pixels/band_px/smooth/mode/asymmetric/
centerline/blend_rings/blend_shape_rings/min_scale/max_scale/depth_scale_min/
depth_scale_max/max_offset_px`。

`configs/torso.yaml` 的 `torso.use_template/use_profile/template` 决定躯干形状来源：
默认用 `configs/torso_template.npz` 的旧 20 环轮廓按当前颈环 Kabsch 对齐；
`torso_profile.yaml` 是纯参数化的椭圆后备。`drop/shoulder_at/depth_front/
depth_back/transition_rings` 只在没有模板/profile 时生效。

`configs/torso.yaml` 的 `torso.align` 是逐帧对齐实验：`enabled/reference_frame/
min_area/smooth/max_scale_delta/max_shift_px`。开启后生成 `torso_pose.npz`，
由 `StaticLayer` 按帧应用；首版默认关闭。

`train.pipeline.novel_view`：新视角 spill。`every` 频率、`spill_weight` 权重、
`spill_margin` 表面外余量、`alpha_min/max` 只罚半透明带；`hole_weight` 默认 0。

## 3. 配方

### rgb / base / avatar

| 键 | 作用 |
|---|---|
| `family` | 家族名 |
| `model_config` | 结构模板 |
| `xyz_lr` | null=默认；avatar 用低 lr |
| `ssim_weight/lpips_weight/lpips_from` | 损失覆盖 |
| `spill_weight/alpha_weight` | 新视角/alpha |
| `repair_schedule/repair_per_batch/repair_alpha_weight/repair_final_weight` | 修复图混采（avatar） |
| `merge_tex` | 合并后的 UV 容量（avatar） |
| `densify` | 残差加密（avatar；默认不启用，`--densify` 打开） |
| `repair` | 修复图生成参数（avatar） |

`avatar.repair` 由 `make_repairs.py` 读取：

| 键 | 作用 |
|---|---|
| `version` | 算法版本；变了就使旧修复图失效 |
| `base_expression_weight` | 选基帧时表情中性权重 |
| `auto_quantile/auto_extrapolate/step/yaw_only` | 目标角度范围 |
| `view_bg/refs_auto/ref_size` | 渲染背景与参考图 |
| `max_hole_px/max_invented_px/invented_dilate` | 破洞/幻觉过滤 |
| `min_coverage` | 渲染覆盖率下限 |
| `mask/key_threshold/inpaint/max_head_black` | 抠图 |
| `syncfix_batch/sharpen` | SyncFix 推理 |

### unified

初始头层取 `configs/models.yaml` 的 `unified.head`（avatar）；命令行 `--head-work` 可覆盖。

| 键 | 作用 |
|---|---|
| `torso_work` | 躯干 work；空=按当前 work 生成 `<work>_torso`；显式指定则使用成品 |
| `torso_rings` | 保留躯干圈数；0=完整上半身（默认） |
| `torso_tex` | 躯干 UV 边长；默认 256² |
| `torso_fit` | 是否用多帧轮廓重新拟合顶部各环；默认 false（使用 `torso_template.npz`） |
| `torso.weld` | 是否把躯干顶环焊到 FLAME 边界环；默认 false（见 `docs/ISSUES.md`） |
| `torso.skin_band_rings` | 顶部蒙皮带圈数；默认 4，顶部 4 环按权重跟随当帧 FLAME 颈环 |
| `render_test --head-turn` | 渲染过程：头/颈按 neck LBS 转 0/30/60/90，躯干静止；不加时 showcase 仍是相机绕转（看 3D） |
| `torso.transition_rings` | 造模板时颈环到水平管的过渡环数；默认 0，肩部不被收窄 |
| `tex_size` | 合并后 UV 容量；默认 384（头 512² + 躯干 256²） |
| `init_suffix` | 合并产物后缀 |
| `iterations` | 续训步数 |
| `free_static_geometry` | 躯干几何是否可动；默认 false（每步写回快照的精确冻结） |
| `lr_scale` | 整体学习率缩放 |
| `densify.*` | 当前关闭；E1 用来隔离静态 O 的几何问题；E2 OutsideDensify 验证后再开 |
| `unified.head_freeze` | E1：整块冻结 avatar 头 |
| `unified.loss_domain` | full / inside / outside；E1 用 outside |
| `unified.ownership` | 是否用渲染导出归属 |
| `unified.ownership_scale` | 归属图分辨率比例 |
| `unified.region_coefs` | 头/颈带/躯干损失系数 |
| `unified.alpha_weight` | alpha 监督权重 |
| `unified.offset_cap_mm` | 切空间偏移上限 |
| `unified.mechanisms.*` | 显式机制：l1/alpha 开；ssim/lpips/novel_view/repairs/surface_mask/region_masks/head_turn 关；geometry_reg 是实验开关，开启时只对 O |
| `unified.torso_loss.*` | 实验：O-only 渲一张图，在 outside 域内加 L1/SSIM；默认 enabled=false |
| 统一模型选模 | 组合分 | SSIM/LPIPS 只用于选 checkpoint，不进入训练损失 |
| `unified.hair` | hair 接口；当前 enabled=false |

### growth

`iterations` 在配方顶层；`growth` 块只影响躯干出生：
`ring_step_mm/ring_spacing_mm/ring_margin_mm/max_rings/birth_opacity/anchor_mm/
alpha_weight/ref_frames`。训练固定读取 `datasets/<对象>/region_masks.npz`，
缺失时入口报错。

## 4. 区域掩码与区域损失

`region_masks.npz` 由 `scripts/build_dataset.py` 在建数据集时自动生成
（参数在 `configs/dataset.yaml` 的 `dataset.regions`），用于：

- `growth` 训练的区域 L1（数据侧，按图像行）；
- `unified` 不读它，区域归一化用渲染导出的 ownership；
- 评测的区域指标只读它。

权重与接缝宽度使用代码默认（head/collar/torso = 1.0/0.8/0.6，band 20 px），
没有单独的 YAML。`train.py --regions` 仍可用于纯头层实验。

## 5. system.yaml / render.yaml

`system.yaml`：`paths.*`、`tracking.*`、`runtime.device`、`app.*`。
`render.yaml`：背景、缩放、推流、批大小、模型结构 `model.network.*`。
模型结构必须与 `.ply` 内嵌的 `gaussian_config` 一致；加载时会校验。

## 6. 环境变量

| 变量 | 覆盖 |
|---|---|
| `LIVE3DGS_DATA_ROOT/OUTPUT_DIR/MODELS_DIR` | `paths.*` |
| `LIVE3DGS_FLAME_DIR` | `paths.flame_dir` |
| `LIVE3DGS_SYNCFIX_REPO/_PYTHON/_MODEL` | `syncfix.*` |
| `LIVE3DGS_SUBJECT/WORK_NAME` | 当前对象/版本 |
| `LIVE3DGS_DEVICE` | `runtime.device` |
| `LIVE3DGS_HOST/PORT` | `app.*` |

`python scripts/show_config.py --sources` 查看实际加载与生效值。
