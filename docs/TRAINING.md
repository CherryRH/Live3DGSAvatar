# training

`src/live3dgsavatar/training/` 是训练循环与参数计划。三个入口共用同一套
步数上限（20k）、早停规则（每 500 步验证、patience 4、min_delta 0.05）和
模型选择指标（组合分 `PSNR + 50·SSIM + 50·(1−LPIPS)`）：

| 入口 | 用途 |
|---|---|
| `train_rgb.sh` | RGBAvatar 风格参照（各向同性球、L1+SSIM、无 spill/alpha/修复图） |
| `train_base.sh` / `scripts/train.py` | 基础训练（单段，从 FLAME 初始化） |
| `train_avatar.sh` | 单阶段头像重建（UV 初始化 → 统一集合），可选挂加密 |
| `train_unified.sh` | 统一模型（一个高斯集：头 + 上半身）：合并纯头 + 躯干层 → 续训，见 `docs/UNIFIED.md` |

数值默认值只在 `configs/train.yaml`（与 `configs/model.yaml`）里，本文件不重复
列数字；`python scripts/show_config.py --shell-avatar` 会打印训练脚本实际用的值。

## 0. 参数解析（`pipeline/`）

`scripts/train.py` 只是薄壳：命令行、环境变量、YAML、兜底的优先级解析全部在
`live3dgsavatar/pipeline/settings.py`，产出不可变的 `TrainSettings`。
`--recipe <name>` 会在解析前合并 `configs/train_<name>.yaml`；`train_base.sh`
只传这个选择器，不重复写任何具体参数。
脚本里**不再出现** `args.X if args.X is not None else cfg.get(...)` 这种副本，
默认值只在 `configs/*.yaml` 与本文件注释里各出现一次。

`pipeline/` 其余部分：

| 文件 | 职责 |
|---|---|
| `settings.py` | 参数唯一落点，产出不可变 `TrainSettings` |
| `sources.py` | 真实帧 + 修复帧混批（`MixedHardSource`），可离线测退火曲线 |
| `render.py` | `render_fn` 与表面 mask 缓存；阶段分支与损失挂载只在这里 |
| `evaluate.py` | 验证指标（PSNR/SSIM/LPIPS/组合分），纯推理路径 |
| `args.py` | 命令行开关的唯一实现（分层入口与统一模型入口共用） |
| `checkpoints.py` | 定期存档 / 验证早停 / 墙钟统计的装配 |
| `promote.py` | 摘要打印、`report.json` 字段、装入 `models/` |

`scripts/train.py` 现在只负责把上下文备齐、跑 `Trainer`、落盘与装入模型目录。
统一模型（`train_unified.sh` → `scripts/train_unified.py`）走同一批库，编排放在
`src/live3dgsavatar/unified/`；共享层（`core/data/training/pipeline`）**不得**
反向依赖它。

## 1. Trainer

`Trainer` 只负责循环、计时、日志和 hook，不关心具体任务：

```python
Trainer(
    source=...,          # 任意 iter_batches(batch_size)
    plan=ParameterPlan,
    objective=Objective,
    render_fn=...,       # (mesh, blend_weight, batch, iteration) -> RenderOutput
    params=...,
    iterations=...,
    batch_size=...,
    blend_start=...,
    hooks=[...],
)
report = trainer.run()
```

- `Hook.on_start/on_step/on_end`；
- `ValidationHook` 每隔 `every` 步评估；`start_after` 之前不累积"无提升"；
  base 阶段的指标是**组合分** `PSNR + 50·SSIM + 50·(1−LPIPS)`（SSIM/LPIPS 在
  240 帧抽样上算）；遗留的 `--stage hard_surface` 用 `psnr_surface`；
  指标只认**落盘那一刻**的分数（`best_metric` + `best_saved`），不再用历史最大值；
- `TrainReport.iterations` 是**实际执行**的步数（早停不会多算一步）；
- 训练不依赖 `data/` 或 `app/`，输入是 batch 协议。

## 2. 前向：唯一入口

训练、验证、评测都走 `training/forward.py`：

```python
opts = ForwardOptions(build_graph=True, frontface=True, clamp_max_scale=0.002)
res  = forward_avatar(avatar, rasterizer, mesh, weight, camera, bg,
                      options=opts, target_image=...)
```

`ForwardOptions` 表达"要不要构图、要不要剔背面、要不要裁尺度"。**验证必须用和
训练同一份 options** —— 否则早停选出来的模型不是训练时的那个。

## 3. 损失

| 函数 | 作用 |
|---|---|
| `masked_l1` / `weighted_l1` | 前景/像素加权 L1 |
| `masked_mse` | 前景 MSE |
| `local_ssim_loss` | 局部 SSIM 损失 |
| `alpha_hole_loss` | 新视角孔洞惩罚 |
| `surface_spill_loss` | 表面外扩半透明外溢惩罚 |
| `masked_psnr` | 训练期监控 |

`objectives.Objective` 把 L1/SSIM/LPIPS 与 mask 权重组合成单次前向损失。
LPIPS 可延迟开启；`ssim_weight` / `lpips_weight` 相对 L1。

### 3.1 通用几何正则（当前 base 启用）

`training/geometry_reg.py` 是通用 UV 邻域正则，默认全关；当前只在
`configs/train_base.yaml` 里启用：

| 项 | base 值 | 作用 |
|---|---:|---|
| `skin_offset_mm` + `offset_smooth` | `12` / `1e-4` | 只对 FLAME 表面附近的 offset 做 UV 平滑 |
| `uv_diffuse` | `1.0` | 已观测边界的颜色扩散到未观测 texel；含 `color_b`，只更新与已观测集连通的未观测分量 |
| `visibility_frames` | `96` | 可见性统计帧数 |
| `color_sigma/color_smooth/unseen_color/normal_smooth/scale_smooth/basis_*/normal_align/scale_soft/basis_l2` | `0` | 保留的通用项，base 暂不启用 |

`train_base.sh` 只传 `--recipe base`，参数全部来自 `configs/train_base.yaml`；
`uv_diffuse` 在渲染前原地更新，不进入 autograd，训练结束打印扩散次数与更新 texel 数。

## 4. 参数计划

`ParameterPlan` 为每个参数组配置"初始/最终学习率、延迟启动步、是否启用"：

- `rgba_avatar_defaults(scene_extent)`：基础训练默认；
- `appearance_only(...)`：只更新颜色/不透明度；
- `scaled(factor)`：整体缩放。

`schedule.py` 提供 `expon_lr`、`blend_active`、`EarlyStopping`。

## 6. 基础训练

```bash
bash train_base.sh --subject <对象> --work-name <版本>
```

base = rgb + `nv_spill 0.05` + `alpha 0.2` + 上面的 UV 正则；rgb 仍是不带
spill/alpha/UV 的参照。`train_base.sh` 只传 `--recipe base`，具体值全部来自
`configs/train_base.yaml`。

1. `load_scene` + `ManifestSource` 取训练/留出帧（留出集统一为末尾 30%）；
2. `ParameterPlan.rgba_avatar_defaults` + `Objective`；
3. `Trainer` 训练，每 `eval_every` 步验证；
4. `ValidationHook` 按指标早停并保存 `model_best.ply`，结束时装入
   `models/<对象>/<版本>/`。

## 7. 单阶段头像重建（`train_avatar.sh`）

一次训练完成外观/形变拟合，加密是**可开关的挂载项**（默认关）。只读
`configs/train.yaml` 的 `train.pipeline.avatar`：

1. **初始化**：`scripts/init_uv.py` 用 `configs/model.yaml` 的**盘状**高斯
   （2.2 mm 切向 / 0.4 mm 法向）生成 UV 绑定；`scripts/merge_layers.py` 合并成
   tex 512 的统一集合。盘状高斯配套**较低 xyz lr（2e-4）**：8e-4 的步长与圆片
   尺寸同量级，容易来回滑出表面。
2. **训练**（`--stage base`）：真实帧 + 修复图按 `--repair-per-batch` 混批；
   `repair_schedule: ratio` 时按**训练步数预算**退火——前 50% 步用 2 张/批，
   之后 1 张/批（`t = 已执行批数 / 步数上限`，与早停无关）；
   修复帧 alpha 权重 `repair_alpha_weight` 默认 1.0（目标=几何有效区）；
   LPIPS 默认**不**进损失，需要时加 `--lpips`
   （用于单独的 `avatar_lpips` 对照）；
   L1 + SSIM +（默认）第 `lpips_from` 步起的 LPIPS；`nv_spill` 抑制轮廓外
   半透明薄雾，`alpha` 在 mask 内回归 1、mask 外回归 0（修复帧的目标是
   `surface ∩ base 渲染 alpha`，见 §8.7）。
3. **加密（可选）**：`--densify` 打开残差驱动 split/prune（每 `every` 步，
   每次最多 `count` 个），默认关。

`alpha` 0.2 与 `nv_spill` 0.05 是**轮廓干净度**的主要来源：前者让 alpha 在
mask 内贴近 1、mask 外贴近 0，后者把 FLAME 表面外的半透明薄雾压掉；对应指标 `quality.haze`
（定义见 `EVALUATION.md`）。

遗留的 `--stage hard_surface`（含 `training/geometry.py` 的几何项）保留为可选
工具，主流程与三个入口都不再使用，`configs/train.yaml` 里也没有它的配置键
（走代码默认值）。

```bash
bash train_avatar.sh --subject <对象>            # 默认不加密
bash train_avatar.sh --subject <对象> --densify  # 挂上加密
bash train_avatar.sh --subject <对象> --no-lpips # 快速实验
bash train_avatar.sh --subject <对象> --base base_uv  # 指定修复图来源模型
```

依赖：修复图由 **base** 模型生成（缺省自动生成）；缺 `surface_masks.npz`
时脚本会自动跑 `scripts/cache_surface_masks.py`。

## 8. 修复图（`scripts/make_repairs.py`）

`train_avatar.sh` 需要 `datasets/<对象>/repair/repairs/`。修复图默认来自
`models/<对象>/base`，可用 `--base <版本>` 改用同对象的其它模型。修复图由 **base 模型
按目标头姿渲染 → SyncFix 修复 → 背景色键控抠图** 生成，只生成一次、训练时按
batch 比例混入。基帧 `auto` 取训练段里**头姿正、表情中性**的帧
（`|yaw| + |pitch|` + `base_expression_weight × 表情强度`），不能只看
yaw：user1 的 00845 帧 yaw=0 但 pitch=-23.8°，整批修复图都会带仰头。基帧规则
或数据集变化后，`train_avatar.sh` 会按 manifest 的 `base_frame` 自动重生成；
manifest 还记录 base 模型的 `mtime/size`，**重训 base 后旧修复图也会自动作废**：

```bash
# 角度与所有调参项都来自 configs/train.yaml 的 train.pipeline.repair
python scripts/make_repairs.py --subject <对象> --work-name base \
    --auto \
    --out output/repair/<对象> --out-dir datasets/<对象>/repair/repairs \
    --repair-root datasets/<对象>/repair
```

参考图**至少 3 张**：基帧（中心/身份）+ 左右各一张接近 ±20° 的真实帧；
`repair.refs_auto` 更大时继续按 ±35°/±50° 往两边加，`ref_size` 会自动跟随，
保证 SyncFix 不会只吃一张正面参考。

`--repair-root` 会一并写出 `views/ refs/ masks/ repairs/ manifest.json`。

**默认 `repair.mask: key`（轻量背景色键控）**：修复图渲染在已知灰底上，
用"与背景色的最大通道差"得到 alpha，再填洞、只保留最大连通域、边界像素用
最近内部颜色替换。**不再做 10px 边缘带和 `edge_shrink` 内缩**——这两项
是针对特定 SyncFix 版本的经验技巧，换对象/换模型容易削掉发丝或颈部。
`none`/`surface`（alpha = `surface ∩ base 渲染 alpha`）和 `birefnet`/`auto`
保留作对照。

**破洞即封顶（保守策略）**：修复按"从正脸往外"的角度顺序分批。`mask: key`
时每批做完 matting 后，在 FLAME 可见头部区（`y<0.6H`）找"最大的一块没被
mask 覆盖"的连通域；超过 `repair.max_hole_px`（config，默认 3000 px）就判定为破洞，
该角度及更远角度全部丢弃，不再修复。另一条同样机制的判据是
`repair.max_invented_px`（config，默认 1000）：修复图在**渲染轮廓之外**凭空造出的
像素数（SyncFix 幻觉，如 biden +70 起的"第二只耳朵"）。用"最大连通块"而不是比例：比例会被大片正常区域稀释，
成片的缺口（比如头顶那一块）才是真正要拦的。`repair.max_head_black`
（默认 0=关）只作为可选的兜底：黑发对象的黑发会把"头部表面内纯黑像素"
比例顶到 15% 以上，开了会把整侧正常修复图误判成黑洞，不建议默认开。
SyncFix 路径从 `configs/local.yaml` 或 `--syncfix-*` 参数给。

## 8.5 区域化训练（`--regions`）

带肩数据用 `scripts/make_region_masks.py` 生成 `region_masks.npz` 后加 `--regions`。
损失变成"头 / 颈带 / 躯干各自归一化再加权"（`Objective.region_l1`），
避免衣服面积把头部梯度稀释。参数在 `configs/regions.yaml`，开关只有
`--regions/--no-regions/--region-masks/--region-band-px` 四个。

区域权重逐像素互补，训练与合成用同一份，不再需要额外的颈线 mask。
详见 `docs/REGIONS.md`。

## 8.6 分层训练（`--layer`）

`--layer all|head` 是**纯头层的两种口径**：`all`（默认）是单模型，
`head` 额外启用 RDF 头转驱动，并把区域损失/alpha 收在本层（`(1, 0.5, 0)`）。
本入口不再训练独立躯干层 —— 头与上半身合一走 `scripts/train_unified.py`
（见 `docs/UNIFIED.md`）。

历史产物（`models/<对象>/torso_regions`）与合并工具保留，用于复现分层对照：

```bash
python scripts/merge_avatar_layers.py --subject <对象> \
    --head-work <头层> --torso-work <躯干层>
# → models/<对象>/layered/：复合拓扑（FLAME + 静态躯干），一次渲染两层
```

合并模型与 `eval_layered.py` 的合成结果同量级（同一批帧上略高），但只有一个
模型、一次光栅化，层间遮挡由深度排序决定。`load_scene` 看到
`<work>/static_mesh.npz` 会自动拼拓扑，所有入口无需改动。

合成评测见 `scripts/eval_layered.py`，细节见 `docs/REGIONS.md` §3.5–3.6。

## 8.7 mask 规范（损失 / 验证 / 评测同一把尺子）

单阶段与纯头训练**默认只对 FLAME 网格投影范围内**负责：每帧的支撑面
（`surface_masks.npz`，外扩 `--mask-dilate`，默认 12 px）与前景相交后当作
损失 mask，`mask_weight` 归零 —— 网格外的像素（衣服、背景）不参与光度损失。
外扩 12 px 的实测（user1）：覆盖头区前景 99.9%，只覆盖全部前景 64.5%，
头发留住、衣服排除。

### 数据侧：生成一次

```bash
python scripts/make_masks.py --data-dir datasets/user1        # surface + 清单
python scripts/make_masks.py --data-dir datasets/user1 --regions --force
```

| 文件 | 内容 | 谁用 |
|---|---|---|
| `surface_masks.npz` | 每帧 FLAME 可见表面（`%05d`，**未外扩**） | `kind=surface` 的底 |
| `region_masks.npz` | 头 / 颈带 / 躯干行权重 | 分区损失、分区指标（`docs/REGIONS.md`） |
| `repair/masks/*.png` | 修复图 alpha | 修复图监督（`scripts/make_repairs.py`） |

外扩半径是**模型侧策略**（不是数据），所以底图只存一份；训练缺文件时会自动补齐。

### 模型侧：解析一次、随模型走

`configs/train.yaml` 的 `train.pipeline.mask` 定义默认口径（`kind: surface`、
`dilate: 12`、`outside_alpha: 0.1`），命令行 `--mask full|surface` /
`--mask-dilate` / `--mask-out` 可临时覆盖（旧名 `--territory` 同义）。
解析出的 `MaskSpec` 写进 `models/<对象>/<版本>/mask.json`，**验证、
`eval_work.py`、`render_test.py` 都读这一份**，不再各写一套默认值。

`outside_alpha` 是额外保险：mask 决定"哪里和 GT 比"，不决定"哪里可以画"。
mask 一开，`mask_weight` 归零，所以 alpha 必须承担"网格外压透明"的职责。
现在的做法是：

- 真实帧 alpha 目标 = `loss_mask`（mask 内=1、外=0）；
- 修复帧 alpha 目标 = 它自己的 `loss_mask` = `surface ∩ 修复图 alpha`
  （`key` 模式下是 matte；`none` 模式下是 `surface ∩ base 渲染 alpha`），
  只算修复图真有内容的地方，排除灰底/未补到的颈部；
- `outside_alpha` 0.1 对所有样本生效；目标和 loss_mask 同域，所以不会打架。

实测（biden，从同一个收敛模型再训 300 步，真实帧口径）：

| 配置 | 网格外高斯占比 | 它们的 opacity 中位 | 它们的偏移中位 |
|---|---:|---:|---:|
| `outside_alpha 0` | 4.0% | 0.95（看得见） | 28.9 mm（越飘越远） |
| `outside_alpha 0.1` | 1.3% | 0.001（等于消失） | 21.0 mm |

没有 mask 的时候背景也在损失里（`mask_weight=1`），黑底 L1 和 alpha 会把
每一个飘出去的高斯按回 0。开 mask 后颜色损失不再覆盖网格外，所以
"alpha 目标与 mask 同域 + 真实帧 outside_alpha"是必须成套的。

```bash
# 换口径只是实验参数，不用改代码
bash train_base.sh --subject user1 -- --mask full
python scripts/eval_work.py --subject user1 --work base --mask full
```

### 指标口径

验证、`eval_work.py`、`render_test.py` 的 PSNR / SSIM / LPIPS 都在
`mask.json` 那套 mask 内算（LPIPS 先把 mask 外置 0）。同一份 base，全图
口径 11.5 dB、mask 内 25.6 dB —— 差的不是模型，是"没画的地方也算分了"。

复合拓扑（统一模型、生长路线）不接受 `surface` 并继续吃衣服监督：
它们的躯干本来就在网格外，裁掉就学不到东西。

## 9. 视角语义：按拓扑决定（头转 / 整体旋转）

yaw/pitch 在同一个渲染入口里有两种解释，判据只有**拓扑**，实现只有一处
（`tracking/view_turn.py`），GUI / `render_test` / 新视角监督共用：

| 拓扑 | 语义 | 为什么 |
|---|---|---|
| 纯头（FLAME + 牙齿） | **头转**：相机不动，顶点绕颈关节转 | 数据集的"大角度"就是头转、肩胸不动；绕头心转相机会把胸口一起转走，与 GT 差约 12 dB |
| 复合拓扑（FLAME + 静态躯干） | **整体旋转**：相机绕整模型中心转 | 躯干是静态几何，只转头会把它留在原地 —— 看到的是"头在肩上扭"，不是模型侧面 |
| 生长模型（躯干是自由高斯，没有静态子网格） | **整体旋转**（同上） | 判据是"模型有没有身体"：载入后 `view_turn.mark_body` 看 `num_detached > 0` 置 `scene.body_rotation` |

头转的实现（`tracking/pose_drive.py`）：

```
v' = D·(v - J) + J
```

- `J` 是颈关节（有 RDF 时由 `identity` 算，缺 RDF 时用过渡带质心）；
- `D` 是相对当前头姿的增量旋转。

整张网格（颈根、牙齿、头发）一起绕颈根转，与 RDF 的 `global` 整头语义一致；
**不做**按 `1-root` 权重的颈椎蒙皮。`turn(idx, 0)` 与数据集网格**逐位一致**
（`tests/unit/test_pose_drive.py`）。

整体旋转的实现（`view_turn.orbit_camera`）：`orbit_w2c(w2c, center, yaw, pitch)`，
`center` 取**当前帧完整网格**的质心（复合拓扑已含静态段）—— 只绕头心转，
躯干会慢慢移出画面。`yaw=pitch=0` 恒等。

## 10. 评测

三个训练入口（`train_base/train_rgb/train_avatar`）在模型落盘后会自动调用
`eval.sh`；不需要时加 `--no-eval`。`eval.sh` 默认只写 `report.json` 与
`showcase.png`（2x5，含 ±60°），对比视频需显式 `--save-video`。

指标口径、留出集用法、报告字段见 `docs/EVALUATION.md`。
