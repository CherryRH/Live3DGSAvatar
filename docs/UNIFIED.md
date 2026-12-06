# 统一模型（unified）

目标与阶段见 `docs/MODELS.md` §3–§4。本文件只写实现与使用方式，不记录实验结果。

## 1. 拓扑

`unified` = FLAME 头 + 静态躯干，接成一套复合拓扑：

- 顶点：`[FLAME 顶点] ++ [躯干顶点]`；
- 面表 / UV 面表同步偏移；躯干顶点逐帧恒定，所以躯干天然静止；
- 高斯：头段绑 FLAME，躯干段绑静态段（`face_id >= n_flame_faces`），一次光栅化，
  层间遮挡由深度排序决定；
- 躯干段在合并时清零 `xyz_b/rotation_b/color_b`，训练时始终冻结形变基。

`train_unified.sh` 先合并头模型与躯干模型，再在复合拓扑上续训；合并产物落在
`models/<对象>/<work>_init/`，保留 `static_mesh.npz`。

## 2. 机制开关

统一模型默认只启用：full mask、L1、alpha、ownership、静态段冻结。
`geometry_reg` 与 `unified.torso_loss` 是显式实验开关，默认关闭；其余机制置
true 会直接报错，避免和 H/O 解耦实验混在一起：

| 机制 | 当前 | 原因 |
|---|---|---|
| `ssim` | off | 当前 SSIM 是整幅图，会跨 H/O 传梯度；区域 SSIM 以后再做 |
| `lpips` | off | 感知项不由 H/O 解耦实验承担 |
| `geometry_reg` | off | 开启时只对 O 做 `train.pipeline.geometry`；是几何先验实验，不替代静态冻结 |
| `novel_view` | off | 按 FLAME 表面判溢出，和无表面约束的 O 冲突 |
| `repairs` | off | unified 不混修复图 |
| `surface_mask` | off | unified 必须 full |
| `region_masks` | off | 用 ownership，不读数据侧区域权重 |
| `head_turn` | off | unified 按整体旋转 |
| 选模组合分 | 保留 | SSIM/LPIPS 只在验证时用于选 checkpoint，不进入梯度 |

## 2.1 E1：H 冻结 + O-only

E1 的配置：

```yaml
unified:
  head_freeze: true
  loss_domain: outside
```

- H 整块冻结（几何/颜色/不透明度/基）；
- O 的几何/形变基默认也**精确冻结**：每步写回 `ParamSnapshot`，不是只清梯度
  （Adam 的一步已经改过参数，动量还会继续推）；加密追加 O 行后快照按新集合重建；
- 只在 surface 外的 O 内算 L1，alpha 目标同样只在 O；
- O 在 surface 内的 alpha 被压向 0；
- 不做 densify（旧配额会重排 H/O，E1 禁用）。

## 3. 归属与损失

- **归属是静态附着**：由 `face_id` 决定，不读区域掩码；渲染导出的逐像素归属只用于
  区域损失归一化和配额，不改变图像、不禁止高斯画任何像素。
- **区域损失**：头 / 躯干各自归一化，避免衣服面积稀释头部；颈带恒 0，交界处靠
  归属概率淡出。
- **alpha 监督**：直接向 GT 前景回归，压掉漂到轮廓外的高斯。
- **视角**：统一模型按整体旋转（相机绕模型中心），不是头转；GUI / `render_test`
  / 新视角监督共用 `tracking/view_turn.py` 的判据。

E2 的 densify 使用 `OutsideDensify`：只按 O 的残差 split，H 不参与。
当前默认**关闭 densify**，先用 E1 的静态 O 隔离纹理/几何问题；验证后再开，
`tex_size` 要留出 O 的增长空间。

## 3.1 E2：OutsideDensify

E2 在 E1 基础上打开：

```yaml
tex_size: 384
densify: true
```

`OutsideDensify` 每轮只对 O 做残差 split，H 的行数不变；容量由 `tex_size`
提供，不再用旧的 H/O 配额腾挪。E2 初版没有 O prune，后续需要补。

### 3.2 躯干几何正则与单独监督（实验）

两个开关都只影响 O，不改变归属或合成：

- `unified.mechanisms.geometry_reg=true`：用 `train.pipeline.geometry` 建
  `GeometryRegularizer`，但 `rows` 限定为 `policy.mask`（静态段）。UV 邻接对
  只保留两端都在 O 的 pair；`offset_smooth/scale_smooth/normal_align/scale_soft`
  等项都只作用在 O 上。要求 `train.pipeline.geometry` 至少有一项非零。
- `unified.torso_loss.enabled=true`：单独渲一张 O-only 图（不经过 H），再在
  E1 的 outside 域内加 L1/SSIM。只允许 `head_freeze=true` +
  `loss_domain=outside`；`l1/ssim` 是独立权重，默认关。

这两项只改变优化目标，不改变静态冻结。几何正则不能代替精确冻结：它约束
邻域平滑/尺度，不保证偏移和尺度不漂；单独监督也不保证覆盖率或初始化正确。
`geometry_reg` 与 `densify` 不能同时开：O 追加行后几何正则的行掩码需要重建，
当前未实现，入口会直接拒绝。

## 4. 躯干

躯干来自 `torso_asset.npz`，但不再直接使用通用模板：`train_unified.sh` 默认
运行 `scripts/init_torso.py --fit`，先拟合一版人物躯干，再合并/续训。

- **拟合**：`data/torso_fit.py` 用多帧前景 ∩ 躯干区域，逐环估计左右半宽；
  前后深度沿用模板截面、按拟合宽度缩放，中心线固定在模板中心。参数在
  `configs/torso.yaml` 的 `torso.fit`，每环结果写进资产 meta 和 work 里的
  `torso_fit.json`。左右半宽可分别拟合（`asymmetric`），环间用 PCHIP 曲线平滑。
  后背深度必须取“中心到最靠后顶点”的正距离；旧实现误用 `min()`，会把整根
  管子压成没有后表面的薄片；
- **高度与衔接**：默认 `torso_rings: 0`，保留资产完整上半身（20 环），不按画面裁；
  颈环到水平管用 `blend_rings` 平滑过渡 y，`blend_shape_rings` 控制 x/z 进入拟合
  截面的速度，避免肩部硬折点；
  下方不可见的环仍保留，避免轻微晃动/俯仰时露出底面；具体高斯覆盖区域以后
  再做自适应，不先改环数；
- **采样**：`torso_tex: 256`（256²），`tex_size: 384` 给“头 512² + 躯干 256²”
  留合并容量；容量不够时再考虑加密/局部 UV densify；
- **焊接默认关**：`torso.weld=false`，`merge_avatar_layers.py` 只在资产显式
  声明时把顶环焊到 FLAME 顶点。FLAME 的 30 点边界环是胸口/肩线切口，不是衬衫
  领口；焊上会让顶环跟着头动、盖住头层学到的领口/V 形（见 `docs/ISSUES.md`）。
  躯干顶环保持参考帧世界坐标，领口仍由头层负责；
- **产物**：拟合/生成在 `models/<对象>/<work>_torso/`；合并写到
  `<work>_init/static_mesh.npz`、`torso_asset.npz`、`torso_fit.json`；训练收尾
  会把这些一起装进最终 work；
- **渲染**：GUI / `render_test` / `eval_work` 载入 work 的 `static_mesh.npz`，
  不需要知道拟合细节；`torso_asset.npz` 只用于复现/重新生成。

躯干默认**精确冻结**几何，只学颜色/不透明度。`free_static_geometry=true` 只作为
实验，不应作为默认（静态躯干的形状不应由损失随意推动）。

### 4.1 躯干逐帧对齐（实验）

`scripts/init_torso.py --align`（或 `torso.align.enabled=true`）会用躯干 mask 估计
相对参考帧的 2D 平移，转成以躯干中心为 pivot 的世界空间矩阵，写入
`torso_pose.npz`；`StaticLayer`/`ManifestSource`/`Scene` 在训练、验证、渲染时
按帧应用同一个变换。几何仍精确冻结，对齐只负责让规范躯干跟随人物轻微晃动。

首版只做平移（`max_scale_delta=0`），默认关闭：从 mask 中心估计的运动对头部
遮挡/领口边界敏感，收益还不稳定；需要更好的运动源（颈环/轮廓优化）再开。

精确冻结只解决“漂移”，不解决“覆盖”：固定几何上的高斯密度/尺度由初始化和
`tex_size` 决定；若仍有漏光/条纹，先补采样或做受控的 O 加密，而不是重新放开几何。

领口归属见 `docs/MODELS.md` §5。头层若包含布料高斯，合并后会出现“头层领口跟头走、
静态躯干领口不动”的冲突；这是当前阶段要解决的质量问题，不是颈部裂缝。

### 4.3 SMPL-X 躯干（实验）

`scripts/build_smplx_torso.py` 用 SMPL-X 的躯干区域（pelvis/spine/chest/neck
权重，排除头/腿/手臂主导顶点）在多个水平高度取 x/z 范围，生成 30 边竖直管；
环 0 仍焊到 FLAME 颈环。SMPL-X rest template 只提供形状先验，**不是**按人物
拟合的 body shape：默认 neutral/female 的肩宽/胸廓与 user1 衣服不一定匹配，
必须先拟合 betas/pose 或至少按躯干轮廓校正，否则训练会明显变差。

### 4.2 竖直管、颈环焊接与骨骼（实验，默认关）

竖直管和焊接保留为实验开关，默认路径是“模板截面 + 每环轮廓拟合 + 静态顶环”：

1. 由 FLAME 颈环中心确定竖直管（环平面水平、z 不随高度漂移）；
2. 前 `transition_rings` 环从 FLAME 颈环的倾斜/不规则形状平滑过渡到水平管；
   生成模板时默认 `transition_rings=0`，肩部不被过渡收窄；
3. `StaticLayer.weld_count/weld_indices` 支持把顶环焊到 FLAME 顶点，但
   `torso.weld=false` 时**不焊**；焊接只改拓扑，不改变 H/O 的 `face_id` 归属；
4. `torso_rig.npz` 保存 `spine → chest → neck` 三关节和逐顶点权重，供后续
   "躯干跟随身体、颈部跟随头"的实验使用；当前渲染不消费。

实测焊接会让躯干顶环跟着 FLAME 胸口切口移动，抢掉头层已经学好的领口；
竖直管 + 固定顶环的静态版本在 front 指标上不差、领口更干净。固定管仍然不能
替代完整身体姿态模型；若需要大幅身体运动，下一步应转 SMPL-X 并拟合
betas/pose，而不是继续加手写环。


## 5. 头发（预留）

`configs/train_unified.yaml` 的 `unified.hair` 只声明接口：

```yaml
hair:
  enabled: false
  mode: rigid
```

`enabled=true` 会被拒绝。实现需要：

1. head-rigid 绑定：世界位置由头姿变换驱动，但不吃表情基；
2. 独立的容量/初始化，不能占用 FLAME 的 UV texel；
3. 头姿之外的新视角监督或修复图监督（否则轮廓外没有观测）。

## 6. E0 诊断

不训练，只测当前 unified 的 H/O 归属：

```bash
python scripts/eval_unified_e0.py --subject user1 --work unified_avatar6 --frames 100
```

输出 `output/diag/e0/<work>/e0.json`：

- `psnr_full_S` / `psnr_full_O`：完整模型在 surface 内/外的质量；
- `psnr_H_S` / `psnr_O_O`：H-only 在 S、O-only 在 O 的质量；
- `alpha_H_out` / `alpha_O_in`：越界 alpha；
- `solid_H_out` / `solid_O_in`：越界实心比例；
- `overlap`：H/O alpha 重叠。

这些指标用于判断 H/O 是否真的互补；不进入训练损失。

## 7. 参数与入口

- 家族定义：`configs/models.yaml`（mask、拓扑、扩展）；
- 统一模型配方：`configs/train_unified.yaml`（躯干来源、步数、加密、策略）；
- 头层默认：`configs/models.yaml` 的 `unified.head`（avatar）；
- 通用参数：`configs/train.yaml`；
- 入口：`bash train_unified.sh --subject <对象>`；
- 评测：`eval_work.py` 会读模型目录的 `mask.json`；统一模型写 `full`。

`regions` 的区域损失是实验路径；统一模型默认用渲染导出的 ownership，不读
`region_masks.npz`。区域掩码仍可用于评测的区域指标。
