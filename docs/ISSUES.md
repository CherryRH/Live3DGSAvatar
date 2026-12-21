# 问题与决策记录

**这份文件只记"还没解决/需要拍板"的事。** 历史问题已整体归档到
[`experiments/docs/ISSUES_ARCHIVE.md`](../experiments/docs/ISSUES_ARCHIVE.md)。

## 写法（照这个来，别自由发挥）

每条一个二级标题，格式固定：

```md
## I-<日期>-<短名>  <一句话状态：待定 | 进行中 | 已解决>

- **现象**：一句话说清观察到的事实（带命令/数字）。
- **判断**：为什么会这样（不超过三句）。
- **选项**：A/B…（各一句的代价）。
- **结论**：选哪个；没定就写"待定 + 需要谁拍板"。
```

规则：

- 只记**可验证的事实**与**待做的决定**；过程日志、聊天式描述不写进来。
- 解决后不删条目，改成"已解决"并补一行结论（决策要能追溯）。
- 与代码强相关的细节写进 `docs/*.md` 对应章节，这里只留链接。

---

## I-2026-12-21-stable-recipes-and-repair-focus  **进行中**

- **现象**：074 已产出干净的 base 与 front 前表面稳定版本；NV 的 spill / silhouette spike 与 soft front-only 实验均未带来全相机收益（spill 0–0.6 alpha 反而更差），2D inpainting 也对当前目标没有增益。
- **判断**：当前瓶颈是 repair / SyncFix 的数据约束，不是 novel-view 再门控；front 稳定版应只保留 `update_front_only` 与既有正则。
- **结论**：base 使用 `configs/{fit,repair}_template.yaml` 的干净基线；front 使用 `configs/{fit,repair}_front.yaml`（`update_front_only=true` + 正则）；novel-view 代码保留但配置统一 `every: 0`；soft front-only 代码与 2D inpainting 已移除；后续优先 repair / SyncFix 的数据约束和伪 GT 质量。

---

## I-2026-12-15-fit-first-config  **已解决**

- **现象**：avatar 训练参数分散在 `configs/stages/*.yaml`、`configs/model.yaml`、
  `avatar init` 的 `--fit-mask/--repair-mask` 与 profile，mask/结构可能被
  profile 或命令行覆盖；`fit` 本可自带初始化却拆出了单独 init。
- **判断**：参数模板应为唯一默认来源，profile 只记录解析结果；fit 是第一个
  阶段，结构随首次 fit 固定；repair 不允许自行初始化。
- **结论**：默认参数迁到 `configs/{fit,repair}_template.yaml`（fit 含 `structure`），
  用户复制后 `--config` 覆盖；删除 `configs/model.yaml`、`configs/stages/`、
  `avatar init` 命令和 init 阶段；`avatar train` 的 fit 在目录不存在时自动建包，
  `repair` 必须已有 fit；未指定 `--stage` 时用 `configs/system.yaml` 的
  `avatar.default_stage`（fit）。训练 mask 来自模板/实例，成功后回写
  `profile.masks[stage]` 作为评测记录。详见 [`docs/AVATAR.md`](AVATAR.md)、
  [`docs/CONFIG.md`](CONFIG.md)。

## I-2026-12-15-parameter-domain-config  **已解决**

- **现象**：fit/repair 模板把损失、冻结、硬边界和几何正则平铺在同一层；
  `geometry` 又同时混着位置/旋转/尺度/颜色/基、硬投影与无梯度扩散，且
  `color_smooth`/`unseen_color` 的预测侧 `detach`，实际没有梯度。
- **判断**：参数应按“训练控制 / 监督 / 参数正则”分域；正则内部按参数域组织，
  并显式区分 `loss`、`constraint`、`post_step`，才能一眼看出谁产生梯度。
- **结论**：模板改为 `training` / `supervision` / `regularization` 三个顶层域；
  `regularization.geometry` 按 position/rotation/scale/color/basis 分块，
  `loss` 进入 autograd，`ScaleCap`/`OffsetBound` 归 `constraint`，
  `uv_diffuse` 归 `color.post_step` 并标注无梯度；几何实现按域拆成
  `_color_parts` / `_position_parts` / `_rotation_parts` / `_scale_parts` /
  `_basis_parts`。`color_smooth`/`unseen_color` 预测侧恢复梯度（unseen 的已观测
  均值作为固定参照）；`l1`、逐组 lr 计划和逐组 freeze 进入配置。内部 cfg 路径仍映射到
  `train.pipeline.*`，评测/修复图/UI 的现有消费者不变。详见
  [`docs/CONFIG.md`](CONFIG.md)、[`docs/TRAINING.md`](TRAINING.md)。

## I-2026-12-15-color-lighting  **待定**

- **现象**：固定单相机、冻结 xyz 时，`color_b` + `weight_module` 的跨 pose 颜色幅度
  明显大于几何自由模型；相机绕转后侧脸/头发出现灰白和杂色。把当前模型的
  `color_b` 清零（不重训）时，5 帧 PSNR 从 31.55→16.55（frozen-alpha-cap）、
  33.06→21.08（head-long），说明现有解的颜色主要落在 pose 基而不是 base texture。
- **判断**：模型没有 view-dependent color（SH degree 0，MLP 输入是 blendshape，
  不是相机）。单相机下 pose 与视角绑定，颜色/光照差异可被 pose 条件颜色基吸收；
  这是颜色、光照与几何的 3D 可识别性问题，冻结 xyz 保几何时更明显。
- **结论**：记录为后期重要课题，暂不解决；先保证几何与完整流程跑通。
  后续优先选光照条件更好的公开数据集（如 NeRSemble）验证，再决定是否需要
  多视角/静态颜色基约束。细节见
  [`report/research/2026-12-14-anisotropy-scatter-root-cause.md`](../report/research/2026-12-14-anisotropy-scatter-root-cause.md)。

## I-2026-12-15-smooth-reg-tradeoff  **待定**

- **现象**：crh 上同 xyz 自由度/`update_front_only`/mask/caps 的对照
  （`xyzfront`）与四项新正则（`smooth`）比较，`smooth` 的颜色邻域 MSE
  0.0084→0.00019、位置邻居差 p50 1.67→1.21 mm、`xyz_b` 残差能量
  1.32→0.052、`color_b` 0.037→0.010；但 PSNR 中位 28.87→28.79、
  SSIM 中位 0.9127→0.9067、锐度中位 4.30→4.05，±90 head/neck
  alpha 覆盖率下降，opacity 中位 0.5→0.204。详见
  [`report/research/2026-12-15-smooth-regularizers.md`](../report/research/2026-12-15-smooth-regularizers.md)。
- **判断**：四项一起开，尚未逐项消融；颜色平滑 0.05 与残差能量 0.01
  可能偏强，且 opacity 下降主要发生在 seen 行、不是扩散直接造成。
  颈部侧面大部分仍在 `head` mask 外，现有正则不能代替 neck mask/growth。
- **选项**：A 降 color smooth≈0.005–0.01、basis energy≈0.003–0.005 后
  逐项消融；B 保留当前强平滑，接受 SSIM/锐度代价；C 先单独验证 neck
  mask 或 growth，再决定 fit 的颜色/透明度先验。
- **结论**：待定；需要用户确认优先级（保细节 vs 保平滑/覆盖）。

## I-2026-12-16-scale-opacity-floor  **待定**

- **现象**：当前默认 fresh 训练 `default_base`（10000 步）PSNR 中位 31.26 /
  SSIM 0.9482 / LPIPS 0.0168；最薄 scale 轴 <0.05 mm 的行 1847 个
  （1839 在 head、8 在 neck），opacity<0.001 的行 6081 个，opacity<0.01 的
  head 25321 / neck 6832。加硬下限（scale 0.05 mm、opacity 0.001）后
  `default_floor` 早停 6000 步，PSNR 30.02 / SSIM 0.9349 / LPIPS 0.0210；
  只加法向平滑 `smooth_normal=3e-4` 的 `default_norm` 也降到 30.21 /
  0.9377 / 0.0225，但 offset 邻域差 p90 24.55→19.01 mm。详见
  [`report/research/2026-12-16-scale-opacity-floor.md`](../report/research/2026-12-16-scale-opacity-floor.md)。
- **判断**：scale 的低值主要是头部五官的最薄轴各向异性，不是整体尺度；
  opacity 才是大面积趋零（尤其 neck，几乎全部）。硬下限和法向平滑都
  改善几何指标，但当前权重下牺牲重建指标，尚未找到两者都改善的配置。
- **选项**：A 下限降到更低或只对 neck/特定方向；B 先降 `smooth_normal`
  权重或只作用侧脸；C 把下限/正则留给 growth 阶段，默认 fit 保持原样。
- **结论**：待定；需要用户确认要优先 `offset` 平滑/novel-view 覆盖，
  还是训练帧 PSNR/SSIM。

## I-2026-12-16-regularization-geometry-scope  **已解决**

- **现象**：`regularization.geometry` 同时装 `position/rotation/scale`、
  `opacity`、`color`、`basis`、`diffusion` 和共享 UV 参数；当前 hard 的
  `opacity.constraint.min=0.5` 放在 geometry 下，实际是全局 alpha 下限，
  连 neck/unseen 一起抬。`skin_offset_mm` 不 gate opacity floor/diffusion，
  `geometry.start` 不 gate constraint，`geometry.enabled=false` 也不关闭
  `ScaleCap`/`OpacityFloor`。详见
  [`report/research/2026-12-16-hard-back-of-head.md`](../report/research/2026-12-16-hard-back-of-head.md)。
- **判断**：代码路径是显式的，但配置分组把几何、外观、alpha 和后处理混在
  `geometry` 层，容易误判作用域；不是当前结果错误，而是后续调参风险。
- **选项**：A 把共享块改名为 `regularization.uv`，参数域提到顶层；
  B 拆 `geometry` / `appearance` 两层；C 只补文档并保留路径（配置兼容
  成本最低，但歧义仍在）。
- **结论**：采用 A 的变体：`regularization.shared` 承载共享 UV/门控/调度，
  `regularization.<parameter-domain>` 直属；每个域只保留 `loss` / `constraint` /
  `post_step` 三类。`shared.loss_start` 明确只 gate loss，不再有公开的
  `geometry.enabled`。旧公开路径 `regularization.geometry.*` 已删除并迁移；
  `I-2026-12-16-hard-back-of-head` 里的路径是迁移前的历史记录。

## I-2026-12-14-regions-head-mask  **已解决**

- **现象**：`region_masks.npz` 的 `support` 来自逐帧人像解析（衣服/头发 mask +
  接缝行），user-04 出现三角/矩形边框；`regions` 区域损失与评测指标也依赖它。
- **判断**：图像空间分割不稳定，不适合作为头层损失 mask；FLAME 网格颈部本身
  有稳定顶点环结构，但测地距离等值面会切在三角面内部产生锯齿。
- **结论**：删除全部 `regions` 代码/配置/数据生成/测试/文档（含
  `core/regions.py`、`data/region_masks.py`、`region_support.py`、`build_regions`）。
  新增 `mask.kind=head`：按 FLAME 颈部顶点环 `ring=5` 切面集
  （`dataset.masks.head_ring=5`，`configs/dataset.yaml`），`head_masks.npz`
  与 `surface_masks.npz` 并存；fit/repair 默认 `head` + `dilate=0`。
- **2026-12-14 user-01 fit 对照**（200 帧 stratified，head 域）：旧
  `surface+16` fit = 34.55/0.9524/0.0212（PSNR/SSIM/LPIPS）；head/0 fit
  默认 `patience=2` 在 7500 步早停 = 32.27/0.9397/0.0312；同 mask 放宽
  patience 训到 13000 步 = 34.61/0.9539/0.0202。**待定**：head 域验证曲线
  上默认早停偏早，是否提高 fit 的 patience/min_delta 需要单独决定。

## I-2026-12-13-repair-quality  **已完成 P0**

- **现象**：crh 的 repair 与 fit 基本持平（29.88 vs 30.03）；修复图 alpha 在下半区
  被色键吃掉 20–35%（白衣领 ≈ 灰背景）。
- **判断**：标签 alpha 有洞 + 判据只有绝对像素的"缺/多"。
- **结论**：P0 已做——`mask: render`（几何去背景）、比例判据、每张失败重试 1 次、
  参考图有序、单侧一次 forward、manifest 记录判据；crh 重跑：26 张、衣领无洞。
  修复图用 submodule 版 SyncFix（refs 补丁生效）重生成后，repair 29.65 dB；
  再做"软 alpha + un-composite + 边缘去背景"去灰边后 **30.02 dB**（score 31.98）。
- **下一步**：P1 身份/外观一致性（insightface 已具备）+ 跨视图 CVSC。
- **2026-12-14 更新**：`repair.mask` 默认改 `auto`（BiRefNet matte ∪ 背景色键，
  SyncFix 只出 RGB，透明背景由后处理给）；repair 模板加 `lr_scale: 0.2`
  （全 lr 重启会把 fit 外观带偏，user-01 实测 29.65 → 31.80 dB）。

## I-2026-12-13-extend-integration  **待定**

- **现象**：`unified` / `growth` 与 `torso` 已整体隔离到 `experiments/`，
  内核只剩纯头 avatar。
- **判断**：它们都需要"头 + 躯干"复合拓扑，与当前 `models/model_<stage>.ply`
  （单拓扑）不兼容；先隔离能避免每次内核重构都要同步改两套。
- **选项**：
  A. 设计"扩展 = 独立训练 + 动态组装"（与头层并行训练，组装时合并）；
  B. 把 composite 拓扑作为 profile 的一个显式字段，重新进内核。
- **结论**：待定；倾向 A（用户已确认方向），等内核稳定后再开工。

## I-2026-12-13-app-avatar  **已解决（仅渲染迁移）**

- **现象**：`app/`（GUI/实时驱动）仍按 `models/<对象>/<版本>/model.ply` 找模型，
  并保留躯干分支；旧 `models/` 已被清理。
- **判断**：渲染侧还没接 `avatars/<subject>/<name>/models/model_<stage>.ply`。
- **选项**：A. 先做只读渲染（选 subject/name/stage 三级下拉）；B. 一次做到
  "训练 + 渲染"工作台。
- **结论**：A 已完成（2026-12-13）：`/api/models` 返回 `avatars[]`，
  `POST /api/model` 接收 `{subject, name, stage}`，会话从 `profile` 读形状；
  前端增加"阶段"下拉，`models/` 不再扫描。B（训练+渲染工作台）仍待做。


## I-2026-12-13-ws-origin-cfg  **已解决**

- **现象**：打开前端报 `NameError: name 'cfg' is not defined`，WS 握手 500。
- **判断**：`_install_routes(app, session)` 里 `ws_endpoint` 引用了不存在的 `cfg`；
  静态检查（undefined-name 测试）没有覆盖嵌套函数作用域，单测也只测了 HTTP 接口。
- **结论**：改为 `_ws_origin_allowed(ws, session)`（读 `session.cfg`），并加单测；
  用真实 WS 客户端验证：收到 config + status + 多帧 512×512 RGBA。


## I-2026-12-13-gui-psnr  **已解决**

- **现象**：GUI「对比 PSNR」长期不到 10 dB（crh/fit 实测 7.13），而
  `avatar eval` 同一模型 mask 内是 ~30 dB。
- **判断**：GUI 用「前景 alpha」当 mask，包含了模型不负责的躯干/衣服；
  衣服误差面积大，把读数压到个位数。模型训练与评测的口径是
  「前景 ∩ FLAME 支撑面（外扩 16px）」。
- **结论**：`_compare_target` 固定用当前阶段 `profile.masks[stage]` 的 surface mask
  （`surface_masks.npz` + dilate）∩ 前景，且**不再回退全图**；
  实测 7.13 → 31.09 dB，与 eval 一致。

## I-2026-12-17-sample-uv-prior  **已解决**

- **现象**：`sample` 阶段按 UV 最近邻选择 hair/skin 分布；`avatars/074/front` 上
  38,605 个已观测头部中 32,852 个（`opacity≥0.5`）参与统计，14,429 个未观测高斯里
  UV 先验却选了 435 个 hair、13,994 个 skin。
- **判断**：不是实现错误。FLAME UV 上后脑/后颈的 UV 大圈离正面 face 更近，
  观测到的 dark/hair-like 主要在正面头皮、胡须、眉毛；只靠 UV 近邻没有“后脑是
  头发”的知识。yaw 180° 因此被补成皮肤。
- **结论**：用户选择基于 FLAME 官方 `FLAME_masks.pkl` 做通用语义分区资产
  （`data/flame_regions.py` + `data/FLAME2023/flame_regions.npz`）。`sample`
  改为“语义组先验（组内已观测 hair/skin 计数）+ 组内 UV 局部证据”，组内无观测
  才回退全局 kNN。074/front 重跑后未观测 scalp 11,730 个全部选 hair（总
  `chosen_hair` 435→11,730），yaw 180° 背面不再是肤色。后脑仍无 GT，语义正确性
  只做视觉核对。详见 [`docs/DATA.md`](DATA.md)、[`docs/CONFIG.md`](CONFIG.md)。
  **后续**：用户认为采样效果仍不理想，`sample` 阶段已整体删除（代码/模板/入口/
  profile 项），语义分区资产保留为分析工具；repair 改为从 360° 视频生成伪GT
  继续训练，见下一节。

## I-2026-12-18-video-pseudo-gt  **进行中**

- **现象**：Seedance 2.0 Lite 生成的 8 秒 360° 环绕视频
  （`videos/074/074_generated.mp4`）视觉质量好，可直接作为 repair 的伪GT；
  当前 repair 只支持 SyncFix 修复图（头转、相机不动）。
- **判断**：先按相机绕头（`motion=orbit`）训练，16 相机前向弧指标提升，但 360°
  背面/侧面出现内部眼球、透明破洞。用 FLAME 5 点 landmark 对比生成帧后发现，
  视频更接近人物/头转动而不是相机轨道：视觉 yaw +45°/+90° 时 head-turn 的
  landmark 平均误差约 21/42 px，orbit 约 182/287 px。需要外部伪GT目录，并区分
  `motion=head` 与 `motion=orbit`。
- **选项**：A 覆盖 `front` 旧 repair；B 新建副本保留旧 repair。
- **结论**：选 A，已接 `supervision.repair.source=external` 与
  `motion=head|orbit`，不调用 SyncFix；旧 repair 的数值证据保存在
  `tmp/inspect/074-front-old-repair-eval.json`。`front` 当前用
  `motion=head` 的外部标签（`data/repairs_video_head/repairs`，60 张、base
  frame 0）从 fit 重训：16 相机 PSNR 中位/均值 23.27/24.19 dB、SSIM
  0.7031/0.7239、LPIPS 0.1071/0.1233；fit 为 22.73/23.12、SSIM
  0.7045/0.7217、LPIPS 0.1134/0.1328，旧 repair 为 23.25/23.90、SSIM
  0.6955/0.7142、LPIPS 0.1078/0.1231（旧 repair 来自更早 fit，对比不严格）。
  head 版 360° 背面/侧面已变成头发，但仍有白色破洞；orbit 版 PSNR/SSIM
  更高（23.53/24.50）但 360° 背面不可用。因此尚未达到“非常好”，下一步需要
  头/发 mask、覆盖加密或逐帧姿态/对齐验证；暂不设为默认。详见
  [`report/research/2026-12-18-video-pseudo-gt-front-repair.md`](../report/research/2026-12-18-video-pseudo-gt-front-repair.md)。
- **后续 RDF 验证**：用 RDF offline tracker（vits）在 193 帧对齐视频上跑，
  193/193 帧有结果；固定 074 的 `K/w2v` 后输出 074 世界的逐帧 5023 顶点
  （`tmp/rdf_074cam.npz`）。正脸 5 点 landmark 约 7.7–8.2 px，侧脸约
  20–25 px；背面无可靠 face landmark，但可视化里网格跟随头部。RDF 网格
  不含头发，且 frame 0 与 074 base 有约 6 cm 的深度/尺度差、去质心后约
  5.5 mm 的顶点差。结论：逐帧跟踪可行，但下一步应先把它做成与 `datasets/074`
  并列的逐帧伪GT数据（mesh/blend_weight/K/w2v），并决定 identity/尺度对齐；
  仍不重训。详见
  [`report/research/2026-12-18-rdf-video-tracking-validation.md`](../report/research/2026-12-18-rdf-video-tracking-validation.md)。
- **当前状态**：用户随后清掉旧 `datasets/074`、`avatars/074` 和 `models`，
  先按下一节从 images 重建 RDF 头壳；视频伪GT暂不进入当前训练。
- **2026-12-19 ±90° 复验**：在当前 clean fit 上只取 `abs(yaw)<=90°` 的
  29 张生成帧（head 语义、外部修复目录、不调用 SyncFix）训练 repair。
  结果仍未显示清晰的 16 相机泛化提升：full mask 下 fit→repair 的 16 相机
  PSNR 中位 21.83→21.81、均值 22.33→22.59，SSIM 提升但 LPIPS
  0.1885→0.1949 变差；camera 8/full 图明显改善、白色背面尖刺消失。
  repair 同时把 `update_front_only` 改为 false，生成帧贡献尚未隔离；下一步
  需要同一设置下不加生成帧的对照。详见
  [`report/research/2026-12-19-074-video-repair-pm90.md`](../report/research/2026-12-19-074-video-repair-pm90.md)。
  同时修复了 repair 分支在 `mask.kind=full` 时误读 mask 文件的问题
  （loss 仍按 full；`MixedHardSource` 的内部 surface 字段回退到 surface mask）。

## I-2026-12-19-074-rdf-head-shell  **进行中**

- **现象**：074 原 GT 使用 GaussianAvatars/NeRSemble 预处理网格，`flame_param`
  带 `static_offset`。对第一帧统计，`scalp_top` 位移中位约 29 mm、p95 约
  46 mm，`face` 约 0.95 mm；它把头皮推到头发外轮廓，后脑随之变形。RDF 的
  stock FLAME 只输出头壳，没有这个静态偏移；把两者直接混入同一个 fit，会在
  同一批 scalp 顶点上给出两套几何。
- **判断**：static_offset 能包住头发，但改变后脑/头顶静态形状、丢头发体积细节，
  对短步数快速 fit 不是可用的几何先验。我们优先保证 RDF 能追踪的头壳范围内质量，
  不使用该预处理网格。
- **选项**：A. 继续用 GaussianAvatars 的 static_offset 网格；B. 只用原始
  images 重新 RDF 跟踪，训练 stock FLAME 头壳。选 B。
- **结论**：用户已清理旧 `datasets/074`、旧 `avatars/074` 和 `models`；
  `datasets/074` 现由 `tmp/rebuild_074_rdf.py` 从 raw images 重建：
  - 跟踪输入只有 camera 8 的 RGB images；RDF 用 `vitb`，输出 stock FLAME
    mesh/weights，无 static_offset。
  - 训练 camera 8、351 帧；测试 16 台相机、每台 351 帧，共享 camera 8 的 RDF
    mesh/weights，各相机 `K/w2v` 取自 source calibration。
  - 不再使用 `tmp/convert_nersemble074*.py` 的 NeRSemble FLAME/static_offset。
  - fit 从零训练完成：10500 步、最佳 9499；camera 8 `PSNR(mask) 33.56 dB`；
    16 相机中位/均值仅 **14.75 / 16.38 dB**（旧 NeRSemble 预处理 fit 为
    22.73 / 23.12 dB，测试 mask 不同，不可严格对比）。
  - 原因：camera 8 单目 RDF 的 3D 深度/尺度/头姿不是多视角一致的；16 台测试
    共用 camera 8 的 RDF mesh/weights，侧向相机立即暴露误差。旧 074 的高多
    相机指标来自 NeRSemble 16 视角共享跟踪。
  - 随后已按用户要求做 **16 台相机的联合 RDF 多视角跟踪**（仍为 stock
    FLAME、无 static_offset），重建 `datasets/074` 并从零重训 fit：16 相机
    PSNR 中位/均值 **23.29 / 24.09 dB**，SSIM 0.6947 / 0.7118，LPIPS
    0.0819 / 0.0963；camera 8 `PSNR(mask) 34.38`。单目 RDF 的 14.75/16.38
    已保留为对照。详见
    [`report/research/2026-12-19-074-rdf-multiview.md`](../report/research/2026-12-19-074-rdf-multiview.md)。
  - mask 路线：`fg` 最后没有采用（RGBA images 的 alpha 已经给出 GT 前景；
    `full` 的 alpha 目标与其等价，若要排除背景光度项可设 `mask_weight=0`）。
    fg 的代码/资产已撤回，保持旧 `full` / `head`。用户随后把两个模板改成
    `mask.kind=full` 并把几何/颜色平滑、scale soft 调大，重训了 `front/fit`；
    当前 fit 的头发边缘出现白色尖刺，原因见后续诊断。

## I-2026-12-19-074-full-hair-spikes  **进行中**

- **2026-12-21 稳定口径**：base/front 两套稳定版本已复制；NV 代码保留但不再启用，
  soft front-only 与 2D inpainting 已移除。本题作为 known limitation 保留，
  后续主要从 repair / SyncFix 数据约束处理，不再继续用 novel-view 门控追白刺。
- **2026-12-21**：fit/repair 模板恢复干净基线（`update_front_only=false`，正则
  权重全 0）；以下诊断针对此前训练的 074 模型，不回训。
- **现象**：`mask.kind=full` + 增大的平滑/scale soft 从零训练 4000 步后，
  novel view 的头发边缘出现白色尖刺；camera 8 `PSNR(mask)=34.49`，
  16 相机 PSNR 中位/均值 22.29/22.89，LPIPS 0.1823/0.2105。
- **更正**：白色高斯在正面全高斯渲染中可见，没有被头发遮挡；之前“遮挡/
  软 alpha/白底”的判断撤回。074 的 images/fg_mask 是干净的。
- **实际原因**：`fit` 模板 `training.optimization.update_front_only: true`；
  训练/验证 `ForwardBundle` 启用 `frontface=True`，会剔除背面高斯并
  detach 背面行。但 evaluation/showcase/GUI 默认没有启用 frontface：
  `render_core`/`render_showcase` 只有显式 `--frontface` 才做；
  `app/session.py::_frontface` 初始为 False。当前模型 36 个浅色 scalp
  高斯中 20 个在 camera 8 是背面；全高斯渲染有白刺，`frontface_gaussians`
  后白刺基本消失（同帧对比 `tmp/inspect/current_cam8_00108_all.png` 与
  `current_cam8_00108_front.png`）。训练从未给这些背面行梯度，所以颜色/
  opacity 一直未被干净图片约束。其他数据集也 `update_front_only=true`，
  但背面高斯较暗/不显眼；074 长发 + 训练 yaw 窄使其更明显。
  注意：frontface 只隐藏绑定面背向相机的高斯；在 head yaw ±30° 等
  novel pose，侧后方高斯会变成正面，仍有残留白刺（见
  `tmp/inspect/frontface_yaw+30.png`）；这是 074 训练 yaw 只有 ±17°、
  长发背面未观测的第二层问题。
- **选项**：A. 先对齐渲染口径：eval 加 `--frontface`，或让
  eval/showcase/GUI 自动读取训练时的 `update_front_only`；B. 若要求全视角
  模型本身无白刺，设 `update_front_only=false` 重训，让背面进入前向/损失，
  并增加训练 yaw 覆盖。
  不需要对 074 做 hard-alpha/head-crop。
- **结论**：待定；先对齐 frontface 渲染口径；详见
  [`report/research/2026-12-19-074-full-hair-spikes.md`](../report/research/2026-12-19-074-full-hair-spikes.md)。
