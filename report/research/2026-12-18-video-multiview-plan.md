# 视频生成模型做 360° 多视角生成的计划（2026-12-18，暂存）

> 状态：历史研究计划（当时不接 `fit → sample → repair` 默认路径；sample 已移除）。
> 约束：目标单卡（当前机器 RTX 4090 24GB）可部署；画质上限次要；身份一致性
> 保持在可接受水平；主目标是 **360° 环绕的视频/多视角图**。
> 当前周仍以 `sample` + SyncFix 为主线，本计划下阶段启动。

> 后续（2026-12-18 晚）：用户认为 sample 采样不理想，`sample` 阶段已移除；
> 同时已用 Seedance 2.0 Lite 生成 `videos/074/074_generated.mp4`，作为 repair 的外部
> 伪GT开始验证。本文其余内容保持为当时的计划。

## 1. 目标与边界

目标：给一个已观测视角（和可选的 fit render / 多张参考图），生成沿 360°
轨道环绕的视频/多视角图，供后续 3DGS/UV 拟合或伪标签监督。

不在本计划内：

- 不再把 UV 最近邻采样作为 360° 后脑的主要方案；
- 不从头训练视频生成骨干；
- 不要求完整复现 HairOrbit 的 strand-level 3D hair reconstruction；
- 不把生成图直接当真实 GT；必须有 mask、置信度和 held-out 验证。

## 2. 为什么选视频扩散

HairOrbit 的做法说明了关键点：先把单图头发重建变成“沿轨道生成多视角视频”，
再利用视频扩散模型的 **跨帧/3D 一致性先验**，而不是逐张独立生成。
HairOrbit 使用 WAN 视频扩散，在 Q/K/V/O 与 FFN 上做 LoRA，训练数据是 3D hair
模型的 97 视角渲染；低分辨率生成后再做高分辨率增强。

对我们的启示：

- 视频模型的时间一致性比单图 inpainting/SyncFix 更适合“360° 环绕”；
- LoRA 是更现实的自建方式，不需要重新训练 backbone；
- 画质可先用低分辨率/少帧验证，高分辨率增强后置；
- 现有 3DGS/FLAME 只需要“多视角图像 / 伪标签”，不需要 HairOrbit 的 strand
  重建部分。

## 3. 模型路线

### 3.1 Backbone 候选（单卡优先）

先做显存/帧数/分辨率的 P0 实测，再定最终模型；候选按优先级：

| 候选 | 优点 | 风险 |
|---|---|---|
| WAN 小型视频版本 | HairOrbit 同族；视频 3D 先验强；LoRA 路线成熟 | 版本/权重可用性与显存需实测 |
| LTX-Video 2B | 体积小、速度快、单卡友好 | 相机/身份条件生态需验证 |
| CogVideoX-2B | 显存相对友好 | 跨视角一致性和相机控制要实测 |
| Stable Video Diffusion | 图像到视频成熟 | 相机轨道控制弱，需额外条件 |
| SDXL/Flux 图像模型 | 纹理/细节可作为 refiner | 不是时间模型；只做后期增强 |

原则：

- 冻结 backbone，只训练 LoRA + 轻量条件适配层；
- bf16/低分辨率/短序列；必要时 offload、gradient checkpointing；
- P0 目标是 8–16 帧、256–512 分辨率先跑通，不追求 97 帧；
- Flux/大图像模型只做可选高分辨率增强，不进入第一版必需链路。

### 3.2 条件编码（自建部分）

输入条件：

- 1–3 张已观测参考图（至少一张正脸/近正脸）；
- fit shell 在参考视角的 render；
- 相机轨道/目标视角的位姿、内参、FOV；
- FLAME/头部渲染的 normal、depth、silhouette（几何条件）；
- 目标区域 mask 或“哪些像素允许改变”的 mask；
- 人脸/or hair 身份特征（CLIP/DINO；如兼容再接 IP-Adapter/InstantID 类）。

适配层：

- reference/image cross-attention；
- 相机/视角 embedding（把 orbit 的 yaw/pitch/roll 和相机内外参编码进 token）；
- normal/depth 的 ControlNet-style adapter；
- 可选 hair/skin segmentation 作为辅助条件；
- target mask 输入，保证已观测区域可被保留。

训练目标：

- 视频扩散 denoising loss（主）；
- LoRA；
- 可选的 reference/identity consistency 损失；
- 可选的观测区域保持损失；
- 不做 HairCUP 式的超网络，不训练完整 3D avatar prior。

### 3.3 为什么不是只做 2D 图像 inpainting

单张 target 图的扩散/inpainting 只优化一个视角；多视角之间没有天然一致性。
视频模型的时间注意力能在 360° 序列上共享外观/发型/身份。若视频模型不可用，
可退回到“带 view embedding 的图像多视角扩散 + 多视角一致性的后处理”，但
这应是备选，而不是首选。

### 3.4 HairCUP / HairOrbit 的开源实现与权重

截至本计划撰写时，我检查到的公开页面：

- HairOrbit：arXiv 页面提供论文/HTML，但未看到官方代码/权重链接；
- HairCUP：项目页以论文/arXiv 为主，未看到代码/权重链接；
- Stable-Hair v2：多视角头发迁移，值得关注，但不等同于身份特定的 360° 补全。

因此短期策略是：

1. 先检查是否有官方/作者发布的代码与权重（有则用作 baseline/初始化）；
2. 没有就复现 **HairOrbit 的多视角生成阶段**：视频 diffusion + LoRA +
   camera orbit + 参考图；
3. 不把 HairOrbit/HairCUP 当成已验证依赖；不能因为论文效果好就直接接入。

参考：

- [HairOrbit](https://arxiv.org/abs/2604.02867)
- [HairCUP](https://arxiv.org/abs/2507.19481)
- [Stable-Hair v2](https://arxiv.org/abs/2507.07591)

## 4. 数据计划

### 4.1 目前有什么

- `datasets/074_allcams`：16 相机 × 351 帧，前向 ±49° 弧，无后脑；
- `avatars/074/allcams`：全相机拟合上限（样本内），多相机 200 帧 PSNR 中位 32.60，
  但 4,077 个高斯仍未被观测（详见
  [`report/research/2026-12-17-allcams-monocular-upper-bound.md`](2026-12-17-allcams-monocular-upper-bound.md)）；
- `avatars/074/front`：单相机基线；`sample` 阶段当前 UV 先验在后脑选择 skin，
  这是本计划要绕开的问题（详见 `docs/ISSUES.md` 的 sample UV prior 记录）；
- 历史 SyncFix / mask_diffusion 对照见
  [`report/weekly/2026-11-16.md`](../weekly/2026-11-16.md)：mask 局部重绘与 SyncFix 接近，但当前
  SyncFix 仍缺少人体先验、target mask 和身份条件。

### 4.2 数据缺口

核心缺口是 **真实 360° 头部/头发数据**：

- 074 没有后脑相机；
- 只拿 074 训练，无法监督 360° 后脑；
- 需要“多视角真实头部数据”或“3D hair 渲染的合成多视角视频”。

可借鉴 HairOrbit：用 3D hair 模型（如 USC-HairSalon、DiffLocks 等可授权数据）
渲染 97 视角/轨道视频，训练视频 LoRA。对我们还需要：

- 头部/FLAME 的观测图作为身份/几何条件；
- 头发前后视角/多发型；
- 每个 sample 的相机轨迹与 identity label。

### 4.3 评测集

- 从 `074_allcams` **留出相机或帧**作为 GT，训练时排除；
- 当前 16 相机全部在训练的 32.6 dB 只是数据覆盖上限，不能作为生成评测；
- 真实后脑没有 GT：只能做人评、身份/跨视角一致性，不能报告“恢复误差”；
- 建议 hold-out：至少 2 台侧向相机 + 一段表情/姿态帧，和训练分布不重叠。

## 5. 输出如何接回 3DGS/UV

优先级：

1. **先只评生成图**：held-out 相机上 PSNR/SSIM/LPIPS、身份、跨视角一致性；
2. **再作为伪标签**：把生成视图投到 UV/高斯；对每个 texel 用多视角投票以及
   mask/置信度（目标区域不能覆盖已观测 texel）；
3. **最后再摸 3DGS**：冻结几何/基，先更新颜色；生成的伪标签不能直接当 GT。

不采用 HairOrbit 的 strand field；我们的 3DGS/FLAME 是下游，和 HairOrbit 的
3D hair 输出不是同一个表示。

## 6. 评估指标

- 有 GT 的 held-out 相机：mask 内 PSNR/SSIM/LPIPS；
- 身份：ArcFace/CLIP/DINO 相似度（与参考图）；
- 跨视角：CVSC、重投影一致性、遮挡/轮廓一致性；
- 头发区域：hair mask IoU / 发丝方向统计（如数据可得）；
- 无 GT 后脑：人评 + 多视角一致性，不做假 PSNR；
- 单卡约束：峰值显存、单段生成时间、训练 LoRA 的可复现性。

## 7. 分阶段计划

| 阶段 | 内容 | 产出/门槛 |
|---|---|---|
| P0 | 开源模型/权重与许可证核查；单卡显存/速度 smoke | 能在 24GB 单卡跑 8 帧低清视频；不能就换模型 |
| P1 | 构建 360° orbit 训练数据/评测集；隔离 held-out 相机 | 带相机轨迹/身份/参考图的数据；明确无后脑 GT 的范围 |
| P2 | 先跑零样本/预训练视频模型 + 简单相机条件 | 生成图能沿轨道；身份/一致性 baseline |
| P3 | LoRA + reference/ID + normal/depth 条件 | 身份一致性可接受；held-out 相机指标有提升 |
| P4 | 多视角输出转 UV/3DGS；与 SyncFix/sample 对比 | 不覆盖已观测区域；有 mask/置信度；若失败就保留 SyncFix |
| P5 | 决定是否接入 `sample`/`repair` 路径 | 只在有 held-out 证据后切换；本计划不预设默认 |

P0 验收优先于画质：**24GB 单卡能稳定跑**比高分辨率重要。

## 8. 风险

- 360° 训练数据缺失；仅靠 074 前弧无法学习真实后脑；
- 视频模型可能生成一致但身份/发型错误的 360°；
- 相机控制不足会让生成不是真正的 orbit；
- 生成图投 UV 时会与已观测 fit shell 冲突，必须用 mask/置信度，不可直接当 GT；
- 单卡训练 LoRA 的显存/时间有限，P0 要先验证；
- 论文代码/权重可能未公开或格式不适配；
- 视频模型的 360° 一致性仍可能不足以替代多相机真实数据。

## 9. 本周边界

本周（2026-12-18 起）不切换当前管线：

- 继续完善 `sample` 阶段（语义/几何先验、纹理/采样稳定性）；
- 继续完善 SyncFix/repair 的 mask、置信度和训练混采；
- 本计划仅作为下阶段视频生成路线的暂存，不修改当前默认阶段和模型契约。
