# 074 full-mask fit 头发边缘白色尖刺诊断

## 现象

用户把两个模板改成：

- `mask.kind: full`（fit/repair）
- 增大 position/scale/color 平滑，`scale.soft=0.01`

并从零训练 `front/fit`（4000 步）。camera 8 的正常视角看起来正常，但
novel view 的头发边缘出现大量白色/浅灰尖刺伸入背景。

当前自动评测（`full` mask）：

- camera 8：`PSNR(mask) 34.49`、`PSNR(full) 20.87`、LPIPS 0.101。
- 16 相机：PSNR 中位/均值 22.29 / 22.89，SSIM 0.7253 / 0.7354，
  LPIPS 0.1823 / 0.2105（比之前的 head-mask 多视角 fit 的 23.29/24.09、
  LPIPS 0.0819/0.0963 差）。

## 直接证据

在 color.smooth 关闭后的当前模型 `model_fit.ply`（frame 108）里，统计到：

- 有 **38 个高 opacity、浅色高斯**绑定在 `scalp_top` / `scalp_back` /
  `scalp_side` 上（base 颜色本身有 32 个）；经 SH DC 转 RGB 后 base 颜色约
  为 **0.6–2.5**（部分超过 1），opacity 0.55–1.0。
- 这些高斯投影回 camera 8 时，目标像素的 RGB 只有约 **0.09–0.17**（头发），
  但它们被前景头发遮挡；在 novel yaw（±15°/30°/45°）时露出来，就是白色
  尖刺。
- 图像 alpha 里 **不存在** alpha>0.5 且 RGB>220 的白色前景像素；背景在
  训练里是黑底。所以白色不是“GT 白色背景”直接学出来的，而是模型自己产生
  的浅色头发高斯。

## 原因判断

最直接的是**两件事叠加**：

1. **`full` mask 把头发/背景纳入监督**。当前模型仍是 FLAME 头/颈壳，
   没有头发几何；头发只能由绑定在 scalp 上的高斯向外偏移/拉长来解释。
   这些头发高斯在训练相机下很多处于遮挡/未观测状态，颜色和 opacity
   没有足够约束；切换到 novel view 就表现为尖刺。`full` 之前用 `head`
   时，大量头发边缘不在损失域里，问题不明显。
2. **颜色扩散仍然存在**。用户把 `color.smooth` 恢复为 0 重训后，尖刺
   没有消失；当前模型里仍有 38 个浅色 scalp 高斯。color.smooth 是
   可微的颜色邻域平滑；真正持续把颜色灌进 **unobserved** 行的是
   `color.post_step.diffuse=1.0`（每 500 步 32 次，只更新未观测行，
   且不受 `color_sigma` 门控）。未观测的 scalp/hair 高斯会被 UV 邻居
   （skin/eye/hairline）的浅色污染。position/scale smooth 只约束几何，
   不能阻止颜色扩散。

3. **alpha 前景外监督确实在生效，但看不到这些高斯**。训练时
   `alpha_target = batch.mask`（GT 前景），`alpha_global=True`，所以
   camera 8 上可见的背景像素 target alpha=0；但白刺高斯在 camera 8
   被头发遮挡（目标投影像素在前景内、alpha 目标为 1）。到了 novel
   view 才进入背景，而 novel view 没有 GT alpha；现有 `nv_spill=0.05`
   只惩罚表面外 **半透明带 0.05–0.6**，对这些高 opacity（0.55–1.0）
   白色尖刺基本不生效，`nv_hole=0`。

## 建议验证顺序

不是先加更多正则，而是先定位颜色扩散/未观测高斯：

1. `color.smooth` 已经做过 A/B（设为 0，尖刺仍在），所以下一步先做
   `color.post_step.diffuse` 从 1.0 临时设 0；可同时把 `shared.color_sigma`
   设成正数，但它只影响 loss 的 color_smooth，不影响 post-step 扩散。
2. 如果颜色尖刺消失但几何尖刺仍在，说明剩下的是 `full` 下无头发几何的
   问题；这时要么回到 `head`，要么为头发/躯干增加表示。
3. 若目标仍是头发/全前景，需要在 `full` 下补头发/躯干的表示；否则
   head-only FLAME 只能把头发当成 scalp 高斯的延伸，novel view 尖刺难避免。

当前没有继续改动用户更新的两个模板；本次只记录诊断与清理 fg 相关旧资产。
