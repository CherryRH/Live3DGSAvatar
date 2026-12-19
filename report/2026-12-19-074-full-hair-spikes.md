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

在当前模型 `model_fit.ply`（frame 108）里，统计到：

- 有 **14 个高 opacity、浅色高斯**绑定在 `scalp_top` / `scalp_back` /
  `scalp_side` 上，经 SH DC 转 RGB 后 base 颜色约为 **0.6–2.5**（部分已经
  超过 1），opacity 0.55–1.0。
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
2. **颜色平滑现在没有颜色相似度门控**。新参数把 `color.smooth` 从 0 调到
   0.01，但 `shared.color_sigma=0.0`：代码在 `color_sigma<=0` 时把邻域权重
   全部设成 1，于是 UV 邻接的 hair/scalp 会和 skin/eye/hairline 一起做
   全局颜色平滑。已有 `color.post_step.diffuse=1.0` 也会做无门控扩散。
   这会把浅色皮肤/眼球颜色扩散到头发边缘，产生浅色/白色头发高斯。
   同一 commit 里新增的 position/scale smooth 只约束几何；它不能约束
   颜色扩散，所以尖刺不会因此消失。

另外，`full` 的 alpha 目标仍是 `alpha > 0.5` 的二值 GT 前景；hairline
的半透明边缘会被要求接近不透明，模型更容易在边缘生成"实心"浅色高斯。

## 建议验证顺序

不是先加更多正则，而是先定位颜色扩散：

1. 用短训练做 A/B：只把 `color.smooth` 恢复为 0，或把 `shared.color_sigma`
   设成正值（如 0.05–0.2），保持 `full` 和其余参数；观察尖刺是否消失。
2. 如果仍存在，再把 `color.post_step.diffuse` 从 1.0 临时设 0 做对照。
3. 若目标仍是头发/全前景，需要在 `full` 下补头发/躯干的表示；否则
   head-only FLAME 只能把头发当成 scalp 高斯的延伸，novel view 尖刺难避免。

当前没有继续改动用户更新的两个模板；本次只记录诊断与清理 fg 相关旧资产。
