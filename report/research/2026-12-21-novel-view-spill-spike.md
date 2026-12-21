> 2026-12-21 收尾：novel-view 监督已统一关闭（配置 `novel_view.every: 0`），代码保留；soft front-only 与 2D inpainting 已移除。以下实验模型归档到 `tmp/archive/avatars/074/`；稳定版本见 `configs/{fit,repair}_front.yaml` 和 `docs/ISSUES.md`。

# 2026-12-21 novel-view 全高斯观测、spill 阈值与轮廓尖刺

## 代码变更

- 删除 novel-view hole 监督（`nv_hole` / `alpha_hole_loss` / 支撑面统计），保留评测侧的 hole 诊断。
- novel-view 前向不再继承主训练的 frontface：主前向仍可硬 front-only，但新视角渲染全部高斯。
- `surface_spill_loss` 改为“阈值以下半透明”的线性抑制：`alpha < alpha_max` 时按 alpha 推回 0，超过阈值留给轮廓项；死区默认 0。
- 新增 `silhouette_spike_pct`（形态学开运算残余 / 轮廓面积，百分数）：
  - 训练损失只作用于 **FLAME 表面外**的实心尖刺，避免把鼻子、耳廓等真实轮廓也磨平；
  - 评测指标 `perf.spike` / `quality.spike` 使用全轮廓，和主渲染同一条 alpha 路线。
- 新 fit 实验关闭 scale 硬上限（0/0），并继续使用旧 074/front 配方中的其余正则与 4000 步早停策略。

## 实验

所有 run 均为 074 单相机数据，主前向 hard frontface，novel-view 全部高斯。除单独注明外，scale 上限为 0；spike 权重为 0.05，spill 权重为 0.05。

| run | 说明 | 验证 PSNR | 主相机 PSNR | 16 相机 PSNR 中位/均值 | spike |
|---|---|---:|---:|---:|---:|
| 074/front | 旧 baseline | 36.00 | ~35.21 | 22.02 / 22.56 | 0.160* |
| front_nv | 全轮廓 spike，cap 0 | 34.23 | 23.85 | 18.53 / 19.11 | 0.053 |
| front_nv_cap | 同上但恢复 cap 5/2 | 33.70 | 25.27 | 17.38 / 18.63 | 0.079 |
| front_nv_nospike | 新 spill + 全高斯 NV，无 spike | 36.49 | 35.45 | 21.14 / 22.05 | 0.122 |
| front_nv_out | spike 只罚 FLAME 外 | 36.84 | 32.50 | 21.31 / 22.34 | 0.097 |

\* 旧模型用当前指标在单相机 200 帧上单独测量；旧评测报告没有该字段。主相机 PSNR 的旧值来自旧评测报告，当前编码下临时重测为 35.46，差异来自评测口径/版本，不改写旧报告。

## 结论

1. **全轮廓 solid spike 权重 0.05 过强**：把面部/耳廓也纳入轮廓平滑，验证从 36.0 掉到 34.2，主相机 23.9，图像明显发糊。恢复 scale 硬上限没有救回来（cap 对照更低），因此主要不是 scale cap 造成的。
2. **只罚 FLAME 外的 spike**能避免全轮廓项的灾难性发糊，验证 36.84、spike 0.097（旧模型约 0.160），但主相机 PSNR 仍从旧的 35.21 降到 32.50；no-spike 对照的 sharpness 为 0.723、out 为 0.705、全轮廓 spike 为 0.483。spike 指标降低并不自动等于观感更好，必须和锐度/渲染图一起看，不能单独作为“代替人眼”的唯一判据。
3. **去掉 spike 项后**，新 spill + 全高斯 NV 的验证升到 36.49、主相机基本持平（35.45）、spike 从旧模型约 0.160 降到 0.122；但 16 相机均值从 22.56 降到 22.05。说明这些新视角约束在正面指标上有收益，但全相机/全渲染还没有超过旧 front。
4. 关闭 scale 硬上限本身没有造成验证崩塌（无 spike 的 cap 0 run 验证 36.49）；内部 spike 问题来自 spike 项。是否保留 cap 仍应单独做无 spike 的 A/B。
5. 仅靠 novel-view 的几何/轮廓约束不能替代真实多视角颜色监督；它能把边界和可见性收紧，不能凭空恢复后脑颜色。下一步若要保留 spike，建议显著降低权重或后段才启用；若继续追全相机指标，应回到真实目标视角的监督/更完整的观测覆盖。

## 产物

- `tmp/archive/avatars/074/front_nv_out`（spike 仅 FLAME 外、scale cap 0）：
  `eval/fit/2026-12-21T20-05-55_stratified`
- `tmp/archive/avatars/074/front_nv_nospike`（无 spike 对照）：
  `eval/fit/2026-12-21T19-52-27_stratified`
- 代码：`23cacc4`（hole 删除、全高斯 novel-view、spill 阈值、spike 度量/损失）、`620f4f6`（spike 限制到 FLAME 外）。
