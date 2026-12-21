# 2026-12-21 soft front-only：按朝向衰减的梯度权重

## 目的

在保留 front 前向表面质量的同时，让侧面和背向表面也能收到按角度衰减的梯度，避免旧 `update_front_only=true` 的硬 frontface 把背向行从渲染和梯度里完全切断。目标范围仍为 ±40–60°，诊断上限 90°。

## 机制

对每个绑定面高斯，取面法线 `n` 和“高斯→相机”单位方向 `d`：

```
cos = dot(n, d)
t = clamp(-cos, 0, 1)
smooth = t*t*(3 - 2*t)
w = 1 - smooth
opacity_used = opacity * stop_gradient(w)
```

- 正面（`cos >= 0`，包括 90° 垂直方向）：权重 1；
- 从 90° 开始平滑下降，120° 约为 0.5，150° 约为 0.05，180° 为 0；
- 权重只乘 opacity，因此各参数组的渲染梯度都按同一权重缩放；
- 权重本身 detach，避免模型通过旋转法线去“逃离”权重，不把门控当成几何目标。

硬 `update_front_only` 保持不变；新选项是 `training.optimization.soft_front_only`，两者互斥。

## 训练配置

新 avatar：`avatars/074/front_soft`，fit 从自动初始化开始，repair 从自己的 fit 继续，并重新生成 SyncFix 标签。

为了和旧 `074/front` 做机制对照，其余配置沿用旧 front 配方（旧 UV 正则、fit 切向/法向 scale cap 5/2 mm、repair `lpips=0.01`、`lr_scale=0.2`），只把 `update_front_only: true` 换成 `soft_front_only: true`。fit 实际在 4000 步早停，repair 在 6000 步早停。

## 16 相机全渲染结果

200 帧/相机，LPIPS 30 帧/相机；`M / mean` 为 16 相机汇总：

| 模型 | 阶段 | PSNR 中位/均值 | SSIM 中位/均值 | LPIPS 中位/均值 | cam_08 PSNR |
|---|---|---:|---:|---:|---:|
| 074/front | fit | 22.02 / 22.56 | 0.7156 / 0.7222 | 0.1905 / 0.2194 | 35.21 |
| 074/front | repair | 21.86 / 22.46 | 0.6955 / 0.7102 | 0.1860 / 0.2175 | 33.14 |
| 074/front_soft | fit | 21.92 / 22.77 | 0.7093 / 0.7172 | 0.1946 / 0.2217 | 35.81 |
| 074/front_soft | repair | 22.18 / 23.19 | 0.6998 / 0.7181 | 0.1883 / 0.2151 | 36.56 |

相对旧 `074/front`：

- fit：PSNR 均值 +0.21 dB、cam_08 +0.60 dB，但 SSIM 均值 -0.0050、LPIPS 均值 +0.0023，fit 阶段是有得有失；
- repair：PSNR 中位 +0.33 dB、均值 +0.74 dB，SSIM 均值 +0.0079，LPIPS 均值 -0.0024（更好），cam_08 +3.41 dB；16 台相机 PSNR 全部高于旧 repair；
- fit → repair：旧 front 的 PSNR 均值 22.56→22.46、cam_08 35.21→33.14（退化）；新 soft 的 PSNR 均值 22.77→23.19、cam_08 35.81→36.56（提升）。

## 观察与限制

- 旧 front 的 showcase 在大角度出现明显浅色刺/光晕；新 fit 的刺明显减少，新 repair 继续减少，但 ±45°/60° 仍有发际、耳朵和颈侧的灰白光晕与局部拖影，没有完全干净。
- 本次 repair 的伪 GT 是用新 fit 重新生成的，不是旧 front 的标签；因此两套 repair 的差异包含标签差异。
- 权重在 90° 仍为 1，侧面注意力很强，这符合“侧面也要关注”的要求；但残留光晕说明下一步可能需要调过渡起点/宽度（例如从 60° 就开始下降），或叠加我们之前提出的“目标视角内从未朝前的高斯”透明度抑制。
- 该机制没有解决时域/视角的遮挡一致性；它只改变每个高斯的更新强度。对目标外的背面不做要求。

## 产物

- fit：`avatars/074/front_soft/eval/fit/2026-12-21T17-56-19_stratified`
- repair：`avatars/074/front_soft/eval/repair/2026-12-21T18-28-12_stratified`
- 新 fit showcase：`report/img/2026-12-21-front-soft-fit-showcase.png`
- 新 repair showcase：`report/img/2026-12-21-front-soft-repair-showcase.png`
- 代码提交：`f4f2a04 feat(training): add soft front-only gradient weighting`

## 结论（2026-12-21 19:05）

soft front 不再作为后续方案。相对旧 `074/front`，它的全渲染指标有提升，但视觉上没有达到目标：

- 后脑颜色仍然混乱，说明权重衰减不能补上真实观测；
- 耳廓、五官局部在某个视角背向时，仍可能是另一目标视角的真实表面；按当前视角朝向衰减梯度会误伤这些需要更新的高斯；
- 权重只改变更新强度，没有解决“哪些表面被哪些视角真正观测”的问题。

后续只保留两个方向：

1. **全梯度正常更新**：`update_front_only=false`、`soft_front_only=false`，不按视角裁剪梯度；这是当前最干净的训练基线，但要改善 ±40–60° 仍需要该范围的真实相机/头姿覆盖。
2. **保留 front 时，把 novel-view 做成真正观察全部高斯的独立分支**：主前向仍可 frontface 以保证正面干净，但 novel-view 的前向必须传入全部高斯，不能用 frontface 再裁一次；同时需要让 spill/负向约束能覆盖实心高但不误伤合法头发。它只能约束可见性/透明度，不能凭空白生成未观测后脑的颜色。
