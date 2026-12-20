# crh fit：表面平滑 / 颜色平滑 / 未观测扩散 / 残差能量对照

## 目的

用户要求四项正则并实验：

1. 法向位移平滑，压表面凹凸，不用总偏移平滑把侧面轮廓也抹掉；
2. 颜色邻域平滑，压局部极端颜色；
3. 颜色、位置、尺度、不透明度都向未观测区域扩散，基残差暂不扩散；
4. 抑制基残差能量（尤其 `color_b`），减少输入变化带来的闪烁/黑影。

## 实现（本次提交）

- `position.loss.smooth_normal` 是既有的法向位移 pair 平滑；本次实验打开，
  并把总偏移 `smooth` 与切向 `smooth_tangent` 置 0，避免连轮廓一起抹。
- `color.loss.smooth` 从“只平滑 unseen pair”改为**全局 RGB 邻域平滑**，并启用。
- UV 扩散从只作用于 `color` 扩展到 `color`、`xyz`、`log(scaling)`、
  `opacity(logit)`；`xyz_b/rotation_b/color_b` 不扩散。共享调度放在
  `geometry.diffusion`，各参数域用 `post_step.diffuse` 选择；扩散后立即重跑
  位置/尺度 cap。
- 删除旧的 `basis.loss.l2`，改为 opacity 加权、位置按尺度归一化的残差能量
  `basis.loss.energy`，并显式含 `color_b`（`color` 子权重）。
- `visibility_frames` 设为 3436（全训练帧），避免 96 帧抽样把已观测 texel
  误当未观测再被扩散覆盖。

## 设置

- crh，`mask.kind=head` + 2px；`update_front_only=true`；冻结
  `rotation/rotation_b`；`xyz/xyz_b` 放开；位置 cap 2/1 mm、尺度 cap 2/1 mm。
- 对照 `crh/xyzfront`：同样的 xyz 自由度、mask、caps、`update_front_only`、
  `visibility_frames=3436`、base color 扩散（residual=false）；四项新权重全 0。
- 实验 `crh/smooth`：在对照上加
  `smooth_normal=3e-4`、`color_smooth=0.05`、
  `position/scale/opacity.post_step.diffuse=1.0`、
  `basis.energy=0.01`（`rotation=0.1, color=1.0`）。
- 20000 步早停：对照 6500 步（best 5499），实验 7000 步（best 5999）。

## 结果（200 帧 stratified，mask 内）

| 指标 | xyzfront（对照） | smooth（四项） |
|---|---:|---:|
| PSNR 中位 / 均值 | 28.87 / 29.39 | 28.79 / 29.42 |
| SSIM 中位 / 均值 | 0.9127 / 0.9144 | 0.9067 / 0.9132 |
| LPIPS 中位 / 均值 | 0.0316 / 0.0303 | 0.0294 / 0.0303 |
| 锐度中位 / 原图比 | 4.30 / 0.84 | 4.05 / 0.79 |
| haze | 0.0205 | 0.0198 |
| 头部高斯颜色邻域 MSE | 0.0084 | 0.00019 |
| 位置邻居差 p50/p90 mm | 1.67 / 3.56 | 1.21 / 1.95 |
| `xyz_b` 残差能量 | 1.32 | 0.052 |
| `color_b` 残差能量 | 0.037 | 0.010 |
| ±90 head 覆盖率 | 99.4 / 99.6% | 97.5 / 98.5% |
| ±90 neck 覆盖率 | 26.9 / 31.2% | 22.0 / 27.9% |
| +90 unseen-face 覆盖率 | 98.4% | 92.2% |

按 yaw 看，PSNR 均值：30–45° 从 28.05→28.26，≥60° 从 28.46→28.65；
15–30° 从 28.35→28.20，45–60° 从 28.16→28.13。头部/颈部在视觉上，对照
侧面的彩色斑块与灰领明显减少，实验的头发/颈部更干净；但 head/neck alpha
覆盖率下降，且 `opacity` 的中位数从 0.5 降到 0.20（seen 行 0.5→0.106，
unseen 均值 0.546→0.533）。这个下降不能简单归因于扩散：扩散只更新 unseen
行，seen 行的透明度是训练动力学变化。

## 判断

- 四项均按预期产生作用：法向偏移更平滑、颜色邻域方差大幅下降、基残差
  （尤其 `color_b`）显著变小；LPIPS 中位数和 haze 改善。
- 代价是 SSIM/PSNR/锐度/部分覆盖率下降。`opacity` 降低和 head/neck
  覆盖下降需要进一步拆分归因；当前是四项一起开，尚未逐项消融。
- 颈部侧面仍大部分在 `head` mask 外；现有正则/扩散不会替代一个明确
  的 neck mask 或 growth 层。
- 当前 color smooth=0.05、basis energy=0.01 可能偏强；若目标更偏保细节，
  下一步应先降到 color smooth≈0.005–0.01、basis energy≈0.003–0.005 做
  单项/小步消融，再决定是否保留。

## 复现

```bash
./avatar.sh train avatars/crh/xyzfront --stage fit \
  --config configs/tmp/my_fit_xyzfront.yaml
./avatar.sh train avatars/crh/smooth --stage fit \
  --config configs/tmp/my_fit_smooth.yaml
```

配置在本地 `configs/tmp/`（gitignore）；模型与 200 帧 eval 分别在
`avatars/crh/xyzfront`、`avatars/crh/smooth`。
