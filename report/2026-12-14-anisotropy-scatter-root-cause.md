# 冻结/放开几何的两个失效方向：根因诊断

只做诊断与渲染，无新训练。对象：`ot-frozen-alpha-cap`（xyz/rotation 冻结、alpha on）、
`ot-rf-xyzfree-smooth-tangent`（rotation 冻结、xyz 放开、切向 smooth）、
`ot-head-long`（稳定参考）。

## 1. 模型与数据的事实

- `datasets/user-01-ot/render_inputs.npz` 只有 **一套相机** `K` / `w2v`；训练是固定相机 +
  转头，头姿 yaw 约 ±73°，但 93.5% 的帧 |yaw|<60°。
- SH 只有 0 阶（`configs/model.yaml: sh_degree: 0`），颜色没有 view direction 输入。
- `weight_module` 的输入是 `blend_weight`（表情/头姿/下颌），不是相机；
  `color = base_color + Σ weight_k · color_b[k]`。
- 几何只有 2D L1/SSIM + alpha 目标；没有深度、没有新视角 RGB、没有表面位置真值。
  novel view 的 `spill/hole` 仍只看 alpha。
- 结论：**模型没有真正的 view-dependent color head**；“方向性”来自单相机监督下的
  pose-basis 拟合和遮挡/可见性，而不是 SH/MLP 学到了一个视角函数。

## 2. 冻结 xyz：颜色只对一个相机成立

相机绕转 +60°（同一帧、同一 pose）的渲染：轮廓还在，但侧脸/颈/头发出现灰白、
杂色和颜色错位；没有 xyz 散球问题。典型文件：
`tmp/inspect/orbit_ot-frozen-alpha-cap_60.png`。

跨 197 个抽样 pose 的颜色响应（由 base + 当前 MLP 权重的 color_b 计算）：

| 模型 | 跨 pose 颜色 std p50 / p90 / p99 | 颜色 range p50 / p90 / p99 | MLP 权重 abs p90 |
|---|---:|---:|---:|
| frozen-alpha-cap | 0.268 / 0.490 / 1.027 | 1.593 / 2.832 / 5.589 | 0.459 |
| head-long | 0.109 / 0.292 / 0.508 | 0.665 / 1.672 / 2.928 | 0.188 |
| smooth-tangent | 0.122 / 0.280 / 0.436 | 0.736 / 1.618 / 2.504 | 0.272 |

冻结几何时，MLP/color_b 的跨 pose 颜色幅度明显更大。原因是训练只有一套相机：
模型无法用几何解释 pose 相关的外观差异，就把相机相关的外观写进 pose 颜色基。
正面训练相机下能用 color_b 补齐；换相机时（pose 不变）权重固定，而已被遮挡/未观测的
高斯和 base 颜色暴露出不正确的颜色。根因是 **单相机下的 pose/view 混淆 + 每高斯颜色
的可识别性不足**，不是“MLP 学了一个方向”。

## 3. 放开 xyz：位置漂移在 scale cap 下变成散球

`xyz` 局部偏移 p50（mm；局部 x/y 切向，z 法向）：

| 模型 | 法向偏移 p50 | 切向偏移 p50 |
|---|---:|---:|
| base（无偏移正则） | 6.57 | 10.64 |
| smooth-normal | 2.81 | 11.62 |
| smooth-tangent | 6.13 | 2.70 |
| cap-normal 2mm | 1.79 | 11.38 |
| cap-tangent 2mm | 6.36 | 1.96 |

- 没有一个变体同时把法向和切向压住；smooth/cap 只作用在一个分量上时，另一个分量仍在
  6–11mm；而 scale cap 是 2/1mm，偏移是半径的 3–5 倍以上，新视角就是分离的小球。
- smooth 是**邻域差异**约束，不是绝对锚定；硬 cap 又是参数级（`xyz` 与每个
  `xyz_b` 分别 clamp），不是混合后的总偏移。它们都不能消除“沿射线滑动位置不改变
  训练图像”的歧义。
- 冻结 rotation 使高斯无法重新定向去掩盖漂移；scale cap 让原本靠大高斯糊住表面的
  解暴露出小球。**cap 本身没有制造偏移，它只是让已有偏移可见**。
- 只有单相机 2D RGB/alpha 约束，没有深度/新视角 RGB/表面位置真值；几何位置在
  视线上是欠定的。根因是 **单目几何歧义 + 缺少绝对表面位置约束**。

## 4. 共同的根因

两个方向是同一病态的两个出口：

- 冻住 xyz：自由度转移到 **pose-conditioned 颜色/MLP**，得到“只在训练相机方向正确”的纹理；
- 放开 xyz：自由度转移到 **不可见方向的几何偏移**，得到训练相机下会合、换视角就散的开高斯；
- `scale cap` 和 `rotation 冻结` 都没有改变 3D 可识别性；它们只是改变了误差的表现形式。

## 5. 可验证的下一步（不立即训练）

1. 颜色侧：冻结几何 + 冻结/强正则 `color_b`/`weight_module`，只让 base UV 颜色和
   opacity 学；看跨 pose 颜色幅度是否下降，再判断“侧视灰白”有多少来自 pose 基过拟合。
   真正的修复仍需多视角颜色/纹理约束（单相机下不能凭一个视角确定所有 3D 颜色）。
2. 几何侧：必须**同时**约束法向与切向，并加绝对锚定（而不是只做 smooth 或单轴 cap）；
   可以先试“法向硬边界 + 切向 smooth/硬边界”组合。若仍漂移，说明需要多视角 RGB/深度
   或把高斯限制在 FLAME 表面上（法向偏移冻结）。
3. 不要把 scale cap 当作根因；它把隐藏的几何漂移显示出来，是有用的诊断工具。

诊断图像（相机绕转 +60°，白背景）：
`tmp/inspect/orbit_ot-frozen-alpha-cap_60.png`、
`tmp/inspect/orbit_ot-rf-xyzfree-smooth-tangent_60.png`、
`tmp/inspect/orbit_ot-head-long_60.png`。

## 6. 为什么“刷子”覆盖了很多角度，却不能同时多视角正确

训练帧确实把头转到了 ±73°，从图像空间看每个帧都覆盖了一大片表面。但
**覆盖角度 != 同一个表面点被多视角一致约束**：

1. 每帧的像素颜色只约束最终合成结果；同一射线上的多个高斯没有独立颜色约束。
2. camera 固定、pose 变化时，模型有 `color_b` + `weight_module` 这个
   **pose-conditioned 颜色基**。每个 pose 有一组不同的 MLP 权重，模型可以把
   “这个 pose 在这台相机下看起来是什么颜色”写进 pose 基，而不必把同一套
   texture 写到 base color 上。因此各帧的“刷子”可以各自成立，并不自动合成
   一个跨 pose/跨视角一致的 texture。
3. 没有显式的多视角一致性 loss（也没有深度/新视角 RGB）。各帧只有共享
   base color 这一条弱耦合；pose 基越强，这条耦合越弱。
4. 遮挡/未观测的高斯没有颜色梯度；新视角把它们变成可见层。brush 覆盖的是
   可见轮廓，不是每条视线上的所有 3D 高斯。

因此覆盖大角度的数据对“静态纹理”是有用的，但前提是颜色不能在 pose 基里
分叉；需要把颜色强制回同一个 canonical texture，并补上可见性/多视角约束。

## 7. 如果颜色不随 blendshape 变化会怎样

诊断（不重新训练，只把当前模型的 `color_b` 置零，5 个抽样帧的 head 域 PSNR）：

| 模型 | 原模型 | `color_b=0` |
|---|---:|---:|
| frozen-alpha-cap | 31.55 | 16.55 |
| head-long | 33.06 | 21.08 |

这说明**当前解的颜色主要存在于 pose 基里，base 颜色本身很弱**；不能把这个
16.55/21.08 当成“重新训练一个无 color_b 模型”的结果（base 没有为此训练过），
但它证实现有优化把 pose-dependent color 当成了主要表达。

把颜色强制为静态（`color_b` 置零/移出优化，必要时 `weight_module` 也冻结）后：

- 所有 pose 被迫共享同一张 base texture；如果 `xyz/rotation` 冻结，则
  `xyz_b/rotation_b` 也不参与，MLP 几乎失去作用，可以一起冻结/移除；
- 多帧“刷子”的冲突不能再被 pose 基吸收，必须落到同一个 texel 的颜色上，
  有望改善同一部位跨 camera/pose 的颜色一致性；
- 代价：无法表达表情/姿态相关的颜色（嘴内部、皱纹阴影、光照变化）；训练
  fit 可能变差；
- **不能解决未观测/遮挡颜色**：遮挡层的高斯仍然可能任意着色；新视角仍可能
  暴露未约束的颜色。静态颜色是必要约束，不是充分条件。
