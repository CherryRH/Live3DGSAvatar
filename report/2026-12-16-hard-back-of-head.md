> 配置路径为 2026-12-16 迁移前的旧路径；当前层级是 `regularization.shared` + `regularization.<domain>`。

# crh/my_fit hard：后脑未观测区域与 geometry 分层

## 当前 hard 的关键配置

`configs/tmp/my_fit.yaml` 相对当前 `fit_template` 默认，主要改成：

- 无冻结、无 scale/offset cap、`update_front_only=false`、`outside_alpha=0`、`nv_spill=0`；
- `position.loss.smooth=0.001`（默认 0.0001）；
- `scale.loss.soft=0.01`、`soft_mm=4`；无 scale 硬 cap；
- `color.loss.smooth=0.01`；
- `color.post_step.diffuse=1`、**`residual: true`**；
- **`opacity.constraint.min=0.5`**（全局 opacity 概率下限）；
- 没有 `position/scale/opacity` 扩散，没有 `basis.energy`，`visibility_frames=96`。

## 效果：覆盖有效，外观没有恢复

200 帧 eval（mask 内）：

| 指标 | hard（my_fit） | default_base |
|---|---:|---:|
| PSNR 中位 / 均值 | 31.13 / 31.68 | 31.26 / 31.65 |
| SSIM 中位 / 均值 | 0.9490 / 0.9481 | 0.9482 / 0.9442 |
| LPIPS 中位 | **0.0150** | 0.0168 |
| 锐度中位 | 4.10 | 4.05 |
| haze | 0.0075 | 0.0068 |
| large-angle ±45 覆盖率 | **0.849 / 0.842** | 0.834 / 0.828 |

后脑视角单独看（相机绕转，base pose）：

| yaw | hard unseen-head 覆盖 | default_base unseen-head 覆盖 | hard unseen-neck 覆盖 |
|---:|---:|---:|---:|
| 90 | 1.000 | 0.935 | 0.519 |
| 120 | 0.995 | 0.958 | 0.364 |
| 150 | 0.998 | 0.990 | 0.301 |
| 180 | 0.958 | 0.944 | 0.320 |

- **覆盖确实变好了**：unseen-head 几乎被填满；大角度覆盖也比默认高约 1.5 个百分点。当前最有效的机制是 `opacity.constraint.min=0.5`——它把所有高斯的下限抬到 0.5，孔洞自然消失；`position/color` 正则只是让填充更平滑。
- **但外观没有恢复**：180° 后脑渲染是偏肤色的均匀斑块/头皮，不是头发。hard 里 unseen-head 的 opacity 中位数 0.996（不是单纯卡在 0.5），unseen-neck 中位数 0.5；说明未观测区域仍被前表面的半透明层/pose 颜色残差影响，不能把“没有洞”理解为“学到了后脑”。
- 当前 `color.post_step.residual: true` 会把 `color_b`（pose 颜色残差）扩散到 unseen；这与上一轮“残差先不扩散”的结论相反，也可能是后脑被染成脸色的来源之一。
- 当前配置没有打开 `position/scale/opacity` 扩散、`basis.energy`、全帧可见性；这些新能力对后脑是否有效还没测。

结论：**覆盖目标有效，后脑语义/外观未解决**；当前结果的“无洞”主要来自全局 opacity 下限，而不是后脑观测。

## regularization.geometry 的命名与作用域

确实有歧义，而且是作用域层面的，不只是名字：

- `regularization.geometry` 实际包含 `position/rotation/scale`（几何）+ `color`（外观）+ `opacity`（alpha）+ `basis`（含颜色残差）+ `diffusion`（post-step）+ 共享 UV 图。
- 共享门控的作用域不一致：
  - `skin_offset_mm` 通过 `frame.pw` 作用于位置/旋转/尺度/颜色 pair 项和 `scale_soft`；但**不作用**于 `opacity.constraint.min`、`color.post_step` 扩散、`unseen_color`、`basis_energy`。
  - `geometry.start` 只 gate 正则 loss；`constraint` 每步立刻执行，`diffusion` 用独立的 `geometry.diffusion.start`。
  - `geometry.enabled=false` 会关掉 loss/diffusion，但 `ScaleCap` / `OpacityFloor` 仍由 `TrainSettings` 构造并每步执行。
  - `visibility_frames` 只在 `needs_seen` 时使用；`color.loss.smooth` 现在不依赖它，但 `color.post_step` 会。
- 因此没有“代码静默做错”，但配置层很容易让人误解：比如把 `opacity.min=0.5` 放在 geometry 下，会以为是几何/头壳范围，实际上它是**全局 alpha 约束**，连 neck、unseen 一起抬。
- 建议（单独迁移，不和行为改动混在一起）：
  1. 共享 UV/门控块改名为 `regularization.uv`（或 `shared`）；
  2. `position/rotation/scale/opacity/color/basis` 提到 `regularization` 直属；
  3. 明确 `loss` / `constraint` / `post_step` 三类的启动语义（constraint 不随 `start`/`enabled` 关闭，或显式加开关）；
  4. 若保留 `geometry` 名称，就把 `color/opacity/basis` 移到单独层；不要继续把所有参数域都塞进 `geometry`。

## 后脑还有什么算法可试

按“能实际从当前数据得到什么”排序：

1. **明确它是不可观测问题**：没有后脑观测，任何算法都只能靠先验，不能“恢复”真实头发。先区分目标：A 只补洞，B 生成合理后脑。
2. **覆盖/无洞**：继续用 opacity 下限，但改成 region-specific（只 head/back，或按 visibility）而不是全局 0.5；或者用已有的 `opacity.post_step.diffuse` 做覆盖偏向的扩散。当前全局 0.5 会污染 neck、让前表面也偏半透明。
3. **避免虚假补偿**：`update_front_only` 或 `frontface` 剔除背面可防止后表面通过前表面半透明层接收梯度；但它会把洞露出来。适合“fit 前表面 + 独立后脑层”，不适合单独追求无洞。
4. **后脑外观先验**：
   - 用可见头发颜色/纹理做 hair shell（head-rigid）铺到后脑，而不是继续让 FLAME 头皮继承脸色；
   - 给后脑/头顶一个独立的 hair Gaussian 层，冻结 fit 的头前层；对应 growth 方向，而不是当前 fit 的全局 opacity floor；
   - 如果要“合理头发”而不是“无洞”，需要生成式先验（多视角/单图生成后视图/3D-aware diffusion）或额外数据；单图约束本身不可辨识。
5. **当前代码里可以先做的低风险实验**：把 `color.post_step.residual` 改回 false（只扩散 base）、`visibility_frames` 改全帧、打开 position/scale/opacity 扩散、加 `basis.energy`；这些能检验后脑颜色/几何扩散，但不会凭空产生头发。
6. **不建议**：继续加大全局 opacity 下限来“看起来无洞”；那只是把未知区域变成不透明的先验，侧转/后转会暴露为肤色/灰雾。

## 复现与产物

- 当前 hard：`avatars/crh/hard/eval/fit/2026-12-16T11-49-48_stratified`
- default 基线：`avatars/crh/default_base`
- 后脑 180° 渲染：`tmp/inspect/hard-back-180.png`、`tmp/inspect/default_base-back-180.png`
