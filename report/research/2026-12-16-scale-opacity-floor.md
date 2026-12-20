> 配置路径为 2026-12-16 迁移前的旧路径；当前层级是 `regularization.shared` + `regularization.<domain>`。

# crh 默认配置：scale/opacity 下限与低值区域

## scale 三项的区别

- `scale.loss.smooth`（权重）：UV 邻域 `log(scaling)` 的平方差。只要求相邻
  高斯大小接近；不设任何绝对上下界，整片一起变大/变小不罚。
- `scale.loss.soft`（权重）+ `scale.loss.soft_mm`（阈值，毫米）：**切向尺度**
  的软上界。只罚 `relu(tangent_max_mm - soft_mm)^2`；不是硬投影，不作用法向，
  也没有下界。`soft=0` 时 `soft_mm` 不产生任何作用。
- `scale.constraint.tangent_mm` / `normal_mm`：硬上限；新增
  `min_tangent_mm` / `min_normal_mm` 为硬下限，每步直接投影 `exp(scaling)`。

## 新增下限

`ScaleCap` 扩展为上下限投影（切向/法向分别；`0`=无限制），新增
`OpacityFloor`（probability 转 logit 后投影下限），均挂在 `constraint`，
并加入 `post_step`/扩散后的重投影。配置：

```yaml
regularization:
  geometry:
    scale:
      constraint:
        min_tangent_mm: 0.05
        min_normal_mm: 0.05
    opacity:
      constraint:
        min: 0.001
```

## 低值区域（默认配置）

`default_base` 是当前 `fit_template.yaml` 默认参数的 fresh 训练（10000 步）。
它里面：

| 低值定义 | head | neck | 总数 |
|---|---:|---:|---:|
| 最薄 scale 轴 < 0.05 mm | 1839 | 8 | 1847 |
| opacity < 0.01 | 25321 | 6832 | 32153 |
| opacity < 0.001 | — | — | 6081 |

- **scale 主要不是整体尺度趋零**，而是最薄轴各向异性压扁；集中在头部
  五官细节（眼镜框/眼周/嘴/鼻/发际），颈部几乎没有。
- **opacity 才是大面积趋零的参数**：头部约一半行 <0.01；颈部几乎全部
  （median 0.0033）。这是默认 head mask 只给头、且 `head` 环本身不包含
  颈部的结果。
- 同一现象在 `base`（旧默认）上更明显：scale<0.05 的 585 行中 582 行在
  head；opacity<0.01 的 28801 行中 neck 6683 行、head 22118 行。

## 下限实验（默认配置）

| 模型 | 改动 | 步数 | PSNR 中位 | SSIM 中位 | LPIPS 中位 |
|---|---|---:|---:|---:|---:|
| `default_base` | 当前模板默认 | 10000 | 31.26 | 0.9482 | 0.0168 |
| `default_floor` | scale 下限 0.05 / opacity 0.001 | 6000 | 30.02 | 0.9349 | 0.0210 |
| `default_norm` | + `smooth_normal=3e-4` | 6500 | 30.21 | 0.9377 | 0.0225 |

- 下限是硬约束，不是软先验。`default_floor` 早停在 6000；它把
  `default_base` 中 6k 个 opacity<.001 的行中的一部分留在 0.001，
  最终最佳模型仍有 4639 行 opacity 在下限（head 3874 / neck 765），
  306 行 scale 在下限（几乎全在 head）。PSNR/SSIM 明显下降。
- `default_norm` 只加了一个法向位移平滑；几何确实更平滑
  （头部 offset 邻居差 p50/p90 1.53/24.55→1.06/19.01 mm），
  large-angle ±45° 覆盖率从 0.834 升到 0.835（相机绕转 +45° 0.827→0.829），
  但 PSNR/SSIM/锐度
  下降，LPIPS 中位 0.0168→0.0225。
- 结论：**“保 3D”的几何指标和“像原图”的指标在这组权重下冲突**。
  下界本身不是免费的；要把它当中性先验，需要先降低下限值/缩小作用域，
  或只对特定方向（如 neck）生效。

## 下一步（默认配置逐步加正则）

从 `default_base` 出发，按单变量逐步加、每步比较 PSNR/SSIM/LPIPS、novel-view
覆盖、offset 邻居差和基础 alpha 形状：

1. `smooth_normal` 已经测 3e-4（偏强；建议下一轮试 1e-4 或只作用于
   neck/侧脸）。
2. 再测 `color.loss.smooth`（上一轮 0.05 偏强，建议先 0.005–0.01）。
3. 再测 `position/scale/opacity` 扩散（`visibility_frames` 与 `seen` 口径先固定）。
4. 再测 `basis.energy`（先 0.003–0.005，color 权重保持）。
5. 下限作为单独约束层放在最后，且先用更小值或 root 子集。

配置在本地 `configs/tmp/default_base.yaml`、`default_floor.yaml`、
`default_norm.yaml`；模型在 `avatars/crh/default_*`。

## 参考

- 上一轮四项一起开的对照：[2026-12-15-smooth-regularizers.md](2026-12-15-smooth-regularizers.md)
