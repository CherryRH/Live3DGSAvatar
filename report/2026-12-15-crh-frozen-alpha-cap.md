# crh：冻结几何 + alpha 开启的表面覆盖

## 设置

- 新建 `avatars/crh/crh-frozen-alpha-cap`（`avatar init --dataset crh --fit-mask head --fit-mask-dilate 0`）
- 使用 `configs/instances/head_frozen_alpha_cap.yaml`：
  head 精确 mask、alpha on（`alpha_weight=0.2`、`outside_alpha=0.1`）、
  冻结 `xyz/xyz_b/rotation/rotation_b`、scale cap 2/1mm、3000 步、patience 不变
- 串行训练；自动评测 200 帧 stratified

## 主评测

- PSNR（head mask 内）：**27.02 dB**
- SSIM：**0.8876**
- LPIPS：**0.0379**
- 锐度/原图：**0.711**

## 表面覆盖（重点）

对自动评测的 200 帧，head mask ∩ 前景内统计渲染 alpha：

- alpha>0.5 覆盖率：min 98.81%，median 99.88%，mean 99.72%
- 最大透明洞：1.19%

相机绕转（固定帧 0、白背景、按 FLAME head 面投影统计）：

| camera yaw | head-surface coverage |
|---:|---:|
| 0° | 98.41% |
| +45° | 99.77% |
| -45° | 99.99% |
| +60° | 99.31% |
| -60° | 99.84% |

结论：**冻结 xyz/rotation + alpha on 时，crh 的头壳表面覆盖率已经基本完整**
（训练视角和相机绕转都 >98%）；`scale cap` 没有破坏覆盖。
`render_test` 的 `camera_orbit.coverage` 数值较低是因为它按**完整 FLAME surface**
（含领口/裙边）统计，而本模型只负责 head 域，不能用那个字段判断头壳覆盖。

## 仍存在的问题

覆盖完成，但侧脸/头发/眼镜附近仍有灰白或颜色错位，纹理锐度低；这正是已记录的
单相机颜色/光照基欠约束问题（`I-2026-12-15-color-lighting`），本阶段不解决。
下一步可等 NeRSemble 数据到位，在公开多视角/更好光照数据上验证同一套几何冻结
流程；或继续调 alpha/纹理约束。
