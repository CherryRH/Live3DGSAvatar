# 074 生成视频独立重建验证：±90° 作为单独数据集训练 fit

## 做法

按用户建议，直接用现有 `build_dataset --video` 构建独立数据集，不写新的
数据集格式，也不把生成帧塞进 074/front 的 repair。生成视频里 >90° 的背面
帧不进入训练；但“直接丢掉背面帧”会让视频在 +90° → -90° 之间发生跳变，
RDF tracking 会失稳。这里做了三段连续扫描：

```text
0..48（正面 → +90°）
47..0（+90° → 正面）
144..191（-90° → 正面）
```

共 145 帧，全部在 ±90° 内，首尾是正脸，RDF 连续跟踪成功。实际唯一姿态为
97 帧，另外 48 帧是回扫。源视频是 24 fps，构建时显式 `--fps 24`，避免
默认 30 fps 重复插帧。

同时用 `--head-factor 1.4` 而不是默认 2.75：源视频宽 720，默认 2.75 会裁成
1400 方形并补边，补边会被 matte 保留成底部白条；1.4 裁成约 709 方形，
不补边。这个白条是裁剪 padding，不是抠像失败。

数据管线全部用现有入口：

```text
videos/074/074_generated.mp4
  → build_dataset --video --fps 24 --head-factor 1.4
  → prepare_video 裁头 + BiRefNet matte（保留衣服）
  → RDF 跟踪 145/145 帧
  → datasets/074_video_pm90_sweep（512×512，render_inputs.npz）
```

独立数据集：

- `datasets/074_video_pm90_sweep/`：145 帧，512×512，独立 RDF mesh/
  blend_weight、K/w2v、surface/head masks。
- 源视频为 Seedance 2.0 Lite；RDF 在 ±90° 范围内逐帧成功；超过 ±90° 的
  全量视频 RDF 在背面帧直接失败（`cv2.resize` 空框），和用户的观察一致。

## 训练

独立 avatar：`avatars/074_video_pm90_sweep/front`，fit 从 0 初始化，
`configs/tmp/my_fit.yaml`（当前 clean fit 模板，full mask、front-only、
scale 约束、color 扩散关闭）。

- 8000 步早停（最佳 6999，monitor score 39.27），334 s。
- 训练集评测（145 帧，stratified）：
  - PSNR(mask) **34.77 dB**
  - PSNR(full) **23.87 dB**
  - SSIM(mask) **0.9576**
  - LPIPS **0.0826**

结论：**3DGS 能在 ±90° 范围内把生成视频里的头/发/胡须基本复现出来**；
PSNR(mask) 34.8、SSIM 0.958，视觉上正脸/±90° 侧脸的头发、耳朵、胡须和
衬衫轮廓都能还原。作为 3DGS 重建，这条数据是成立的。

## 仍需注意

- 生成视频只有 ±90°；背面没有 GT，也没有 RDF 数据，独立 fit 不能证明
  360° 背面正确。showcase 中 novel head yaw 周围仍出现白色漂浮物；
  这批生成数据集里 `alpha>127` 且 RGB>200 的源像素中位数只有 1 个
  （最大 6 个），**不是源帧里的白底/抠像残留**，而是 fit 仍使用
  `update_front_only=true`、showcase 渲染全部高斯时的背面/未观测高斯；
  若要 360° 干净，需要训练后表面或换 frontface 展示口径。
- 这套独立 fit 的 identity/坐标与 074 不同（RDF 自己拟合的 identity、
  自己的相机），不能直接把模型合并回 074；它验证的是“生成视频可以
  作为独立 3DGS 数据训练”，而不是“已得到的生成模型能直接当 074 的后脑
  GT”。
- 之前直接塞进 repair 的 ±90 标签没有与当前模型形变一一对应，确实是
  另一份 GT 在冲突；这次独立 fit 不做这种混采。

## 产物

- 数据集：`datasets/074_video_pm90_sweep/`
- avatar：`avatars/074_video_pm90_sweep/front/`
- 最终模型：`avatars/074_video_pm90_sweep/front/models/model_fit.ply`
- 评测/展示：`avatars/074_video_pm90_sweep/front/eval/fit/2026-12-19T20-58-04_stratified/`
- 构建日志：`tmp/build_074_video_pm90_sweep.log`
- 训练日志：`tmp/fit_074_video_pm90_sweep.log`

另外保留的中间尝试（不作为结果）：

- `datasets/074_video_pm90` / `avatars/074_video_pm90`：手工对齐到 074 camera
  的 550×802 版本，带 warp padding 白条；fit PSNR(mask) 35.14，但底部白条
  是裁剪/对齐产物。
- `datasets/074_video_pm90_head` / `avatars/074_video_pm90_head`：从
  ±90° 帧直接跳过背面构造的不连续视频；RDF 失稳，fit 只有 17 dB，舍弃。
- 全量 360° 视频经 `build_dataset --video` 的 RDF 在背面帧失败，证明不能
  把背面帧交给 RDF；本次只保留可跟踪的 ±90°。
