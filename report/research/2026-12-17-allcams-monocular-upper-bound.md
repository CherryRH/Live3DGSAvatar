# 074 全相机单目训练集与上限实验（2026-12-17）

## 数据集

`datasets/074_allcams/`（本地，不入库）：

- 训练：16 台相机 × 351 帧 = **5,616 帧**，camera-major。
- 每帧使用真实相机的 `K_frames` / `w2c_frames`；`K`/`w2v` 保留 camera 8 作兼容回退。
- 测试：`test -> ../074/test`，仍是 16 相机、每台 351 帧。
- 来源图像硬链接，避免重复占盘；mask 按帧相机生成（来自各相机原始 mask，
  重签 `render_inputs.npz` 指纹）。

**Tracking 检查**：16 台相机的 `mesh` 与 `blend_weight` 逐帧完全一致，且与
camera 8 训练集相同，所以不需要重跑 RDF；转换脚本遇到不一致会直接报错。
转换脚本：`tmp/build_074_allcams.py`。

## 训练与评测口径

- 模型：`avatars/074/allcams/models/model_fit.ply`（fit 阶段）
- recipe：`configs/tmp/my_fit.yaml`（与 `front` 基线同配置）
- 训练：10,000 步早停，552 s；best validation 33.54 dB @ 8999（监控帧来自全相机）
- 多相机测试：`--frames 200`，16 台各 200 帧；`--no-lpips`
- 基线：`avatars/074/front` 的 fit（camera 8 训练），已有同口径 200 帧评测
- **注意**：全相机数据全部进入训练，因此上限模型在 16 台测试相机上都是**样本内**；
  这是数据覆盖上限，不是泛化结果。`cam_08` 同时在两边训练与测试。

## 结果

| 评测 | 基线 (front) | 全相机上限 |
|---|---:|---:|
| 16 相机 PSNR 中位 | 22.73 | **32.60** |
| 16 相机 PSNR 均值 | 23.12 | **32.63** |
| 16 相机 SSIM 中位 / 均值 | 0.7045 / 0.7217 | **0.8900 / 0.8884** |
| 去掉 cam_08 的 15 相机 PSNR 中位 / 均值 | 21.99 / 22.38 | **32.39 / 32.59** |
| cam_08 PSNR 中位 | **34.32** | 33.69 |

- 16 相机总体 PSNR 中位差 **+9.87 dB**；去掉训练相机 8 后差 **+10.40 dB**。
- 上限模型在 camera 8 上略低于单相机基线（-0.62 dB），但在其余 15 台相机上
  全面提升：说明上限主要由“多相机覆盖”贡献，同时相机 8 被多视角数据分摊。
- 结果文件：
  - `avatars/074/allcams/eval/fit/2026-12-17T23-23-06_stratified/report.json`
  - 基线：`avatars/074/front/eval/fit/2026-12-17T21-25-09_stratified/report.json`

## 实现改动

- `render_inputs.npz` 支持可选 `K_frames [N,3,3]` / `w2c_frames [N,4,4]`。
- `ManifestSource` 把逐帧相机放进 `Batch.K/w2c`；训练/验证/渲染都按帧使用。
- `Scene.K_list/w2c_list`、mask 生成、training visibility、`make_evaluator`、
  `render_test` 根评测都接上逐帧相机。
- `TrainJob.dataset_dir` 现在真正进入 `TrainSettings.data_dir`（此前会被 subject
  推导路径覆盖）。
- 验证：`pytest -q tests/unit` → 600 passed, 2 skipped。

## 下一步

- 这个上限是样本内的；若要估计泛化上限，需要留出部分相机或帧再训练。
- 上限图与基线图的差距主要在 0/1/2/3/14/15 等侧向相机；若继续追单目优化，
  优先检查这些视角的几何/外观而非 camera 8 的数值。
