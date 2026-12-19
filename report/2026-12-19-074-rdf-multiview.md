# 074 全视角 RDF 跟踪与多相机复评

## 结论

按用户要求，把 16 台相机都送入 RDF 多视角跟踪（stock FLAME，**不使用**
GaussianAvatars static_offset），重建 `datasets/074`，从零重训 fit 并复评：

- 训练仍是 camera 8、351 帧；测试 16 台相机、每台 200 帧（数据里是 351 帧）。
- 16 相机 PSNR 中位/均值 **23.29 / 24.09 dB**，SSIM **0.6947 / 0.7118**，
  LPIPS **0.0819 / 0.0963**。
- camera 8：`PSNR(mask) 34.38 dB`，`PSNR(full) 16.99 dB`，SSIM 0.9412，
  LPIPS 0.0338。
- fit 训练 8000 步，最佳验证 37.54 @6999，训练 380 s。

对比：

| 数据/模型 | 16 相机 PSNR 中位/均值 | SSIM 中位/均值 | LPIPS 中位/均值 |
|---|---:|---:|---:|
| camera 8 单目 RDF fit（上一次） | 14.75 / 16.38 | 0.4452 / 0.4990 | 0.1439 / 0.1428 |
| 16 视角联合 RDF fit（当前） | **23.29 / 24.09** | **0.6947 / 0.7118** | **0.0819 / 0.0963** |
| 旧 NeRSemble static_offset fit（历史） | 22.73 / 23.12 | 0.7045 / 0.7217 | 0.1134 / 0.1328 |

多视角 RDF 把“其他视角没有被跟踪”的缺口补上了：同一套 stock FLAME 几何
（没有 static_offset）现在由 16 台相机共同约束，侧向相机不再像单目 RDF 那样
立刻崩掉。旧 static_offset fit 的数字来自旧的头发壳/mask，不能严格对比；
当前 fit 仍只监督 head mask，`PSNR(full) 16.99`，头发/衣服没有得到主要监督。

## 多视角跟踪

- 输入：16 台相机的原始 RGB images（无 alpha、无 `flame_param`、无 static_offset）。
- RDF：`vitb` 推理 16 台（共 16×351 帧），再用 `GNFlameOptimizer.fit_sequence_mv`
  联合拟合一份 shared identity/x/verts；没有对每台相机单独保存一套 3D 结果。
- 跟踪结果：`tmp/rdf_074_multiview.npz`（351 帧 shared x/verts、16 台 K/w2v）。
- 相机标定：source `transforms.json`；拟合时给每台相机自己的 `IntrinsicsCamera`。
- 训练/测试：camera 8 训练；16 台相机测试共享同一份多视角 RDF
  mesh/blend_weight，各用自身 `K/w2v`。

## 当前数据集与产物

```text
datasets/074/
  images/               351 帧 camera 8
  render_inputs.npz     shared multi-view RDF stock FLAME
  rdf_tracking.npz      多视角 RDF 原始 x/verts
  head_masks.npz
  surface_masks.npz
  fg_masks.npz          新：GT alpha 前景（当前 fit 未使用）
  test/                 16 台相机，各 351 帧
```

旧 camera-8 单目 RDF 数据集保留在 `datasets/074_cam8_head/`，对应模型/评测
快照在 `tmp/inspect/model_fit_cam8_head.ply`、`tmp/inspect/eval_fit_cam8_head/`；
当前 `avatars/074/front` 是多视角 RDF fit，无 repair。

## 关于 mask/fg 的现状

本次复评仍使用当前 fit 模板的 `mask.kind=head`，目的是隔离“只改跟踪视角”的
变量。用户提出的 GT 前景 mask 已经实现为新的 mask kind：

- `MASK_FG = "fg"`；`fg_masks.npz` 从数据集图像的 alpha（NeRSemble 的
  `fg_mask`）生成，不经过 FLAME/RDF 几何。
- `build_dataset`/`ensure_dataset_assets` 会生成 fg 资产；训练/评测可用
  `mask.kind=fg` 显式选择。
- 当前 `datasets/074` 的根和 16 台测试相机都已生成 fg mask，但当前 fit 仍是
  `head`，还没有用 fg 重训。

因此下一步的路线问题是：是否把 fit 的 mask 切到 `fg`（GT 前景）并重训，以及
fg 是否要包含衣服/躯干；这会改变监督域，不能和当前 head-mask 指标直接对比。
