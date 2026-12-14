# 冻结几何 + 关闭透明度监督：scale cap 对照（user-01）

## 设置

- 数据/头域：`user-01-ot`，`mask.kind=head`（FLAME 颈部顶点环 ring=5，dilate=0）
- 每轮 3000 步（`configs/instances/freeze_noalpha_*.yaml`），**patience 不改**
- 冻结：`xyz` / `xyz_b`、`rotation` / `rotation_b`（在 FLAME 表面上的高斯只学
  颜色、不透明度、尺度、MLP）
- 关闭透明度监督：`alpha_weight=0`、`mask.outside_alpha=0`、
  `novel_view.spill_weight=0`、`hole_weight=0`
- 尺度：A 不限制；B 切向 2mm / 法向 1mm（`ScaleCap` 每步投影）
- 从 `init` 起训（`avatars/user-01-ot/ot-frozen-nocap`、`ot-frozen-cap`）

## 结果（200 帧 stratified，head 域）

| 模型 | 冻结几何 | 无 alpha | scale cap | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 锐度/原图 | 尺度 > cap | 最大尺度(mm) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| head/0 fit（alpha on，参考） | 否 | 否 | 否 | 34.61 | 0.9539 | 0.0202 | 0.862 | — | ~7 |
| `ot-frozen-nocap` | 是 | 是 | 否 | 30.63 | 0.9274 | 0.0258 | 0.845 | 33.9% | 113 / 65 / 49 |
| `ot-frozen-cap` | 是 | 是 | 是 | 30.47 | 0.9245 | 0.0251 | 0.895 | 0% | 2 / 2 / 1 |

冻结验证：两个模型的 `xyz` 偏移都是 0、`rotation` 四元数为单位旋转（均按 PLY 检查）。

## 观察

1. **冻结几何 + 关闭 alpha 会明显掉质量**：head 域 PSNR 34.61 → 30.63，
   且展示图里颈部出现白色/条纹“围脖”，两侧有红/绿鬼影。原因不只是缺少
   alpha 监督，还包括：head mask 包含颈管上被衣领遮住的皮肤，冻结几何又让
   这圈无法通过偏移修正；scale cap 不能消除它。
2. **scale cap 的主要作用是大尺度离群值**：不限制时 33.9% 的高斯超过 2/1mm，
   最大切向尺度 113mm；加上 cap 后全部落在 2/2/1mm 内。视觉上 cap 版本更锐
   （锐度比 0.845 → 0.895），LPIPS 略好（0.0258 → 0.0251），但 PSNR/SSIM
   略低（30.63/0.9274 → 30.47/0.9245）。
3. 结论：**先解决头域边界/领口和 alpha 的定义，再谈 scale cap**。在
   “冻结 xyz/rotation + 无 alpha”下，scale cap 只能压离群高斯，不能解决头壳
   边缘的围脖/鬼影；需要把 alpha 监督和几何约束分开做对照。

## 复现

```bash
./avatar.sh train avatars/user-01-ot/ot-frozen-nocap --stage fit \
  --config configs/instances/freeze_noalpha_nocap.yaml
./avatar.sh train avatars/user-01-ot/ot-frozen-cap --stage fit \
  --config configs/instances/freeze_noalpha_cap.yaml
```

评测为 `render_test.py --mask head --mask-dilate 0 --frames 200 --frame-mode stratified`。
