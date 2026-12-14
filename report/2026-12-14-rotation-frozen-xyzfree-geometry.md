# rotation 冻结 / xyz 放开：法向-切向 smooth 与硬边界对照（user-01）

## 设置

- head 精确 mask（ring=5，dilate=0）、alpha on、scale cap 2/1mm
- **rotation / rotation_b 冻结**，`xyz / xyz_b` 放开
- 3000 步，patience 不改；串行
- 几何项统一：`skin_offset_mm=0`、`offset_smooth=0`、`uv_diffuse=1`，
  其他几何项 0；只改变下表的法向/切向项
- 法向/切向按局部切空间：`xyz` 的 z 为法向，xy 为切向

| 变体 | 偏移正则 | 配置 |
|---|---|---|
| base | 无 | `head_xyzfree_base.yaml` |
| smooth-normal | `offset_smooth_normal=3e-4` | `head_xyzfree_smooth_normal.yaml` |
| smooth-tangent | `offset_smooth_tangent=3e-4` | `head_xyzfree_smooth_tangent.yaml` |
| cap-normal | `offset_cap_normal_mm=2` | `head_xyzfree_cap_normal.yaml` |
| cap-tangent | `offset_cap_tangent_mm=2` | `head_xyzfree_cap_tangent.yaml` |

## 结果（200 帧 stratified，head 域）

| 变体 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 锐度/原图 | 法向偏移 p50 | 切向偏移 p50 | alpha 洞均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base（无正则） | 29.72 | 0.9095 | 0.0426 | 0.886 | 6.57 | 10.64 | 0.66% |
| smooth-normal | 30.38 | 0.9105 | 0.0404 | 0.866 | 2.81 | 11.62 | 0.65% |
| smooth-tangent | **31.02** | **0.9174** | **0.0373** | 0.860 | 6.13 | 2.70 | 1.16% |
| cap-normal | 29.71 | 0.9064 | 0.0412 | 0.892 | 1.79 | 11.38 | 0.63% |
| cap-tangent | 30.43 | 0.9121 | 0.0379 | 0.867 | 6.36 | 1.96 | 1.16% |

参考（同样 3000 步，除非标注）：

| 模型 | PSNR | SSIM | LPIPS | 说明 |
|---|---:|---:|---:|---|
| frozen-alpha-cap | 30.35 | 0.9212 | 0.0275 | rotation+xyz 都冻结 |
| free-alpha-cap | 30.67 | 0.9179 | 0.0410 | rotation+xyz 都放开、无几何正则 |
| head-long | 34.61 | 0.9539 | 0.0202 | 13000 步、几何自由、无 scale cap |

## 结论

1. **rotation 冻结 + xyz 放开，如果不加偏移正则，比 xyz 也冻结更差**：
   PSNR 29.72 vs 30.35，LPIPS 0.0426 vs 0.0275。偏移自由度需要正则约束。
2. **smooth 正则明显优于硬边界**：
   - 法向 smooth：PSNR +0.66 dB；
   - 切向 smooth：PSNR +1.30 dB；
   - 法向 cap：PSNR -0.01 dB（基本无效）；
   - 切向 cap：PSNR +0.70 dB。
   硬 cap 只截断尾部（p90 被压住），smooth 能改变整个邻域分布。
3. **切向比法向更关键**：初始 xyz 偏移中切向 p50 10.64mm、法向 6.57mm；
   切向 smooth 把切向降到 2.70mm，法向基本不动，收益最大；法向 smooth
   只降法向，收益较小。
4. **覆盖与感知有 tradeoff**：切向 smooth/cap 把 head alpha 洞均值从 0.66%
   提到 1.16%，但改善 PSNR/SSIM/LPIPS；不过相对 xyz 冻结模型，所有
   xyz-free 变体的 LPIPS 仍更差（0.0373+ vs 0.0275），说明 3000 步内放开
   xyz 的感知收益还没盖过几何漂移的代价。head-long（13000 步）说明训练
   预算仍是主要混淆项。
5. 已验证 rotation 四元数在所有变体中保持单位旋转（|w|min=1.0），xyz 确有更新。

## 复现

```bash
./avatar.sh train avatars/user-01-ot/ot-rf-xyzfree-base --stage fit \
  --config configs/instances/head_xyzfree_base.yaml
# 对应替换 config 和目录名即可复现其余四个变体
```
