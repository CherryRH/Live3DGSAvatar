# 纯头壳纹理：冻结局部变换 + alpha 开启 + scale cap（user-01）

## 设置

- 数据/头域：`user-01-ot`，`mask.kind=head`（FLAME ring=5，dilate=0）
- alpha 开启：`alpha_weight=0.2`，`mask.outside_alpha=0.1`，默认 novel view spill=0.05
- 冻结：`xyz` / `xyz_b`、`rotation` / `rotation_b`
- scale cap：切向 2mm / 法向 1mm
- 几何正则：冻结后 offset/normal/basis 类项没有梯度，显式置 0；只保留
  `uv_diffuse=1.0`。**没有启用** `scale_smooth/scale_soft`。
- 3000 步（`configs/instances/head_frozen_alpha_cap.yaml`），patience 不改
- avatar：`avatars/user-01-ot/ot-frozen-alpha-cap`

## 结果（200 帧 stratified，head 域）

| 模型 | alpha | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 锐度/原图 | alpha>0.5 覆盖 |
|---|---|---:|---:|---:|---:|---:|
| head-long（几何自由） | on | **34.61** | **0.9539** | **0.0202** | 0.862 | 99.3–99.7% |
| frozen-alpha-cap（冻结） | on | 30.35 | 0.9212 | 0.0275 | 0.94 | 97.3–99.4% |
| frozen-cap（冻结） | off | 30.47 | 0.9245 | 0.0251 | 0.895 | 84.1–94.2% |
| frozen-nocap（冻结） | off | 30.63 | 0.9274 | 0.0258 | 0.845 | 85.2–94.6% |
| free-alpha-cap（不冻结，几何项同样置 0） | on | 30.67 | 0.9179 | 0.0410 | 0.86 | 98.8–99.9% |

按 yaw（frozen-alpha-cap vs head-long）：0–15° 34.56 vs 37.16；15–30° 29.43 vs 33.31；
30–45° 28.94 vs 32.21；45–60° 29.87 vs 34.43；≥60° 30.13 vs 34.82。冻结后侧视角
普遍低约 4 dB。

## alpha on 的作用

| 高斯区域 | opacity p50 | <0.05 | <0.5 |
|---|---:|---:|---:|
| head 面 | 0.743 | 23.2% | 40.1% |
| 领口/裙边（below ring 5） | 0.003 | 99.1% | 100% |

- alpha on 把整体 head mask 覆盖率从 84–94% 提到 97.3–99.4%；
- 领口裙边高斯确实几乎全部透明；head 面大部分保持参与；
- 残余透明集中在**头顶头发**：head mask 内该区域 8.3% 像素 alpha<0.5、
  20.7% alpha<0.9；整体 head 为 1.8% / 6.2%。这些残余不能归因于“域外”，
  需要单独看是头部 mask 边界、alpha 权重还是冻结几何/scale cap 覆盖不足。

## 结论

1. **同一步数（3000）下，冻结几何没有明显输给几何自由**：冻结的 SSIM/LPIPS
   更好（0.9212/0.0275 vs 0.9179/0.0410），自由的 PSNR/覆盖略好（30.67/98.8–99.9%
   vs 30.35/97.3–99.4%），不同 yaw 互有胜负。**head-long 的 34.61 dB 是 13000 步、
   且没有 scale cap，不能直接归因于“冻结几何”**；训练预算和 cap 都是混淆项。
2. **纯冻结头壳在 3000 步的天花板**：轮廓干净、领口裙边已透明、覆盖率 97–99%，
   但 head 域 PSNR 30.35；残余透明集中在头顶头发（head mask 内 8.3% <0.5），
   整体纹理精细度还不够。
3. **冻结后几何正则基本没有可调空间**：offset/normal/basis 项无梯度，只有
   `uv_diffuse` 在起作用；本次也没有启用 `scale_smooth/scale_soft`。所以这个
   结果测的是“冻结几何 + 尺度/颜色/opacity”的上限，不是几何正则的效果。
4. 下一步若仍坚持冻结，优先考虑增加训练预算或调整 alpha/头发区域；若要研究
   几何正则，必须先放开部分几何（建议先放开 `xyz`，rotation 冻结，配
   offset/近表面约束），否则正则项没有梯度。

## 复现

```bash
./avatar.sh train avatars/user-01-ot/ot-frozen-alpha-cap --stage fit \
  --config configs/instances/head_frozen_alpha_cap.yaml
```

评测：`render_test.py --mask head --mask-dilate 0 --frames 200 --frame-mode stratified`。
