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

1. **冻结 xyz/rotation 后，纯头壳能得到干净的轮廓和基本覆盖，但纹理质量明显不够**：
   head 域 PSNR 比几何自由的 head-long 低 4.26 dB，SSIM/LPIPS 也退化；差距主要在侧视角。
   当前 alpha on 已把大部分洞填上，剩下的主要不是透明度，而是“没有局部几何自由度”
   导致的侧脸/头发纹理贴合问题。
2. **冻结后几何正则的调节空间很小**：offset/normal/basis 项无梯度；可调的只剩
   `scale_smooth`/`scale_soft`，本次未启用以避免抹平纹理。因此这次结果更像是
   “冻结几何”的上限，而不是“正则不够”。
3. 下一步应分级放开几何自由度，而不是全自由：先放开 `xyz`（或 `xyz_b`）并加
   近表面/offset 限制，`rotation` 先冻结；不够再放开 rotation 并配 `normal_align`。
   alpha 与 scale cap 保持当前设置，作为固定对照。

## 复现

```bash
./avatar.sh train avatars/user-01-ot/ot-frozen-alpha-cap --stage fit \
  --config configs/instances/head_frozen_alpha_cap.yaml
```

评测：`render_test.py --mask head --mask-dilate 0 --frames 200 --frame-mode stratified`。
