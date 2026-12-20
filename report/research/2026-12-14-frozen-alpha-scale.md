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
   且展示图里颈部出现白色/条纹“围脖”，两侧有红/绿鬼影。强制所有高斯
   `opacity=1` 后，head mask 内覆盖率在 5 个抽样帧上都恢复到 100%：
   说明这些透明洞是 **opacity 不足**，不是缺少 splat/几何覆盖。开启 alpha
   能把洞填上；但 head mask 含颈管上被衣领遮住的皮肤这一颜色问题，以及
   scale cap 不能消除“围脖”，仍需另行处理。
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

## alpha 覆盖率诊断

对同一组帧（0/192/455/622/3332）在 head mask 内统计渲染 alpha：

| 模型 | alpha>0.5 覆盖 | 透明洞（alpha<0.5） |
|---|---:|---:|
| 旧 fit（surface+16，alpha on） | 99.72–99.96% | 0.04–0.28% |
| head-long（head/0，alpha on） | 99.31–99.71% | 0.29–0.69% |
| frozen-nocap（alpha off） | 85.20–94.65% | 5.35–14.80% |
| frozen-cap（alpha off） | 84.12–94.23% | 5.77–15.88% |

白背景渲染可以直接看到 frozen 模型的洞集中在头发/头皮和侧脸；head-long 没有这些洞。
另外 alpha-on 模型 PLY 里 head 面仍有 60%+ 高斯 opacity<0.05（背面/未观测/冗余），
但 head mask 内覆盖率仍在 99% 以上——**“低透明度高斯多”不等于头壳失效**。
`scale cap` 让 frozen 模型的洞略增（5.4–14.8% → 5.8–15.9%），同时压掉 113mm
的大尺度离群值。把三组模型的所有高斯强制 `opacity=1` 后，5 个抽样帧的
head mask 覆盖率都为 100%（head-long、frozen-nocap、frozen-cap 均是）。
因此**当前洞是 opacity-limited，不是 coverage-limited**；几何冻结本身没有
造成遮盖缺失，下一步应直接用 alpha on 的短对照验证冻结几何 + cap。
