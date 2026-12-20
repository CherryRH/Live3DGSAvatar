# 074 从 images-only 的 RDF 头壳重建与 fit

> **已被下一步取代**：该版本的 16 台测试相机共享的是 camera 8 单目 RDF
> 几何，多相机只有 14.75/16.38 dB。随后改为 16 台相机联合 RDF 多视角跟踪，
> 当前结果见 [`report/research/2026-12-19-074-rdf-multiview.md`](2026-12-19-074-rdf-multiview.md)。

## 结论

按用户决定，当前 `datasets/074` 不再使用 GaussianAvatars/NeRSemble 预处理
的 FLAME 参数（`shape`/`expr`/`static_offset`），只把原始 **images** 送
RDF 跟踪；得到的 stock FLAME 头壳写入数据集。旧 `datasets/074`、旧
`avatars/074` 和 `models` 已由用户清理，本次从零重建。

重建后训练了 `front/fit`，结果很清楚：

- camera 8（训练相机）：`PSNR(mask) 33.56 dB`、`SSIM 0.937`、`LPIPS 0.036`
  （200 帧）。头壳在训练视角内成立。
- 16 台相机（每台 200 帧，共用 camera 8 的逐帧 RDF mesh/weights）：
  PSNR 中位/均值 **14.75 / 16.38 dB**，SSIM **0.445 / 0.499**，LPIPS
  **0.144 / 0.143**。除 cam_08 外，侧向相机全部只有约 14–19 dB。
- 对比旧的 NeRSemble 预处理 fit：16 相机 PSNR 中位/均值 22.73 / 23.12 dB。
  旧测试 mask 使用了带 static_offset 的头/发壳，两套数字不能严格对齐，
  但“同一 camera 8 单目训练、其他相机泛化”的差距是真实存在的。

**原因**：当前 head shell 的几何完全来自 **camera 8 的单目 RDF**；单目
RDF 能跟住相机 8 的二维投影，但 3D 深度、身份尺度、头姿不是多视角一致的。
16 台测试相机共用同一套 camera 8 RDF mesh/weights，侧向相机一换视角就暴露
了这层 3D 误差。旧 074 的高多相机指标来自 NeRSemble 的 **16 视角共享跟踪**，
不是单目 camera 8 的跟踪。

因此当前结果不满足“多相机泛化”的要求。下一步需要在 **多视角 RDF 跟踪**
（仍是 stock FLAME，不用 static_offset）和“接受 camera 8 单目头壳”之间
做决定。

## 本次数据集

构建脚本 `tmp/rebuild_074_rdf.py`：

- **训练**：camera 8 的 351 张 RGB images → RDF (`vitb`) offline tracker →
  stock FLAME `verts`（5023）→ 补牙齿（5083）与 `blend_weight`（129）。
- **测试**：16 台相机各 351 帧；共享 camera 8 的 RDF mesh/blend_weight，
  每台相机自己的 `K/w2v` 来自 source `transforms.json`。
- **图像**：RGB 来自 source images，alpha 来自 source `fg_masks`（只用于
  渲染/监督，不参与 RDF 跟踪）；边缘用 `clean_edge_rgb`。
- **相机**：camera 8 与所有测试相机使用 source calibration；没有虚拟相机
  推断。
- **mask**：`head_masks.npz`/`surface_masks.npz` 由 stock FLAME 头壳与各
  相机 `K/w2v` 生成；mask 不含头发包络。
- **没有 static_offset**：`render_inputs.npz` 只有 `mesh/blend_weight/K/w2v/width/height/names`；
  根目录 `rdf_tracking.npz` 保存 RDF 原始 `x/verts`/identity/相机，供复核。

当前根目录：

```text
datasets/074/
  images/               351 帧，camera 8
  render_inputs.npz     RDF stock FLAME mesh/blend_weight + K/w2v
  rdf_tracking.npz      RDF 原始跟踪
  head_masks.npz        stock FLAME 头区域
  surface_masks.npz
  source.json
  test/
    manifest.json
    cam_00/ ... cam_15/ 16 台，各 351 帧
```

RDF 在 camera 8 上的可视化：[正脸/侧面/表情帧的网格叠加](../../tmp/inspect/rdf074cam8_vitb_strip.jpg)。

## fit 训练

从零初始化 `avatars/074/front`，默认 `fit` 模板：

- 10500 步，最佳验证 score 37.59 @9499；训练 544 s。
- 最优 checkpoint：`avatars/074/front/models/model_fit.ply`。
- 自动评测：
  `avatars/074/front/eval/fit/2026-12-19T12-14-43_stratified/report.json`。
- 16 相机测试逐台结果：cam_08 33.56 dB；其余约 14.0–18.9 dB。

fit 的单视角展示见
`avatars/074/front/eval/fit/2026-12-19T12-14-43_stratified/showcase.png`。

## 下一步选择

1. **多视角 RDF（推荐，如果多相机评测必须成立）**：用 16 台相机的 images
   一起做 RDF 多视角跟踪，得到一份 shared stock FLAME head shell；训练仍只用
   camera 8 images，评测仍是 16 台。这样不使用 static_offset，也符合“只把
   images 当原始数据”。代价/语义：跟踪会用到 test 相机的 images；旧
   NeRSemble 074 的 GT 也是多视角跟踪得到的，但这是需要明确的实验协议。
2. **保持 camera 8 单目 RDF**：头壳只在 camera 8 内成立；16 相机评测没有
   泛化意义。如果目标就是 camera 8 单目头壳，可以接受。
3. 重新给单目 RDF 加深度/尺度/身份约束，试图让它多视角一致；难度高，且
   单目本身缺少 3D 证据。

在决定 1 之前不再训练。当前 `front` 只有 fit，没有 repair；旧
`front/repair` 的 SyncFix 模型不在这套新包里。
