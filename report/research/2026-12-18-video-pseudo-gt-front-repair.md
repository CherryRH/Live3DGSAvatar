# Seedance 360° 视频作为 front repair 伪GT

> **历史实验**：随后用户清掉了旧 `datasets/074`、旧 `avatars/074` 和
> `models`，并决定当前 074 从原始 images 用 RDF 重建 stock FLAME 头壳；
> 旧的 static_offset 数据集和本报告的 `front/repair` 均不再是当前产物。
> 当前状态见 [`report/research/2026-12-19-074-rdf-images-only.md`](2026-12-19-074-rdf-images-only.md)。

## 结论

`sample` 阶段已移除，语义分区资产 `data/flame_regions.py` 保留为分析工具。
用户提供的 Seedance 2.0 Lite 视频 `videos/074/074_generated.mp4` 已作为
repair 的**外部伪GT**训练 `avatars/074/front` 的 repair，**不调用 SyncFix**。

最终 `front/repair` 用 **head-turn** 语义（不是相机绕转）训练：

- 16 相机测试（3200 帧）PSNR 中位/均值 **23.27 / 24.19 dB**，SSIM
  0.7031 / 0.7239，LPIPS 0.1071 / 0.1233。
- 对比：fit 为 22.73 / 23.12 dB、SSIM 0.7045 / 0.7217、LPIPS
  0.1134 / 0.1328；旧 SyncFix repair 为 23.25 / 23.90 dB、SSIM
  0.6955 / 0.7142、LPIPS 0.1078 / 0.1231（旧 repair 来自更早的 fit，
  不是严格同起点）。
- 360° 视角：fit 的背面是透明壳（能看到内部眼球/牙齿）；head-turn repair
  侧后/背面已变成头发，但仍有一些白色破洞（见下）。

因此：**视频伪GT对未见前向相机有小幅提升，且明显改善了 360° 背面观感；
但还没有达到“非常好”**。仍缺少头发体积/覆盖，也没有后脑 GT 可量化。

## 视频与伪GT

- 源视频：`videos/074/074_generated.mp4`，720×1280、24 fps、193 帧、8.04 s。
  约 192 帧完成一圈 360°；已确认第 0 帧为正面。
- base frame：数据集 frame 0（与生成视频第 0 帧对齐）。用 InsightFace
  5 点 landmark 求一个 2D similarity（生成 frame 0 → 数据集 frame 0），
  把生成帧缩放到 550×802；人脸/身体外区域用白色背景键生成 alpha。
- 采样：每 3 帧取一帧，排除眨眼窗口 9–13 和 179–183，共 60 张。
  标签格式 `yaw±NN_pitch+0_roll+0_frame00000.png`。
- 白背景 alpha 阈值：max-channel 与 255 的差 ≥12 为前景。训练时再与
  FLAME 表面 mask 相交，所以衬衫/水印/背景不会参加光度监督。
- 两套标签：
  - `data/repairs_video/repairs`：按相机绕头理解，`label yaw = -visual yaw`。
  - `data/repairs_video_head/repairs`：按头/身体转动理解，`label yaw = visual yaw`。

视频到底更接近哪种运动，用 FLAME 5 点 landmark 做了对照（视觉 yaw +45°/+90°）：

| 运动假设 | +45° 平均 landmark 误差 | +90° 平均 landmark 误差 |
|---|---:|---:|
| `head`（`driver.turn`） | 21 px | 42 px |
| `orbit`（相机绕转） | 182 px | 287 px |

所以当前视频用 `motion=head`。`motion=orbit` 保留给真正的相机轨道视频；
两种运动由 `supervision.repair.motion` 控制。

## 训练

配置：

```yaml
# configs/tmp/video_repair_head.yaml
supervision:
  repair:
    source: external
    external_dir: avatars/074/front/data/repairs_video_head/repairs
    motion: head
```

其余沿用 `configs/repair_template.yaml`：从 fit warm start、batch 8、
`repair.per_batch=2`、`lr_scale=0.2`、repair `schedule=ratio`、末权重 0.2。
不用 SyncFix，也不重新生成修复图；`ensure_repairs` 只校验外部目录。

两次实验：

| 运行 | 运动 | 早停步数 | 最佳 monitor PSNR | 16 相机 PSNR 中位/均值 |
|---|---|---:|---:|---:|
| orbit 标签 | `orbit` | 4500 | 37.82 @3499 | 23.53 / 24.50 |
| head 标签（最终） | `head` | 7500 | 38.54 @6499 | 23.27 / 24.19 |

orbit 版前向指标更高，但 360° 背面出现透明壳/内部眼球，不能作为最终结果。
head 版 monitor 与 360° 观感都更合理，最终保留在 `front`。

## 视觉

- [head 版：pseudo-GT / fit / repair 的 0°/90°/180°/270°](../../tmp/inspect/video_vs_fit_repair_head.jpg)
- [orbit 版对照](../../tmp/inspect/video_vs_fit_repair_orbit.jpg)
- [生成视频抽帧](../../tmp/inspect/074-sdw-generated-sheet.jpg)

head 版背面已经有头发纹理，但背面/侧后仍有白色破洞；这些区域主要是
FLAME 表面之外的头发体积，当前监督仍以 FLAME 表面与 repair mask 的交集为主。

## 文件与复现

- 伪GT构建：`tmp/build_video_repairs.py`
- 运动判定：`tmp/compare_motion_landmarks.py`、`tmp/fit_headturn_yaw.py`
- 训练配置：`configs/tmp/video_repair_head.yaml`（最终）、
  `configs/tmp/video_repair.yaml`（orbit 对照）
- 训练日志：`tmp/repair_video_head_train.log`、`tmp/repair_video_train.log`
- 最终模型：`avatars/074/front/models/model_repair.ply`
- 最终评测：`avatars/074/front/eval/repair/2026-12-18T19-06-56_stratified/report.json`
- 旧 repair 评测快照：`tmp/inspect/074-front-old-repair-eval.json`
- orbit 模型快照：`tmp/inspect/model_repair_orbit.ply`
- 旧 sample 备份：`avatars/074/front/trash/sample-*`（已从活动 profile 移除）

## 限制

- 生成视频由 AI 产生，脸部/头部几何与 FLAME 不是严格同一身份；全局 2D
  对齐只能近似，后脑仍无 GT。
- 60 张伪GT全部用于训练，没有 held-out 相机/帧；16 相机实拍测试只覆盖
  前向弧，不能证明后脑正确。
- 背面白色破洞说明头发体积/覆盖不足；后续可考虑头发体积 mask、加密/
  补高斯、或把视频伪GT作为局部纹理监督而不是整张图。
- head/orbit 的两套语义都保留；未来视频如果是相机轨道，应先用 landmark
  对比选择 `motion`，不要默认 orbit。
- 最终 repair 的 LPIPS 与旧版接近，PSNR/SSIM 只有小幅提升；尚未达到
  “非常好的效果”。
