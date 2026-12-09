# 评测

## 1. 指标口径

`evaluation/protocol.py` 是唯一入口：

- GT：RGBA 按 `rgb·alpha + bg·(1−alpha)` 合成，mask = `alpha > 0.5`
  （`data/rgba.py`）；训练/评测/前端共用。
- PSNR：mask 内；SSIM：mask 外置 0 后滤波；LPIPS：full-image；
  锐度：mask 内平均梯度。
- `summarize_quality`：PSNR（全图/mask）、SSIM、LPIPS、锐度。
- `summarize_regions`：头/颈带/躯干分别汇总，写进 `quality.regions`。
  区域掩码是 `前景 ∩ region_masks.npz` 的逐帧权重；全图 PSNR 会被衣服面积主导，
  判断带肩数据是否伤头要看这里。

`render_test.py` 默认评全部留出集（`--frame-mode heldout --frames -1`）；
`--frames N` 只做等间隔抽样，适合快速迭代，不要和全量结果混表。
它用 `evaluation/protocol.py` 的官方指标出报告、对比视频和两张 showcase，
并读取模型目录的 `mask.json`。旧 `eval_work.py` 的快速指标能力已合并到
`render_test.py`（`--lpips-frames`、`--ply`、`--frame-mode heldout`），不再保留
单独入口。

## 2. mask

- 纯头模型：默认 `surface`（FLAME 支撑面 + 外扩）；只对头负责。
- 统一/生长模型：默认 `full`；躯干在 FLAME 外，必须看全图前景。
- 模型没有 `mask.json` 时，`render_test.py` 按拓扑兜底：有 `static_mesh.npz`
  或 `num_detached>0` 就用 full，否则 surface。

不要在同一个表里混用 surface 与 full 的数字：它们的像素域不同。

## 3. 大角度

`render_test.py` 默认输出两张 showcase：

- `showcase.png`：**camera yaw**，相机绕模型转（整体旋转；见 `tracking/view_turn.py`）；
- `showcase_head_turn.png`：**head yaw**，同一组 yaw 的**转头**。转头使用
  `PoseDriver.turn(..., neck_skin=False)`，修改 blend 的 `[100:106]` rot6d，
  与数据集 GT 的整头转头语义一致，不使用颈部 LBS/蒙皮接口。

拼图内标签会明确写 `camera yaw` / `head yaw`；多模型时分别写
`showcase_<work>.png` 和 `showcase_head_turn_<work>.png`。

`perf.large_angle`（默认 ±45°）只做无 GT 的几何/感知代理：

| 字段 | 含义 |
|---|---|
| `coverage` / `hole` | FLAME 表面内 alpha 覆盖/空洞 |
| `outside` | 实心像素落在 FLAME 表面外的比例（头发/肩/漂浮，需目视） |
| `haze` | 白底上半透明暗像素占比 |
| `sharp` / `sharp_rel` | 表面内平均梯度及相对正脸比 |
| `area` | 剪影面积 |

`outside` 不参与总分：头发本来就在 FLAME 表面外，把它当“漂浮”会误伤。
无 GT 的综合分只能做诊断，不能替代留出集指标或目视检查。

## 4. 留出集与选模

- 留出集统一取末尾 `train.pipeline.test_ratio`；
- 验证集与最终报告集是同一批帧；
- `model_best` 按组合分 `PSNR + ssim·SSIM + lpips·(1−LPIPS)` 选，
  绝对值偏乐观；跨版本比较必须用同一选择规则、同一步数/LPIPS 启用点；
- 报告写 `best_metric_name`、`params`、模型结构、mask 与数据帧范围。

## 5. 报告

`report.json` 至少包含：

- `quality`：PSNR/SSIM/LPIPS/锐度、`regions`（若有区域掩码）；
- `perf`：吞吐/显存/大角度代理；
- `params`：命令、模型/数据路径、帧模式与实际帧号、背景、批大小、
  解析后配置、Python/torch/CUDA/GPU；
- `provenance`：git commit/dirty、模型 sha256、metric version、mask 定义。

`--save-video` 才写视频；默认只出报告、`showcase.png` 与
`showcase_head_turn.png`。

## 6. 区域指标

`region_masks.npz` 由 `build_dataset` 自动生成（缺失时评测会自动补全），用于区域拆分
（头/颈带/躯干）。训练侧有两套区域语义：

- `growth`：数据侧区域掩码（按图像行），作为区域 L1 的权重；
- `unified`：渲染导出的 ownership，不读数据侧掩码。

区域权重与接缝参数用代码默认；评测只读 `region_masks.npz`。
