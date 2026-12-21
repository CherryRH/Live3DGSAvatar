# 评测

## 1. 指标口径

`evaluation/protocol.py` 是唯一入口：

- GT：RGBA 按 `rgb·alpha + bg·(1−alpha)` 合成，mask = `alpha > 0.5`
  （`data/rgba.py`）；训练/评测/前端共用。
- PSNR：mask 内；SSIM：mask 外置 0 后滤波；LPIPS：mask 外置 0 后比较；
  锐度：mask 内平均梯度。
- `summarize_quality`：PSNR（全图/mask）、SSIM、LPIPS、锐度。
- `summarize_by_yaw`：按 `|yaw|` 分桶（边界 15/30/45/60°，左闭右开）汇总
  PSNR/SSIM，写进 `quality.by_yaw`；同时给出每桶的 `n_pos/n_neg`。
  修复图与其它大角度补全只影响大角度帧，整体中位数会把它平均掉；`n_pos/n_neg`
  用于发现**方向性不对称**（例如修复图一侧缺失时）。

在 avatar 包里评测用 `./avatar.sh eval <dir> [--stage fit|repair]`：产物写
`eval/<stage>/<run>/`，mask 口径取 `profile.yaml::masks[<stage>]`（不再有每模型 `mask.json`）。

**训练用全量帧**（`split.mode: all`），不再留 30% 做留出集；
因此评测衡量的是"重建质量"，不是"对未见帧的泛化"。评测按角度做全面覆盖：

- `--frame-mode stratified`（默认）：按 `(|yaw| 桶 × 正负)` 分层抽样，
  默认预算 `render.stratified_frames`（200 帧）。大角度与左右两侧都会被覆盖；
  **整体指标只覆盖这 N 帧**，与 `quality.by_yaw` 的逐桶数字一起看；
- `--frame-mode all`：评全部帧（量大，适合出最终报告）；`--frames N` 时沿时间轴等距取；
- `--frame-mode head/tail/random`：时间轴切片，只用于调试图；
- `--frame-mode heldout`：旧口径（末尾 `test_ratio`），仅用于复现旧报告。

报告里的 `quality.by_yaw` 给出逐角度桶的 PSNR/SSIM 与左右帧数：整体中位数会被
正脸帧主导，判断"大角度是否变好"必须看这一栏。表情分层的评测集尚未实现。
它用 `evaluation/protocol.py` 的官方指标出报告、对比视频和两张 showcase，
并读取模型目录的 `mask.json`（avatar 包没有这个文件：口径在
`profile.yaml::masks[<stage>]`，`avatar eval` 会显式传 `--mask/--mask-dilate`）。旧 `eval_work.py` 的快速指标能力已合并到
`render_test.py`（`--lpips-frames`、`--ply`、`--frame-mode heldout`），不再保留
单独入口。

## 2. mask

- 纯头模型：可选 `head`（FLAME 颈部顶点环 ring=5 以上，不膨胀）或 `full`（整张图，
  背景权重由 `mask_weight` 决定）；当前模板默认 `full`，只对头负责的模型也可显式
  选回 `head`。
  `head_masks.npz` 是 **FLAME 头部的二维投影轮廓**，不是皮肤/头发分割：
  落在头轮廓内的头发、耳朵会包含在 mask 里，轮廓外的侧后头发、颈以下和
  衣服不包含。模型本身也不是硬裁剪的高斯层，`showcase` 仍是完整渲染。
- `surface`：FLAME 完整可见表面（含肩胸裙边），作为旧口径/对照保留。
- `full`：全图前景。
- 统一/生长模型：默认 `full`；躯干在 FLAME 外，必须看全图前景。
- 模型没有 `mask.json` 时，`render_test.py` 按拓扑兜底：有 `static_mesh.npz`
  或 `num_detached>0` 就用 full，否则 surface。

不要在同一个表里混用 head / surface / full 的数字：它们的像素域不同。

## 3. 大角度

`render_test.py` 默认输出 showcase：

- 纯头模型（FLAME 拓扑）：只出一张 `showcase.png`，标签是 **head yaw**。
  转头使用 `PoseDriver.turn(..., neck_skin=False)`，修改 blend 的 `[100:106]`
  rot6d，与数据集 GT 的整头转头语义一致，不使用颈部 LBS/蒙皮接口。
  这种情况下 camera/head 两种模式渲染结果逐像素相同，因此不再重复渲染。
- 复合拓扑（头 + 静态/生成躯干）：出两张——
  `showcase.png`（**camera yaw**，相机绕模型转，见 `tracking/view_turn.py`）
  与 `showcase_head_turn.png`（**head yaw**，头相对躯干转）。

多模型时分别写 `showcase_<work>.png` 和 `showcase_head_turn_<work>.png`。

`perf.large_angle`（默认 ±45°）只做无 GT 的几何/感知代理：

| 字段 | 含义 |
|---|---|
| `coverage` / `hole` | FLAME 表面内 alpha 覆盖/空洞 |
| `outside` | 实心像素落在 FLAME 表面外的比例（头发/肩/漂浮，需目视） |
| `haze` | 白底上半透明暗像素占比 |
| `spike` | 实心轮廓尖刺：形态学开运算残留占轮廓面积的百分比（无 GT；评测侧全轮廓，训练侧只罚 FLAME 外） |
| `sharp` / `sharp_rel` | 表面内平均梯度及相对正脸比 |
| `area` | 剪影面积 |

`outside` 不参与总分：头发本来就在 FLAME 表面外，把它当“漂浮”会误伤。
无 GT 的综合分只能做诊断，不能替代有 GT 的分角度指标或目视检查。

`coverage` / `hole` 是在 FLAME 表面投影内统计**渲染 alpha**：后表面高斯补上
的覆盖同样算有覆盖（不区分前/后表面）；它包含颈/肩区域。只适合做诊断指标，
不应作为训练目标或加密硬约束——强制“前表面必须自覆盖”会与自由高斯/
后表面补偿相悖。

为了单独看头部前表面，额外输出：

- `hole_head`：限制在 head ring（ring=5 以上）的渲染 alpha 缺口；
- `hole_head_front`：先用 `frontface_gaussians` 把背向相机的绑定面高斯
  opacity 置 0，再在同一 head 区域统计缺口；`back_comp_head =
  hole_head_front - hole_head` 表示后表面补偿掉的部分；
- `frontface` 依据绑定面法线（未绑定行退回最扁轴），是近似的前/后表面
  分离，不是逐像素几何真值；因此这些字段也是诊断，不进入训练。

## 4. 多相机测试集

如果 `<dataset>/test/` 下存在多相机测试集，`render_test` / `avatar eval` 在
完成训练集评测后会自动逐相机全量评测：

```text
<dataset>/
  render_inputs.npz          # 训练集（单相机；不含 test 帧）
  images/
  test/
    manifest.json
    cam_00/
      render_inputs.npz      # 该相机固定 K/w2v
      images/
      head_masks.npz
    cam_01/
    ...
```

- 每个 `test/<camera>/` 是标准单相机数据集；`cameras` 数量不写死（当前
  074 是 16 台）。
- 每个测试相机沿用训练 root 的取帧规则和预算；默认就是
  `frame_mode=stratified`（`render.stratified_frames` 预算），不强制全量。
  显式传 `--frame-mode all --frames -1` 才会把每台相机全部帧跑完。
- 逐相机报告写到 `<eval-out>/multicam/<camera>/report.json`；主报告的
  `multicam` 字段写相机清单、每相机指标摘要和跨相机 per-frame 汇总，
  训练集上的 `quality.by_yaw` 等分桶指标保持原样。
- 终端只保留每台相机一行摘要，渲染进度不逐相机刷屏；评测末尾打印
  逐相机 PSNR/SSIM/LPIPS 表（单模型/多模型各一张），完整明细仍在落盘报告。
- `--no-multicam` 可关闭多相机测试；默认存在就自动跑。
- 测试集目录与训练根目录分开组织，但这次 074 的单目协议允许相机 8
  同时出现在训练集和测试集：训练只用 camera 8 的全 351 帧，测试集
  16 台相机也各取全 0–350。`cam_08` 的测试数值只作对照，不作为泛化；
  其余 15 台相机训练时没有出现过。

## 5. 训练内监控与选模

- 训练用全部帧；训练期验证走 `split="monitor"`：从全量里等间隔抽
  `training.split.monitor_frames` 帧（默认 64）。**这些帧同样参与训练**，
  只用于选 checkpoint 与早停，不能当作泛化指标；
- `model_best` 按组合分 `PSNR + ssim·SSIM + lpips·(1−LPIPS)` 选，
  绝对值偏乐观；跨版本比较必须用同一选择规则、同一步数/LPIPS 启用点；
- 报告写 `best_metric_name`、`params`、模型结构、mask 与数据帧范围；
- 旧口径（`split.mode: tail`）保留：把末尾 `test_ratio` 排除出训练，
  用于和 2026-12-12 之前的结果对照。

## 6. 报告

`report.json` 至少包含：

- `quality`：PSNR/SSIM/LPIPS/锐度；
- `perf`：吞吐/显存/大角度代理。`fps` 只计 `run_batch`（渲染吞吐），
  `end_to_end_fps` 是整次 eval 的 wall-clock（含载入/解码/指标/视频），
  两者差约 50×，不要拿 `fps` 当"评估速度"；
- `params`：命令、模型/数据路径、帧模式与实际帧号、背景、批大小、
  解析后配置、Python/torch/CUDA/GPU；
- `provenance`：git commit/dirty、模型 sha256、metric version、mask 定义。

`--save-video` 才写视频；默认只出报告与 `showcase.png`（纯头模型；
复合拓扑才会额外有 `showcase_head_turn.png`）。

### 流式评估（内存不随帧数增长）

单模型 + 有 GT 时，eval 按 batch 推进：渲染 → 解码同批
GT → 算指标/拼视频 → 丢弃。渲染图和 GT **不驻留内存**，`--frame-mode all`
在 10k 帧上也不会 OOM（实测 100 帧与 3436 帧峰值 RSS 均约 1.5 GiB，
3436 帧端到端 20.7 帧/s）。

多模型对比（`--work-names`）以及没有 GT 的两条路径仍整段
驻留 —— 它们需要"同帧跨模型"或全量图像。

`--save-images` 的 PNG 在后台线程写（`compress_level=1`：512² 约 9–12 ms/帧，
默认等级 6 约 35–38 ms；体积只大 ~15%），实测 200 帧与不落盘的 wall-clock
没有可测差别。

## 7. 区域指标

区域掩码/区域损失已整体移除（不再生成 `region_masks.npz`，也没有 `--regions`）。
头部评测口径由 `mask.kind=head`（FLAME 颈部环以上）提供，与训练同源。
