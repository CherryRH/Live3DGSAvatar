# 074 front fit：多角度渲染 + 未观测 mask + Qwen inpaint 对比（2026-12-20）

## 口径

- 模型：`avatars/074/front` 的 **fit** 阶段（camera 8 单目，`models/model_fit.ply`），
  不是 `selected=repair`。
- 固定 base frame **108**；只绕头中心转相机，不转头，不改变表达式。
- 目标角度：camera yaw **-120 / -60 / 0 / +60 / +120**。
- 未观测定义：用 fit 训练同口径的 **96 帧 camera 8** 做 FLAME face-id 可见性统计；
  共 **12,913 / 60,353** 个高斯在源相机下不可见。把目标视角中这些不可见高斯的
  实际渲染贡献（full render − 去掉不可见高斯的 render）取出来，并排除落在已观测
  FLAME 面上的像素（避免误伤正脸）；保留头发等网格外的 spill，所以 mask 比单纯
  face-id mask 更完整。mask 不做膨胀、不做手工修补。
- Qwen：项目内 `native` 模式（原生 latent mask）+ 2 张参考图
  （源 camera 8 的 frame 108 原图、fit 正面渲染）；20 步、seed 0；
  输出端强制 mask 外逐像素保留 source。

最终产物在 `tmp/inspect/front_qwen_demo/`，对比拼图：

- `compare_all.jpg`：参考图 + 每个 yaw 的 render / mask / overlay / inpaint
- `compare_rows.jpg`：同上，3 列精简版
- `qwen_report.json`：每视角 mask 像素、生成耗时、峰值显存、mask 外最大差

## mask 与结果

| camera yaw | mask 像素 | 占渲染表面 | Qwen mask 内平均变化 | mask 外最大差 | 观察 |
|---:|---:|---:|---:|---:|---|
| -120° | 88,541 | 45.1% | 3.9 | 0 | mask 太大；Qwen 没有变成后脑头发 |
| -60° | 13,320 | 7.0% | 1.2 | 0 | 几乎无变化 |
| 0° | 10,166 | 5.7% | 1.3 | 0 | 主要 mask 掉发丝外溢，几乎无变化 |
| +60° | 23,741 | 11.7% | 0.9 | 0 | 几乎无变化 |
| +120° | 104,477 | 50.0% | 28.4 | 0 | **在 mask 内生成了一张新的脸**，不是后脑 |

Qwen 每视角约 90 s，峰值显存约 13.2 GiB allocated / 14.5 GiB reserved，
进程 peak RSS 约 25.6 GiB；mask 外都严格为 0 差异。

## 关键发现

1. **小数量的 mask 补全基本不改变画面**：0°/±60° 的未观测区域只有 5–12%，
   而且大量灰雾、发丝拖影来自**已观测高斯**（把未观测高斯关掉后仍存在）。
   当前 mask 只覆盖未观测高斯，Qwen 不去修这些已观测区域的渲染缺陷；因此
   “mask 后变化小”不等于 mask 无效。
2. **大角度后脑 mask 失败**：±120° 覆盖约半个头，Qwen 在 mask 内生成整张脸；
   头发专用 prompt、去掉参考图、先把 mask 区域填黑（再 inpaint）都仍然生成脸。
   这不是 mask 合成的问题（mask 外完全保持），而是 native inpaint + 参考图
   VLM 在大洞上的内容先验问题。
3. **本次没有证明 Qwen 在 front fit 上有可见补全增益**：小 mask 基本跟随原渲染，
   大 mask 生成错误内容；当前不能直接当作后脑完整生成器。在把它接入 UV 先验前
   需要更严格的 mask 范围（例如只填 UV 未观测 texel）、更强的局部/几何条件，
   或改用局部 crop/多视角一致性方案；不能直接拿 120° 全后脑 mask 当可信 UV GT。

## 额外对照

`yaw+120` 还做了三个对照，均仍是错误的内容先验：

- `yaw+120_prompt_with2refs.png`：明确要求“只填头发，不要生成脸”，仍生成脸
- `yaw+120_prompt_norefs.png`：去掉参考图，仍生成脸
- `yaw+120_premask_black_inpaint.png`：先把 mask 区域填黑，仍生成脸

这些文件同在 `tmp/inspect/front_qwen_demo/`。
