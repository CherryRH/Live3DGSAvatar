# SyncFix 修复图：遗留问题清单与优化方案

状态：**P0 已实施**（几何 alpha / 比例判据 / 参考图与重试）；P1 待做。承接 [`2026-12-12-review.md`](2026-12-12-review.md) §B
（当时的问题清单），只保留**重构后仍然成立**的部分，并补三条新结论：

1. 过滤判据从"绝对像素"升级为**比例 + 外观/身份一致性**；
2. 调用 SyncFix 的工程问题（参考图、分批、seed、分辨率…）逐条给出改法；
3. **新发现**：`mask: key` 的色键抠图把白色衣领当背景，修复图 alpha 在下半区
   丢失 20–35%，直接造成 repair 模型的衣领缺陷 → 修复图只需要**几何背景去除**。

---

## 0. 结论先行

| 优先级 | 事项 | 收益 | 量级 |
|---|---|---|---|
| **P0** | 修复图 alpha 改为"几何背景去除"（`mask: render`），停止对衣领做色键/matte | 衣领不再有锯齿洞；alpha 与训练口径一致 | 半天 |
| **P0** | 判据改**比例**（破洞/幻觉占头部/渲染面积的百分比） | 跨分辨率自洽；不再误杀 | 半天 |
| **P0** | 参考图：显式有序列表 + 每批断言非空 + 单侧一次 forward | 修掉"后续批无参考图"、跨批不同步 | 1–2 天 |
| **P1** | 身份/外观一致性校验：insightface + 重叠区 LPIPS + SyncFix 自带 CVSC | 拦住"换脸"与自蒸馏漂移 | 2–3 天 |
| **P1** | manifest 自描述（每视角判据数值、拒绝原因、refs 清单、SyncFix 指纹、参数哈希） | 可审计、可续跑、失效判定准确 | 1 天 |
| **P2** | 分辨率/长宽比、表情多套修复图、训练端按质量加权 | 质量与可复现性 | 2–4 天 |

**建议先做 P0 三项**：改动集中、可立即用 crh 复跑验证；P1 的身份校验建立在这一版
几何 alpha 上才有意义（否则抠图伪影会污染相似度）。

---

## 1. 现状（重构后的调用链与默认值）

```text
avatar repair <dir>
  └─ avatar/repair.py::ensure_repairs        # 钉在 <avatar>/data/repairs/
      └─ repair/generate.py::main           # 渲染角度 → SyncFix → 抠图 → 过滤
          ├─ scripts/syncfix_label.py       # 子进程调外部 SyncFix（独立 conda）
          ├─ _key_rgba / _surface_rgba      # 修复图 alpha（当前默认 key）
          ├─ _head_hole_px / _invented_px   # 破洞/幻觉判据（绝对像素）
          └─ data/repair_cache.py           # manifest + 失效判定
```

当前默认（`configs/stages/repair.yaml`）：`mask: key`、`key_threshold: 18`、
`max_hole_px: 3000`、`max_invented_px: 1000`、`refs_auto: 3`、`ref_size: 3`、
`syncfix_batch: 4`、`max_consecutive_failures: 3`、`view_bg: 0.8`。

---

## 2. 对照旧清单：哪些已修、哪些还开着

| 旧条目（2026-12-12 §B.2） | 现状 |
|---|---|
| B.2-1 一个角度失败→整侧放弃 | **已修**：逐视角判定，连续 `max_consecutive_failures` 张才停该侧 |
| B.2-3 manifest 不自描述 | **部分**：有 `base_frame / repair_version / base mtime / files`；缺每视角判据、拒绝原因、refs 清单、SyncFix 指纹、参数哈希 |
| B.2-4 分批+每组一个子进程 | **仍开**：`syncfix_batch=4`，每组一次 `syncfix_label.py` + 一次 5 GB 加载 |
| B.2-5 参考图按视角批索引切片 | **仍开**（SyncFix 侧 `inference.py:90` `ref_images[i:i+n]`，已复核） |
| B.2-6 参考图顺序不可控 | **仍开**：`sorted(refs)`，`auto_*` 在 `base_*` 之前，base 可能被挤出 |
| B.2-7 512² 硬编码 / squash | **仍开**：`syncfix_label.py --height/--width 512` |
| B.2-8 seed 未固定 | **仍开**：SyncFix `--seed` 解析后未使用（已复核） |
| B.2-9 dry-run 需要 GPU | **仍开**：`generate.py` 在 dry-run 前已建 CUDA 上下文/加载 scene |
| B.2-10 中间目录不清理、不可续跑 | **仍开**：每组 `_g_*` 目录保留；开工清空输出 |
| B.2-11 阈值是绝对像素 | **仍开** → 本方案 P0-2 |
| B.2-12 修复图共用基帧表情 | **仍开**（P2） |
| B.2-2 无身份/外观一致性检查 | **仍开** → 本方案 P1 |
| B.4 训练端均匀采样 / `is_repair` 死字段 / 权重共享 | **仍开**（P2） |
| 模型不记录修复图来源 | **部分**：`profile.stages[repair].resolved` 有生成参数；没有 repair manifest 指纹 |

---

## 3. 建议 1：过滤判据 —— 从"绝对像素"到"比例 + 一致性"

### 3.1 先做：比例阈值（必要但不充分）

现状 `_head_hole_px` 已经算了比例 `frac`，只是比较仍用绝对像素；`_invented_px`
只返回像素数、没有分母。改成：

```text
hole_ratio     = 最大连通缺失 / FLAME 头部可见面积
invented_ratio = 渲染轮廓外像素 / 渲染 alpha 面积
```

默认值建议（512² 上等价于旧值）：`max_hole_ratio: 0.02`、`max_invented_ratio: 0.03`，
保留 `max_*_px` 作为绝对兜底（两者都满足才通过）。同时把判据数值写进 manifest。

**为什么还不够**：比例只描述"缺/多"，不描述"画错"。把正脸换成另一张脸可以
完美通过。

### 3.2 更好的主判据：重叠区外观一致性

在"渲染已经画出、SyncFix 不应大改"的区域做逐像素/感知比较：

```text
overlap = render_alpha > 0.9  ∩  surface 腐蚀 4px
metric  = LPIPS(render[overlap], repair[overlap]) 或 1 - SSIM
通过条件：metric <= 阈值（初值用 5 张人工检查的修复图标定）
```

它精确对位"自蒸馏漂移"：SyncFix 若在已知区域重绘过头，重叠区会先崩。
LPIPS 已有现成实现（`evaluation/protocol.py`），成本 ~2 ms/图。

### 3.3 身份相似度：**可行，且本机已具备条件**

- 环境里 `insightface` 已安装，模型 `~/.insightface/models/buffalo_l` 已存在；
  CPU 上单张 ~40 ms，无需联网。
- 在 crh 的修复图上实测（同一帧、不同角度）：

| 视角 | cos(repair, base_ref) | cos(render, base_ref) | cos(repair, render) |
|---|---:|---:|---:|
| +35° | 0.588 | 0.706 | 0.713 |
| +70° | 0.414 | 0.375 | 0.601 |
| −45° | 0.539 | 0.578 | 0.721 |

结论与用法：

1. **不要**用"与正脸 ref 的绝对相似度"做阈值——大角度本身就会掉到 0.4。
2. 用**相对漂移**：`drift = cos(repair, ref) − cos(render, ref)`，以及
   `cos(repair, render)`。换脸会让 drift 大幅为负（≪ −0.2），而正常修复在 ±0.15 内。
3. **检测失败要显式记录**：insightface 在极端角度可能检不到脸，此时不能默认通过；
   标记 `identity: unavailable`，改用 3.2 的外观判据 + 3.4 的跨视图判据。
4. 阈值按对象/分辨率标定一次，写进 manifest；只对"检出两张脸"的视角生效。

### 3.4 跨视图一致性（SyncFix 自带，未接入）

`SyncFix/src/syncfix/metrics/cvsc.py` + `eval_cvsc.py` 已实现 CVSC；在生成端对**整组**
修复图算一次，把离群单帧标为可疑（不直接删，先降权）。这不需要 GT，且正是
"多视图同步"该有的验收口径。

**建议组合**：`3.2 外观` + `3.3 身份漂移` + `3.4 CVSC` 三票中至少两票通过；
判据数值与票型全部进 manifest，训练端可按票型加权。

---

## 4. 建议 2：调用 SyncFix 的工程问题（含参考图）

| # | 问题 | 证据 | 改法 |
|---|---|---|---|
| 1 | 参考图按**视角批**切片 | SyncFix `inference.py:90`：`ref_images[i:i+n]`，`i` 是视角批起点 | SyncFix 侧改 `ref_images[:n]` 或循环取；`syncfix_label.py` 传**显式有序列表**并在每批前断言 `num_reference_samples > 0` |
| 2 | 参考图顺序不可控 | 目录 `sorted()`，`auto_*` < `base_*` | 改名 `00_base_*`、`01_left_*`、`02_right_*`；或显式 `--refs-list`（推荐，两个都做） |
| 3 | 每组一个子进程、模型重复加载 | `generate.py` 每批 `subprocess.run(syncfix_label)` | 单侧（或全部视角）一次 forward；显存不够降分辨率；顺带把 `syncfix_batch` 改为"一次提交的视角数" |
| 4 | batch 组成改变结果、seed 未用 | SyncFix `--seed` 解析未使用 | SyncFix 侧 `torch.manual_seed`；生成端固定组内顺序并记录 `seed + 分组` 进 manifest |
| 5 | 512² 硬编码、squash 非 letterbox | `syncfix_label --height/--width 512`；`evaluate_batch` 强制 resize 再缩回 | 由数据集 `H/W` 推导，按 `ASPECT_RATIOS` 选最近比例；`height/width` 进 manifest |
| 6 | 参考图数量/`ref_size` 语义混乱 | `ref_size=max(3, refs_auto)`，额外 `--ref-size` | 统一为"有序列表前 N 张"，N 写进 manifest；`refs/` 变更触发失效 |
| 7 | 陈旧 refs 混入 | 拷贝旧 `repair/refs` 并清理 `base_*`，但其它旧文件会留在 avatar 内 | 每次生成重建 `refs/`（符号链接或清空），并在 manifest 记录清单 |
| 8 | 中途中失败不可续跑 | 开工清空输出；`_g_*` 不清理 | 单视角缓存键 = `label + base_mtime + 参数哈希 + SyncFix 指纹`；已有产物直接复用；失败保留已完成 |
| 9 | `--dry-run` 需要 GPU | 设备/`glctx` 创建在 dry-run 之前 | 把 dry-run 提前到任何 CUDA 调用之前；`glctx` 延迟创建 |
| 10 | 背景色与衣领同色导致抠图失败 | `view_bg: 0.8`（浅灰）+ 白衣领 | 见建议 3：不再按颜色抠图 |

---

## 5. 建议 3：**取消 matte，只做几何背景去除**（新发现，P0）

### 5.1 证据

对 crh 的 24 张修复图统计（`mask: key`，threshold 18）：

```text
整体：被 key 去掉的渲染 alpha 像素 157,433 / 1,862,899 = 8.5%
下半区（衣领/肩）：每张 20–35%（+75° 以上到 35.8%）
```

把 `yaw+50` 的 alpha 叠在绿底上看：**白色衣领被成片吃掉，边缘呈锯齿洞**。
这正是 repair 模型衣领缺陷的来源（修复帧 alpha 目标在衣领处时有时无）。

### 5.2 方案

| 方案 | alpha 定义 | 评价 |
|---|---|---|
| A（推荐）`mask: render` | `alpha = base 渲染 alpha`（阈值 127），RGB 用 SyncFix 输出 | **只去背景**，几何上自洽；衣领处 alpha 连续；训练侧本来还会 ∩ FLAME surface |
| B `mask: surface` | `alpha = FLAME surface ∩ render alpha` | 更保守；衣领/颈外整块无监督（无锯齿，但少了 neck 区域） |
| C `union(key, render_alpha)` | 两种 alpha 取并集 | 补洞最省事，但保留色键边缘伪影 |

建议默认改为 **A**，`surface` 保留为选项，`key`/`birefnet` 降级为实验路径。
理由：

- 训练损失 mask 已经是 `surface（外扩 16px）∩ 前景`，alpha 只需保证"RGB 有效区"
  不含灰背景；几何 alpha 正好给出这个区域。
- 背景是**我们自己渲染的**，不需要学习型 matte；色键/matte 只在"背景与前景颜色
  接近"时出错，而白衣领正是这种情况。
- `inpaint`（填 RGB 黑洞）保留：它只改 RGB，不动 alpha，对新方案无害。

### 5.3 验收

- 修复图 alpha 在下半区不再有锯齿（可视化 + "alpha 空洞数/面积"指标）；
- crh 重跑 repair：`by_yaw` 的 15–60° 不降，衣领/颈部目视无洞；
- 修复图数量不变或增加（判据不再误杀）。

---

## 6. 训练消费端（顺带，P2）

1. `MixedHardSource` 均匀采样 → 按 |yaw| / 质量票型加权；
2. `Batch.is_repair` 死字段 → 用于损失/统计分组；
3. 修复帧与真实帧共享 SSIM/LPIPS 权重 → 修复帧单独一组权重；
4. 模型 provenance：把 `data/repairs/manifest.json` 的哈希写进 `profile.stages`
   （回答"这个 repair 模型用了哪一版修复图"）。

---

## 7. 实施顺序（可逐条验收）

1. **P0-1** `mask: render`（默认改配置 + `_render_rgba`），crh 重跑 repair 看衣领；
2. **P0-2** 比例判据 + manifest 写数值/拒绝原因；
3. **P0-3** 参考图有序列表 + SyncFix 每批断言 + 单侧一次 forward；
4. **P1-1** 重叠区 LPIPS 判据（先离线标定 10 张）；
5. **P1-2** insightface 身份漂移 + CVSC 接入（先只记录、不拒绝，累积数据后定阈值）；
6. **P1-3** 单视角缓存/续跑 + manifest 全量字段；
7. **P2** 分辨率/长宽比、多表情修复图、训练端加权。

## 8. 回退与风险

- `mask: render` 若在极端角度把灰背景带进标签（render alpha 边界外扩），用
  `surface` 兜底；两者都只是 alpha 变化，不改变生成流程。
- 身份判据初期只记录不拒绝，避免因 buffalo_l 在极端角度检测失败而误杀；
  阈值需按对象标定。
- 单侧一次 forward 可能爆显存：先测 crh（24 张、512²）显存峰值，超过则按
  `syncfix_batch=8` 分两批，并在 manifest 记录分组（可复现优先于速度）。


---

## 9. P0 实施记录（2026-12-13）

### 9.1 改动

| 项 | 实现 |
|---|---|
| 几何 alpha | 新增 `mask: render`：alpha = base 渲染 alpha，RGB 原样；`configs/stages/repair.yaml` 默认改为 `render` |
| 比例判据 | `max_hole_ratio: 0.02`、`max_invented_ratio: 0.03`；绝对像素设为 0（关闭）；`_invented_px` 返回 `(px, ratio)`，分母为渲染 alpha 面积 |
| 重试 | `retry: 1`：某张被判坏时**只重试该张**，重试后再判；**永不因一张失败而放弃同侧后续角度** |
| 提前停止 | 删除"连续失败停整侧"逻辑 |
| 参考图 | `_ordered_refs()` 统一重命名（`00_base…`），base 永远第一；`--ref-size` 取有序列表长度 |
| 单侧一次 forward | 每侧一次 `syncfix_label`（模型只加载一次）；失败视角的重试再起一次 |
| seed | `--seed` 透传到 SyncFix；生成端固定组内顺序，seed 写进 manifest |
| manifest | 新增 `params_digest` / `params` / `refs` / `views`（每张的 hole/invented 数值与 attempt）/ `rejected`（原因）；失效判定改用参数摘要（`repair_cache.params_digest`） |
| 过程目录 | `_sxf_*` 每次生成后清理；判据与重试记录留在 manifest |

**SyncFix 仓库需要的一处补丁**（已在本机 `/home/test/Projects/SyncFix` 改好、未提交）：
`inference.py` 的 `ref_images[i:i+n]` → `ref_images[:n]`（原来第二批起没有参考图）；
`torch.manual_seed(args.seed)` 真正生效。

### 9.2 crh 验证

| 指标 | 旧（key） | 新（render） |
|---|---:|---:|
| 修复图数量 | 24 | **26** |
| alpha 相对渲染的损失 | 8.5% | **0.021%** |
| 下半区（衣领）损失 | 20–35% | ~0（不再有锯齿洞） |
| repair 最佳验证 score | 32.01（1999 步） | **32.11（2999 步）** |
| repair PSNR(mask, 60 帧) | 29.88 | **30.08** |

衣领可视化：把 `yaw+50` 的 alpha 叠在绿底上，衣领连续、背景干净。

### 9.3 数据集侧

`build_dataset` 新增 `--no-matte`，并**自动检测**输入帧是否已带 alpha：
已抠好的输入直接作为 `images/`，不再跑 BiRefNet 二次 matte（避免把衣领/发丝再啃一遍）。


---

## 10. SyncFix 以 submodule 引入（2026-12-13）

- fork：`github.com/CherryRH/SyncFix`，放在 `submodules/SyncFix`（父仓库 gitlink +
  `.gitmodules`）；`refs[:n]` 与 seed 两处补丁已在上游 fork 提交（`00a1990`）。
- 权重 **不进 git**：`submodules/SyncFix/models/` 被 fork 的 `.gitignore` 排除（4.8 GB），
  部署时从本机/发布包放到该目录。
- 配置：`syncfix.repo: submodules/SyncFix`、`syncfix.model: submodules/SyncFix/models/paper`；
  相对路径按**仓库根**解析（不依赖当前工作目录）。
- 克隆主仓库后需要 `git submodule update --init submodules/SyncFix` 再放权重。


### 10.1 submodule 版本重跑

把 SyncFix 换成 fork submodule（`refs[:n]` + seed 补丁生效）后重生成修复图并重训：

| 指标 | key 版（最初） | render 版（补丁前） | render 版（submodule/补丁后） |
|---|---:|---:|---:|
| 修复图 | 24 | 26 | 26 |
| repair score | 32.01 | 32.11 | **32.09** |
| repair PSNR | 29.88 | 30.08 | **29.65** |

差异来自"每个 batch 现在都带参考图"（补丁前第二批起无 refs），属于预期内的结果变化；
以补丁后的版本为准。


---

## 11. 去灰边：不改 SyncFix，做后处理（2026-12-13）

### 11.1 判断

"把 SyncFix 改成输出 alpha" 需要**改网络/重训**，而且它本来就不知道输入的前景掩码；
`matte` 又会啃衣领。灰边的本质是**合成**：渲染在轮廓处是半覆盖像素
`I = a·F + (1−a)·bg`，SyncFix 把灰底原样画回来，而硬 alpha 把这些灰留在前景里。
所以问题可以在后处理里数学地解掉，不需要动模型。

### 11.2 做法（已实现）

1. **软 alpha**：`_render_rgba` 用渲染的连续 alpha，不再按 127 硬切；
2. **un-composite**：`F = (I − (1−a)·bg)/max(a,ε)`，`bg` 用 SyncFix 输出里
   `a≈0` 像素的中位数估计（它可能把灰底重画成略不同的灰）；
3. **边缘带去背景**：只在轮廓内 2px 环带里，把颜色与背景差 `< edge_key_tol(16)`
   的像素判成背景（`alpha=0`）；内部像素完全不碰，所以白衣领不会被啃；
4. `_clean_alpha` 保留软边值（拓扑仍做最大连通域/填洞）。

配置：`configs/stages/repair.yaml::repair.edge_key_tol: 16`（0 = 关闭）。

### 11.3 crh 实测

| 指标 | 改造前（硬 alpha） | un-composite | + 边缘去掉背景 |
|---|---:|---:|---:|
| 边界带"近背景色"像素（+50°） | 644 | 1167（unmix 单独无效） | **418** |
| 同上（+80°） | 480 | 1189 | **371** |
| repair score | 32.09 | — | **31.98** |
| repair PSNR | 29.65 | — | **30.02** |

单独 un-composite 不够：SyncFix 在轮廓处直接画成了背景，没有前景信息可解；
必须再配合"边缘带内近似背景 → 判背景"。两者叠加后灰边明显减少，同时
白衣领/发丝保留（有单测）。

### 11.4 后续可选（未做）

- 把渲染背景从灰换成**绿/品红**：残留更容易检测，但 SyncFix 是自然图像模型，
  绿底可能 OOD，需要 AB 对比后再决定；
- SyncFix 侧条件化 alpha（把 mask 作为额外条件输入）→ 要重训，暂不做。

### 11.5 环境

fork 的 SyncFix 需要装进它自己的 conda 环境（editable）：

```bash
conda run -n syncfix pip install -e submodules/SyncFix --no-deps
```
