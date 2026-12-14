# 2026-12-12 架构减法审查

加法收尾（本次）：回环监听/Origin/截图名、`frontface` 哨兵值、`torso_rows` getter、
growth 尺度上限与冻结冲突、`--opt=value` 规范化、`tests/conftest.py`、
`region_masks`/`torso_asset` 指纹，并删除零引用模块 `evaluation/anatomy.py`（87 行）。
测试 631 通过。

本文件回答一个问题：**在不动效果、可扩展性、可解释性的前提下，哪里可以减？**

---

## 0. 结论摘要

**代码量本身不是问题**：全库只有 14 个零引用顶层名字、1 个零引用模块（已删）、
1 个未被代码读取的配置叶子键。这个仓库的"加法债"不在垃圾代码，而在**同一件事被
表示了多次**。真正的减法有四块，按 ROI 排序：

| 顺序 | 减什么 | 现状 | 预计 | 风险 |
|---|---|---|---|---|
| 1 | 三套训练编排的重复脚手架 | 833 + 505 + 695 行 | −400~600 行；新增参数的改动点 3→1 | 中（要逐条对齐行为） |
| 2 | "损失作用域"的四重表示 | `mask` / `territory` / `loss_domain` / `ownership` | −150 行、−4 开关 | 中（涉及 unified 冻结路线） |
| 3 | 两套冻结机制 + unified 死路径 | `ParamSnapshot`+`RowFreezer`+`zero_*`；`QuotaDensify` | −260 行、−6 配置键 | 低（unified 已冻结） |
| 4 | 两套几乎相同的新视角指标 | `_camera_orbit_metrics` 75 行 / `_large_angle_metrics` 83 行 | −70 行 | 低 |

另有两条"工程面"的减法：`scripts/` 的 2.9k 行业务逻辑按"是否每天跑"分类迁移或
**明确保留**（减少认知负担比强行迁移更值钱）；测试里 ~150 行"对 shell 文本做子串
断言"换成 3 个端到端 dry-run 断言（已在审查中证明注释就能过）。

目标（全做完）：`src/` 27.6k → ~25.4k（−8%），`scripts/` 2.96k → ~1.8k（−40%），
配置键 434 → ~400，入口改动点 3 → 1。**不改任何数值行为**。

---

## 1. 口径（先摆数字，避免"感觉很长"）

| 维度 | 现状 |
|---|---|
| `src/` | 27,644 行：data 5,758 / core 3,785 / pipeline 3,270 / app 3,103 / evaluation 2,874 / training 2,843 / tracking 1,784 / growth 1,526 / unified 1,454 |
| `scripts/` | 2,961 行（其中 `make_repairs.py` 852、`rdf_*` 606、`env_check.py` 253） |
| `tests/` | 12,280 行（src 的 44%），631 个用例，CPU 约 1 分钟 |
| 最大文件 | `render_report.py` 1533、`app/session.py` 1177、`app/server.py` 981、`make_repairs.py` 852、`train_head.py` 833、`core/avatar.py` 741、`pipeline/settings.py` 714 |
| CLI / 配置 / 校验 | 82 个选项、434 个 YAML 键（其中 13 个开关类）、452 处 `raise SystemExit/ValueError` |
| 死代码 | 顶层零引用 14 个（7 个仅测试、7 个彻底）；整模块 1 个（已删） |
| 文档 | 13 个文件、~54k 字符 |

两个反直觉的结论，先说清楚：

- **配置面其实很干净**：只有 `torso.cap_bottom` 一个叶子键没被代码读过。所以别再
  "整理配置"，那不是瓶颈。
- **死代码很少**（14 个名字），说明长期 AI 开发没有堆垃圾；堆的是**结构性重复**。

---

## 2. 减法清单（每项都能独立验收）

### S1 三套训练编排的重复脚手架（ROI 最高）

现状：`pipeline/train_head.py`（833）、`unified/pipeline.py`（505）、
`growth/pipeline.py`（695）。三者共享的流程几乎逐行对应：

```
加载 scene → 建 train/val ManifestSource（含 split/monitor/region_masks/static）
→ 打印数据规模 → 读 init ply / 结构配置 → 建 AvatarConfig
→ mask 与 repair 加载 → ParameterPlan + lr 覆盖 → 冻结/快照
→ Objective 组合 → Trainer + 钩子（eval/checkpoint/early-stop）→ promote
```

差异只在四件事：**拓扑**（纯头 / 复合静态段 / 自由壳）、**损失集**、
**densify 策略**、**视角语义**（头转 vs 整体旋转）。

做法：抽 `pipeline/orchestrator.py`，一个 `run_training(spec)`；三个入口只提供
`spec`（数据源工厂、拓扑装配、损失工厂、hook 列表、视角语义）。`spec` 是数据，
不是继承——这是关键，否则又会长出三个子类。

预计：−400~600 行；更重要的是"加一个参数/损失"从 3 处变 1 处。
验收：三个入口的 `--dry-run` 打印逐行一致；对同一份数据集跑 100 步，loss 分项
逐位相同（用固定 seed）。

风险：unified 冻结、growth 带实验开关。**先合并 train_head ↔ unified**（结构最像），
growth 最后；每一步都保留旧入口直到数值对齐。

### S2 "损失作用域"有四重表示

同一个问题——"这一帧的哪些像素参与哪种损失"——现在有四种表达：

| 表示 | 位置 | 引用数 | 语义 |
|---|---|---|---|
| `MaskSpec(kind=surface/full)` | `data/masks.py` | 24 | 按 FLAME 支撑面裁剪 |
| `RenderSetup.territory` | `pipeline/render.py` | 24 | 按网格投影外扩裁剪 |
| `RenderSetup.loss_domain` | `pipeline/render.py` | 22 | inside/outside 二分 |
| `policy.ownership` | `unified/policy.py` | 36 | 按渲染导出的逐像素归属 |

四者最终都变成"一个逐像素权重"，但代码里是四套分支、四个开关、四份注释。
而且新路线（growth）每次要重新选一种。

做法：定义一个 `Domain`（`{name, weight[HxW], alpha_target?}` + `producer` 函数），
`mask/territory/ownership/inside-outside` 都变成它的**生产者**；render 只认 Domain。
预计 −150 行、−4 开关，文档从"四种口径"变成"一个概念 + 五个生产者"。
验收：avatar（surface）、rgb（full）、unified（outside+ownership）三者的报告数字不变。

### S3 冻结机制双保险 + unified 死路径

- `ParamSnapshot`（17 处）是正确解法（写回参数，挡住 Adam 动量）；
- 同时还有 `RowFreezer` + `zero_row_grads`/`zero_column_grads`/`freeze_rows`
  （11 处），但 `RowFreezer` **唯一消费者是已冻结的 `unified/policy.py`**。
  在有快照的前提下，梯度清零是冗余的（下一步就被写回覆盖）。
- `QuotaDensify`（337 行里的 ~180 行）在 unified 入口被 `_reject` 挡死，不可达，
  却仍占 6 个配置键（`densify_shares/alpha/prune_opacity/prune_usage_frac/capacity`）
  和一部分测试。

做法：删 `zero_*`/`freeze_rows`，`RowFreezer` 并入 `ParamSnapshot` 的"重建掩码"；
删 `QuotaDensify` 分支与其配置键、测试。
预计 −260 行、−6 键。验收：unified 的既有模型能加载并前向（不重训）；测试全绿。

### S4 两套几乎相同的新视角指标

`render_report.py` 里 `_camera_orbit_metrics`（75 行）与 `_large_angle_metrics`
（83 行）只差"相机绕模型转"还是"头转"，其余（coverage/hole/outside/haze/sharp/
area 的统计与写报告）逐行重复。

做法：合成一个 `_novel_view_metrics(scene, avatar, motion="camera"|"head")`。
预计 −70 行，报告字段不变。验收：`report.json` 的 `perf.large_angle` 逐键相同。

### S5 `scripts/`：分类，而不是一刀切迁移

`AGENTS.md` 现在把 8 个脚本列为"待迁移遗留"。但它们的性质不同：

| 脚本 | 行数 | 性质 | 建议 |
|---|---:|---|---|
| `make_repairs.py` | 852 | 每天跑、与训练强耦合 | 迁移（选角度/验收/抠图/输出四块进 `data/repairs/`） |
| `merge_avatar_layers.py` | 192 | 每次 unified 都要跑 | 迁移（`data/layer_merge` 已有一半逻辑） |
| `init_torso.py` | 221 | 每次 unified 都要跑 | 迁移（`data/torso_build` 已有） |
| `rdf_bridge.py` / `rdf_dump.py` | 606 | 外部进程/调试工具 | **保留在 scripts**（迁进 src 反而增加耦合） |
| `env_check.py` | 253 | 环境诊断 | **保留**（不属于产品代码） |
| `show_config.py` / `show_family.py` | 177 | 只读配置 | **保留**（入口脚本的合法依赖） |

预计 scripts 2.96k → ~1.8k，同时 AGENTS 的"待迁移清单"从 8 项缩到 2 项
（认知负担减半，这比行数更重要）。

### S6 测试侧：把"字符串断言"换成"端到端断言"

`test_architecture.py`（970 行）里有相当一部分是"读 shell/源码，断言某个 token
出现"，其中 `test_train_sh.py` 的几条**注释就能满足**（已在审查中复现）。
这类测试的维护成本高于价值：改注释就红，改实现却可能绿。

做法（净减少）：
- 保留两条真正结构化的检查：分层 import、CUDA 白名单（这两条查的是 AST，不是文本）。
- "入口脚本是否传了正确的参数"改用 3 个端到端断言：
  `--plan` 输出里出现 `--recipe <family>`、`--dry-run` 退出码 0、`--help` 不含
  shell 语法残留。
- 删掉逐 token 的字符串断言（约 −150 行）。
验收：测试数略降、覆盖不降（端到端比子串更强）。

### S7 文档去重

`README.md` 的家族表/入口表与 `docs/MODELS.md`、`TRAINING.md` 重复；`docs/CONFIG.md`
的"取值顺序"现在要同时说配方与 local.yaml，容易再漂。

做法：README 只留"5 分钟上手 + 一张指向 docs 的表"；家族定义只在
`configs/models.yaml` 与 `docs/MODELS.md` 出现；入口列表只在 `docs/TRAINING.md`。
预计 README 从 120 行降到 ~50 行。

---

## 3. 过度防御清单（具体到机制）

1. **同一不变量在两层各查一次。** 例：家族/mask 冲突在 `settings.py` 与
   `unified/settings.py` 各判一次；数据指纹又在 `FrameMasks` 与 `artifact` 里各判
   （后者是我这次加的，应把前者改成薄封装）。原则：**生产者校验一次，消费者只信任**。
2. **`_pick(args, name, cfg, key, default, cast)` 的三段式重复 82 次。**
   可以改成"默认值表 + overrides dict + 一次 resolve"，`settings.py` 714 行里
   大头是这种重复。预计 −100 行，且新增参数只写一行。
3. **四个开关绕同一机制**（见 S2）：`territory` / `loss_domain` / `ownership` /
   `mask`。每加一个开关，"它和另外三个的关系"就要在文档里解释一遍。
4. **冻结双保险**（见 S3）：`ParamSnapshot` 已经是正确解，梯度清零是历史遗留。
5. **`app/` 的假承诺**：`requires="reload"/"restart"` 的字段不落盘、`--reload` 不生效、
   `_restart_stream` 永远空转、`{"type":"stream","paused"}` 只回显。要么实现，要么删
   ——现在它教使用者相信一件不成立的事。
6. **`_FALLBACK` 里 12 个 `train.pipeline.*` 默认值与 `configs/train.yaml` 重复且数值
   不同**（50000/10/3000 vs 20000/8/0）。它只在"YAML 缺键"时生效，但这种兜底会
   掩盖配置错误。建议只保留路径/设备这类"启动前必须有"的兜底。
7. **测试里的注释型断言**（见 S6）。

---

## 4. 不要减的（减法最容易误伤的地方）

| 保留项 | 理由 |
|---|---|
| `core/` 的等价性测试 + `R vs Rᵀ` 等约定注释 | 数学约定漂移是唯一无法靠 review 发现的问题；这批测试是整个仓库最值钱的资产 |
| `ParamSnapshot` 的写回 | 不是防御冗余，是 Adam 动量的正确解法（注释里有实测数据） |
| `mask.json` 同源口径 | 一旦训练/评测各写一套 mask，所有历史数字都不可比 |
| `artifact` 指纹（新增） | 它替代了 6 处零散判断，是净减法 |
| `run_tests.py` | 无 GPU、1 分钟、零依赖；比 pytest 更适合这条路 |
| `docs/ISSUES.md` 的决策表 | 唯一记录"为什么"的地方；删了以后每个决策都会被重新讨论 |
| `--dry-run`/`--plan` | 它们让"改完先看计划"成为低成本动作，是流程加速器 |

---

## 5. 面向"大量数据集测试"的流程（这部分是加法，但为减法服务）

现在的姿态是"一次一个对象、一条命令"，接下来会变成"一批对象 × 多个模型"。
建议三件事：

1. **一个批量评测入口**：`scripts/eval_matrix.py`（实现在 `evaluation/matrix.py`），
   输入 `--subjects a,b,c --works base,avatar --frame-mode stratified --frames 200`，
   输出 `output/eval_matrix/<日期>/report.csv` + 一张按 `subject × work × yaw 桶`
   的 Markdown 表。这是当前最缺的一块，也是唯一值得新增的入口。
2. **产物自描述**：每次训练/评测在产物目录写 `run.json`：git commit、数据指纹
   （`artifact.artifact_fingerprint`）、解析后的 `TrainSettings` digest、修复图
   manifest digest、评测口径（mode/frames/lpips）。有了它，"这批结果能不能比"
   不用再靠人记。
3. **分钟级回归**：`tests`（1 分钟）+ 三个 dry-run + 单对象 200 帧评测，
   作为"改动前/改动后"的固定对照。

---

## 6. 实施顺序（每步都能停）

| 步 | 内容 | 验收 | 预计 |
|---|---|---|---|
| 1 | S3（冻结机制归并 + 删 QuotaDensify/死键） | 测试全绿；unified 旧模型可加载前向 | 半天 |
| 2 | S4 + S7（指标合并 + 文档去重） | `report.json` 逐键相同 | 半天 |
| 3 | S2（Domain 统一） | avatar/rgb/unified 的报告数字不变 | 1–2 天 |
| 4 | S6（测试侧换断言） | 用例略减、`--plan/--dry-run/--help` 端到端绿 | 半天 |
| 5 | S1（编排归并，先 train_head ↔ unified） | 100 步 loss 分项逐位相同 | 2–3 天 |
| 6 | S5（scripts 分类迁移） | `scripts/` ≤1.8k；AGENTS 清单 8→2 | 1–2 天 |
| 7 | 第 5 节三件（批量评测/run.json/回归） | 能一条命令出矩阵表 | 1–2 天 |

建议**先做 1、2、4**（低风险、当天见效），再谈 3 与 5；S1 放最后，因为它是唯一
"动到训练主流程"的改动，最好等批量评测就位、能用数字验收时再做。

---

## 7. 需要拍板的三件事

1. **unified 是否真的冻结到底？** 如果确定不再训练它，S3 可以更激进（连
   `unified/` 的 densify 模块一起删，只保留能加载旧模型的路径）。这会去掉 ~500 行。
2. **是否接受"批量评测入口"作为唯一新增入口？** 其余新需求一律挂到现有 `.sh`
   （这是 AGENTS.md 第 2 节的规则，但需要一个具体的"批量"例外）。
3. **测试是否允许引入 dev 依赖**（ruff/pyflakes）来替代 `test_architecture.py` 里
   手写的"未定义名/签名"检查？能把那部分从 ~300 行压到一条命令，但仓库目前是
   "零 dev 依赖"。
