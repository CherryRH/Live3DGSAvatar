# AGENTS.md 改进建议 + 风格与纪律草案（2026-12-13）

对象：`AGENTS.md`（当前 70 行，HEAD `54bce05` 之后）。只给建议，未改文件。
判断依据：AGENTS 现状 + 本轮评审（`docs/Reviews/REVIEW-2026-12-13.md`）核实过的
代码事实。重点不是"写得更全"，而是"规则能落地、事实不撒谎、风格可执行"。

## 0. 一句话判断

这份 AGENTS 已经比大多数仓库好：短、有状态表、有验证表、有边界、明确"以代码为准"。
主要问题有三个：

1. **第 4 节的"唯一硬规则"是自指的**，字面意思是"任何改动都要改 AGENTS"，
   实际想说"改状态/边界才更新表"——没人能稳定执行。
2. **第 5 节有两句与代码不符**："core 不读文件"（`AvatarConfig.from_yaml` 仍在读）、
   "参数只有一条路径"（`config/__init__` 还有兜底、`build_settings` 还有字面量）。
   规则一旦和代码不符，后面所有规则都会被打折。
3. **缺"完成定义"和"风格/纪律"**：现在只说了"怎么验证"，没说"什么算做完"，
   也没说"什么样的代码/文档/提交会被打回"。

建议结构：AGENTS 控制在 **~120 行**，只放"规则 + 状态 + 验证"；
例子、理由、参考案例放 `docs/STYLE.md`（可选），AGENTS 链过去。
**能被工具检查的不要写进 AGENTS**（格式、import 边界、死引用、示例 flag），
写进 ruff/测试/CI。

---

## 1. 逐节修改建议

### 1.1 第 4 节：把"唯一硬规则"换成 3 条可执行规则

现在：

> **改本文第 1 节的状态表之外的东西之前，先在这里加/改一行。**

问题：字面要求"任何改动都改 AGENTS"，会产生噪音；而且"之外的东西"指代不清。

建议改成：

```markdown
## 4. 三条硬规则

1. **状态表只写 HEAD 的事实**。改变某区域的状态/边界时，同一次改动更新对应行；
   计划、愿望、"以后可能"写 `docs/ISSUES.md`，不进状态表。
2. **文档与状态表冲突时，以状态表 + 代码为准**，并在同一次改动里修文档，
   不允许"先合再补"。
3. **不确定归属就先问**：新东西放哪一层、要不要新增入口/配置/依赖，
   拿不准时停下来问，不要猜着加。
```

这三条都能被评审直接检查，也不会要求每个小改动都动 AGENTS。

### 1.2 第 5 节：把"已强制 / 未落地 / 已知例外"分开

现在混在一起，而且有两句不成立：

| 现在的写法 | 事实 | 建议 |
|---|---|---|
| "`core/` 不得 … 不读文件" | `core/avatar.py:83` 的 `AvatarConfig.from_yaml` 仍在 `read_text()` | 要么把 `from_yaml` 移到 `data/`，要么改成"core 不做配置解析/文件 IO（已知例外：`AvatarConfig.from_yaml`，待迁）" |
| "参数只有一条路径" | `config/__init__.py:110-111` 仍有 `train.pipeline.*` 兜底；`settings.py` 仍有字面量 | 改成"目标 + 已知例外"，把例外列成清单（fallback、densify、`--model-config`），并给每条例外一个删除期限 |
| "`scripts/*.py` 薄壳" | 属实（`scripts/avatar.py` 等只做引导） | 保留；但 `commands/avatar.py` 仍有 `_do_init/_do_eval` 业务，建议在边界里注明"commands 允许编排、不允许重新实现加载/评测" |

写法建议：

```markdown
**已强制（改错会红）**：core 的 import 边界、CUDA 扩展白名单、…
**目标但未完全落地（照做，别扩大）**：
- 参数默认值只应存在于阶段模板；`config/__init__` 的 `train.pipeline.*`
  兜底是已知债，新增参数不得再往这里加。
- `core` 不做文件 IO；`AvatarConfig.from_yaml` 是待迁移的例外。
**已知例外（允许，但要登记）**：入口的 `train.pipeline.enabled` / `runtime.device`。
```

### 1.3 新增"完成定义"（DoD）——最值钱的一节

验证表回答"跑什么命令"，DoD 回答"什么算做完"。建议 5 条，放在第 3 节后面：

```markdown
## 3.1 完成定义（Definition of Done）

- [ ] 新参数/新键有**唯一消费者** + 测试 + 文档；没有消费者的键不进 YAML。
- [ ] 失败路径有可执行错误（告诉用户下一条命令）；没有 `except Exception: pass`、
      没有"缺键换一套默认值"。
- [ ] 删除干净：入口/配置/文档/测试/引用同一批删；不留 `if False:`、兼容键、
      "以后可能用"的开关。
- [ ] `docs/` 与状态表在同一次改动里同步；命令示例能跑。
- [ ] 离线验证命令写清楚；不能离线验证的，写明"验证了什么、没验证什么"。
```

### 1.4 新增"配置键生命周期"（这个仓库的高频坑）

```markdown
**加一个键**：`configs/stages/*.yaml` → `_RECIPE_TO_CFG` → `TrainSettings`
→ 消费者 → 测试 → `docs/CONFIG.md`。缺任何一环都不算加完。
**删一个键**：上面的五处 + 实例覆盖 + `config/__init__` 兜底一起删；
用 `rg <key>` 确认零引用。
```

这一条能直接消灭"6–10 处改一个参数"和"加了 YAML 不生效"两类问题。

### 1.5 新增"文档所有权"表（防止 12 份文档互相打架）

```markdown
| 文档 | 拥有 | 不拥有 |
|---|---|---|
| `ARCHITECTURE.md` | 分层、依赖方向、数据流 | 参数细节、实验历史 |
| `AVATAR.md` | avatar 包契约、阶段、命令 | 训练损失、指标定义 |
| `CONFIG.md` | 每个键的语义/默认值/归属 | 实现细节 |
| `EVALUATION.md` | 指标定义、口径、报告字段 | 模型好坏 |
| `ISSUES.md` | 决策、已知问题、债务期限 | 当前 API 教程 |
| `report/` | 日期化实验、周报 | 现行契约 |
```

### 1.6 新增"Agent 协作边界"（比"硬规则"更实用）

```markdown
## 7. 协作边界

- 不删 `datasets/`、`models/`、`output/`、`avatars/`，除非用户明确要求；
  `--force`、`gc`、`copy --reset-from` 执行前先说清会删什么。
- 不新增第二套入口/配置/加载器/指标聚合；先证明第一套不能改。
- 不引入新依赖、不改公共契约、不动 `experiments/` 的归档状态，先问。
- 不为了让测试变绿而 `skip`、放宽断言、删用例；不能验证就明说。
- 大改先给计划（改哪层、删什么、怎么验证），再动手。
```

### 1.7 小修

- 状态表加一行"最后核对：`<commit>` / `<date>`"，让"过期"可见。
- "全量测试约 1 分钟"现在实测 ~59s，保留；补一句 "pytest 与 runner 等价"已完成。
- 第 1 节"参数只有一条路径"整段建议改成"目标 + 例外清单"，不要写成既成事实。
- 参考案例不要放进 AGENTS，放 `docs/STYLE.md` 末尾即可。

---

## 2. 第 6 节"风格与纪律"草案（可直接贴）

> 目标：让下一个人/agent 在 10 分钟内判断"这段改动该不该合"。
> 能被工具检查的不写在这里；这里只写工具查不出来、评审会打回的。

### 6.1 三条底线

1. **一处定义**：默认值、路径、阶段名、指标口径只允许一处，其余引用它。
   加参数 = 加消费者 + 测试 + 文档；没有消费者的键不许进 YAML。
2. **不许静默**：配置错、缺文件、模式不支持 → 立即失败，错误消息给出下一条命令；
   禁止 `except Exception: pass`、禁止"缺键换一套默认值"。
   有意的 fallback 必须进日志/报告字段。
3. **删干净**：删功能时同一次删掉入口/配置/文档/测试/引用；不留 `if False:`、
   `# TODO 以后用`、兼容键。需要兼容就写 `TODO(deprecate: YYYY-MM-DD)`，
   并在 `docs/ISSUES.md` 登记。

### 6.2 代码

- **先删后加**：能少一个概念就少一个；新增第二套入口/加载器/默认值前，
  先证明第一套不能改。
- **小函数、深模块**：一个函数只做一件事；>200 行或 >5 个参数就拆/建 dataclass。
  反例：`train_head.run_settings` 819 行、`commands/avatar._do_init` 在 CLI 里组装 profile。
- **命名说人话**：动词开头；布尔 `is_/has_/can_`；单位进名字（`_mm`/`_ms`/`_px`）；
  领域缩写只用 tex/uv/ply/flame 这类公认词。
- **注释写 why**：不重复代码；不保留注释掉的代码；TODO 带原因和期限。
- **显式优于聪明**：不写 `**kwargs` 透传、隐式全局、`if False:`；
  错误类型统一（库抛 `AvatarError`，CLI 转 `SystemExit`）。
- 反例（真实）：`assert entry["id"] if False else True`、
  `--model-config` 接受但忽略、`--device` 接受但读 `cfg.runtime.device`。

### 6.3 配置/API

- 每个键**一个消费者**；一个键只在一层有默认值；缺键/未知键（含嵌套）都报错。
- 不保留"以后可能用"的开关；弃用 = 删除，或带日期的 TODO。
- 反例：`iterations` 三处默认（20000/50000）；`regions` 曾被 context 强制打开；
  `densify` 在 YAML 里打不开（已修则删掉这条反例）。

### 6.4 文档

- `docs/` 只写"现在如何实现"；决策/历史写 `docs/ISSUES.md` 或 `report/`；
  不写日期化日志。
- 每个文档只拥有一个主题（见所有权表）；示例必须能跑；命令里的 flag 必须存在。
- 同一次改动更新文档；文档与代码冲突时以代码 + 状态表为准，并当场修。
- 反例：`models/fit/` vs `models/model_fit.ply`；README 目录树把 `unified/growth`
  放在 `src/`（已修则删）。

### 6.5 测试

- 断言**行为**，不断言源码字符串；禁止 `assert True`、`if False else True`、
  只 import 不 assert。
- bug fix 带回归测试；新不变量带测试；测试名说清"防哪个回归"。
- 资产缺失才 skip，理由要具体；**不许用 skip 掩盖失败**（误差大了不是 skip 的理由）。
- 能在 clean clone 跑的测试要标出来；依赖本机私有文件的要写明。
- 反例：用已删除的 `datasets/crh_1` 导致永久 skip；牙齿误差 3.5mm 时 skip 而不是 fail
  （已修为"缺 FLAME2020 资产才 skip"）。

### 6.6 提交与评审

- Conventional Commits：`feat/fix/refactor/docs/test/chore`；body 写 **why**，不写 what。
- 一个提交一件事；refactor 与 behavior 分开；测试/文档同批提交。
- 小 diff；不能离线验证的，在提交/PR 里写"验证了什么、没验证什么"。
- 评审顺序：**边界（属于哪层）→ 一处定义 → 失败路径 → 风格**。

---

## 3. 参考案例（借什么，不借什么）

1. **Google《Software Engineering at Google》+ Code Review Guidelines**
   借：optimize for the reader、小 CL、一致性优先于个人偏好、描述写 why。
   不借：整套 style guide；这个仓库是研究代码 + Python，格式交给 ruff。
2. **Linux kernel coding style**
   借：短、务实、把缩进层级当复杂度信号、"能删就删"。
   不借：C 的具体规则（大括号、80 列）与语气。
3. **Go Code Review Comments**
   借：短小可执行的 idiom、错误处理要显式（"errors are values"）、不要 panic。
   不借：Go 特有约定。
4. **Diátaxis（文档四象限：tutorial/how-to/reference/explanation）**
   借：把 `docs/` 定位成 reference（现在如何实现），把决策/历史分离出去；
   正好支撑"文档所有权"表。
5. **Conventional Commits + ADR（Michael Nygard）**
   借：提交类型 + 决策记录；ADR 可以就是 `docs/ISSUES.md` 的一行。
6. **《A Philosophy of Software Design》**（Ousterhout）
   借：deep module、information hiding、"减少概念数量"；
   用来支撑"先删后加 / 一处定义"。

一句话：**借"少而硬"的结构，不借"多而全"的条款。**

---

## 4. 落地顺序

1. **先上工具**（比写规则划算）：`ruff format` + `ruff check`（E/F/I/UP/B，行宽统一），
   `scripts/check.sh` 一条命令跑 lint + `pytest tests/unit`；CI 可选。
2. **改第 4/5 节**：3 条硬规则 + "已强制/未落地/已知例外"分离。
3. **加 DoD + 三条底线 + 协作边界**。
4. **加第 6 节**；如果超过 ~50 行，把例子和参考案例移到 `docs/STYLE.md`，AGENTS 只留规则。
5. **加三条自动检查**（把规则变成红绿灯）：
   - 架构边界：`avatar ↛ app/commands`、`pipeline ↛ avatar`、`src ↛ experiments`；
   - 文档示例：`./avatar.sh ...` 的 flag 必须存在、引用的路径必须存在；
   - 配置键：每个 stage/instance 键必须有消费者，`config/train.*` 兜底不得新增。
6. 每次大重构更新状态表（带 commit/日期），其余改动不动 AGENTS。

## 5. 如果只想加 10 行（最小版本）

```markdown
## 6. 风格与纪律（底线）

1. 一处定义：默认值/路径/阶段名/指标口径只有一处；没有消费者的键不进 YAML。
2. 不许静默：配置错/缺文件/不支持的模式立即失败；禁止 `except Exception: pass`。
3. 删干净：删功能同批删入口/配置/文档/测试/引用；不留 `if False:` 和兼容键。
4. 先删后加；新增第二套机制前，先证明第一套不能改。
5. 注释写 why；不保留注释掉的代码；TODO 带期限。
6. 文档只写"现在如何实现"；决策进 `docs/ISSUES.md`，历史进 `report/`。
7. 测试断言行为，不断言源码字符串；bug fix 带回归测试；不许 skip 掩盖失败。
8. 一个提交一件事；refactor 与 behavior 分开；测试/文档同批。
9. 不确定归属/要删数据/要改契约 → 先问，不要猜。
10. 不能离线验证的，写明"验证了什么、没验证什么"。
```
