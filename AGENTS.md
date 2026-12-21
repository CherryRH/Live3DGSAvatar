# AGENTS.md

给在本仓库工作的 agent 与协作者。**先看第 1 节的现状**——它决定你该改哪里；
规则只有第 4、6 节。参数与命令以代码/`configs/` 为准，不以本文为准。

> 最后核对：2026-12-21（稳定 base/front；novel-view 关闭；2D inpainting 移除）。状态表只写 HEAD 的事实。

## 1. 现状（改之前先确认你要动的东西属于哪类）

| 区域 | 状态 | 含义 |
|---|---|---|
| `src/live3dgsavatar/core/` | 稳定 | 数学约定（R vs Rᵀ、[0,1] 深度、TBN）有等价性测试；改动必须跑 `test_deform/test_ply` |
| `data/ pipeline/ training/ evaluation/` | 稳定 | 分层见 `docs/ARCHITECTURE.md`；`pipeline → data/training/evaluation → core` 单向 |
| `experiments/unified/` | **已隔离** | 原 `src/live3dgsavatar/unified`；3D 对照/复现，不进内核，见 `experiments/docs/UNIFIED.md` |
| `experiments/growth/` | **已隔离** | 原 `src/live3dgsavatar/growth`；研究代码，见 `experiments/docs/GROWTH_STATUS.md` |
| `experiments/torso/` | **已隔离** | 原 `data/torso_*` 与 `data/static_layer.py`；复合躯干仅作参考 |
| `configs/` | 稳定 | base=`{fit,repair}_template.yaml`（clean，novel-view off）；front=`{fit,repair}_front.yaml`（`update_front_only=true` + 既有正则，novel-view off） |
| `avatar/` | **新（B3）** | `fit/repair` 已接通；首次 fit 自动建包/初始化，profile 持形状/mask/runtime 记录，模型为 `models/model_<stage>.ply`；填坑式、只读、`copy --reset-from` 分叉；`extend/hotfix` 未接 |
| `app/ tracking/` | 可用 | 单用户本地工具；渲染读 avatar 包（subject→name→stage），网格视图保留；见 `docs/APP.md` |
| `scripts/*.py` | 薄壳 | `avatar.py`/`render_test.py`/`build_dataset.py`/`init_uv.py`/`syncfix_label.py`；其余入口已进 `src/` 或 `experiments/` |
| `submodules/` | **git submodules** | `SyncFix`、`RealDenseFace`（RDF）、`nersemble-data`、`nvdiffrast`、`fused-ssim`；`diff-gaussian-rasterization` 仍是 vendored（RGBAvatar 改版无独立上游）。权重/数据不入库，见 `submodules/ATTRIBUTION.md` |
| `report/` | 入库 | 只入库 `*.md`；周报在 `weekly/`，研究记录在 `research/`；图/视频/幻灯片不入库 |

当前稳定口径（2026-12-21）：base/front 两套配置如上；novel-view loss 代码保留但关闭；后续优先 repair / SyncFix 数据约束。

参数**目标**是唯一来源：`configs/<stage>_template.yaml` + 用户 `--config` 覆盖 →
`pipeline/settings.py`（未登记键直接报错）→ `TrainSettings`。
**已知例外（登记在案，新增不得复制）**：`config/__init__.py` 仍有
`train.pipeline.*` 兜底、`build_settings` 仍有字面量默认值、`--model-config/--device`
尚未接通。删掉旧例外是待办，不是新写法。

## 2. 新东西放哪里

1. **新参数** → `configs/*_template.yaml` 加键 → `pipeline/settings.py` 解析进
   `TrainSettings` → 消费者 → 测试 → 文档。五处缺一不算加完。
2. **新算法** → 纯计算进 `core/`，数据集相关进 `data/`，损失/计划进 `training/`。
   `core/` 不做配置解析/文件 IO（已知例外：`AvatarConfig.from_yaml`，待迁）。
3. **新入口** → CLI 放 `commands/`，`scripts/*.py` 只做引导；能力优先挂到 `./avatar.sh`。
4. **一次性脚本/探索** → `tmp/`（gitignore），不进 `scripts/`。

## 3. 改完之后怎么验证

| 改动 | 验证 |
|---|---|
| `core/` 数学、PLY | `python tests/run_tests.py tests/unit/test_deform.py tests/unit/test_ply.py` |
| 训练/损失/数据源 | `python tests/run_tests.py tests/unit`；再 `./avatar.sh train <dir> --stage fit --config <copy with training.loop.iterations: 1>` |
| 评测口径 | `python scripts/render_test.py --subject user1 --work-name avatar --dry-run`；同步 `docs/EVALUATION.md` |
| avatar 包 | `./avatar.sh verify avatars/<s>/<n>`；`tests/unit/test_avatar_bundle.py` |
| experiments | `python -m pytest experiments/tests`（独立 conftest） |
| 数据集构建 | 10 帧小样本重建，检查帧数/尺寸与 `surface_masks.npz` 一致 |
| GUI/实时驱动 | 两个浏览器标签各连一次（倍速/帧号/暂停） |

全量：`python tests/run_tests.py tests/unit`（≈1 分钟）；`pytest tests/unit` 等价可用。

### 3.1 完成定义（DoD）

- 新键有**唯一消费者** + 测试 + 文档；没有消费者的键不进 YAML。
- 失败路径可执行（给出下一条命令）；没有 `except Exception: pass`、没有"缺键换一套默认值"。
- 删除干净：入口/配置/文档/测试/引用同一批删；不留 `if False:`/"以后可能用"的开关。
- 文档与状态表**同一次改动**更新；命令示例能跑。
- 不能离线验证的，写明"验证了什么、没验证什么"。

## 4. 三条硬规则

1. **状态表只写 HEAD 的事实**：改区域状态/边界时同一次更新对应行；计划写 `docs/ISSUES.md`。
2. **文档与代码冲突时以代码 + 状态表为准**，同一次改动里修文档，不允许"先合再补"。
3. **不确定归属就先问**：新层/新入口/新依赖/公共契约，拿不准就停下来问，不要猜着加。

## 5. 边界

**已由测试强制**：`core/` 的 import 边界与不读文件（例外：`AvatarConfig.from_yaml`）；
CUDA 扩展只在 `core/render/{rasterizer,faceid,normals}.py` 与
`core/deform/{blend,binding}.py`；`src/` 不 import `experiments/`。

**目标但未完全落地（照做，别扩大）**：

- 参数默认值只应存在于阶段模板；`config/__init__` 的 `train.pipeline.*` 是已知债。
- `commands/` 允许编排（拼参数、打印），不允许重新实现加载/评测逻辑。
- `pipeline/train_head.run_settings` 仍是单函数，拆分前不要往里加新机制。

**已知例外（允许，但要登记）**：入口的 `train.pipeline.enabled` 与 `runtime.device`；
`core/avatar.py::AvatarConfig.from_yaml`；`commands/avatar.py` 的 `_do_eval`（待迁移）。

## 6. 风格与纪律（评审会打回的那一类）

1. **一处定义**：默认值、路径、阶段名、指标口径只有一处，其余引用它。
   新增第二套加载器/入口/聚合前，先证明第一套不能改。
2. **不许静默**：配置错、缺文件、不支持的模式 → 立即失败，消息给出下一条命令。
   有意的 fallback 必须出现在日志/报告字段里。
3. **删干净**：删功能同批删入口/配置/文档/测试/引用；兼容期用
   `TODO(deprecate: YYYY-MM-DD)` 并在 `docs/ISSUES.md` 登记。
4. **小函数、深模块**：一个函数一件事；>200 行或 >5 参数就拆或建 dataclass；
   注释写 why，不保留注释掉的代码、不写 `**kwargs` 透传。
5. **测试断言行为**：不断言源码字符串；bug fix 带回归测试；资产缺失才 skip，
   不许用 skip/放宽断言掩盖失败。
6. **提交一件事**：Conventional Commits；refactor 与 behavior 分开；测试/文档同批。

## 7. 协作边界

- 不删 `datasets/`、`models/`、`output/`、`avatars/`，除非用户明确要求；
  `--force`/`gc`/`copy --reset-from` 执行前先说清会删什么。
- 不新增第二套入口/配置/加载器/指标聚合；不引入新依赖、不改公共契约、不动
  `experiments/` 的归档状态——先问。
- 大改先给计划（改哪层、删什么、怎么验证），再动手。

## 8. 文档所有权（防止互相打架）

| 文档 | 拥有 | 不拥有 |
|---|---|---|
| `ARCHITECTURE.md` | 分层、依赖方向、数据流 | 参数细节、实验历史 |
| `AVATAR.md` | avatar 包契约、阶段、命令 | 损失、指标定义 |
| `CONFIG.md` | 每个键的语义/默认值/归属 | 实现细节 |
| `EVALUATION.md` | 指标定义、口径、报告字段 | 模型好坏 |
| `ISSUES.md` | 决策、已知问题、债务期限 | API 教程 |
| `report/weekly/` | 周报、组会汇报 | 现行契约、研究记录 |
| `report/research/` | 日期化实验、诊断、计划 | 现行契约、周报 |
