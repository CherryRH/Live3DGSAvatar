# AGENTS.md

给在本仓库工作的 agent 与协作者。**先看第 1 节的现状**——它决定你该改哪里；
规则只有第 4 节那一条。参数与命令以代码/`configs/` 为准，不以本文为准。

## 1. 现状（改之前先确认你要动的东西属于哪类）

| 区域 | 状态 | 含义 |
|---|---|---|
| `src/live3dgsavatar/core/` | 稳定 | 数学约定（R vs Rᵀ、[0,1] 深度、TBN）有等价性测试，改动必须跑 `test_deform/test_ply` |
| `data/ pipeline/ training/ evaluation/` | 稳定 | 分层见 `docs/ARCHITECTURE.md`；`pipeline → data/training/evaluation → core` 单向 |
| `experiments/unified/` | **已隔离** | 原 `src/live3dgsavatar/unified`；3D 对照/复现，不再进内核，见 `experiments/docs/UNIFIED.md` |
| `experiments/growth/` | **已隔离** | 原 `src/live3dgsavatar/growth`；研究代码，见 `experiments/docs/GROWTH_STATUS.md` |
| `experiments/torso/` | **已隔离** | 原 `data/torso_*` 与 `data/static_layer.py`；复合躯干仅作参考，内核不再挂躯干 |
| `avatar/` | **新（B3）** | avatar 包：`init/fit/repair` 已接通；**profile 持有形状/mask/runtime**，`models/model_<stage>.ply`；填坑式阶段、模型只读、`copy --reset-from` 分叉；`extend/hotfix` 待接入；入口 `./avatar.sh` |
| `app/ tracking/` | 可用 | 单用户本地工具；渲染读 avatar 包（`subject→name→stage`），网格视图保留；见 `docs/APP.md` |
| `scripts/*.py` | 薄壳 | 只保留 `avatar.py`/`render_test.py`/`build_dataset.py`/`init_uv.py`/`syncfix_label.py` 等；训练/修复图/统一模型/躯干入口都已进 `src/` 或 `experiments/` |
| `submodules/SyncFix/` | **git submodule** | SyncFix fork（代码进 git；`models/` 权重不入库，需本机放置） |
| `report/` | 入库 | 只入库 `*.md`（周报正文）；图/视频/幻灯片不入库 |

参数只有一条路径：`configs/stages/<stage>.yaml` + 实例覆盖 → `pipeline/settings.py`（`apply_recipe` 整块合并，
配方里出现未登记的键会直接报错）→ `TrainSettings`。shell 只传"跑哪个对象/版本"
与运行时开关；需要读**结构/资产**参数时直接看 `configs/stages/*.yaml`（旧 `show_config` 已随统一模型入口移入 `experiments/scripts/`）。
`config/__init__.py` 里仍有一份 `train.pipeline.*` 兜底默认值（仅在 YAML 缺键时生效）。

## 2. 新东西放哪里

1. **新参数** → `configs/*.yaml` 加键 → `pipeline/settings.py` 解析进 `TrainSettings`
   → 业务函数只用 settings。不要给函数加 `cfg` 参数，不要写第二份默认值。
2. **新算法** → `src/` 对应层（纯计算进 `core/`，数据集相关进 `data/`，
   损失/计划进 `training/`）。`core/` 不读文件、不解析参数。
3. **新入口** → CLI 放 `src/live3dgsavatar/commands/`，`scripts/*.py` 只做
   `sys.path` 引导 + `raise SystemExit(main())`；能力优先挂到现有 `.sh` 上。
4. **一次性脚本/探索** → `tmp/`（已 gitignore），不进 `scripts/`。

## 3. 改完之后怎么验证（按改动类型选，命令都可离线跑）

| 改动 | 验证 |
|---|---|
| `core/` 数学、PLY 格式 | `python tests/run_tests.py tests/unit/test_deform.py tests/unit/test_ply.py` |
| 训练/损失/数据源 | `python tests/run_tests.py tests/unit`；再跑 `./avatar.sh train <dir> --stage fit --iterations 50`（GPU） |
| 评测口径 | `python scripts/render_test.py --subject user1 --work-name avatar --dry-run`；口径改动同步 `docs/EVALUATION.md` |
| avatar 包 | `./avatar.sh verify avatars/user1/full`；`python tests/run_tests.py tests/unit` |
| 数据集构建 | 用 10 帧小样本重建，检查 `render_inputs.npz` 帧数/尺寸与 `surface_masks.npz` 一致 |
| GUI/实时驱动 | 开两个浏览器标签各连一次，确认倍速/帧号/暂停都正常（单连接测不出多客户端问题） |
| 文档 | 同一次改动内更新；`docs/` 只写"代码现在如何实现"，决策写 `docs/ISSUES.md` |

全量测试：`python tests/run_tests.py tests/unit`（CPU，约 1 分钟）；
`python -m pytest tests/unit` 等价可用。experiments 用
`python -m pytest experiments/tests`（有独立 conftest）。

## 4. 唯一一条硬规则

**改本文第 1 节的状态表之外的东西之前，先在这里加/改一行。** 其它规则都已经落进
代码结构与测试；状态表是唯一无法由机器检查、又最容易过期的东西。

## 5. 边界

**已由 `tests/unit/test_architecture.py` 强制**（改错会红）：

- `core/` 不得 import `data/training/pipeline/evaluation/app`，不读文件；
- CUDA 扩展只出现在 `core/render/{rasterizer,faceid,normals}.py` 与
  `core/deform/{blend,binding}.py`。

**约定但尚未完全落地**（照做，别扩大偏差）：

- 入口里仍有两处 `cfg.get`：`train.pipeline.enabled`（门控）与 `runtime.device`
  （运行期事实），其它训练参数已全部经 `TrainSettings`；
- `datasets/`、`models/`、`output/` 可读不可删；重建数据集前先确认口径
  （例如 `--keep-clothes`）并写进 `docs/ISSUES.md`。
