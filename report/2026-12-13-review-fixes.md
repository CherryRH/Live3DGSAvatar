# 评审整改记录（REVIEW-2026-12-13）

对应 [`docs/Reviews/REVIEW-2026-12-13.md`](../docs/Reviews/REVIEW-2026-12-13.md)。
本轮先做 P0 与 experiments 解耦；剩余项在文末列出。

## 已完成

| 评审项 | 改动 | 验证 |
|---|---|---|
| **2.1 路径穿越** | `bundle.resolve_inside()` 拒绝绝对路径/`..`/逃逸（含符号链接）；`Profile.validate` 校验 `stages[].dir`、`models[].file`、`subject`；`Bundle.create` 校验 subject/name；`drop_stage/reset_from` 统一走 `resolve_inside` | 3 条测试：坏 profile 被拒、`create` 拒绝坏名字、手工坏 profile 下 `drop_stage` 不能删外部目录 |
| **2.4 CHECKSUMS** | `data/`、`trash/`、`.staging/` 不进校验和；`verify` 的多余文件检查同样忽略 | `data/` 写入/删除后 `verify` 仍为 ok |
| **2.4 只读** | `drop_stage` 不再把 `models_dir` 整体 chmod；兄弟阶段保持 444 | 测试：删 fit 后 repair 仍只读 |
| **2.4 reset 保护** | `reset_from`/`drop_stage` 先校验阶段名，未知阶段报错而不是清空 | 测试：`reset_from("fitt")` 抛错且模型未动 |
| **2.4 force 回滚** | `drop_stage(trash=True)` 把模型/评测/过程/旧 profile 移到 `trash/<stage>-<ts>/`；`run_stage` 训练失败自动 `restore_trash`，成功才删 | 测试：drop→restore 后模型字节/profile 一致 |
| **2.5 mask 指纹** | `FrameMasks` 读侧用**存储的 params** 构造期望指纹，与写侧（`kind/size`）一致 | 代码路径修复；新建数据集不再必然 SystemExit |
| **2.2 regions** | `TrainContext.regions` 去掉重复的 `bool=True`，改回 `None`（未指定） | 测试：默认 `None` |
| **2.2 densify** | `enabled` 改为 `ctx.densify or cfg.train.pipeline.densify.enabled`，模板块生效 | 测试：YAML 开 densify → settings 开 |
| **2.2 geometry** | `GeometrySpec.from_config` 尊重显式 `enabled: false`，不再被残留权重反推 | 测试：false+权重→inactive；true+权重→active |
| **P1 experiments 解耦** | 内核 `load_recipe` 不再读 `experiments/configs`；`_RECIPE_META` 删除 unified/growth/torso 专属键；experiments 新增 `apply.py`（自己的配方加载/映射）与 `args.py`；修复包内 import、补 `conftest.py`、`script_loader` 覆盖 `experiments/scripts` | `python -m pytest experiments/tests` → **80 passed** |
| **文档同步（§五）** | README 目录树、`avatar.sh`/commands docstring、`docs/AVATAR.md`（阶段/路径/入口）、`ARCHITECTURE` 侧链与 app 状态、`AGENTS.md` pytest 说明、4 处失效错误提示 | grep 无残留（除历史注释） |

测试：`python tests/run_tests.py tests/unit` → **575 passed / 0 failed / 2 skipped**；
`python -m pytest experiments/tests` → **80 passed**。

| **2.3 产品层（部分）** | `init` 编排移入 `avatar/init.py::create_bundle`；`eval` 编排移入 `avatar/eval.py`（含 `/tmp` 清理）；GUI 改用 `Avatar.load`；`train --model-config` 删除；`--device` 接到 `runtime.device` | 冒烟：`init` + `verify` + `eval` 通过；`Avatar.load` 首次被真实入口使用 |
| **2.2 阶段完整性** | `apply_stage` 校验模板必填键：删掉 `iterations` 直接报错，不再静默落到 50000 | 新测 `test_stage_template_must_be_complete` |
| **四（性能/小 bug）** | `--profile --frontface` 自行填 `timings`，不再 KeyError；删除 `settings.py` 的 `if False:` 死分支 | 代码路径检查 |
| **AGENTS.md** | 按 `docs/Reviews/AGENTS-PROPOSAL` 精简重写：3 条硬规则、DoD、风格纪律（6 条）、协作边界、文档所有权、已知例外清单 | 不达标处已从"事实"降级为"目标/例外" |

| **2.2 完整版** | 删除 `config/__init__` 的 11 个 `train.pipeline.*` 兜底；`build_settings` 对 25 个必填键做来源检查（缺键直接报错）；嵌套块（mask/split/selection/novel_view/densify/repair/geometry）键校验；experiments 改为先套 fit 模板再叠配方 | 新增 2 条测试；575 + 80 全绿 |

| **stage / hard_surface 删除** | 删除 `TrainSettings.stage`、`RenderSetup.stage`、`CheckpointManager.stage`、`make_evaluator(stage=)`、`TrainJob.stage`、`TrainContext.stage`；`resolve_metric` 不再按阶段取默认；渲染/评估/早停里的 `hard_surface` 分支全部移除；experiments 的 `--stage` 与 `hard_surface` 守卫同步删掉 | 575 + 79 全绿 |

## 未完成（下一轮）

1. **2.3 产品层**：`init/eval` 编排移入 `avatar/`；GUI 改用 `Avatar.load`；
   `--model-config/--device` 接通或删除；清理 `_do_eval` 的 `/tmp` 目录。
2. **残余死代码**：`TrainSettings.surface_*` 字段（已恒为 0，渲染已不读）与 `TrainContext` 里对应旧 flags、历史脚本注释。
3. **性能**：单遍指标、一次 showcase/PoseDriver、mask LRU、流式 GT、`--profile --frontface` KeyError。
4. **测试**：`verify` 的"stray 文件被 `write_checksums` 洗白"仍存在；补产品层行为测试。
