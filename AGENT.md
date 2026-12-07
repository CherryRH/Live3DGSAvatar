# AGENT.md

本文件约束在本仓库工作的自动化 agent 与协作者。目标：改动可复现、参数可追溯、
文档不过期。

## 1. 分层与放置

```text
src/live3dgsavatar/
  core/       纯计算：高斯、形变、相机、光栅化；不读文件、不解析参数
  data/       数据集、场景、样本源、FLAME、mask、torso 资产
  training/   训练循环、损失、参数计划、几何正则
  pipeline/   参数解析、模型家族、数据源组合、render_fn、评测/存档
  commands/   命令行入口：argparse + 配置合并，调用 src 功能模块
  unified/    复合拓扑策略（上层，只由入口脚本调用）
  growth/     自由高斯生长策略
  evaluation/ 指标、缺陷、视角、报告
  app/        GUI 后端
  tracking/   RDF 桥接与实时驱动
```

- 依赖方向单向：`app/tracking/scripts → pipeline → evaluation/training/data → core`。
- `core/` 不得 import `data/training/pipeline/app/evaluation`；`training/` 不得
  import `data/app/evaluation`。边界由 `tests/unit/test_architecture.py` 固化。
- 新能力先实现为 `src/` 模块，再加薄入口；具体业务逻辑不写在 `scripts/`。

## 2. scripts 与 shell

- CLI 放在 `src/live3dgsavatar/commands/`；`scripts/*.py` 只转发（import 后调用
  `main`），不含数值默认值、不写流程分支、不堆实验补丁。
- `commands/` 只做参数解析与配置合并，业务逻辑放 `src/` 功能模块。
- 一次性调试/预览脚本放 `tmp/`（已被 gitignore），不要放进 `scripts/`。
- 数据集的 mask/缓存属于构建产物，由 `build_dataset` 自动生成；不要为它们新增
  独立入口或一次性脚本。
- 新增能力必须同时满足：
  1. 参数进 `configs/*.yaml`；
  2. 实现在 `src/`；
  3. 入口只解析参数并调用；
  4. 单元测试；
  5. 文档更新。
- 新增功能应走既有 `.sh` 管线，保证 `bash xxx.sh --help` 与最小 dry-run 可复现；
  禁止只给某个 agent 的临时命令加 flag。
- `.sh` 不复制配置默认值；需要配方值时用 `scripts/show_recipe.py` /
  `scripts/show_family.py` 从 `configs/` 展开。

## 3. 参数

- 唯一来源是 `configs/*.yaml`；代码中的兜底默认值只允许出现在
  `pipeline/settings.py`（或对应 settings 模块）并带注释。
- 业务流程函数不接收“魔法参数”；阈值、步数、权重从 settings 对象读取。
- CLI 只保留运行时覆盖（`--subject`、`--work-name`、路径、设备、调试开关），
  不重复配置默认值。

## 4. 文档（P0）

- `docs/` 只描述“代码当前如何实现”，不写主线、路线、阶段目标、下周计划。
- 决策、历史、踩坑、废弃结论统一写 `docs/ISSUES.md`。
- 文档与代码在同一次改动内更新；不引用已删除的文档。
- 风格：简洁、学术；先结论后细节；避免口语、emoji 与大段背景叙事。

## 5. 测试与验证

- 改动后运行 `python tests/run_tests.py tests/unit`；GPU 路径至少跑 `--dry-run`。
- 新逻辑必须带单元测试，优先无 GPU 的纯函数。
- 结论只写本机实际跑过的命令与结果；未验证项要明确标注。

## 6. 数据与模型

- `datasets/`、`models/`、`output/`、`report/` 不入库；不得删除或覆盖。
- 重建数据集前先确认口径（例如 `--keep-clothes`），并把口径记录进 `ISSUES.md`。
- 权重与数据集不提交；下载/放置步骤写进文档。

## 7. 变更纪律

- 最小 diff；不重排无关代码、不改格式。
- 不改公开接口、PLY 格式、配置键名而不更新文档与测试。
- 提交前：检查残留引用、跑测试、确认入口 `--help` 正常。
- 遇到无法验证的改动，写出阻塞条件，不臆造结果。
